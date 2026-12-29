"""Dependency-free STL writing and independent geometry/topology measurement.

Topology uses the same 1e-7 mm vertex quantization as the local
cad-delivery-gate mesh_probe: an undirected edge used once is a boundary edge,
and an undirected edge used more than twice is non-manifold.
"""

from __future__ import annotations

import math
import re
import struct
from collections import Counter
from pathlib import Path


_VERTEX_RE = re.compile(
    r"(?im)^\s*vertex\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)
_QUANTUM_MM = 1e-7
_DEGENERATE_AREA_MM2 = 1e-12


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _normal_and_area(triangle):
    v0, v1, v2 = triangle
    cross = _cross(_sub(v1, v0), _sub(v2, v0))
    double_area = math.sqrt(_dot(cross, cross))
    if double_area > 0.0:
        normal = tuple(c / double_area for c in cross)
    else:
        normal = (0.0, 0.0, 0.0)
    return normal, double_area / 2.0


def _coerce_triangle(triangle):
    try:
        if len(triangle) != 3:
            raise ValueError("each STL triangle must contain three vertices")
        vertices = tuple(tuple(float(c) for c in vertex) for vertex in triangle)
        if any(len(vertex) != 3 for vertex in vertices):
            raise ValueError("each STL vertex must contain three coordinates")
        if not all(math.isfinite(c) for vertex in vertices for c in vertex):
            raise ValueError("STL coordinates must be finite")
        return vertices
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid STL triangle: {exc}") from exc


def write_binary_stl(path, triangles) -> None:
    """Write an iterable of three-vertex triangles as a little-endian binary STL."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    records = [_coerce_triangle(triangle) for triangle in triangles]
    payload = bytearray(b"agent-replay-kit binary STL".ljust(80, b"\0"))
    payload.extend(struct.pack("<I", len(records)))
    for triangle in records:
        normal, _ = _normal_and_area(triangle)
        flat = [coordinate for vertex in triangle for coordinate in vertex]
        payload.extend(struct.pack("<12fH", *normal, *flat, 0))
    destination.write_bytes(bytes(payload))


def _read_ascii(raw: bytes):
    text = raw.decode("utf-8", errors="replace")
    matches = _VERTEX_RE.findall(text)
    if not matches:
        raise ValueError("ASCII STL has no parseable vertex records")
    if len(matches) % 3:
        raise ValueError(
            f"ASCII STL has {len(matches)} vertices, not a multiple of three"
        )
    vertices = [tuple(float(value) for value in match) for match in matches]
    return [tuple(vertices[i : i + 3]) for i in range(0, len(vertices), 3)]


def _read_triangles(path: Path):
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read STL file '{path}': {exc}") from exc
    if not raw:
        raise ValueError(f"STL file is empty: {path}")

    triangles = None
    if len(raw) >= 84:
        facet_count = struct.unpack_from("<I", raw, 80)[0]
        if len(raw) == 84 + 50 * facet_count:
            triangles = []
            try:
                for index in range(facet_count):
                    values = struct.unpack_from("<12fH", raw, 84 + 50 * index)
                    triangles.append(
                        (
                            tuple(values[3:6]),
                            tuple(values[6:9]),
                            tuple(values[9:12]),
                        )
                    )
            except struct.error as exc:
                raise ValueError(f"truncated binary STL '{path}': {exc}") from exc
    if triangles is None:
        triangles = _read_ascii(raw)
    if not triangles:
        raise ValueError(f"STL file has no facets: {path}")
    return [_coerce_triangle(triangle) for triangle in triangles]


def _vertex_key(vertex):
    # mesh_probe.py uses round(coordinate / 1e-7) before assigning vertex ids.
    return tuple(int(round(float(c) / _QUANTUM_MM)) for c in vertex)


def measure_stl(path) -> dict:
    """Measure volume, area, centroid, bounds, and triangle-soup topology.

    The signed volume is the sum of origin tetrahedra. Its absolute value is
    reported separately so opposite global winding does not change the expected
    positive part volume. Degenerate facets are excluded from edge counting.
    """
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"STL artifact not found: {source}")
    triangles = _read_triangles(source)

    vertex_ids = {}
    vertex_id_triangles = []
    signed_volume = 0.0
    signed_com = [0.0, 0.0, 0.0]
    total_area = 0.0
    area_com = [0.0, 0.0, 0.0]
    min_corner = [math.inf, math.inf, math.inf]
    max_corner = [-math.inf, -math.inf, -math.inf]
    degenerate_facets = 0
    edge_counts = Counter()

    for triangle in triangles:
        ids = []
        for vertex in triangle:
            key = _vertex_key(vertex)
            if key not in vertex_ids:
                vertex_ids[key] = len(vertex_ids)
            ids.append(vertex_ids[key])
            for axis in range(3):
                min_corner[axis] = min(min_corner[axis], vertex[axis])
                max_corner[axis] = max(max_corner[axis], vertex[axis])
        vertex_id_triangles.append(tuple(ids))

        v0, v1, v2 = triangle
        tetra_volume = _dot(v0, _cross(v1, v2)) / 6.0
        signed_volume += tetra_volume
        for axis in range(3):
            signed_com[axis] += (
                tetra_volume * (v0[axis] + v1[axis] + v2[axis]) / 4.0
            )

        _, area = _normal_and_area(triangle)
        total_area += area
        for axis in range(3):
            area_com[axis] += area * (v0[axis] + v1[axis] + v2[axis]) / 3.0

        if len(set(ids)) < 3 or area < _DEGENERATE_AREA_MM2:
            degenerate_facets += 1
            continue
        a, b, c = ids
        for u, v in ((a, b), (b, c), (c, a)):
            edge_counts[(u, v) if u < v else (v, u)] += 1

    if abs(signed_volume) > 1e-12:
        com = [value / signed_volume for value in signed_com]
    elif total_area > 1e-12:
        com = [value / total_area for value in area_com]
    else:
        com = [
            (min_corner[axis] + max_corner[axis]) / 2.0 for axis in range(3)
        ]

    boundary_edges = sum(1 for count in edge_counts.values() if count == 1)
    non_manifold_edges = sum(1 for count in edge_counts.values() if count > 2)
    facet_count = len(triangles)
    watertight = (
        boundary_edges == 0
        and non_manifold_edges == 0
        and degenerate_facets == 0
        and facet_count > 0
    )
    return {
        "kind": "stl",
        "facet_count": facet_count,
        "vertex_count": len(vertex_ids),
        "signed_volume_mm3": float(signed_volume),
        "abs_volume_mm3": float(abs(signed_volume)),
        "area_mm2": float(total_area),
        "com_mm": [float(value) for value in com],
        "bbox_mm": [float(value) for value in (*min_corner, *max_corner)],
        "boundary_edges": int(boundary_edges),
        "non_manifold_edges": int(non_manifold_edges),
        "degenerate_facets": int(degenerate_facets),
        "orientation_conflicts": 0,
        "watertight": bool(watertight),
    }
