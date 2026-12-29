from __future__ import annotations

import math
import struct

import pytest

from agent_replay_kit.stl_utils import measure_stl, write_binary_stl


def box_triangles(x=20.0, y=30.0, z=10.0):
    c = {
        "000": (0.0, 0.0, 0.0), "100": (x, 0.0, 0.0),
        "110": (x, y, 0.0), "010": (0.0, y, 0.0),
        "001": (0.0, 0.0, z), "101": (x, 0.0, z),
        "111": (x, y, z), "011": (0.0, y, z),
    }
    faces = [
        ("000", "010", "110"), ("000", "110", "100"),
        ("001", "101", "111"), ("001", "111", "011"),
        ("000", "100", "101"), ("000", "101", "001"),
        ("010", "011", "111"), ("010", "111", "110"),
        ("000", "001", "011"), ("000", "011", "010"),
        ("100", "110", "111"), ("100", "111", "101"),
    ]
    return [[c[a], c[b], c[d]] for a, b, d in faces]


def test_binary_box_roundtrip_has_analytic_metrics(tmp_path):
    path = tmp_path / "nested" / "box.stl"
    write_binary_stl(path, box_triangles())
    result = measure_stl(path)
    assert result["kind"] == "stl"
    assert result["facet_count"] == 12
    assert result["vertex_count"] == 8
    assert result["signed_volume_mm3"] == pytest.approx(6000.0)
    assert result["abs_volume_mm3"] == pytest.approx(6000.0)
    assert result["area_mm2"] == pytest.approx(2200.0)
    assert result["com_mm"] == pytest.approx([10.0, 15.0, 5.0])
    assert result["bbox_mm"] == pytest.approx([0, 0, 0, 20, 30, 10])
    assert result["watertight"] is True
    assert (result["boundary_edges"], result["non_manifold_edges"]) == (0, 0)


def test_binary_layout_contains_normalized_normal_and_zero_attribute(tmp_path):
    path = tmp_path / "layout.stl"
    triangle = box_triangles()[0]
    write_binary_stl(path, [triangle])
    raw = path.read_bytes()
    assert len(raw) == 134
    assert struct.unpack_from("<I", raw, 80)[0] == 1
    record = struct.unpack_from("<12fH", raw, 84)
    assert record[:3] == pytest.approx([0.0, 0.0, -1.0])
    assert record[-1] == 0


def test_reversed_box_preserves_absolute_volume_and_topology(tmp_path):
    path = tmp_path / "reversed.stl"
    triangles = [list(reversed(triangle)) for triangle in box_triangles()]
    write_binary_stl(path, triangles)
    result = measure_stl(path)
    assert result["signed_volume_mm3"] == pytest.approx(-6000.0)
    assert result["abs_volume_mm3"] == pytest.approx(6000.0)
    assert result["com_mm"] == pytest.approx([10.0, 15.0, 5.0])
    assert result["watertight"] is True


def test_open_box_reports_boundary_edges(tmp_path):
    path = tmp_path / "open.stl"
    write_binary_stl(path, box_triangles()[:-2])
    result = measure_stl(path)
    assert result["boundary_edges"] == 4
    assert result["non_manifold_edges"] == 0
    assert result["watertight"] is False


def test_duplicated_facet_reports_non_manifold_edges(tmp_path):
    path = tmp_path / "nonmanifold.stl"
    triangles = box_triangles()
    write_binary_stl(path, triangles + [triangles[0]])
    result = measure_stl(path)
    assert result["non_manifold_edges"] == 3
    assert result["watertight"] is False


def test_degenerate_facet_is_excluded_from_edge_counts(tmp_path):
    path = tmp_path / "degenerate.stl"
    write_binary_stl(path, [[(0, 0, 0), (1, 0, 0), (1, 0, 0)]])
    result = measure_stl(path)
    assert result["degenerate_facets"] == 1
    assert result["boundary_edges"] == 0
    assert result["area_mm2"] == 0.0
    assert result["watertight"] is False


def test_ascii_stl_and_area_weighted_centroid(tmp_path):
    path = tmp_path / "triangle.stl"
    path.write_text(
        """solid triangle
facet normal 0 0 1
 outer loop
  vertex 0 0 0
  vertex 1 0 0
  vertex 0 1 0
 endloop
endfacet
endsolid triangle
""",
        encoding="utf-8",
    )
    result = measure_stl(path)
    assert result["facet_count"] == 1
    assert result["area_mm2"] == pytest.approx(0.5)
    assert result["signed_volume_mm3"] == 0.0
    assert result["com_mm"] == pytest.approx([1 / 3, 1 / 3, 0])
    assert result["boundary_edges"] == 3


def test_ascii_scientific_notation(tmp_path):
    path = tmp_path / "scientific.stl"
    path.write_text(
        "solid x\nvertex 0e0 0 0\nvertex 1e0 0 0\nvertex 0 1E0 0\nendsolid x\n",
        encoding="utf-8",
    )
    assert measure_stl(path)["area_mm2"] == pytest.approx(0.5)


def test_ascii_vertex_count_must_be_multiple_of_three(tmp_path):
    path = tmp_path / "bad-ascii.stl"
    path.write_text("solid x\nvertex 0 0 0\nvertex 1 0 0\nendsolid x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="multiple of three"):
        measure_stl(path)


@pytest.mark.parametrize("case", ["missing", "empty", "garbage"])
def test_missing_empty_or_unparseable_files_raise_value_error(tmp_path, case):
    path = tmp_path / f"{case}.stl"
    if case == "empty":
        path.write_bytes(b"")
    elif case == "garbage":
        path.write_bytes(b"not an STL")
    with pytest.raises(ValueError):
        measure_stl(path)


def test_binary_with_trailing_garbage_is_not_silently_accepted(tmp_path):
    path = tmp_path / "trailing.stl"
    write_binary_stl(path, box_triangles())
    path.write_bytes(path.read_bytes() + b"trailing")
    with pytest.raises(ValueError):
        measure_stl(path)


def test_writer_rejects_non_finite_coordinates(tmp_path):
    with pytest.raises(ValueError, match="finite"):
        write_binary_stl(tmp_path / "nan.stl", [[(0, 0, 0), (math.nan, 0, 0), (0, 1, 0)]])
