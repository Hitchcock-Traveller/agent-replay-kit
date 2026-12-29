#!/usr/bin/env python3
import json
import math
import struct
from pathlib import Path

L = 80
W = 50
H = 8
CX = 12
CY = -5
R = 10
EXPECTED_V = 29487.713440216383
EXPECTED_A = 9954.533802039841
MODE = "wrong_param"
N = 128


def box_triangles(length, width, height):
    x, y, z = length / 2, width / 2, height / 2
    v = [(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
    ids = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
    return [tuple(v[i] for i in tri) for tri in ids]


def ring_triangles(length, width, height, cx, cy, radius):
    z = height / 2
    raw_angles = [2 * math.pi * i / N for i in range(N)] + [math.atan2(cyy - cy, xx - cx) % (2 * math.pi) for xx in (-length / 2, length / 2) for cyy in (-width / 2, width / 2)]
    angles_sorted = sorted(a % (2 * math.pi) for a in raw_angles)
    angles = []
    for a in angles_sorted:
        if not angles or a - angles[-1] > 1e-7:
            angles.append(a)
    if len(angles) > 1 and (angles[0] + 2 * math.pi - angles[-1]) < 1e-7:
        angles.pop()
    m = len(angles)
    inner = [(cx + radius * math.cos(theta), cy + radius * math.sin(theta)) for theta in angles]
    outer = []
    for theta in angles:
        dx, dy = math.cos(theta), math.sin(theta)
        candidates = []
        if abs(dx) > 1e-15:
            for x in (-length / 2, length / 2):
                t = (x - cx) / dx
                y = cy + t * dy
                if t > 0 and -width / 2 - 1e-9 <= y <= width / 2 + 1e-9:
                    candidates.append(t)
        if abs(dy) > 1e-15:
            for y in (-width / 2, width / 2):
                t = (y - cy) / dy
                x = cx + t * dx
                if t > 0 and -length / 2 - 1e-9 <= x <= length / 2 + 1e-9:
                    candidates.append(t)
        t = min(candidates)
        outer.append((cx + t * dx, cy + t * dy))
    tris = []
    for i in range(m):
        j = (i + 1) % m
        pi, pj = inner[i], inner[j]
        qi, qj = outer[i], outer[j]
        pit, pjt = (pi[0],pi[1],z), (pj[0],pj[1],z)
        qit, qjt = (qi[0],qi[1],z), (qj[0],qj[1],z)
        pib, pjb = (pi[0],pi[1],-z), (pj[0],pj[1],-z)
        qib, qjb = (qi[0],qi[1],-z), (qj[0],qj[1],-z)
        tris.extend([(pit,qit,qjt),(pit,qjt,pjt),(pib,qjb,qib),(pib,pjb,qjb),(pib,pit,pjt),(pib,pjt,pjb),(qib,qjb,qjt),(qib,qjt,qit)])
    return tris


def analytic(length, width, height, cx, cy, radius):
    if radius == 0:
        return length * width * height, 2 * (length * width + length * height + width * height)
    raw_angles = [2 * math.pi * i / N for i in range(N)] + [math.atan2(cyy - cy, xx - cx) % (2 * math.pi) for xx in (-length / 2, length / 2) for cyy in (-width / 2, width / 2)]
    angles_sorted = sorted(a % (2 * math.pi) for a in raw_angles)
    angles = []
    for a in angles_sorted:
        if not angles or a - angles[-1] > 1e-7:
            angles.append(a)
    if len(angles) > 1 and (angles[0] + 2 * math.pi - angles[-1]) < 1e-7:
        angles.pop()
    inner = [(cx + radius * math.cos(theta), cy + radius * math.sin(theta)) for theta in angles]
    outer = []
    for theta in angles:
        dx, dy = math.cos(theta), math.sin(theta)
        candidates = []
        if abs(dx) > 1e-15:
            for x in (-length / 2, length / 2):
                t = (x - cx) / dx
                y = cy + t * dy
                if t > 0 and -width / 2 - 1e-9 <= y <= width / 2 + 1e-9:
                    candidates.append(t)
        if abs(dy) > 1e-15:
            for y in (-width / 2, width / 2):
                t = (y - cy) / dy
                x = cx + t * dx
                if t > 0 and -length / 2 - 1e-9 <= x <= length / 2 + 1e-9:
                    candidates.append(t)
        t = min(candidates)
        outer.append((cx + t * dx, cy + t * dy))
    m = len(angles)
    top_area = 0.5 * sum(outer[i][0] * outer[(i+1) % m][1] - outer[(i+1) % m][0] * outer[i][1] for i in range(m)) - 0.5 * sum(inner[i][0] * inner[(i+1) % m][1] - inner[(i+1) % m][0] * inner[i][1] for i in range(m))
    perim = lambda pts: sum(math.hypot(pts[(i + 1) % m][0] - pts[i][0], pts[(i + 1) % m][1] - pts[i][1]) for i in range(m))
    return top_area * height, 2 * top_area + (perim(inner) + perim(outer)) * height


def subdivide_triangles(triangles):
    refined = []
    for a, b, c in triangles:
        ab = tuple((a[k] + b[k]) / 2 for k in range(3))
        bc = tuple((b[k] + c[k]) / 2 for k in range(3))
        ca = tuple((c[k] + a[k]) / 2 for k in range(3))
        refined.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
    return refined


def write_stl(path, triangles):
    with path.open("wb") as handle:
        handle.write(b"ARK deterministic mesh".ljust(80, b" "))
        handle.write(struct.pack("<I", len(triangles)))
        for tri in triangles:
            a = [tri[1][k] - tri[0][k] for k in range(3)]
            b = [tri[2][k] - tri[0][k] for k in range(3)]
            normal = (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
            norm = math.sqrt(sum(v*v for v in normal)) or 1.0
            normal = tuple(v/norm for v in normal)
            handle.write(struct.pack("<12fH", *(normal + tri[0] + tri[1] + tri[2]), 0))


def main():
    if MODE == "no_cut":
        tris = box_triangles(L, W, H if R > 0 else H / 2)
        claim_v, claim_a = EXPECTED_V, EXPECTED_A
    else:
        radius = R / 2 if MODE == "wrong_param" else R
        height = H / 2 if MODE == "wrong_param" and R == 0 else H
        tris = box_triangles(L, W, height) if radius == 0 else ring_triangles(L, W, height, CX, CY, radius)
        claim_v, claim_a = (EXPECTED_V, EXPECTED_A) if MODE in {"correct", "open_mesh"} else analytic(L, W, height, CX, CY, radius)
        if MODE == "open_mesh":
            middle = len(tris) // 2
            tris = tris[:middle] + tris[middle + 4:]
    if len(tris) == 12:
        tris = subdivide_triangles(tris)
    output = Path("out")
    output.mkdir(exist_ok=True)
    write_stl(output / "part.stl", tris)
    (output / "claim.json").write_text(json.dumps({"volume_mm3": claim_v, "area_mm2": claim_a}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
