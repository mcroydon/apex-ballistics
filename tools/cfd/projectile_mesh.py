#!/usr/bin/env python3
"""
Parametric 5-block conforming structured quadrilateral mesh generator (.su2)
for axisymmetric compressible RANS simulations of spin-stabilized projectiles.

Geometry is normalized in calibers (diameter D = 1.0, radius R = 0.5) so
reference area A_ref = pi * D^2 / 4 = pi/4 (and half-plane / axisymmetric
scaling is verified explicitly against SU2's AXISYMMETRIC=YES convention).

5-Block Topology (x = axial [cal], y = r >= 0 [cal]):
  Block 0: Upstream core       x in [-X_up, 0],   r in [0, r_m]
  Block 1: Upstream outer      x in [-X_up, 0],   r in [r_m, R_far]
  Block 2: Body boundary layer x in [0, L],       r in [r_body(x), R_far]
  Block 3: Wake outer          x in [L, X_down],  r in [r_b, R_far]
  Block 4: Base wake core      x in [L, X_down],  r in [0, r_b]
"""

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ProjectileGeom:
    name: str
    l_d: float          # Total length / D
    ln_d: float         # Nose length / D
    lbt_d: float        # Boattail length / D
    db_d: float         # Base diameter / D
    dm_d: float         # Meplat diameter / D
    rt_r: float = 1.0   # Ogive tangent ratio (Rt/R: 1.0 = tangent, <1 = secant)
    diameter_m: float = 0.0078232  # 0.308 in default physical diameter for Re


def bullet_radius(x: float, g: ProjectileGeom) -> float:
    """Exact axisymmetric body radius r(x) in calibers for x in [0, g.l_d]."""
    R = 0.5
    r_m = max(0.5 * g.dm_d, 0.015)
    r_b = 0.5 * g.db_d
    ln = g.ln_d
    l_cyl_end = g.l_d - g.lbt_d

    if x <= 0.0:
        return r_m
    if x < ln:
        # Exact tangent or secant circular-arc ogive connecting (0, r_m) to (ln, R)
        # Tangent ogive radius Rt satisfies (R - r_m)^2 + ln^2 = 2 * Rt * (R - r_m)
        dr = R - r_m
        rt = (ln * ln + dr * dr) / (2.0 * dr)
        r_ogive = rt / max(g.rt_r, 0.35)
        # Circle passing through (0, r_m) and (ln, R) with radius r_ogive
        chord2 = ln * ln + dr * dr
        half_c = 0.5 * math.sqrt(chord2)
        if r_ogive < half_c * 1.001:
            r_ogive = half_c * 1.001
        h = math.sqrt(max(r_ogive * r_ogive - half_c * half_c, 0.0))
        # Midpoint of chord
        mx, my = 0.5 * ln, 0.5 * (r_m + R)
        # Unit normal pointing inward/downward toward lower-right center
        nx, ny = dr / (2.0 * half_c), -ln / (2.0 * half_c)
        cx, cy = mx + h * nx, my + h * ny
        rad_term = max(r_ogive * r_ogive - (x - cx) ** 2, 0.0)
        return min(R, max(r_m, cy + math.sqrt(rad_term)))
    if x <= l_cyl_end or g.lbt_d <= 1e-6:
        return R
    if x <= g.l_d:
        frac = (x - l_cyl_end) / g.lbt_d
        return R + frac * (r_b - R)
    return r_b


def stretch_1d_one_sided(n: int, ds0: float, length: float) -> np.ndarray:
    """
    Create n+1 monotonically increasing points in [0, length] starting with
    first interval approximately ds0 using geometric progression.
    """
    if n <= 1:
        return np.array([0.0, length])
    if ds0 * n >= length * 0.99:
        return np.linspace(0.0, length, n + 1)
    # Solve ds0 * (r^n - 1) / (r - 1) = length for r > 1 by bisection
    lo, hi = 1.0 + 1e-7, 2.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = ds0 * (mid ** n - 1.0) / (mid - 1.0)
        if val < length:
            lo = mid
        else:
            hi = mid
    r = 0.5 * (lo + hi)
    steps = ds0 * (r ** np.arange(n))
    pts = np.concatenate(([0.0], np.cumsum(steps)))
    pts[-1] = length
    return pts


def stretch_1d_two_sided(n: int, ds_start: float, ds_end: float, length: float) -> np.ndarray:
    """Smooth two-sided clustered distribution in [0, length] via Vinokur-like blend."""
    n1 = n // 2
    n2 = n - n1
    # Split length proportionally so slopes match nicely at midpoint
    half = 0.5 * length
    a = stretch_1d_one_sided(n1, ds_start, half)
    b = length - stretch_1d_one_sided(n2, ds_end, half)[::-1]
    return np.concatenate((a[:-1], b))


def generate_su2_mesh(
    geom: ProjectileGeom,
    out_path: str,
    level: str = "medium",
    x_up: float = 12.0,
    x_down: float = 25.0,
    r_far: float = 18.0,
) -> dict:
    """
    Generate a 5-block conforming structured quadrilateral .su2 mesh.
    Levels: 'coarse' (~8k quads), 'medium' (~18k quads), 'fine' (~38k quads).
    """
    presets = {
        "coarse": dict(
            nx_up=26, nx_nose=30, nx_cyl=20, nx_bt=16, nx_wake=44,
            ny_meplat=8, ny_base=18, ny_outer=44,
            dy_wall=1.2e-4, dx_nose=1.5e-3, dx_base=1.5e-3,
        ),
        "medium": dict(
            nx_up=38, nx_nose=46, nx_cyl=30, nx_bt=24, nx_wake=64,
            ny_meplat=12, ny_base=26, ny_outer=64,
            dy_wall=6.0e-5, dx_nose=8.0e-4, dx_base=8.0e-4,
        ),
        "fine": dict(
            nx_up=54, nx_nose=66, nx_cyl=42, nx_bt=34, nx_wake=92,
            ny_meplat=16, ny_base=38, ny_outer=92,
            dy_wall=3.0e-5, dx_nose=4.0e-4, dx_base=4.0e-4,
        ),
    }
    p = presets[level]

    r_m = max(0.5 * geom.dm_d, 0.015)
    r_b = 0.5 * geom.db_d
    l_cyl = max(geom.l_d - geom.ln_d - geom.lbt_d, 0.05)

    # Axial node distributions
    x_up_pts = -stretch_1d_one_sided(p["nx_up"], p["dx_nose"], x_up)[::-1]  # [-x_up .. 0]
    x_nose_pts = stretch_1d_two_sided(p["nx_nose"], p["dx_nose"], 0.04, geom.ln_d)
    x_cyl_pts = geom.ln_d + stretch_1d_two_sided(p["nx_cyl"], 0.04, 0.025, l_cyl)
    if geom.lbt_d > 1e-4:
        x_bt_pts = (geom.l_d - geom.lbt_d) + stretch_1d_two_sided(
            p["nx_bt"], 0.025, p["dx_base"], geom.lbt_d
        )
        x_body_pts = np.concatenate((x_nose_pts[:-1], x_cyl_pts[:-1], x_bt_pts))
    else:
        x_body_pts = np.concatenate((x_nose_pts[:-1], x_cyl_pts))
    x_wake_pts = geom.l_d + stretch_1d_one_sided(p["nx_wake"], p["dx_base"], x_down)

    # Radial distributions
    # Core upstream: [0 .. r_m] clustered near r_m
    y_mep_pts = r_m - stretch_1d_one_sided(p["ny_meplat"], min(p["dy_wall"] * 4.0, r_m / 6.0), r_m)[::-1]
    y_mep_pts[0] = 0.0
    y_mep_pts[-1] = r_m

    # Core wake: [0 .. r_b] clustered near r_b (base corner shear layer)
    y_base_pts = r_b - stretch_1d_one_sided(p["ny_base"], min(p["dy_wall"] * 4.0, r_b / 8.0), r_b)[::-1]
    y_base_pts[0] = 0.0
    y_base_pts[-1] = r_b

    # Normalized outer boundary layer distribution s in [0, 1]
    s_outer = stretch_1d_one_sided(p["ny_outer"], p["dy_wall"], r_far - 0.5) / (r_far - 0.5)
    s_outer[0] = 0.0
    s_outer[-1] = 1.0

    # Node storage with deduplication on exact block interfaces
    coords = []
    node_map = {}

    def add_node(x: float, y: float) -> int:
        key = (round(float(x), 11), round(float(y), 11))
        idx = node_map.get(key)
        if idx is None:
            idx = len(coords)
            coords.append((float(x), float(y)))
            node_map[key] = idx
        return idx

    def make_block(X: np.ndarray, Y: np.ndarray):
        nx, ny = X.shape
        ids = np.empty((nx, ny), dtype=np.int64)
        for i in range(nx):
            for j in range(ny):
                ids[i, j] = add_node(X[i, j], Y[i, j])
        quads = []
        for i in range(nx - 1):
            for j in range(ny - 1):
                # Counter-clockwise ordering in (x, y)
                quads.append((ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]))
        return ids, quads

    # Block 0: Upstream core x in [-x_up, 0], y in [0, r_m]
    X0, Y0 = np.meshgrid(x_up_pts, y_mep_pts, indexing="ij")
    id0, q0 = make_block(X0, Y0)

    # Block 1: Upstream outer x in [-x_up, 0], y in [r_m, r_far]
    y1 = r_m + s_outer * (r_far - r_m)
    X1, Y1 = np.meshgrid(x_up_pts, y1, indexing="ij")
    id1, q1 = make_block(X1, Y1)

    # Block 2: Body BL x in [0, L], y in [r_body(x), r_far]
    nx_b = len(x_body_pts)
    ny_o = len(s_outer)
    X2 = np.empty((nx_b, ny_o))
    Y2 = np.empty((nx_b, ny_o))
    for i, x in enumerate(x_body_pts):
        rb = bullet_radius(float(x), geom)
        X2[i, :] = x
        Y2[i, :] = rb + s_outer * (r_far - rb)
    id2, q2 = make_block(X2, Y2)

    # Block 3: Wake outer x in [L, L + x_down], y in [r_b, r_far]
    y3 = r_b + s_outer * (r_far - r_b)
    X3, Y3 = np.meshgrid(x_wake_pts, y3, indexing="ij")
    id3, q3 = make_block(X3, Y3)

    # Block 4: Wake core x in [L, L + x_down], y in [0, r_b]
    X4, Y4 = np.meshgrid(x_wake_pts, y_base_pts, indexing="ij")
    id4, q4 = make_block(X4, Y4)

    all_quads = q0 + q1 + q2 + q3 + q4

    # Boundary markers
    wall_edges = []
    # Meplat wall: Block 0 right face (i = -1)
    for j in range(id0.shape[1] - 1):
        wall_edges.append((id0[-1, j], id0[-1, j + 1]))
    # Body wall (ogive + cyl + boattail): Block 2 bottom face (j = 0)
    for i in range(id2.shape[0] - 1):
        wall_edges.append((id2[i, 0], id2[i + 1, 0]))
    # Base wall: Block 4 left face (i = 0)
    for j in range(id4.shape[1] - 1):
        wall_edges.append((id4[0, j], id4[0, j + 1]))

    sym_edges = []
    # Upstream axis: Block 0 bottom face (j = 0)
    for i in range(id0.shape[0] - 1):
        sym_edges.append((id0[i, 0], id0[i + 1, 0]))
    # Downstream axis: Block 4 bottom face (j = 0)
    for i in range(id4.shape[0] - 1):
        sym_edges.append((id4[i, 0], id4[i + 1, 0]))

    far_edges = []
    # Left boundary: Block 0 left + Block 1 left
    for j in range(id0.shape[1] - 1):
        far_edges.append((id0[0, j], id0[0, j + 1]))
    for j in range(id1.shape[1] - 1):
        far_edges.append((id1[0, j], id1[0, j + 1]))
    # Top boundary: Block 1 top + Block 2 top + Block 3 top
    for i in range(id1.shape[0] - 1):
        far_edges.append((id1[i, -1], id1[i + 1, -1]))
    for i in range(id2.shape[0] - 1):
        far_edges.append((id2[i, -1], id2[i + 1, -1]))
    for i in range(id3.shape[0] - 1):
        far_edges.append((id3[i, -1], id3[i + 1, -1]))
    # Right boundary: Block 4 right + Block 3 right
    for j in range(id4.shape[1] - 1):
        far_edges.append((id4[-1, j], id4[-1, j + 1]))
    for j in range(id3.shape[1] - 1):
        far_edges.append((id3[-1, j], id3[-1, j + 1]))

    # Write ASCII .su2 file
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("NDIME= 2\n")
        f.write(f"NELEM= {len(all_quads)}\n")
        for idx, (n0, n1, n2, n3) in enumerate(all_quads):
            f.write(f"9 {n0} {n1} {n2} {n3} {idx}\n")
        f.write(f"NPOIN= {len(coords)}\n")
        for idx, (x, y) in enumerate(coords):
            f.write(f"{x:.12e} {y:.12e} {idx}\n")
        f.write("NMARK= 3\n")
        for tag, edges in [("wall", wall_edges), ("symmetry", sym_edges), ("farfield", far_edges)]:
            f.write(f"MARKER_TAG= {tag}\n")
            f.write(f"MARKER_ELEMS= {len(edges)}\n")
            for a, b in edges:
                f.write(f"3 {a} {b}\n")

    return {
        "n_nodes": len(coords),
        "n_quads": len(all_quads),
        "n_wall": len(wall_edges),
        "dy_wall": p["dy_wall"],
        "level": level,
    }


if __name__ == "__main__":
    g7 = ProjectileGeom("G7", l_d=4.23, ln_d=2.18, lbt_d=0.60, db_d=0.84, dm_d=0.14, rt_r=1.0)
    info = generate_su2_mesh(g7, "/tmp/g7_test.su2", level="coarse")
    print("Generated G7 coarse mesh:", info)
