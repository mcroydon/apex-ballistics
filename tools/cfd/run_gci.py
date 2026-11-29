#!/usr/bin/env python3
"""
Reusable parallel SU2 v8.6.0 axisymmetric compressible RANS (Menter SST k-omega)
runner + Roache (1998) 3-level Grid Convergence Index (GCI) verification script.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import os
import subprocess
import time
from pathlib import Path
from projectile_mesh import ProjectileGeom, generate_su2_mesh

REPO_ROOT = Path(__file__).resolve().parents[2]
SU2_BIN = REPO_ROOT / "tools" / "su2" / "bin" / "SU2_CFD"
RUNS_DIR = REPO_ROOT / "tools" / "cfd" / "runs"


def compute_reynolds(mach: float, diameter_m: float, temp_k: float = 288.15, p_pa: float = 101325.0) -> float:
    """ICAO sea-level Reynolds number based on projectile caliber D."""
    gamma = 1.4
    r_air = 287.058
    a = math.sqrt(gamma * r_air * temp_k)
    v = mach * a
    rho = p_pa / (r_air * temp_k)
    # Sutherland's law for air dynamic viscosity
    mu = 1.716e-5 * ((temp_k / 273.15) ** 1.5) * (273.15 + 110.4) / (temp_k + 110.4)
    return rho * v * diameter_m / mu


def write_su2_cfg(
    cfg_path: Path,
    mesh_path: Path,
    hist_prefix: Path,
    mach: float,
    re_d: float,
    max_iter: int = 2000,
    turb_model: str = "SST",
    conv_method: str = "ROE",
) -> None:
    """Write a robust SU2 v8.6.0 axisymmetric compressible RANS config."""
    # Transonic/subsonic benefits from slightly gentler CFL & limiter
    cfl_max = 25.0 if mach >= 1.25 else 15.0
    venkat = 0.25 if mach >= 1.0 else 0.15
    cfg = f"""% Auto-generated SU2 v8.6.0 Axisymmetric Compressible RANS Config
SOLVER= RANS
KIND_TURB_MODEL= {turb_model}
MATH_PROBLEM= DIRECT
AXISYMMETRIC= YES
RESTART_SOL= NO

MACH_NUMBER= {mach:.4f}
AOA= 0.0
SIDESLIP_ANGLE= 0.0
FREESTREAM_OPTION= TEMPERATURE_FS
FREESTREAM_TEMPERATURE= 288.15
REYNOLDS_NUMBER= {re_d:.2f}
REYNOLDS_LENGTH= 1.0
FREESTREAM_TURBULENCEINTENSITY= 0.01
FREESTREAM_TURB2LAMVISCRATIO= 10.0

REF_ORIGIN_MOMENT_X= 0.0
REF_ORIGIN_MOMENT_Y= 0.0
REF_ORIGIN_MOMENT_Z= 0.0
REF_LENGTH= 1.0
REF_AREA= 0.7853981633974483

MARKER_HEATFLUX= ( wall, 0.0 )
MARKER_SYM= ( symmetry )
MARKER_FAR= ( farfield )
MARKER_PLOTTING= ( wall )
MARKER_MONITORING= ( wall )

NUM_METHOD_GRAD= GREEN_GAUSS
CFL_NUMBER= 1.5
CFL_ADAPT= YES
CFL_ADAPT_PARAM= ( 0.4, 1.25, 0.5, {cfl_max:.1f} )
ITER= {max_iter}

LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-6
LINEAR_SOLVER_ITER= 12

CONV_NUM_METHOD_FLOW= {conv_method}
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
VENKAT_LIMITER_COEFF= {venkat:.2f}
TIME_DISCRE_FLOW= EULER_IMPLICIT

CONV_NUM_METHOD_TURB= SCALAR_UPWIND
MUSCL_TURB= NO
TIME_DISCRE_TURB= EULER_IMPLICIT

CONV_FIELD= RMS_DENSITY, DRAG
CONV_RESIDUAL_MINVAL= -7.5
CONV_CAUCHY_ELEMS= 100
CONV_CAUCHY_EPS= 1E-5
CONV_STARTITER= 150

MESH_FILENAME= {mesh_path}
MESH_FORMAT= SU2
TABULAR_FORMAT= CSV
CONV_FILENAME= {hist_prefix}
OUTPUT_FILES= ( NONE )
SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY, DRAG )
HISTORY_OUTPUT= ( ITER, RMS_RES, AERO_COEFF )
"""
    cfg_path.write_text(cfg, encoding="utf-8")


def parse_su2_history(hist_csv: Path) -> dict:
    """Extract final converged CD, RMS_Density, iterations, and trailing oscillation."""
    rows = []
    with open(hist_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {k.strip().strip('"'): v.strip() for k, v in row.items() if k}
            rows.append(cleaned)
    if not rows:
        raise RuntimeError(f"Empty SU2 history file: {hist_csv}")
    tail = rows[-50:] if len(rows) >= 50 else rows
    cd_vals = [float(r["CD"]) for r in tail]
    cd_mean = sum(cd_vals) / len(cd_vals)
    cd_std = math.sqrt(sum((v - cd_mean) ** 2 for v in cd_vals) / max(len(cd_vals) - 1, 1))
    last = rows[-1]
    return {
        "iters": int(float(last.get("Inner_Iter", len(rows)))),
        "rms_rho": float(last["rms[Rho]"]),
        "cd": cd_mean,
        "cd_last": float(last["CD"]),
        "cd_std_tail": cd_std,
    }


def run_single_case(
    geom: ProjectileGeom,
    mach: float,
    level: str = "medium",
    max_iter: int = 2000,
    tag: str = "",
) -> dict:
    """Generate mesh (cached per geom+level), run SU2_CFD, and return parsed metrics."""
    case_dir = RUNS_DIR / f"{tag}{geom.name}_{level}_M{mach:.2f}".replace(" ", "_")
    case_dir.mkdir(parents=True, exist_ok=True)

    mesh_dir = RUNS_DIR / "_meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = mesh_dir / f"{geom.name}_{level}.su2".replace(" ", "_")
    meta_path = mesh_dir / f"{geom.name}_{level}.json".replace(" ", "_")

    if not mesh_path.exists() or not meta_path.exists():
        mesh_info = generate_su2_mesh(geom, str(mesh_path), level=level)
        meta_path.write_text(json.dumps(mesh_info), encoding="utf-8")
    else:
        mesh_info = json.loads(meta_path.read_text(encoding="utf-8"))

    re_d = compute_reynolds(mach, geom.diameter_m)
    cfg_path = case_dir / "case.cfg"
    hist_prefix = case_dir / "history"
    write_su2_cfg(cfg_path, mesh_path, hist_prefix, mach, re_d, max_iter=max_iter)

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(SU2_BIN), str(cfg_path)],
        cwd=str(case_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    hist_csv = case_dir / "history.csv"
    if proc.returncode != 0 or not hist_csv.exists():
        log_tail = "\n".join(proc.stdout.splitlines()[-25:])
        raise RuntimeError(f"SU2_CFD failed for {geom.name} M={mach} ({level}):\n{log_tail}")

    parsed = parse_su2_history(hist_csv)
    return {
        "geom": geom.name,
        "level": level,
        "n_quads": mesh_info["n_quads"],
        "mach": mach,
        "re_d": re_d,
        "cd": parsed["cd"],
        "cd_last": parsed["cd_last"],
        "cd_std_tail": parsed["cd_std_tail"],
        "rms_rho": parsed["rms_rho"],
        "iters": parsed["iters"],
        "wall_s": round(elapsed, 2),
        "l_d": geom.l_d,
        "ln_d": geom.ln_d,
        "lbt_d": geom.lbt_d,
        "db_d": geom.db_d,
        "dm_d": geom.dm_d,
        "rt_r": geom.rt_r,
    }


def roache_gci(f_coarse: float, f_med: float, f_fine: float, n_coarse: int, n_med: int, n_fine: int) -> dict:
    """Roache (1998) / Celik et al. (2008, ASME JFE) 3-grid Grid Convergence Index."""
    # Effective 2D refinement ratios r = sqrt(N_fine / N_coarse)
    r21 = math.sqrt(n_fine / n_med)
    r32 = math.sqrt(n_med / n_coarse)
    e21 = f_med - f_fine
    e32 = f_coarse - f_med
    if abs(e21) < 1e-12:
        return dict(r21=r21, r32=r32, p_obs=2.0, f_ext=f_fine, gci_fine_pct=0.0, gci_med_pct=0.0, monotonic=True)

    ratio = e32 / e21
    monotonic = ratio > 0.0
    # Fixed-point solve for observed order p (Celik et al., 2008)
    s = 1.0 if ratio > 0 else -1.0
    p = 2.0
    for _ in range(50):
        q = math.log((r21 ** p - s) / (r32 ** p - s))
        p_new = abs(math.log(max(abs(ratio), 1e-6)) + q) / math.log(r21)
        p = max(0.5, min(4.0, 0.5 * p + 0.5 * p_new))

    f_ext = (r21 ** p * f_fine - f_med) / (r21 ** p - 1.0)
    ea21 = abs((f_fine - f_med) / f_fine)
    ea32 = abs((f_med - f_coarse) / f_med)
    fs = 1.25  # Safety factor for 3 grids (Roache 1998)
    gci_fine = fs * ea21 / (r21 ** p - 1.0) * 100.0
    gci_med = fs * ea32 / (r32 ** p - 1.0) * 100.0
    return {
        "r21": round(r21, 3),
        "r32": round(r32, 3),
        "p_obs": round(p, 2),
        "f_ext": round(f_ext, 5),
        "gci_fine_pct": round(gci_fine, 3),
        "gci_med_pct": round(gci_med, 3),
        "monotonic": monotonic,
    }


def main():
    # Official BRL G7 standard projectile blueprint (10-cal tangent ogive, 7.5-deg boattail)
    g7 = ProjectileGeom("BRL_G7", l_d=4.23, ln_d=2.18, lbt_d=0.60, db_d=0.842, dm_d=0.04, rt_r=1.0)
    brl_ref = {1.05: 0.404, 1.50: 0.362}

    # Pre-generate all 3 meshes serially to avoid race condition
    mesh_dir = RUNS_DIR / "_meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for lvl in ["coarse", "medium", "fine"]:
        mp = mesh_dir / f"{g7.name}_{lvl}.su2"
        info = generate_su2_mesh(g7, str(mp), level=lvl)
        (mesh_dir / f"{g7.name}_{lvl}.json").write_text(json.dumps(info), encoding="utf-8")
        print(f"Mesh {lvl:6s}: {info['n_quads']:6d} quads, dy_wall={info['dy_wall']:.1e} D")

    jobs = [(g7, m, lvl, 2200, "gci_") for m in [1.05, 1.50] for lvl in ["coarse", "medium", "fine"]]
    results = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_single_case, *j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(
                f"Done M={r['mach']:.2f} {r['level']:6s} ({r['n_quads']:5d} quads): "
                f"Cd={r['cd']:.5f} (std={r['cd_std_tail']:.2e}, rms={r['rms_rho']:.2f}, "
                f"iters={r['iters']}, {r['wall_s']:.1f}s)"
            )

    summary = {"cases": results, "gci": {}}
    print("\n=== Roache (1998) Grid Convergence Index Summary (BRL G7, SST k-omega) ===")
    for m in [1.05, 1.50]:
        by_lvl = {r["level"]: r for r in results if abs(r["mach"] - m) < 1e-3}
        gci = roache_gci(
            by_lvl["coarse"]["cd"], by_lvl["medium"]["cd"], by_lvl["fine"]["cd"],
            by_lvl["coarse"]["n_quads"], by_lvl["medium"]["n_quads"], by_lvl["fine"]["n_quads"],
        )
        ref = brl_ref[m]
        err_fine = (by_lvl["fine"]["cd"] - ref) / ref * 100.0
        err_med = (by_lvl["medium"]["cd"] - ref) / ref * 100.0
        gci["brl_g7_ref"] = ref
        gci["err_medium_pct"] = round(err_med, 2)
        gci["err_fine_pct"] = round(err_fine, 2)
        summary["gci"][f"M{m:.2f}"] = gci
        print(
            f"M={m:.2f}: Coarse={by_lvl['coarse']['cd']:.4f}, Med={by_lvl['medium']['cd']:.4f}, "
            f"Fine={by_lvl['fine']['cd']:.4f} | Ext={gci['f_ext']:.4f} | "
            f"GCI_fine={gci['gci_fine_pct']:.2f}% | BRL G7={ref:.3f} (Med err={err_med:+.2f}%, Fine err={err_fine:+.2f}%)"
        )

    out_json = REPO_ROOT / "paper" / "data" / "gci_brl_g7.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved GCI results to {out_json}")


if __name__ == "__main__":
    main()
