#!/usr/bin/env python3
"""
64-case axisymmetric compressible Navier-Stokes RANS campaign (SU2 v8.6.0, Menter SST k-omega)
spanning 8 diverse projectile geometries x 8 Mach numbers (M = 0.60 .. 2.60).
Executes in parallel across 8 CPU cores with incremental CSV checkpointing.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from projectile_mesh import ProjectileGeom, generate_su2_mesh
from run_gci import REPO_ROOT, RUNS_DIR, run_single_case

GEOMETRIES = [
    ProjectileGeom("BRL_G7",         l_d=4.230, ln_d=2.180, lbt_d=0.600, db_d=0.842, dm_d=0.040, rt_r=1.00, diameter_m=0.0078232),
    ProjectileGeom("SMK_168_BRL3733",l_d=3.945, ln_d=2.050, lbt_d=0.520, db_d=0.760, dm_d=0.200, rt_r=0.85, diameter_m=0.0078232),
    ProjectileGeom("SMK_175",        l_d=4.026, ln_d=2.130, lbt_d=0.600, db_d=0.838, dm_d=0.220, rt_r=0.85, diameter_m=0.0078232),
    ProjectileGeom("ELDM_140",       l_d=5.246, ln_d=2.990, lbt_d=0.795, db_d=0.811, dm_d=0.120, rt_r=0.65, diameter_m=0.0067056),
    ProjectileGeom("HYBRID_300",     l_d=5.370, ln_d=3.050, lbt_d=0.799, db_d=0.811, dm_d=0.190, rt_r=0.72, diameter_m=0.0085852),
    ProjectileGeom("FLATBASE_MATCH", l_d=3.600, ln_d=1.800, lbt_d=0.000, db_d=1.000, dm_d=0.180, rt_r=0.90, diameter_m=0.0078232),
    ProjectileGeom("VLD_SECANT",     l_d=5.500, ln_d=3.100, lbt_d=0.750, db_d=0.780, dm_d=0.080, rt_r=0.50, diameter_m=0.0078232),
    ProjectileGeom("BLUNT_SHORT",    l_d=3.350, ln_d=1.600, lbt_d=0.450, db_d=0.860, dm_d=0.260, rt_r=1.00, diameter_m=0.0078232),
]

MACHS = [0.60, 0.85, 0.96, 1.05, 1.25, 1.50, 2.00, 2.60]

CSV_FIELDS = [
    "geom", "level", "n_quads", "mach", "re_d", "cd", "cd_last", "cd_std_tail",
    "rms_rho", "iters", "wall_s", "l_d", "ln_d", "lbt_d", "db_d", "dm_d", "rt_r",
]


def main():
    level = "medium"
    max_iter = 1400
    out_csv = REPO_ROOT / "paper" / "data" / "rans_dataset.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # Pre-generate all 8 meshes serially
    mesh_dir = RUNS_DIR / "_meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for g in GEOMETRIES:
        mp = mesh_dir / f"{g.name}_{level}.su2"
        meta = mesh_dir / f"{g.name}_{level}.json"
        if not mp.exists() or not meta.exists():
            info = generate_su2_mesh(g, str(mp), level=level)
            meta.write_text(json.dumps(info), encoding="utf-8")
            print(f"Generated mesh {g.name:16s}: {info['n_quads']:6d} quads", flush=True)

    # Load already-completed cases if resuming
    existing = {}
    if out_csv.exists():
        with open(out_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing[(row["geom"], round(float(row["mach"]), 2))] = row

    jobs = []
    for g in GEOMETRIES:
        for m in MACHS:
            if (g.name, round(m, 2)) not in existing:
                jobs.append((g, m))

    print(f"Launching {len(jobs)} SU2 SST k-omega RANS cases across 8 workers (existing: {len(existing)})...", flush=True)
    t_start = time.perf_counter()
    completed = list(existing.values())

    def flush_csv():
        completed.sort(key=lambda r: (r["geom"], float(r["mach"])))
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            for r in completed:
                w.writerow({k: r[k] for k in CSV_FIELDS})

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {
            ex.submit(run_single_case, g, m, level, max_iter, "camp_"): (g.name, m)
            for g, m in jobs
        }
        done_count = len(existing)
        total = len(GEOMETRIES) * len(MACHS)
        for fut in as_completed(futs):
            gname, m = futs[fut]
            try:
                res = fut.result()
                completed.append(res)
                done_count += 1
                flush_csv()
                print(
                    f"[{done_count:2d}/{total}] {gname:15s} M={m:4.2f} -> Cd={res['cd']:.5f} "
                    f"(std={res['cd_std_tail']:.1e}, rms={res['rms_rho']:5.2f}, {res['wall_s']:5.1f}s)",
                    flush=True,
                )
            except Exception as e:
                print(f"[FAIL] {gname} M={m:.2f}: {e}", flush=True)

    elapsed = time.perf_counter() - t_start
    print(f"\nCampaign complete: {len(completed)}/{len(GEOMETRIES)*len(MACHS)} converged in {elapsed/60.0:.1f} min -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
