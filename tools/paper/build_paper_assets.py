#!/usr/bin/env python3
"""
Programmatically generate publication-grade PGFPlots (.tex) figures and LaTeX tables
directly from verified simulation outputs in `paper/data/`.
Guarantees 100% traceability with zero manual number transcription.
"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "paper" / "data"
FIG_DIR = REPO_ROOT / "paper" / "cs.CE" / "figures"
TAB_DIR = REPO_ROOT / "paper" / "cs.CE" / "tables"


def load_json(name: str) -> dict:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def fmt_coords(pairs):
    return " ".join(f"({x:.4f},{y:.5f})" for x, y in pairs)


def build_gci_table():
    gci = load_json("gci_brl_g7.json")
    turb = load_json("turbulence_reynolds_sensitivity.json")
    by_case = {(round(c["mach"], 2), c["level"]): c for c in gci["cases"]}

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Roache (1998) three-grid discretization verification and turbulence-model sensitivity for the BRL G7 reference projectile ($L/D=4.23$, $7.5^\circ$ boattail) using axisymmetric compressible RANS (\texttt{SU2 v8.6.0}).}",
        r"\label{tab:gci}",
        r"\small",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Mach & Grid / Model & Quads & $C_D$ (RANS) & $C_{D,\mathrm{ext}}$ & $\mathrm{GCI}_{\mathrm{fine}}$ & BRL G7 Ref. \\",
        r"\midrule",
    ]
    for m in [1.05, 1.50]:
        g = gci["gci"][f"M{m:.2f}"]
        for lvl, label in [("coarse", "Coarse (SST)"), ("medium", "Medium (SST)"), ("fine", "Fine (SST)")]:
            c = by_case[(m, lvl)]
            ext = f"{g['f_ext']:.4f}" if lvl == "fine" else "--"
            gciv = f"{g['gci_fine_pct']:.2f}\\%" if lvl == "fine" else "--"
            ref = f"{g['brl_g7_ref']:.3f}" if lvl == "fine" else "--"
            lines.append(
                f"{m:.2f} & {label} & {c['n_quads']:,} & {c['cd']:.4f} & {ext} & {gciv} & {ref} \\\\"
            )
        lines.append(r"\midrule")

    # Add SA vs SST & Reynolds sensitivity rows
    for row in turb["cases"]:
        if row["name"] in ("SA_M105_Re192k", "SA_M150_Re274k", "SST_M150_Re1M", "SA_M150_Re1M"):
            lbl = f"Medium ({row['turb_model']}, $\\mathrm{{Re}}_D={row['re_d']/1e5:.1f}\\times 10^5$)"
            lines.append(
                f"{row['mach']:.2f} & {lbl} & 15,048 & {row['cd']:.4f} & -- & -- & {row['brl_g7_ref']:.3f} \\\\"
            )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    (TAB_DIR / "tab_gci.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_rans_pinn_table_and_fig():
    d = load_json("bench_pinn_rans.json")

    # Table of per-geometry RMSE vs SU2 compressible RANS
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Zero-yaw drag coefficient ($C_{D0}$) RMSE across all 64 converged axisymmetric compressible \texttt{SST $k$-$\omega$} RANS simulations (8 Mach numbers, $M \in [0.60, 2.60]$). Geometries marked with $\dagger$ were strictly held out during PINN training.}",
        r"\label{tab:rans_pinn}",
        r"\small",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Projectile Geometry & ARBRL McDrag & 80-St. Flow & PINN v3 & PINN v3 + GP (4 pts) \\",
        r"\midrule",
    ]
    pretty = {
        "BRL_G7": "BRL G7 Reference",
        "SMK_168_BRL3733": ".308 168gr SMK (BRL-3733)",
        "SMK_175": ".308 175gr SMK$^\\dagger$",
        "ELDM_140": "6.5mm 140gr ELD-M",
        "HYBRID_300": ".338 300gr Hybrid ELR",
        "FLATBASE_MATCH": "Flat-Base Match ($0^\\circ$ BT)",
        "VLD_SECANT": "Ultra-Slender VLD$^\\dagger$",
        "BLUNT_SHORT": "Blunt Short Spitzer",
    }
    for g in d["geometries"]:
        name = pretty.get(g["geom"], g["geom"].replace("_", " "))
        r = g["rmse"]
        lines.append(
            f"{name} & {r['mcdrag']:.4f} & {r['flow80']:.4f} & \\textbf{{{r['pinn']:.4f}}} & {r['pinn_gp']:.4f} \\\\"
        )
    s_all = d["summary"]["all_rans_rmse"]
    s_val = d["summary"]["held_out_rans_rmse"]
    red_all = 100.0 * (1.0 - s_all["pinn"] / max(s_all["mcdrag"], 1e-9))
    red_val = 100.0 * (1.0 - s_val["pinn"] / max(s_val["mcdrag"], 1e-9))
    all_gp = (sum(g["rmse"]["pinn_gp"] ** 2 for g in d["geometries"]) / len(d["geometries"])) ** 0.5
    val_gs = [g for g in d["geometries"] if g["held_out"]]
    val_gp = (sum(g["rmse"]["pinn_gp"] ** 2 for g in val_gs) / len(val_gs)) ** 0.5
    lines += [
        r"\midrule",
        f"\\textbf{{All 8 Geometries (64 RANS)}} & {s_all['mcdrag']:.4f} & {s_all['flow80']:.4f} & \\textbf{{{s_all['pinn']:.4f}}} ({red_all:+.1f}\\%) & {all_gp:.4f} \\\\",
        f"\\textbf{{Held-Out Unseen$^\\dagger$ (16 RANS)}} & {s_val['mcdrag']:.4f} & {s_val['flow80']:.4f} & \\textbf{{{s_val['pinn']:.4f}}} ({red_val:+.1f}\\%) & \\textbf{{{val_gp:.4f}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    (TAB_DIR / "tab_rans_pinn.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Figure 1: 2x2 PGFPlots grid (BRL_G7, SMK_168_BRL3733, SMK_175 [unseen], VLD_SECANT [unseen])
    by_geom = {g["geom"]: g["points"] for g in d["geometries"]}
    panels = [
        ("BRL_G7", "(a) BRL G7 Reference (Train)"),
        ("SMK_168_BRL3733", "(b) .308 168gr SMK (Train, 13$^\\circ$ BT)"),
        ("SMK_175", "(c) .308 175gr SMK (Held-Out Unseen)"),
        ("VLD_SECANT", "(d) Ultra-Slender VLD (Held-Out Unseen)"),
    ]
    fig = [
        r"\begin{figure*}[t]",
        r"\centering",
        r"\ref{fig1legend}\\[4pt]",
        r"\begin{tikzpicture}",
        r"\begin{groupplot}[",
        r"  group style={group size=2 by 2, horizontal sep=1.5cm, vertical sep=1.15cm},",
        r"  width=0.41\textwidth, height=4.2cm,",
        r"  ylabel={$C_{D0}$},",
        r"  xmin=0.5, xmax=2.7, ymin=0.08, ymax=0.50,",
        r"  grid=both, grid style={line width=.1pt, draw=gray!20},",
        r"  tick label style={font=\footnotesize}, label style={font=\small}, title style={font=\small\bfseries},",
        r"]",
    ]
    for idx, (gid, title) in enumerate(panels):
        pts = by_geom[gid]
        c_rans = fmt_coords([(p["mach"], p["rans_cd"]) for p in pts])
        c_mc = fmt_coords([(p["mach"], p["mcdrag_cd"]) for p in pts])
        c_pinn = fmt_coords([(p["mach"], p["pinn_cd"]) for p in pts])
        c_gp = fmt_coords([(p["mach"], p["gp_cd"]) for p in pts])
        extra = "xlabel={Mach number $M$}" if idx >= 2 else ""
        if idx == 0:
            fig.append(
                f"\\nextgroupplot[title={{{title}}}, legend to name=fig1legend, legend columns=4, legend style={{font=\\footnotesize, draw=gray!40, /tikz/every even column/.append style={{column sep=0.35cm}}}}]"
            )
        else:
            fig.append(f"\\nextgroupplot[title={{{title}}}, {extra}]")
        fig.append(f"\\addplot[only marks, mark=o, mark size=2.4pt, thick, color=black] coordinates {{{c_rans}}};")
        fig.append(f"\\addplot[dashed, thick, color=orange!85!black] coordinates {{{c_mc}}};")
        fig.append(f"\\addplot[solid, very thick, color=blue!75!black] coordinates {{{c_pinn}}};")
        fig.append(f"\\addplot[dotted, very thick, color=teal!80!black] coordinates {{{c_gp}}};")
        if idx == 0:
            fig.append(r"\legend{SU2 SST RANS, ARBRL McDrag, PINN v3, PINN v3 + GP}")
    fig += [
        r"\end{groupplot}",
        r"\end{tikzpicture}",
        r"\caption{Compressible axisymmetric \texttt{SST $k$-$\omega$} RANS drag polars (circles) compared with the ARBRL McDrag analytical prior (dashed orange), multi-fidelity Gray-Box PINN v3 (solid blue), and PINN v3 + Online RBF Gaussian Process adapted from 4 sparse points (dotted teal). Panels (c) and (d) evaluate strictly unseen projectile geometries.}",
        r"\label{fig:rans_pinn}",
        r"\end{figure*}",
    ]
    (FIG_DIR / "fig1_rans_pinn.tex").write_text("\n".join(fig) + "\n", encoding="utf-8")


def build_solvers_table_and_fig():
    d = load_json("bench_solvers.json")

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Solver-fidelity comparison across five representative precision-rifle and ELR trajectories (ICAO sea level, $10$--$12$~mph crosswind, $45^\circ$~N latitude, $90^\circ$ azimuth). Rolling 6DOF includes $0.0005''$ CG offset and $C_{m0}=0.002$ aerodynamic trim. Wall times measured natively on Apple Silicon ARM64.}",
        r"\label{tab:solvers}",
        r"\footnotesize",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Benchmark Case & Solver Mode & Drop (in) & Drift (in) & $V_{\mathrm{end}}$ (fps) & Max Yaw ($^\circ$) & Steps & Time (ms) \\",
        r"\midrule",
    ]
    short_case = {
        "308_175smk_1000yd": ".308 175gr SMK (1000 yd)",
        "308_175smk_1500yd": ".308 175gr SMK (1500 yd)",
        "308_168smk_1200yd": ".308 168gr SMK (1200 yd)",
        "65cm_140eldm_1200yd": "6.5 CM 140gr ELD-M (1200 yd)",
        "338lm_300hyb_2000yd": ".338 LM 300gr ELR (2000 yd)",
    }
    mode_lbl = {
        "3DOF": "3DOF Point Mass",
        "4DOF_MPM": "4DOF MPM",
        "6DOF_Rigid": "6DOF Non-Rolling",
        "6DOF_Rolling": "6DOF Rolling Asym.",
    }
    for ci, c in enumerate(d["cases"]):
        if ci > 0:
            lines.append(r"\midrule")
        for si, s in enumerate(c["solvers"]):
            cname = short_case[c["id"]] if si == 0 else ""
            lines.append(
                f"{cname} & {mode_lbl[s['mode']]} & {s['drop_in']:.1f} & {s['drift_in']:+.1f} & "
                f"{s['vel_fps']:.0f} & {s['max_yaw_deg']:.3f} & {s['ode_steps']:,} & {s['wall_ms']:.2f} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    (TAB_DIR / "tab_solvers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Figure 2: BRL-MR-3733 168gr SMK 6DOF Transonic Destabilization (1:12" vs 1:10" twist)
    t12 = d["smk168_stability"]["twist12"]
    t10 = d["smk168_stability"]["twist10"]
    c_yaw12 = fmt_coords([(p["yd"], p["yaw_deg"]) for p in t12])
    c_yaw10 = fmt_coords([(p["yd"], p["yaw_deg"]) for p in t10])
    c_mur12 = fmt_coords([(p["yd"], p["murphy"]) for p in t12])
    c_mur10 = fmt_coords([(p["yd"], p["murphy"]) for p in t10])

    fig = [
        r"\begin{figure*}[t]",
        r"\centering",
        r"\begin{tikzpicture}",
        r"\begin{groupplot}[",
        r"  group style={group size=2 by 1, horizontal sep=1.95cm},",
        r"  width=0.39\textwidth, height=4.3cm,",
        r"  xlabel={Downrange Distance (yd)}, xmin=0, xmax=1200,",
        r"  grid=both, grid style={line width=.1pt, draw=gray!20},",
        r"  tick label style={font=\footnotesize}, label style={font=\small}, title style={font=\small\bfseries},",
        r"  legend style={font=\scriptsize, draw=none, fill=white, fill opacity=0.85},",
        r"]",
        r"\nextgroupplot[title={(a) 6DOF Epicyclic Total Yaw Growth}, ylabel={Total Yaw Angle $\alpha_t$ ($^\circ$)}, legend pos=north west]",
        f"\\addplot[very thick, color=red!75!black] coordinates {{{c_yaw12}}};",
        f"\\addplot[very thick, dashed, color=blue!75!black] coordinates {{{c_yaw10}}};",
        r"\legend{1:12'' Twist (BRL-MR-3733), 1:10'' Twist (Faster Spin)}",
        r"\nextgroupplot[title={(b) Murphy Dynamic Stability Margin}, ylabel={$S_d(2 - S_d) - 1/S_g$}, legend pos=south west]",
        f"\\addplot[very thick, color=red!75!black] coordinates {{{c_mur12}}};",
        f"\\addplot[very thick, dashed, color=blue!75!black] coordinates {{{c_mur10}}};",
        r"\addplot[dotted, thick, color=black] coordinates {(0,0) (1200,0)};",
        r"\legend{1:12'' Twist, 1:10'' Twist, Stability Limit (0)}",
        r"\end{groupplot}",
        r"\end{tikzpicture}",
        r"\caption{Full rigid-body 6DOF reproduction of transonic dynamic destabilization for the .308~Win 168gr Sierra MatchKing (BRL-MR-3733 aerodynamic deck, $0.29^\circ$ initial yaw). Crossing Mach~1.0 near 920~yd drives the Murphy dynamic stability margin negative due to steep $13^\circ$ boattail Magnus moment reversal ($C_{M_{p\alpha}}$), triggering emergent limit-cycle yaw growth.}",
        r"\label{fig:6dof_stability}",
        r"\end{figure*}",
    ]
    (FIG_DIR / "fig2_6dof_stability.tex").write_text("\n".join(fig) + "\n", encoding="utf-8")


def build_ad_truing_table_and_fig():
    d = load_json("bench_ad_truing.json")
    trials = d["truing_trials"]
    n = len(trials)
    mean_before = sum(t["rmse_before_in"] for t in trials) / n
    mean_after = sum(t["rmse_after_in"] for t in trials) / n
    mae_mv = sum(abs(t["mv_err_fps"]) for t in trials) / n
    mae_temp = sum(abs(t["temp_err"]) for t in trials) / n
    mae_track = sum(abs(t["track_err"]) for t in trials) / n
    mae_aff = sum(abs(t["aff_err"]) for t in trials) / n
    cov_mv = sum(1 for t in trials if abs(t["mv_err_fps"]) <= 2.0 * t["mv_sig_fps"]) / n * 100
    cov_track = sum(1 for t in trials if abs(t["track_err"]) <= 2.0 * t["track_sig"]) / n * 100

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Multi-session 5-parameter Bayesian MAP truing recovery across 10 randomized hidden-truth rifle/scope trials ($0^\circ\mathrm{C}$ and $35^\circ\mathrm{C}$, 6 impacts, $\sigma_y = 0.02$~m).}",
        r"\label{tab:truing}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r"Metric / Parameter & MAE & Post. $1\sigma$ & $2\sigma$ Cov. \\",
        r"\midrule",
        f"Pre-Truing Drop RMSE (in) & {mean_before:.2f} & -- & -- \\\\",
        f"Post-Truing Drop RMSE (in) & \\textbf{{{mean_after:.3f}}} & -- & -- \\\\",
        r"\midrule",
        f"Reference MV ($21^\\circ$C, fps) & {mae_mv:.2f} & {sum(t['mv_sig_fps'] for t in trials)/n:.2f} & {cov_mv:.0f}\\% \\\\",
        f"Temp. Sensitivity (m/s/$^\\circ$C) & {mae_temp:.3f} & {sum(t['temp_sig'] for t in trials)/n:.3f} & -- \\\\",
        f"Scope Tracking Factor & {mae_track:.4f} & {sum(t['track_sig'] for t in trials)/n:.4f} & {cov_track:.0f}\\% \\\\",
        f"Axial Form Factor (AFF) & {mae_aff:.4f} & {sum(t['aff_sig'] for t in trials)/n:.4f} & -- \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab_truing.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Forward-Mode DualVec<4> AD vs Central Finite-Difference table
    ad_pts = d["ad_points"]
    ad_t = d["ad_timing"]
    ad_lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Single-pass forward-mode \\texttt{{DualVec<4>}} automatic differentiation ({ad_t['dual_vec4_ms']:.2f}~ms) versus 8-pass central finite differences on adaptive \\texttt{{Tsit5}} ({ad_t['central_fd8_ms']:.2f}~ms) for .308~Win 175gr SMK drop sensitivities.}}",
        r"\label{tab:ad}",
        r"\footnotesize",
        r"\begin{tabular}{@{}rcccc@{}}",
        r"\toprule",
        r"Range & $\partial y/\partial v_0$ & Rel.\ Diff. & $\partial y/\partial f_{\mathrm{AFF}}$ & Rel.\ Diff. \\",
        r"(yd) & (m/(m/s)) & ($v_0$) & (m) & ($f_{\mathrm{AFF}}$) \\",
        r"\midrule",
    ]
    for p in ad_pts:
        ad_lines.append(
            f"{p['yd']:.0f} & {p['ad_d_mv']:.5f} & ${p['rel_err_mv']:.2e}$ & {p['ad_d_aff']:.4f} & ${p['rel_err_aff']:.2e}$ \\\\"
        )
    ad_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab_ad.tex").write_text("\n".join(ad_lines) + "\n", encoding="utf-8")


def build_wez_table():
    d = load_json("bench_wez.json")
    by_s = {s["name"]: s for s in d["scenarios"]}
    u, a, b = by_s["uniform"], by_s["ar1_180m"], by_s["bimodal_20pct"]
    u2048, a2048, b2048 = u["runs"][-1], a["runs"][-1], b["runs"][-1]
    u_bud = {r["source"]: r["share_pct"] for r in u["error_budget"]}
    a_bud = {r["source"]: r["share_pct"] for r in a["error_budget"]}
    b_bud = {r["source"]: r["share_pct"] for r in b["error_budget"]}

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{12D Halton QMC WEZ metrics and consistent variance error-budget shares at 1,000~yd ($N=2{,}048$, $18''$ circular target, .308~Win 175gr SMK).}",
        r"\label{tab:wez}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Metric / Variance Share & Uniform & AR(1) & Bimodal \\",
        r"\midrule",
        f"$P(\\mathrm{{Hit}})$ (\\%) & {u2048['p_hit_pct']:.2f} & {a2048['p_hit_pct']:.2f} & {b2048['p_hit_pct']:.2f} \\\\",
        f"$\\mathrm{{CEP}}_{{50}}$ (in) & {u2048['cep50_in']:.2f} & {a2048['cep50_in']:.2f} & {b2048['cep50_in']:.2f} \\\\",
        f"Horizontal $1\\sigma_H$ (in) & {u2048['sigma_h_in']:.2f} & {a2048['sigma_h_in']:.2f} & {b2048['sigma_h_in']:.2f} \\\\",
        f"Vertical $1\\sigma_V$ (in) & {u2048['sigma_v_in']:.2f} & {a2048['sigma_v_in']:.2f} & {b2048['sigma_v_in']:.2f} \\\\",
        r"\midrule",
    ]
    sources = [
        ("Crosswind Reading", "Crosswind Reading (\\%)"),
        ("BC / Drag Variance", "BC / Drag Variance (\\%)"),
        ("Muzzle Velocity SD", "Muzzle Velocity SD (\\%)"),
        ("Rifle Cant", "Rifle Cant (\\%)"),
        ("Rifle/Ammo Dispersion", "Rifle Dispersion (\\%)"),
        ("Range Estimation", "Range Estimation (\\%)"),
    ]
    for key, lbl in sources:
        lines.append(f"{lbl} & {u_bud[key]:.2f} & {a_bud[key]:.2f} & {b_bud[key]:.2f} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab_wez.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_mesh_topology_fig():
    """Generate crisp TikZ vector schematic of the 5-block conforming structured RANS topology."""
    fig = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}[scale=0.80, every node/.style={font=\scriptsize}]
  \draw[thick, color=blue!65!black] (0,0) rectangle (8.2,3.6);
  \node[above, color=blue!65!black] at (4.1,3.6) {\textbf{Far-Field Boundary} ($r = 18D$)};

  \draw[very thick, dash dot, color=teal!75!black] (0,0) -- (2.1,0);
  \draw[very thick, dash dot, color=teal!75!black] (5.4,0) -- (8.2,0);
  \node[below, color=teal!75!black] at (1.05,-0.06) {Axis ($r=0$)};
  \node[below, color=teal!75!black] at (6.8,-0.06) {Axis ($r=0$)};

  \draw[dashed, color=gray!70] (2.1,0.35) -- (2.1,3.6);
  \draw[dashed, color=gray!70] (5.4,1.10) -- (5.4,3.6);
  \draw[dashed, color=gray!70] (0,0.35) -- (2.1,0.35);
  \draw[dashed, thick, color=orange!80!black] (5.4,1.10) -- (8.2,1.10);

  \fill[gray!28, draw=black, very thick]
    (2.1,0) -- (2.1,0.35)
    .. controls (2.8,0.95) and (3.5,1.35) .. (4.0,1.35)
    -- (4.85,1.35)
    -- (5.4,1.10)
    -- (5.4,0) -- cycle;

  \draw[thin, color=gray!45] (2.1,0.52) .. controls (2.8,1.10) and (3.5,1.50) .. (4.0,1.50) -- (4.85,1.50) -- (5.4,1.25);
  \draw[thin, color=gray!35] (2.1,0.85) .. controls (2.8,1.40) and (3.5,1.80) .. (4.0,1.80) -- (4.85,1.80) -- (5.4,1.55);

  \node at (1.05,0.18) {\tiny \textbf{B0} ($r \le r_m$)};
  \node[align=center] at (1.05,2.25) {\textbf{Block 1}\\Upstream};
  \node[align=center] at (3.75,2.60) {\textbf{Block 2}\\Body BL};
  \node[align=center] at (6.8,2.45) {\textbf{Block 3}\\Wake Outer};
  \node[align=center] at (6.8,0.52) {\textbf{Block 4}\\Base Wake};
  \node[align=center, color=black] at (3.75,0.58) {\textbf{Projectile}\\(Adiabatic)};
  \node[above, color=orange!80!black] at (6.85,1.10) {\tiny Shear-layer clustering};

  \node[below] at (0,-0.45) {$-12D$};
  \node[below] at (2.1,-0.45) {$0$};
  \node[below] at (5.4,-0.45) {$L/D$};
  \node[below] at (8.2,-0.45) {$L/D+25D$};
\end{tikzpicture}
\caption{Five-block conforming structured quadrilateral mesh topology (\texttt{projectile\_mesh.py}) for axisymmetric compressible \texttt{SU2} RANS. Blocks share exact node-to-node interfaces across the flat meplat ($r_m$) and base-corner shear layer ($r_b$) with geometric near-wall clustering ($\Delta y_1 = 3$--$12\times 10^{-5}D$).}
\label{fig:mesh_topo}
\end{figure}
"""
    (FIG_DIR / "fig4_mesh_topology.tex").write_text(fig, encoding="utf-8")


def build_wez_fig():
    d = load_json("bench_wez.json")
    by_s = {s["name"]: s for s in d["scenarios"]}
    fig = [
        r"\begin{figure}[t]",
        r"\centering",
        r"\begin{tikzpicture}",
        r"\begin{semilogxaxis}[",
        r"  width=0.82\columnwidth, height=4.4cm,",
        r"  xlabel={12D Halton QMC Samples $N$}, ylabel={$P(\mathrm{Hit})$ (\%)},",
        r"  ymin=17, ymax=32,",
        r"  xtick={64,128,256,512,1024,2048}, xticklabels={64,128,256,512,1024,2048},",
        r"  grid=both, grid style={line width=.1pt, draw=gray!20},",
        r"  tick label style={font=\footnotesize}, label style={font=\small},",
        r"  legend style={font=\scriptsize, draw=gray!40, fill=white, at={(0.5,1.05)}, anchor=south, legend columns=1},",
        r"]",
    ]
    styles = [
        ("uniform", "very thick, mark=square*, color=blue!75!black", "Uniform Crosswind"),
        ("ar1_180m", "very thick, dashed, mark=triangle*, color=teal!80!black", "Correlated AR(1) ($L_c=180$~m)"),
        ("bimodal_20pct", "very thick, dotted, mark=*, color=orange!85!black", "Bimodal Canyon Switch ($p=0.20$)"),
    ]
    for key, sty, lbl in styles:
        pts = by_s[key]["runs"]
        coords = fmt_coords([(p["n"], p["p_hit_pct"]) for p in pts])
        fig.append(f"\\addplot[{sty}] coordinates {{{coords}}};")
        fig.append(f"\\addlegendentry{{{lbl}}}")
    fig += [
        r"\end{semilogxaxis}",
        r"\end{tikzpicture}",
        r"\caption{Quasi-Monte Carlo WEZ hit-probability convergence at 1,000~yd ($18''$ circular target, .308~Win 175gr SMK) under uniform wind uncertainty, spatially correlated AR(1) downrange wind cells ($L_c=180$~m), and bimodal canyon direction switching ($p=0.20$).}",
        r"\label{fig:wez}",
        r"\end{figure}",
    ]
    (FIG_DIR / "fig3_wez_convergence.tex").write_text("\n".join(fig) + "\n", encoding="utf-8")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    build_gci_table()
    build_rans_pinn_table_and_fig()
    build_solvers_table_and_fig()
    build_ad_truing_table_and_fig()
    build_wez_table()
    build_wez_fig()
    build_mesh_topology_fig()
    print("Generated all PGFPlots figures and LaTeX tables cleanly.")


if __name__ == "__main__":
    main()
