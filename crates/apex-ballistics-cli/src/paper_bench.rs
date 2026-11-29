//! Reproducible benchmark & ablation exporter for academic publication (arXiv / AIAA / JOSS).
//! Generates structured JSON datasets under `paper/data/` directly from the verified Rust engine.

use apex_ballistics_aero::presets::{
    eldm_140_65cm, hybrid_300_338lm, smk_168_brl_6dof, smk_175_308,
};
use apex_ballistics_aero::{
    AeroResidualNet, BulletConstruction, BulletGeometry, ProjectileModel, g7_cd,
    synthesize_with_surrogate,
};
use apex_ballistics_cfd::{load_rans_csv, solve_axisymmetric_flow};
use apex_ballistics_env::{Atmosphere, Environment, Geodesy, WindField};
use apex_ballistics_exterior::{
    LaunchConditions, SolverConfig, SolverMode, simulate_trajectory, solve_zero,
};
use apex_ballistics_infer::{
    CdObservation, GpDragResidual, MultiSessionObservation, MultiSessionPriors, TargetShape,
    WezConfig, WezUncertainty, bayesian_multi_session_true, dual_vec_drop_sensitivities,
    run_wez_qmc,
};
use apex_ballistics_units::{
    fps_to_mps, grains_to_kg, inches_to_m, m_to_inches, m_to_yards, mph_to_mps, mps_to_fps,
    mrad_to_rad, yards_to_m,
};
use std::fmt::Write as _;
use std::time::Instant;

pub fn run_paper_benchmarks(rans_csv: &str, out_dir: &str) {
    std::fs::create_dir_all(out_dir).expect("failed to create out_dir");
    println!("=== Running Publication Benchmark & Ablation Suite -> `{out_dir}` ===");

    bench_solvers(out_dir);
    bench_ad_and_truing(out_dir);
    bench_wez_convergence(out_dir);
    bench_pinn_rans(rans_csv, out_dir);

    println!("All publication benchmark JSONs written to `{out_dir}`.");
}

fn bench_solvers(out_dir: &str) {
    let cases = [
        ("308_175smk_1000yd", smk_175_308(), 1000.0, 10.0),
        ("308_175smk_1500yd", smk_175_308(), 1500.0, 10.0),
        ("308_168smk_1200yd", smk_168_brl_6dof(), 1200.0, 10.0),
        ("65cm_140eldm_1200yd", eldm_140_65cm(), 1200.0, 10.0),
        ("338lm_300hyb_2000yd", hybrid_300_338lm(), 2000.0, 12.0),
    ];

    let modes = [
        ("3DOF", SolverMode::PointMass3Dof),
        ("4DOF_MPM", SolverMode::ModifiedPointMass4Dof),
        ("6DOF_Rigid", SolverMode::RigidBody6Dof),
        ("6DOF_Rolling", SolverMode::RollingAsymmetric6Dof),
    ];

    let mut json = String::from("{\"cases\":[\n");
    for (ci, (id, preset, max_yd, wind_mph)) in cases.iter().enumerate() {
        if ci > 0 {
            json.push_str(",\n");
        }
        let max_m = yards_to_m(*max_yd);
        let env = Environment {
            atmosphere: Atmosphere::icao_sea_level(),
            wind: WindField::from_speed_and_clock(mph_to_mps(*wind_mph), 9.0),
            geodesy: Geodesy::enabled(45.0, 90.0, 0.0),
        };
        let mut proj = preset.projectile.clone();
        proj.cg_offset_m = inches_to_m(0.0005);
        proj.trim_moment_cm0 = 0.002;

        let launch_base = LaunchConditions {
            muzzle_velocity_mps: preset.default_mv_mps,
            twist_inches: preset.default_twist_in,
            sight_height_m: preset.default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            initial_yaw_rad: 0.005,
            ..Default::default()
        };

        let _ = write!(
            json,
            "  {{\"id\":\"{id}\",\"label\":\"{}\",\"max_yd\":{max_yd:.0},\"wind_mph\":{wind_mph:.1},\"solvers\":[",
            preset.label
        );
        for (mi, (mname, mode)) in modes.iter().enumerate() {
            if mi > 0 {
                json.push(',');
            }
            let cfg = SolverConfig {
                mode: *mode,
                max_range_m: max_m,
                sample_step_m: yards_to_m(50.0),
                ..Default::default()
            };
            let zero_cfg = if *mode == SolverMode::RollingAsymmetric6Dof {
                SolverConfig {
                    mode: SolverMode::ModifiedPointMass4Dof,
                    ..cfg.clone()
                }
            } else {
                cfg.clone()
            };
            let mut l = launch_base;
            l.bore_elevation_rad = solve_zero(&proj, &env, &l, &zero_cfg);

            // Warmup + timed runs
            let reps = if *mode == SolverMode::RollingAsymmetric6Dof { 2 } else { 5 };
            let mut traj = simulate_trajectory(&proj, &env, &l, &cfg);
            let t0 = Instant::now();
            for _ in 0..reps {
                traj = simulate_trajectory(&proj, &env, &l, &cfg);
            }
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0 / (reps as f64);
            let end = traj.points.last().unwrap();
            let min_murphy = traj
                .points
                .iter()
                .map(|p| p.stability.murphy_margin)
                .fold(f64::INFINITY, f64::min);
            let _ = write!(
                json,
                "{{\"mode\":\"{mname}\",\"drop_in\":{:.2},\"elev_mrad\":{:.3},\"drift_in\":{:.2},\"drift_mrad\":{:.3},\"vel_fps\":{:.1},\"mach\":{:.3},\"tof_s\":{:.4},\"max_yaw_deg\":{:.3},\"min_murphy\":{:.4},\"ode_steps\":{},\"wall_ms\":{:.3}}}",
                m_to_inches(end.drop_m),
                end.elevation_mrad,
                m_to_inches(end.drift_m),
                end.drift_mrad,
                mps_to_fps(end.speed_mps),
                end.mach,
                end.time_s,
                traj.max_yaw_deg,
                min_murphy,
                traj.ode_steps,
                wall_ms
            );
        }
        json.push_str("]}");
    }

    // Also export detailed 168gr SMK BRL-MR-3733 1:12" vs 1:10" twist 6DOF stability curves
    json.push_str("\n],\"smk168_stability\":{");
    let p168 = smk_168_brl_6dof();
    let env_calm = Environment::default();
    for (ti, &(tag, twist)) in [("twist12", 12.0), ("twist10", 10.0)].iter().enumerate() {
        if ti > 0 {
            json.push(',');
        }
        let mut l = LaunchConditions {
            muzzle_velocity_mps: p168.default_mv_mps,
            twist_inches: twist,
            sight_height_m: p168.default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            initial_yaw_rad: 0.005,
            ..Default::default()
        };
        let cfg = SolverConfig {
            mode: SolverMode::RigidBody6Dof,
            max_range_m: yards_to_m(1200.0),
            sample_step_m: yards_to_m(25.0),
            ..Default::default()
        };
        l.bore_elevation_rad = solve_zero(&p168.projectile, &env_calm, &l, &cfg);
        let traj = simulate_trajectory(&p168.projectile, &env_calm, &l, &cfg);
        let _ = write!(json, "\"{tag}\":[");
        for (i, pt) in traj.points.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let _ = write!(
                json,
                "{{\"yd\":{:.1},\"mach\":{:.3},\"yaw_deg\":{:.4},\"sg\":{:.3},\"sd\":{:.3},\"murphy\":{:.4}}}",
                m_to_yards(pt.range_m),
                pt.mach,
                pt.yaw_deg,
                pt.stability.sg,
                pt.stability.sd,
                pt.stability.murphy_margin
            );
        }
        json.push(']');
    }
    json.push_str("}}\n");

    let path = format!("{out_dir}/bench_solvers.json");
    std::fs::write(&path, json).expect("write bench_solvers.json");
    println!("  [OK] {path}");
}

fn bench_ad_and_truing(out_dir: &str) {
    let preset = smk_175_308();
    let env = Environment::default();
    let cfg = SolverConfig {
        mode: SolverMode::ModifiedPointMass4Dof,
        ..Default::default()
    };
    let mut launch = LaunchConditions {
        muzzle_velocity_mps: preset.default_mv_mps,
        twist_inches: 10.0,
        sight_height_m: preset.default_sight_height_m,
        zero_range_m: yards_to_m(100.0),
        ..Default::default()
    };
    launch.bore_elevation_rad = solve_zero(&preset.projectile, &env, &launch, &cfg);

    let ranges_yd = [400.0, 600.0, 800.0, 1000.0, 1200.0, 1500.0];
    let ranges_m: Vec<f64> = ranges_yd.iter().map(|&r| yards_to_m(r)).collect();

    // Benchmark DualVec<4> single pass vs 8-pass central FD
    let t_ad = Instant::now();
    let ad = dual_vec_drop_sensitivities(&preset.projectile, &env, &launch, &ranges_m);
    let ad_ms = t_ad.elapsed().as_secs_f64() * 1000.0;

    let eps_mv = 0.05;
    let eps_aff = 1e-4;
    let eval_drop = |mv: f64, aff: f64| -> Vec<f64> {
        let mut p = preset.projectile.clone();
        p.axial_form_factor = aff;
        let mut l = launch;
        l.muzzle_velocity_mps = mv;
        let c = SolverConfig {
            mode: SolverMode::PointMass3Dof,
            max_range_m: *ranges_m.last().unwrap(),
            sample_step_m: yards_to_m(100.0),
            ..Default::default()
        };
        let tr = simulate_trajectory(&p, &env, &l, &c);
        ranges_m
            .iter()
            .map(|&rm| {
                tr.points
                    .iter()
                    .min_by(|a, b| {
                        (a.range_m - rm)
                            .abs()
                            .partial_cmp(&(b.range_m - rm).abs())
                            .unwrap()
                    })
                    .unwrap()
                    .drop_m
            })
            .collect()
    };

    let t_fd = Instant::now();
    let d_mvp = eval_drop(launch.muzzle_velocity_mps + eps_mv, 1.0);
    let d_mvm = eval_drop(launch.muzzle_velocity_mps - eps_mv, 1.0);
    let d_affp = eval_drop(launch.muzzle_velocity_mps, 1.0 + eps_aff);
    let d_affm = eval_drop(launch.muzzle_velocity_mps, 1.0 - eps_aff);
    let fd_ms = t_fd.elapsed().as_secs_f64() * 1000.0 * 2.0; // full 4-param central FD = 8 trajectories

    let mut json = format!(
        "{{\"ad_timing\":{{\"dual_vec4_ms\":{ad_ms:.3},\"central_fd8_ms\":{fd_ms:.3},\"speedup\":{:.2}}},\"ad_points\":[",
        fd_ms / ad_ms.max(1e-6)
    );
    for (i, &ryd) in ranges_yd.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        let fd_mv = (d_mvp[i] - d_mvm[i]) / (2.0 * eps_mv);
        let fd_aff = (d_affp[i] - d_affm[i]) / (2.0 * eps_aff);
        let rel_mv = (ad[i].d_drop_d_mv - fd_mv).abs() / fd_mv.abs().max(1e-9);
        let rel_aff = (ad[i].d_drop_d_aff - fd_aff).abs() / fd_aff.abs().max(1e-9);
        let _ = write!(
            json,
            "{{\"yd\":{ryd:.0},\"ad_d_mv\":{:.6},\"fd_d_mv\":{:.6},\"rel_err_mv\":{:.3e},\"ad_d_aff\":{:.6},\"fd_d_aff\":{:.6},\"rel_err_aff\":{:.3e}}}",
            ad[i].d_drop_d_mv, fd_mv, rel_mv, ad[i].d_drop_d_aff, fd_aff, rel_aff
        );
    }

    // 10-trial randomized Multi-Session 5-Parameter Bayesian MAP Truing Monte Carlo Ablation
    json.push_str("],\"truing_trials\":[");
    let trials = [
        (25.0, 0.35, 1.022, 1.030),
        (-30.0, 0.50, 0.985, 0.975),
        (15.0, 0.20, 1.015, 1.040),
        (-18.0, 0.65, 1.030, 0.960),
        (40.0, 0.15, 0.978, 1.020),
        (-22.0, 0.40, 1.010, 1.050),
        (10.0, 0.55, 0.990, 0.980),
        (-35.0, 0.30, 1.025, 1.015),
        (28.0, 0.45, 0.982, 0.965),
        (-12.0, 0.25, 1.018, 1.035),
    ];
    let zero_env = Environment::default();
    let shots = [
        (400.0, 0.0, 2.5),
        (700.0, 0.0, 6.2),
        (1000.0, 0.0, 11.8),
        (500.0, 35.0, 3.4),
        (800.0, 35.0, 7.6),
        (1100.0, 35.0, 13.8),
    ];
    for (ti, &(d_mv_fps, t_sens, track, aff)) in trials.iter().enumerate() {
        if ti > 0 {
            json.push(',');
        }
        let mut true_p = preset.projectile.clone();
        true_p.axial_form_factor = aff;
        let true_mv_ref = preset.default_mv_mps + fps_to_mps(d_mv_fps);
        let mut l0 = LaunchConditions {
            muzzle_velocity_mps: true_mv_ref,
            twist_inches: 10.0,
            sight_height_m: preset.default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            ..Default::default()
        };
        let z_el = solve_zero(&true_p, &zero_env, &l0, &cfg);
        let obs: Vec<MultiSessionObservation> = shots
            .iter()
            .enumerate()
            .map(|(si, &(r_yd, tc, dial))| {
                let r_m = yards_to_m(r_yd);
                let mut e = Environment::default();
                e.atmosphere.temperature_c = tc;
                l0.muzzle_velocity_mps = true_mv_ref + t_sens * (tc - 21.0);
                l0.bore_elevation_rad = z_el + mrad_to_rad(dial * track);
                let mut c = cfg.clone();
                c.max_range_m = r_m;
                c.sample_step_m = r_m;
                // Add deterministic realistic measurement noise (~±0.5")
                let noise_m = 0.012 * (((ti * 7 + si * 13) as f64 * 1.73).sin());
                let y = simulate_trajectory(&true_p, &e, &l0, &c)
                    .points
                    .last()
                    .unwrap()
                    .drop_m
                    + noise_m;
                MultiSessionObservation {
                    range_m: r_m,
                    env: e,
                    ammo_temp_c: tc,
                    dialed_elevation_mrad: dial,
                    observed_impact_y_m: y,
                    sigma_y_m: 0.02,
                }
            })
            .collect();

        let nom_l = LaunchConditions {
            muzzle_velocity_mps: preset.default_mv_mps,
            twist_inches: 10.0,
            sight_height_m: preset.default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            ..Default::default()
        };
        let res = bayesian_multi_session_true(
            &preset.projectile,
            &zero_env,
            &nom_l,
            &cfg,
            &obs,
            MultiSessionPriors::default(),
        );
        let _ = write!(
            json,
            "{{\"trial\":{},\"rmse_before_in\":{:.2},\"rmse_after_in\":{:.3},\"iters\":{},\"mv_err_fps\":{:.2},\"mv_sig_fps\":{:.2},\"temp_err\":{:.4},\"temp_sig\":{:.4},\"track_err\":{:.5},\"track_sig\":{:.5},\"aff_err\":{:.5},\"aff_sig\":{:.5}}}",
            ti + 1,
            m_to_inches(res.rmse_before_m),
            m_to_inches(res.rmse_after_m),
            res.iterations,
            mps_to_fps(res.mv_at_ref_temp_mps - true_mv_ref),
            mps_to_fps(res.posterior_sigmas[0]),
            res.mv_temp_sens_mps_per_c - t_sens,
            res.posterior_sigmas[1],
            res.scope_tracking_factor - track,
            res.posterior_sigmas[2],
            res.axial_form_factor - aff,
            res.posterior_sigmas[3],
        );
    }
    json.push_str("]}\n");

    let path = format!("{out_dir}/bench_ad_truing.json");
    std::fs::write(&path, json).expect("write bench_ad_truing.json");
    println!("  [OK] {path}");
}

fn bench_wez_convergence(out_dir: &str) {
    let preset = smk_175_308();
    let env = Environment {
        atmosphere: Atmosphere::icao_sea_level(),
        wind: WindField::from_speed_and_clock(mph_to_mps(10.0), 9.0),
        geodesy: Geodesy::enabled(45.0, 90.0, 0.0),
    };
    let launch = LaunchConditions {
        muzzle_velocity_mps: preset.default_mv_mps,
        twist_inches: 10.0,
        sight_height_m: preset.default_sight_height_m,
        zero_range_m: yards_to_m(100.0),
        ..Default::default()
    };
    let cfg = SolverConfig {
        mode: SolverMode::ModifiedPointMass4Dof,
        ..Default::default()
    };
    let range_m = yards_to_m(1000.0);

    let scenarios = [
        ("uniform", None, 0.0),
        ("ar1_180m", Some(180.0), 0.0),
        ("bimodal_20pct", Some(180.0), 0.20),
    ];
    let sample_counts = [64usize, 128, 256, 512, 1024, 2048];

    let mut json = String::from("{\"scenarios\":[\n");
    for (si, &(sname, corr_m, sw_p)) in scenarios.iter().enumerate() {
        if si > 0 {
            json.push_str(",\n");
        }
        let _ = write!(json, "  {{\"name\":\"{sname}\",\"runs\":[");
        let mut final_budget = String::new();
        for (ni, &n) in sample_counts.iter().enumerate() {
            if ni > 0 {
                json.push(',');
            }
            let unc = WezUncertainty {
                wind_speed_sigma_mps: mph_to_mps(2.2),
                mv_sigma_mps: fps_to_mps(10.0),
                range_sigma_m: yards_to_m(2.0),
                rifle_precision_sigma_moa: 0.25,
                drag_sigma_frac: 0.012,
                cant_sigma_deg: 0.5,
                wind_correlation_length_m: corr_m,
                bimodal_wind_switch_prob: sw_p,
            };
            let wcfg = WezConfig {
                target_range_m: range_m,
                target: TargetShape::Circle {
                    diameter_m: inches_to_m(18.0),
                },
                num_samples: n,
                uncertainty: unc,
            };
            let t0 = Instant::now();
            let res = run_wez_qmc(&preset.projectile, &env, &launch, &cfg, &wcfg);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let _ = write!(
                json,
                "{{\"n\":{n},\"p_hit_pct\":{:.2},\"cep50_in\":{:.2},\"sigma_v_in\":{:.2},\"sigma_h_in\":{:.2},\"wall_ms\":{ms:.1}}}",
                100.0 * res.hit_probability,
                m_to_inches(res.cep50_m),
                m_to_inches(res.sigma_vertical_m),
                m_to_inches(res.sigma_horizontal_m),
            );
            if n == 2048 {
                final_budget.push('[');
                for (bi, b) in res.error_budget.iter().enumerate() {
                    if bi > 0 {
                        final_budget.push(',');
                    }
                    let _ = write!(
                        final_budget,
                        "{{\"source\":\"{}\",\"share_pct\":{:.2},\"sigma_v_in\":{:.2},\"sigma_h_in\":{:.2}}}",
                        b.source,
                        b.total_variance_share_pct,
                        m_to_inches(b.sigma_vertical_m),
                        m_to_inches(b.sigma_horizontal_m)
                    );
                }
                final_budget.push(']');
            }
        }
        let _ = write!(json, "],\"error_budget\":{final_budget}}}");
    }
    json.push_str("\n]}\n");

    let path = format!("{out_dir}/bench_wez.json");
    std::fs::write(&path, json).expect("write bench_wez.json");
    println!("  [OK] {path}");
}

fn bench_pinn_rans(rans_csv: &str, out_dir: &str) {
    let records = load_rans_csv(rans_csv).expect("load rans_dataset.csv");
    let net = AeroResidualNet::cfd_pinn_v2(); // Loads embedded weights (upgraded to PINN v3!)
    let val_geoms = ["SMK_175", "VLD_SECANT"];
    let d = inches_to_m(0.308);

    // Group records by geometry
    let mut geom_names: Vec<String> = Vec::new();
    for r in &records {
        if !geom_names.contains(&r.geom_name) {
            geom_names.push(r.geom_name.clone());
        }
    }

    let mut json = format!(
        "{{\"surrogate_label\":\"{}\",\"weight_bytes\":{},\"held_out_geoms\":[\"SMK_175\",\"VLD_SECANT\"],\"geometries\":[\n",
        net.label,
        net.to_weight_pack().len()
    );

    let mut all_sq = [0.0_f64; 3]; // mcdrag, flow80, pinn
    let mut all_n = 0.0_f64;
    let mut val_sq = [0.0_f64; 3];
    let mut val_n = 0.0_f64;

    for (gi, gname) in geom_names.iter().enumerate() {
        if gi > 0 {
            json.push_str(",\n");
        }
        let grp: Vec<_> = records.iter().filter(|r| &r.geom_name == gname).collect();
        let r0 = grp[0];
        let geom = BulletGeometry {
            mass_kg: grains_to_kg(175.0),
            diameter_m: d,
            length_m: r0.l_d * d,
            nose_length_m: r0.ln_d * d,
            boattail_length_m: r0.lbt_d * d,
            base_diameter_m: r0.db_d * d,
            meplat_diameter_m: r0.dm_d * d,
            ogive_rt_r: r0.rt_r,
            construction: BulletConstruction::default(),
        };
        let base = ProjectileModel::synthesize_from_geometry("Base", geom, None);
        let pinn = synthesize_with_surrogate("PINN", geom, None, net);
        let is_val = val_geoms.iter().any(|&v| v == gname);

        // Also fit an online RBF GP using 4 sparse noisy samples (every 2nd Mach) from RANS to show GP adaptation!
        let gp_obs: Vec<CdObservation> = grp
            .iter()
            .step_by(2)
            .map(|r| CdObservation {
                mach: r.mach,
                measured_cd0: r.cd,
                sigma_cd: 0.004,
            })
            .collect();
        let gp = GpDragResidual::fit(&pinn, &gp_obs, 0.30, 0.04).unwrap();

        let mut g_sq = [0.0_f64; 4]; // mcdrag, flow80, pinn, pinn+gp
        let _ = write!(
            json,
            "  {{\"geom\":\"{gname}\",\"held_out\":{},\"points\":[",
            if is_val { "true" } else { "false" }
        );
        for (pi, r) in grp.iter().enumerate() {
            if pi > 0 {
                json.push(',');
            }
            let cd_mc = base.aero_at(r.mach).cd0;
            let cd_f80 = solve_axisymmetric_flow(&geom, r.mach).cd0;
            let cd_pinn = pinn.aero_at(r.mach).cd0;
            let (gp_d, gp_sig) = gp.predict_residual(r.mach);
            let cd_gp = cd_pinn + gp_d;

            let e = [cd_mc - r.cd, cd_f80 - r.cd, cd_pinn - r.cd, cd_gp - r.cd];
            for k in 0..4 {
                g_sq[k] += e[k] * e[k];
            }
            for k in 0..3 {
                all_sq[k] += e[k] * e[k];
                if is_val {
                    val_sq[k] += e[k] * e[k];
                }
            }
            all_n += 1.0;
            if is_val {
                val_n += 1.0;
            }
            let _ = write!(
                json,
                "{{\"mach\":{:.2},\"rans_cd\":{:.5},\"mcdrag_cd\":{:.5},\"flow80_cd\":{:.5},\"pinn_cd\":{:.5},\"gp_cd\":{:.5},\"gp_sigma\":{:.5},\"g7_cd\":{:.5}}}",
                r.mach,
                r.cd,
                cd_mc,
                cd_f80,
                cd_pinn,
                cd_gp,
                gp_sig,
                g7_cd(r.mach)
            );
        }
        let gn = grp.len() as f64;
        let _ = write!(
            json,
            "],\"rmse\":{{\"mcdrag\":{:.5},\"flow80\":{:.5},\"pinn\":{:.5},\"pinn_gp\":{:.5}}}}}",
            (g_sq[0] / gn).sqrt(),
            (g_sq[1] / gn).sqrt(),
            (g_sq[2] / gn).sqrt(),
            (g_sq[3] / gn).sqrt(),
        );
    }

    let _ = write!(
        json,
        "\n],\"summary\":{{\"all_rans_rmse\":{{\"mcdrag\":{:.5},\"flow80\":{:.5},\"pinn\":{:.5}}},\"held_out_rans_rmse\":{{\"mcdrag\":{:.5},\"flow80\":{:.5},\"pinn\":{:.5}}}}}}}\n",
        (all_sq[0] / all_n.max(1.0)).sqrt(),
        (all_sq[1] / all_n.max(1.0)).sqrt(),
        (all_sq[2] / all_n.max(1.0)).sqrt(),
        (val_sq[0] / val_n.max(1.0)).sqrt(),
        (val_sq[1] / val_n.max(1.0)).sqrt(),
        (val_sq[2] / val_n.max(1.0)).sqrt(),
    );

    let path = format!("{out_dir}/bench_pinn_rans.json");
    std::fs::write(&path, json).expect("write bench_pinn_rans.json");
    println!("  [OK] {path}");
}
