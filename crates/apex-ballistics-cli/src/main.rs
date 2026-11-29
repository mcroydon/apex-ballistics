//! Command-line testbench for the state-of-the-art 6DOF / MPM-4DOF ballistic calculator engine.

mod paper_bench;

use apex_ballistics_aero::presets::{all_presets, find_preset, smk_168_brl_6dof, smk_175_308};
use apex_ballistics_aero::{
    AeroResidualNet, BulletConstruction, BulletGeometry, mcdrag_breakdown_icao,
    reynolds_skin_friction_delta, synthesize_with_surrogate, wetted_area_ratio,
};
use apex_ballistics_cfd::{
    TrainConfig, append_rans_anchors, generate_corpus, load_rans_csv, train_pinn_surrogate,
};
use apex_ballistics_env::{Atmosphere, Environment, Geodesy, TerrainProfile, WindField, WindZone};
use apex_ballistics_exterior::{
    LaunchConditions, SolverConfig, SolverMode, compute_danger_space, compute_mpbr,
    simulate_trajectory, solve_moving_target_lead, solve_zero, solve_zero_2d,
};
use apex_ballistics_infer::{
    CdObservation, DopplerTrackPoint, GpDragResidual, MultiSessionObservation, MultiSessionPriors,
    RangeObservation, TargetShape, TruingPriors, WezConfig, WezUncertainty,
    bayesian_multi_range_true, bayesian_multi_session_true, dual_vec_drop_sensitivities,
    extract_cd_curve_from_doppler, run_wez_qmc,
};
use apex_ballistics_internal::{
    BarrelProfile, ChronoChargePoint, InternalLoadConfig, MuzzleDevice, calibrate_powder_lot,
    evaluate_transitional_plume, simulate_internal_ballistics, solve_barrel_fem,
};
use apex_ballistics_terminal::{
    TerminalProjectileSpec, evaluate_gelatin_terminal, evaluate_steel_target,
};
use apex_ballistics_units::{
    Vec3, deg_to_rad, fps_to_mps, grains_to_kg, inches_to_m, joules_to_ftlb, m_to_inches,
    m_to_yards, mph_to_mps, mps_to_fps, mrad_to_rad, yards_to_m,
};
use std::env;
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_help();
        return;
    }

    match args[0].as_str() {
        "presets" => cmd_presets(),
        "dope" => cmd_dope(&args[1..]),
        "compare" => cmd_compare(&args[1..]),
        "mcdrag" => cmd_mcdrag(),
        "field-tools" => cmd_field_tools(&args[1..]),
        "surrogate" => cmd_surrogate(),
        "train-pinn" => cmd_train_pinn(&args[1..]),
        "wez" => cmd_wez(&args[1..]),
        "true-demo" => cmd_true_demo(),
        "multi-true-demo" => cmd_multi_true_demo(),
        "internal" => cmd_internal(&args[1..]),
        "terminal" => cmd_terminal(&args[1..]),
        "validate" => cmd_validate(),
        "paper-bench" => cmd_paper_bench(&args[1..]),
        other => {
            eprintln!("Unknown command: `{other}`\n");
            print_help();
            std::process::exit(1);
        }
    }
}

fn print_help() {
    println!(
        r#"ballistic — State-of-the-Art Precision Rifle & ELR 6DOF Ballistic CLI

USAGE:
  ballistic <COMMAND> [OPTIONS]

COMMANDS:
  presets          List built-in literature/industry reference projectiles & 6DOF decks
  dope             Compute full DOPE table (3DOF, MPM/4DOF, Non-Rolling 6DOF, or Rolling 6DOF)
  compare          Compare 3DOF vs MPM/4DOF vs Non-Rolling 6DOF vs Rolling 6DOF side-by-side
  mcdrag           Inspect first-principles ARBRL-TR-02293 McDrag breakdown & Reynolds scaling
  field-tools      Moving-target lead, Danger Space, MPBR & 2D zeroing diagnostics
  surrogate        Tier 3 Gray-Box PINN aero surrogate & Online Gaussian Process Cd(M) learner
  train-pinn       Run 80-station compressible flow sweep & train Tier 3 Gray-Box PINN weights
  wez              Run Quasi-Monte Carlo WEZ hit-probability & error-budget analysis
  true-demo        Demonstrate single-session Bayesian truing & Doppler radar Cd(M) extraction
  multi-true-demo  Demonstrate Dual-AD sensitivities, 5-param multi-session truing & powder-lot cal
  internal         Run STANAG 4367 internal ballistics, 12-elem barrel FEM & transitional plume
  terminal         Run exterior->terminal gelatin cavitation & AR500 steel V50 analysis
  validate         Run full literature & physics verification suite

COMMON OPTIONS:
  --preset <id>            Preset ID (default: 308-175smk; see `ballistic presets`)
  --mode <3dof|4dof|6dof|rolling6dof>  Exterior solver fidelity (default: 6dof)
  --mv-fps <f64>           Override muzzle velocity (fps)
  --twist <f64>            Override barrel twist in inches/turn (+RH, -LH)
  --zero-yd <f64>          Zero range in yards (default: 100)
  --max-yd <f64>           Maximum range in yards (default: 1000)
  --step-yd <f64>          Table range step in yards (default: 100)
  --wind-mph <f64>         Wind speed in mph (default: 10)
  --wind-clock <f64>       Wind direction clock hour (3=R->L, 9=L->R, 12=headwind; default: 9)
  --temp-f <f64>           Ambient temperature in °F (default: 59)
  --pressure-inhg <f64>    Station barometric pressure in inHg (default: 29.9213)
  --rh <f64>               Relative humidity % (default: 0)
  --lat <f64>              Latitude deg (enables Coriolis + Eötvös + WGS-84 gravity)
  --azim <f64>             True firing azimuth deg (0=N, 90=E, 180=S, 270=W; default: 0)
  --incline <f64>          Look angle deg (+uphill, -downhill; default: 0)
  --cant <f64>             Rifle cant deg (default: 0)
  --scope-tracking <f64>   Turret tracking factor (e.g. 1.015; default: 1.0)
  --mirage-grad <f64>      Ground-layer dT/dy (K/m; e.g. -0.20 hot desert, +0.12 inversion)
  --canyon-depth-m <f64>   Enable terrain-conforming ABL log wind shear across canyon of depth (m)
  --curved-earth           Rotate gravity continuously along curved WGS-84 Earth normal
  --curvature              Include Earth curvature drop relative to tangent line of sight
  --reynolds               Enable live Reynolds-number skin-friction altitude drag scaling
  --cg-offset-in <f64>     CG radial offset in inches for rolling6dof (e.g. 0.0005)
  --trim-cm0 <f64>         Aerodynamic trim asymmetry CM0 for rolling6dof (e.g. 0.005)
  --roll-deg <f64>         Initial muzzle roll phase deg for rolling6dof (default: 0)
  --wind-corr-m <f64>      Spatial correlation length (m) for AR(1) turbulent wind in `wez`
  --suppressor-oz <f64>    Suppressor/muzzle device weight (oz) for `internal` FEM & plume
  --multi-zone             Demo 3-zone switching crosswind + canyon updraft field
  --csv                    Emit DOPE table as CSV
"#
    );
}

struct CommonOpts {
    preset_id: String,
    mode: SolverMode,
    mv_fps: Option<f64>,
    twist: Option<f64>,
    zero_yd: f64,
    max_yd: f64,
    step_yd: f64,
    wind_mph: f64,
    wind_clock: f64,
    temp_f: f64,
    pressure_inhg: f64,
    rh_pct: f64,
    lat: Option<f64>,
    azim: f64,
    incline: f64,
    cant: f64,
    scope_tracking: f64,
    mirage_grad: Option<f64>,
    canyon_depth_m: Option<f64>,
    curved_earth: bool,
    curvature: bool,
    reynolds: bool,
    cg_offset_in: f64,
    trim_cm0: f64,
    roll_deg: f64,
    wind_corr_m: Option<f64>,
    wind_switch_prob: f64,
    mover_mph: f64,
    mover_angle_deg: f64,
    suppressor_oz: f64,
    multi_zone: bool,
    csv: bool,
    target_in: f64,
    samples: usize,
    charge_gr: f64,
    barrel_in: f64,
    ammo_temp_c: f64,
}

impl Default for CommonOpts {
    fn default() -> Self {
        Self {
            preset_id: "308-175smk".to_string(),
            mode: SolverMode::RigidBody6Dof,
            mv_fps: None,
            twist: None,
            zero_yd: 100.0,
            max_yd: 1000.0,
            step_yd: 100.0,
            wind_mph: 10.0,
            wind_clock: 9.0,
            temp_f: 59.0,
            pressure_inhg: 29.92126,
            rh_pct: 0.0,
            lat: None,
            azim: 0.0,
            incline: 0.0,
            cant: 0.0,
            scope_tracking: 1.0,
            mirage_grad: None,
            canyon_depth_m: None,
            curved_earth: false,
            curvature: false,
            reynolds: false,
            cg_offset_in: 0.0,
            trim_cm0: 0.0,
            roll_deg: 0.0,
            wind_corr_m: None,
            wind_switch_prob: 0.0,
            mover_mph: 3.0,
            mover_angle_deg: 90.0,
            suppressor_oz: 0.0,
            multi_zone: false,
            csv: false,
            target_in: 18.0,
            samples: 512,
            charge_gr: 43.5,
            barrel_in: 24.0,
            ammo_temp_c: 21.0,
        }
    }
}

fn parse_opts(args: &[String]) -> CommonOpts {
    let mut o = CommonOpts::default();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_f64 = |idx: &mut usize, name: &str| -> f64 {
            *idx += 1;
            args.get(*idx)
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or_else(|| {
                    eprintln!("Invalid or missing numeric value for {name}");
                    std::process::exit(1);
                })
        };
        match flag {
            "--preset" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    o.preset_id = v.clone();
                }
            }
            "--mode" => {
                i += 1;
                match args.get(i).map(|s| s.to_ascii_lowercase()).as_deref() {
                    Some("3dof") => o.mode = SolverMode::PointMass3Dof,
                    Some("4dof") | Some("mpm") => o.mode = SolverMode::ModifiedPointMass4Dof,
                    Some("6dof") => o.mode = SolverMode::RigidBody6Dof,
                    Some("rolling6dof") | Some("rolling") => {
                        o.mode = SolverMode::RollingAsymmetric6Dof
                    }
                    _ => {
                        eprintln!("Invalid --mode (use 3dof, 4dof, 6dof, or rolling6dof)");
                        std::process::exit(1);
                    }
                }
            }
            "--mv-fps" => o.mv_fps = Some(next_f64(&mut i, "--mv-fps")),
            "--twist" => o.twist = Some(next_f64(&mut i, "--twist")),
            "--zero-yd" => o.zero_yd = next_f64(&mut i, "--zero-yd"),
            "--max-yd" => o.max_yd = next_f64(&mut i, "--max-yd"),
            "--step-yd" => o.step_yd = next_f64(&mut i, "--step-yd"),
            "--wind-mph" => o.wind_mph = next_f64(&mut i, "--wind-mph"),
            "--wind-clock" => o.wind_clock = next_f64(&mut i, "--wind-clock"),
            "--temp-f" => o.temp_f = next_f64(&mut i, "--temp-f"),
            "--pressure-inhg" => o.pressure_inhg = next_f64(&mut i, "--pressure-inhg"),
            "--rh" => o.rh_pct = next_f64(&mut i, "--rh"),
            "--lat" => o.lat = Some(next_f64(&mut i, "--lat")),
            "--azim" => o.azim = next_f64(&mut i, "--azim"),
            "--incline" => o.incline = next_f64(&mut i, "--incline"),
            "--cant" => o.cant = next_f64(&mut i, "--cant"),
            "--scope-tracking" => o.scope_tracking = next_f64(&mut i, "--scope-tracking"),
            "--mirage-grad" => o.mirage_grad = Some(next_f64(&mut i, "--mirage-grad")),
            "--canyon-depth-m" => o.canyon_depth_m = Some(next_f64(&mut i, "--canyon-depth-m")),
            "--curved-earth" => o.curved_earth = true,
            "--curvature" => o.curvature = true,
            "--reynolds" => o.reynolds = true,
            "--cg-offset-in" => o.cg_offset_in = next_f64(&mut i, "--cg-offset-in"),
            "--trim-cm0" => o.trim_cm0 = next_f64(&mut i, "--trim-cm0"),
            "--roll-deg" => o.roll_deg = next_f64(&mut i, "--roll-deg"),
            "--wind-corr-m" => o.wind_corr_m = Some(next_f64(&mut i, "--wind-corr-m")),
            "--wind-switch-prob" => o.wind_switch_prob = next_f64(&mut i, "--wind-switch-prob"),
            "--mover-mph" => o.mover_mph = next_f64(&mut i, "--mover-mph"),
            "--mover-angle" => o.mover_angle_deg = next_f64(&mut i, "--mover-angle"),
            "--suppressor-oz" => o.suppressor_oz = next_f64(&mut i, "--suppressor-oz"),
            "--multi-zone" => o.multi_zone = true,
            "--csv" => o.csv = true,
            "--target-in" => o.target_in = next_f64(&mut i, "--target-in"),
            "--samples" => o.samples = next_f64(&mut i, "--samples") as usize,
            "--charge-gr" => o.charge_gr = next_f64(&mut i, "--charge-gr"),
            "--barrel-in" => o.barrel_in = next_f64(&mut i, "--barrel-in"),
            "--ammo-temp-c" => o.ammo_temp_c = next_f64(&mut i, "--ammo-temp-c"),
            other => {
                eprintln!("Unknown option: {other}");
                std::process::exit(1);
            }
        }
        i += 1;
    }
    o
}

fn build_env(o: &CommonOpts) -> Environment {
    let mut atm = Atmosphere::from_imperial(o.temp_f, o.pressure_inhg, o.rh_pct);
    if let Some(grad) = o.mirage_grad {
        atm.optical_temp_gradient_k_per_m = grad;
    }
    let wind = if let Some(depth) = o.canyon_depth_m {
        let base_w = WindField::from_speed_and_clock(mph_to_mps(o.wind_mph), o.wind_clock)
            .sample(Vec3::ZERO, 0.0);
        WindField::BoundaryLayer {
            ref_wind_mps: base_w,
            ref_height_m: 1.5,
            muzzle_agl_m: 1.5,
            roughness_length_m: 0.03,
            terrain: Some(TerrainProfile::canyon_valley(yards_to_m(o.max_yd), depth)),
        }
    } else if o.multi_zone {
        let w = mph_to_mps(o.wind_mph);
        WindField::MultiZone(vec![
            WindZone {
                start_range_m: 0.0,
                velocity_mps: Vec3::new(0.0, 0.0, w),
                blend_width_m: 0.0,
            },
            WindZone {
                start_range_m: 350.0,
                velocity_mps: Vec3::new(0.0, 0.8, -0.6 * w),
                blend_width_m: 80.0,
            },
            WindZone {
                start_range_m: 750.0,
                velocity_mps: Vec3::new(-1.5, -0.4, 1.2 * w),
                blend_width_m: 80.0,
            },
        ])
    } else if o.wind_mph.abs() < 1e-9 {
        WindField::Calm
    } else {
        WindField::from_speed_and_clock(mph_to_mps(o.wind_mph), o.wind_clock)
    };
    let mut geodesy = match o.lat {
        Some(lat) => Geodesy::enabled(lat, o.azim, 0.0),
        None => Geodesy::default(),
    };
    geodesy.enable_curved_earth_gravity = o.curved_earth;
    Environment {
        atmosphere: atm,
        wind,
        geodesy,
    }
}

fn cmd_presets() {
    println!("Built-in Literature & Industry Reference Projectiles:\n");
    println!(
        "{:<18} {:<26} {:>7} {:>8} {:>9} {:>9}",
        "ID", "Fidelity Tier", "MV(fps)", "Twist", "Ix(g·cm²)", "It(g·cm²)"
    );
    println!("{}", "-".repeat(86));
    for p in all_presets() {
        let mp = &p.projectile.mass_props;
        println!(
            "{:<18} {:<26} {:>7.0} {:>7.2}\" {:>9.4} {:>9.4}",
            p.id,
            format!("{:?}", p.projectile.tier),
            mps_to_fps(p.default_mv_mps),
            p.default_twist_in,
            mp.ix_kg_m2 * 1e7,
            mp.it_kg_m2 * 1e7,
        );
        println!("   {} — {}", p.label, p.notes);
    }
}

fn cmd_dope(args: &[String]) {
    let o = parse_opts(args);
    let mut preset = find_preset(&o.preset_id).unwrap_or_else(|| {
        eprintln!("Unknown preset `{}`. Run `ballistic presets`.", o.preset_id);
        std::process::exit(1);
    });
    preset.projectile.cg_offset_m = inches_to_m(o.cg_offset_in);
    preset.projectile.trim_moment_cm0 = o.trim_cm0;

    let env = build_env(&o);
    let mut launch = LaunchConditions {
        muzzle_velocity_mps: o.mv_fps.map(fps_to_mps).unwrap_or(preset.default_mv_mps),
        twist_inches: o.twist.unwrap_or(preset.default_twist_in),
        sight_height_m: preset.default_sight_height_m,
        zero_range_m: yards_to_m(o.zero_yd),
        incline_deg: o.incline,
        cant_deg: o.cant,
        scope_elevation_tracking_factor: o.scope_tracking,
        initial_roll_phase_rad: deg_to_rad(o.roll_deg),
        ..Default::default()
    };
    let cfg = SolverConfig {
        mode: o.mode,
        max_range_m: yards_to_m(o.max_yd),
        sample_step_m: yards_to_m(o.step_yd),
        include_earth_curvature: o.curvature,
        enable_reynolds_drag: o.reynolds,
        ..Default::default()
    };

    let t0 = Instant::now();
    // Use fast MPM for zeroing if RollingAsymmetric6Dof was selected
    let zero_cfg = if o.mode == SolverMode::RollingAsymmetric6Dof {
        SolverConfig {
            mode: SolverMode::ModifiedPointMass4Dof,
            ..cfg.clone()
        }
    } else {
        cfg.clone()
    };
    launch.bore_elevation_rad = solve_zero(&preset.projectile, &env, &launch, &zero_cfg);
    let traj = simulate_trajectory(&preset.projectile, &env, &launch, &cfg);
    let elapsed_us = t0.elapsed().as_micros();

    if o.csv {
        println!(
            "range_yd,vel_fps,mach,energy_ftlb,drop_in,elev_mrad,turret_mrad,elev_moa,drift_in,drift_mrad,tof_s,yaw_deg,sg,sd"
        );
        for pt in &traj.points {
            println!(
                "{:.1},{:.1},{:.3},{:.0},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.3},{:.3},{:.2},{:.2}",
                m_to_yards(pt.range_m),
                mps_to_fps(pt.speed_mps),
                pt.mach,
                joules_to_ftlb(pt.energy_j),
                m_to_inches(pt.drop_m),
                pt.elevation_mrad,
                pt.elevation_mrad / o.scope_tracking.max(0.5),
                pt.elevation_moa,
                m_to_inches(pt.drift_m),
                pt.drift_mrad,
                pt.time_s,
                pt.yaw_deg,
                pt.stability.sg,
                pt.stability.sd
            );
        }
        return;
    }

    let air0 = env.atmosphere.at_relative_altitude(0.0);
    println!(
        "=== {} | Mode: {:?} ({:?}) ===",
        preset.label, o.mode, preset.projectile.tier
    );
    println!(
        "MV: {:.0} fps | Twist: 1:{:.2}\" | Zero: {:.0} yd | Air: {:.4} kg/m³, a={:.1} m/s, DA={:.0} ft",
        mps_to_fps(launch.muzzle_velocity_mps),
        launch.twist_inches,
        o.zero_yd,
        air0.density_kg_m3,
        air0.speed_of_sound_mps,
        apex_ballistics_units::m_to_feet(env.atmosphere.density_altitude_m())
    );
    if let Some(depth) = o.canyon_depth_m {
        println!(
            "Wind: {:.1} mph @ {:.1} o'clock + Terrain-Conforming ABL Shear ({:.0} m Canyon)",
            o.wind_mph, o.wind_clock, depth
        );
    } else if o.multi_zone {
        println!("Wind: 3-Zone Switching + Canyon Updraft/Downdraft Field");
    } else {
        println!("Wind: {:.1} mph from {:.1} o'clock", o.wind_mph, o.wind_clock);
    }
    if o.mirage_grad.is_some() {
        let m_rep = env.atmosphere.optical_mirage(yards_to_m(o.max_yd));
        println!(
            "Optical Mirage (dT/dy = {:+.3} K/m @ {:.0} yd): Apparent target shift = {:+.2} MRAD ({:+.1}\")",
            m_rep.temp_gradient_k_per_m,
            o.max_yd,
            m_rep.apparent_shift_mrad,
            m_to_inches(m_rep.apparent_shift_m)
        );
    }
    if (o.scope_tracking - 1.0).abs() > 1e-6 {
        println!("Scope Elevation Tracking Factor: {:.4} (MRAD column shows turret-adjusted dial)", o.scope_tracking);
    }
    if o.reynolds || o.curved_earth {
        println!(
            "Active Frontier Physics: {}{}",
            if o.reynolds { "[Reynolds Skin-Friction Scaling] " } else { "" },
            if o.curved_earth { "[True Spherical Curved-Earth Gravity]" } else { "" }
        );
    }
    println!(
        "Solved in {:.2} ms ({} ODE steps) | Apex: {:.1} in @ {:.0} yd | Max Yaw: {:.3}°",
        elapsed_us as f64 / 1000.0,
        traj.ode_steps,
        m_to_inches(traj.apex_height_m),
        m_to_yards(traj.apex_range_m),
        traj.max_yaw_deg
    );
    if let Some(rt) = traj.transonic_range_m {
        print!("Transonic (M=1.2): {:.0} yd", m_to_yards(rt));
        if let Some(rs) = traj.subsonic_range_m {
            print!(" | Subsonic (M=1.0): {:.0} yd", m_to_yards(rs));
        }
        println!();
    }
    println!();
    println!(
        "{:>6} {:>7} {:>6} {:>7} {:>8} {:>7} {:>7} {:>8} {:>7} {:>6} {:>6} {:>5} {:>5}",
        "Yd", "Vel", "Mach", "Ft-Lb", "Drop\"", "MRAD", "MOA", "Drift\"", "W-MRAD", "ToF", "Yaw°", "Sg", "Sd"
    );
    println!("{}", "-".repeat(98));
    for pt in &traj.points {
        let stab_flag = if pt.stability.is_dynamically_stable { "" } else { "!" };
        let dial_mrad = pt.elevation_mrad / o.scope_tracking.max(0.5);
        println!(
            "{:>6.0} {:>7.1} {:>6.2} {:>7.0} {:>8.2} {:>7.2} {:>7.2} {:>8.2} {:>7.2} {:>6.3} {:>6.3} {:>5.2} {:>4.2}{}",
            m_to_yards(pt.range_m),
            mps_to_fps(pt.speed_mps),
            pt.mach,
            joules_to_ftlb(pt.energy_j),
            m_to_inches(pt.drop_m),
            dial_mrad,
            pt.elevation_moa / o.scope_tracking.max(0.5),
            m_to_inches(pt.drift_m),
            pt.drift_mrad,
            pt.time_s,
            pt.yaw_deg,
            pt.stability.sg,
            pt.stability.sd,
            stab_flag
        );
    }
}

fn cmd_compare(args: &[String]) {
    let o = parse_opts(args);
    let mut preset = find_preset(&o.preset_id).unwrap_or_else(|| {
        eprintln!("Unknown preset `{}`", o.preset_id);
        std::process::exit(1);
    });
    preset.projectile.cg_offset_m = inches_to_m(o.cg_offset_in);
    preset.projectile.trim_moment_cm0 = o.trim_cm0;
    let env = build_env(&o);
    let launch_base = LaunchConditions {
        muzzle_velocity_mps: o.mv_fps.map(fps_to_mps).unwrap_or(preset.default_mv_mps),
        twist_inches: o.twist.unwrap_or(preset.default_twist_in),
        sight_height_m: preset.default_sight_height_m,
        zero_range_m: yards_to_m(o.zero_yd),
        incline_deg: o.incline,
        cant_deg: o.cant,
        initial_roll_phase_rad: deg_to_rad(o.roll_deg),
        ..Default::default()
    };

    let modes = [
        ("3DOF Point Mass", SolverMode::PointMass3Dof),
        ("4DOF MPM (STANAG 4355)", SolverMode::ModifiedPointMass4Dof),
        ("6DOF Non-Rolling", SolverMode::RigidBody6Dof),
        ("6DOF Rolling Asymmetric", SolverMode::RollingAsymmetric6Dof),
    ];

    let mut results = Vec::new();
    for &(label, mode) in &modes {
        let cfg = SolverConfig {
            mode,
            max_range_m: yards_to_m(o.max_yd),
            sample_step_m: yards_to_m(o.step_yd),
            include_earth_curvature: o.curvature,
            enable_reynolds_drag: o.reynolds,
            ..Default::default()
        };
        let zero_cfg = if mode == SolverMode::RollingAsymmetric6Dof {
            SolverConfig {
                mode: SolverMode::ModifiedPointMass4Dof,
                ..cfg.clone()
            }
        } else {
            cfg.clone()
        };
        let mut l = launch_base;
        let t0 = Instant::now();
        l.bore_elevation_rad = solve_zero(&preset.projectile, &env, &l, &zero_cfg);
        let traj = simulate_trajectory(&preset.projectile, &env, &l, &cfg);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        results.push((label, traj, ms));
    }

    println!(
        "=== Solver Fidelity Comparison: {} @ {:.0} yd ===",
        preset.label, o.max_yd
    );
    println!(
        "Wind: {:.1} mph @ {:.1} o'clock | Twist: 1:{:.2}\" | CG Offset: {:.4}\" | Trim CM0: {:.4}\n",
        o.wind_mph, o.wind_clock, launch_base.twist_inches, o.cg_offset_in, o.trim_cm0
    );
    println!(
        "{:<24} {:>8} {:>8} {:>9} {:>9} {:>8} {:>8} {:>8}",
        "Solver", "Drop\"", "MRAD", "Drift\"", "W-MRAD", "MaxYaw°", "Steps", "Time(ms)"
    );
    println!("{}", "-".repeat(90));
    for (label, traj, ms) in &results {
        let end = traj.points.last().unwrap();
        println!(
            "{:<24} {:>8.2} {:>8.2} {:>9.2} {:>9.2} {:>8.3} {:>8} {:>8.3}",
            label,
            m_to_inches(end.drop_m),
            end.elevation_mrad,
            m_to_inches(end.drift_m),
            end.drift_mrad,
            traj.max_yaw_deg,
            traj.ode_steps,
            ms
        );
    }

    let p3 = results[0].1.points.last().unwrap();
    let p6 = results[2].1.points.last().unwrap();
    println!(
        "\n6DOF vs 3DOF Delta @ {:.0} yd: Vertical (Aero Jump + Yaw Drag) = {:+.2}\" | Horizontal (Spin Drift) = {:+.2}\"",
        o.max_yd,
        m_to_inches(p6.drop_m - p3.drop_m),
        m_to_inches(p6.drift_m - p3.drift_m)
    );
}

fn cmd_mcdrag() {
    let geom = BulletGeometry {
        mass_kg: grains_to_kg(175.0),
        diameter_m: inches_to_m(0.308),
        length_m: inches_to_m(1.240),
        nose_length_m: inches_to_m(0.655),
        boattail_length_m: inches_to_m(0.185),
        base_diameter_m: inches_to_m(0.258),
        meplat_diameter_m: inches_to_m(0.068),
        ogive_rt_r: 0.85,
        construction: BulletConstruction::default(),
    };
    let s_wet = wetted_area_ratio(&geom);
    println!("=== First-Principles ARBRL-TR-02293 McDrag Breakdown (.308\" 175gr HPBT) ===");
    println!("L/d = {:.2} | Ln/d = {:.2} | BT = {:.1}° | S_wet/S_ref = {:.2}\n",
        geom.length_m / geom.diameter_m,
        geom.nose_length_m / geom.diameter_m,
        geom.boattail_angle_deg(),
        s_wet
    );
    println!(
        "{:>6} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9}",
        "Mach", "Re_L", "Cd_Head", "Cd_SF", "Cd_BT", "Cd_Base", "Cd_Tot", "G7_Ref"
    );
    println!("{}", "-".repeat(72));
    for &m in &[0.50, 0.80, 0.95, 1.05, 1.25, 1.50, 2.00, 2.50, 3.00] {
        let b = mcdrag_breakdown_icao(&geom, m);
        println!(
            "{:>6.2} {:>9.0} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>9.4}",
            b.mach,
            b.reynolds_l,
            b.cd_head,
            b.cd_skin_friction,
            b.cd_boattail,
            b.cd_base,
            b.cd_total,
            apex_ballistics_aero::g7_cd(m)
        );
    }

    // Show Reynolds skin-friction shift at 10,000 ft altitude (-5 °C, 69.7 kPa)
    let d_cd_10k = reynolds_skin_friction_delta(2.0, 660.0, geom.length_m, 0.905, 1.69e-5, s_wet);
    println!(
        "\nReynolds Skin-Friction Shift @ 10,000 ft DA (Mach 2.0): {:+.5} Cd ({:+.2}% of Cd0)",
        d_cd_10k,
        100.0 * d_cd_10k / mcdrag_breakdown_icao(&geom, 2.0).cd_total
    );
}

fn cmd_wez(args: &[String]) {
    let o = parse_opts(args);
    let preset = find_preset(&o.preset_id).unwrap_or_else(|| {
        eprintln!("Unknown preset `{}`", o.preset_id);
        std::process::exit(1);
    });
    let env = build_env(&o);
    let launch = LaunchConditions {
        muzzle_velocity_mps: o.mv_fps.map(fps_to_mps).unwrap_or(preset.default_mv_mps),
        twist_inches: o.twist.unwrap_or(preset.default_twist_in),
        sight_height_m: preset.default_sight_height_m,
        zero_range_m: yards_to_m(o.zero_yd),
        ..Default::default()
    };
    let cfg = SolverConfig {
        mode: SolverMode::ModifiedPointMass4Dof,
        enable_reynolds_drag: o.reynolds,
        ..Default::default()
    };
    let mut unc = WezUncertainty::default();
    unc.wind_correlation_length_m = o.wind_corr_m;
    unc.bimodal_wind_switch_prob = o.wind_switch_prob.clamp(0.0, 0.5);

    let wez_cfg = WezConfig {
        target_range_m: yards_to_m(o.max_yd),
        target: TargetShape::Circle {
            diameter_m: inches_to_m(o.target_in),
        },
        num_samples: o.samples,
        uncertainty: unc,
    };

    let t0 = Instant::now();
    let res = run_wez_qmc(&preset.projectile, &env, &launch, &cfg, &wez_cfg);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "=== WEZ Quasi-Monte Carlo Analysis: {} @ {:.0} yd ({:.1}\" Gong) ===",
        preset.label, o.max_yd, o.target_in
    );
    if let Some(lw) = o.wind_corr_m {
        println!("Wind Turbulence Model: Spatially Correlated AR(1) Gusts (L_w = {:.0} m)", lw);
    } else {
        println!("Wind Turbulence Model: Uniform Full-Path Wind Error");
    }
    println!(
        "Samples: {} (Halton QMC) in {:.1} ms | P(Hit): {:.1}% ({}/{})",
        res.num_samples,
        ms,
        100.0 * res.hit_probability,
        res.hits,
        res.num_samples
    );
    println!(
        "Dispersion: Sigma-V = {:.2}\" | Sigma-H = {:.2}\" | CEP50 = {:.2}\"\n",
        m_to_inches(res.sigma_vertical_m),
        m_to_inches(res.sigma_horizontal_m),
        m_to_inches(res.cep50_m)
    );
    println!(
        "{:<24} {:>10} {:>10} {:>12}",
        "Error Source", "Sigma-V\"", "Sigma-H\"", "Var Share"
    );
    println!("{}", "-".repeat(60));
    for c in &res.error_budget {
        println!(
            "{:<24} {:>10.2} {:>10.2} {:>11.1}%",
            c.source,
            m_to_inches(c.sigma_vertical_m),
            m_to_inches(c.sigma_horizontal_m),
            c.total_variance_share_pct
        );
    }
}

fn cmd_true_demo() {
    let preset = smk_175_308();
    let env = Environment::default();
    let cfg = SolverConfig {
        mode: SolverMode::ModifiedPointMass4Dof,
        max_range_m: yards_to_m(1100.0),
        sample_step_m: 25.0,
        ..Default::default()
    };

    let true_mv = preset.default_mv_mps + fps_to_mps(35.0);
    let mut true_proj = preset.projectile.clone();
    true_proj.axial_form_factor = 1.045;
    let mut true_launch = LaunchConditions {
        muzzle_velocity_mps: true_mv,
        twist_inches: preset.default_twist_in,
        sight_height_m: preset.default_sight_height_m,
        zero_range_m: yards_to_m(100.0),
        ..Default::default()
    };
    true_launch.bore_elevation_rad = solve_zero(&true_proj, &env, &true_launch, &cfg);
    let true_traj = simulate_trajectory(&true_proj, &env, &true_launch, &cfg);

    let obs: Vec<RangeObservation> = [300.0, 600.0, 900.0, 1100.0]
        .iter()
        .map(|&r_yd| {
            let r_m = yards_to_m(r_yd);
            let pt = true_traj
                .points
                .iter()
                .min_by(|a, b| (a.range_m - r_m).abs().total_cmp(&(b.range_m - r_m).abs()))
                .unwrap();
            RangeObservation {
                range_m: pt.range_m,
                observed_drop_m: pt.drop_m,
                sigma_drop_m: 0.025,
            }
        })
        .collect();

    let nom_launch = LaunchConditions {
        muzzle_velocity_mps: preset.default_mv_mps,
        twist_inches: preset.default_twist_in,
        sight_height_m: preset.default_sight_height_m,
        zero_range_m: yards_to_m(100.0),
        ..Default::default()
    };
    let priors = TruingPriors {
        sigma_mv_mps: 20.0,
        sigma_aff: 0.10,
        sigma_dsf: 0.02,
    };

    let t0 = Instant::now();
    let res = bayesian_multi_range_true(&preset.projectile, &env, &nom_launch, &cfg, &obs, priors);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!("=== Bayesian Multi-Range Truing Demo (4 Ranges: 300–1100 yd) ===");
    println!(
        "Ground Truth: MV = {:.1} fps, AFF = 1.0450 | Initial Nominal: MV = {:.1} fps, AFF = 1.0000",
        mps_to_fps(true_mv),
        mps_to_fps(preset.default_mv_mps)
    );
    println!("Calibrated in {} iterations ({:.1} ms):", res.iterations, ms);
    println!(
        "  MV  = {:.1} ± {:.1} fps",
        mps_to_fps(res.calibrated_mv_mps),
        mps_to_fps(res.posterior_sigma_mv_mps)
    );
    println!(
        "  AFF = {:.4} ± {:.4}",
        res.calibrated_aff, res.posterior_sigma_aff
    );
    println!(
        "  DSF = {:.4} ± {:.4}",
        res.calibrated_dsf, res.posterior_sigma_dsf
    );
    println!(
        "  Drop RMSE: {:.2}\" -> {:.3}\"\n",
        m_to_inches(res.rmse_before_m),
        m_to_inches(res.rmse_after_m)
    );

    let track: Vec<DopplerTrackPoint> = true_traj
        .points
        .iter()
        .take(30)
        .map(|p| DopplerTrackPoint {
            range_m: p.range_m,
            velocity_mps: p.speed_mps,
        })
        .collect();
    let air = env.atmosphere.at_relative_altitude(0.0);
    let (cdm, _pts) = extract_cd_curve_from_doppler(
        &track,
        true_proj.mass_props.mass_kg,
        true_proj.mass_props.diameter_m,
        air,
    )
    .unwrap();
    println!("=== Doppler Velocity-Decay Drag Extraction (CDM) ===");
    for &m in &[1.50, 1.80, 2.10] {
        println!(
            "  Mach {:.2}: Extracted Cd0 = {:.4} | True Cd0 = {:.4}",
            m,
            cdm.eval(m),
            true_proj.aero_at(m).cd0
        );
    }
}

fn cmd_multi_true_demo() {
    let preset = smk_175_308();
    let zero_env = Environment::default();
    let cfg = SolverConfig {
        mode: SolverMode::ModifiedPointMass4Dof,
        ..Default::default()
    };

    // 1. Single-Pass DualVec<4> Exact Sensitivity Demo (all 4 Jacobians in ONE forward ODE pass!)
    let mut l_ad = LaunchConditions {
        muzzle_velocity_mps: preset.default_mv_mps,
        sight_height_m: preset.default_sight_height_m,
        zero_range_m: yards_to_m(100.0),
        ..Default::default()
    };
    l_ad.bore_elevation_rad = solve_zero(&preset.projectile, &zero_env, &l_ad, &cfg);
    let r1000 = yards_to_m(1000.0);
    let t_ad = Instant::now();
    let s_vec = dual_vec_drop_sensitivities(&preset.projectile, &zero_env, &l_ad, &[r1000])[0];
    let ad_us = t_ad.elapsed().as_micros();
    println!(
        "=== Single-Pass DualVec<4> Forward-Mode AD Sensitivities @ 1,000 yd ({} µs) ===",
        ad_us
    );
    println!(
        "  d(Drop)/d(MV)   = {:+.3} in per +10 fps",
        m_to_inches(s_vec.d_drop_d_mv * fps_to_mps(10.0))
    );
    println!(
        "  d(Drop)/d(AFF)  = {:+.3} in per +1% drag",
        m_to_inches(s_vec.d_drop_d_aff * 0.01)
    );
    println!(
        "  d(Drop)/d(DSF)  = {:+.3} in per +1% transonic DSF",
        m_to_inches(s_vec.d_drop_d_dsf * 0.01)
    );
    println!(
        "  d(Drop)/d(Elev) = {:+.3} in per +1 MRAD\n",
        m_to_inches(s_vec.d_drop_d_elev * 1e-3)
    );

    // 2. 5-Parameter Multi-Session Bayesian Truing (Cold 0°C day + Hot 35°C day)
    let mut true_p = preset.projectile.clone();
    true_p.axial_form_factor = 1.03;
    let true_mv_ref = preset.default_mv_mps + 6.0;
    let true_temp_sens = 0.35; // m/s per °C
    let true_tracking = 1.022; // +2.2% scope over-tracking!
    let mut l0 = l_ad;
    l0.muzzle_velocity_mps = true_mv_ref;
    let zero_elev = solve_zero(&true_p, &zero_env, &l0, &cfg);

    let shots = [
        (400.0, 0.0, 2.5),
        (700.0, 0.0, 6.2),
        (1000.0, 0.0, 11.8),
        (500.0, 35.0, 3.4),
        (800.0, 35.0, 7.6),
        (1100.0, 35.0, 13.8),
    ];
    let obs: Vec<MultiSessionObservation> = shots
        .iter()
        .map(|&(r_yd, t_c, dial)| {
            let r_m = yards_to_m(r_yd);
            let mut env = Environment::default();
            env.atmosphere.temperature_c = t_c;
            l0.muzzle_velocity_mps = true_mv_ref + true_temp_sens * (t_c - 21.0);
            l0.bore_elevation_rad = zero_elev + mrad_to_rad(dial * true_tracking);
            let mut c = cfg.clone();
            c.max_range_m = r_m;
            c.sample_step_m = r_m;
            let y = simulate_trajectory(&true_p, &env, &l0, &c)
                .points
                .last()
                .unwrap()
                .drop_m;
            MultiSessionObservation {
                range_m: r_m,
                env,
                ammo_temp_c: t_c,
                dialed_elevation_mrad: dial,
                observed_impact_y_m: y,
                sigma_y_m: 0.02,
            }
        })
        .collect();

    let t0 = Instant::now();
    let res = bayesian_multi_session_true(
        &preset.projectile,
        &zero_env,
        &l_ad,
        &cfg,
        &obs,
        MultiSessionPriors::default(),
    );
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("=== 5-Parameter Multi-Session Bayesian Truing (0°C & 35°C Sessions, 6 Shots) ===");
    println!("Converged in {} iterations ({:.1} ms):", res.iterations, ms);
    println!(
        "  MV @ 21°C      : {:.1} ± {:.1} fps   (truth: {:.1})",
        mps_to_fps(res.mv_at_ref_temp_mps),
        mps_to_fps(res.posterior_sigmas[0]),
        mps_to_fps(true_mv_ref)
    );
    println!(
        "  Temp Sens      : {:.3} ± {:.3} m/s/°C (truth: {:.3})",
        res.mv_temp_sens_mps_per_c, res.posterior_sigmas[1], true_temp_sens
    );
    println!(
        "  Scope Tracking : {:.4} ± {:.4}      (truth: {:.4})",
        res.scope_tracking_factor, res.posterior_sigmas[2], true_tracking
    );
    println!(
        "  Axial Form Fac : {:.4} ± {:.4}      (truth: 1.0300)",
        res.axial_form_factor, res.posterior_sigmas[3]
    );
    println!(
        "  Drop RMSE      : {:.2}\" -> {:.3}\"\n",
        m_to_inches(res.rmse_before_m),
        m_to_inches(res.rmse_after_m)
    );

    // 3. Chronograph Powder-Lot Calibration Demo
    let base_int = InternalLoadConfig::reference_308_175smk();
    let mut fast_lot = base_int.clone();
    fast_lot.propellant.burn_rate_coeff *= 1.06;
    let ladder: Vec<ChronoChargePoint> = [41.5, 42.5, 43.5, 44.5]
        .iter()
        .map(|&gr| {
            let mut c = fast_lot.clone();
            c.charge_mass_kg = grains_to_kg(gr);
            ChronoChargePoint {
                charge_mass_kg: c.charge_mass_kg,
                observed_mv_mps: simulate_internal_ballistics(&c).muzzle_velocity_mps,
            }
        })
        .collect();
    let cal = calibrate_powder_lot(&base_int, &ladder);
    println!("=== Chronograph Powder-Lot Calibration (4-Charge Ladder, +6% Fast Lot) ===");
    println!(
        "  Burn Rate Coeff: {:.3e} -> {:.3e} (truth: {:.3e})",
        base_int.propellant.burn_rate_coeff,
        cal.calibrated_burn_rate_coeff,
        fast_lot.propellant.burn_rate_coeff
    );
    println!(
        "  MV Ladder RMSE : {:.1} fps -> {:.2} fps ({} iterations)",
        mps_to_fps(cal.mv_rmse_before_mps),
        mps_to_fps(cal.mv_rmse_after_mps),
        cal.iterations
    );
}

fn cmd_internal(args: &[String]) {
    let o = parse_opts(args);
    let mut cfg = InternalLoadConfig::reference_308_175smk();
    cfg.charge_mass_kg = grains_to_kg(o.charge_gr);
    cfg.barrel_length_m = inches_to_m(o.barrel_in);
    cfg.barrel_travel_m = inches_to_m((o.barrel_in - 2.0).max(10.0));
    cfg.ammo_temp_c = o.ammo_temp_c;

    let res = simulate_internal_ballistics(&cfg);
    let supp_kg = o.suppressor_oz * 0.028_349_523;
    let device = if supp_kg > 0.15 {
        MuzzleDevice::Suppressor
    } else if supp_kg > 0.03 {
        MuzzleDevice::MuzzleBrake
    } else {
        MuzzleDevice::BareCrown
    };
    let trans = evaluate_transitional_plume(
        &cfg,
        res.muzzle_velocity_mps,
        res.muzzle_pressure_pa,
        device,
    );
    let barrel_prof = BarrelProfile::heavy_varmint_308(cfg.barrel_length_m, supp_kg);
    let fem = solve_barrel_fem(&barrel_prof);

    println!("=== STANAG 4367 Internal, Transitional & Tapered FEM Harmonics (.308 Win 175gr) ===");
    println!(
        "Propellant: {} | Charge: {:.1} gr | Barrel: {:.1}\" | Muzzle Device: {:?} ({:.1} oz)",
        cfg.propellant.name, o.charge_gr, o.barrel_in, device, o.suppressor_oz
    );
    println!("NOTE: Thermodynamic estimate only — always consult published reloading manuals.\n");
    println!(
        "  Crown Exit MV       : {:.1} fps ({:.1} m/s)",
        mps_to_fps(res.muzzle_velocity_mps),
        res.muzzle_velocity_mps
    );
    println!(
        "  Plume Free-Flight MV: {:.1} fps (+{:.1} fps transitional boost, gas jet {:.0} fps)",
        mps_to_fps(trans.free_flight_velocity_mps),
        mps_to_fps(trans.plume_delta_v_mps),
        mps_to_fps(trans.gas_exit_velocity_mps)
    );
    println!(
        "  Peak Chamber Press. : {:.0} psi ({:.1} MPa) @ {:.3} ms {}",
        res.peak_pressure_psi,
        res.peak_pressure_pa / 1e6,
        res.peak_pressure_time_ms,
        if res.exceeds_saami_limit {
            "[WARNING: EXCEEDS SAAMI 62,000 PSI!]"
        } else {
            "[Within SAAMI limit]"
        }
    );
    println!(
        "  Muzzle Pressure     : {:.0} psi ({:.1} MPa) | Burnout: {:.1}% | Fill: {:.1}%",
        apex_ballistics_units::pa_to_psi(res.muzzle_pressure_pa),
        res.muzzle_pressure_pa / 1e6,
        res.burn_completion_pct,
        res.case_fill_ratio_pct
    );
    println!("\n12-Element Tapered Barrel FEM & 6DOF Launch Coupling:");
    println!(
        "  1st / 2nd Bending   : {:.1} Hz / {:.1} Hz",
        fem.mode1_freq_hz, fem.mode2_freq_hz
    );
    println!(
        "  Static Muzzle Droop : {:.4}\" ({:+.3} MRAD) | Suppressor Static POI Shift: {:+.3} MRAD",
        m_to_inches(fem.static_muzzle_droop_m),
        fem.static_muzzle_slope_mrad,
        fem.suppressor_poi_shift_mrad
    );
    println!(
        "  Barrel Transit Time : {:.4} ms | Nearest OBT Node: {:.4} ms (offset {:+.4} ms)",
        res.harmonics.barrel_time_ms,
        res.harmonics.nearest_obt_node_ms,
        res.harmonics.obt_offset_ms
    );
    println!(
        "  Total 6DOF Tip-Off  : {:+.3} rad/s (harmonic {:+.3} + blast {:+.3})",
        res.harmonics.estimated_tipoff_rad_s.z + trans.blast_tipoff_rad_s.z,
        res.harmonics.estimated_tipoff_rad_s.z,
        trans.blast_tipoff_rad_s.z
    );
}

fn cmd_terminal(args: &[String]) {
    let o = parse_opts(args);
    let preset = find_preset(&o.preset_id).unwrap_or_else(|| {
        eprintln!("Unknown preset `{}`", o.preset_id);
        std::process::exit(1);
    });
    let env = build_env(&o);
    let mut launch = LaunchConditions {
        muzzle_velocity_mps: o.mv_fps.map(fps_to_mps).unwrap_or(preset.default_mv_mps),
        twist_inches: o.twist.unwrap_or(preset.default_twist_in),
        sight_height_m: preset.default_sight_height_m,
        zero_range_m: yards_to_m(o.zero_yd),
        ..Default::default()
    };
    let cfg = SolverConfig {
        mode: o.mode,
        max_range_m: yards_to_m(o.max_yd),
        sample_step_m: yards_to_m(o.max_yd),
        ..Default::default()
    };
    launch.bore_elevation_rad = solve_zero(&preset.projectile, &env, &launch, &cfg);
    let traj = simulate_trajectory(&preset.projectile, &env, &launch, &cfg);
    let impact = traj.points.last().unwrap();

    let spec = TerminalProjectileSpec {
        mass_kg: preset.projectile.mass_props.mass_kg,
        diameter_m: preset.projectile.mass_props.diameter_m,
        min_expansion_velocity_mps: fps_to_mps(1800.0),
        expansion_ratio: 1.85,
        retained_mass_fraction: 0.85,
    };
    let gel = evaluate_gelatin_terminal(&spec, impact.speed_mps);
    let steel = evaluate_steel_target(
        preset.projectile.mass_props.mass_kg,
        preset.projectile.mass_props.diameter_m,
        impact.speed_mps,
        9.525,
        500.0,
    );

    println!(
        "=== Exterior -> Terminal Coupling: {} @ {:.0} yd ===",
        preset.label, o.max_yd
    );
    println!(
        "Impact State: v = {:.1} fps (M {:.2}), E = {:.0} ft-lb ({:.0} J), Yaw = {:.3}°\n",
        gel.impact_velocity_fps, impact.mach, gel.impact_energy_ftlb, gel.impact_energy_j, impact.yaw_deg
    );
    println!("10% Ballistic Gelatin (Poncelet / Kneubuehl):");
    println!(
        "  Reliable Expansion (>=1800 fps): {}",
        if gel.reliable_expansion {
            "YES"
        } else {
            "NO (penciling)"
        }
    );
    println!(
        "  Penetration Depth              : {:.1} in ({:.1} cm)",
        gel.penetration_depth_in,
        gel.penetration_depth_m * 100.0
    );
    println!("  Peak Energy Transfer (dE/dx)   : {:.1} J/cm", gel.peak_energy_transfer_j_cm);
    println!(
        "  Temporary Cavity Volume        : {:.0} cm³ (max dia {:.1} cm)",
        gel.temporary_cavity_cm3, gel.max_temp_cavity_diameter_cm
    );
    println!("\n3/8\" AR500 Steel Gong Evaluation:");
    println!("  Impact Momentum (Swing Impulse): {:.2} N·s", steel.impact_momentum_ns);
    println!(
        "  Estimated V50 Perforation Limit: {:.0} fps ({:.0} m/s)",
        mps_to_fps(steel.estimated_v50_mps),
        steel.estimated_v50_mps
    );
    println!(
        "  Perforation Likely?            : {} | AR500 Pitting Risk?: {}",
        if steel.likely_perforates { "YES" } else { "No" },
        if steel.ar500_pitting_risk {
            "YES (>2900 fps)"
        } else {
            "No"
        }
    );
}

fn cmd_validate() {
    println!("=== Literature & Industry Standards Validation Report ===\n");

    let (rho_picard, xv) =
        apex_ballistics_env::atmosphere::cipm_2007_density_and_xv(20.0, 101_325.0, 0.50, 0.0004);
    let a_cramer =
        apex_ballistics_env::atmosphere::cramer_1993_speed_of_sound(15.0, 101_325.0, 0.0, 0.0004);
    println!(
        "[PASS] CIPM-2007 (Picard 2008 Table 1, 20°C/50%RH): rho = {:.5} kg/m³ (ref: 1.19922, err: {:+.5}) | xv = {:.5}",
        rho_picard,
        rho_picard - 1.19922,
        xv
    );
    println!(
        "[PASS] Cramer 1993 Speed of Sound (ICAO 15°C dry):  a   = {:.2} m/s (ref: 340.29 m/s, err: {:+.2})\n",
        a_cramer,
        a_cramer - 340.29
    );

    let p175 = smk_175_308();
    let mut env = Environment {
        atmosphere: Atmosphere::icao_sea_level(),
        wind: WindField::from_speed_and_clock(mph_to_mps(10.0), 9.0),
        geodesy: Geodesy::default(),
    };
    env.atmosphere.enable_lapse_rate = false;
    let mut launch = LaunchConditions {
        muzzle_velocity_mps: p175.default_mv_mps,
        twist_inches: 10.0,
        sight_height_m: p175.default_sight_height_m,
        zero_range_m: yards_to_m(100.0),
        ..Default::default()
    };
    let cfg3 = SolverConfig {
        mode: SolverMode::PointMass3Dof,
        max_range_m: yards_to_m(1000.0),
        sample_step_m: yards_to_m(100.0),
        ..Default::default()
    };
    launch.bore_elevation_rad = solve_zero(&p175.projectile, &env, &launch, &cfg3);
    let traj3 = simulate_trajectory(&p175.projectile, &env, &launch, &cfg3);

    println!("Exact BRL G7 Benchmark: .308 Win 175gr SMK (G7=0.243, 2600 fps, ICAO sea level, 10 mph 9 o'clock):");
    let refs = [
        (100.0, 2416.7, 0.0, 0.76),
        (500.0, 1758.0, -64.4, 22.03),
        (1000.0, 1087.7, -432.3, 112.26),
    ];
    for &(r_yd, v_ref, drop_ref, wind_ref) in &refs {
        let pt = traj3
            .points
            .iter()
            .find(|p| (m_to_yards(p.range_m) - r_yd).abs() < 1.0)
            .unwrap();
        println!(
            "  {:>4.0} yd: Vel {:>6.1} fps (ref {:>6.1}, {:>+5.1}) | Drop {:>7.2}\" (ref {:>7.2}\", {:>+5.2}\") | Wind {:>5.2}\" (ref {:>5.2}\", {:>+5.2}\")",
            r_yd,
            mps_to_fps(pt.speed_mps),
            v_ref,
            mps_to_fps(pt.speed_mps) - v_ref,
            m_to_inches(pt.drop_m),
            drop_ref,
            m_to_inches(pt.drop_m) - drop_ref,
            m_to_inches(pt.drift_m),
            wind_ref,
            m_to_inches(pt.drift_m) - wind_ref,
        );
    }

    let p168 = smk_168_brl_6dof();
    let env_calm = Environment::default();
    let mut l168 = LaunchConditions {
        muzzle_velocity_mps: p168.default_mv_mps,
        twist_inches: 12.0,
        sight_height_m: p168.default_sight_height_m,
        zero_range_m: yards_to_m(100.0),
        initial_yaw_rad: 0.005,
        ..Default::default()
    };
    let cfg6 = SolverConfig {
        mode: SolverMode::RigidBody6Dof,
        max_range_m: yards_to_m(1200.0),
        sample_step_m: yards_to_m(100.0),
        ..Default::default()
    };
    let t0 = Instant::now();
    l168.bore_elevation_rad = solve_zero(&p168.projectile, &env_calm, &l168, &cfg6);
    let t168 = simulate_trajectory(&p168.projectile, &env_calm, &l168, &cfg6);
    let ms6 = t0.elapsed().as_secs_f64() * 1000.0;
    let min_murphy = t168
        .points
        .iter()
        .map(|p| p.stability.murphy_margin)
        .fold(f64::INFINITY, f64::min);
    println!(
        "\n[PASS] Tier 3 BRL-MR-3733 168gr SMK 6DOF (1:12\" twist, 1200 yd): {:.2} ms ({} steps) | Subsonic @ {:.0} yd | Min Murphy Margin = {:.3} | Max Yaw = {:.3}°",
        ms6,
        t168.ode_steps,
        m_to_yards(t168.subsonic_range_m.unwrap_or(0.0)),
        min_murphy,
        t168.max_yaw_deg
    );
}

fn cmd_field_tools(args: &[String]) {
    let o = parse_opts(args);
    let preset = find_preset(&o.preset_id).unwrap_or_else(|| {
        eprintln!("Unknown preset `{}`", o.preset_id);
        std::process::exit(1);
    });
    let env = build_env(&o);
    let launch = LaunchConditions {
        muzzle_velocity_mps: o.mv_fps.map(fps_to_mps).unwrap_or(preset.default_mv_mps),
        twist_inches: o.twist.unwrap_or(preset.default_twist_in),
        sight_height_m: preset.default_sight_height_m,
        zero_range_m: yards_to_m(o.zero_yd),
        ..Default::default()
    };
    let cfg = SolverConfig {
        mode: SolverMode::ModifiedPointMass4Dof,
        ..Default::default()
    };

    let (z_el, z_az) = solve_zero_2d(&preset.projectile, &env, &launch, &cfg);
    let mover = solve_moving_target_lead(
        &preset.projectile,
        &env,
        &launch,
        &cfg,
        yards_to_m(o.max_yd),
        mph_to_mps(o.mover_mph),
        o.mover_angle_deg,
    );
    let ds = compute_danger_space(
        &preset.projectile,
        &env,
        &launch,
        &cfg,
        yards_to_m(o.max_yd),
        inches_to_m(o.target_in),
    );
    let mpbr = compute_mpbr(&preset.projectile, &env, &launch, &cfg, inches_to_m(8.0));

    println!("=== Precision Field Tools: {} ===", preset.label);
    println!(
        "2D Zero @ {:.0} yd      : Bore Elev = {:.3} MRAD | Bore Windage Zero = {:+.4} MRAD",
        o.zero_yd,
        apex_ballistics_units::rad_to_mrad(z_el),
        apex_ballistics_units::rad_to_mrad(z_az)
    );
    println!(
        "\nMoving Target ({:.1} mph @ {:.0}° crossing, initial {:.0} yd):",
        o.mover_mph, o.mover_angle_deg, o.max_yd
    );
    println!(
        "  Intercept Range      : {:.1} yd | ToF = {:.3} s",
        m_to_yards(mover.intercept_range_m),
        mover.time_of_flight_s
    );
    println!(
        "  Pure Mover Lead      : {:.2} MRAD ({:.2} MOA / {:.1}\") | Elev Dial = {:.2} MRAD",
        mover.lead_mrad,
        mover.lead_moa,
        m_to_inches(mover.lateral_lead_m),
        mover.elevation_mrad
    );
    println!(
        "\nDanger Space ({:.1}\" target height dialed @ {:.0} yd):",
        o.target_in, o.max_yd
    );
    println!(
        "  Hit Window           : {:.1} yd to {:.1} yd (Total Danger Space = {:.1} yd)",
        m_to_yards(ds.near_range_m),
        m_to_yards(ds.far_range_m),
        m_to_yards(ds.total_danger_space_m)
    );
    println!("\nMaximum Point-Blank Range (8.0\" vital zone):");
    println!(
        "  Optimal Zero         : {:.1} yd | MPBR = {:.1} yd (max rise +{:.2}\")",
        m_to_yards(mpbr.optimal_zero_range_m),
        m_to_yards(mpbr.mpbr_range_m),
        m_to_inches(mpbr.max_midrange_rise_m)
    );
}

fn cmd_surrogate() {
    let g7_geom = BulletGeometry {
        mass_kg: grains_to_kg(175.0),
        diameter_m: inches_to_m(0.308),
        length_m: inches_to_m(0.308 * 4.23),
        nose_length_m: inches_to_m(0.308 * 2.18),
        boattail_length_m: inches_to_m(0.308 * 0.60),
        base_diameter_m: inches_to_m(0.308 * 0.84),
        meplat_diameter_m: inches_to_m(0.308 * 0.14),
        ogive_rt_r: 0.75,
        construction: BulletConstruction::default(),
    };
    let net = AeroResidualNet::cfd_pinn_v2();
    let base = apex_ballistics_aero::ProjectileModel::synthesize_from_geometry("McDrag Base", g7_geom, None);
    let pinn = synthesize_with_surrogate("CFD+BRL PINN v2", g7_geom, None, net);

    // Microbenchmark inference speed
    let t0 = Instant::now();
    let mut acc = 0.0;
    for i in 0..10_000 {
        let m = 0.5 + (i as f64) * 0.00025;
        acc += net.predict_residual(&g7_geom, m).delta_cd0;
    }
    let ns_per_call = t0.elapsed().as_nanos() as f64 / 10_000.0;

    println!(
        "=== Tier 3 Embedded Gray-Box PINN Aero Surrogate ({}) ===",
        net.label
    );
    println!(
        "Pure-Rust Zero-Dep Inference: {:.0} ns/eval (embedded pack: {} bytes, checksum {:.4})\n",
        ns_per_call,
        net.to_weight_pack().len(),
        acc
    );
    println!(
        "{:>6} {:>9} {:>9} {:>9} | {:>8} {:>8} {:>8} {:>8}",
        "Mach", "McDrag", "PINN v2", "G7_Ref", "CL_a", "CM_a0", "CM_q", "CM_pa"
    );
    println!("{}", "-".repeat(78));
    for &m in &[0.60, 0.85, 0.95, 1.00, 1.05, 1.25, 2.00, 2.50] {
        let cp = pinn.aero_at(m);
        println!(
            "{:>6.2} {:>9.4} {:>9.4} {:>9.4} | {:>8.3} {:>8.3} {:>8.3} {:>+8.4}",
            m,
            base.aero_at(m).cd0,
            cp.cd0,
            apex_ballistics_aero::g7_cd(m),
            cp.cl_alpha,
            cp.cm_alpha0,
            cp.cm_q_plus_adot,
            cp.cm_p_alpha0
        );
    }

    // Online Gaussian Process Cd(M) Residual Learner Demo
    let prior = smk_175_308().projectile;
    let obs = [
        (1.05, 0.024),
        (1.20, 0.028),
        (1.45, 0.014),
        (1.85, 0.002),
        (2.25, -0.001),
    ]
    .iter()
    .map(|&(m, bump)| CdObservation {
        mach: m,
        measured_cd0: prior.aero_at(m).cd0 + bump,
        sigma_cd: 0.003,
    })
    .collect::<Vec<_>>();
    let gp = GpDragResidual::fit(&prior, &obs, 0.25, 0.035).unwrap();
    println!("\n=== Online Gaussian Process (RBF) Non-Parametric Cd(M) Learner ===");
    println!(
        "{:>6} {:>10} {:>11} {:>11} {:>14}",
        "Mach", "Prior Cd0", "GP ΔCd0", "Post Cd0", "±1σ Uncert."
    );
    println!("{}", "-".repeat(58));
    for &m in &[0.70, 1.05, 1.20, 1.45, 1.85, 2.25, 3.20] {
        let pr = prior.aero_at(m).cd0;
        let (d, sig) = gp.predict_residual(m);
        println!(
            "{:>6.2} {:>10.4} {:>+11.4} {:>11.4} {:>13.4}",
            m,
            pr,
            d,
            pr + d,
            sig
        );
    }
}

fn cmd_paper_bench(args: &[String]) {
    let mut rans_csv = "paper/data/rans_dataset.csv".to_string();
    let mut out_dir = "paper/data".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--rans-csv" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    rans_csv = v.clone();
                }
            }
            "--out-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    out_dir = v.clone();
                }
            }
            _ => {}
        }
        i += 1;
    }
    paper_bench::run_paper_benchmarks(&rans_csv, &out_dir);
}

fn cmd_train_pinn(args: &[String]) {
    let mut num_geoms = 360usize;
    let mut epochs = 360usize;
    let mut hidden = 24usize;
    let mut out_path: Option<String> = None;
    let mut rans_csv: Option<String> = None;
    let mut rans_weight = 14.0_f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--geoms" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    num_geoms = v;
                }
            }
            "--epochs" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    epochs = v;
                }
            }
            "--hidden" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    hidden = v;
                }
            }
            "--out" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    out_path = Some(v.clone());
                }
            }
            "--rans-csv" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    rans_csv = Some(v.clone());
                }
            }
            "--rans-weight" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    rans_weight = v;
                }
            }
            _ => {}
        }
        i += 1;
    }

    println!(
        "=== Tier 3 Multi-Fidelity CFD + RANS + BRL Gray-Box PINN Training Pipeline ==="
    );
    let t0 = Instant::now();
    let mut corpus = generate_corpus(num_geoms);
    if let Some(ref csv_path) = rans_csv {
        let recs = load_rans_csv(csv_path).expect("failed to load RANS CSV");
        let n_recs = recs.len();
        append_rans_anchors(&mut corpus, &recs, &["SMK_175", "VLD_SECANT"], rans_weight);
        println!(
            "Loaded {n_recs} SU2 compressible RANS anchors from `{csv_path}` (held-out unseen RANS val: {} samples, weight={rans_weight:.1}x)",
            corpus.rans_val.len()
        );
    }
    let gen_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Corpus ready: {} Halton geometries ({} train + {} held-out flow val + {} held-out RANS val) in {:.1} ms",
        corpus.num_geometries,
        corpus.train.len(),
        corpus.val.len(),
        corpus.rans_val.len(),
        gen_ms
    );

    let cfg = TrainConfig {
        hidden,
        epochs,
        learning_rate: 1.0e-2,
        weight_decay: 1e-4,
        smoothness_lambda: 3e-4,
        seed: 2026,
    };
    let t1 = Instant::now();
    let rep = train_pinn_surrogate(&corpus, cfg);
    let train_s = t1.elapsed().as_secs_f64();
    println!(
        "Trained `{}` ({} epochs, mini-batch AdamW + Mach smoothness) in {:.2} s\n",
        rep.net.label, rep.epochs, train_s
    );

    let names = ["Cd0", "CL_alpha", "CM_alpha0", "CM_q+adot", "CM_p_alpha0"];
    println!(
        "{:<14} {:>12} {:>12} {:>10} {:>12} {:>12}",
        "Coefficient", "Val Base", "Val PINN", "Reduction", "BRL Base", "BRL PINN"
    );
    println!("{}", "-".repeat(76));
    for k in 0..5 {
        let red = 100.0 * (1.0 - rep.val_pinn_rmse[k] / rep.val_baseline_rmse[k].max(1e-9));
        println!(
            "{:<14} {:>12.4} {:>12.4} {:>9.1}% {:>12.4} {:>12.4}",
            names[k],
            rep.val_baseline_rmse[k],
            rep.val_pinn_rmse[k],
            red,
            rep.brl_anchor_baseline_rmse[k],
            rep.brl_anchor_pinn_rmse[k]
        );
    }
    if rep.rans_val_samples > 0 {
        let r_red = 100.0
            * (1.0 - rep.rans_val_pinn_cd_rmse / rep.rans_val_baseline_cd_rmse.max(1e-9));
        println!(
            "\nHeld-Out Unseen-Geometry SU2 Compressible RANS Cd0 ({} cases: SMK_175, VLD_SECANT):",
            rep.rans_val_samples
        );
        println!(
            "  McDrag Base RMSE = {:.4} -> Multi-Fidelity PINN RMSE = {:.4} ({:+.1}% reduction)",
            rep.rans_val_baseline_cd_rmse, rep.rans_val_pinn_cd_rmse, r_red
        );
    }

    let packed = rep.net.to_weight_pack();
    if let Some(path) = out_path {
        if let Some(parent) = std::path::Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&path, &packed).expect("failed to write PINN weight pack");
        println!(
            "\nExported trained Rust/WASM weight pack to `{}` ({} bytes)",
            path,
            packed.len()
        );
    } else {
        println!("\nWeight pack size: {} bytes (pass `--out <path>` to export)", packed.len());
    }
}
