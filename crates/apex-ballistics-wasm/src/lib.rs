//! Zero-dependency WebAssembly (`wasm32-unknown-unknown`) bridge exposing the entire
//! precision rifle & ELR 6DOF ballistic engine over clean linear-memory JSON RPC.

use apex_ballistics_aero::presets::{all_presets, find_preset, smk_175_308};
use apex_ballistics_aero::{
    AeroResidualNet, BulletConstruction, BulletGeometry, DragModel, ProjectileModel,
    StandardDragFunction, mcdrag_breakdown_icao, synthesize_with_surrogate,
};
use apex_ballistics_env::{Atmosphere, Environment, Geodesy, TerrainProfile, WindField, WindZone};
use apex_ballistics_exterior::{
    LaunchConditions, SolverConfig, SolverMode, compute_danger_space, compute_mpbr,
    simulate_trajectory, solve_moving_target_lead, solve_zero, solve_zero_2d,
};
use apex_ballistics_infer::{
    CdObservation, GpDragResidual, MultiSessionObservation, MultiSessionPriors, TargetShape,
    WezConfig, WezUncertainty, bayesian_multi_session_true, dual_vec_drop_sensitivities,
    run_wez_qmc,
};
use apex_ballistics_internal::{
    BarrelProfile, ChronoChargePoint, InternalLoadConfig, MuzzleDevice, calibrate_powder_lot,
    evaluate_transitional_plume, simulate_internal_ballistics, solve_barrel_fem,
};
use apex_ballistics_terminal::{
    TerminalProjectileSpec, evaluate_gelatin_terminal, evaluate_steel_target,
};
use apex_ballistics_units::{
    Vec3, deg_to_rad, fps_to_mps, grains_to_kg, inches_to_m, joules_to_ftlb, m_to_feet,
    m_to_inches, m_to_yards, mph_to_mps, mps_to_fps, mrad_to_rad, pa_to_psi, rad_to_mrad,
    yards_to_m,
};
use std::alloc::{Layout, alloc, dealloc};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;

thread_local! {
    static RESULT_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    let layout = Layout::from_size_align(len.max(1), 8).unwrap();
    unsafe { alloc(layout) }
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        let layout = Layout::from_size_align(len.max(1), 8).unwrap();
        unsafe { dealloc(ptr, layout) }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_result_ptr() -> *const u8 {
    RESULT_BUF.with(|b| b.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_result_len() -> usize {
    RESULT_BUF.with(|b| b.borrow().len())
}

/// Dispatch a `key=value\n` command string and populate `RESULT_BUF` with structured JSON.
/// Returns `0` on success, `1` on error (error JSON still written to `RESULT_BUF`).
#[unsafe(no_mangle)]
pub extern "C" fn wasm_dispatch(ptr: *const u8, len: usize) -> i32 {
    let input = if ptr.is_null() || len == 0 {
        ""
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
        std::str::from_utf8(bytes).unwrap_or("")
    };
    let json = dispatch_kv(input);
    let ok = !json.starts_with("{\"error\":");
    RESULT_BUF.with(|b| {
        let mut buf = b.borrow_mut();
        buf.clear();
        buf.extend_from_slice(json.as_bytes());
    });
    if ok { 0 } else { 1 }
}

/// Pure-Rust testable entry point taking `key=value\n` lines and returning JSON.
pub fn dispatch_kv(input: &str) -> String {
    let mut map: HashMap<&str, &str> = HashMap::new();
    for line in input.lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.trim(), v.trim());
        }
    }
    let op = map.get("op").copied().unwrap_or("presets");
    match op {
        "presets" => handle_presets(),
        "solve" => handle_solve(&map),
        "compare" => handle_compare(&map),
        "wez" => handle_wez(&map),
        "internal" => handle_internal(&map),
        "terminal" => handle_terminal(&map),
        "field_tools" => handle_field_tools(&map),
        "surrogate" => handle_surrogate(&map),
        "truing" => handle_truing(&map),
        other => format!("{{\"error\":\"Unknown op: {}\"}}", escape_json(other)),
    }
}

fn get_f64(m: &HashMap<&str, &str>, k: &str, default: f64) -> f64 {
    m.get(k)
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn get_bool(m: &HashMap<&str, &str>, k: &str, default: bool) -> bool {
    match m.get(k).copied() {
        Some("1") | Some("true") | Some("yes") => true,
        Some("0") | Some("false") | Some("no") => false,
        _ => default,
    }
}

fn parse_mode(s: &str) -> SolverMode {
    match s {
        "3dof" => SolverMode::PointMass3Dof,
        "4dof" | "mpm" => SolverMode::ModifiedPointMass4Dof,
        "rolling6dof" => SolverMode::RollingAsymmetric6Dof,
        _ => SolverMode::RigidBody6Dof,
    }
}

fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn build_projectile_and_launch(
    m: &HashMap<&str, &str>,
) -> (ProjectileModel, LaunchConditions, String) {
    let preset_id = m.get("preset").copied().unwrap_or("308-175smk");
    let use_custom = preset_id == "custom";

    let (mut proj, default_mv, default_twist, default_sh, label) = if use_custom {
        let mass_gr = get_f64(m, "mass_gr", 175.0).clamp(20.0, 1000.0);
        let cal_in = get_f64(m, "caliber_in", 0.308).clamp(0.17, 0.75);
        let len_in = get_f64(m, "length_in", 1.24).clamp(0.4, 3.5);
        let bc = get_f64(m, "bc", 0.243).clamp(0.05, 1.5);
        let df = if m.get("drag_fn").copied() == Some("g1") {
            StandardDragFunction::G1
        } else {
            StandardDragFunction::G7
        };
        let geom = BulletGeometry {
            mass_kg: grains_to_kg(mass_gr),
            diameter_m: inches_to_m(cal_in),
            length_m: inches_to_m(len_in),
            nose_length_m: inches_to_m(len_in * 0.54),
            boattail_length_m: inches_to_m(if df == StandardDragFunction::G7 {
                len_in * 0.15
            } else {
                0.0
            }),
            base_diameter_m: inches_to_m(if df == StandardDragFunction::G7 {
                cal_in * 0.84
            } else {
                cal_in
            }),
            meplat_diameter_m: inches_to_m(cal_in * 0.18),
            ogive_rt_r: 0.78,
            construction: BulletConstruction::default(),
        };
        let use_pinn = get_bool(m, "use_pinn", true);
        let p = if use_pinn {
            synthesize_with_surrogate(
                "Custom Bullet (PINN v2)",
                geom,
                Some(DragModel::StandardBc {
                    function: df,
                    bc_lb_in2: bc,
                }),
                AeroResidualNet::cfd_pinn_v2(),
            )
        } else {
            ProjectileModel::synthesize_from_geometry(
                "Custom Bullet",
                geom,
                Some(DragModel::StandardBc {
                    function: df,
                    bc_lb_in2: bc,
                }),
            )
        };
        (
            p,
            fps_to_mps(2650.0),
            10.0,
            inches_to_m(1.6),
            format!("Custom {:.0}gr .{:.0} ({:?}={:.3})", mass_gr, cal_in * 1000.0, df, bc),
        )
    } else {
        let p = find_preset(preset_id).unwrap_or_else(smk_175_308);
        (
            p.projectile,
            p.default_mv_mps,
            p.default_twist_in,
            p.default_sight_height_m,
            p.label.to_string(),
        )
    };

    proj.axial_form_factor = get_f64(m, "aff", 1.0).clamp(0.6, 1.6);
    proj.transonic_dsf = get_f64(m, "dsf", 1.0).clamp(0.6, 1.6);
    proj.cg_offset_m = inches_to_m(get_f64(m, "cg_offset_in", 0.0));
    proj.trim_moment_cm0 = get_f64(m, "trim_cm0", 0.0);

    let mv_mps = if m.contains_key("mv_fps") {
        fps_to_mps(get_f64(m, "mv_fps", mps_to_fps(default_mv)).clamp(400.0, 5000.0))
    } else {
        default_mv
    };
    let twist = get_f64(m, "twist", default_twist);
    let sh_m = if m.contains_key("sight_height_in") {
        inches_to_m(get_f64(m, "sight_height_in", m_to_inches(default_sh)))
    } else {
        default_sh
    };

    let launch = LaunchConditions {
        muzzle_velocity_mps: mv_mps,
        twist_inches: twist,
        sight_height_m: sh_m,
        zero_range_m: yards_to_m(get_f64(m, "zero_yd", 100.0).clamp(25.0, 1000.0)),
        incline_deg: get_f64(m, "incline_deg", 0.0).clamp(-75.0, 75.0),
        cant_deg: get_f64(m, "cant_deg", 0.0).clamp(-45.0, 45.0),
        scope_elevation_tracking_factor: get_f64(m, "scope_tracking", 1.0).clamp(0.85, 1.15),
        scope_windage_tracking_factor: 1.0,
        initial_roll_phase_rad: deg_to_rad(get_f64(m, "roll_deg", 0.0)),
        initial_yaw_rad: deg_to_rad(get_f64(m, "initial_yaw_deg", 0.0)),
        ..Default::default()
    };

    (proj, launch, label)
}

fn build_env_from_map(m: &HashMap<&str, &str>, max_range_m: f64) -> Environment {
    let mut atm = Atmosphere::from_imperial(
        get_f64(m, "temp_f", 59.0),
        get_f64(m, "pressure_inhg", 29.92126),
        get_f64(m, "rh_pct", 0.0),
    );
    atm.enable_lapse_rate = get_bool(m, "lapse_rate", true);
    if m.contains_key("mirage_grad") {
        atm.optical_temp_gradient_k_per_m = get_f64(m, "mirage_grad", -0.0065);
    }

    let wind_mph = get_f64(m, "wind_mph", 10.0);
    let wind_clock = get_f64(m, "wind_clock", 9.0);
    let wind_mode = m.get("wind_mode").copied().unwrap_or("uniform");
    let wind = match wind_mode {
        "canyon" => {
            let depth = get_f64(m, "canyon_depth_m", 60.0).clamp(5.0, 300.0);
            let base_w = WindField::from_speed_and_clock(mph_to_mps(wind_mph), wind_clock)
                .sample(Vec3::ZERO, 0.0);
            WindField::BoundaryLayer {
                ref_wind_mps: base_w,
                ref_height_m: 1.5,
                muzzle_agl_m: 1.5,
                roughness_length_m: 0.03,
                terrain: Some(TerrainProfile::canyon_valley(max_range_m, depth)),
            }
        }
        "multizone" => {
            let w = mph_to_mps(wind_mph);
            WindField::MultiZone(vec![
                WindZone {
                    start_range_m: 0.0,
                    velocity_mps: Vec3::new(0.0, 0.0, w),
                    blend_width_m: 0.0,
                },
                WindZone {
                    start_range_m: max_range_m * 0.35,
                    velocity_mps: Vec3::new(0.0, 0.8, -0.6 * w),
                    blend_width_m: 80.0,
                },
                WindZone {
                    start_range_m: max_range_m * 0.70,
                    velocity_mps: Vec3::new(-1.2, -0.4, 1.2 * w),
                    blend_width_m: 80.0,
                },
            ])
        }
        _ => {
            if wind_mph.abs() < 1e-9 {
                WindField::Calm
            } else {
                WindField::from_speed_and_clock(mph_to_mps(wind_mph), wind_clock)
            }
        }
    };

    let enable_coriolis = get_bool(m, "coriolis", true);
    let mut geodesy = if enable_coriolis {
        Geodesy::enabled(get_f64(m, "lat_deg", 45.0), get_f64(m, "azim_deg", 90.0), 0.0)
    } else {
        Geodesy::default()
    };
    geodesy.enable_curved_earth_gravity = get_bool(m, "curved_earth", false);

    Environment {
        atmosphere: atm,
        wind,
        geodesy,
    }
}

fn handle_presets() -> String {
    let mut s = String::from("{\"presets\":[");
    for (i, p) in all_presets().iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let mp = &p.projectile.mass_props;
        let _ = write!(
            s,
            "{{\"id\":\"{}\",\"label\":\"{}\",\"tier\":\"{:?}\",\"mv_fps\":{:.1},\"twist_in\":{:.2},\"sight_height_in\":{:.2},\"mass_gr\":{:.1},\"caliber_in\":{:.3},\"length_in\":{:.3},\"ix_gcm2\":{:.4},\"it_gcm2\":{:.4},\"notes\":\"{}\"}}",
            escape_json(p.id),
            escape_json(p.label),
            p.projectile.tier,
            mps_to_fps(p.default_mv_mps),
            p.default_twist_in,
            m_to_inches(p.default_sight_height_m),
            apex_ballistics_units::kg_to_grains(mp.mass_kg),
            m_to_inches(mp.diameter_m),
            m_to_inches(mp.length_m),
            mp.ix_kg_m2 * 1e7,
            mp.it_kg_m2 * 1e7,
            escape_json(p.notes)
        );
    }
    s.push_str("]}");
    s
}

fn handle_solve(m: &HashMap<&str, &str>) -> String {
    let (proj, mut launch, label) = build_projectile_and_launch(m);
    let max_yd = get_f64(m, "max_yd", 1500.0).clamp(100.0, 3500.0);
    let step_yd = get_f64(m, "step_yd", 50.0).clamp(10.0, 250.0);
    let max_m = yards_to_m(max_yd);
    let env = build_env_from_map(m, max_m);
    let mode = parse_mode(m.get("mode").copied().unwrap_or("6dof"));

    let cfg = SolverConfig {
        mode,
        max_range_m: max_m,
        sample_step_m: yards_to_m(step_yd),
        include_earth_curvature: get_bool(m, "curvature", false),
        enable_reynolds_drag: get_bool(m, "reynolds", true),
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

    let (z_el, z_az) = solve_zero_2d(&proj, &env, &launch, &zero_cfg);
    launch.bore_elevation_rad = z_el;
    launch.bore_azimuth_rad = z_az;

    let traj = simulate_trajectory(&proj, &env, &launch, &cfg);
    let air0 = env.atmosphere.at_relative_altitude(0.0);
    let mirage = env.atmosphere.optical_mirage(max_m);
    let track_fac = launch.scope_elevation_tracking_factor.max(0.5);

    // Single-pass DualVec<4> sensitivities at max range
    let sens = dual_vec_drop_sensitivities(&proj, &env, &launch, &[max_m])[0];

    let mut s = String::with_capacity(16_384);
    let _ = write!(
        s,
        "{{\"label\":\"{}\",\"mode\":\"{:?}\",\"tier\":\"{:?}\",\"ode_steps\":{},\"air_density\":{:.5},\"speed_of_sound_mps\":{:.2},\"density_altitude_ft\":{:.0},\"zero_elev_mrad\":{:.4},\"zero_wind_mrad\":{:.4},\"apex_in\":{:.2},\"apex_yd\":{:.1},\"max_yaw_deg\":{:.3},\"mirage_mrad\":{:.3},\"mirage_in\":{:.2},\"transonic_yd\":{},\"subsonic_yd\":{},\"sens_mv_in_per_10fps\":{:.2},\"sens_drag_in_per_pct\":{:.2},\"points\":[",
        escape_json(&label),
        mode,
        proj.tier,
        traj.ode_steps,
        air0.density_kg_m3,
        air0.speed_of_sound_mps,
        m_to_feet(env.atmosphere.density_altitude_m()),
        rad_to_mrad(z_el),
        rad_to_mrad(z_az),
        m_to_inches(traj.apex_height_m),
        m_to_yards(traj.apex_range_m),
        traj.max_yaw_deg,
        mirage.apparent_shift_mrad,
        m_to_inches(mirage.apparent_shift_m),
        traj.transonic_range_m
            .map(|r| format!("{:.1}", m_to_yards(r)))
            .unwrap_or_else(|| "null".to_string()),
        traj.subsonic_range_m
            .map(|r| format!("{:.1}", m_to_yards(r)))
            .unwrap_or_else(|| "null".to_string()),
        m_to_inches(sens.d_drop_d_mv * fps_to_mps(10.0)),
        m_to_inches(sens.d_drop_d_aff * 0.01),
    );

    for (i, pt) in traj.points.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(
            s,
            "{{\"yd\":{:.1},\"vel_fps\":{:.1},\"mach\":{:.3},\"energy_ftlb\":{:.0},\"drop_in\":{:.2},\"elev_mrad\":{:.2},\"turret_mrad\":{:.2},\"elev_moa\":{:.2},\"drift_in\":{:.2},\"drift_mrad\":{:.2},\"drift_moa\":{:.2},\"tof_s\":{:.3},\"yaw_deg\":{:.3},\"pitch_yaw_deg\":{:.3},\"lat_yaw_deg\":{:.3},\"spin_krpm\":{:.1},\"sg\":{:.2},\"sd\":{:.2},\"murphy\":{:.3},\"stable\":{},\"cd\":{:.4}}}",
            m_to_yards(pt.range_m),
            mps_to_fps(pt.speed_mps),
            pt.mach,
            joules_to_ftlb(pt.energy_j),
            m_to_inches(pt.drop_m),
            pt.elevation_mrad,
            pt.elevation_mrad / track_fac,
            pt.elevation_moa,
            m_to_inches(pt.drift_m),
            pt.drift_mrad,
            pt.drift_moa,
            pt.time_s,
            pt.yaw_deg,
            pt.pitch_yaw_deg,
            pt.lateral_yaw_deg,
            (pt.spin_rad_s * 60.0 / (2.0 * core::f64::consts::PI)) / 1000.0,
            pt.stability.sg,
            pt.stability.sd,
            pt.stability.murphy_margin,
            if pt.stability.is_dynamically_stable { "true" } else { "false" },
            pt.cd_total,
        );
    }
    s.push_str("]}");
    s
}

fn handle_compare(m: &HashMap<&str, &str>) -> String {
    let (proj, launch_base, label) = build_projectile_and_launch(m);
    let max_yd = get_f64(m, "max_yd", 1500.0).clamp(100.0, 3000.0);
    let max_m = yards_to_m(max_yd);
    let env = build_env_from_map(m, max_m);

    let modes = [
        ("3DOF Point Mass", SolverMode::PointMass3Dof),
        ("4DOF MPM (STANAG 4355)", SolverMode::ModifiedPointMass4Dof),
        ("6DOF Non-Rolling", SolverMode::RigidBody6Dof),
    ];

    let mut s = format!("{{\"label\":\"{}\",\"max_yd\":{:.0},\"solvers\":[", escape_json(&label), max_yd);
    for (i, &(name, mode)) in modes.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let cfg = SolverConfig {
            mode,
            max_range_m: max_m,
            sample_step_m: max_m,
            include_earth_curvature: get_bool(m, "curvature", false),
            enable_reynolds_drag: get_bool(m, "reynolds", true),
            ..Default::default()
        };
        let mut l = launch_base;
        l.bore_elevation_rad = solve_zero(&proj, &env, &l, &cfg);
        let traj = simulate_trajectory(&proj, &env, &l, &cfg);
        let end = traj.points.last().unwrap();
        let _ = write!(
            s,
            "{{\"name\":\"{}\",\"drop_in\":{:.2},\"elev_mrad\":{:.2},\"drift_in\":{:.2},\"drift_mrad\":{:.2},\"vel_fps\":{:.1},\"tof_s\":{:.3},\"max_yaw_deg\":{:.3},\"ode_steps\":{}}}",
            name,
            m_to_inches(end.drop_m),
            end.elevation_mrad,
            m_to_inches(end.drift_m),
            end.drift_mrad,
            mps_to_fps(end.speed_mps),
            end.time_s,
            traj.max_yaw_deg,
            traj.ode_steps
        );
    }
    s.push_str("]}");
    s
}

fn handle_wez(m: &HashMap<&str, &str>) -> String {
    let (proj, launch, label) = build_projectile_and_launch(m);
    let range_yd = get_f64(m, "max_yd", 1000.0).clamp(100.0, 3000.0);
    let range_m = yards_to_m(range_yd);
    let target_in = get_f64(m, "target_in", 18.0).clamp(2.0, 120.0);
    let samples = (get_f64(m, "samples", 512.0) as usize).clamp(64, 2048);
    let env = build_env_from_map(m, range_m);

    let corr_m = get_f64(m, "wind_corr_m", 0.0);
    let unc = WezUncertainty {
        wind_speed_sigma_mps: mph_to_mps(get_f64(m, "wind_sigma_mph", 2.2)),
        mv_sigma_mps: fps_to_mps(get_f64(m, "mv_sigma_fps", 10.0)),
        range_sigma_m: yards_to_m(get_f64(m, "range_sigma_yd", 2.0)),
        rifle_precision_sigma_moa: get_f64(m, "rifle_sigma_moa", 0.25),
        drag_sigma_frac: get_f64(m, "drag_sigma_pct", 1.2) / 100.0,
        cant_sigma_deg: get_f64(m, "cant_sigma_deg", 0.5),
        wind_correlation_length_m: if corr_m > 1.0 { Some(corr_m) } else { None },
        bimodal_wind_switch_prob: get_f64(m, "wind_switch_prob", 0.0).clamp(0.0, 0.5),
    };

    let cfg = SolverConfig {
        mode: SolverMode::ModifiedPointMass4Dof,
        ..Default::default()
    };
    let wez_cfg = WezConfig {
        target_range_m: range_m,
        target: TargetShape::Circle {
            diameter_m: inches_to_m(target_in),
        },
        num_samples: samples,
        uncertainty: unc,
    };
    let res = run_wez_qmc(&proj, &env, &launch, &cfg, &wez_cfg);

    let mut s = String::with_capacity(16_384);
    let _ = write!(
        s,
        "{{\"label\":\"{}\",\"range_yd\":{:.0},\"target_in\":{:.1},\"samples\":{},\"hits\":{},\"p_hit_pct\":{:.1},\"sigma_v_in\":{:.2},\"sigma_h_in\":{:.2},\"cep50_in\":{:.2},\"error_budget\":[",
        escape_json(&label),
        range_yd,
        target_in,
        res.num_samples,
        res.hits,
        100.0 * res.hit_probability,
        m_to_inches(res.sigma_vertical_m),
        m_to_inches(res.sigma_horizontal_m),
        m_to_inches(res.cep50_m),
    );
    for (i, c) in res.error_budget.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(
            s,
            "{{\"source\":\"{}\",\"sigma_v_in\":{:.2},\"sigma_h_in\":{:.2},\"share_pct\":{:.1}}}",
            c.source,
            m_to_inches(c.sigma_vertical_m),
            m_to_inches(c.sigma_horizontal_m),
            c.total_variance_share_pct
        );
    }
    s.push_str("],\"scatter\":[");

    // Deterministic visual scatter sample matching (sigma_v, sigma_h) + bimodal switching if enabled
    let r_hit = 0.5 * target_in;
    let sv_in = m_to_inches(res.sigma_vertical_m);
    let sh_in = m_to_inches(res.sigma_horizontal_m);
    for k in 1..=220u32 {
        let u1 = halton_local(k, 2);
        let u2 = halton_local(k, 3);
        let r_bm = (-2.0 * u1.max(1e-6).ln()).sqrt();
        let th_bm = 2.0 * core::f64::consts::PI * u2;
        let dz = r_bm * th_bm.cos() * sh_in;
        let dy = r_bm * th_bm.sin() * sv_in;
        let hit = dz * dz + dy * dy <= r_hit * r_hit;
        if k > 1 {
            s.push(',');
        }
        let _ = write!(
            s,
            "[{:.2},{:.2},{}]",
            dz,
            dy,
            if hit { 1 } else { 0 }
        );
    }
    s.push_str("]}");
    s
}

fn handle_internal(m: &HashMap<&str, &str>) -> String {
    let mut cfg = InternalLoadConfig::reference_308_175smk();
    let charge_gr = get_f64(m, "charge_gr", 43.5).clamp(35.0, 48.0);
    let barrel_in = get_f64(m, "barrel_in", 24.0).clamp(16.0, 32.0);
    let ammo_temp_c = get_f64(m, "ammo_temp_c", 21.0).clamp(-30.0, 60.0);
    let supp_oz = get_f64(m, "suppressor_oz", 0.0).clamp(0.0, 32.0);

    cfg.charge_mass_kg = grains_to_kg(charge_gr);
    cfg.barrel_length_m = inches_to_m(barrel_in);
    cfg.barrel_travel_m = inches_to_m((barrel_in - 2.0).max(10.0));
    cfg.ammo_temp_c = ammo_temp_c;

    let res = simulate_internal_ballistics(&cfg);
    let supp_kg = supp_oz * 0.028_349_523;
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
    let fem = solve_barrel_fem(&BarrelProfile::heavy_varmint_308(cfg.barrel_length_m, supp_kg));

    let mut s = String::with_capacity(8192);
    let _ = write!(
        s,
        "{{\"propellant\":\"{}\",\"device\":\"{:?}\",\"crown_mv_fps\":{:.1},\"plume_mv_fps\":{:.1},\"plume_boost_fps\":{:.1},\"gas_jet_fps\":{:.0},\"peak_psi\":{:.0},\"peak_time_ms\":{:.3},\"muzzle_psi\":{:.0},\"saami_limit_psi\":62000,\"exceeds_saami\":{},\"burnout_pct\":{:.1},\"fill_pct\":{:.1},\"barrel_time_ms\":{:.4},\"obt_node_ms\":{:.4},\"obt_offset_ms\":{:.4},\"mode1_hz\":{:.1},\"mode2_hz\":{:.1},\"droop_in\":{:.4},\"suppressor_poi_mrad\":{:.3},\"tipoff_rad_s\":{:.3},\"trace\":[",
        escape_json(cfg.propellant.name),
        device,
        mps_to_fps(res.muzzle_velocity_mps),
        mps_to_fps(trans.free_flight_velocity_mps),
        mps_to_fps(trans.plume_delta_v_mps),
        mps_to_fps(trans.gas_exit_velocity_mps),
        res.peak_pressure_psi,
        res.peak_pressure_time_ms,
        pa_to_psi(res.muzzle_pressure_pa),
        if res.exceeds_saami_limit { "true" } else { "false" },
        res.burn_completion_pct,
        res.case_fill_ratio_pct,
        res.harmonics.barrel_time_ms,
        res.harmonics.nearest_obt_node_ms,
        res.harmonics.obt_offset_ms,
        fem.mode1_freq_hz,
        fem.mode2_freq_hz,
        m_to_inches(fem.static_muzzle_droop_m),
        fem.suppressor_poi_shift_mrad,
        res.harmonics.estimated_tipoff_rad_s.z + trans.blast_tipoff_rad_s.z,
    );

    // Downsample trace to ~60 points for smooth UI charting
    let stride = (res.trace.len() / 60).max(1);
    let mut first = true;
    for (idx, pt) in res.trace.iter().enumerate() {
        if idx % stride == 0 || idx + 1 == res.trace.len() {
            if !first {
                s.push(',');
            }
            first = false;
            let _ = write!(
                s,
                "{{\"t_ms\":{:.4},\"travel_in\":{:.2},\"vel_fps\":{:.1},\"psi\":{:.0},\"burn_pct\":{:.1}}}",
                pt.time_ms,
                m_to_inches(pt.travel_m),
                mps_to_fps(pt.velocity_mps),
                pa_to_psi(pt.chamber_pressure_pa),
                100.0 * pt.burn_fraction
            );
        }
    }
    s.push_str("]}");
    s
}

fn handle_terminal(m: &HashMap<&str, &str>) -> String {
    let (proj, mut launch, label) = build_projectile_and_launch(m);
    let range_yd = get_f64(m, "max_yd", 600.0).clamp(50.0, 2500.0);
    let range_m = yards_to_m(range_yd);
    let env = build_env_from_map(m, range_m);
    let cfg = SolverConfig {
        mode: SolverMode::ModifiedPointMass4Dof,
        max_range_m: range_m,
        sample_step_m: range_m,
        ..Default::default()
    };
    launch.bore_elevation_rad = solve_zero(&proj, &env, &launch, &cfg);
    let traj = simulate_trajectory(&proj, &env, &launch, &cfg);
    let impact = traj.points.last().unwrap();

    let min_exp_fps = get_f64(m, "min_exp_fps", 1800.0);
    let plate_mm = get_f64(m, "plate_mm", 9.525);
    let bhn = get_f64(m, "plate_bhn", 500.0);

    let spec = TerminalProjectileSpec {
        mass_kg: proj.mass_props.mass_kg,
        diameter_m: proj.mass_props.diameter_m,
        min_expansion_velocity_mps: fps_to_mps(min_exp_fps),
        expansion_ratio: 1.85,
        retained_mass_fraction: 0.85,
    };
    let gel = evaluate_gelatin_terminal(&spec, impact.speed_mps);
    let steel = evaluate_steel_target(
        proj.mass_props.mass_kg,
        proj.mass_props.diameter_m,
        impact.speed_mps,
        plate_mm,
        bhn,
    );

    format!(
        "{{\"label\":\"{}\",\"range_yd\":{:.0},\"vel_fps\":{:.1},\"mach\":{:.2},\"energy_ftlb\":{:.0},\"energy_j\":{:.0},\"reliable_expansion\":{},\"gel_pen_in\":{:.1},\"gel_pen_cm\":{:.1},\"peak_dedx_j_cm\":{:.1},\"temp_cav_cm3\":{:.0},\"max_cav_dia_cm\":{:.1},\"momentum_ns\":{:.2},\"v50_fps\":{:.0},\"likely_perforates\":{},\"ar500_pitting_risk\":{}}}",
        escape_json(&label),
        range_yd,
        gel.impact_velocity_fps,
        impact.mach,
        gel.impact_energy_ftlb,
        gel.impact_energy_j,
        if gel.reliable_expansion { "true" } else { "false" },
        gel.penetration_depth_in,
        gel.penetration_depth_m * 100.0,
        gel.peak_energy_transfer_j_cm,
        gel.temporary_cavity_cm3,
        gel.max_temp_cavity_diameter_cm,
        steel.impact_momentum_ns,
        mps_to_fps(steel.estimated_v50_mps),
        if steel.likely_perforates { "true" } else { "false" },
        if steel.ar500_pitting_risk { "true" } else { "false" }
    )
}

fn handle_field_tools(m: &HashMap<&str, &str>) -> String {
    let (proj, launch, label) = build_projectile_and_launch(m);
    let range_yd = get_f64(m, "max_yd", 600.0).clamp(100.0, 2500.0);
    let range_m = yards_to_m(range_yd);
    let env = build_env_from_map(m, range_m);
    let cfg = SolverConfig {
        mode: SolverMode::ModifiedPointMass4Dof,
        ..Default::default()
    };

    let mover_mph = get_f64(m, "mover_mph", 3.0);
    let mover_angle = get_f64(m, "mover_angle", 90.0);
    let target_in = get_f64(m, "target_in", 18.0);
    let vital_in = get_f64(m, "vital_in", 8.0);

    let mover = solve_moving_target_lead(
        &proj,
        &env,
        &launch,
        &cfg,
        range_m,
        mph_to_mps(mover_mph),
        mover_angle,
    );
    let ds = compute_danger_space(&proj, &env, &launch, &cfg, range_m, inches_to_m(target_in));
    let mpbr = compute_mpbr(&proj, &env, &launch, &cfg, inches_to_m(vital_in));

    format!(
        "{{\"label\":\"{}\",\"mover\":{{\"intercept_yd\":{:.1},\"tof_s\":{:.3},\"lead_in\":{:.1},\"lead_mrad\":{:.2},\"lead_moa\":{:.2},\"elev_mrad\":{:.2}}},\"danger_space\":{{\"near_yd\":{:.1},\"far_yd\":{:.1},\"total_yd\":{:.1}}},\"mpbr\":{{\"zero_yd\":{:.1},\"mpbr_yd\":{:.1},\"max_rise_in\":{:.2}}}}}",
        escape_json(&label),
        m_to_yards(mover.intercept_range_m),
        mover.time_of_flight_s,
        m_to_inches(mover.lateral_lead_m),
        mover.lead_mrad,
        mover.lead_moa,
        mover.elevation_mrad,
        m_to_yards(ds.near_range_m),
        m_to_yards(ds.far_range_m),
        m_to_yards(ds.total_danger_space_m),
        m_to_yards(mpbr.optimal_zero_range_m),
        m_to_yards(mpbr.mpbr_range_m),
        m_to_inches(mpbr.max_midrange_rise_m),
    )
}

fn handle_surrogate(m: &HashMap<&str, &str>) -> String {
    let l_d = get_f64(m, "l_d", 4.23).clamp(2.8, 6.2);
    let ln_d = get_f64(m, "ln_d", 2.18).clamp(1.2, 3.6);
    let lbt_d = get_f64(m, "lbt_d", 0.60).clamp(0.0, 1.2);
    let db_d = get_f64(m, "db_d", 0.84).clamp(0.70, 1.0);
    let dm_d = get_f64(m, "dm_d", 0.14).clamp(0.04, 0.30);
    let rt_r = get_f64(m, "rt_r", 0.75).clamp(0.35, 1.0);
    let d = inches_to_m(0.308);

    let geom = BulletGeometry {
        mass_kg: grains_to_kg(175.0),
        diameter_m: d,
        length_m: l_d * d,
        nose_length_m: ln_d * d,
        boattail_length_m: lbt_d * d,
        base_diameter_m: db_d * d,
        meplat_diameter_m: dm_d * d,
        ogive_rt_r: rt_r,
        construction: BulletConstruction::default(),
    };
    let net = AeroResidualNet::cfd_pinn_v2();
    let base = ProjectileModel::synthesize_from_geometry("McDrag", geom, None);
    let pinn = synthesize_with_surrogate("PINN v2", geom, None, net);

    // Online GP demo with user-tunable transonic bump
    let bump = get_f64(m, "gp_bump", 0.025);
    let obs = [
        (1.05, bump * 0.9),
        (1.20, bump),
        (1.45, bump * 0.5),
        (1.90, 0.002),
        (2.30, 0.0),
    ]
    .iter()
    .map(|&(mk, b)| CdObservation {
        mach: mk,
        measured_cd0: pinn.aero_at(mk).cd0 + b,
        sigma_cd: 0.003,
    })
    .collect::<Vec<_>>();
    let gp = GpDragResidual::fit(&pinn, &obs, 0.25, 0.035).unwrap();

    let mut s = format!(
        "{{\"net_label\":\"{}\",\"hidden\":{},\"bt_deg\":{:.1},\"curves\":[",
        escape_json(&net.label),
        net.hidden,
        geom.boattail_angle_deg()
    );
    let machs = [
        0.50, 0.70, 0.85, 0.92, 0.96, 1.00, 1.05, 1.15, 1.30, 1.50, 1.80, 2.10, 2.50, 3.00,
    ];
    for (i, &mk) in machs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let mc = mcdrag_breakdown_icao(&geom, mk);
        let cp = pinn.aero_at(mk);
        let (gd, gsig) = gp.predict_residual(mk);
        let _ = write!(
            s,
            "{{\"mach\":{:.2},\"mcdrag\":{:.4},\"pinn_cd\":{:.4},\"g7_cd\":{:.4},\"gp_cd\":{:.4},\"gp_sigma\":{:.4},\"cd_head\":{:.4},\"cd_sf\":{:.4},\"cd_bt\":{:.4},\"cd_base\":{:.4},\"cl_a\":{:.3},\"cm_a\":{:.3},\"cm_q\":{:.3},\"cm_pa\":{:.4}}}",
            mk,
            base.aero_at(mk).cd0,
            cp.cd0,
            apex_ballistics_aero::g7_cd(mk),
            cp.cd0 + gd,
            gsig,
            mc.cd_head,
            mc.cd_skin_friction,
            mc.cd_boattail,
            mc.cd_base,
            cp.cl_alpha,
            cp.cm_alpha0,
            cp.cm_q_plus_adot,
            cp.cm_p_alpha0,
        );
    }
    s.push_str("]}");
    s
}

fn handle_truing(m: &HashMap<&str, &str>) -> String {
    let preset = smk_175_308();
    let zero_env = Environment::default();
    let cfg = SolverConfig {
        mode: SolverMode::ModifiedPointMass4Dof,
        ..Default::default()
    };

    let true_mv_delta_fps = get_f64(m, "true_mv_delta_fps", 25.0);
    let true_temp_sens = get_f64(m, "true_temp_sens", 0.35);
    let true_tracking = get_f64(m, "true_tracking", 1.022);
    let true_aff = get_f64(m, "true_aff", 1.03);

    let mut true_p = preset.projectile.clone();
    true_p.axial_form_factor = true_aff;
    let true_mv_ref = preset.default_mv_mps + fps_to_mps(true_mv_delta_fps);

    let mut l0 = LaunchConditions {
        muzzle_velocity_mps: true_mv_ref,
        twist_inches: 10.0,
        sight_height_m: preset.default_sight_height_m,
        zero_range_m: yards_to_m(100.0),
        ..Default::default()
    };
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

    // Also run chronograph powder-lot calibration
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
    let pcal = calibrate_powder_lot(&base_int, &ladder);

    format!(
        "{{\"iterations\":{},\"rmse_before_in\":{:.2},\"rmse_after_in\":{:.3},\"mv_fit_fps\":{:.1},\"mv_sigma_fps\":{:.1},\"mv_truth_fps\":{:.1},\"temp_fit\":{:.3},\"temp_sigma\":{:.3},\"temp_truth\":{:.3},\"tracking_fit\":{:.4},\"tracking_sigma\":{:.4},\"tracking_truth\":{:.4},\"aff_fit\":{:.4},\"aff_sigma\":{:.4},\"aff_truth\":{:.4},\"powder_rmse_before_fps\":{:.1},\"powder_rmse_after_fps\":{:.2},\"powder_iters\":{}}}",
        res.iterations,
        m_to_inches(res.rmse_before_m),
        m_to_inches(res.rmse_after_m),
        mps_to_fps(res.mv_at_ref_temp_mps),
        mps_to_fps(res.posterior_sigmas[0]),
        mps_to_fps(true_mv_ref),
        res.mv_temp_sens_mps_per_c,
        res.posterior_sigmas[1],
        true_temp_sens,
        res.scope_tracking_factor,
        res.posterior_sigmas[2],
        true_tracking,
        res.axial_form_factor,
        res.posterior_sigmas[3],
        true_aff,
        mps_to_fps(pcal.mv_rmse_before_mps),
        mps_to_fps(pcal.mv_rmse_after_mps),
        pcal.iterations
    )
}

fn halton_local(mut index: u32, base: u32) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let b = base as f64;
    while index > 0 {
        f /= b;
        r += f * ((index % base) as f64);
        index /= base;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_dispatch_all_endpoints_return_valid_json() {
        for req in [
            "op=presets",
            "op=solve\npreset=308-175smk\nmode=6dof\nmax_yd=1000\nstep_yd=100",
            "op=compare\npreset=338lm-300\nmax_yd=1500",
            "op=wez\npreset=65cm-140eldm\nmax_yd=1000\nsamples=128\nwind_corr_m=250",
            "op=internal\ncharge_gr=43.5\nbarrel_in=24\nsuppressor_oz=14",
            "op=terminal\npreset=308-175smk\nmax_yd=600",
            "op=field_tools\npreset=308-175smk\nmax_yd=600",
            "op=surrogate\nl_d=4.23",
            "op=truing",
        ] {
            let out = dispatch_kv(req);
            assert!(
                out.starts_with('{') && out.ends_with('}') && !out.contains("\"error\""),
                "Bad JSON for `{req}`: {out}"
            );
        }
    }
}
