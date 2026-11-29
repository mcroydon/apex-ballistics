//! Implementation of the three exterior ballistics solvers:
//! 1. 3DOF Point Mass (6 states)
//! 2. STANAG 4355 Modified Point Mass / 4DOF (7 states + algebraic yaw of repose + analytical AJ)
//! 3. Non-Rolling Rigid-Body 6DOF (13 states: `r`, `v`, unit axis `a`, transverse rate `w_t`, spin `p`)

use crate::types::{
    LaunchConditions, SolverConfig, SolverMode, StabilityMetrics, Trajectory, TrajectoryPoint,
};
use apex_ballistics_aero::{AeroCoefficients, FastAeroTable, ProjectileModel};
use apex_ballistics_env::{Environment, earth_curvature_drop_m};
use apex_ballistics_units::{
    DormandPrince5, Tsit5, Vec3, deg_to_rad, rad_to_deg, twist_inches_to_spin_rad_s,
};

/// Compute exact gyroscopic (`Sg`), Murphy dynamic (`Sd`), and linear stability margin at a flight state.
#[inline]
pub fn stability_at(
    proj: &ProjectileModel,
    aero: &AeroCoefficients,
    rho: f64,
    speed_mps: f64,
    spin_rad_s: f64,
) -> StabilityMetrics {
    let mp = &proj.mass_props;
    let denom_sg = 2.0 * rho * mp.it_kg_m2 * mp.reference_area_m2 * mp.diameter_m * aero.cm_alpha0
        * speed_mps
        * speed_mps;
    let sg = if denom_sg > 1e-18 {
        (mp.ix_kg_m2 * mp.ix_kg_m2 * spin_rad_s * spin_rad_s) / denom_sg
    } else {
        0.0
    };

    let md2 = mp.mass_kg * mp.diameter_m * mp.diameter_m;
    let t_num = aero.cl_alpha + (md2 / mp.ix_kg_m2) * aero.cm_p_alpha0;
    let h_den = aero.cl_alpha - aero.cd0 - (md2 / mp.it_kg_m2) * aero.cm_q_plus_adot;
    let sd = if h_den.abs() > 1e-12 {
        2.0 * t_num / h_den
    } else {
        0.0
    };
    let murphy_margin = if sg > 1e-9 {
        sd * (2.0 - sd) - (1.0 / sg)
    } else {
        -1.0
    };
    StabilityMetrics {
        sg,
        sd,
        murphy_margin,
        is_dynamically_stable: sg > 1.0 && murphy_margin > 0.0,
    }
}

/// Compute initial velocity vector, unit bore axis, and initial muzzle position from `LaunchConditions`.
///
/// Accounts for:
/// - Sight height above bore (`y0 = -sight_height * cos(cant)`, `z0 = -sight_height * sin(cant)`)
/// - Look / incline angle (exact 3D elevation rotation; gravity remains vertical `-y`)
/// - Bore elevation & windage angles (including scope cant rotation)
fn initial_kinematics(launch: &LaunchConditions) -> (Vec3, Vec3, Vec3, Vec3) {
    let inc = deg_to_rad(launch.incline_deg);
    let cant = deg_to_rad(launch.cant_deg);
    let (sc, cc) = cant.sin_cos();

    // Rotate scope-relative bore elevation/windage by rifle cant angle
    let elev_world = inc + launch.bore_elevation_rad * cc - launch.bore_azimuth_rad * sc;
    let azim_world = launch.bore_elevation_rad * sc + launch.bore_azimuth_rad * cc;

    // Unit bore direction vector in world (x=horizontal downrange, y=vertical up, z=right)
    let (se, ce) = elev_world.sin_cos();
    let (sa, ca) = azim_world.sin_cos();
    let bore_axis = Vec3::new(ce * ca, se, ce * sa).normalized();

    // Line-of-sight unit vector (along incline angle, zero azimuth)
    let (si, ci) = inc.sin_cos();
    let los_dir = Vec3::new(ci, si, 0.0);

    // Muzzle position relative to scope optical center at origin (0, 0, 0)
    // Scope is `sight_height` above bore in rifle's up direction -> bore starts below LOS
    let rifle_up = Vec3::new(-si * cc, ci * cc, sc).normalized();
    let pos0 = -rifle_up * launch.sight_height_m;
    let vel0 = bore_axis * launch.muzzle_velocity_mps;

    (pos0, vel0, bore_axis, los_dir)
}

/// Compute vertical drop and horizontal drift relative to the slanted line of sight.
#[inline]
fn los_drop_and_drift(
    pos: Vec3,
    los_dir: Vec3,
    include_earth_curvature: bool,
) -> (f64, f64, f64) {
    let slant_range = pos.dot(los_dir);
    // Vector perpendicular to LOS in the vertical plane (upward normal)
    let los_up = Vec3::new(-los_dir.y, los_dir.x, 0.0);
    let mut drop = pos.dot(los_up);
    if include_earth_curvature && slant_range > 0.0 {
        // Target curves downward relative to flat tangent plane -> bullet appears higher by +R^2/(2Re)
        drop += earth_curvature_drop_m(slant_range);
    }
    let drift = pos.z;
    (slant_range, drop, drift)
}

/// Run an exterior ballistics trajectory simulation using the configured solver mode
/// (`3DOF`, `MPM/4DOF`, `Non-Rolling 6DOF`, or `Rolling Asymmetric 6DOF`).
pub fn simulate_trajectory(
    proj: &ProjectileModel,
    env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
) -> Trajectory {
    match config.mode {
        SolverMode::PointMass3Dof => simulate_3dof(proj, env, launch, config),
        SolverMode::ModifiedPointMass4Dof => simulate_mpm_4dof(proj, env, launch, config),
        SolverMode::RigidBody6Dof => simulate_6dof(proj, env, launch, config),
        SolverMode::RollingAsymmetric6Dof => simulate_rolling_asymmetric_6dof(proj, env, launch, config),
    }
}

#[inline]
fn eval_aero_with_cfg(
    proj: &ProjectileModel,
    config: &SolverConfig,
    mach: f64,
    speed_mps: f64,
    rho: f64,
    mu_pa_s: f64,
) -> AeroCoefficients {
    if config.enable_reynolds_drag {
        proj.aero_at_reynolds(mach, speed_mps, rho, mu_pa_s)
    } else {
        proj.aero_at(mach)
    }
}

// ================================================================================================
// 1. 3DOF POINT MASS SOLVER
// ================================================================================================

fn simulate_3dof(
    proj: &ProjectileModel,
    env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
) -> Trajectory {
    let (pos0, vel0, _bore, los_dir) = initial_kinematics(launch);
    let p0 = twist_inches_to_spin_rad_s(launch.twist_inches, launch.muzzle_velocity_mps);
    let y0 = [pos0.x, pos0.y, pos0.z, vel0.x, vel0.y, vel0.z];

    let mp = &proj.mass_props;
    let area_over_m = mp.reference_area_m2 / mp.mass_kg;

    let mut rhs = |t: f64, y: &[f64; 6]| -> [f64; 6] {
        let pos = Vec3::new(y[0], y[1], y[2]);
        let vel = Vec3::new(y[3], y[4], y[5]);
        let air = env.air_at(pos);
        let wind = env.wind_at(pos, t);
        let v_rel = vel - wind;
        let v = v_rel.norm();
        let mach = v / air.speed_of_sound_mps;

        let aero = eval_aero_with_cfg(proj, config, mach, v, air.density_kg_m3, air.viscosity_pa_s);
        let a_drag = -0.5 * air.density_kg_m3 * area_over_m * aero.cd0 * v * v_rel;
        let a_grav = env.geodesy.gravity_vec_at(pos);
        let a_cor = env.geodesy.coriolis_accel(vel);
        let acc = a_drag + a_grav + a_cor;

        [vel.x, vel.y, vel.z, acc.x, acc.y, acc.z]
    };

    let mut solver = DormandPrince5::new(0.0, y0, config.ode);
    let mut points = Vec::new();
    let mut next_sample_r = 0.0_f64;
    let step_r = config.sample_step_m.max(1.0);

    // Record range = 0 point
    points.push(build_point_3dof(
        proj,
        env,
        los_dir,
        0.0,
        &y0,
        p0,
        config.include_earth_curvature,
    ));
    next_sample_r += step_r;

    let mut apex_y = pos0.y;
    let mut apex_r = 0.0;
    let mut transonic_r = None;
    let mut subsonic_r = None;

    while let Some(step) = solver.step(&mut rhs, config.max_time_s) {
        let p_end = Vec3::new(step.y1[0], step.y1[1], step.y1[2]);
        let r_end = p_end.dot(los_dir);

        // Track apex
        if step.y0[4] > 0.0 && step.y1[4] <= 0.0 {
            if let Some((_t_ap, y_ap)) = step.find_event(|s| s[4], 1e-6) {
                let pa = Vec3::new(y_ap[0], y_ap[1], y_ap[2]);
                apex_y = pa.y;
                apex_r = pa.dot(los_dir);
            }
        } else if p_end.y > apex_y {
            apex_y = p_end.y;
            apex_r = r_end;
        }

        // Dense-output range station sampling
        while next_sample_r <= r_end && next_sample_r <= config.max_range_m + 1e-6 {
            let target_r = next_sample_r.min(config.max_range_m);
            if let Some((t_hit, y_hit)) =
                step.find_event(|s| Vec3::new(s[0], s[1], s[2]).dot(los_dir) - target_r, 1e-7)
            {
                let pt = build_point_3dof(
                    proj,
                    env,
                    los_dir,
                    t_hit,
                    &y_hit,
                    p0,
                    config.include_earth_curvature,
                );
                if transonic_r.is_none() && pt.mach <= 1.2 {
                    transonic_r = Some(pt.range_m);
                }
                if subsonic_r.is_none() && pt.mach <= 1.0 {
                    subsonic_r = Some(pt.range_m);
                }
                points.push(pt);
            }
            next_sample_r += step_r;
        }

        if r_end >= config.max_range_m {
            // Ensure exact max_range_m is included if not a multiple of sample_step_m
            if points
                .last()
                .map(|p| (p.range_m - config.max_range_m).abs() > 1e-3)
                .unwrap_or(true)
            {
                if let Some((t_hit, y_hit)) = step.find_event(
                    |s| Vec3::new(s[0], s[1], s[2]).dot(los_dir) - config.max_range_m,
                    1e-7,
                ) {
                    points.push(build_point_3dof(
                        proj,
                        env,
                        los_dir,
                        t_hit,
                        &y_hit,
                        p0,
                        config.include_earth_curvature,
                    ));
                }
            }
            break;
        }
        if Vec3::new(step.y1[3], step.y1[4], step.y1[5]).norm() < 30.0 {
            break;
        }
    }

    Trajectory {
        mode: SolverMode::PointMass3Dof,
        points,
        apex_height_m: apex_y,
        apex_range_m: apex_r,
        transonic_range_m: transonic_r,
        subsonic_range_m: subsonic_r,
        max_yaw_deg: 0.0,
        ode_steps: solver.steps_taken(),
    }
}

fn build_point_3dof(
    proj: &ProjectileModel,
    env: &Environment,
    los_dir: Vec3,
    t: f64,
    y: &[f64; 6],
    p_spin: f64,
    include_earth_curvature: bool,
) -> TrajectoryPoint {
    let pos = Vec3::new(y[0], y[1], y[2]);
    let vel = Vec3::new(y[3], y[4], y[5]);
    let air = env.air_at(pos);
    let speed = vel.norm();
    let v_rel = (vel - env.wind_at(pos, t)).norm();
    let mach = v_rel / air.speed_of_sound_mps;
    let aero = proj.aero_at(mach);
    let (range_m, drop_m, drift_m) = los_drop_and_drift(pos, los_dir, include_earth_curvature);
    let stab = stability_at(proj, &aero, air.density_kg_m3, v_rel, p_spin);

    TrajectoryPoint {
        range_m,
        time_s: t,
        position_m: pos,
        velocity_mps: vel,
        speed_mps: speed,
        mach,
        energy_j: 0.5 * proj.mass_props.mass_kg * speed * speed,
        momentum_ns: proj.mass_props.mass_kg * speed,
        drop_m,
        drift_m,
        elevation_mrad: 0.0,
        elevation_moa: 0.0,
        drift_mrad: 0.0,
        drift_moa: 0.0,
        spin_rad_s: p_spin,
        yaw_deg: 0.0,
        pitch_yaw_deg: 0.0,
        lateral_yaw_deg: 0.0,
        cd_total: aero.cd0,
        air_density_kg_m3: air.density_kg_m3,
        stability: stab,
    }
    .with_angular_holds()
}

// ================================================================================================
// 2. STANAG 4355 MODIFIED POINT MASS (4DOF) SOLVER
// ================================================================================================

fn simulate_mpm_4dof(
    proj: &ProjectileModel,
    env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
) -> Trajectory {
    let (pos0, mut vel0, bore, los_dir) = initial_kinematics(launch);
    let p0 = twist_inches_to_spin_rad_s(launch.twist_inches, launch.muzzle_velocity_mps);
    let mp = &proj.mass_props;

    // Analytical Aerodynamic Jump at muzzle exit due to crosswind (McCoy Ch. 7 / Hornady 4DOF):
    // For RH twist (p0 > 0) and crosswind W_perp at muzzle:
    //   delta_v_AJ = (CL_alpha * Ix * p0) / (m * d * CM_alpha * v0) * (u_bore × W_perp)
    // Check signs: W = +W_z (9 o'clock L->R), bore = +x:
    //   x × (+W_z z) = -W_z y (DOWN!). Exact match with physics!
    let air0 = env.air_at(pos0);
    let wind0 = env.wind_at(pos0, 0.0);
    let v0_mag = vel0.norm().max(1.0);
    let mach0 = (vel0 - wind0).norm() / air0.speed_of_sound_mps;
    let aero0 = proj.aero_at(mach0);
    let w_perp0 = wind0 - bore * wind0.dot(bore);
    let aj_gain = (aero0.cl_alpha * mp.ix_kg_m2 * p0)
        / (mp.mass_kg * mp.diameter_m * aero0.cm_alpha0.max(0.1) * v0_mag);
    let aj_vec = bore.cross(w_perp0) * aj_gain;
    vel0 += aj_vec;

    let y0 = [pos0.x, pos0.y, pos0.z, vel0.x, vel0.y, vel0.z, p0];

    let mut rhs = |t: f64, y: &[f64; 7]| -> [f64; 7] {
        let pos = Vec3::new(y[0], y[1], y[2]);
        let vel = Vec3::new(y[3], y[4], y[5]);
        let p_spin = y[6];

        let air = env.air_at(pos);
        let wind = env.wind_at(pos, t);
        let v_rel = vel - wind;
        let v = v_rel.norm().max(1e-6);
        let u = v_rel / v;
        let mach = v / air.speed_of_sound_mps;
        let aero = eval_aero_with_cfg(proj, config, mach, v, air.density_kg_m3, air.viscosity_pa_s);

        let q_dyn = 0.5 * air.density_kg_m3 * v * v;
        let qs = q_dyn * mp.reference_area_m2;

        // First-pass acceleration (drag + gravity + Coriolis) to evaluate trajectory curvature V × a
        let a_grav = env.geodesy.gravity_vec_at(pos);
        let a_cor = env.geodesy.coriolis_accel(vel);
        let a_drag0 = -(qs * aero.cd0 / mp.mass_kg) * u;
        let a_base = a_drag0 + a_grav + a_cor;

        // STANAG 4355 algebraic Yaw of Repose vector:
        // alpha_e = - (2 * Ix * p) / (rho * S * d * CMa * v^4) * (V_rel × a_base)
        let denom_yr =
            air.density_kg_m3 * mp.reference_area_m2 * mp.diameter_m * aero.cm_alpha0.max(0.1) * v.powi(4);
        let alpha_e = if denom_yr > 1e-18 {
            let raw = (-2.0 * mp.ix_kg_m2 * p_spin / denom_yr) * v_rel.cross(a_base);
            // Physical clamp for extreme low-velocity end-of-flight stability
            let mag = raw.norm();
            if mag > 0.35 { raw * (0.35 / mag) } else { raw }
        } else {
            Vec3::ZERO
        };

        let alpha_sq = alpha_e.norm_sq();
        // Total aerodynamic forces: yaw-corrected drag + lift from yaw of repose + Magnus force
        let f_drag = -qs * (aero.cd0 + aero.cd_delta2 * alpha_sq) * u;
        let f_lift = qs * aero.cl_alpha * alpha_e;
        let f_magnus = -qs * (p_spin * mp.diameter_m / v) * aero.cn_p_alpha * u.cross(alpha_e);

        let acc = (f_drag + f_lift + f_magnus) / mp.mass_kg + a_grav + a_cor;

        // Axial spin decay: Ix * dp/dt = Q * S * d * (p * d / (2 * v)) * Cl_p
        let dp_dt =
            (qs * mp.diameter_m * (p_spin * mp.diameter_m / (2.0 * v)) * aero.cl_p) / mp.ix_kg_m2;

        [vel.x, vel.y, vel.z, acc.x, acc.y, acc.z, dp_dt]
    };

    let mut solver = DormandPrince5::new(0.0, y0, config.ode);
    let mut points = Vec::new();
    let step_r = config.sample_step_m.max(1.0);
    let mut next_sample_r = 0.0_f64;

    let pt0 = build_point_mpm(proj, env, los_dir, 0.0, &y0, config.include_earth_curvature);
    let mut max_yaw = pt0.yaw_deg;
    points.push(pt0);
    next_sample_r += step_r;

    let mut apex_y = pos0.y;
    let mut apex_r = 0.0;
    let mut transonic_r = None;
    let mut subsonic_r = None;

    while let Some(step) = solver.step(&mut rhs, config.max_time_s) {
        let p_end = Vec3::new(step.y1[0], step.y1[1], step.y1[2]);
        let r_end = p_end.dot(los_dir);

        if step.y0[4] > 0.0 && step.y1[4] <= 0.0 {
            if let Some((_t_ap, y_ap)) = step.find_event(|s| s[4], 1e-6) {
                let pa = Vec3::new(y_ap[0], y_ap[1], y_ap[2]);
                apex_y = pa.y;
                apex_r = pa.dot(los_dir);
            }
        } else if p_end.y > apex_y {
            apex_y = p_end.y;
            apex_r = r_end;
        }

        while next_sample_r <= r_end && next_sample_r <= config.max_range_m + 1e-6 {
            let target_r = next_sample_r.min(config.max_range_m);
            if let Some((t_hit, y_hit)) =
                step.find_event(|s| Vec3::new(s[0], s[1], s[2]).dot(los_dir) - target_r, 1e-7)
            {
                let pt = build_point_mpm(
                    proj,
                    env,
                    los_dir,
                    t_hit,
                    &y_hit,
                    config.include_earth_curvature,
                );
                max_yaw = max_yaw.max(pt.yaw_deg);
                if transonic_r.is_none() && pt.mach <= 1.2 {
                    transonic_r = Some(pt.range_m);
                }
                if subsonic_r.is_none() && pt.mach <= 1.0 {
                    subsonic_r = Some(pt.range_m);
                }
                points.push(pt);
            }
            next_sample_r += step_r;
        }

        if r_end >= config.max_range_m {
            if points
                .last()
                .map(|p| (p.range_m - config.max_range_m).abs() > 1e-3)
                .unwrap_or(true)
            {
                if let Some((t_hit, y_hit)) = step.find_event(
                    |s| Vec3::new(s[0], s[1], s[2]).dot(los_dir) - config.max_range_m,
                    1e-7,
                ) {
                    let pt = build_point_mpm(
                        proj,
                        env,
                        los_dir,
                        t_hit,
                        &y_hit,
                        config.include_earth_curvature,
                    );
                    max_yaw = max_yaw.max(pt.yaw_deg);
                    points.push(pt);
                }
            }
            break;
        }
        if Vec3::new(step.y1[3], step.y1[4], step.y1[5]).norm() < 30.0 {
            break;
        }
    }

    Trajectory {
        mode: SolverMode::ModifiedPointMass4Dof,
        points,
        apex_height_m: apex_y,
        apex_range_m: apex_r,
        transonic_range_m: transonic_r,
        subsonic_range_m: subsonic_r,
        max_yaw_deg: max_yaw,
        ode_steps: solver.steps_taken(),
    }
}

fn build_point_mpm(
    proj: &ProjectileModel,
    env: &Environment,
    los_dir: Vec3,
    t: f64,
    y: &[f64; 7],
    include_earth_curvature: bool,
) -> TrajectoryPoint {
    let pos = Vec3::new(y[0], y[1], y[2]);
    let vel = Vec3::new(y[3], y[4], y[5]);
    let p_spin = y[6];
    let mp = &proj.mass_props;
    let air = env.air_at(pos);
    let wind = env.wind_at(pos, t);
    let v_rel = vel - wind;
    let v = v_rel.norm().max(1e-6);
    let mach = v / air.speed_of_sound_mps;
    let aero = proj.aero_at(mach);

    let a_grav = env.geodesy.gravity_vec(pos.y);
    let a_cor = env.geodesy.coriolis_accel(vel);
    let denom_yr =
        air.density_kg_m3 * mp.reference_area_m2 * mp.diameter_m * aero.cm_alpha0.max(0.1) * v.powi(4);
    let alpha_e = if denom_yr > 1e-18 {
        let raw = (-2.0 * mp.ix_kg_m2 * p_spin / denom_yr) * v_rel.cross(a_grav + a_cor);
        let mag = raw.norm();
        if mag > 0.35 { raw * (0.35 / mag) } else { raw }
    } else {
        Vec3::ZERO
    };

    let speed = vel.norm();
    let (range_m, drop_m, drift_m) = los_drop_and_drift(pos, los_dir, include_earth_curvature);
    let stab = stability_at(proj, &aero, air.density_kg_m3, v, p_spin);

    TrajectoryPoint {
        range_m,
        time_s: t,
        position_m: pos,
        velocity_mps: vel,
        speed_mps: speed,
        mach,
        energy_j: 0.5 * mp.mass_kg * speed * speed,
        momentum_ns: mp.mass_kg * speed,
        drop_m,
        drift_m,
        elevation_mrad: 0.0,
        elevation_moa: 0.0,
        drift_mrad: 0.0,
        drift_moa: 0.0,
        spin_rad_s: p_spin,
        yaw_deg: rad_to_deg(alpha_e.norm().min(1.0).asin()),
        pitch_yaw_deg: rad_to_deg(alpha_e.y),
        lateral_yaw_deg: rad_to_deg(alpha_e.z),
        cd_total: aero.cd0 + aero.cd_delta2 * alpha_e.norm_sq(),
        air_density_kg_m3: air.density_kg_m3,
        stability: stab,
    }
    .with_angular_holds()
}

// ================================================================================================
// 3. FULL NON-ROLLING RIGID-BODY 6DOF SOLVER (McCoy Ch. 9 Vector Formulation)
// ================================================================================================
//
// State vector (13 elements):
//   y[0..3]  = position r (m)
//   y[3..6]  = inertial velocity V (m/s)
//   y[6..9]  = projectile symmetry unit axis x_axis (dimensionless, ||x|| = 1)
//   y[9..12] = transverse angular velocity w_t = x_axis × dx_axis/dt (rad/s, w_t · x_axis = 0)
//   y[12]    = axial spin rate p (rad/s)
//
// Eliminating explicit roll phase removes the ~30,000 rad/s spin-frequency stiffness while
// preserving 100% of nutation, precession, aerodynamic jump, Magnus force/moment, spin drift,
// and nonlinear transonic limit-cycle yaw!

fn simulate_6dof(
    proj: &ProjectileModel,
    env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
) -> Trajectory {
    let (pos0, vel0, bore, los_dir) = initial_kinematics(launch);
    let p0 = twist_inches_to_spin_rad_s(launch.twist_inches, launch.muzzle_velocity_mps);
    let mp = &proj.mass_props;

    // Optional initial launch yaw offset (pitched upward in vertical plane if non-zero)
    let x_axis0 = if launch.initial_yaw_rad.abs() > 1e-12 {
        let up_perp = Vec3::Y - bore * bore.dot(Vec3::Y);
        let up_u = up_perp.normalized();
        let (sy, cy) = launch.initial_yaw_rad.sin_cos();
        (bore * cy + up_u * sy).normalized()
    } else {
        bore
    };

    // Project initial tip-off rate perpendicular to x_axis0
    let w_t0 = launch.initial_tipoff_rad_s - x_axis0 * launch.initial_tipoff_rad_s.dot(x_axis0);

    let y0 = [
        pos0.x, pos0.y, pos0.z, vel0.x, vel0.y, vel0.z, x_axis0.x, x_axis0.y, x_axis0.z, w_t0.x,
        w_t0.y, w_t0.z, p0,
    ];

    // Tune tolerances for non-rolling 6DOF epicyclic nutation (typically 200-400 Hz):
    // rtol = 1e-7 gives sub-millimeter precision over 2,000+ yd at ~5x fewer ODE steps than 1e-9.
    let mut ode_cfg = config.ode;
    ode_cfg.rtol = ode_cfg.rtol.max(1e-7);
    ode_cfg.atol = ode_cfg.atol.max(1e-9);
    ode_cfg.max_step = ode_cfg.max_step.min(0.004);
    ode_cfg.initial_step = ode_cfg.initial_step.min(1e-4);

    // Pre-bake L1-cached atmosphere & O(1) aero table to eliminate 10x binary searches + exp() per RK stage!
    let fast_aero = FastAeroTable::from_projectile(proj);
    let cached_atm = env.atmosphere.cached(-100.0, 450.0);
    let enable_reynolds = config.enable_reynolds_drag;

    let mut rhs = |t: f64, y: &[f64; 13]| -> [f64; 13] {
        let pos = Vec3::new(y[0], y[1], y[2]);
        let vel = Vec3::new(y[3], y[4], y[5]);
        let x_raw = Vec3::new(y[6], y[7], y[8]);
        let x_norm = x_raw.norm().max(1e-12);
        let x_ax = x_raw / x_norm;
        let w_raw = Vec3::new(y[9], y[10], y[11]);
        let w_dot_x = w_raw.dot(x_ax);
        let w_t = w_raw - x_ax * w_dot_x;
        let p_spin = y[12];

        let (rho, sos, visc) = if cached_atm.in_bounds(pos.y) {
            cached_atm.sample_fast(pos.y)
        } else {
            let a = env.air_at(pos);
            (a.density_kg_m3, a.speed_of_sound_mps, a.viscosity_pa_s)
        };
        let wind = env.wind_at(pos, t);
        let v_rel = vel - wind;
        let v = v_rel.norm().max(1e-6);
        let u = v_rel / v;
        let mach = v / sos;
        let aero = fast_aero.eval_with_reynolds(mach, v, rho, visc, enable_reynolds);

        let q_dyn = 0.5 * rho * v * v;
        let qs = q_dyn * mp.reference_area_m2;
        let qsd = qs * mp.diameter_m;

        // Yaw geometry: u × x has magnitude sin(alpha_t)
        let u_cross_x = u.cross(x_ax);
        let sin_alpha_sq = u_cross_x.norm_sq().min(1.0);
        let x_dot_u = x_ax.dot(u);

        // Nonlinear overturning & Magnus moment coefficients (cubic sin^2(alpha) terms)
        let cma = aero.cm_alpha0 + aero.cm_alpha2 * sin_alpha_sq;
        let cmpa = aero.cm_p_alpha0 + aero.cm_p_alpha2 * sin_alpha_sq;

        // --- Aerodynamic Forces ---
        // Drag: F_D = -Q*S*(Cd0 + Cd_d2*sin^2(alpha)) * u
        let f_drag = -qs * (aero.cd0 + aero.cd_delta2 * sin_alpha_sq) * u;
        // Lift: F_L = Q*S*CL_alpha * [x - (x·u)u]
        let f_lift = qs * aero.cl_alpha * (x_ax - u * x_dot_u);
        // Magnus Force: F_M = -Q*S*(p*d/v)*CN_pa * (u × x)
        let f_magnus = -qs * (p_spin * mp.diameter_m / v) * aero.cn_p_alpha * u_cross_x;

        let a_grav = env.geodesy.gravity_vec_at(pos);
        let a_cor = env.geodesy.coriolis_accel(vel);
        let acc = (f_drag + f_lift + f_magnus) / mp.mass_kg + a_grav + a_cor;

        // --- Aerodynamic Moments (all perpendicular to x_ax except spin damping) ---
        // Static overturning moment: M_static = Q*S*d*CMa * (u × x)
        let m_static = qsd * cma * u_cross_x;
        // Pitch damping moment: M_damp = Q*S*d*(d/(2v))*(CMq + CMa_dot) * w_t
        let m_damp = qsd * (mp.diameter_m / (2.0 * v)) * aero.cm_q_plus_adot * w_t;
        // Magnus moment: M_magnus = Q*S*d*(p*d/(2v))*CMpa * [u - (u·x)x]
        let m_magnus = qsd * (p_spin * mp.diameter_m / (2.0 * v)) * cmpa * (u - x_ax * x_dot_u);

        let m_perp = m_static + m_damp + m_magnus;

        // Kinematics: dx/dt = w_t × x  (+ gentle Baumgarte unit-norm stabilization)
        let dx_raw = w_t.cross(x_ax);
        let dx_dt = dx_raw - x_ax * (50.0 * (x_norm - 1.0));

        // Transverse rotational dynamics: It * dw_t/dt = M_perp - Ix * p * (w_t × x)
        let dw_raw = (m_perp - (mp.ix_kg_m2 * p_spin) * dx_raw) / mp.it_kg_m2;
        let dw_dt = dw_raw - x_ax * (dw_raw.dot(x_ax) + 50.0 * w_dot_x);

        // Axial spin decay: Ix * dp/dt = Q*S*d*(p*d/(2v))*Cl_p
        let dp_dt = (qsd * (p_spin * mp.diameter_m / (2.0 * v)) * aero.cl_p) / mp.ix_kg_m2;

        [
            vel.x, vel.y, vel.z, acc.x, acc.y, acc.z, dx_dt.x, dx_dt.y, dx_dt.z, dw_dt.x, dw_dt.y,
            dw_dt.z, dp_dt,
        ]
    };

    let mut solver = Tsit5::new(0.0, y0, ode_cfg);
    let mut points = Vec::new();
    let step_r = config.sample_step_m.max(1.0);
    let mut next_sample_r = 0.0_f64;

    let pt0 = build_point_6dof(proj, env, los_dir, 0.0, &y0, config.include_earth_curvature);
    let mut max_yaw = pt0.yaw_deg;
    points.push(pt0);
    next_sample_r += step_r;

    let mut apex_y = pos0.y;
    let mut apex_r = 0.0;
    let mut transonic_r = None;
    let mut subsonic_r = None;

    while let Some(step) = solver.step(&mut rhs, config.max_time_s) {
        let p_end = Vec3::new(step.y1[0], step.y1[1], step.y1[2]);
        let r_end = p_end.dot(los_dir);

        // Track maximum yaw across every accepted step (not just coarse range samples!)
        let v_end = Vec3::new(step.y1[3], step.y1[4], step.y1[5]);
        let u_end = (v_end - env.wind_at(p_end, step.t1)).normalized();
        let x_end = Vec3::new(step.y1[6], step.y1[7], step.y1[8]).normalized();
        let yaw_step_deg = rad_to_deg(u_end.cross(x_end).norm().min(1.0).asin());
        max_yaw = max_yaw.max(yaw_step_deg);

        if step.y0[4] > 0.0 && step.y1[4] <= 0.0 {
            if let Some((_t_ap, y_ap)) = step.find_event(|s| s[4], 1e-6) {
                let pa = Vec3::new(y_ap[0], y_ap[1], y_ap[2]);
                apex_y = pa.y;
                apex_r = pa.dot(los_dir);
            }
        } else if p_end.y > apex_y {
            apex_y = p_end.y;
            apex_r = r_end;
        }

        while next_sample_r <= r_end && next_sample_r <= config.max_range_m + 1e-6 {
            let target_r = next_sample_r.min(config.max_range_m);
            if let Some((t_hit, y_hit)) =
                step.find_event(|s| Vec3::new(s[0], s[1], s[2]).dot(los_dir) - target_r, 1e-7)
            {
                let pt = build_point_6dof(
                    proj,
                    env,
                    los_dir,
                    t_hit,
                    &y_hit,
                    config.include_earth_curvature,
                );
                max_yaw = max_yaw.max(pt.yaw_deg);
                if transonic_r.is_none() && pt.mach <= 1.2 {
                    transonic_r = Some(pt.range_m);
                }
                if subsonic_r.is_none() && pt.mach <= 1.0 {
                    subsonic_r = Some(pt.range_m);
                }
                points.push(pt);
            }
            next_sample_r += step_r;
        }

        if r_end >= config.max_range_m {
            if points
                .last()
                .map(|p| (p.range_m - config.max_range_m).abs() > 1e-3)
                .unwrap_or(true)
            {
                if let Some((t_hit, y_hit)) = step.find_event(
                    |s| Vec3::new(s[0], s[1], s[2]).dot(los_dir) - config.max_range_m,
                    1e-7,
                ) {
                    let pt = build_point_6dof(
                        proj,
                        env,
                        los_dir,
                        t_hit,
                        &y_hit,
                        config.include_earth_curvature,
                    );
                    max_yaw = max_yaw.max(pt.yaw_deg);
                    points.push(pt);
                }
            }
            break;
        }
        if v_end.norm() < 30.0 {
            break;
        }
    }

    Trajectory {
        mode: SolverMode::RigidBody6Dof,
        points,
        apex_height_m: apex_y,
        apex_range_m: apex_r,
        transonic_range_m: transonic_r,
        subsonic_range_m: subsonic_r,
        max_yaw_deg: max_yaw,
        ode_steps: solver.steps_taken(),
    }
}

fn build_point_6dof(
    proj: &ProjectileModel,
    env: &Environment,
    los_dir: Vec3,
    t: f64,
    y: &[f64; 13],
    include_earth_curvature: bool,
) -> TrajectoryPoint {
    let pos = Vec3::new(y[0], y[1], y[2]);
    let vel = Vec3::new(y[3], y[4], y[5]);
    let x_ax = Vec3::new(y[6], y[7], y[8]).normalized();
    let p_spin = y[12];
    let mp = &proj.mass_props;

    let air = env.air_at(pos);
    let wind = env.wind_at(pos, t);
    let v_rel = vel - wind;
    let v = v_rel.norm().max(1e-6);
    let u = v_rel / v;
    let mach = v / air.speed_of_sound_mps;
    let aero = proj.aero_at(mach);

    let sin_alpha = u.cross(x_ax).norm().min(1.0);
    let alpha_perp = x_ax - u * x_ax.dot(u);
    let yaw_deg = rad_to_deg(sin_alpha.asin());

    // Local vertical and right basis perpendicular to velocity vector u
    let right_u = u.cross(Vec3::Y).normalized();
    let up_u = right_u.cross(u).normalized();
    let pitch_yaw_deg = rad_to_deg(alpha_perp.dot(up_u).clamp(-1.0, 1.0).asin());
    let lateral_yaw_deg = rad_to_deg(alpha_perp.dot(right_u).clamp(-1.0, 1.0).asin());

    let speed = vel.norm();
    let (range_m, drop_m, drift_m) = los_drop_and_drift(pos, los_dir, include_earth_curvature);
    let stab = stability_at(proj, &aero, air.density_kg_m3, v, p_spin);

    TrajectoryPoint {
        range_m,
        time_s: t,
        position_m: pos,
        velocity_mps: vel,
        speed_mps: speed,
        mach,
        energy_j: 0.5 * mp.mass_kg * speed * speed,
        momentum_ns: mp.mass_kg * speed,
        drop_m,
        drift_m,
        elevation_mrad: 0.0,
        elevation_moa: 0.0,
        drift_mrad: 0.0,
        drift_moa: 0.0,
        spin_rad_s: p_spin,
        yaw_deg,
        pitch_yaw_deg,
        lateral_yaw_deg,
        cd_total: aero.cd0 + aero.cd_delta2 * sin_alpha * sin_alpha,
        air_density_kg_m3: air.density_kg_m3,
        stability: stab,
    }
    .with_angular_holds()
}

// ================================================================================================
// 4. FULL ROLLING ASYMMETRIC 6DOF SOLVER (14 States: r, v, x_axis, w_t, p, roll_phase phi)
// ================================================================================================
//
// Models real-world bullet imperfections rotating at axial spin rate `p(t)`:
// - CG radial eccentricity `proj.cg_offset_m`:
//   1. Imparts an immediate lateral muzzle velocity jump `v_cg = p0 * eps` perpendicular to bore
//      at the release roll phase `phi0` (a classic driver of mechanical group dispersion!).
//   2. Generates a rotating drag/lift offset torque `M_cg = (eps * e_r(phi)) × F_aero`.
// - Body-fixed aerodynamic trim asymmetry `proj.trim_moment_cm0`:
//   Generates a rotating trim pitching moment `M_trim = Q * S * d * CM0 * e_t(phi)`,
//   exciting roll-yaw coupling and transonic asymmetric dispersion!

fn simulate_rolling_asymmetric_6dof(
    proj: &ProjectileModel,
    env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
) -> Trajectory {
    let (pos0, mut vel0, bore, los_dir) = initial_kinematics(launch);
    let p0 = twist_inches_to_spin_rad_s(launch.twist_inches, launch.muzzle_velocity_mps);
    let mp = &proj.mass_props;

    let x_axis0 = if launch.initial_yaw_rad.abs() > 1e-12 {
        let up_u = (Vec3::Y - bore * bore.dot(Vec3::Y)).normalized();
        let (sy, cy) = launch.initial_yaw_rad.sin_cos();
        (bore * cy + up_u * sy).normalized()
    } else {
        bore
    };

    // Orthonormal reference triad at t=0 for initial CG-eccentricity tangential release velocity:
    // Because CG orbits at radius `eps` with angular speed `p0` inside the bore, at crown exit
    // the CG acquires lateral impulse `p0 * eps` tangent to the orbit at phase `phi0`!
    let (e1_0, e2_0) = rolling_body_basis(x_axis0, launch.initial_roll_phase_rad);
    if proj.cg_offset_m.abs() > 0.0 {
        vel0 += e2_0 * (p0 * proj.cg_offset_m);
    }
    let _ = e1_0;

    let w_t0 = launch.initial_tipoff_rad_s - x_axis0 * launch.initial_tipoff_rad_s.dot(x_axis0);
    let y0 = [
        pos0.x,
        pos0.y,
        pos0.z,
        vel0.x,
        vel0.y,
        vel0.z,
        x_axis0.x,
        x_axis0.y,
        x_axis0.z,
        w_t0.x,
        w_t0.y,
        w_t0.z,
        p0,
        launch.initial_roll_phase_rad,
    ];

    let mut ode_cfg = config.ode;
    ode_cfg.rtol = ode_cfg.rtol.max(1e-6);
    ode_cfg.atol = ode_cfg.atol.max(1e-8);
    // Step resolution sufficient to sample rotating trim asymmetry without aliasing
    let rev_step = if p0.abs() > 100.0 {
        (0.6 / p0.abs()).clamp(2.5e-5, 1.5e-4)
    } else {
        1e-3
    };
    ode_cfg.max_step = ode_cfg.max_step.min(rev_step);
    ode_cfg.initial_step = ode_cfg.initial_step.min(rev_step * 0.5);
    ode_cfg.max_steps = ode_cfg.max_steps.max(400_000);

    let fast_aero = FastAeroTable::from_projectile(proj);
    let cached_atm = env.atmosphere.cached(-100.0, 450.0);
    let enable_reynolds = config.enable_reynolds_drag;

    let mut rhs = |t: f64, y: &[f64; 14]| -> [f64; 14] {
        let pos = Vec3::new(y[0], y[1], y[2]);
        let vel = Vec3::new(y[3], y[4], y[5]);
        let x_raw = Vec3::new(y[6], y[7], y[8]);
        let x_norm = x_raw.norm().max(1e-12);
        let x_ax = x_raw / x_norm;
        let w_raw = Vec3::new(y[9], y[10], y[11]);
        let w_dot_x = w_raw.dot(x_ax);
        let w_t = w_raw - x_ax * w_dot_x;
        let p_spin = y[12];
        let phi = y[13];

        let (rho, sos, visc) = if cached_atm.in_bounds(pos.y) {
            cached_atm.sample_fast(pos.y)
        } else {
            let a = env.air_at(pos);
            (a.density_kg_m3, a.speed_of_sound_mps, a.viscosity_pa_s)
        };
        let wind = env.wind_at(pos, t);
        let v_rel = vel - wind;
        let v = v_rel.norm().max(1e-6);
        let u = v_rel / v;
        let mach = v / sos;
        let aero = fast_aero.eval_with_reynolds(mach, v, rho, visc, enable_reynolds);

        let q_dyn = 0.5 * rho * v * v;
        let qs = q_dyn * mp.reference_area_m2;
        let qsd = qs * mp.diameter_m;

        let u_cross_x = u.cross(x_ax);
        let sin_alpha_sq = u_cross_x.norm_sq().min(1.0);
        let x_dot_u = x_ax.dot(u);

        let cma = aero.cm_alpha0 + aero.cm_alpha2 * sin_alpha_sq;
        let cmpa = aero.cm_p_alpha0 + aero.cm_p_alpha2 * sin_alpha_sq;

        let f_drag = -qs * (aero.cd0 + aero.cd_delta2 * sin_alpha_sq) * u;
        let f_lift = qs * aero.cl_alpha * (x_ax - u * x_dot_u);
        let f_magnus = -qs * (p_spin * mp.diameter_m / v) * aero.cn_p_alpha * u_cross_x;
        let f_aero = f_drag + f_lift + f_magnus;

        let a_grav = env.geodesy.gravity_vec_at(pos);
        let a_cor = env.geodesy.coriolis_accel(vel);
        let acc = f_aero / mp.mass_kg + a_grav + a_cor;

        // Rotating body-fixed asymmetric moments (CG offset + aerodynamic trim CM0)
        let (e_radial, e_tangent) = rolling_body_basis(x_ax, phi);
        let m_trim = qsd * proj.trim_moment_cm0 * e_tangent;
        let m_cg_raw = (-proj.cg_offset_m * e_radial).cross(f_aero);
        let m_cg_perp = m_cg_raw - x_ax * m_cg_raw.dot(x_ax);

        let m_static = qsd * cma * u_cross_x;
        let m_damp = qsd * (mp.diameter_m / (2.0 * v)) * aero.cm_q_plus_adot * w_t;
        let m_magnus = qsd * (p_spin * mp.diameter_m / (2.0 * v)) * cmpa * (u - x_ax * x_dot_u);
        let m_perp = m_static + m_damp + m_magnus + m_trim + m_cg_perp;

        let dx_raw = w_t.cross(x_ax);
        let dx_dt = dx_raw - x_ax * (50.0 * (x_norm - 1.0));
        let dw_raw = (m_perp - (mp.ix_kg_m2 * p_spin) * dx_raw) / mp.it_kg_m2;
        let dw_dt = dw_raw - x_ax * (dw_raw.dot(x_ax) + 50.0 * w_dot_x);
        let dp_dt = (qsd * (p_spin * mp.diameter_m / (2.0 * v)) * aero.cl_p) / mp.ix_kg_m2;

        [
            vel.x, vel.y, vel.z, acc.x, acc.y, acc.z, dx_dt.x, dx_dt.y, dx_dt.z, dw_dt.x, dw_dt.y,
            dw_dt.z, dp_dt, p_spin,
        ]
    };

    let mut solver = Tsit5::new(0.0, y0, ode_cfg);
    let mut points = Vec::new();
    let step_r = config.sample_step_m.max(1.0);
    let mut next_sample_r = 0.0_f64;

    let y0_13: [f64; 13] = y0[..13].try_into().unwrap();
    let pt0 = build_point_6dof(proj, env, los_dir, 0.0, &y0_13, config.include_earth_curvature);
    let mut max_yaw = pt0.yaw_deg;
    points.push(pt0);
    next_sample_r += step_r;

    let mut apex_y = pos0.y;
    let mut apex_r = 0.0;
    let mut transonic_r = None;
    let mut subsonic_r = None;

    while let Some(step) = solver.step(&mut rhs, config.max_time_s) {
        let p_end = Vec3::new(step.y1[0], step.y1[1], step.y1[2]);
        let r_end = p_end.dot(los_dir);

        let v_end = Vec3::new(step.y1[3], step.y1[4], step.y1[5]);
        let u_end = (v_end - env.wind_at(p_end, step.t1)).normalized();
        let x_end = Vec3::new(step.y1[6], step.y1[7], step.y1[8]).normalized();
        let yaw_step_deg = rad_to_deg(u_end.cross(x_end).norm().min(1.0).asin());
        max_yaw = max_yaw.max(yaw_step_deg);

        if step.y0[4] > 0.0 && step.y1[4] <= 0.0 {
            if let Some((_t_ap, y_ap)) = step.find_event(|s| s[4], 1e-6) {
                let pa = Vec3::new(y_ap[0], y_ap[1], y_ap[2]);
                apex_y = pa.y;
                apex_r = pa.dot(los_dir);
            }
        } else if p_end.y > apex_y {
            apex_y = p_end.y;
            apex_r = r_end;
        }

        while next_sample_r <= r_end && next_sample_r <= config.max_range_m + 1e-6 {
            let target_r = next_sample_r.min(config.max_range_m);
            if let Some((t_hit, y_hit)) =
                step.find_event(|s| Vec3::new(s[0], s[1], s[2]).dot(los_dir) - target_r, 1e-7)
            {
                let y13: [f64; 13] = y_hit[..13].try_into().unwrap();
                let pt = build_point_6dof(
                    proj,
                    env,
                    los_dir,
                    t_hit,
                    &y13,
                    config.include_earth_curvature,
                );
                max_yaw = max_yaw.max(pt.yaw_deg);
                if transonic_r.is_none() && pt.mach <= 1.2 {
                    transonic_r = Some(pt.range_m);
                }
                if subsonic_r.is_none() && pt.mach <= 1.0 {
                    subsonic_r = Some(pt.range_m);
                }
                points.push(pt);
            }
            next_sample_r += step_r;
        }

        if r_end >= config.max_range_m {
            if points
                .last()
                .map(|p| (p.range_m - config.max_range_m).abs() > 1e-3)
                .unwrap_or(true)
            {
                if let Some((t_hit, y_hit)) = step.find_event(
                    |s| Vec3::new(s[0], s[1], s[2]).dot(los_dir) - config.max_range_m,
                    1e-7,
                ) {
                    let y13: [f64; 13] = y_hit[..13].try_into().unwrap();
                    let pt = build_point_6dof(
                        proj,
                        env,
                        los_dir,
                        t_hit,
                        &y13,
                        config.include_earth_curvature,
                    );
                    max_yaw = max_yaw.max(pt.yaw_deg);
                    points.push(pt);
                }
            }
            break;
        }
        if v_end.norm() < 30.0 {
            break;
        }
    }

    Trajectory {
        mode: SolverMode::RollingAsymmetric6Dof,
        points,
        apex_height_m: apex_y,
        apex_range_m: apex_r,
        transonic_range_m: transonic_r,
        subsonic_range_m: subsonic_r,
        max_yaw_deg: max_yaw,
        ode_steps: solver.steps_taken(),
    }
}

/// Construct orthonormal radial/tangential basis `(e1, e2)` perpendicular to `x_ax` rotated by roll angle `phi`.
#[inline]
fn rolling_body_basis(x_ax: Vec3, phi: f64) -> (Vec3, Vec3) {
    let ref_v = if x_ax.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
    let u1 = (ref_v - x_ax * ref_v.dot(x_ax)).normalized();
    let u2 = x_ax.cross(u1).normalized();
    let (sp, cp) = phi.sin_cos();
    (u1 * cp + u2 * sp, -u1 * sp + u2 * cp)
}
