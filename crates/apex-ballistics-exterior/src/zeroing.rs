//! Exact zeroing and 2D firing-solution root finders (damped secant / Newton-Raphson).

use crate::solvers::simulate_trajectory;
use crate::types::{FiringSolution, LaunchConditions, SolverConfig};
use apex_ballistics_aero::ProjectileModel;
use apex_ballistics_env::{Environment, WindField};
use apex_ballistics_units::{rad_to_moa, rad_to_mrad};

/// Solve for the exact bore elevation angle `bore_elevation_rad` (rad) that zeros the rifle
/// at `launch.zero_range_m` under calm wind (standard zeroing convention, or with provided `zero_env`).
///
/// Converges to `< 1e-6 m` vertical error in 3–5 trajectory evaluations.
pub fn solve_zero(
    proj: &ProjectileModel,
    zero_env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
) -> f64 {
    let mut env_calm = zero_env.clone();
    env_calm.wind = WindField::Calm;

    let mut cfg = config.clone();
    cfg.max_range_m = launch.zero_range_m;
    cfg.sample_step_m = launch.zero_range_m;

    let mut l = *launch;
    l.incline_deg = 0.0;
    l.cant_deg = 0.0;
    l.bore_azimuth_rad = 0.0;

    // Initial geometric guess: sight height + simple vacuum drop
    let t_est = launch.zero_range_m / launch.muzzle_velocity_mps.max(100.0);
    let mut theta = (launch.sight_height_m + 0.5 * 9.80665 * t_est * t_est) / launch.zero_range_m;

    for _ in 0..12 {
        l.bore_elevation_rad = theta;
        let traj = simulate_trajectory(proj, &env_calm, &l, &cfg);
        let drop = traj.points.last().map(|p| p.drop_m).unwrap_or(0.0);
        if drop.abs() < 1e-6 {
            return theta;
        }
        // Geometric Newton update: d(drop)/d(theta) ≈ range_m
        theta -= drop / launch.zero_range_m;
    }
    theta
}

/// Full 2D zeroing solver returning `(bore_elevation_rad, bore_azimuth_rad)` that centers impact
/// both vertically and horizontally at `launch.zero_range_m` (eliminating 100-yd spin drift,
/// Coriolis, and horizontal sight-offset zero bias at ELR distances!).
pub fn solve_zero_2d(
    proj: &ProjectileModel,
    zero_env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
) -> (f64, f64) {
    let mut env_calm = zero_env.clone();
    env_calm.wind = WindField::Calm;

    let mut cfg = config.clone();
    cfg.max_range_m = launch.zero_range_m;
    cfg.sample_step_m = launch.zero_range_m;

    let mut l = *launch;
    l.incline_deg = 0.0;
    l.cant_deg = 0.0;

    let t_est = launch.zero_range_m / launch.muzzle_velocity_mps.max(100.0);
    let mut elev = (launch.sight_height_m + 0.5 * 9.80665 * t_est * t_est) / launch.zero_range_m;
    let mut azim = 0.0_f64;

    for _ in 0..12 {
        l.bore_elevation_rad = elev;
        l.bore_azimuth_rad = azim;
        let traj = simulate_trajectory(proj, &env_calm, &l, &cfg);
        if let Some(pt) = traj.points.last() {
            if pt.drop_m.abs() < 1e-6 && pt.drift_m.abs() < 1e-6 {
                return (elev, azim);
            }
            elev -= pt.drop_m / launch.zero_range_m;
            azim -= pt.drift_m / launch.zero_range_m;
        }
    }
    (elev, azim)
}

/// Solve the full 2D firing solution (exact bore elevation & bore windage angles) to put the bullet
/// dead-center on a target at `target_range_m` under the live shooting `env`, using the same `env`
/// as the zeroing atmosphere.
pub fn solve_firing_solution(
    proj: &ProjectileModel,
    env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
    target_range_m: f64,
) -> FiringSolution {
    solve_firing_solution_with_zero_env(proj, env, env, launch, config, target_range_m)
}

/// Solve the full 2D firing solution when the rifle was zeroed in `zero_env` (e.g., sea level 70°F)
/// and is now being fired in a different `live_env` (e.g., 8,000 ft mountain cold),
/// applying turret tracking calibration factors and computing optical mirage displacement!
pub fn solve_firing_solution_with_zero_env(
    proj: &ProjectileModel,
    zero_env: &Environment,
    live_env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
    target_range_m: f64,
) -> FiringSolution {
    let zero_elev = solve_zero(proj, zero_env, launch, config);

    let mut cfg = config.clone();
    cfg.max_range_m = target_range_m;
    cfg.sample_step_m = target_range_m;

    let mut l = *launch;
    let mut elev = zero_elev;
    let mut azim = 0.0_f64;

    let mut last_impact = None;
    for _ in 0..14 {
        l.bore_elevation_rad = elev;
        l.bore_azimuth_rad = azim;
        let traj = simulate_trajectory(proj, live_env, &l, &cfg);
        if let Some(pt) = traj.points.last().copied() {
            last_impact = Some(pt);
            if pt.drop_m.abs() < 1e-4 && pt.drift_m.abs() < 1e-4 {
                break;
            }
            // Damped 2D geometric Jacobian update
            elev -= 0.92 * (pt.drop_m / target_range_m);
            azim -= 0.92 * (pt.drift_m / target_range_m);
        } else {
            break;
        }
    }

    let dial_elev_rad = elev - zero_elev;
    let dial_wind_rad = azim;
    let dial_elev_mrad = rad_to_mrad(dial_elev_rad);
    let dial_wind_mrad = rad_to_mrad(dial_wind_rad);
    let el_scale = launch.scope_elevation_tracking_factor.max(0.5);
    let az_scale = launch.scope_windage_tracking_factor.max(0.5);
    let mirage = live_env.atmosphere.optical_mirage(target_range_m);

    FiringSolution {
        target_range_m,
        zero_bore_elevation_rad: zero_elev,
        target_bore_elevation_rad: elev,
        target_bore_azimuth_rad: azim,
        dial_elevation_mrad: dial_elev_mrad,
        dial_elevation_moa: rad_to_moa(dial_elev_rad),
        turret_elevation_mrad: dial_elev_mrad / el_scale,
        dial_windage_mrad: dial_wind_mrad,
        dial_windage_moa: rad_to_moa(dial_wind_rad),
        turret_windage_mrad: dial_wind_mrad / az_scale,
        mirage_apparent_shift_mrad: mirage.apparent_shift_mrad,
        impact_point: last_impact.expect("trajectory must have >= 1 point"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SolverMode;
    use apex_ballistics_aero::presets::{smk_168_brl_6dof, smk_175_308};
    use apex_ballistics_env::{Atmosphere, Geodesy, WindField};
    use apex_ballistics_units::{m_to_inches, mph_to_mps, mps_to_fps, yards_to_m};

    /// Validate against the exact BRL G7 (a_drag = 0.00020855 * Cd * (rho/rho0) * v^2 / BC)
    /// .308 Win 175gr SMK (G7=0.243, 2600 fps) 1,000-yard ICAO sea-level benchmark!
    #[test]
    fn benchmark_308_175smk_1000yd_matches_literature() {
        let preset = smk_175_308();
        let mut env = Environment {
            atmosphere: Atmosphere::icao_sea_level(),
            wind: WindField::from_speed_and_clock(mph_to_mps(10.0), 9.0),
            geodesy: Geodesy::default(),
        };
        env.atmosphere.enable_lapse_rate = false; // JBM flat ISA reference

        let mut launch = LaunchConditions {
            muzzle_velocity_mps: preset.default_mv_mps,
            twist_inches: preset.default_twist_in,
            sight_height_m: preset.default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            ..Default::default()
        };

        let cfg = SolverConfig {
            mode: SolverMode::PointMass3Dof,
            max_range_m: yards_to_m(1000.0),
            sample_step_m: yards_to_m(100.0),
            ..Default::default()
        };

        launch.bore_elevation_rad = solve_zero(&preset.projectile, &env, &launch, &cfg);
        let traj = simulate_trajectory(&preset.projectile, &env, &launch, &cfg);

        // Exact ICAO sea-level G7=0.243 @ 2600 fps checkpoints:
        // 100 yd: v ≈ 2417 fps, drop = 0.00"
        // 500 yd: v ≈ 1758 fps, drop ≈ -64.4" (12.30 MOA / 3.58 MRAD)
        // 1000 yd: v ≈ 1088 fps (subsonic ~975 yd), drop ≈ 41.3 MOA (12.0 MRAD), ToF ≈ 1.79 s
        let p100 = &traj.points[1];
        let p500 = &traj.points[5];
        let p1000 = traj.points.last().unwrap();

        assert!(
            (mps_to_fps(p100.speed_mps) - 2416.7).abs() < 3.0,
            "100yd vel: {:.1} fps",
            mps_to_fps(p100.speed_mps)
        );
        assert!(p100.drop_m.abs() < 1e-4, "100yd zero drop: {}", p100.drop_m);
        // Must be linearly dynamically stable across supersonic flight!
        assert!(
            p100.stability.is_dynamically_stable && p500.stability.is_dynamically_stable,
            "Expected 175gr SMK supersonic stability: 100yd={:?}, 500yd={:?}",
            p100.stability,
            p500.stability
        );

        assert!(
            (mps_to_fps(p500.speed_mps) - 1758.0).abs() < 5.0,
            "500yd vel: {:.1} fps",
            mps_to_fps(p500.speed_mps)
        );
        assert!(
            (m_to_inches(p500.drop_m) - (-64.4)).abs() < 1.0,
            "500yd drop: {:.2} in",
            m_to_inches(p500.drop_m)
        );

        assert!(
            (mps_to_fps(p1000.speed_mps) - 1088.0).abs() < 10.0,
            "1000yd vel: {:.1} fps",
            mps_to_fps(p1000.speed_mps)
        );
        assert!(
            (p1000.elevation_moa - 41.3).abs() < 0.8,
            "1000yd drop MOA: {:.2}",
            p1000.elevation_moa
        );
        assert!(
            (p1000.time_s - 1.79).abs() < 0.03,
            "1000yd ToF: {:.3} s",
            p1000.time_s
        );
    }

    /// Verify emergent 6DOF spin drift (RH twist drifts RIGHT, LH twist drifts LEFT) and
    /// close agreement between STANAG 4355 MPM (4DOF) and Full Non-Rolling 6DOF!
    #[test]
    fn spin_drift_and_mpm_vs_6dof_agreement() {
        let preset = smk_175_308();
        let env = Environment::default();
        let mut launch_rh = LaunchConditions {
            muzzle_velocity_mps: preset.default_mv_mps,
            twist_inches: 10.0,
            sight_height_m: preset.default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            ..Default::default()
        };

        let cfg_mpm = SolverConfig {
            mode: SolverMode::ModifiedPointMass4Dof,
            max_range_m: yards_to_m(1000.0),
            sample_step_m: yards_to_m(100.0),
            ..Default::default()
        };
        let cfg_6dof = SolverConfig {
            mode: SolverMode::RigidBody6Dof,
            ..cfg_mpm.clone()
        };

        launch_rh.bore_elevation_rad = solve_zero(&preset.projectile, &env, &launch_rh, &cfg_mpm);
        let traj_mpm = simulate_trajectory(&preset.projectile, &env, &launch_rh, &cfg_mpm);
        let traj_6dof = simulate_trajectory(&preset.projectile, &env, &launch_rh, &cfg_6dof);

        let end_mpm = traj_mpm.points.last().unwrap();
        let end_6dof = traj_6dof.points.last().unwrap();

        // Both MPM and 6DOF must produce rightward spin drift (~6–12 inches at 1000 yds for .308 1:10"!)
        let sd_mpm_in = m_to_inches(end_mpm.drift_m);
        let sd_6dof_in = m_to_inches(end_6dof.drift_m);
        assert!(
            (4.0..=16.0).contains(&sd_mpm_in),
            "MPM 1000yd spin drift unexpected: {sd_mpm_in:.2} in"
        );
        assert!(
            (4.0..=16.0).contains(&sd_6dof_in),
            "6DOF 1000yd spin drift unexpected: {sd_6dof_in:.2} in"
        );
        assert!(
            (sd_mpm_in - sd_6dof_in).abs() < 2.5,
            "MPM ({sd_mpm_in:.2} in) and 6DOF ({sd_6dof_in:.2} in) spin drift diverged!"
        );
        // Drop agreement between MPM and 6DOF should be very tight (< 0.15 MRAD)
        assert!(
            (end_mpm.elevation_mrad - end_6dof.elevation_mrad).abs() < 0.15,
            "MPM vs 6DOF drop mismatch: {} vs {} MRAD",
            end_mpm.elevation_mrad,
            end_6dof.elevation_mrad
        );

        // Left-hand twist must invert spin drift symmetrically!
        let mut launch_lh = launch_rh;
        launch_lh.twist_inches = -10.0;
        let traj_lh = simulate_trajectory(&preset.projectile, &env, &launch_lh, &cfg_6dof);
        let sd_lh_in = m_to_inches(traj_lh.points.last().unwrap().drift_m);
        assert!(
            (sd_lh_in + sd_6dof_in).abs() < 0.15,
            "LH twist ({sd_lh_in:.2}) should mirror RH twist ({sd_6dof_in:.2})"
        );
    }

    /// Verify emergent 6DOF Aerodynamic Jump:
    /// With RH twist, a 3 o'clock wind (R->L) jumps UP (+drop) and a 9 o'clock wind (L->R) jumps DOWN (-drop)!
    #[test]
    fn emergent_6dof_aerodynamic_jump_sign_and_magnitude() {
        let preset = smk_175_308();
        let launch_base = LaunchConditions {
            muzzle_velocity_mps: preset.default_mv_mps,
            twist_inches: 10.0,
            sight_height_m: preset.default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            ..Default::default()
        };
        let cfg = SolverConfig {
            mode: SolverMode::RigidBody6Dof,
            max_range_m: yards_to_m(1000.0),
            sample_step_m: yards_to_m(1000.0),
            ..Default::default()
        };
        let env_calm = Environment::default();
        let mut launch = launch_base;
        launch.bore_elevation_rad = solve_zero(&preset.projectile, &env_calm, &launch, &cfg);

        let env_3 = Environment {
            wind: WindField::from_speed_and_clock(mph_to_mps(10.0), 3.0),
            ..Default::default()
        };
        let env_9 = Environment {
            wind: WindField::from_speed_and_clock(mph_to_mps(10.0), 9.0),
            ..Default::default()
        };

        let drop_calm = simulate_trajectory(&preset.projectile, &env_calm, &launch, &cfg)
            .points
            .last()
            .unwrap()
            .drop_m;
        let drop_3 = simulate_trajectory(&preset.projectile, &env_3, &launch, &cfg)
            .points
            .last()
            .unwrap()
            .drop_m;
        let drop_9 = simulate_trajectory(&preset.projectile, &env_9, &launch, &cfg)
            .points
            .last()
            .unwrap()
            .drop_m;

        // 3 o'clock wind -> UP (higher drop_m); 9 o'clock wind -> DOWN (lower drop_m)
        assert!(
            drop_3 > drop_calm + 0.02,
            "Expected 3 o'clock AJ UP: drop_3={drop_3:.4}, calm={drop_calm:.4}"
        );
        assert!(
            drop_9 < drop_calm - 0.02,
            "Expected 9 o'clock AJ DOWN: drop_9={drop_9:.4}, calm={drop_calm:.4}"
        );
    }

    /// Verify Tier 3 BRL-MR-3733 168gr SMK 6DOF transonic dynamic instability detection!
    #[test]
    fn smk_168_brl_6dof_transonic_yaw_growth() {
        let preset = smk_168_brl_6dof();
        let env = Environment::default();
        let mut launch = LaunchConditions {
            muzzle_velocity_mps: preset.default_mv_mps,
            twist_inches: 12.0,
            sight_height_m: preset.default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            initial_yaw_rad: 0.005, // tiny 0.29 deg launch perturbation
            ..Default::default()
        };
        let cfg = SolverConfig {
            mode: SolverMode::RigidBody6Dof,
            max_range_m: yards_to_m(1200.0),
            sample_step_m: yards_to_m(100.0),
            ..Default::default()
        };
        launch.bore_elevation_rad = solve_zero(&preset.projectile, &env, &launch, &cfg);
        let traj = simulate_trajectory(&preset.projectile, &env, &launch, &cfg);

        // Must cross into transonic/subsonic before 1200 yds and detect reduced Murphy stability margin
        assert!(traj.subsonic_range_m.is_some());
        let min_margin = traj
            .points
            .iter()
            .map(|p| p.stability.murphy_margin)
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_margin < 0.2,
            "Expected transonic dynamic stability dip for 168gr SMK, min Murphy margin = {min_margin}"
        );
    }

    /// Verify Rolling Asymmetric 6DOF produces radial CG-offset launch dispersion that rotates with roll phase!
    #[test]
    fn rolling_asymmetric_6dof_resolves_cg_offset_dispersion() {
        let mut proj = smk_175_308().projectile;
        proj.cg_offset_m = 2.0e-5; // ~0.0008" CG eccentricity
        proj.trim_moment_cm0 = 0.008;

        let env = Environment::default();
        let cfg = SolverConfig {
            mode: SolverMode::RollingAsymmetric6Dof,
            max_range_m: yards_to_m(500.0),
            sample_step_m: yards_to_m(500.0),
            ..Default::default()
        };
        let mut l0 = LaunchConditions {
            muzzle_velocity_mps: smk_175_308().default_mv_mps,
            twist_inches: 10.0,
            sight_height_m: smk_175_308().default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            initial_roll_phase_rad: 0.0,
            ..Default::default()
        };
        l0.bore_elevation_rad = solve_zero(&proj, &env, &l0, &SolverConfig {
            mode: SolverMode::ModifiedPointMass4Dof,
            ..cfg.clone()
        });
        let mut l_pi = l0;
        l_pi.initial_roll_phase_rad = core::f64::consts::PI;

        let t0 = simulate_trajectory(&proj, &env, &l0, &cfg);
        let t_pi = simulate_trajectory(&proj, &env, &l_pi, &cfg);
        let p0 = t0.points.last().unwrap();
        let p_pi = t_pi.points.last().unwrap();

        let sep = ((p0.drop_m - p_pi.drop_m).powi(2) + (p0.drift_m - p_pi.drift_m).powi(2)).sqrt();
        assert!(
            sep > 0.05,
            "Opposite roll phases with CG offset must separate at 500 yd, got sep={sep:.4} m"
        );
    }
}
