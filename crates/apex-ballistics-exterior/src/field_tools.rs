//! Practical precision-rifle & ELR field tools built directly on dense-output trajectories:
//! - Moving Target Lead (iterative Time-of-Flight intercept solver)
//! - Danger Space (range survivability window `[R_near, R_far]` for vertical target height)
//! - Maximum Point-Blank Range (MPBR) optimal hunting zero solver

use crate::solvers::simulate_trajectory;
use crate::types::{LaunchConditions, SolverConfig};
use crate::zeroing::solve_firing_solution;
use apex_ballistics_aero::ProjectileModel;
use apex_ballistics_env::Environment;
use apex_ballistics_units::{deg_to_rad, linear_to_moa, linear_to_mrad};

/// Iterative moving-target intercept and lead hold solution.
#[derive(Debug, Clone, Copy)]
pub struct MovingTargetSolution {
    pub initial_range_m: f64,
    pub intercept_range_m: f64,
    pub time_of_flight_s: f64,
    /// Pure lateral target motion lead during ToF (m).
    pub lateral_lead_m: f64,
    /// Lead hold in MRAD (positive = lead in direction of target travel).
    pub lead_mrad: f64,
    /// Lead hold in MOA.
    pub lead_moa: f64,
    /// Required elevation dial at intercept range (MRAD).
    pub elevation_mrad: f64,
    /// Required static windage dial at intercept range (MRAD; before adding mover lead).
    pub static_windage_mrad: f64,
}

/// Solve exact moving-target lead for a target initially at `initial_range_m` moving at `target_speed_mps`
/// along `crossing_angle_deg` relative to line of fire (`90°` = pure perpendicular crossing,
/// `0°` = moving straight away, `180°` = moving straight toward shooter).
pub fn solve_moving_target_lead(
    proj: &ProjectileModel,
    env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
    initial_range_m: f64,
    target_speed_mps: f64,
    crossing_angle_deg: f64,
) -> MovingTargetSolution {
    let ang = deg_to_rad(crossing_angle_deg);
    let v_radial = target_speed_mps * ang.cos(); // + away, - toward
    let v_cross = target_speed_mps * ang.sin();

    // Fixed-point iterate intercept range R_int = sqrt((R0 + v_radial*t)^2 + (v_cross*t)^2)
    let mut r_int = initial_range_m;
    let mut last_sol = solve_firing_solution(proj, env, launch, config, r_int);
    for _ in 0..5 {
        let tof = last_sol.impact_point.time_s;
        let r_new = ((initial_range_m + v_radial * tof).powi(2) + (v_cross * tof).powi(2)).sqrt();
        if (r_new - r_int).abs() < 0.05 {
            r_int = r_new;
            break;
        }
        r_int = r_new;
        last_sol = solve_firing_solution(proj, env, launch, config, r_int);
    }

    let tof = last_sol.impact_point.time_s;
    let lead_m = v_cross * tof;

    MovingTargetSolution {
        initial_range_m,
        intercept_range_m: r_int,
        time_of_flight_s: tof,
        lateral_lead_m: lead_m,
        lead_mrad: linear_to_mrad(lead_m, r_int),
        lead_moa: linear_to_moa(lead_m, r_int),
        elevation_mrad: last_sol.dial_elevation_mrad,
        static_windage_mrad: last_sol.dial_windage_mrad,
    }
}

/// Vertical range-estimation survivability envelope ("Danger Space") for a target of height `target_height_m`.
#[derive(Debug, Clone, Copy)]
pub struct DangerSpaceReport {
    pub dialed_range_m: f64,
    pub target_height_m: f64,
    pub near_range_m: f64,
    pub far_range_m: f64,
    pub total_danger_space_m: f64,
}

/// Compute exact Danger Space `[near_range_m, far_range_m]` where a rifle dialed dead-center at
/// `dialed_range_m` keeps impact within `±0.5 * target_height_m` of the aim point.
pub fn compute_danger_space(
    proj: &ProjectileModel,
    env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
    dialed_range_m: f64,
    target_height_m: f64,
) -> DangerSpaceReport {
    let sol = solve_firing_solution(proj, env, launch, config, dialed_range_m);
    let mut l = *launch;
    l.bore_elevation_rad = sol.target_bore_elevation_rad;
    l.bore_azimuth_rad = sol.target_bore_azimuth_rad;

    let half_h = 0.5 * target_height_m;
    let mut cfg = config.clone();
    cfg.max_range_m = dialed_range_m * 1.45 + 50.0;
    cfg.sample_step_m = 2.0;

    let traj = simulate_trajectory(proj, env, &l, &cfg);

    // Walk backward from dialed_range_m to find where drop exceeds +half_h (near edge)
    let mut near_r = 0.0;
    for w in traj.points.windows(2) {
        if w[1].range_m <= dialed_range_m + 1e-3 && w[0].drop_m >= half_h && w[1].drop_m <= half_h {
            let t = (half_h - w[0].drop_m) / (w[1].drop_m - w[0].drop_m).min(-1e-9);
            near_r = w[0].range_m + t.clamp(0.0, 1.0) * (w[1].range_m - w[0].range_m);
        }
    }

    // Walk forward from dialed_range_m to find where drop falls below -half_h (far edge)
    let mut far_r = dialed_range_m;
    for w in traj.points.windows(2) {
        if w[0].range_m >= dialed_range_m - 2.0 && w[0].drop_m >= -half_h && w[1].drop_m <= -half_h {
            let t = (-half_h - w[0].drop_m) / (w[1].drop_m - w[0].drop_m).min(-1e-9);
            far_r = w[0].range_m + t.clamp(0.0, 1.0) * (w[1].range_m - w[0].range_m);
            break;
        }
    }

    DangerSpaceReport {
        dialed_range_m,
        target_height_m,
        near_range_m: near_r,
        far_range_m: far_r,
        total_danger_space_m: (far_r - near_r).max(0.0),
    }
}

/// Maximum Point-Blank Range (MPBR) hunting zero report for a given vital zone diameter.
#[derive(Debug, Clone, Copy)]
pub struct MpbrReport {
    pub vital_diameter_m: f64,
    pub optimal_zero_range_m: f64,
    pub mpbr_range_m: f64,
    pub max_midrange_rise_m: f64,
}

/// Compute Maximum Point-Blank Range (MPBR): the optimal zero range where the trajectory peaks at
/// `+0.5 * vital_diameter_m` above LOS and drops to `-0.5 * vital_diameter_m` at `mpbr_range_m`.
pub fn compute_mpbr(
    proj: &ProjectileModel,
    env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
    vital_diameter_m: f64,
) -> MpbrReport {
    let half_v = 0.5 * vital_diameter_m;
    // Bisect bore elevation so maximum trajectory height above LOS equals +half_v
    let mut lo = 0.0_f64;
    let mut hi = 0.020_f64;
    let mut cfg = config.clone();
    cfg.max_range_m = 600.0;
    cfg.sample_step_m = 2.0;

    let mut l = *launch;
    l.incline_deg = 0.0;
    l.cant_deg = 0.0;

    for _ in 0..22 {
        let mid = 0.5 * (lo + hi);
        l.bore_elevation_rad = mid;
        let traj = simulate_trajectory(proj, env, &l, &cfg);
        let peak = traj
            .points
            .iter()
            .map(|p| p.drop_m)
            .fold(f64::NEG_INFINITY, f64::max);
        if peak < half_v {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    l.bore_elevation_rad = 0.5 * (lo + hi);
    let traj = simulate_trajectory(proj, env, &l, &cfg);

    let mut peak = f64::NEG_INFINITY;
    let mut zero_r = 0.0;
    let mut mpbr_r = 0.0;
    for w in traj.points.windows(2) {
        peak = peak.max(w[0].drop_m);
        // Far zero crossing (descending through 0)
        if w[0].drop_m >= 0.0 && w[1].drop_m < 0.0 {
            let t = (0.0 - w[0].drop_m) / (w[1].drop_m - w[0].drop_m);
            zero_r = w[0].range_m + t * (w[1].range_m - w[0].range_m);
        }
        // MPBR crossing (descending through -half_v)
        if w[0].drop_m >= -half_v && w[1].drop_m < -half_v {
            let t = (-half_v - w[0].drop_m) / (w[1].drop_m - w[0].drop_m);
            mpbr_r = w[0].range_m + t * (w[1].range_m - w[0].range_m);
            break;
        }
    }

    MpbrReport {
        vital_diameter_m,
        optimal_zero_range_m: zero_r,
        mpbr_range_m: mpbr_r,
        max_midrange_rise_m: peak,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SolverMode;
    use apex_ballistics_aero::presets::smk_175_308;
    use apex_ballistics_units::{inches_to_m, m_to_yards, mph_to_mps, yards_to_m};

    #[test]
    fn moving_target_lead_and_danger_space_sanity() {
        let preset = smk_175_308();
        let env = Environment::default();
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

        // 500 yd target walking perpendicularly at 3 mph (~1.34 m/s), ToF ~0.70 s -> lead ~0.94 m (~2.05 MRAD)
        let mv = solve_moving_target_lead(
            &preset.projectile,
            &env,
            &launch,
            &cfg,
            yards_to_m(500.0),
            mph_to_mps(3.0),
            90.0,
        );
        assert!(
            (1.7..=2.4).contains(&mv.lead_mrad),
            "Unexpected 3mph mover lead @ 500yd: {:.2} MRAD",
            mv.lead_mrad
        );

        // Danger space for an 18" target @ 600 yd should be ~50-90 yds
        let ds = compute_danger_space(
            &preset.projectile,
            &env,
            &launch,
            &cfg,
            yards_to_m(600.0),
            inches_to_m(18.0),
        );
        let ds_yd = m_to_yards(ds.total_danger_space_m);
        assert!(
            (35.0..=110.0).contains(&ds_yd),
            "Unexpected danger space @ 600yd: {ds_yd:.1} yd"
        );

        // MPBR for 8" vital zone (.308 175gr @ 2600 fps) -> ~280-320 yd MPBR with ~240-270 yd zero
        let mpbr = compute_mpbr(&preset.projectile, &env, &launch, &cfg, inches_to_m(8.0));
        let mpbr_yd = m_to_yards(mpbr.mpbr_range_m);
        assert!(
            (260.0..=330.0).contains(&mpbr_yd),
            "Unexpected 8\" MPBR: {mpbr_yd:.1} yd (zero {:.1} yd)",
            m_to_yards(mpbr.optimal_zero_range_m)
        );
    }
}
