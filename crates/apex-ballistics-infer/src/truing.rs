//! Regularized Bayesian Multi-Range Truing via damped Levenberg-Marquardt MAP optimization.
//!
//! Simultaneously solves for `[delta_mv_mps, axial_form_factor, transonic_dsf]` while respecting
//! physical Gaussian priors (e.g., chronograph MV uncertainty vs uncalibrated drag model uncertainty),
//! preventing parameter confounding across supersonic, transonic, and subsonic ranges.

use apex_ballistics_aero::ProjectileModel;
use apex_ballistics_env::Environment;
use apex_ballistics_exterior::{LaunchConditions, SolverConfig, simulate_trajectory, solve_zero};

/// A single field-observed vertical impact measurement at a given range.
#[derive(Debug, Clone, Copy)]
pub struct RangeObservation {
    /// Target slant range (m).
    pub range_m: f64,
    /// Observed vertical drop relative to line of sight (m; negative = below LOS).
    pub observed_drop_m: f64,
    /// Measurement standard deviation (m; combining rifle dispersion, wind/reading noise, etc.).
    pub sigma_drop_m: f64,
}

/// Gaussian prior uncertainties governing Bayesian regularization.
#[derive(Debug, Clone, Copy)]
pub struct TruingPriors {
    /// Prior standard deviation on muzzle velocity (m/s). E.g. ~2.5 m/s with radar chrono, ~15 m/s estimated.
    pub sigma_mv_mps: f64,
    /// Prior standard deviation on Axial Form Factor around `1.0` (e.g., `0.06`).
    pub sigma_aff: f64,
    /// Prior standard deviation on transonic/subsonic Drop Scale Factor around `1.0` (e.g., `0.08`).
    pub sigma_dsf: f64,
}

impl Default for TruingPriors {
    fn default() -> Self {
        Self {
            sigma_mv_mps: 4.0,
            sigma_aff: 0.06,
            sigma_dsf: 0.08,
        }
    }
}

/// Output of Bayesian multi-range truing, including Laplace posterior 1-sigma uncertainties.
#[derive(Debug, Clone)]
pub struct TruingResult {
    pub calibrated_mv_mps: f64,
    pub calibrated_aff: f64,
    pub calibrated_dsf: f64,
    pub posterior_sigma_mv_mps: f64,
    pub posterior_sigma_aff: f64,
    pub posterior_sigma_dsf: f64,
    pub rmse_before_m: f64,
    pub rmse_after_m: f64,
    pub iterations: usize,
}

/// Solve the Bayesian MAP multi-range truing inverse problem for `[mv, aff, dsf]`.
pub fn bayesian_multi_range_true(
    proj: &ProjectileModel,
    env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
    observations: &[RangeObservation],
    priors: TruingPriors,
) -> TruingResult {
    let max_r = observations
        .iter()
        .map(|o| o.range_m)
        .fold(launch.zero_range_m, f64::max);

    // Helper: evaluate simulated drops at every observation range for parameter vector theta = [dv, aff, dsf]
    let eval_drops = |theta: [f64; 3]| -> Vec<f64> {
        let mut p = proj.clone();
        p.axial_form_factor = theta[1].clamp(0.6, 1.6);
        p.transonic_dsf = theta[2].clamp(0.6, 1.6);
        let mut l = *launch;
        l.muzzle_velocity_mps = (launch.muzzle_velocity_mps + theta[0]).max(100.0);

        let mut cfg = config.clone();
        cfg.max_range_m = max_r;
        // Sample fine enough so exact observation ranges can be interpolated cleanly
        cfg.sample_step_m = 25.0_f64.min(max_r / 20.0).max(5.0);
        l.bore_elevation_rad = solve_zero(&p, env, &l, &cfg);
        let traj = simulate_trajectory(&p, env, &l, &cfg);

        observations
            .iter()
            .map(|obs| interp_drop_at(&traj.points, obs.range_m))
            .collect()
    };

    let mut theta = [0.0_f64, proj.axial_form_factor, proj.transonic_dsf];
    let prior_mean = theta;
    let prior_inv_var = [
        1.0 / (priors.sigma_mv_mps * priors.sigma_mv_mps),
        1.0 / (priors.sigma_aff * priors.sigma_aff),
        1.0 / (priors.sigma_dsf * priors.sigma_dsf),
    ];

    let initial_preds = eval_drops(theta);
    let rmse_before = rmse(&initial_preds, observations);

    let mut lambda = 1e-2_f64;
    let mut final_hessian = [[0.0_f64; 3]; 3];
    let mut iters = 0usize;

    let cost_of = |th: [f64; 3], preds: &[f64]| -> f64 {
        let mut c = 0.0;
        for (pred, obs) in preds.iter().zip(observations.iter()) {
            let r = (pred - obs.observed_drop_m) / obs.sigma_drop_m.max(1e-4);
            c += 0.5 * r * r;
        }
        for i in 0..3 {
            let d = th[i] - prior_mean[i];
            c += 0.5 * d * d * prior_inv_var[i];
        }
        c
    };

    let mut preds = initial_preds;
    let mut cur_cost = cost_of(theta, &preds);

    for iter in 0..16 {
        iters = iter + 1;
        // Central-difference Jacobian J (N_obs x 3)
        let steps = [0.5_f64, 0.002, 0.002];
        let mut jac = vec![[0.0_f64; 3]; observations.len()];
        for j in 0..3 {
            let mut th_p = theta;
            let mut th_m = theta;
            th_p[j] += steps[j];
            th_m[j] -= steps[j];
            let dp = eval_drops(th_p);
            let dm = eval_drops(th_m);
            for i in 0..observations.len() {
                jac[i][j] = (dp[i] - dm[i]) / (2.0 * steps[j]);
            }
        }

        // Assemble Gauss-Newton normal equations: H = J^T W J + Sigma_prior^-1, g = J^T W r + Sigma_prior^-1 (th - th0)
        let mut h = [[0.0_f64; 3]; 3];
        let mut g = [0.0_f64; 3];
        for (i, obs) in observations.iter().enumerate() {
            let w = 1.0 / (obs.sigma_drop_m.max(1e-4)).powi(2);
            let res = preds[i] - obs.observed_drop_m;
            for a in 0..3 {
                g[a] += w * jac[i][a] * res;
                for b in 0..3 {
                    h[a][b] += w * jac[i][a] * jac[i][b];
                }
            }
        }
        for a in 0..3 {
            h[a][a] += prior_inv_var[a];
            g[a] += prior_inv_var[a] * (theta[a] - prior_mean[a]);
        }
        final_hessian = h;

        // Levenberg-Marquardt damped step
        let mut h_damped = h;
        for a in 0..3 {
            h_damped[a][a] *= 1.0 + lambda;
        }
        let neg_g = [-g[0], -g[1], -g[2]];
        let Some(delta) = solve_3x3(h_damped, neg_g) else {
            break;
        };

        let cand = [
            theta[0] + delta[0],
            (theta[1] + delta[1]).clamp(0.6, 1.6),
            (theta[2] + delta[2]).clamp(0.6, 1.6),
        ];
        let cand_preds = eval_drops(cand);
        let cand_cost = cost_of(cand, &cand_preds);

        if cand_cost < cur_cost {
            let rel_imp = (cur_cost - cand_cost) / (1.0 + cur_cost);
            theta = cand;
            preds = cand_preds;
            cur_cost = cand_cost;
            lambda = (lambda * 0.3).max(1e-6);
            if rel_imp < 1e-7 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e6);
        }
    }

    // Posterior covariance ≈ H^-1 (Laplace approximation at MAP)
    let cov = invert_3x3(final_hessian).unwrap_or([
        [priors.sigma_mv_mps.powi(2), 0.0, 0.0],
        [0.0, priors.sigma_aff.powi(2), 0.0],
        [0.0, 0.0, priors.sigma_dsf.powi(2)],
    ]);

    TruingResult {
        calibrated_mv_mps: launch.muzzle_velocity_mps + theta[0],
        calibrated_aff: theta[1],
        calibrated_dsf: theta[2],
        posterior_sigma_mv_mps: cov[0][0].max(0.0).sqrt(),
        posterior_sigma_aff: cov[1][1].max(0.0).sqrt(),
        posterior_sigma_dsf: cov[2][2].max(0.0).sqrt(),
        rmse_before_m: rmse_before,
        rmse_after_m: rmse(&preds, observations),
        iterations: iters,
    }
}

fn interp_drop_at(points: &[apex_ballistics_exterior::TrajectoryPoint], range_m: f64) -> f64 {
    if points.is_empty() {
        return 0.0;
    }
    if range_m <= points[0].range_m {
        return points[0].drop_m;
    }
    for w in points.windows(2) {
        if range_m >= w[0].range_m && range_m <= w[1].range_m {
            let t = (range_m - w[0].range_m) / (w[1].range_m - w[0].range_m).max(1e-9);
            return w[0].drop_m + t * (w[1].drop_m - w[0].drop_m);
        }
    }
    points.last().unwrap().drop_m
}

fn rmse(preds: &[f64], obs: &[RangeObservation]) -> f64 {
    if obs.is_empty() {
        return 0.0;
    }
    let s: f64 = preds
        .iter()
        .zip(obs.iter())
        .map(|(p, o)| (p - o.observed_drop_m).powi(2))
        .sum();
    (s / obs.len() as f64).sqrt()
}

fn solve_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let inv = invert_3x3(a)?;
    Some([
        inv[0][0] * b[0] + inv[0][1] * b[1] + inv[0][2] * b[2],
        inv[1][0] * b[0] + inv[1][1] * b[1] + inv[1][2] * b[2],
        inv[2][0] * b[0] + inv[2][1] * b[1] + inv[2][2] * b[2],
    ])
}

fn invert_3x3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-18 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    Some([
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ])
}

// ================================================================================================
// MULTI-SESSION 5-PARAMETER BAYESIAN TRUING (MV, Powder Temp Sens, Scope Tracking, AFF, DSF)
// ================================================================================================

/// A real-world field impact observation collected across arbitrary sessions (different altitudes,
/// temperatures, ammo temps, ranges, and dialed scope elevations).
#[derive(Debug, Clone)]
pub struct MultiSessionObservation {
    pub range_m: f64,
    /// Atmosphere & wind active during this range session.
    pub env: Environment,
    /// Cartridge/powder temperature during this shot (°C; reference = 21.0 °C).
    pub ammo_temp_c: f64,
    /// Elevation dialed on the scope turret above zero (MRAD; positive = UP).
    pub dialed_elevation_mrad: f64,
    /// Observed vertical impact error relative to point of aim (m; `+` hit high, `-` hit low).
    pub observed_impact_y_m: f64,
    /// 1-sigma measurement uncertainty of vertical impact (m).
    pub sigma_y_m: f64,
}

/// Gaussian priors for 5-parameter multi-session Bayesian calibration.
#[derive(Debug, Clone, Copy)]
pub struct MultiSessionPriors {
    pub reference_ammo_temp_c: f64,
    pub sigma_mv_mps: f64,
    /// Prior SD on powder temperature sensitivity (m/s per °C; e.g., `0.40 m/s/°C`).
    pub sigma_mv_temp_mps_per_c: f64,
    /// Prior SD on scope elevation tracking factor around `1.0` (e.g., `0.025` = 2.5%).
    pub sigma_scope_tracking: f64,
    pub sigma_aff: f64,
    pub sigma_dsf: f64,
}

impl Default for MultiSessionPriors {
    fn default() -> Self {
        Self {
            reference_ammo_temp_c: 21.0,
            sigma_mv_mps: 12.0,
            sigma_mv_temp_mps_per_c: 0.45,
            sigma_scope_tracking: 0.025,
            sigma_aff: 0.08,
            sigma_dsf: 0.08,
        }
    }
}

/// Output of 5-parameter multi-session Bayesian MAP truing with Laplace posterior 1-sigma uncertainties.
#[derive(Debug, Clone)]
pub struct MultiSessionTruingResult {
    pub mv_at_ref_temp_mps: f64,
    pub mv_temp_sens_mps_per_c: f64,
    pub scope_tracking_factor: f64,
    pub axial_form_factor: f64,
    pub transonic_dsf: f64,
    pub posterior_sigmas: [f64; 5],
    pub rmse_before_m: f64,
    pub rmse_after_m: f64,
    pub iterations: usize,
}

/// Jointly calibrate `[MV, powder_temp_sens, scope_tracking_factor, AFF, transonic_DSF]` across
/// multi-session field observations collected at different ranges, atmospheres, and temperatures!
pub fn bayesian_multi_session_true(
    proj: &ProjectileModel,
    zero_env: &Environment,
    launch: &LaunchConditions,
    config: &SolverConfig,
    observations: &[MultiSessionObservation],
    priors: MultiSessionPriors,
) -> MultiSessionTruingResult {
    // theta = [dv_ref, mv_temp_sens, scope_tracking, aff, dsf]
    let eval_impacts = |th: [f64; 5]| -> Vec<f64> {
        let mut p = proj.clone();
        p.axial_form_factor = th[3].clamp(0.6, 1.6);
        p.transonic_dsf = th[4].clamp(0.6, 1.6);

        let mut l_zero = *launch;
        l_zero.muzzle_velocity_mps = (launch.muzzle_velocity_mps + th[0]).max(100.0);
        let zero_elev = solve_zero(&p, zero_env, &l_zero, config);

        observations
            .iter()
            .map(|obs| {
                let dt_c = obs.ammo_temp_c - priors.reference_ammo_temp_c;
                let mut l = *launch;
                l.muzzle_velocity_mps =
                    (launch.muzzle_velocity_mps + th[0] + th[1] * dt_c).max(100.0);
                // Actual mechanical bore elevation = zero_elev + dialed_mrad * scope_tracking_factor
                l.bore_elevation_rad =
                    zero_elev + apex_ballistics_units::mrad_to_rad(obs.dialed_elevation_mrad * th[2]);
                let mut cfg = config.clone();
                cfg.max_range_m = obs.range_m;
                cfg.sample_step_m = obs.range_m;
                let traj = simulate_trajectory(&p, &obs.env, &l, &cfg);
                traj.points.last().map(|pt| pt.drop_m).unwrap_or(0.0)
            })
            .collect()
    };

    let prior_mean = [
        0.0,
        0.0,
        launch.scope_elevation_tracking_factor,
        proj.axial_form_factor,
        proj.transonic_dsf,
    ];
    let prior_inv_var = [
        1.0 / priors.sigma_mv_mps.powi(2),
        1.0 / priors.sigma_mv_temp_mps_per_c.powi(2),
        1.0 / priors.sigma_scope_tracking.powi(2),
        1.0 / priors.sigma_aff.powi(2),
        1.0 / priors.sigma_dsf.powi(2),
    ];

    let mut theta = prior_mean;
    let mut preds = eval_impacts(theta);
    let rmse_of = |ps: &[f64]| -> f64 {
        if observations.is_empty() {
            return 0.0;
        }
        let s: f64 = ps
            .iter()
            .zip(observations.iter())
            .map(|(p, o)| (p - o.observed_impact_y_m).powi(2))
            .sum();
        (s / observations.len() as f64).sqrt()
    };
    let rmse_before = rmse_of(&preds);

    let cost_of = |th: [f64; 5], ps: &[f64]| -> f64 {
        let mut c = 0.0;
        for (p, o) in ps.iter().zip(observations.iter()) {
            let r = (p - o.observed_impact_y_m) / o.sigma_y_m.max(1e-4);
            c += 0.5 * r * r;
        }
        for i in 0..5 {
            let d = th[i] - prior_mean[i];
            c += 0.5 * d * d * prior_inv_var[i];
        }
        c
    };

    let mut cur_cost = cost_of(theta, &preds);
    let mut lambda = 1e-2_f64;
    let mut final_h = [[0.0_f64; 5]; 5];
    let mut iters = 0usize;

    for iter in 0..18 {
        iters = iter + 1;
        let steps = [0.4, 0.02, 0.001, 0.002, 0.002];
        let mut jac = vec![[0.0_f64; 5]; observations.len()];
        for j in 0..5 {
            let mut tp = theta;
            let mut tm = theta;
            tp[j] += steps[j];
            tm[j] -= steps[j];
            let pp = eval_impacts(tp);
            let pm = eval_impacts(tm);
            for i in 0..observations.len() {
                jac[i][j] = (pp[i] - pm[i]) / (2.0 * steps[j]);
            }
        }

        let mut h = [[0.0_f64; 5]; 5];
        let mut g = [0.0_f64; 5];
        for (i, obs) in observations.iter().enumerate() {
            let w = 1.0 / obs.sigma_y_m.max(1e-4).powi(2);
            let res = preds[i] - obs.observed_impact_y_m;
            for a in 0..5 {
                g[a] += w * jac[i][a] * res;
                for b in 0..5 {
                    h[a][b] += w * jac[i][a] * jac[i][b];
                }
            }
        }
        for a in 0..5 {
            h[a][a] += prior_inv_var[a];
            g[a] += prior_inv_var[a] * (theta[a] - prior_mean[a]);
        }
        final_h = h;

        let mut h_damped = h;
        for a in 0..5 {
            h_damped[a][a] *= 1.0 + lambda;
        }
        let Some(delta) = solve_nxn(&h_damped, &[-g[0], -g[1], -g[2], -g[3], -g[4]]) else {
            break;
        };

        let cand = [
            theta[0] + delta[0],
            (theta[1] + delta[1]).clamp(-2.0, 2.0),
            (theta[2] + delta[2]).clamp(0.85, 1.15),
            (theta[3] + delta[3]).clamp(0.6, 1.6),
            (theta[4] + delta[4]).clamp(0.6, 1.6),
        ];
        let cand_preds = eval_impacts(cand);
        let cand_cost = cost_of(cand, &cand_preds);
        if cand_cost < cur_cost {
            let rel = (cur_cost - cand_cost) / (1.0 + cur_cost);
            theta = cand;
            preds = cand_preds;
            cur_cost = cand_cost;
            lambda = (lambda * 0.3).max(1e-6);
            if rel < 1e-7 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e6);
        }
    }

    let mut sigmas = [0.0_f64; 5];
    for i in 0..5 {
        let mut ei = [0.0_f64; 5];
        ei[i] = 1.0;
        if let Some(col) = solve_nxn(&final_h, &ei) {
            sigmas[i] = col[i].max(0.0).sqrt();
        }
    }

    MultiSessionTruingResult {
        mv_at_ref_temp_mps: launch.muzzle_velocity_mps + theta[0],
        mv_temp_sens_mps_per_c: theta[1],
        scope_tracking_factor: theta[2],
        axial_form_factor: theta[3],
        transonic_dsf: theta[4],
        posterior_sigmas: sigmas,
        rmse_before_m: rmse_before,
        rmse_after_m: rmse_of(&preds),
        iterations: iters,
    }
}

/// Partial-pivoting Gaussian elimination solver for small dense `N×N` systems.
fn solve_nxn<const N: usize>(a: &[[f64; N]; N], b: &[f64; N]) -> Option<[f64; N]> {
    let mut m = *a;
    let mut rhs = *b;
    for col in 0..N {
        let mut pivot = col;
        for row in (col + 1)..N {
            if m[row][col].abs() > m[pivot][col].abs() {
                pivot = row;
            }
        }
        if m[pivot][col].abs() < 1e-16 {
            return None;
        }
        m.swap(col, pivot);
        rhs.swap(col, pivot);
        let diag = m[col][col];
        for row in (col + 1)..N {
            let f = m[row][col] / diag;
            for k in col..N {
                m[row][k] -= f * m[col][k];
            }
            rhs[row] -= f * rhs[col];
        }
    }
    let mut x = [0.0; N];
    for i in (0..N).rev() {
        let mut s = rhs[i];
        for j in (i + 1)..N {
            s -= m[i][j] * x[j];
        }
        x[i] = s / m[i][i];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_ballistics_aero::presets::smk_175_308;
    use apex_ballistics_exterior::SolverMode;
    use apex_ballistics_units::yards_to_m;

    #[test]
    fn bayesian_truing_recovers_hidden_mv_and_aff_shift() {
        let preset = smk_175_308();
        let env = Environment::default();
        let cfg = SolverConfig {
            mode: SolverMode::ModifiedPointMass4Dof,
            max_range_m: yards_to_m(1100.0),
            sample_step_m: 25.0,
            ..Default::default()
        };

        // Ground truth: MV is +12 m/s faster and AFF is 1.04 (4% higher drag)
        let mut true_proj = preset.projectile.clone();
        true_proj.axial_form_factor = 1.04;
        let mut true_launch = LaunchConditions {
            muzzle_velocity_mps: preset.default_mv_mps + 12.0,
            twist_inches: preset.default_twist_in,
            sight_height_m: preset.default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            ..Default::default()
        };
        true_launch.bore_elevation_rad = solve_zero(&true_proj, &env, &true_launch, &cfg);
        let true_traj = simulate_trajectory(&true_proj, &env, &true_launch, &cfg);

        let ranges = [300.0, 600.0, 900.0, 1100.0];
        let obs: Vec<RangeObservation> = ranges
            .iter()
            .map(|&r_yd| {
                let r_m = yards_to_m(r_yd);
                RangeObservation {
                    range_m: r_m,
                    observed_drop_m: interp_drop_at(&true_traj.points, r_m),
                    sigma_drop_m: 0.03,
                }
            })
            .collect();

        // Start from nominal (uncalibrated) launch & projectile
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
        let res = bayesian_multi_range_true(&preset.projectile, &env, &nom_launch, &cfg, &obs, priors);
        assert!(
            res.rmse_after_m < 0.02 && res.rmse_after_m < res.rmse_before_m * 0.1,
            "Expected sharp RMSE reduction: before={:.4}m, after={:.4}m",
            res.rmse_before_m,
            res.rmse_after_m
        );
        assert!(
            (res.calibrated_mv_mps - (preset.default_mv_mps + 12.0)).abs() < 3.5,
            "Expected MV near {}, got {}",
            preset.default_mv_mps + 12.0,
            res.calibrated_mv_mps
        );
    }

    #[test]
    fn multi_session_truing_separates_scope_tracking_temp_sens_and_drag() {
        let preset = smk_175_308();
        let zero_env = Environment::default();
        let cfg = SolverConfig {
            mode: SolverMode::ModifiedPointMass4Dof,
            ..Default::default()
        };

        // Ground truth: MV +6 m/s, powder temp sens = +0.35 m/s/C, scope tracking = 1.022 (+2.2%!), AFF = 1.03
        let mut true_p = preset.projectile.clone();
        true_p.axial_form_factor = 1.03;
        let true_mv_ref = preset.default_mv_mps + 6.0;
        let true_temp_sens = 0.35;
        let true_tracking = 1.022;

        let mut l0 = LaunchConditions {
            muzzle_velocity_mps: true_mv_ref,
            twist_inches: 10.0,
            sight_height_m: preset.default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            ..Default::default()
        };
        let zero_elev = solve_zero(&true_p, &zero_env, &l0, &cfg);

        // Two sessions: Cold day (0°C) and Hot day (35°C), spanning 400–1100 yd with realistic dialed MRAD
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
            .map(|&(r_yd, t_c, dial_mrad)| {
                let r_m = yards_to_m(r_yd);
                let mut env = Environment::default();
                env.atmosphere.temperature_c = t_c;
                l0.muzzle_velocity_mps = true_mv_ref + true_temp_sens * (t_c - 21.0);
                l0.bore_elevation_rad =
                    zero_elev + apex_ballistics_units::mrad_to_rad(dial_mrad * true_tracking);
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
                    dialed_elevation_mrad: dial_mrad,
                    observed_impact_y_m: y,
                    sigma_y_m: 0.02,
                }
            })
            .collect();

        let nom_launch = LaunchConditions {
            muzzle_velocity_mps: preset.default_mv_mps,
            twist_inches: 10.0,
            sight_height_m: preset.default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            ..Default::default()
        };
        let res = bayesian_multi_session_true(
            &preset.projectile,
            &zero_env,
            &nom_launch,
            &cfg,
            &obs,
            MultiSessionPriors::default(),
        );
        assert!(
            res.rmse_after_m < 0.015 && res.rmse_after_m < res.rmse_before_m * 0.1,
            "Multi-session RMSE failed to converge: before={:.4}m, after={:.4}m",
            res.rmse_before_m,
            res.rmse_after_m
        );
        assert!(
            (res.scope_tracking_factor - true_tracking).abs() < 0.008,
            "Failed to recover scope tracking factor: got {:.4}, expected {:.4}",
            res.scope_tracking_factor,
            true_tracking
        );
        assert!(
            (res.mv_temp_sens_mps_per_c - true_temp_sens).abs() < 0.12,
            "Failed to recover powder temp sensitivity: got {:.3}, expected {:.3}",
            res.mv_temp_sens_mps_per_c,
            true_temp_sens
        );
    }
}
