//! Transitional ballistics muzzle-plume model (0–35 calibers past the crown)
//! and chronograph-driven powder-lot calibration (`calibrate_powder_lot`).

use crate::{InternalLoadConfig, simulate_internal_ballistics};
use apex_ballistics_units::Vec3;
use core::f64::consts::PI;

/// Muzzle device type affecting supersonic exit-gas expansion and blast asymmetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuzzleDevice {
    BareCrown,
    MuzzleBrake,
    Suppressor,
}

/// Output of the transitional ballistics (muzzle-blast plume) phase bridging internal -> 6DOF exterior.
#[derive(Debug, Clone, Copy)]
pub struct TransitionalReport {
    /// Projectile velocity right at crown uncorking (m/s).
    pub crown_velocity_mps: f64,
    /// Secondary post-crown acceleration imparted by supersonic exit gases (m/s; typically +2..+6 m/s).
    pub plume_delta_v_mps: f64,
    /// Final free-flight velocity entering exterior ballistics (m/s).
    pub free_flight_velocity_mps: f64,
    /// Estimated supersonic exit-gas jet velocity at crown (m/s).
    pub gas_exit_velocity_mps: f64,
    /// Approximate extent of active gas-overtake plume zone (m; ~20-35 calibers).
    pub plume_length_m: f64,
    /// Blast-induced launch tip-off angular rate perturbation (rad/s).
    pub blast_tipoff_rad_s: Vec3,
}

/// Model the Klingenberg/Schmidt transitional ballistics muzzle-gas expansion zone.
pub fn evaluate_transitional_plume(
    cfg: &InternalLoadConfig,
    crown_velocity_mps: f64,
    muzzle_pressure_pa: f64,
    device: MuzzleDevice,
) -> TransitionalReport {
    let area = 0.25 * PI * cfg.bore_diameter_m * cfg.bore_diameter_m;
    // Supersonic propellant gas speed leaving muzzle (~1.6–2.0x sonic velocity of hot propellant gas)
    let gas_vel = (cfg.propellant.gamma * cfg.propellant.impetus_j_kg).sqrt() * 1.25;

    // Effective pressure-decay length scale L_p (bare crown ~ 4.5 calibers, brake diverts gas ~ 2.2 cal,
    // suppressor retains elevated baffle gas ~ 6.5 cal -> classic "suppressor freebore boost"!)
    let (decay_cal, plume_cal, tipoff_scale) = match device {
        MuzzleDevice::BareCrown => (4.5, 25.0, 1.0),
        MuzzleDevice::MuzzleBrake => (2.2, 16.0, 0.75),
        MuzzleDevice::Suppressor => (7.0, 34.0, 0.55),
    };
    let l_decay = decay_cal * cfg.bore_diameter_m;
    let plume_length = plume_cal * cfg.bore_diameter_m;

    // Work done by exponentially decaying base pressure P(x) = P_muzzle * exp(-x / L_decay)
    // acting while gas speed exceeds bullet speed
    let impulse_factor = ((gas_vel - crown_velocity_mps) / gas_vel.max(1.0)).clamp(0.05, 0.9);
    let work_j = muzzle_pressure_pa * area * l_decay * (1.0 - (-plume_length / l_decay).exp())
        * impulse_factor
        * 0.38;
    let v_free = (crown_velocity_mps * crown_velocity_mps + 2.0 * work_j / cfg.projectile_mass_kg)
        .sqrt();
    let delta_v = v_free - crown_velocity_mps;

    // Minor asymmetric blast tip-off proportional to muzzle pressure
    let blast_tipoff = 0.06 * tipoff_scale * (muzzle_pressure_pa / 70.0e6);

    TransitionalReport {
        crown_velocity_mps,
        plume_delta_v_mps: delta_v,
        free_flight_velocity_mps: v_free,
        gas_exit_velocity_mps: gas_vel,
        plume_length_m: plume_length,
        blast_tipoff_rad_s: Vec3::new(0.0, 0.0, blast_tipoff),
    }
}

/// A chronographed handload test point used to calibrate propellant burn rate to a real powder lot.
#[derive(Debug, Clone, Copy)]
pub struct ChronoChargePoint {
    pub charge_mass_kg: f64,
    pub observed_mv_mps: f64,
}

/// Calibrated propellant lot parameters recovered from chronograph ladder data.
#[derive(Debug, Clone, Copy)]
pub struct PowderCalibrationResult {
    pub calibrated_burn_rate_coeff: f64,
    pub calibrated_shot_start_pa: f64,
    pub mv_rmse_before_mps: f64,
    pub mv_rmse_after_mps: f64,
    pub iterations: usize,
}

/// Calibrate `(burn_rate_coeff, shot_start_pressure_pa)` of `base_cfg` to match a user's
/// chronographed charge-weight ladder via damped Levenberg-Marquardt least squares!
pub fn calibrate_powder_lot(
    base_cfg: &InternalLoadConfig,
    ladder: &[ChronoChargePoint],
) -> PowderCalibrationResult {
    let eval_mvs = |u1: f64, p_start: f64| -> Vec<f64> {
        ladder
            .iter()
            .map(|pt| {
                let mut c = base_cfg.clone();
                c.charge_mass_kg = pt.charge_mass_kg;
                c.propellant.burn_rate_coeff = u1.clamp(1e-5, 5e-4);
                c.shot_start_pressure_pa = p_start.clamp(5.0e6, 90.0e6);
                simulate_internal_ballistics(&c).muzzle_velocity_mps
            })
            .collect()
    };

    let rmse = |preds: &[f64]| -> f64 {
        if ladder.is_empty() {
            return 0.0;
        }
        let s: f64 = preds
            .iter()
            .zip(ladder.iter())
            .map(|(p, o)| (p - o.observed_mv_mps).powi(2))
            .sum();
        (s / ladder.len() as f64).sqrt()
    };

    let mut u1 = base_cfg.propellant.burn_rate_coeff;
    let mut ps = base_cfg.shot_start_pressure_pa;
    let mut preds = eval_mvs(u1, ps);
    let rmse_before = rmse(&preds);
    let mut cur_err = rmse_before * rmse_before;
    let mut lambda = 1e-2_f64;
    let mut iters = 0usize;

    for iter in 0..16 {
        iters = iter + 1;
        let du = u1 * 1e-3;
        let dp = ps * 1e-2;
        let pu = eval_mvs(u1 + du, ps);
        let mu = eval_mvs(u1 - du, ps);
        let pp = eval_mvs(u1, ps + dp);
        let mp = eval_mvs(u1, ps - dp);

        let mut h00 = 0.0;
        let mut h01 = 0.0;
        let mut h11 = 0.0;
        let mut g0 = 0.0;
        let mut g1 = 0.0;

        for (i, obs) in ladder.iter().enumerate() {
            let j0 = (pu[i] - mu[i]) / (2.0 * du);
            let j1 = (pp[i] - mp[i]) / (2.0 * dp);
            let r = preds[i] - obs.observed_mv_mps;
            h00 += j0 * j0;
            h01 += j0 * j1;
            h11 += j1 * j1;
            g0 += j0 * r;
            g1 += j1 * r;
        }
        // Mild prior on shot_start_pressure so single-charge ladders stay well-conditioned
        let prior_ps = 1e-13;
        h11 += prior_ps;
        g1 += prior_ps * (ps - base_cfg.shot_start_pressure_pa);

        let a00 = h00 * (1.0 + lambda) + 1e-12;
        let a11 = h11 * (1.0 + lambda) + 1e-12;
        let det = a00 * a11 - h01 * h01;
        if det.abs() < 1e-30 {
            break;
        }
        let d_u1 = -(a11 * g0 - h01 * g1) / det;
        let d_ps = -(-h01 * g0 + a00 * g1) / det;

        let cand_u1 = (u1 + d_u1).clamp(1e-5, 5e-4);
        let cand_ps = (ps + d_ps).clamp(5.0e6, 90.0e6);
        let cand_preds = eval_mvs(cand_u1, cand_ps);
        let cand_rmse = rmse(&cand_preds);
        let cand_err = cand_rmse * cand_rmse;

        if cand_err < cur_err {
            u1 = cand_u1;
            ps = cand_ps;
            preds = cand_preds;
            let rel = (cur_err - cand_err) / (1.0 + cur_err);
            cur_err = cand_err;
            lambda = (lambda * 0.3).max(1e-6);
            if rel < 1e-7 || cand_rmse < 0.05 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e6);
        }
    }

    PowderCalibrationResult {
        calibrated_burn_rate_coeff: u1,
        calibrated_shot_start_pa: ps,
        mv_rmse_before_mps: rmse_before,
        mv_rmse_after_mps: rmse(&preds),
        iterations: iters,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_ballistics_units::grains_to_kg;

    #[test]
    fn suppressor_gives_larger_plume_boost_than_muzzle_brake() {
        let cfg = InternalLoadConfig::reference_308_175smk();
        let res = simulate_internal_ballistics(&cfg);
        let brake = evaluate_transitional_plume(
            &cfg,
            res.muzzle_velocity_mps,
            res.muzzle_pressure_pa,
            MuzzleDevice::MuzzleBrake,
        );
        let supp = evaluate_transitional_plume(
            &cfg,
            res.muzzle_velocity_mps,
            res.muzzle_pressure_pa,
            MuzzleDevice::Suppressor,
        );
        assert!(supp.plume_delta_v_mps > brake.plume_delta_v_mps);
        assert!(supp.plume_delta_v_mps > 2.0 && supp.plume_delta_v_mps < 20.0);
    }

    #[test]
    fn powder_lot_calibration_recovers_fast_lot_from_chrono_ladder() {
        let base = InternalLoadConfig::reference_308_175smk();
        // Simulate a 6% faster real-world powder lot across 4 charge weights (41.5..44.5 gr)
        let mut fast_lot = base.clone();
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

        let cal = calibrate_powder_lot(&base, &ladder);
        assert!(
            cal.mv_rmse_after_mps < 0.3 && cal.mv_rmse_after_mps < cal.mv_rmse_before_mps * 0.05,
            "Calibration failed: before={:.2} m/s, after={:.2} m/s",
            cal.mv_rmse_before_mps,
            cal.mv_rmse_after_mps
        );
    }
}
