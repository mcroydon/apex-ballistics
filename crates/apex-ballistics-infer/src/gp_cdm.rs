//! Online Gaussian Process (RBF kernel) Non-Parametric `Cd(M)` Residual Learner.
//!
//! Learns a smooth drag-coefficient residual `Delta_Cd(M) ~ GP(0, k(M, M'))` on top of any
//! baseline drag model (G7, McDrag, or PINN surrogate) from sparse Doppler radar measurements
//! or field-inferred drag points — outputting both a corrected `PchipSpline` Custom Drag Model
//! AND calibrated posterior 1-sigma uncertainty `sigma_cd(M)` across the Mach envelope!

use apex_ballistics_aero::ProjectileModel;
use apex_ballistics_units::PchipSpline;

/// An observed empirical drag coefficient measurement `(mach, measured_cd0, sigma_cd)`.
#[derive(Debug, Clone, Copy)]
pub struct CdObservation {
    pub mach: f64,
    pub measured_cd0: f64,
    pub sigma_cd: f64,
}

/// Fitted Gaussian Process drag residual model with analytical posterior mean & uncertainty.
#[derive(Debug, Clone)]
pub struct GpDragResidual {
    pub length_scale_mach: f64,
    pub signal_sigma_cd: f64,
    train_mach: Vec<f64>,
    /// Posterior weights `alpha = (K + Sigma_n)^-1 * y_res`.
    alpha: Vec<f64>,
    /// Lower Cholesky factor `L` of `(K + Sigma_n)` for exact posterior variance `k** - ||L^-1 k*||^2`.
    chol_l: Vec<Vec<f64>>,
}

impl GpDragResidual {
    /// Fit a Gaussian Process residual `y_i = Cd_obs(M_i) - Cd_prior(M_i)` using Cholesky factorization.
    pub fn fit(
        prior_proj: &ProjectileModel,
        observations: &[CdObservation],
        length_scale_mach: f64,
        signal_sigma_cd: f64,
    ) -> Result<Self, &'static str> {
        let n = observations.len();
        if n == 0 {
            return Err("GP drag learner requires at least 1 observation");
        }
        let mut train_mach = Vec::with_capacity(n);
        let mut y_res = Vec::with_capacity(n);
        for obs in observations {
            train_mach.push(obs.mach);
            let prior_cd = prior_proj.aero_at(obs.mach).cd0;
            y_res.push(obs.measured_cd0 - prior_cd);
        }

        // Assemble Gram matrix K + diag(sigma_i^2 + jitter)
        let mut k_mat = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in 0..n {
                let mut val = rbf_kernel(
                    train_mach[i],
                    train_mach[j],
                    length_scale_mach,
                    signal_sigma_cd,
                );
                if i == j {
                    val += observations[i].sigma_cd.powi(2) + 1e-10;
                }
                k_mat[i][j] = val;
            }
        }

        let chol_l = cholesky(&k_mat).ok_or("GP kernel matrix not positive definite")?;
        let z = forward_subst(&chol_l, &y_res);
        let alpha = back_subst_t(&chol_l, &z);

        Ok(Self {
            length_scale_mach,
            signal_sigma_cd,
            train_mach,
            alpha,
            chol_l,
        })
    }

    /// Predict posterior `(delta_cd_mean, sigma_cd_posterior)` at Mach number `mach`.
    /// Notice: far outside measured Mach numbers, `delta_cd_mean -> 0` (gracefully reverts to physics prior!)
    /// and `sigma_cd_posterior -> signal_sigma_cd` (explicitly warning of extrapolation uncertainty!).
    pub fn predict_residual(&self, mach: f64) -> (f64, f64) {
        let n = self.train_mach.len();
        let mut k_star = vec![0.0_f64; n];
        let mut mean = 0.0_f64;
        for i in 0..n {
            let ki = rbf_kernel(
                mach,
                self.train_mach[i],
                self.length_scale_mach,
                self.signal_sigma_cd,
            );
            k_star[i] = ki;
            mean += ki * self.alpha[i];
        }
        let v = forward_subst(&self.chol_l, &k_star);
        let v_norm_sq: f64 = v.iter().map(|x| x * x).sum();
        let k_ss = self.signal_sigma_cd * self.signal_sigma_cd;
        let var = (k_ss - v_norm_sq).max(0.0);
        (mean, var.sqrt())
    }

    /// Materialize a smooth `PchipSpline` Custom Drag Model `Cd_prior(M) + delta_cd_mean(M)` across Mach `0.3..4.0`.
    pub fn to_corrected_cd_spline(&self, prior_proj: &ProjectileModel) -> PchipSpline {
        let mut pts = Vec::with_capacity(48);
        for i in 0..=45 {
            let m = 0.30 + (i as f64) * (3.70 / 45.0);
            let prior = prior_proj.aero_at(m).cd0;
            let (delta, _) = self.predict_residual(m);
            pts.push((m, (prior + delta).max(0.04)));
        }
        PchipSpline::from_pairs(&pts).expect("valid GP corrected CDM spline")
    }
}

#[inline]
fn rbf_kernel(m1: f64, m2: f64, l: f64, sigma_f: f64) -> f64 {
    let d = (m1 - m2) / l.max(1e-4);
    sigma_f * sigma_f * (-0.5 * d * d).exp()
}

fn cholesky(a: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let mut l = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if sum <= 0.0 {
                    return None;
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Some(l)
}

fn forward_subst(l: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut x = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i][j] * x[j];
        }
        x[i] = s / l[i][i];
    }
    x
}

fn back_subst_t(l: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= l[j][i] * x[j];
        }
        x[i] = s / l[i][i];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_ballistics_aero::presets::smk_175_308;

    #[test]
    fn gp_drag_learner_fits_transonic_bump_and_reports_uncertainty() {
        let prior = smk_175_308().projectile;
        // Inject a +0.025 transonic drag anomaly near M=1.05..1.35 and 0 elsewhere
        let obs = [
            (1.05, 0.025),
            (1.20, 0.028),
            (1.40, 0.015),
            (1.80, 0.002),
            (2.20, 0.000),
        ]
        .iter()
        .map(|&(m, bump)| CdObservation {
            mach: m,
            measured_cd0: prior.aero_at(m).cd0 + bump,
            sigma_cd: 0.003,
        })
        .collect::<Vec<_>>();

        let gp = GpDragResidual::fit(&prior, &obs, 0.25, 0.035).unwrap();
        let (d_near, sig_near) = gp.predict_residual(1.20);
        let (d_far, sig_far) = gp.predict_residual(3.50);

        assert!((d_near - 0.028).abs() < 0.005, "Expected GP fit ~0.028, got {d_near:.4}");
        assert!(sig_near < 0.004, "Expected tight uncertainty at measured Mach, got {sig_near:.4}");
        assert!(d_far.abs() < 0.002, "Expected reversion to prior far from data, got {d_far:.4}");
        assert!(sig_far > 0.030, "Expected high extrapolation uncertainty, got {sig_far:.4}");
    }
}
