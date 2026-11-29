//! Weapon Employment Zone (WEZ) Quasi-Monte Carlo Hit-Probability & Error-Budget Engine.
//!
//! Uses a 6-dimensional Halton low-discrepancy sequence (prime bases 2, 3, 5, 7, 11, 13)
//! with Acklam's inverse normal CDF to converge ~5x–10x faster than pseudo-random Monte Carlo,
//! plus a clean variance-attribution error budget across wind, MV SD, ranging, rifle precision,
//! drag/BC uncertainty, and cant.

use apex_ballistics_aero::ProjectileModel;
use apex_ballistics_env::{Environment, WindField};
use apex_ballistics_exterior::{
    LaunchConditions, SolverConfig, simulate_trajectory, solve_firing_solution,
};
use apex_ballistics_units::{Vec3, moa_to_rad};

/// Target geometry evaluated at `target_range_m`.
#[derive(Debug, Clone, Copy)]
pub enum TargetShape {
    /// Circular steel gong of `diameter_m`.
    Circle { diameter_m: f64 },
    /// Rectangular / IPSC vital plate (`width_m` x `height_m`).
    Rectangle { width_m: f64, height_m: f64 },
}

impl TargetShape {
    #[inline]
    pub fn contains(&self, dy_m: f64, dz_m: f64) -> bool {
        match *self {
            Self::Circle { diameter_m } => {
                let r = 0.5 * diameter_m;
                dy_m * dy_m + dz_m * dz_m <= r * r
            }
            Self::Rectangle { width_m, height_m } => {
                dz_m.abs() <= 0.5 * width_m && dy_m.abs() <= 0.5 * height_m
            }
        }
    }
}

/// 1-sigma real-world field uncertainties propagated in the WEZ simulation.
#[derive(Debug, Clone, Copy)]
pub struct WezUncertainty {
    /// Crosswind estimation 1-sigma error (m/s). E.g. ~1.0 m/s (~2.2 mph) skilled wind reader.
    pub wind_speed_sigma_mps: f64,
    /// Muzzle velocity 1-sigma SD (m/s). E.g. ~3.0 m/s (~10 fps) match handload.
    pub mv_sigma_mps: f64,
    /// Rangefinder / ranging 1-sigma error (m). E.g. ~2.0 m LRF.
    pub range_sigma_m: f64,
    /// Mechanical rifle + ammo dispersion (1-sigma radial axis in MOA; ~0.25 MOA ≈ 0.75 MOA 5-shot group).
    pub rifle_precision_sigma_moa: f64,
    /// Aerodynamic drag / BC shot-to-shot 1-sigma fractional uncertainty (e.g., `0.015` = 1.5%).
    pub drag_sigma_frac: f64,
    /// Rifle cant 1-sigma error (deg).
    pub cant_sigma_deg: f64,
    /// Optional spatial correlation length `L_w` (m) for range-varying AR(1) turbulent wind gusts
    /// (`None` = uniform wind error along the entire trajectory; `Some(250.0)` = realistic 250 m gust cells).
    pub wind_correlation_length_m: Option<f64>,
    /// Optional probability `[0.0, 0.5]` of a canyon wind-polarity reversal (bimodal switching wind!).
    pub bimodal_wind_switch_prob: f64,
}

impl Default for WezUncertainty {
    fn default() -> Self {
        Self {
            wind_speed_sigma_mps: 1.0,
            mv_sigma_mps: 3.0,
            range_sigma_m: 2.0,
            rifle_precision_sigma_moa: 0.25,
            drag_sigma_frac: 0.012,
            cant_sigma_deg: 0.5,
            wind_correlation_length_m: None,
            bimodal_wind_switch_prob: 0.0,
        }
    }
}

/// WEZ simulation settings.
#[derive(Debug, Clone)]
pub struct WezConfig {
    pub target_range_m: f64,
    pub target: TargetShape,
    pub num_samples: usize,
    pub uncertainty: WezUncertainty,
}

/// Individual error-source contribution to total miss dispersion.
#[derive(Debug, Clone)]
pub struct ErrorContribution {
    pub source: &'static str,
    pub sigma_vertical_m: f64,
    pub sigma_horizontal_m: f64,
    pub total_variance_share_pct: f64,
}

/// Full WEZ hit probability and error-budget results.
#[derive(Debug, Clone)]
pub struct WezResult {
    pub target_range_m: f64,
    pub num_samples: usize,
    pub hits: usize,
    pub hit_probability: f64,
    pub sigma_vertical_m: f64,
    pub sigma_horizontal_m: f64,
    pub cep50_m: f64,
    pub error_budget: Vec<ErrorContribution>,
}

/// Run a Quasi-Monte Carlo WEZ simulation centered on the exact firing solution for `wez.target_range_m`.
pub fn run_wez_qmc(
    proj: &ProjectileModel,
    env: &Environment,
    launch: &LaunchConditions,
    solver_cfg: &SolverConfig,
    wez: &WezConfig,
) -> WezResult {
    // 1. Compute exact nominal aim solution (zeroed + dialed for target_range_m)
    let sol = solve_firing_solution(proj, env, launch, solver_cfg, wez.target_range_m);

    let mut base_launch = *launch;
    base_launch.bore_elevation_rad = sol.target_bore_elevation_rad;
    base_launch.bore_azimuth_rad = sol.target_bore_azimuth_rad;

    let mut fast_cfg = solver_cfg.clone();
    fast_cfg.sample_step_m = wez.target_range_m * 2.0; // only need exact target crossing
    fast_cfg.ode.rtol = 1e-6;
    fast_cfg.ode.atol = 1e-8;

    let u = wez.uncertainty;
    let n = wez.num_samples.max(16);
    let mut hits = 0usize;
    let mut dy_list = Vec::with_capacity(n);
    let mut dz_list = Vec::with_capacity(n);

    // 12-dim Halton primes (7 base + 4 AR(1) gust nodes + 1 bimodal switch uniform draw)
    const PRIMES: [u32; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];

    for i in 1..=n {
        let z0 = inv_norm_cdf(halton(i as u32, PRIMES[0]));
        let z1 = inv_norm_cdf(halton(i as u32, PRIMES[1]));
        let z2 = inv_norm_cdf(halton(i as u32, PRIMES[2]));
        let z3 = inv_norm_cdf(halton(i as u32, PRIMES[3]));
        let z4 = inv_norm_cdf(halton(i as u32, PRIMES[4]));
        let z5 = inv_norm_cdf(halton(i as u32, PRIMES[5]));
        let z6 = inv_norm_cdf(halton(i as u32, PRIMES[6]));
        let u_switch = halton(i as u32, PRIMES[11]);

        let mut p = proj.clone();
        p.axial_form_factor *= (1.0 + z5 * u.drag_sigma_frac).max(0.5);

        let mut l = base_launch;
        l.muzzle_velocity_mps += z1 * u.mv_sigma_mps;
        l.bore_elevation_rad += z3 * moa_to_rad(u.rifle_precision_sigma_moa);
        l.bore_azimuth_rad += z4 * moa_to_rad(u.rifle_precision_sigma_moa);
        l.cant_deg += z6 * u.cant_sigma_deg;

        let mut e = env.clone();
        let mut base_w = match &env.wind {
            WindField::Calm => Vec3::ZERO,
            WindField::Uniform(w) => *w,
            other => other.sample(Vec3::new(wez.target_range_m * 0.5, 0.0, 0.0), 0.0),
        };
        if u.bimodal_wind_switch_prob > 0.0 && u_switch < u.bimodal_wind_switch_prob {
            base_w.z = -base_w.z;
        }
        if let Some(corr_len) = u.wind_correlation_length_m {
            let draws = [
                z0,
                inv_norm_cdf(halton(i as u32, PRIMES[7])),
                inv_norm_cdf(halton(i as u32, PRIMES[8])),
                inv_norm_cdf(halton(i as u32, PRIMES[9])),
                inv_norm_cdf(halton(i as u32, PRIMES[10])),
            ];
            e.wind = WindField::from_correlated_ar1_draws(
                base_w,
                wez.target_range_m,
                u.wind_speed_sigma_mps,
                corr_len,
                &draws,
            );
        } else {
            let dw = Vec3::new(0.0, 0.0, z0 * u.wind_speed_sigma_mps);
            e.wind = WindField::Uniform(base_w + dw);
        }

        let actual_r = (wez.target_range_m + z2 * u.range_sigma_m).max(10.0);
        let mut c = fast_cfg.clone();
        c.max_range_m = actual_r;
        c.sample_step_m = actual_r;

        let traj = simulate_trajectory(&p, &e, &l, &c);
        if let Some(pt) = traj.points.last() {
            let dy = pt.drop_m;
            let dz = pt.drift_m;
            if wez.target.contains(dy, dz) {
                hits += 1;
            }
            dy_list.push(dy);
            dz_list.push(dz);
        }
    }

    let sigma_v = std_dev(&dy_list);
    let sigma_h = std_dev(&dz_list);
    // Approximate Circular Error Probable (50% radius)
    let cep50 = 0.5887 * (sigma_v + sigma_h);

    // Analytical 1-sigma finite-difference Error Budget (fast: 10 trajectories total!)
    let error_budget = compute_error_budget(proj, env, &base_launch, &fast_cfg, wez);

    WezResult {
        target_range_m: wez.target_range_m,
        num_samples: n,
        hits,
        hit_probability: (hits as f64) / (n as f64),
        sigma_vertical_m: sigma_v,
        sigma_horizontal_m: sigma_h,
        cep50_m: cep50,
        error_budget,
    }
}

fn compute_error_budget(
    proj: &ProjectileModel,
    env: &Environment,
    base_launch: &LaunchConditions,
    fast_cfg: &SolverConfig,
    wez: &WezConfig,
) -> Vec<ErrorContribution> {
    let u = wez.uncertainty;
    let eval = |p: &ProjectileModel, e: &Environment, l: &LaunchConditions, r: f64| -> (f64, f64) {
        let mut c = fast_cfg.clone();
        c.max_range_m = r;
        c.sample_step_m = r;
        let t = simulate_trajectory(p, e, l, &c);
        t.points
            .last()
            .map(|pt| (pt.drop_m, pt.drift_m))
            .unwrap_or((0.0, 0.0))
    };

    let (y0, z0) = eval(proj, env, base_launch, wez.target_range_m);

    // 1. Crosswind — use consistent Monte Carlo variance when correlated AR(1) or bimodal switching is active!
    let (sw_v, sw_h) = if u.wind_correlation_length_m.is_some() || u.bimodal_wind_switch_prob > 0.0 {
        let mut wy_s = Vec::with_capacity(64);
        let mut wz_s = Vec::with_capacity(64);
        let base_w = env
            .wind
            .sample(Vec3::new(wez.target_range_m * 0.5, 0.0, 0.0), 0.0);
        for k in 1..=64u32 {
            let mut e_w = env.clone();
            let mut bw = base_w;
            if u.bimodal_wind_switch_prob > 0.0 && halton(k, 37) < u.bimodal_wind_switch_prob {
                bw.z = -bw.z;
            }
            if let Some(corr_len) = u.wind_correlation_length_m {
                let draws = [
                    inv_norm_cdf(halton(k, 2)),
                    inv_norm_cdf(halton(k, 19)),
                    inv_norm_cdf(halton(k, 23)),
                    inv_norm_cdf(halton(k, 29)),
                    inv_norm_cdf(halton(k, 31)),
                ];
                e_w.wind = WindField::from_correlated_ar1_draws(
                    bw,
                    wez.target_range_m,
                    u.wind_speed_sigma_mps,
                    corr_len,
                    &draws,
                );
            } else {
                e_w.wind = WindField::Uniform(
                    bw + Vec3::new(0.0, 0.0, inv_norm_cdf(halton(k, 2)) * u.wind_speed_sigma_mps),
                );
            }
            let (yy, zz) = eval(proj, &e_w, base_launch, wez.target_range_m);
            wy_s.push(yy);
            wz_s.push(zz);
        }
        (std_dev(&wy_s), std_dev(&wz_s))
    } else {
        let mut e_w = env.clone();
        let w_mid = env
            .wind
            .sample(Vec3::new(wez.target_range_m * 0.5, 0.0, 0.0), 0.0);
        e_w.wind = WindField::Uniform(w_mid + Vec3::new(0.0, 0.0, u.wind_speed_sigma_mps));
        let (yw, zw) = eval(proj, &e_w, base_launch, wez.target_range_m);
        ((yw - y0).abs(), (zw - z0).abs())
    };

    // 2. Muzzle Velocity SD
    let mut l_mv = *base_launch;
    l_mv.muzzle_velocity_mps += u.mv_sigma_mps;
    let (ymv, zmv) = eval(proj, env, &l_mv, wez.target_range_m);

    // 3. Range Error
    let (yr, zr) = eval(proj, env, base_launch, wez.target_range_m + u.range_sigma_m);

    // 4. Rifle Mechanical Precision
    let rifle_m = wez.target_range_m * moa_to_rad(u.rifle_precision_sigma_moa);

    // 5. Drag / BC Variance
    let mut p_bc = proj.clone();
    p_bc.axial_form_factor *= 1.0 + u.drag_sigma_frac;
    let (ybc, zbc) = eval(&p_bc, env, base_launch, wez.target_range_m);

    // 6. Cant Error
    let mut l_cant = *base_launch;
    l_cant.cant_deg += u.cant_sigma_deg;
    let (yc, zc) = eval(proj, env, &l_cant, wez.target_range_m);

    let raw = [
        ("Crosswind Reading", sw_v, sw_h),
        ("Muzzle Velocity SD", (ymv - y0).abs(), (zmv - z0).abs()),
        ("Range Estimation", (yr - y0).abs(), (zr - z0).abs()),
        ("Rifle/Ammo Dispersion", rifle_m, rifle_m),
        ("BC / Drag Variance", (ybc - y0).abs(), (zbc - z0).abs()),
        ("Rifle Cant", (yc - y0).abs(), (zc - z0).abs()),
    ];

    let total_var: f64 = raw
        .iter()
        .map(|(_, sv, sh)| sv * sv + sh * sh)
        .sum::<f64>()
        .max(1e-12);

    let mut out: Vec<ErrorContribution> = raw
        .iter()
        .map(|&(name, sv, sh)| ErrorContribution {
            source: name,
            sigma_vertical_m: sv,
            sigma_horizontal_m: sh,
            total_variance_share_pct: 100.0 * (sv * sv + sh * sh) / total_var,
        })
        .collect();

    out.sort_by(|a, b| {
        b.total_variance_share_pct
            .total_cmp(&a.total_variance_share_pct)
    });
    out
}

fn std_dev(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let mean = xs.iter().sum::<f64>() / (xs.len() as f64);
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / ((xs.len() - 1) as f64);
    var.sqrt()
}

/// Halton radical-inverse low-discrepancy number in `(0, 1)`.
fn halton(mut index: u32, base: u32) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let b = base as f64;
    while index > 0 {
        f /= b;
        r += f * ((index % base) as f64);
        index /= base;
    }
    r.clamp(1e-9, 1.0 - 1e-9)
}

/// Peter Acklam's rational approximation for the standard normal inverse CDF `Phi^-1(p)`.
fn inv_norm_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_ballistics_aero::presets::smk_175_308;
    use apex_ballistics_exterior::SolverMode;
    use apex_ballistics_units::{inches_to_m, yards_to_m};

    #[test]
    fn wez_1000yd_wind_dominates_error_budget() {
        let preset = smk_175_308();
        let env = Environment::default();
        let launch = LaunchConditions {
            muzzle_velocity_mps: preset.default_mv_mps,
            twist_inches: preset.default_twist_in,
            sight_height_m: preset.default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            ..Default::default()
        };
        let cfg = SolverConfig {
            mode: SolverMode::ModifiedPointMass4Dof,
            ..Default::default()
        };
        let wez_cfg = WezConfig {
            target_range_m: yards_to_m(1000.0),
            target: TargetShape::Circle {
                diameter_m: inches_to_m(18.0),
            },
            num_samples: 128,
            uncertainty: WezUncertainty::default(),
        };
        let res = run_wez_qmc(&preset.projectile, &env, &launch, &cfg, &wez_cfg);
        assert!(res.hit_probability > 0.1 && res.hit_probability < 0.99);
        assert_eq!(
            res.error_budget[0].source, "Crosswind Reading",
            "At 1000 yds, crosswind reading should dominate error budget (got {:?})",
            res.error_budget[0]
        );
    }
}
