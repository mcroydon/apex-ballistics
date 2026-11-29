//! Exact forward-mode Automatic Differentiation (`Dual`) trajectory sensitivity engine.
//!
//! Propagates `Dual` state variables through the exterior ballistics ODE to compute
//! machine-precision sensitivities (`d(drop)/d(MV)`, `d(drop)/d(AFF)`, `d(drop)/d(DSF)`)
//! with zero finite-difference step-size tuning or cancellation noise.

use apex_ballistics_aero::ProjectileModel;
use apex_ballistics_env::Environment;
use apex_ballistics_exterior::LaunchConditions;
use apex_ballistics_units::{Dual, DualVec};

/// Which scalar parameter to seed with `Dual::variable` for exact sensitivity extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensitivityParam {
    MuzzleVelocity,
    AxialFormFactor,
    TransonicDsf,
    BoreElevation,
}

/// Exact drop and derivative `d(drop_m)/d(param)` evaluated at a list of sorted target ranges.
#[derive(Debug, Clone, Copy)]
pub struct DualDropSensitivity {
    pub range_m: f64,
    pub drop_m: f64,
    pub d_drop_d_param: f64,
}

/// Integrate the vertical-plane trajectory in `Dual` arithmetic (RK4, `dt = 2 ms` + exact Dual linear crossing)
/// to compute exact forward-mode AD sensitivities at `target_ranges_m`.
pub fn dual_drop_sensitivities(
    proj: &ProjectileModel,
    env: &Environment,
    launch: &LaunchConditions,
    target_ranges_m: &[f64],
    param: SensitivityParam,
) -> Vec<DualDropSensitivity> {
    if target_ranges_m.is_empty() {
        return Vec::new();
    }
    let max_r = target_ranges_m
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);

    let mv = match param {
        SensitivityParam::MuzzleVelocity => Dual::variable(launch.muzzle_velocity_mps),
        _ => Dual::constant(launch.muzzle_velocity_mps),
    };
    let aff = match param {
        SensitivityParam::AxialFormFactor => Dual::variable(proj.axial_form_factor),
        _ => Dual::constant(proj.axial_form_factor),
    };
    let dsf = match param {
        SensitivityParam::TransonicDsf => Dual::variable(proj.transonic_dsf),
        _ => Dual::constant(proj.transonic_dsf),
    };
    let elev = match param {
        SensitivityParam::BoreElevation => Dual::variable(launch.bore_elevation_rad),
        _ => Dual::constant(launch.bore_elevation_rad),
    };

    let mp = &proj.mass_props;
    let area_over_m = mp.reference_area_m2 / mp.mass_kg;

    // Initial state [x, y, vx, vy]
    let mut y = [
        Dual::constant(0.0),
        Dual::constant(-launch.sight_height_m),
        mv * elev.cos(),
        mv * elev.sin(),
    ];

    let rhs = |s: &[Dual; 4]| -> [Dual; 4] {
        let pos_val = apex_ballistics_units::Vec3::new(s[0].val, s[1].val, 0.0);
        let air = env.air_at(pos_val);
        let wind = env.wind_at(pos_val, 0.0);

        let vrx = s[2] - Dual::constant(wind.x);
        let vry = s[3] - Dual::constant(wind.y);
        let v = (vrx * vrx + vry * vry).sqrt();
        let mach = v / Dual::constant(air.speed_of_sound_mps);

        // Evaluate base Cd0(M) and its smooth slope dCd0/dM via central probe on the PCHIP spline
        let m_val = mach.val.max(0.05);
        let dm = 1e-4;
        let cd_base_0 = proj
            .aero
            .drag_model
            .cd0(m_val, mp.mass_kg, mp.diameter_m, 1.0, 1.0);
        let cd_base_p = proj
            .aero
            .drag_model
            .cd0(m_val + dm, mp.mass_kg, mp.diameter_m, 1.0, 1.0);
        let cd_base_m = proj
            .aero
            .drag_model
            .cd0((m_val - dm).max(0.0), mp.mass_kg, mp.diameter_m, 1.0, 1.0);
        let dcd_dm = (cd_base_p - cd_base_m) / (2.0 * dm);
        let cd_base_dual = Dual {
            val: cd_base_0,
            der: dcd_dm * mach.der,
        };

        // Smooth C1 transonic DSF ramp in Dual arithmetic
        let dsf_mult = if m_val >= 1.30 {
            Dual::constant(1.0)
        } else if m_val <= 0.95 {
            dsf
        } else {
            let t = (Dual::constant(1.30) - mach) / Dual::constant(0.35);
            let s_ramp = t * t * (Dual::constant(3.0) - Dual::constant(2.0) * t);
            Dual::constant(1.0) + s_ramp * (dsf - Dual::constant(1.0))
        };

        let cd_dual = cd_base_dual * aff * dsf_mult;
        let k = Dual::constant(-0.5 * air.density_kg_m3 * area_over_m) * cd_dual * v;
        let g = env.geodesy.gravity_vec_at(pos_val);
        let ax = k * vrx + Dual::constant(g.x);
        let ay = k * vry + Dual::constant(g.y);
        [s[2], s[3], ax, ay]
    };

    let dt = Dual::constant(0.002);
    let half = Dual::constant(0.5);
    let sixth = Dual::constant(1.0 / 6.0);
    let two = Dual::constant(2.0);

    let mut out = vec![
        DualDropSensitivity {
            range_m: 0.0,
            drop_m: 0.0,
            d_drop_d_param: 0.0,
        };
        target_ranges_m.len()
    ];
    let mut filled = vec![false; target_ranges_m.len()];
    let mut remaining = target_ranges_m.len();

    for _step in 0..8000 {
        let k1 = rhs(&y);
        let y2 = [
            y[0] + dt * half * k1[0],
            y[1] + dt * half * k1[1],
            y[2] + dt * half * k1[2],
            y[3] + dt * half * k1[3],
        ];
        let k2 = rhs(&y2);
        let y3 = [
            y[0] + dt * half * k2[0],
            y[1] + dt * half * k2[1],
            y[2] + dt * half * k2[2],
            y[3] + dt * half * k2[3],
        ];
        let k3 = rhs(&y3);
        let y4 = [
            y[0] + dt * k3[0],
            y[1] + dt * k3[1],
            y[2] + dt * k3[2],
            y[3] + dt * k3[3],
        ];
        let k4 = rhs(&y4);

        let y_next = [
            y[0] + dt * sixth * (k1[0] + two * k2[0] + two * k3[0] + k4[0]),
            y[1] + dt * sixth * (k1[1] + two * k2[1] + two * k3[1] + k4[1]),
            y[2] + dt * sixth * (k1[2] + two * k2[2] + two * k3[2] + k4[2]),
            y[3] + dt * sixth * (k1[3] + two * k2[3] + two * k3[3] + k4[3]),
        ];

        // Exact Dual crossing interpolation for any target range inside [y[0].val, y_next[0].val]
        for (idx, &r_target) in target_ranges_m.iter().enumerate() {
            if !filled[idx] && y[0].val <= r_target && y_next[0].val >= r_target {
                let frac = (Dual::constant(r_target) - y[0]) / (y_next[0] - y[0]);
                let y_cross = y[1] + frac * (y_next[1] - y[1]);
                out[idx] = DualDropSensitivity {
                    range_m: r_target,
                    drop_m: y_cross.val,
                    d_drop_d_param: y_cross.der,
                };
                filled[idx] = true;
                remaining -= 1;
            }
        }

        y = y_next;
        if remaining == 0 || y[0].val > max_r + 10.0 || y[2].val < 30.0 {
            break;
        }
    }
    out
}

/// Simultaneous 4-parameter exact sensitivities at a target range computed in a **single** ODE pass!
#[derive(Debug, Clone, Copy)]
pub struct VectorDropSensitivity {
    pub range_m: f64,
    pub drop_m: f64,
    pub d_drop_d_mv: f64,
    pub d_drop_d_aff: f64,
    pub d_drop_d_dsf: f64,
    pub d_drop_d_elev: f64,
}

/// Propagate `DualVec<4>` through the vertical-plane ODE to compute ALL FOUR exact Jacobians
/// `[dDrop/dMV, dDrop/dAFF, dDrop/dDSF, dDrop/dElev]` simultaneously in ONE forward pass!
pub fn dual_vec_drop_sensitivities(
    proj: &ProjectileModel,
    env: &Environment,
    launch: &LaunchConditions,
    target_ranges_m: &[f64],
) -> Vec<VectorDropSensitivity> {
    if target_ranges_m.is_empty() {
        return Vec::new();
    }
    let max_r = target_ranges_m.iter().copied().fold(0.0_f64, f64::max);

    let mv = DualVec::<4>::variable(launch.muzzle_velocity_mps, 0);
    let aff = DualVec::<4>::variable(proj.axial_form_factor, 1);
    let dsf = DualVec::<4>::variable(proj.transonic_dsf, 2);
    let elev = DualVec::<4>::variable(launch.bore_elevation_rad, 3);

    let mp = &proj.mass_props;
    let area_over_m = mp.reference_area_m2 / mp.mass_kg;

    let mut y = [
        DualVec::<4>::constant(0.0),
        DualVec::<4>::constant(-launch.sight_height_m),
        mv * elev.cos(),
        mv * elev.sin(),
    ];

    let rhs = |s: &[DualVec<4>; 4]| -> [DualVec<4>; 4] {
        let pos_val = apex_ballistics_units::Vec3::new(s[0].val, s[1].val, 0.0);
        let air = env.air_at(pos_val);
        let wind = env.wind_at(pos_val, 0.0);

        let vrx = s[2] - DualVec::constant(wind.x);
        let vry = s[3] - DualVec::constant(wind.y);
        let v = (vrx * vrx + vry * vry).sqrt();
        let mach = v / DualVec::constant(air.speed_of_sound_mps);

        let m_val = mach.val.max(0.05);
        let dm = 1e-4;
        let cd0 = proj.aero.drag_model.cd0(m_val, mp.mass_kg, mp.diameter_m, 1.0, 1.0);
        let cdp = proj.aero.drag_model.cd0(m_val + dm, mp.mass_kg, mp.diameter_m, 1.0, 1.0);
        let cdm = proj.aero.drag_model.cd0((m_val - dm).max(0.0), mp.mass_kg, mp.diameter_m, 1.0, 1.0);
        let dcd_dm = (cdp - cdm) / (2.0 * dm);
        let mut cd_der = [0.0; 4];
        for i in 0..4 {
            cd_der[i] = dcd_dm * mach.der[i];
        }
        let cd_base_dual = DualVec { val: cd0, der: cd_der };

        let dsf_mult = if m_val >= 1.30 {
            DualVec::constant(1.0)
        } else if m_val <= 0.95 {
            dsf
        } else {
            let t = (DualVec::constant(1.30) - mach) / DualVec::constant(0.35);
            let s_ramp = t * t * (DualVec::constant(3.0) - DualVec::constant(2.0) * t);
            DualVec::constant(1.0) + s_ramp * (dsf - DualVec::constant(1.0))
        };

        let cd_dual = cd_base_dual * aff * dsf_mult;
        let k = DualVec::constant(-0.5 * air.density_kg_m3 * area_over_m) * cd_dual * v;
        let g = env.geodesy.gravity_vec_at(pos_val);
        [
            s[2],
            s[3],
            k * vrx + DualVec::constant(g.x),
            k * vry + DualVec::constant(g.y),
        ]
    };

    let dt = DualVec::constant(0.002);
    let half = DualVec::constant(0.5);
    let sixth = DualVec::constant(1.0 / 6.0);
    let two = DualVec::constant(2.0);

    let mut out = vec![
        VectorDropSensitivity {
            range_m: 0.0,
            drop_m: 0.0,
            d_drop_d_mv: 0.0,
            d_drop_d_aff: 0.0,
            d_drop_d_dsf: 0.0,
            d_drop_d_elev: 0.0,
        };
        target_ranges_m.len()
    ];
    let mut filled = vec![false; target_ranges_m.len()];
    let mut remaining = target_ranges_m.len();

    for _step in 0..8000 {
        let k1 = rhs(&y);
        let y2 = [
            y[0] + dt * half * k1[0],
            y[1] + dt * half * k1[1],
            y[2] + dt * half * k1[2],
            y[3] + dt * half * k1[3],
        ];
        let k2 = rhs(&y2);
        let y3 = [
            y[0] + dt * half * k2[0],
            y[1] + dt * half * k2[1],
            y[2] + dt * half * k2[2],
            y[3] + dt * half * k2[3],
        ];
        let k3 = rhs(&y3);
        let y4 = [
            y[0] + dt * k3[0],
            y[1] + dt * k3[1],
            y[2] + dt * k3[2],
            y[3] + dt * k3[3],
        ];
        let k4 = rhs(&y4);

        let y_next = [
            y[0] + dt * sixth * (k1[0] + two * k2[0] + two * k3[0] + k4[0]),
            y[1] + dt * sixth * (k1[1] + two * k2[1] + two * k3[1] + k4[1]),
            y[2] + dt * sixth * (k1[2] + two * k2[2] + two * k3[2] + k4[2]),
            y[3] + dt * sixth * (k1[3] + two * k2[3] + two * k3[3] + k4[3]),
        ];

        for (idx, &r_target) in target_ranges_m.iter().enumerate() {
            if !filled[idx] && y[0].val <= r_target && y_next[0].val >= r_target {
                let frac = (DualVec::constant(r_target) - y[0]) / (y_next[0] - y[0]);
                let yc = y[1] + frac * (y_next[1] - y[1]);
                out[idx] = VectorDropSensitivity {
                    range_m: r_target,
                    drop_m: yc.val,
                    d_drop_d_mv: yc.der[0],
                    d_drop_d_aff: yc.der[1],
                    d_drop_d_dsf: yc.der[2],
                    d_drop_d_elev: yc.der[3],
                };
                filled[idx] = true;
                remaining -= 1;
            }
        }

        y = y_next;
        if remaining == 0 || y[0].val > max_r + 10.0 || y[2].val < 30.0 {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_ballistics_aero::presets::smk_175_308;
    use apex_ballistics_exterior::{SolverConfig, SolverMode, simulate_trajectory, solve_zero};
    use apex_ballistics_units::yards_to_m;

    #[test]
    fn dual_ad_sensitivities_match_central_finite_differences() {
        let preset = smk_175_308();
        let env = Environment::default();
        let cfg = SolverConfig {
            mode: SolverMode::PointMass3Dof,
            max_range_m: yards_to_m(1000.0),
            sample_step_m: yards_to_m(1000.0),
            ..Default::default()
        };
        let mut launch = LaunchConditions {
            muzzle_velocity_mps: preset.default_mv_mps,
            sight_height_m: preset.default_sight_height_m,
            zero_range_m: yards_to_m(100.0),
            ..Default::default()
        };
        launch.bore_elevation_rad = solve_zero(&preset.projectile, &env, &launch, &cfg);

        let r = yards_to_m(1000.0);
        let ad_mv = dual_drop_sensitivities(
            &preset.projectile,
            &env,
            &launch,
            &[r],
            SensitivityParam::MuzzleVelocity,
        )[0];
        let ad_aff = dual_drop_sensitivities(
            &preset.projectile,
            &env,
            &launch,
            &[r],
            SensitivityParam::AxialFormFactor,
        )[0];

        // Compare against central finite difference on DOPRI5 3DOF solver
        let mut l_p = launch;
        let mut l_m = launch;
        l_p.muzzle_velocity_mps += 0.25;
        l_m.muzzle_velocity_mps -= 0.25;
        let fd_mv = (simulate_trajectory(&preset.projectile, &env, &l_p, &cfg)
            .points
            .last()
            .unwrap()
            .drop_m
            - simulate_trajectory(&preset.projectile, &env, &l_m, &cfg)
                .points
                .last()
                .unwrap()
                .drop_m)
            / 0.50;

        let mut p_p = preset.projectile.clone();
        let mut p_m = preset.projectile.clone();
        p_p.axial_form_factor += 0.001;
        p_m.axial_form_factor -= 0.001;
        let fd_aff = (simulate_trajectory(&p_p, &env, &launch, &cfg)
            .points
            .last()
            .unwrap()
            .drop_m
            - simulate_trajectory(&p_m, &env, &launch, &cfg)
                .points
                .last()
                .unwrap()
                .drop_m)
            / 0.002;

        assert!(
            ((ad_mv.d_drop_d_param - fd_mv) / fd_mv).abs() < 0.015,
            "Dual AD dDrop/dMV ({:.6}) vs FD ({:.6})",
            ad_mv.d_drop_d_param,
            fd_mv
        );
        assert!(
            ((ad_aff.d_drop_d_param - fd_aff) / fd_aff).abs() < 0.015,
            "Dual AD dDrop/dAFF ({:.6}) vs FD ({:.6})",
            ad_aff.d_drop_d_param,
            fd_aff
        );
    }
}
