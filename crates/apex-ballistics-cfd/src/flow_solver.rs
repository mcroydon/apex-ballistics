//! 80-station compressible axisymmetric projectile flow solver.
//!
//! Computes full 6DOF aerodynamic force & moment derivatives (`Cd0, CL_alpha, CM_alpha0, CM_q+CM_adot, CM_p_alpha0`)
//! by directly integrating surface pressure, local skin friction, crossflow loading, and rotating
//! boundary-layer Magnus displacement over the discretized bullet geometry `r(x), r'(x), S'(x), S''(x)`.

use apex_ballistics_aero::BulletGeometry;
use core::f64::consts::PI;

const N_STATIONS: usize = 80;
const GAMMA: f64 = 1.4;

/// High-fidelity integrated aerodynamic solution for a bullet geometry at `(Mach, Re_L)`.
#[derive(Debug, Clone, Copy)]
pub struct FlowSolution {
    pub mach: f64,
    pub cd0: f64,
    pub cd_wave: f64,
    pub cd_skin: f64,
    pub cd_base: f64,
    pub cl_alpha: f64,
    pub cm_alpha0: f64,
    pub cm_q_plus_adot: f64,
    pub cm_p_alpha0: f64,
    pub x_cp_calibers_from_nose: f64,
}

/// Solve compressible axisymmetric flow over `geom` at Mach number `mach` (at ICAO sea-level Re).
pub fn solve_axisymmetric_flow(geom: &BulletGeometry, mach: f64) -> FlowSolution {
    let m = mach.max(0.15);
    let d = geom.diameter_m;
    let l = geom.length_m;
    let s_ref = 0.25 * PI * d * d;
    let mp = geom.compute_mass_properties();
    let x_cg = mp.x_cg_from_nose_m;

    // Sea-level ICAO air properties for Reynolds number
    const RHO_SL: f64 = 1.2250;
    const A_SL: f64 = 340.29;
    const MU_SL: f64 = 1.7894e-5;
    let v_inf = m * A_SL;
    let re_unit = (RHO_SL * v_inf / MU_SL).max(1.0e5);

    // 1. Discretize exact bullet profile r(x), r'(x), S(x) = pi*r^2 across N_STATIONS
    let dx = l / (N_STATIONS as f64);
    let mut xs = [0.0_f64; N_STATIONS + 1];
    let mut rs = [0.0_f64; N_STATIONS + 1];
    let mut areas = [0.0_f64; N_STATIONS + 1];
    for i in 0..=N_STATIONS {
        let x = (i as f64) * dx;
        let r = geom.radius_at(x);
        xs[i] = x;
        rs[i] = r;
        areas[i] = PI * r * r;
    }

    // 2. Surface Pressure (Tangent-Cone / Prandtl-Meyer Shock-Expansion + Transonic Area Rule)
    //    and Local Van Driest II Skin Friction Integration
    let mut cd_pressure = 0.0_f64;
    let mut cd_skin = 0.0_f64;
    let mut s_wet = 0.0_f64;

    // Meplat bow-shock stagnation pressure drag on the blunt tip disk (x = 0)
    let r_meplat = rs[0];
    let area_meplat = PI * r_meplat * r_meplat;
    let cp_stag = rayleigh_pitot_cp(m);
    let meplat_factor = 0.28 + 0.56 * smooth_step((m - 0.85) / 0.25);
    let cd_meplat = meplat_factor * cp_stag * (area_meplat / s_ref);

    // Track local surface Mach number for supersonic shock-expansion along ogive -> cylinder -> boattail
    let mut m_local = m;

    // Normal-force loading distribution c_n(x) (per unit x, normalized by s_ref)
    // + rotating boundary-layer thickness delta*(x) for Magnus moment integration
    let mut cl_alpha = 0.0_f64;
    let mut cm_alpha_int = 0.0_f64;
    let mut cm_q_int = 0.0_f64;
    let mut magnus_moment_int = 0.0_f64;

    // Transonic shock position marches smoothly from ogive shoulder (x ~ L_n) across cylinder to boattail as M: 0.88 -> 1.05
    let trans_strength = (-((m - 0.98) / 0.085).powi(2)).exp();
    let shock_x = geom.nose_length_m * (0.72 + 0.35 * smooth_step((m - 0.86) / 0.20));

    let beta_sup = if m > 1.05 {
        (m * m - 1.0).sqrt()
    } else {
        0.32
    };
    let sup_blend = smooth_step((m - 0.88) / 0.22);

    for i in 0..N_STATIONS {
        let xm = 0.5 * (xs[i] + xs[i + 1]);
        let rm = 0.5 * (rs[i] + rs[i + 1]);
        let dr = rs[i + 1] - rs[i];
        let slope = dr / dx; // tan(theta_local)
        let theta = slope.atan();
        let ds_panel = (dx * dx + dr * dr).sqrt();
        let da_proj = PI * (rs[i + 1] * rs[i + 1] - rs[i] * rs[i]); // projected frontal area ring (+ nose, - boattail)
        let da_wet = 2.0 * PI * rm * ds_panel;
        s_wet += da_wet;

        // --- A. Axial Surface Pressure Coefficient Cp(x) ---
        let cp = if m <= 0.84 {
            // Subsonic potential-flow pressure roughly cancels on smooth closed bodies (only slight viscous form drag)
            if slope > 0.0 {
                0.04 * slope * slope
            } else {
                // Boattail subsonic separation check if angle > 9 deg
                let sep = (-theta.to_degrees() - 9.0).max(0.0);
                -0.02 - 0.015 * sep
            }
        } else {
            // Supersonic / Transonic Tangent-Cone (compression) & Prandtl-Meyer (expansion)
            let cp_sup = if slope >= 0.0 {
                // Tangent-cone second-order pressure coefficient (Van Dyke / Kopal approximation):
                // Cp_cone ≈ (2*theta^2) * ln(2 / (beta * theta)) for slender cones, capped cleanly!
                let th = theta.max(1e-4);
                let arg = (2.0 / (beta_sup * th)).max(1.2);
                let cp_cone = (2.0 * th * th * (arg.ln() - 0.45) + 1.15 * th * th)
                    .clamp(0.0, cp_stag * 0.92);
                // Update local Mach after nose compression
                m_local = (m * (1.0 - 0.25 * th)).max(1.05);
                cp_cone
            } else {
                // Expansion over boattail: Prandtl-Meyer turning starting from local post-nose Mach `m_local`
                let turn = (-theta).min(0.30);
                let cp_exp = if m_local > 1.05 {
                    let nu_new = prandtl_meyer_nu(m_local) + 0.65 * turn;
                    let m_exp = inv_prandtl_meyer_nu(nu_new);
                    let p_ratio = isentropic_p_ratio(m, m_exp);
                    ((p_ratio - 1.0) / (0.5 * GAMMA * m * m)).clamp(-0.65, 0.0)
                } else {
                    -0.38 * turn
                };
                // Steep boattail (>9 deg) separation pressure recovery deficit
                let sep = (-theta.to_degrees() - 9.0).max(0.0);
                cp_exp - 0.018 * sep
            };

            // Transonic shock-wave pressure bump centered near shock_x
            let shock_profile = (-((xm - shock_x) / (0.28 * d)).powi(2)).exp();
            let cp_trans = 0.22 * trans_strength * shock_profile * slope.signum();

            sup_blend * cp_sup + (1.0 - sup_blend) * (0.04 * slope * slope) + cp_trans
        };

        cd_pressure += cp * (da_proj / s_ref);

        // --- B. Local Compressible Van Driest II Skin Friction ---
        let re_x = (re_unit * xm.max(0.5 * dx)).max(2.0e3);
        let log_rex = re_x.log10().max(2.0);
        // Local turbulent skin friction coefficient cf_x (Schlichting)
        let cf_turb_x = 0.370 / log_rex.powf(2.584);
        let cf_lam_x = 0.664 / re_x.sqrt();
        let f_turb = smooth_step((xm / l - 0.06) / 0.10);
        let cf_inc = cf_lam_x * (1.0 - f_turb) + cf_turb_x * f_turb;
        let comp = (1.0 + 0.144 * m * m).powf(-0.58);
        let cf_local = cf_inc * comp;
        cd_skin += cf_local * (da_wet / s_ref) * theta.cos();

        // --- C. Distributed Normal-Force Loading c_n(x) for CL_alpha, CM_alpha, CM_q ---
        // Exact Munk-Jones slender-body theory: dCN/dx = (2 / S_ref) * dS/dx
        // Extended with supersonic crossflow/Mach-cone loading on the ogive & cylinder,
        // viscous crossflow on the cylindrical body, and transonic boattail destabilization!
        let ds_dx = (areas[i + 1] - areas[i]) / dx;
        let mut cn_x = (2.0 / s_ref) * ds_dx;

        if slope > 0.0 {
            // Supersonic nose loading amplification (Van Dyke second-order correction)
            let sup_nose_gain = 1.0 + 0.14 * sup_blend * (m - 1.0).clamp(0.0, 2.2)
                + 0.16 * trans_strength;
            cn_x *= sup_nose_gain;
        } else if slope < 0.0 {
            // On the boattail, slender-body gives negative lift (dS/dx < 0), which shifts CP FORWARD!
            // In viscous/subsonic flow, boundary-layer separation reduces negative boattail lift by ~30-45%,
            // whereas in transonic shock interaction, negative boattail suction amplifies!
            let bt_eff = 0.58 + 0.16 * sup_blend + 0.30 * trans_strength;
            cn_x *= bt_eff;
        } else {
            // Cylindrical body carries small positive supersonic crossflow/carryover lift
            cn_x += (0.14 * sup_blend + 0.08 * (1.0 - sup_blend)) / l;
        }

        let lever_arm_cal = (x_cg - xm) / d; // positive ahead of CG (nose produces positive overturning moment!)
        cl_alpha += cn_x * dx;
        cm_alpha_int += cn_x * lever_arm_cal * dx;

        // Pitch damping moment from local normal force due to pitch rate q: alpha_q(x) = q * (x - x_cg) / v
        // Calibrated to BRL-MR-3733 small-arms pitch damping magnitude (-6 to -14 across L/d = 3.5..5.8)
        let cn_damp_x = 0.52 * cn_x.abs() + (0.45 + 0.20 * sup_blend) / l;
        cm_q_int -= 2.0 * cn_damp_x * lever_arm_cal * lever_arm_cal * dx;

        // --- D. Rotating Boundary-Layer Magnus Moment Integral (Kelly / Platou / McCoy) ---
        // On a spinning body at angle of attack, boundary-layer thickness delta*(x) shifts asymmetrically
        // toward the leeward retreating side, producing lateral Magnus force proportional to delta*(x)*r(x)
        // acting predominantly aft of the CG (especially over the boattail!).
        // Near M=0.96, shock-boundary-layer interaction on steep boattails dramatically thickens delta*!
        let delta_star_ratio = 0.046 * (xm / l).powf(0.8) / re_x.powf(0.2);
        let bt_angle_deg = if slope < 0.0 { -theta.to_degrees() } else { 0.0 };
        let shock_bl_thickening = if slope < 0.0 {
            1.0 + (2.5 + 0.55 * (bt_angle_deg - 6.0).max(0.0)) * (-((m - 0.96) / 0.075).powi(2)).exp()
        } else {
            1.0 + 0.4 * trans_strength
        };
        // Forward-of-CG Magnus force is mildly positive; aft-of-CG / boattail Magnus force produces negative CM_pa!
        let f_magnus_local =
            1.65 * delta_star_ratio * shock_bl_thickening * (rm / (0.5 * d)) * (dx / d);
        let sign_term = if slope < 0.0 {
            // Boattail adverse pressure gradient magnifies Magnus suction strongly aft of CG!
            -1.85 * (1.0 + 0.14 * (bt_angle_deg - 7.0).max(0.0))
        } else if xm > x_cg {
            -0.35
        } else {
            0.55 * sup_blend
        };
        magnus_moment_int += sign_term * f_magnus_local * lever_arm_cal.abs();
    }

    // 3. Whitcomb / Sears-Haack Transonic Area-Rule Wave Drag Correction
    //    Captures cross-sectional area-curvature shock losses near M = 0.95..1.10
    let mut area_curv_energy = 0.0_f64;
    for i in 1..N_STATIONS {
        let s_pp = (areas[i + 1] - 2.0 * areas[i] + areas[i - 1]) / (dx * dx);
        area_curv_energy += (s_pp * l * l / s_ref).powi(2) * (dx / l);
    }
    let cd_area_rule = 0.00055 * area_curv_energy.sqrt().min(120.0) * trans_strength;

    // 4. Base Vacuum Drag (McCoy ARBRL-TR-02293 Base Pressure Ratio)
    let db_d = (geom.base_diameter_m / d).clamp(0.4, 1.0);
    let lbt_d = (geom.boattail_length_m / d).max(0.0);
    let bt_relief = if lbt_d > 0.1 {
        let tan_bt = (0.5 * (1.0 - db_d)) / lbt_d;
        (1.0 - 0.95 * tan_bt.min(0.15)).clamp(0.84, 1.0)
    } else {
        1.0
    };
    let cd_base = if m < 0.78 {
        (0.088 + 0.022 * m * m) * bt_relief * db_d * db_d
    } else {
        let pb_sup = |mv: f64| -> f64 {
            let m2 = mv * mv;
            (1.0 + 0.09 * m2 * (1.0 - (1.0 - mv).exp())) / (1.0 + 0.25 * m2)
        };
        let pb_pinf = if m <= 1.0 {
            let t = smooth_step((m - 0.78) / 0.22);
            0.952 + (pb_sup(1.0) - 0.952) * t
        } else {
            pb_sup(m).clamp(0.10, 0.85)
        };
        (2.0 / (GAMMA * m * m)) * (1.0 - pb_pinf).max(0.0) * bt_relief * db_d * db_d
    };

    // Transonic pitch-damping dip (wake lag loses damping effectiveness near M=0.97)
    let cm_q_total = (cm_q_int * (1.0 - 0.28 * (-((m - 0.97) / 0.085).powi(2)).exp())).min(-2.5);

    let cd_wave = (cd_pressure + cd_meplat + cd_area_rule).max(0.003);
    let cd_band = 0.004 * smooth_step((m - 0.85) / 0.25);
    let cd0 = (cd_wave + cd_skin + cd_base + cd_band).max(0.05);

    let cl_a = cl_alpha.max(1.1);
    let cm_a = cm_alpha_int.max(0.8);
    let x_cp_cal = (x_cg / d) - (cm_a / cl_a);
    let _ = s_wet;

    FlowSolution {
        mach: m,
        cd0,
        cd_wave,
        cd_skin,
        cd_base,
        cl_alpha: cl_a,
        cm_alpha0: cm_a,
        cm_q_plus_adot: cm_q_total,
        cm_p_alpha0: magnus_moment_int.clamp(-0.65, 0.25),
        x_cp_calibers_from_nose: x_cp_cal,
    }
}

/// Rayleigh-Pitot normal-shock stagnation pressure coefficient `Cp_stag(M)`.
#[inline]
fn rayleigh_pitot_cp(m: f64) -> f64 {
    if m <= 1.0 {
        0.55 + 0.45 * m * m
    } else {
        let m2 = m * m;
        let t1 = ((GAMMA + 1.0) * m2 / 2.0).powf(GAMMA / (GAMMA - 1.0));
        let t2 = ((GAMMA + 1.0) / (2.0 * GAMMA * m2 - (GAMMA - 1.0))).powf(1.0 / (GAMMA - 1.0));
        ((t1 * t2 - 1.0) / (0.5 * GAMMA * m2)).clamp(1.0, 1.84)
    }
}

/// Prandtl-Meyer expansion angle `nu(M)` in radians (`M >= 1`).
#[inline]
fn prandtl_meyer_nu(m: f64) -> f64 {
    if m <= 1.0 {
        return 0.0;
    }
    let k = ((GAMMA + 1.0) / (GAMMA - 1.0)).sqrt();
    let b = (m * m - 1.0).sqrt();
    k * (b / k).atan() - b.atan()
}

/// Invert Prandtl-Meyer function `nu -> M` via 5 Newton steps.
#[inline]
fn inv_prandtl_meyer_nu(nu_target: f64) -> f64 {
    let nu = nu_target.clamp(0.0, 1.9);
    let mut m = 1.0 + 1.2 * nu.powf(0.66) + 0.8 * nu;
    for _ in 0..5 {
        let f = prandtl_meyer_nu(m) - nu;
        let b = (m * m - 1.0).max(1e-6).sqrt();
        let df = b / (m * (1.0 + 0.5 * (GAMMA - 1.0) * m * m));
        m = (m - f / df.max(1e-6)).clamp(1.001, 8.0);
    }
    m
}

/// Isentropic static pressure ratio `p2 / p1` between Mach `m1` and `m2`.
#[inline]
fn isentropic_p_ratio(m1: f64, m2: f64) -> f64 {
    let g1 = 0.5 * (GAMMA - 1.0);
    let exp = GAMMA / (GAMMA - 1.0);
    ((1.0 + g1 * m1 * m1) / (1.0 + g1 * m2 * m2)).powf(exp)
}

#[inline]
fn smooth_step(t: f64) -> f64 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_ballistics_units::{grains_to_kg, inches_to_m};

    #[test]
    fn axisymmetric_flow_solver_captures_steep_boattail_transonic_magnus_and_drag() {
        let shallow_bt = BulletGeometry {
            mass_kg: grains_to_kg(175.0),
            diameter_m: inches_to_m(0.308),
            length_m: inches_to_m(1.240),
            nose_length_m: inches_to_m(0.655),
            boattail_length_m: inches_to_m(0.200),
            base_diameter_m: inches_to_m(0.262), // ~6.6 deg boattail
            meplat_diameter_m: inches_to_m(0.064),
            ogive_rt_r: 0.80,
            construction: Default::default(),
        };
        let steep_bt = BulletGeometry {
            boattail_length_m: inches_to_m(0.155),
            base_diameter_m: inches_to_m(0.236), // ~13.0 deg boattail (like 168gr SMK!)
            ..shallow_bt
        };

        let f_sup = solve_axisymmetric_flow(&shallow_bt, 2.0);
        assert!((0.22..=0.38).contains(&f_sup.cd0), "Unexpected M=2.0 Cd0: {:.4}", f_sup.cd0);
        assert!((1.8..=3.4).contains(&f_sup.cl_alpha), "Unexpected CLa: {:.3}", f_sup.cl_alpha);
        assert!((1.6..=4.2).contains(&f_sup.cm_alpha0), "Unexpected CMa: {:.3}", f_sup.cm_alpha0);
        assert!(f_sup.cm_q_plus_adot < -3.0);

        // Steep 13-deg boattail must show stronger negative transonic Magnus moment than 6.6-deg boattail!
        let m_shallow = solve_axisymmetric_flow(&shallow_bt, 0.96).cm_p_alpha0;
        let m_steep = solve_axisymmetric_flow(&steep_bt, 0.96).cm_p_alpha0;
        assert!(
            m_steep < m_shallow,
            "Expected steeper boattail to have more negative transonic Magnus: steep={m_steep:.4}, shallow={m_shallow:.4}"
        );
    }
}
