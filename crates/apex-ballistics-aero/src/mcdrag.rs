//! First-principles McDrag component-buildup drag estimator modeled on
//! Robert L. McCoy, BRL Technical Report ARBRL-TR-02293 (*McDrag*) & *Modern Exterior Ballistics*.
//!
//! Decomposes total zero-yaw drag `Cd0(M, Re)` into physical aerodynamic components:
//! - Head / Ogive wave drag + Rayleigh-Pitot meplat stagnation drag (`cd_head`)
//! - Van Driest II compressible turbulent/laminar skin friction (`cd_skin_friction`, Reynolds-dependent)
//! - Conical boattail pressure/expansion drag (`cd_boattail`)
//! - Base vacuum drag from Mach-dependent base pressure ratio `Pb/Pinf` (`cd_base`)
//! - Rifling engraving / band drag (`cd_band`)

use crate::geometry::BulletGeometry;
use core::f64::consts::PI;

/// Decomposed physical drag components at a given `(Mach, Reynolds)` state.
#[derive(Debug, Clone, Copy)]
pub struct McDragBreakdown {
    pub mach: f64,
    pub reynolds_l: f64,
    pub cd_head: f64,
    pub cd_skin_friction: f64,
    pub cd_boattail: f64,
    pub cd_base: f64,
    pub cd_band: f64,
    pub cd_total: f64,
}

/// Integrate exact outer wetted surface area ratio `S_wet / S_ref` of a `BulletGeometry`.
pub fn wetted_area_ratio(geom: &BulletGeometry) -> f64 {
    const N: usize = 200;
    let dx = geom.length_m / (N as f64);
    let mut s_wet = 0.0;
    for i in 0..N {
        let x0 = i as f64 * dx;
        let x1 = x0 + dx;
        let r0 = geom.radius_at(x0);
        let r1 = geom.radius_at(x1);
        let ds = (dx * dx + (r1 - r0) * (r1 - r0)).sqrt();
        s_wet += PI * (r0 + r1) * ds;
    }
    let s_ref = 0.25 * PI * geom.diameter_m * geom.diameter_m;
    s_wet / s_ref.max(1e-12)
}

/// Van Driest II / Prandtl-Schlichting compressible skin-friction drag coefficient `Cd_SF(M, Re_L)`.
#[inline]
pub fn skin_friction_cd(mach: f64, reynolds_l: f64, s_wet_over_s_ref: f64) -> f64 {
    let re = reynolds_l.max(5.0e3);
    // Prandtl-Schlichting incompressible turbulent skin friction
    let log_re = re.log10().max(2.0);
    let cf_turb = 0.455 / log_re.powf(2.58);
    // Blasius laminar skin friction
    let cf_lam = 1.328 / re.sqrt();
    // Smooth transition (small-arms engraved bullets transition early around Re ~ 1e5-3e5)
    let f_turb = smooth_step((re.log10() - 4.7) / 0.8);
    let cf_inc = cf_lam * (1.0 - f_turb) + cf_turb * f_turb;

    // Van Driest compressibility attenuation factor
    let comp = (1.0 + 0.144 * mach * mach).powf(-0.58);
    cf_inc * comp * s_wet_over_s_ref
}

/// Dynamic Reynolds-number skin-friction adjustment `Delta_Cd_SF` relative to sea-level ICAO reference
/// (`rho_ref = 1.225 kg/m^3`, `a_ref = 340.3 m/s`, `mu_ref = 1.789e-5 Pa·s`).
///
/// Captures altitude/temperature boundary-layer drag changes beyond pure density scaling!
#[inline]
pub fn reynolds_skin_friction_delta(
    mach: f64,
    speed_mps: f64,
    length_m: f64,
    rho: f64,
    mu_pa_s: f64,
    s_wet_over_s_ref: f64,
) -> f64 {
    const RHO_REF: f64 = 1.2250;
    const A_REF: f64 = 340.29;
    const MU_REF: f64 = 1.7894e-5;
    let re_actual = (rho * speed_mps * length_m / mu_pa_s.max(1e-7)).max(5.0e3);
    let re_ref = (RHO_REF * (mach * A_REF).max(10.0) * length_m / MU_REF).max(5.0e3);
    skin_friction_cd(mach, re_actual, s_wet_over_s_ref)
        - skin_friction_cd(mach, re_ref, s_wet_over_s_ref)
}

/// Evaluate full ARBRL-TR-02293 McDrag physical component breakdown at `(mach, reynolds_l)`.
pub fn mcdrag_breakdown(geom: &BulletGeometry, mach: f64, reynolds_l: f64) -> McDragBreakdown {
    let m = mach.max(0.05);
    let d = geom.diameter_m;
    let ln_d = (geom.nose_length_m / d).max(0.5);
    let lbt_d = (geom.boattail_length_m / d).max(0.0);
    let db_d = (geom.base_diameter_m / d).clamp(0.4, 1.0);
    let dm_d = (geom.meplat_diameter_m / d).clamp(0.0, 0.8);
    let rt_r = geom.ogive_rt_r.clamp(0.0, 1.0);
    let s_wet_ratio = wetted_area_ratio(geom);

    // 1. Skin Friction Drag (Van Driest II)
    let cd_sf = skin_friction_cd(m, reynolds_l, s_wet_ratio);

    // 2. Head / Ogive Wave Drag + Meplat Stagnation Drag
    let cd_head = head_wave_and_meplat_cd(m, ln_d, dm_d, rt_r);

    // 3. Conical Boattail Drag
    let cd_bt = boattail_cd(m, lbt_d, db_d);

    // 4. Base Vacuum Drag (from McCoy base pressure ratio Pb/Pinf)
    let cd_base = base_drag_cd(m, lbt_d, db_d);

    // 5. Rifling Engraving / Driving-Band Minor Drag
    let cd_band = 0.004 * smooth_step((m - 0.85) / 0.25);

    let cd_total = (cd_head + cd_sf + cd_bt + cd_base + cd_band).max(0.05);
    McDragBreakdown {
        mach: m,
        reynolds_l,
        cd_head,
        cd_skin_friction: cd_sf,
        cd_boattail: cd_bt,
        cd_base,
        cd_band,
        cd_total,
    }
}

/// Convenience evaluator using standard sea-level ICAO Reynolds number for a given Mach.
pub fn mcdrag_breakdown_icao(geom: &BulletGeometry, mach: f64) -> McDragBreakdown {
    const RHO_SL: f64 = 1.2250;
    const A_SL: f64 = 340.29;
    const MU_SL: f64 = 1.7894e-5;
    let re_l = (RHO_SL * (mach.max(0.05) * A_SL) * geom.length_m / MU_SL).max(1.0e4);
    mcdrag_breakdown(geom, mach, re_l)
}

/// Kopal / Taylor-Maccoll semi-empirical ogive wave drag + Rayleigh-Pitot meplat stagnation drag.
fn head_wave_and_meplat_cd(m: f64, ln_d: f64, dm_d: f64, rt_r: f64) -> f64 {
    // Subsonic nose pressure drag is tiny (meplat stagnation only)
    let meplat_area_ratio = dm_d * dm_d;
    // Rayleigh-Pitot stagnation pressure coefficient rises across Mach 1
    let cp_stag = if m <= 1.0 {
        0.55 + 0.45 * m * m
    } else {
        // Compressible normal-shock stagnation pressure ratio (gamma=1.4)
        let g = 1.4;
        let term1 = ((g + 1.0) * m * m / 2.0).powf(g / (g - 1.0));
        let term2 = ((g + 1.0) / (2.0 * g * m * m - (g - 1.0))).powf(1.0 / (g - 1.0));
        let p02_pinf = term1 * term2;
        ((p02_pinf - 1.0) / (0.7 * m * m)).clamp(1.0, 1.84)
    };
    let cd_meplat = 0.72 * meplat_area_ratio * cp_stag;

    // Critical Mach number where sonic shock forms on ogive shoulder
    let m_crit = (0.91 - 0.10 / ln_d).clamp(0.75, 0.90);
    if m <= m_crit {
        return cd_meplat * 0.35;
    }

    // Supersonic ogive wave drag (McCoy ARBRL-TR-02293 correlation):
    // Scales as (1 / ln_d)^2 with secant-ogive advantage (~10-15% lower than tangent at high Mach)
    let secant_factor = 0.88 + 0.14 * rt_r;
    let m_eff = m.max(1.06);
    let beta = (m_eff * m_eff - 1.0).sqrt();
    let cd_wave_sup = secant_factor * (1.0 - meplat_area_ratio)
        * (0.42 / (ln_d * ln_d))
        * (1.0 + 0.30 / (beta + 0.45));

    // Smooth transonic wave-drag rise from m_crit to M=1.06
    let rise = smooth_step((m - m_crit) / (1.06 - m_crit));
    // Transonic shoulder-shock crest near M=1.03
    let trans_crest = 0.022 * (2.0 / ln_d).clamp(0.5, 1.5) * (-((m - 1.03) / 0.065).powi(2)).exp();

    cd_wave_sup * rise + trans_crest + cd_meplat * (0.30 + 0.70 * rise)
}

/// Conical boattail pressure drag (McCoy ARBRL-TR-02293).
fn boattail_cd(m: f64, lbt_d: f64, db_d: f64) -> f64 {
    if lbt_d <= 1e-4 || db_d >= 0.999 {
        return 0.0;
    }
    let tan_bt = (0.5 * (1.0 - db_d)) / lbt_d;
    let area_proj = 1.0 - db_d * db_d;

    let trans_peak = 0.045 * area_proj * (tan_bt.min(0.25) / 0.13)
        * (-((m - 1.01) / 0.09).powi(2)).exp();

    if m <= 0.88 {
        let sep = (tan_bt - 0.17).max(0.0);
        0.025 * area_proj * (0.2 + 3.0 * sep)
    } else {
        let m_eff = m.max(1.12);
        let beta = (m_eff * m_eff - 1.0).sqrt();
        let sup_blend = smooth_step((m - 0.88) / 0.22);
        let cd_bt_sup = (0.95 * tan_bt * area_proj) / (beta + 0.55)
            * (1.0 - 0.30 * lbt_d.min(1.0));
        let sep_pen = 0.22 * (tan_bt - 0.155).max(0.0) * area_proj;
        sup_blend * (cd_bt_sup + sep_pen) + trans_peak
    }
}

/// Base vacuum drag `Cd_B = (2 / (gamma * M^2)) * (1 - Pb/Pinf) * (db/d)^2`
/// using McCoy's ARBRL-TR-02293 base-pressure ratio correlation across subsonic, transonic, and supersonic flight.
fn base_drag_cd(m: f64, lbt_d: f64, db_d: f64) -> f64 {
    let base_area_ratio = db_d * db_d;
    // Boattail improves base pressure recovery (reduces base drag by ~10-15% for 6-8 deg BT)
    let bt_relief = if lbt_d > 0.1 {
        let tan_bt = (0.5 * (1.0 - db_d)) / lbt_d;
        (1.0 - 0.95 * tan_bt.min(0.15)).clamp(0.84, 1.0)
    } else {
        1.0
    };

    if m < 0.78 {
        // Subsonic base drag (~0.085-0.105 * (db/d)^2)
        let cd_b_unit = (0.088 + 0.022 * m * m) * bt_relief;
        return cd_b_unit * base_area_ratio;
    }

    // McCoy ARBRL-TR-02293 base pressure ratio Pb/Pinf:
    // Smoothly transitions from subsonic (~0.945 at M=0.78) to McCoy's exact supersonic law:
    //   Pb/Pinf = (1 + 0.09*M^2*(1 - exp(1 - M))) / (1 + 0.25*M^2)   for M >= 1.0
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

    let cd_b_unit = (2.0 / (1.4 * m * m)) * (1.0 - pb_pinf).max(0.0) * bt_relief;
    cd_b_unit * base_area_ratio
}

#[inline]
fn smooth_step(t: f64) -> f64 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drag_tables::g7_cd;
    use apex_ballistics_units::{grains_to_kg, inches_to_m};

    #[test]
    fn arbrl_mcdrag_matches_g7_standard_projectile_physically() {
        // BRL G7 standard projectile geometry (10-cal tangent ogive, 7.5° 0.6-cal boattail)
        let g7_geom = BulletGeometry {
            mass_kg: grains_to_kg(175.0),
            diameter_m: inches_to_m(0.308),
            length_m: inches_to_m(0.308 * 4.23),
            nose_length_m: inches_to_m(0.308 * 2.18),
            boattail_length_m: inches_to_m(0.308 * 0.60),
            base_diameter_m: inches_to_m(0.308 * 0.84),
            meplat_diameter_m: inches_to_m(0.308 * 0.14),
            ogive_rt_r: 0.75,
            construction: Default::default(),
        };
        for &m in &[0.6, 1.05, 1.5, 2.0, 2.5] {
            let b = mcdrag_breakdown_icao(&g7_geom, m);
            let ref_g7 = g7_cd(m);
            assert!(
                (b.cd_total - ref_g7).abs() < 0.06,
                "First-principles McDrag vs G7 at M={m}: total={:.4} (head={:.4}, sf={:.4}, bt={:.4}, base={:.4}) vs g7={:.4}",
                b.cd_total, b.cd_head, b.cd_skin_friction, b.cd_boattail, b.cd_base, ref_g7
            );
        }
    }

    #[test]
    fn high_altitude_lower_reynolds_increases_skin_friction_cd() {
        // At high altitude (lower density -> lower Re), skin friction coefficient Cf increases!
        let delta = reynolds_skin_friction_delta(2.0, 680.0, 0.032, 0.80, 1.65e-5, 14.0);
        assert!(delta > 0.0005 && delta < 0.02, "Unexpected Re delta Cd: {delta}");
    }
}
