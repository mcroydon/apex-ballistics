//! Graceful-scaling aerodynamic deck (`AeroDeck`) and McDrag / McCoy semi-empirical
//! 6DOF aerodynamic derivative synthesizer.
//!
//! Enables every projectile—from a minimal G1/G7 entry up to a full BRL/PRODAS 6DOF table—
//! to execute seamlessly across 3DOF, MPM/4DOF, and full Rigid-Body 6DOF solvers.

use crate::drag_tables::{DragModel, StandardDragFunction};
use crate::geometry::{BulletGeometry, MassProperties};
use crate::mcdrag::{mcdrag_breakdown_icao, reynolds_skin_friction_delta, wetted_area_ratio};
use apex_ballistics_units::{KG_M2_PER_LB_IN2, PchipSpline};

/// Indicates the fidelity and provenance of the aerodynamic data powering a trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FidelityTier {
    /// Tier 0: Only mass, caliber, and G1/G7 BC provided.
    Tier0Minimal,
    /// Tier 1: Dimensions + standard BC -> mass properties & 6DOF derivatives synthesized via McCoy/McDrag.
    Tier1GeometricSynthesized,
    /// Tier 2: Measured Doppler CDM (`Cd0(M)`) + geometry -> synthesized moment derivatives.
    Tier2CdmHybrid,
    /// Tier 3: Complete measured/CFD 6DOF aerodynamic derivative deck & mass properties.
    Tier3Full6DofDeck,
}

/// Complete aerodynamic force & moment derivatives evaluated at a given Mach number `M`.
#[derive(Debug, Clone, Copy)]
pub struct AeroCoefficients {
    /// Zero-yaw drag coefficient `Cd0(M)`.
    pub cd0: f64,
    /// Yaw-drag quadratic coefficient `Cd_delta2(M)` (`Cd = Cd0 + Cd_d2 * sin^2(alpha)`).
    pub cd_delta2: f64,
    /// Lift / normal force slope `CL_alpha(M)` (per radian).
    pub cl_alpha: f64,
    /// Linear overturning (static pitching) moment derivative `CM_alpha0(M)` (per radian; positive = destabilizing for spin-stabilized nose-ahead CP).
    pub cm_alpha0: f64,
    /// Cubic overturning moment nonlinearity `CM_alpha2(M)` (`CM_a = CM_a0 + CM_a2 * sin^2(alpha)`).
    pub cm_alpha2: f64,
    /// Pitch damping moment sum `CM_q(M) + CM_alpha_dot(M)` (negative = stabilizing damping).
    pub cm_q_plus_adot: f64,
    /// Spin (roll) damping moment derivative `Cl_p(M)` (negative = spin decay).
    pub cl_p: f64,
    /// Magnus force derivative `CN_p_alpha(M)` (usually small; ~ -0.4 to +0.2).
    pub cn_p_alpha: f64,
    /// Linear Magnus moment derivative `CM_p_alpha0(M)`.
    pub cm_p_alpha0: f64,
    /// Cubic Magnus moment nonlinearity `CM_p_alpha2(M)` (governs transonic limit-cycle yaw!).
    pub cm_p_alpha2: f64,
}

/// Mach-dependent 6DOF aerodynamic derivative tables stored as monotone PCHIP splines.
#[derive(Debug, Clone)]
pub struct AeroDeck {
    pub drag_model: DragModel,
    pub cd_delta2: PchipSpline,
    pub cl_alpha: PchipSpline,
    pub cm_alpha0: PchipSpline,
    pub cm_alpha2: PchipSpline,
    pub cm_q_plus_adot: PchipSpline,
    pub cl_p: PchipSpline,
    pub cn_p_alpha: PchipSpline,
    pub cm_p_alpha0: PchipSpline,
    pub cm_p_alpha2: PchipSpline,
}

/// Complete projectile model unifying mass properties, 6DOF aero deck, Reynolds scaling,
/// asymmetry parameters (for rolling 6DOF), and calibration factors.
#[derive(Debug, Clone)]
pub struct ProjectileModel {
    pub name: String,
    pub tier: FidelityTier,
    pub mass_props: MassProperties,
    /// Outer wetted surface area ratio `S_wet / S_ref` for Reynolds skin-friction altitude scaling.
    pub wetted_area_ratio: f64,
    pub aero: AeroDeck,
    /// Calibration multiplier on overall zero-yaw drag (Hornady 4DOF AFF; default `1.0`).
    pub axial_form_factor: f64,
    /// Calibration multiplier on transonic/subsonic drag below Mach 1.25 (AB DSF; default `1.0`).
    pub transonic_dsf: f64,
    /// Optional radial CG eccentricity `epsilon` (m) for rolling asymmetric 6DOF (typical match bullet: `0.0` nominal, `5e-6..2e-5 m` = `0.0002..0.0008"`).
    pub cg_offset_m: f64,
    /// Optional body-fixed aerodynamic trim moment asymmetry `CM0` (dimensionless; typical `0.0` nominal, `0.002..0.015` asymmetric).
    pub trim_moment_cm0: f64,
}

impl ProjectileModel {
    /// Evaluate all aerodynamic coefficients at Mach number `mach`.
    #[inline]
    pub fn aero_at(&self, mach: f64) -> AeroCoefficients {
        AeroCoefficients {
            cd0: self.aero.drag_model.cd0(
                mach,
                self.mass_props.mass_kg,
                self.mass_props.diameter_m,
                self.axial_form_factor,
                self.transonic_dsf,
            ),
            cd_delta2: self.aero.cd_delta2.eval(mach),
            cl_alpha: self.aero.cl_alpha.eval(mach),
            cm_alpha0: self.aero.cm_alpha0.eval(mach),
            cm_alpha2: self.aero.cm_alpha2.eval(mach),
            cm_q_plus_adot: self.aero.cm_q_plus_adot.eval(mach),
            cl_p: self.aero.cl_p.eval(mach),
            cn_p_alpha: self.aero.cn_p_alpha.eval(mach),
            cm_p_alpha0: self.aero.cm_p_alpha0.eval(mach),
            cm_p_alpha2: self.aero.cm_p_alpha2.eval(mach),
        }
    }

    /// Evaluate aerodynamic coefficients with live Reynolds-number skin-friction altitude correction.
    #[inline]
    pub fn aero_at_reynolds(
        &self,
        mach: f64,
        speed_mps: f64,
        rho: f64,
        mu_pa_s: f64,
    ) -> AeroCoefficients {
        let mut c = self.aero_at(mach);
        let d_sf = reynolds_skin_friction_delta(
            mach,
            speed_mps,
            self.mass_props.length_m,
            rho,
            mu_pa_s,
            self.wetted_area_ratio,
        );
        c.cd0 = (c.cd0 + d_sf).max(0.03);
        c
    }

    /// Tier 0 builder: Minimal inputs (mass, caliber, BC, standard drag function).
    /// Synthesizes typical VLD/spitzer geometry defaults if only BC is known.
    pub fn from_minimal_bc(
        name: impl Into<String>,
        mass_kg: f64,
        diameter_m: f64,
        bc_lb_in2: f64,
        function: StandardDragFunction,
    ) -> Self {
        // Estimate plausible bullet length from sectional density (typical ~4.0-5.2 calibers for rifle bullets)
        let sd = (mass_kg / (diameter_m * diameter_m)) / KG_M2_PER_LB_IN2;
        let l_over_d = (14.5 * sd + 0.5).clamp(2.5, 6.2);
        let length_m = l_over_d * diameter_m;
        let is_boattail = function == StandardDragFunction::G7;
        let geom = BulletGeometry {
            mass_kg,
            diameter_m,
            length_m,
            nose_length_m: (0.52 * length_m).min(length_m * 0.65),
            boattail_length_m: if is_boattail { 0.16 * length_m } else { 0.0 },
            base_diameter_m: if is_boattail {
                0.82 * diameter_m
            } else {
                diameter_m
            },
            meplat_diameter_m: 0.20 * diameter_m,
            ogive_rt_r: if is_boattail { 0.75 } else { 0.90 },
            construction: Default::default(),
        };
        let mut model = Self::synthesize_from_geometry(
            name,
            geom,
            Some(DragModel::StandardBc {
                function,
                bc_lb_in2,
            }),
        );
        model.tier = FidelityTier::Tier0Minimal;
        model
    }

    /// Tier 1 / Tier 2 builder: Compute exact mass/inertia from `BulletGeometry` and synthesize
    /// McCoy / McDrag semi-empirical 6DOF aerodynamic derivatives across Mach 0.3..4.0.
    ///
    /// If `drag_override` is `None`, generates a pure **McDrag** component-buildup `Cd0(M)` curve
    /// directly from geometry! If `Some(DragModel::CustomCd(_))`, marks `Tier2CdmHybrid`.
    pub fn synthesize_from_geometry(
        name: impl Into<String>,
        geom: BulletGeometry,
        drag_override: Option<DragModel>,
    ) -> Self {
        let mp = geom.compute_mass_properties();
        let l_d = geom.length_m / geom.diameter_m;
        let ln_d = geom.nose_length_m / geom.diameter_m;
        let lbt_d = geom.boattail_length_m / geom.diameter_m;
        let db_d = geom.base_diameter_m / geom.diameter_m;
        let xcg_d = mp.x_cg_from_nose_m / geom.diameter_m;
        let bt_deg = geom.boattail_angle_deg();

        let mach_grid: [f64; 17] = [
            0.30, 0.60, 0.80, 0.90, 0.95, 0.98, 1.02, 1.08, 1.15, 1.25, 1.40, 1.60, 1.85, 2.20,
            2.60, 3.20, 4.00,
        ];

        let mut cd0_pts = Vec::with_capacity(mach_grid.len());
        let mut cdd2_pts = Vec::with_capacity(mach_grid.len());
        let mut cla_pts = Vec::with_capacity(mach_grid.len());
        let mut cma0_pts = Vec::with_capacity(mach_grid.len());
        let mut cma2_pts = Vec::with_capacity(mach_grid.len());
        let mut cmq_pts = Vec::with_capacity(mach_grid.len());
        let mut clp_pts = Vec::with_capacity(mach_grid.len());
        let mut cnpa_pts = Vec::with_capacity(mach_grid.len());
        let mut cmpa0_pts = Vec::with_capacity(mach_grid.len());
        let mut cmpa2_pts = Vec::with_capacity(mach_grid.len());

        for &m in &mach_grid {
            // 1. First-principles ARBRL-TR-02293 McDrag Cd0 buildup
            let cd0 = mcdrag_breakdown_icao(&geom, m).cd_total;
            cd0_pts.push((m, cd0));

            // 2. Lift force slope CL_alpha (McCoy/slender-body + supersonic + transonic peak)
            // Slender-body baseline is 2.0 * (db/d)^2 + body/ogive supersonic contribution.
            let bt_loss = 1.0 - 0.55 * (1.0 - db_d * db_d);
            let cla_sub = 2.0 * bt_loss + 0.12 * (l_d - 3.5).max(0.0);
            let cla_sup = (2.10 + 0.22 * (l_d - 3.5).max(0.0) + 0.18 * (m - 1.2).clamp(0.0, 2.0))
                * (0.88 + 0.12 * db_d);
            let trans_bump = 0.25 * (-((m - 1.02) / 0.08).powi(2)).exp();
            let blend_sup = smooth_step((m - 0.88) / 0.24);
            let cla = (cla_sub * (1.0 - blend_sup) + cla_sup * blend_sup + trans_bump).max(1.2);
            cla_pts.push((m, cla));

            // 3. Yaw drag quadratic coefficient Cd_delta2 (~2.5 subsonic, peaks ~4.5-6.0 transonic, ~3.5-4.5 supersonic)
            let cdd2 = 2.6
                + 1.3 * blend_sup
                + 1.8 * (-((m - 1.02) / 0.12).powi(2)).exp()
                + 0.25 * (l_d - 4.0).max(0.0);
            cdd2_pts.push((m, cdd2));

            // 4. Static overturning moment CM_alpha0 = CL_alpha * (x_cg - x_cp) / d
            // Nose CP is ~0.46*L_n subsonic/supersonic; boattail shifts CP forward (destabilizing!)
            // Transonic shock movement shifts CP sharply forward by ~0.25-0.40 calibers near M=0.98!
            let xcp_nose = (0.47 - 0.03 * geom.ogive_rt_r) * ln_d;
            let xcp_bt_shift = -0.35 * lbt_d * (1.0 - db_d) * (1.0 + 0.04 * bt_deg);
            let xcp_sup_shift = 0.22 * blend_sup * (l_d / 4.2);
            let xcp_trans_forward = -0.32 * (-((m - 0.97) / 0.075).powi(2)).exp();
            let xcp_d = (xcp_nose + xcp_bt_shift + xcp_sup_shift + xcp_trans_forward).max(0.15 * l_d);
            let cma0 = (cla * (xcg_d - xcp_d)).max(0.8);
            cma0_pts.push((m, cma0));

            // Cubic overturning nonlinearity (mild hardening at larger alpha)
            let cma2 = 1.2 + 1.5 * (-((m - 0.98) / 0.10).powi(2)).exp();
            cma2_pts.push((m, cma2));

            // 5. Pitch damping moment sum CM_q + CM_alpha_dot (negative = damping)
            // BRL/McCoy small-arms values for ~4-caliber bullets: typically -5.5 to -8.5 supersonic,
            // dipping weaker in the transonic pocket near M=0.98.
            let cmq_base = -(0.28 * l_d * l_d + 0.70 * l_d);
            let cmq_trans_dip = 0.25 * cmq_base.abs() * (-((m - 0.98) / 0.09).powi(2)).exp();
            let cmq = (cmq_base + cmq_trans_dip).min(-2.5);
            cmq_pts.push((m, cmq));

            // 6. Spin damping derivative Cl_p (negative; skin friction torque on cylindrical surface)
            // Typical 7.62mm match bullet: Cl_p ≈ -0.011 to -0.018
            let clp = -(0.0032 * l_d) * (1.0 + 0.12 / (m + 0.5));
            clp_pts.push((m, clp));

            // 7. Magnus force derivative CN_p_alpha
            let cnpa = -0.25 - 0.15 * (-((m - 0.98) / 0.12).powi(2)).exp();
            cnpa_pts.push((m, cnpa));

            // 8. Magnus moment CM_p_alpha0 & cubic CM_p_alpha2 (BRL/McCoy convention):
            // Supersonic match bullets exhibit small slightly-positive/near-zero CM_p_alpha0 (~ +0.02 to +0.06),
            // giving healthy Sd ≈ 0.55–0.85. Near Mach 0.96, boattails swing CM_p_alpha0 sharply negative
            // (amplified by steep boattails > 8 deg), driving Sd down and triggering transonic yaw growth.
            let bt_steepness = (bt_deg - 7.5).max(0.0);
            let trans_spike = (0.18 + 0.05 * bt_steepness) * (-((m - 0.96) / 0.075).powi(2)).exp();
            let sup_base = 0.03 * blend_sup - 0.01 * (1.0 - blend_sup);
            let cmpa0 = (sup_base - trans_spike) * (0.85 + 0.15 * lbt_d.min(1.0));
            let cmpa2 = (0.45 + 0.12 * bt_steepness)
                * (0.4 + 0.6 * (-((m - 0.96) / 0.14).powi(2)).exp());
            cmpa0_pts.push((m, cmpa0));
            cmpa2_pts.push((m, cmpa2));
        }

        let (tier, drag_model) = match drag_override {
            Some(dm @ DragModel::CustomCd(_)) => (FidelityTier::Tier2CdmHybrid, dm),
            Some(dm) => (FidelityTier::Tier1GeometricSynthesized, dm),
            None => (
                FidelityTier::Tier1GeometricSynthesized,
                DragModel::CustomCd(PchipSpline::from_pairs(&cd0_pts).expect("valid McDrag table")),
            ),
        };

        Self {
            name: name.into(),
            tier,
            mass_props: mp,
            wetted_area_ratio: wetted_area_ratio(&geom),
            aero: AeroDeck {
                drag_model,
                cd_delta2: PchipSpline::from_pairs(&cdd2_pts).unwrap(),
                cl_alpha: PchipSpline::from_pairs(&cla_pts).unwrap(),
                cm_alpha0: PchipSpline::from_pairs(&cma0_pts).unwrap(),
                cm_alpha2: PchipSpline::from_pairs(&cma2_pts).unwrap(),
                cm_q_plus_adot: PchipSpline::from_pairs(&cmq_pts).unwrap(),
                cl_p: PchipSpline::from_pairs(&clp_pts).unwrap(),
                cn_p_alpha: PchipSpline::from_pairs(&cnpa_pts).unwrap(),
                cm_p_alpha0: PchipSpline::from_pairs(&cmpa0_pts).unwrap(),
                cm_p_alpha2: PchipSpline::from_pairs(&cmpa2_pts).unwrap(),
            },
            axial_form_factor: 1.0,
            transonic_dsf: 1.0,
            cg_offset_m: 0.0,
            trim_moment_cm0: 0.0,
        }
    }

    /// Estimate Miller gyroscopic stability factor `Sg` (classic fast reference formula) at given velocity/twist/air.
    pub fn miller_sg(&self, velocity_mps: f64, twist_inches: f64, rho_kg_m3: f64) -> f64 {
        let m_gr = apex_ballistics_units::kg_to_grains(self.mass_props.mass_kg);
        let d_in = apex_ballistics_units::m_to_inches(self.mass_props.diameter_m);
        let l_cal = self.mass_props.length_m / self.mass_props.diameter_m;
        let t_cal = twist_inches.abs() / d_in;
        if t_cal <= 1e-6 {
            return 0.0;
        }
        let sg_base = (30.0 * m_gr)
            / (t_cal * t_cal * d_in.powi(3) * l_cal * (1.0 + l_cal * l_cal));
        let v_fps = apex_ballistics_units::mps_to_fps(velocity_mps);
        let fv = (v_fps / 2800.0).powf(1.0 / 3.0);
        // Density correction relative to ICAO sea level (1.225 kg/m^3)
        let f_atm = 1.225 / rho_kg_m3.max(0.05);
        sg_base * fv * f_atm
    }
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
    fn mcdrag_recovers_g7_baseline() {
        // BRL G7 reference bullet geometry should closely match standard G7 Cd curve!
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
        let model = ProjectileModel::synthesize_from_geometry("G7 Synth", g7_geom, None);
        for &m in &[0.6, 1.05, 1.5, 2.0, 2.5] {
            let synth = model.aero_at(m).cd0;
            let std = g7_cd(m);
            assert!(
                (synth - std).abs() < 0.06,
                "McDrag G7 mismatch at M={m}: synth={synth:.4}, g7={std:.4}"
            );
        }
    }
}
