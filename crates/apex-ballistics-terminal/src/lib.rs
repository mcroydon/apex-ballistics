//! Terminal ballistics models driven directly by exterior impact states `(v, alpha, spin, E)`:
//! 1. Hunting expansion velocity & kinetic energy thresholds
//! 2. Poncelet / Kneubuehl soft-tissue / 10% ordnance gelatin penetration & temporary cavitation
//! 3. Steel target impulse (gong swing), AR500 pitting check, and DeMarre / Recht-Ipson `V50` armor threshold

use apex_ballistics_units::{joules_to_ftlb, m_to_inches, mps_to_fps};
use core::f64::consts::PI;

/// Projectile terminal construction parameters.
#[derive(Debug, Clone, Copy)]
pub struct TerminalProjectileSpec {
    pub mass_kg: f64,
    pub diameter_m: f64,
    /// Minimum reliable expansion velocity (m/s; e.g., ~549 m/s = 1,800 fps for bonded/ELD-X, ~610 m/s = 2,000 fps monolithic).
    pub min_expansion_velocity_mps: f64,
    /// Expanded frontal diameter ratio (`d_expanded / d_bore`; e.g., `1.8` for hunting mushroom, `1.0` for non-expanding FMJ).
    pub expansion_ratio: f64,
    /// Retained mass fraction after expansion (`0.65`–`0.98`).
    pub retained_mass_fraction: f64,
}

/// Soft-tissue / 10% ballistic gelatin penetration & Kneubuehl cavitation report.
#[derive(Debug, Clone, Copy)]
pub struct GelatinReport {
    pub impact_velocity_mps: f64,
    pub impact_velocity_fps: f64,
    pub impact_energy_j: f64,
    pub impact_energy_ftlb: f64,
    pub reliable_expansion: bool,
    pub penetration_depth_m: f64,
    pub penetration_depth_in: f64,
    /// Peak energy transfer rate `max(dE/dx)` (J/cm).
    pub peak_energy_transfer_j_cm: f64,
    /// Kneubuehl temporary cavity volume estimate (`cm^3`; proportional to kinetic energy deposited).
    pub temporary_cavity_cm3: f64,
    /// Maximum temporary cavity diameter estimate (cm).
    pub max_temp_cavity_diameter_cm: f64,
}

/// Steel target safety, impulse, and armor perforation (`V50`) evaluation.
#[derive(Debug, Clone, Copy)]
pub struct SteelTargetReport {
    pub plate_thickness_mm: f64,
    pub plate_brinell_hardness: f64,
    pub impact_momentum_ns: f64,
    pub impact_energy_j: f64,
    /// Estimated `V50` perforation velocity threshold (m/s, DeMarre/Recht-Ipson empirical scaling).
    pub estimated_v50_mps: f64,
    /// True if impact velocity exceeds estimated `V50` (likely perforation).
    pub likely_perforates: bool,
    /// True if impact velocity risks cratering/pitting AR500 steel (`> ~885 m/s` / `2900 fps`).
    pub ar500_pitting_risk: bool,
}

/// Integrate Poncelet resistance `m dv/dx = -(a + b v^2)` in 10% ordnance gelatin (`rho = 1060 kg/m^3`)
/// with dynamic expansion and Kneubuehl cavitation energy-transfer scaling.
pub fn evaluate_gelatin_terminal(
    spec: &TerminalProjectileSpec,
    impact_velocity_mps: f64,
) -> GelatinReport {
    const RHO_GEL: f64 = 1060.0; // kg/m^3 (10% ballistic gelatin at 4 C)
    const A_STRENGTH_PA: f64 = 1.2e6; // tissue/gelatin cohesive shear resistance (~1.2 MPa)

    let reliable_expansion = impact_velocity_mps >= spec.min_expansion_velocity_mps;
    let eff_ratio = if reliable_expansion {
        let excess = ((impact_velocity_mps - spec.min_expansion_velocity_mps) / 150.0).clamp(0.0, 1.0);
        1.0 + (spec.expansion_ratio - 1.0) * (0.5 + 0.5 * excess)
    } else {
        1.0
    };

    let m_eff = spec.mass_kg * if reliable_expansion { spec.retained_mass_fraction } else { 1.0 };
    let d0 = spec.diameter_m;
    let d_exp = d0 * eff_ratio;
    let cd_gel = if reliable_expansion { 0.85 } else { 0.45 };

    // Integrate dx in 1 mm steps until velocity reaches 0
    let dx = 0.001_f64;
    let mut x = 0.0_f64;
    let mut v = impact_velocity_mps.max(0.0);
    let mut peak_de_dx_j_m = 0.0_f64;

    while v > 5.0 && x < 2.0 {
        // Progressive mushrooming over first 5 cm of penetration
        let exp_prog = (x / 0.05).clamp(0.0, 1.0);
        let d_cur = d0 + (d_exp - d0) * exp_prog;
        let area = 0.25 * PI * d_cur * d_cur;

        // Poncelet resistance force: F = A_strength * area + 0.5 * rho_gel * Cd * area * v^2
        let f_res = A_STRENGTH_PA * area + 0.5 * RHO_GEL * cd_gel * area * v * v;
        peak_de_dx_j_m = peak_de_dx_j_m.max(f_res);

        // Work-energy step: d(v^2)/dx = -2 * F / m
        let v2_next = (v * v - 2.0 * (f_res / m_eff) * dx).max(0.0);
        v = v2_next.sqrt();
        x += dx;
    }

    let e_j = 0.5 * spec.mass_kg * impact_velocity_mps * impact_velocity_mps;
    // Kneubuehl empirical proportionality: temporary cavity volume ≈ 0.32 cm^3 per Joule deposited in 10% gel
    let temp_cav_cm3 = 0.32 * e_j;
    let peak_j_cm = peak_de_dx_j_m / 100.0;
    // Peak temporary cavity cross-sectional area scales with local dE/dx
    let max_cav_area_cm2 = 0.32 * peak_j_cm;
    let max_cav_diam_cm = (4.0 * max_cav_area_cm2 / PI).sqrt();

    GelatinReport {
        impact_velocity_mps,
        impact_velocity_fps: mps_to_fps(impact_velocity_mps),
        impact_energy_j: e_j,
        impact_energy_ftlb: joules_to_ftlb(e_j),
        reliable_expansion,
        penetration_depth_m: x,
        penetration_depth_in: m_to_inches(x),
        peak_energy_transfer_j_cm: peak_j_cm,
        temporary_cavity_cm3: temp_cav_cm3,
        max_temp_cavity_diameter_cm: max_cav_diam_cm,
    }
}

/// Evaluate steel gong impulse, AR500 pitting risk, and empirical DeMarre `V50` armor threshold.
pub fn evaluate_steel_target(
    mass_kg: f64,
    diameter_m: f64,
    impact_velocity_mps: f64,
    plate_thickness_mm: f64,
    plate_brinell_hardness: f64,
) -> SteelTargetReport {
    let momentum = mass_kg * impact_velocity_mps;
    let energy = 0.5 * mass_kg * impact_velocity_mps * impact_velocity_mps;

    // Empirical DeMarre scaling for lead-core / jacketed small-arms projectile vs steel plate:
    // V50 scales with (thickness / d)^0.7 * sqrt(BHN / 300) * sqrt(d^3 / m)
    let t_m = plate_thickness_mm / 1000.0;
    let hardness_factor = (plate_brinell_hardness / 300.0).max(0.5).sqrt();
    let v50 = 1550.0
        * hardness_factor
        * (t_m / diameter_m).powf(0.70)
        * ((diameter_m.powi(3) * 7850.0) / mass_kg.max(1e-6)).powf(0.35);

    SteelTargetReport {
        plate_thickness_mm,
        plate_brinell_hardness,
        impact_momentum_ns: momentum,
        impact_energy_j: energy,
        estimated_v50_mps: v50,
        likely_perforates: impact_velocity_mps >= v50,
        ar500_pitting_risk: plate_brinell_hardness <= 520.0 && impact_velocity_mps > 885.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_ballistics_units::{fps_to_mps, grains_to_kg, inches_to_m};

    #[test]
    fn hunting_gelatin_penetration_is_physically_realistic() {
        let spec = TerminalProjectileSpec {
            mass_kg: grains_to_kg(175.0),
            diameter_m: inches_to_m(0.308),
            min_expansion_velocity_mps: fps_to_mps(1800.0),
            expansion_ratio: 1.85,
            retained_mass_fraction: 0.85,
        };
        let rep = evaluate_gelatin_terminal(&spec, fps_to_mps(2200.0));
        assert!(rep.reliable_expansion);
        // Expanded .308 hunting bullet at 2200 fps typically penetrates ~14–28 inches of 10% gel
        assert!(
            (12.0..=32.0).contains(&rep.penetration_depth_in),
            "Unexpected gel penetration: {:.1} in",
            rep.penetration_depth_in
        );
    }

    #[test]
    fn ar500_plate_stops_sub_2600fps_308_safely() {
        let rep = evaluate_steel_target(
            grains_to_kg(175.0),
            inches_to_m(0.308),
            fps_to_mps(2200.0),
            9.525, // 3/8 inch AR500
            500.0,
        );
        assert!(!rep.likely_perforates);
        assert!(!rep.ar500_pitting_risk);
    }
}
