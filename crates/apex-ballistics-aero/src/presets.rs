//! Industry-standard & literature reference projectile presets for testing and benchmarking:
//! - `.308 Win 175gr Sierra MatchKing` (G7 BC = 0.243, MV = 2600 fps — JBM/Litz benchmark)
//! - `.308 Win 168gr Sierra MatchKing` (BRL-MR-3733 / McCoy Ch. 9 Tier 3 Full 6DOF Deck)
//! - `6.5 Creedmoor 140gr ELD-M` (G7 BC = 0.326, MV = 2710 fps — modern PRS/LR benchmark)
//! - `.338 Lapua Magnum 300gr Hybrid ELR` (G7 BC = 0.419, MV = 2750 fps — 2,000+ yd ELR)
//! - `7.62mm M80 Ball` (147gr NATO reference)

use crate::drag_tables::{DragModel, StandardDragFunction};
use crate::geometry::{BulletConstruction, BulletGeometry, MassProperties};
use crate::synthesizer::{AeroDeck, FidelityTier, ProjectileModel};
use apex_ballistics_units::{PchipSpline, fps_to_mps, grains_to_kg, inches_to_m};
use core::f64::consts::PI;

/// A reference cartridge + projectile configuration from literature/industry benchmarks.
#[derive(Debug, Clone)]
pub struct ReferenceProjectile {
    pub id: &'static str,
    pub label: &'static str,
    pub projectile: ProjectileModel,
    pub default_mv_mps: f64,
    pub default_twist_in: f64,
    pub default_sight_height_m: f64,
    pub notes: &'static str,
}

/// Return all built-in literature/industry reference projectiles.
pub fn all_presets() -> Vec<ReferenceProjectile> {
    vec![
        smk_175_308(),
        smk_168_brl_6dof(),
        eldm_140_65cm(),
        hybrid_300_338lm(),
        m80_147_nato(),
    ]
}

/// Look up a built-in preset by short identifier (case-insensitive).
pub fn find_preset(id: &str) -> Option<ReferenceProjectile> {
    let key = id.trim().to_ascii_lowercase();
    all_presets().into_iter().find(|p| p.id == key)
}

/// `.308 Win 175gr Sierra MatchKing` — JBM / Bryan Litz G7 BC = 0.243 benchmark.
pub fn smk_175_308() -> ReferenceProjectile {
    let geom = BulletGeometry {
        mass_kg: grains_to_kg(175.0),
        diameter_m: inches_to_m(0.308),
        length_m: inches_to_m(1.240),
        nose_length_m: inches_to_m(0.655),
        boattail_length_m: inches_to_m(0.185),
        base_diameter_m: inches_to_m(0.258),
        meplat_diameter_m: inches_to_m(0.068),
        ogive_rt_r: 0.85,
        construction: BulletConstruction::default(),
    };
    let projectile = ProjectileModel::synthesize_from_geometry(
        ".308 Win 175gr SMK",
        geom,
        Some(DragModel::StandardBc {
            function: StandardDragFunction::G7,
            bc_lb_in2: 0.243,
        }),
    );
    ReferenceProjectile {
        id: "308-175smk",
        label: ".308 Win 175gr Sierra MatchKing (G7=0.243)",
        projectile,
        default_mv_mps: fps_to_mps(2600.0),
        default_twist_in: 10.0,
        default_sight_height_m: inches_to_m(1.5),
        notes: "Standard JBM / Applied Ballistics 1,000-yd benchmark load (2600 fps, 1:10\" twist).",
    }
}

/// `.308 Win 168gr Sierra MatchKing` — **Tier 3 Full 6DOF Deck** modeled on
/// Robert L. McCoy, *Modern Exterior Ballistics* (Ch. 9) & BRL-MR-3733 spark-range measurements.
///
/// Famous for its steep 13° boattail that induces a strong transonic Magnus moment spike near Mach 0.96,
/// making it an iconic test case for 6DOF transonic dynamic stability (`Sd`) and limit-cycle yaw!
pub fn smk_168_brl_6dof() -> ReferenceProjectile {
    let mass_kg = grains_to_kg(168.0);
    let diameter_m = inches_to_m(0.308);
    let length_m = inches_to_m(1.215);
    let mass_props = MassProperties {
        mass_kg,
        diameter_m,
        length_m,
        reference_area_m2: 0.25 * PI * diameter_m * diameter_m,
        x_cg_from_nose_m: 0.0185, // ~60% of 30.86 mm length
        ix_kg_m2: 7.20e-8,        // 0.072 g·cm^2 (BRL-MR-3733)
        it_kg_m2: 5.85e-7,        // 0.585 g·cm^2 (BRL-MR-3733)
    };

    // Representative BRL-MR-3733 Mach-dependent 6DOF aerodynamic tables for 7.62mm 168gr MatchKing
    let cd0 = PchipSpline::from_pairs(&[
        (0.40, 0.148),
        (0.60, 0.149),
        (0.80, 0.156),
        (0.90, 0.195),
        (0.95, 0.275),
        (1.00, 0.425),
        (1.05, 0.448),
        (1.10, 0.442),
        (1.20, 0.425),
        (1.40, 0.391),
        (1.60, 0.362),
        (1.80, 0.339),
        (2.00, 0.321),
        (2.25, 0.304),
        (2.50, 0.289),
        (3.00, 0.262),
    ])
    .unwrap();

    let cd_delta2 = PchipSpline::from_pairs(&[
        (0.40, 2.8),
        (0.80, 3.1),
        (0.95, 4.8),
        (1.05, 5.4),
        (1.20, 4.5),
        (1.50, 4.0),
        (2.00, 3.8),
        (3.00, 3.7),
    ])
    .unwrap();

    let cl_alpha = PchipSpline::from_pairs(&[
        (0.40, 1.85),
        (0.80, 1.95),
        (0.95, 2.15),
        (1.02, 2.38),
        (1.15, 2.28),
        (1.40, 2.32),
        (1.80, 2.48),
        (2.20, 2.65),
        (2.60, 2.80),
        (3.00, 2.95),
    ])
    .unwrap();

    // Forward CP shift near M=0.96 spikes CM_alpha0
    let cm_alpha0 = PchipSpline::from_pairs(&[
        (0.40, 2.65),
        (0.80, 2.95),
        (0.92, 3.35),
        (0.97, 3.75),
        (1.05, 3.45),
        (1.20, 3.15),
        (1.50, 2.92),
        (2.00, 2.75),
        (2.50, 2.62),
        (3.00, 2.50),
    ])
    .unwrap();

    let cm_alpha2 = PchipSpline::from_pairs(&[
        (0.40, 1.5),
        (0.95, 3.2),
        (1.10, 2.1),
        (2.00, 1.4),
        (3.00, 1.2),
    ])
    .unwrap();

    // Pitch damping sum CM_q + CM_alpha_dot (BRL-MR-3733 scale; weakens near transonic M=0.95-1.02)
    let cm_q_plus_adot = PchipSpline::from_pairs(&[
        (0.40, -6.2),
        (0.80, -6.0),
        (0.95, -4.4),
        (1.02, -4.8),
        (1.20, -6.8),
        (1.60, -7.4),
        (2.00, -7.8),
        (3.00, -8.2),
    ])
    .unwrap();

    let cl_p = PchipSpline::from_pairs(&[
        (0.40, -0.0145),
        (0.90, -0.0138),
        (1.05, -0.0135),
        (1.50, -0.0128),
        (2.00, -0.0122),
        (3.00, -0.0115),
    ])
    .unwrap();

    let cn_p_alpha = PchipSpline::from_pairs(&[
        (0.40, -0.25),
        (0.95, -0.45),
        (1.20, -0.30),
        (2.00, -0.22),
        (3.00, -0.18),
    ])
    .unwrap();

    // Steep 13-deg boattail of the 168gr SMK: slightly positive/stable supersonic Magnus (+0.03),
    // swinging sharply negative (-0.40) near M=0.96 so T = CLa + (m*d^2/Ix)*CMpa < 0 -> transonic instability!
    let cm_p_alpha0 = PchipSpline::from_pairs(&[
        (0.40, -0.04),
        (0.80, -0.10),
        (0.92, -0.28),
        (0.97, -0.40),
        (1.05, -0.18),
        (1.25, -0.02),
        (1.60, 0.02),
        (2.00, 0.03),
        (3.00, 0.04),
    ])
    .unwrap();

    let cm_p_alpha2 = PchipSpline::from_pairs(&[
        (0.40, 0.6),
        (0.95, 1.8),
        (1.10, 1.0),
        (2.00, 0.5),
        (3.00, 0.4),
    ])
    .unwrap();

    let projectile = ProjectileModel {
        name: ".308 Win 168gr SMK (BRL-MR-3733 6DOF)".to_string(),
        tier: FidelityTier::Tier3Full6DofDeck,
        mass_props,
        wetted_area_ratio: 13.8,
        aero: AeroDeck {
            drag_model: DragModel::CustomCd(cd0),
            cd_delta2,
            cl_alpha,
            cm_alpha0,
            cm_alpha2,
            cm_q_plus_adot,
            cl_p,
            cn_p_alpha,
            cm_p_alpha0,
            cm_p_alpha2,
        },
        axial_form_factor: 1.0,
        transonic_dsf: 1.0,
        cg_offset_m: 0.0,
        trim_moment_cm0: 0.0,
    };

    ReferenceProjectile {
        id: "308-168smk-6dof",
        label: ".308 Win 168gr SMK (Tier 3 BRL-MR-3733 Full 6DOF Deck)",
        projectile,
        default_mv_mps: fps_to_mps(2600.0),
        default_twist_in: 12.0,
        default_sight_height_m: inches_to_m(1.5),
        notes: "McCoy Ch. 9 / BRL-MR-3733 reference 6DOF deck; exhibits classic transonic Magnus destabilization.",
    }
}

/// `6.5 Creedmoor 140gr ELD-M` — modern PRS / long-range benchmark (G7 BC = 0.326).
pub fn eldm_140_65cm() -> ReferenceProjectile {
    let geom = BulletGeometry {
        mass_kg: grains_to_kg(140.0),
        diameter_m: inches_to_m(0.264),
        length_m: inches_to_m(1.385),
        nose_length_m: inches_to_m(0.790),
        boattail_length_m: inches_to_m(0.210),
        base_diameter_m: inches_to_m(0.214),
        meplat_diameter_m: inches_to_m(0.032), // polymer tip
        ogive_rt_r: 0.65,
        construction: BulletConstruction::default(),
    };
    let projectile = ProjectileModel::synthesize_from_geometry(
        "6.5 Creedmoor 140gr ELD-M",
        geom,
        Some(DragModel::StandardBc {
            function: StandardDragFunction::G7,
            bc_lb_in2: 0.326,
        }),
    );
    ReferenceProjectile {
        id: "65cm-140eldm",
        label: "6.5 Creedmoor 140gr ELD-M (G7=0.326)",
        projectile,
        default_mv_mps: fps_to_mps(2710.0),
        default_twist_in: 8.0,
        default_sight_height_m: inches_to_m(1.8),
        notes: "Modern 6.5mm high-BC precision rifle benchmark (2710 fps, 1:8\" twist).",
    }
}

/// `.338 Lapua Magnum 300gr Hybrid ELR` — true Extreme Long Range (2,000+ yd) benchmark.
pub fn hybrid_300_338lm() -> ReferenceProjectile {
    let geom = BulletGeometry {
        mass_kg: grains_to_kg(300.0),
        diameter_m: inches_to_m(0.338),
        length_m: inches_to_m(1.815),
        nose_length_m: inches_to_m(1.030),
        boattail_length_m: inches_to_m(0.270),
        base_diameter_m: inches_to_m(0.274),
        meplat_diameter_m: inches_to_m(0.064),
        ogive_rt_r: 0.72,
        construction: BulletConstruction::default(),
    };
    let projectile = ProjectileModel::synthesize_from_geometry(
        ".338 LM 300gr Hybrid ELR",
        geom,
        Some(DragModel::StandardBc {
            function: StandardDragFunction::G7,
            bc_lb_in2: 0.419,
        }),
    );
    ReferenceProjectile {
        id: "338lm-300",
        label: ".338 Lapua Mag 300gr Hybrid ELR (G7=0.419)",
        projectile,
        default_mv_mps: fps_to_mps(2750.0),
        default_twist_in: 9.35,
        default_sight_height_m: inches_to_m(2.0),
        notes: "Extreme Long Range benchmark crossing transonic ~1,750 yds (2750 fps, 1:9.35\" twist).",
    }
}

/// `7.62mm NATO M80 Ball` (147gr) — McCoy / BRL military baseline.
pub fn m80_147_nato() -> ReferenceProjectile {
    let geom = BulletGeometry {
        mass_kg: grains_to_kg(147.0),
        diameter_m: inches_to_m(0.308),
        length_m: inches_to_m(1.140),
        nose_length_m: inches_to_m(0.610),
        boattail_length_m: inches_to_m(0.165),
        base_diameter_m: inches_to_m(0.258),
        meplat_diameter_m: inches_to_m(0.065),
        ogive_rt_r: 0.92,
        construction: BulletConstruction::default(),
    };
    let projectile = ProjectileModel::synthesize_from_geometry(
        "7.62mm NATO M80 (147gr)",
        geom,
        Some(DragModel::StandardBc {
            function: StandardDragFunction::G7,
            bc_lb_in2: 0.200,
        }),
    );
    ReferenceProjectile {
        id: "762-m80",
        label: "7.62mm NATO M80 147gr Ball (G7=0.200)",
        projectile,
        default_mv_mps: fps_to_mps(2750.0),
        default_twist_in: 12.0,
        default_sight_height_m: inches_to_m(1.5),
        notes: "Classic BRL/McCoy military ball reference projectile.",
    }
}
