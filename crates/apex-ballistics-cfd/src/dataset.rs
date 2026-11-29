//! Multi-fidelity aerodynamic training corpus generator spanning the full precision rifle & ELR
//! bullet geometry space via 6D Halton low-discrepancy sampling + authoritative BRL ground-truth anchors.

use crate::flow_solver::solve_axisymmetric_flow;
use apex_ballistics_aero::presets::smk_168_brl_6dof;
use apex_ballistics_aero::{
    AeroResidualNet, BulletConstruction, BulletGeometry, ProjectileModel, g1_cd, g7_cd,
};
use apex_ballistics_units::{grains_to_kg, inches_to_m};

/// One training/validation sample storing normalized PINN input features `[9]` and target residuals `[5]`
/// relative to our ARBRL McDrag/McCoy physics baseline (`target = truth - baseline`).
#[derive(Debug, Clone, Copy)]
pub struct AeroSample {
    pub features: [f64; 9],
    pub residual_target: [f64; 5],
    /// Per-output supervision mask (`1.0` = active supervision, `0.0` = unmeasured/ignored).
    /// Enables multi-fidelity training where axisymmetric RANS supervises `Cd0` (`[1,0,0,0,0]`)
    /// without contaminating pitching/damping/Magnus derivatives.
    pub output_mask: [f64; 5],
    pub weight: f64,
    /// True if this sample is an authoritative BRL/spark-range literature anchor (higher supervision weight).
    pub is_brl_anchor: bool,
    /// True if this sample originates from external compressible Navier-Stokes RANS CFD (SU2).
    pub is_rans_anchor: bool,
}

/// One external compressible Navier-Stokes RANS drag data point parsed from CSV.
#[derive(Debug, Clone)]
pub struct RansRecord {
    pub geom_name: String,
    pub mach: f64,
    pub cd: f64,
    pub l_d: f64,
    pub ln_d: f64,
    pub lbt_d: f64,
    pub db_d: f64,
    pub dm_d: f64,
    pub rt_r: f64,
}

/// Stratified train / held-out-geometry validation split.
#[derive(Debug, Clone)]
pub struct CorpusSplit {
    pub train: Vec<AeroSample>,
    pub val: Vec<AeroSample>,
    /// Strictly held-out unseen-geometry compressible Navier-Stokes RANS validation samples.
    pub rans_val: Vec<AeroSample>,
    pub num_geometries: usize,
}

/// 22-point Mach grid concentrated around the nonlinear transonic regime (`M = 0.85..1.20`).
const MACH_SAMPLES: [f64; 22] = [
    0.45, 0.65, 0.80, 0.86, 0.90, 0.93, 0.95, 0.97, 0.99, 1.01, 1.04, 1.08, 1.13, 1.20, 1.32,
    1.48, 1.70, 1.95, 2.25, 2.60, 3.05, 3.60,
];

/// Generate a complete space-filling axisymmetric flow corpus (`num_geometries * 22` samples)
/// plus authoritative BRL G1, BRL G7, and BRL-MR-3733 168gr SMK spark-range anchors,
/// holding out 20% of geometries completely unseen for honest generalization validation!
pub fn generate_corpus(num_geometries: usize) -> CorpusSplit {
    let mut train = Vec::with_capacity(num_geometries * MACH_SAMPLES.len());
    let mut val = Vec::with_capacity((num_geometries / 4) * MACH_SAMPLES.len());

    // 1. Space-filling 6D Halton bullet geometries across the entire small-arms/ELR design space
    for g_idx in 1..=num_geometries {
        let u0 = halton(g_idx as u32, 2); // L/d in [3.0, 5.8]
        let u1 = halton(g_idx as u32, 3); // Ln/L in [0.44, 0.62]
        let u2 = halton(g_idx as u32, 5); // Lbt/d in [0.0, 0.95] (15% flat-base)
        let u3 = halton(g_idx as u32, 7); // db/d in [0.74, 0.92] when boattail
        let u4 = halton(g_idx as u32, 11); // dm/d in [0.06, 0.28]
        let u5 = halton(g_idx as u32, 13); // ogive Rt/R in [0.40, 1.00]

        let d = inches_to_m(0.308);
        let l_d = 3.0 + 2.8 * u0;
        let ln_d = (0.44 + 0.18 * u1) * l_d;
        let is_flat_base = u2 < 0.14;
        let lbt_d = if is_flat_base {
            0.0
        } else {
            (0.25 + 0.70 * ((u2 - 0.14) / 0.86)).min(l_d - ln_d - 0.4)
        };
        let db_d = if is_flat_base || lbt_d < 0.05 {
            1.0
        } else {
            0.74 + 0.18 * u3
        };
        let dm_d = 0.06 + 0.22 * u4;
        let rt_r = 0.40 + 0.60 * u5;

        let geom = BulletGeometry {
            mass_kg: grains_to_kg(140.0 + 140.0 * u0),
            diameter_m: d,
            length_m: l_d * d,
            nose_length_m: ln_d * d,
            boattail_length_m: lbt_d * d,
            base_diameter_m: db_d * d,
            meplat_diameter_m: dm_d * d,
            ogive_rt_r: rt_r,
            construction: BulletConstruction::default(),
        };

        let baseline = ProjectileModel::synthesize_from_geometry("Base", geom, None);
        // Hash-based split (coprime to all Halton prime bases 2,3,5,7,11,13!) so 20% unseen geometries
        // span the exact same 6D space without biasing any Halton prime coordinate (e.g. flat-base u2)!
        let is_val = ((g_idx as u64).wrapping_mul(2_654_435_761) >> 24) % 5 == 0;

        for &m in &MACH_SAMPLES {
            let flow = solve_axisymmetric_flow(&geom, m);
            let b = baseline.aero_at(m);
            let sample = AeroSample {
                features: AeroResidualNet::featurize(&geom, m),
                residual_target: [
                    flow.cd0 - b.cd0,
                    flow.cl_alpha - b.cl_alpha,
                    flow.cm_alpha0 - b.cm_alpha0,
                    flow.cm_q_plus_adot - b.cm_q_plus_adot,
                    flow.cm_p_alpha0 - b.cm_p_alpha0,
                ],
                output_mask: [1.0; 5],
                weight: 1.0,
                is_brl_anchor: false,
                is_rans_anchor: false,
            };
            if is_val {
                val.push(sample);
            } else {
                train.push(sample);
            }
        }
    }

    // 2. Authoritative BRL Ground-Truth Anchors (weighted 4x so the PINN locks tightly onto real spark-range physics!)
    // Anchor A: BRL Standard G7 Projectile (10-cal tangent ogive, 7.5° 0.6-cal boattail)
    let g7_geom = BulletGeometry {
        mass_kg: grains_to_kg(175.0),
        diameter_m: inches_to_m(0.308),
        length_m: inches_to_m(0.308 * 4.23),
        nose_length_m: inches_to_m(0.308 * 2.18),
        boattail_length_m: inches_to_m(0.308 * 0.60),
        base_diameter_m: inches_to_m(0.308 * 0.84),
        meplat_diameter_m: inches_to_m(0.308 * 0.14),
        ogive_rt_r: 0.75,
        construction: BulletConstruction::default(),
    };
    let g7_base = ProjectileModel::synthesize_from_geometry("G7 Base", g7_geom, None);
    for &m in &MACH_SAMPLES {
        let flow = solve_axisymmetric_flow(&g7_geom, m);
        let b = g7_base.aero_at(m);
        train.push(AeroSample {
            features: AeroResidualNet::featurize(&g7_geom, m),
            residual_target: [
                g7_cd(m) - b.cd0, // exact BRL G7 drag anchor!
                flow.cl_alpha - b.cl_alpha,
                flow.cm_alpha0 - b.cm_alpha0,
                flow.cm_q_plus_adot - b.cm_q_plus_adot,
                flow.cm_p_alpha0 - b.cm_p_alpha0,
            ],
            output_mask: [1.0; 5],
            weight: 4.5,
            is_brl_anchor: true,
            is_rans_anchor: false,
        });
    }

    // Anchor B: BRL Standard G1 Flat-Base Spitzer Projectile (2-cal ogive, flat base)
    let g1_geom = BulletGeometry {
        mass_kg: grains_to_kg(150.0),
        diameter_m: inches_to_m(0.308),
        length_m: inches_to_m(0.308 * 3.28),
        nose_length_m: inches_to_m(0.308 * 1.32),
        boattail_length_m: 0.0,
        base_diameter_m: inches_to_m(0.308),
        meplat_diameter_m: inches_to_m(0.308 * 0.24),
        ogive_rt_r: 0.95,
        construction: BulletConstruction::default(),
    };
    let g1_base = ProjectileModel::synthesize_from_geometry("G1 Base", g1_geom, None);
    for &m in &MACH_SAMPLES {
        let flow = solve_axisymmetric_flow(&g1_geom, m);
        let b = g1_base.aero_at(m);
        train.push(AeroSample {
            features: AeroResidualNet::featurize(&g1_geom, m),
            residual_target: [
                g1_cd(m) - b.cd0, // exact BRL G1 drag anchor!
                flow.cl_alpha - b.cl_alpha,
                flow.cm_alpha0 - b.cm_alpha0,
                flow.cm_q_plus_adot - b.cm_q_plus_adot,
                flow.cm_p_alpha0 - b.cm_p_alpha0,
            ],
            output_mask: [1.0; 5],
            weight: 3.5,
            is_brl_anchor: true,
            is_rans_anchor: false,
        });
    }

    // Anchor C: BRL-MR-3733 7.62mm 168gr Sierra MatchKing Full 6DOF Spark-Range Deck
    let smk168_geom = BulletGeometry {
        mass_kg: grains_to_kg(168.0),
        diameter_m: inches_to_m(0.308),
        length_m: inches_to_m(1.215),
        nose_length_m: inches_to_m(0.650),
        boattail_length_m: inches_to_m(0.180),
        base_diameter_m: inches_to_m(0.246),
        meplat_diameter_m: inches_to_m(0.068),
        ogive_rt_r: 0.85,
        construction: BulletConstruction::default(),
    };
    let smk168_base = ProjectileModel::synthesize_from_geometry("168 Base", smk168_geom, None);
    let smk168_brl = smk_168_brl_6dof().projectile;
    for &m in &MACH_SAMPLES {
        let brl = smk168_brl.aero_at(m);
        let b = smk168_base.aero_at(m);
        train.push(AeroSample {
            features: AeroResidualNet::featurize(&smk168_geom, m),
            residual_target: [
                brl.cd0 - b.cd0,
                brl.cl_alpha - b.cl_alpha,
                brl.cm_alpha0 - b.cm_alpha0,
                brl.cm_q_plus_adot - b.cm_q_plus_adot,
                brl.cm_p_alpha0 - b.cm_p_alpha0,
            ],
            output_mask: [1.0; 5],
            weight: 4.0,
            is_brl_anchor: true,
            is_rans_anchor: false,
        });
    }

    CorpusSplit {
        train,
        val,
        rans_val: Vec::new(),
        num_geometries,
    }
}

/// Load external SU2 compressible RANS dataset CSV (`paper/data/rans_dataset.csv`).
pub fn load_rans_csv(path: &str) -> Result<Vec<RansRecord>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("Failed reading {path}: {e}"))?;
    let mut lines = text.lines();
    let header = lines.next().ok_or("Empty RANS CSV")?;
    let cols: Vec<&str> = header.split(',').map(|s| s.trim()).collect();
    let find_col = |name: &str| -> Result<usize, String> {
        cols.iter()
            .position(|&c| c == name)
            .ok_or_else(|| format!("Missing column '{name}' in {path}"))
    };
    let i_geom = find_col("geom")?;
    let i_mach = find_col("mach")?;
    let i_cd = find_col("cd")?;
    let i_ld = find_col("l_d")?;
    let i_lnd = find_col("ln_d")?;
    let i_lbtd = find_col("lbt_d")?;
    let i_dbd = find_col("db_d")?;
    let i_dmd = find_col("dm_d")?;
    let i_rtr = find_col("rt_r")?;

    let mut out = Vec::new();
    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').map(|s| s.trim()).collect();
        if parts.len() <= i_rtr {
            continue;
        }
        let parse = |i: usize| parts[i].parse::<f64>().map_err(|e| format!("Bad float '{}': {e}", parts[i]));
        out.push(RansRecord {
            geom_name: parts[i_geom].to_string(),
            mach: parse(i_mach)?,
            cd: parse(i_cd)?,
            l_d: parse(i_ld)?,
            ln_d: parse(i_lnd)?,
            lbt_d: parse(i_lbtd)?,
            db_d: parse(i_dbd)?,
            dm_d: parse(i_dmd)?,
            rt_r: parse(i_rtr)?,
        });
    }
    Ok(out)
}

/// Append high-fidelity Navier-Stokes RANS drag anchors to an existing multi-fidelity corpus,
/// holding out specified geometries (`val_geoms`) strictly for unseen-geometry RANS evaluation.
///
/// Uses **fidelity-separated output masking**: low-fidelity Flow80 samples retain full supervision
/// on the 4 pitching/damping/Magnus stability derivatives (`output_mask = [0, 1, 1, 1, 1]`) so
/// the shared hidden representation learns smooth geometric invariants across 360 Halton shapes,
/// while axial drag `Cd0` is supervised exclusively by high-fidelity SU2 Navier-Stokes RANS
/// and authoritative BRL spark-range anchors (eliminating low-fidelity drag bias!).
pub fn append_rans_anchors(
    corpus: &mut CorpusSplit,
    records: &[RansRecord],
    val_geoms: &[&str],
    train_weight: f64,
) {
    // Mask low-fidelity Flow80 Cd0 so high-fidelity RANS + BRL anchors exclusively govern Cd0
    for s in &mut corpus.train {
        if !s.is_brl_anchor && !s.is_rans_anchor {
            s.output_mask[0] = 0.0;
        }
    }
    let d = inches_to_m(0.308);
    for rec in records {
        let geom = BulletGeometry {
            mass_kg: grains_to_kg(175.0),
            diameter_m: d,
            length_m: rec.l_d * d,
            nose_length_m: rec.ln_d * d,
            boattail_length_m: rec.lbt_d * d,
            base_diameter_m: rec.db_d * d,
            meplat_diameter_m: rec.dm_d * d,
            ogive_rt_r: rec.rt_r,
            construction: BulletConstruction::default(),
        };
        let base = ProjectileModel::synthesize_from_geometry("RANS Base", geom, None);
        let b = base.aero_at(rec.mach);
        let sample = AeroSample {
            features: AeroResidualNet::featurize(&geom, rec.mach),
            residual_target: [rec.cd - b.cd0, 0.0, 0.0, 0.0, 0.0],
            output_mask: [1.0, 0.0, 0.0, 0.0, 0.0],
            weight: train_weight,
            is_brl_anchor: false,
            is_rans_anchor: true,
        };
        if val_geoms.iter().any(|&v| v == rec.geom_name) {
            corpus.rans_val.push(sample);
        } else {
            corpus.train.push(sample);
        }
    }
}

fn halton(mut index: u32, base: u32) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let b = base as f64;
    while index > 0 {
        f /= b;
        r += f * ((index % base) as f64);
        index /= base;
    }
    r
}
