//! Parametric axisymmetric projectile geometry and numerical solid-of-revolution
//! mass/inertia integrator (computing `x_cg`, axial `Ix`, and transverse `It`).

use core::f64::consts::PI;

/// Projectile material construction used to model radial mass distribution (copper jacket + lead core vs solid).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BulletConstruction {
    /// Traditional copper-alloy jacket (`8850 kg/m^3`) with lead core (`11340 kg/m^3`) and small hollow nose cavity.
    LeadCoreCopperJacket {
        jacket_thickness_m: f64,
        nose_cavity_fraction: f64,
    },
    /// Monolithic turned solid copper (`8960 kg/m^3`) or brass (`8500 kg/m^3`).
    MonolithicSolid { density_kg_m3: f64 },
}

impl Default for BulletConstruction {
    fn default() -> Self {
        Self::LeadCoreCopperJacket {
            jacket_thickness_m: 0.00055,
            nose_cavity_fraction: 0.18,
        }
    }
}

/// Parametric axisymmetric dimensions of a spin-stabilized small-arms projectile (SI meters & kg).
#[derive(Debug, Clone, Copy)]
pub struct BulletGeometry {
    /// Published / measured projectile mass (kg).
    pub mass_kg: f64,
    /// Reference caliber / bore diameter `d` (m).
    pub diameter_m: f64,
    /// Total projectile length `L` (m).
    pub length_m: f64,
    /// Nose / ogive length `L_n` from tip to bearing surface (m).
    pub nose_length_m: f64,
    /// Boattail length `L_bt` (m; `0.0` for flat-base bullets).
    pub boattail_length_m: f64,
    /// Base diameter `d_b` at the rear of the boattail (m; equals `diameter_m` for flat base).
    pub base_diameter_m: f64,
    /// Meplat (tip flat/hollow-point) diameter `d_m` (m).
    pub meplat_diameter_m: f64,
    /// Ogive shape parameter `R_t / R_ogive` in `[0.0, 1.0]`:
    /// - `1.0` = Tangent ogive
    /// - `0.5` = Typical secant / VLD ogive
    /// - `0.75` = Hybrid ogive
    pub ogive_rt_r: f64,
    pub construction: BulletConstruction,
}

/// Physical mass and principal inertial properties about the center of gravity.
#[derive(Debug, Clone, Copy)]
pub struct MassProperties {
    pub mass_kg: f64,
    pub diameter_m: f64,
    pub length_m: f64,
    /// Reference cross-sectional area `S = pi * d^2 / 4` (m^2).
    pub reference_area_m2: f64,
    /// Center of gravity measured aft from the nose tip (m).
    pub x_cg_from_nose_m: f64,
    /// Axial (roll) moment of inertia `Ix` (kg·m^2).
    pub ix_kg_m2: f64,
    /// Transverse (pitch/yaw) moment of inertia `It` about CG (kg·m^2).
    pub it_kg_m2: f64,
}

impl BulletGeometry {
    /// Outer radius `r(x)` at axial station `x` measured aft from nose tip (`0 <= x <= length_m`).
    pub fn radius_at(&self, x: f64) -> f64 {
        let r_max = 0.5 * self.diameter_m;
        let r_meplat = 0.5 * self.meplat_diameter_m.min(self.diameter_m);
        let r_base = 0.5 * self.base_diameter_m.min(self.diameter_m);
        let l_n = self.nose_length_m.clamp(1e-6, self.length_m);
        let l_bt = self.boattail_length_m.clamp(0.0, self.length_m - l_n);
        let x_bt_start = self.length_m - l_bt;

        if x <= 0.0 {
            r_meplat
        } else if x < l_n {
            // Smooth tangent/secant/hybrid ogive interpolation
            // Tangent ogive: circle tangent at x = l_n, passing through (0, r_meplat)
            let dr = (r_max - r_meplat).max(0.0);
            if dr <= 1e-9 {
                return r_max;
            }
            let rt = (l_n * l_n + dr * dr) / (2.0 * dr);
            let r_tangent = r_max - rt + (rt * rt - (l_n - x).powi(2)).max(0.0).sqrt();
            // Pure cone (secant limit R_t/R -> 0)
            let r_cone = r_meplat + dr * (x / l_n);
            let blend = self.ogive_rt_r.clamp(0.0, 1.0);
            // Power-law blend closely matching secant ogive geometry
            let p = 0.5 + 0.5 * blend;
            r_cone * (1.0 - p) + r_tangent * p
        } else if x <= x_bt_start || l_bt <= 1e-9 {
            r_max
        } else if x <= self.length_m {
            let u = (x - x_bt_start) / l_bt;
            r_max + (r_base - r_max) * u
        } else {
            r_base
        }
    }

    /// Boattail half-angle in degrees.
    pub fn boattail_angle_deg(&self) -> f64 {
        if self.boattail_length_m <= 1e-9 {
            0.0
        } else {
            let dr = 0.5 * (self.diameter_m - self.base_diameter_m).max(0.0);
            dr.atan2(self.boattail_length_m).to_degrees()
        }
    }

    /// Numerically integrate exact solid-of-revolution mass properties (`x_cg`, `Ix`, `It`),
    /// scaling effective density cleanly so total integrated mass matches `self.mass_kg`.
    pub fn compute_mass_properties(&self) -> MassProperties {
        const N_SLICES: usize = 400;
        let dx = self.length_m / (N_SLICES as f64);

        let mut raw_mass = 0.0;
        let mut moment_x = 0.0;
        let mut raw_ix = 0.0;
        let mut raw_it_nose = 0.0;

        for i in 0..N_SLICES {
            let x = (i as f64 + 0.5) * dx;
            let r = self.radius_at(x);
            if r <= 0.0 {
                continue;
            }

            let (dm, dix, dit_local) = match self.construction {
                BulletConstruction::MonolithicSolid { density_kg_m3 } => {
                    let dm = density_kg_m3 * PI * r * r * dx;
                    let dix = 0.5 * dm * r * r;
                    let dit = dm * (0.25 * r * r + dx * dx / 12.0);
                    (dm, dix, dit)
                }
                BulletConstruction::LeadCoreCopperJacket {
                    jacket_thickness_m,
                    nose_cavity_fraction,
                } => {
                    const RHO_CU: f64 = 8850.0;
                    const RHO_PB: f64 = 11340.0;
                    let cavity_end = nose_cavity_fraction.clamp(0.0, 0.5) * self.nose_length_m;
                    let r_in = (r - jacket_thickness_m).max(0.0);

                    let dm_j = RHO_CU * PI * (r * r - r_in * r_in) * dx;
                    let dix_j = 0.5 * dm_j * (r * r + r_in * r_in);
                    let dit_j = dm_j * (0.25 * (r * r + r_in * r_in) + dx * dx / 12.0);

                    let (dm_c, dix_c, dit_c) = if x > cavity_end && r_in > 0.0 {
                        let dm = RHO_PB * PI * r_in * r_in * dx;
                        (
                            dm,
                            0.5 * dm * r_in * r_in,
                            dm * (0.25 * r_in * r_in + dx * dx / 12.0),
                        )
                    } else {
                        (0.0, 0.0, 0.0)
                    };

                    (dm_j + dm_c, dix_j + dix_c, dit_j + dit_c)
                }
            };

            raw_mass += dm;
            moment_x += dm * x;
            raw_ix += dix;
            raw_it_nose += dit_local + dm * x * x;
        }

        let scale = if raw_mass > 0.0 {
            self.mass_kg / raw_mass
        } else {
            1.0
        };
        let x_cg = if raw_mass > 0.0 {
            moment_x / raw_mass
        } else {
            0.6 * self.length_m
        };
        let ix = raw_ix * scale;
        // Parallel axis theorem: I_t(CG) = I_t(nose) - m * x_cg^2
        let it = (raw_it_nose * scale - self.mass_kg * x_cg * x_cg).max(ix);

        MassProperties {
            mass_kg: self.mass_kg,
            diameter_m: self.diameter_m,
            length_m: self.length_m,
            reference_area_m2: 0.25 * PI * self.diameter_m * self.diameter_m,
            x_cg_from_nose_m: x_cg,
            ix_kg_m2: ix,
            it_kg_m2: it,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_ballistics_units::{grains_to_kg, inches_to_m};

    #[test]
    fn smk_168_inertia_matches_brl_mr_3733() {
        // BRL-MR-3733 measured 168gr Sierra MatchKing (.308"):
        // Mass = 10.89 g (168 gr), L = 1.215" (30.86 mm), d = 0.308" (7.823 mm)
        // Published BRL-MR-3733 inertias: Ix ≈ 0.072 g·cm^2 (7.2e-8 kg·m^2), It ≈ 0.56-0.61 g·cm^2 (5.8e-7 kg·m^2)
        // CG ≈ 60% of length from nose (~18.5 mm)
        let geom = BulletGeometry {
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
        let mp = geom.compute_mass_properties();
        let cg_frac = mp.x_cg_from_nose_m / mp.length_m;
        assert!(
            (0.56..=0.64).contains(&cg_frac),
            "Unexpected CG fraction: {cg_frac}"
        );
        assert!(
            (6.0e-8..=8.5e-8).contains(&mp.ix_kg_m2),
            "Unexpected Ix: {:e}",
            mp.ix_kg_m2
        );
        assert!(
            (4.8e-7..=6.8e-7).contains(&mp.it_kg_m2),
            "Unexpected It: {:e}",
            mp.it_kg_m2
        );
    }
}
