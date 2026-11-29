//! 3D wind field representations for precision rifle & ELR exterior ballistics:
//! - Uniform constant wind
//! - Multi-zone range-segmented wind with smooth C1 Hermite transitions & vertical drafts
//! - Atmospheric Boundary Layer (ABL) logarithmic vertical wind shear with **1D terrain profile** (`h_terrain(x)`)
//! - Spatially correlated turbulent gust realizations along range (for WEZ Monte Carlo)
//! - Continuous 3D gridded wind fields (trilinear interpolation)

use apex_ballistics_units::{PchipSpline, Vec3, deg_to_rad};

/// A single range-segmented wind zone with smooth transition width.
#[derive(Debug, Clone, Copy)]
pub struct WindZone {
    /// Start downrange distance (m).
    pub start_range_m: f64,
    /// Wind vector in local ballistic frame (m/s):
    /// - `x`: tailwind (+) / headwind (-)
    /// - `y`: updraft (+) / downdraft (-)
    /// - `z`: crosswind blowing left-to-right (+) / right-to-left (-)
    pub velocity_mps: Vec3,
    /// Blending zone length (m) over which this zone transitions smoothly from the previous zone.
    pub blend_width_m: f64,
}

/// 1D terrain height profile `y_terrain(range_m)` relative to the shooter's ground datum (`0.0` = flat).
/// Negative values represent a canyon / valley dropping below the shooter; positive values a ridge.
#[derive(Debug, Clone)]
pub struct TerrainProfile {
    pub height_spline: PchipSpline,
}

impl TerrainProfile {
    pub fn from_points(range_height_m: &[(f64, f64)]) -> Result<Self, &'static str> {
        Ok(Self {
            height_spline: PchipSpline::from_pairs(range_height_m)?,
        })
    }

    /// Standard canyon/valley test profile dropping 60 m deep between shooter and a 1,500 m ridge target.
    pub fn canyon_valley(max_range_m: f64, valley_depth_m: f64) -> Self {
        let pts = [
            (0.0, 0.0),
            (0.15 * max_range_m, -0.35 * valley_depth_m),
            (0.50 * max_range_m, -valley_depth_m),
            (0.85 * max_range_m, -0.35 * valley_depth_m),
            (max_range_m, 0.0),
        ];
        Self::from_points(&pts).expect("valid canyon profile")
    }

    #[inline]
    pub fn height_at(&self, range_m: f64) -> f64 {
        self.height_spline.eval(range_m)
    }
}

/// 3D wind vector field sampled continuously at `(pos, t)` in the ODE right-hand side.
#[derive(Debug, Clone)]
pub enum WindField {
    /// Zero wind everywhere.
    Calm,
    /// Constant 3D wind vector everywhere.
    Uniform(Vec3),
    /// Range-segmented wind zones with smooth C1 Hermite transitions (avoiding 6DOF impulse spikes).
    MultiZone(Vec<WindZone>),
    /// Atmospheric Boundary Layer logarithmic wind shear:
    /// `W(z) = W_ref * ln(max(z_agl, z0) / z0) / ln(z_ref / z0)`.
    /// Supports an optional `TerrainProfile` so bullets flying over a deep canyon experience true AGL wind!
    BoundaryLayer {
        /// Wind vector measured at reference sensor height `ref_height_m` (m/s).
        ref_wind_mps: Vec3,
        /// Height above ground at which `ref_wind_mps` was measured (m, e.g., 1.5 m).
        ref_height_m: f64,
        /// Ground height of shooter muzzle above terrain at `x=0` (m, e.g., 1.0 m prone/bench).
        muzzle_agl_m: f64,
        /// Aerodynamic surface roughness length `z0` (m): ~0.005 m flat grass, ~0.03 m open range, ~0.1 m brush.
        roughness_length_m: f64,
        /// Optional terrain elevation profile along downrange `x` (`None` = flat ground).
        terrain: Option<TerrainProfile>,
    },
    /// Spatially correlated stochastic wind realization along downrange `x` (baseline field + PCHIP gust perturbation).
    CorrelatedGusts {
        base_wind_mps: Vec3,
        gust_z_spline: PchipSpline,
        gust_y_spline: Option<PchipSpline>,
    },
    /// Regular 3D wind grid (e.g., exported from WindNinja / micro-CFD) with trilinear interpolation.
    Grid3D {
        origin: Vec3,
        spacing: Vec3,
        nx: usize,
        ny: usize,
        nz: usize,
        /// Row-major `[ix * ny * nz + iy * nz + iz]` velocity vectors (m/s).
        data: Vec<Vec3>,
    },
}

impl WindField {
    /// Construct a horizontal uniform wind from speed (m/s) and direction coming FROM in degrees
    /// clockwise from line-of-fire (`0° = headwind`, `90° = 3 o'clock right-to-left`,
    /// `180° = tailwind`, `270° = 9 o'clock left-to-right`).
    pub fn from_speed_and_from_angle_deg(speed_mps: f64, from_angle_deg: f64) -> Self {
        let rad = deg_to_rad(from_angle_deg);
        let wx = -speed_mps * rad.cos();
        let wz = -speed_mps * rad.sin();
        Self::Uniform(Vec3::new(wx, 0.0, wz))
    }

    /// Construct a horizontal uniform wind from speed (m/s) and clock direction (1..12).
    pub fn from_speed_and_clock(speed_mps: f64, clock_hours: f64) -> Self {
        Self::from_speed_and_from_angle_deg(speed_mps, clock_hours * 30.0)
    }

    /// Build a spatially correlated AR(1) / Markov exponential wind-gust field from `z_normals`
    /// (standard normal draws at evenly spaced nodes from `0` to `max_range_m`).
    pub fn from_correlated_ar1_draws(
        base_wind_mps: Vec3,
        max_range_m: f64,
        sigma_crosswind_mps: f64,
        correlation_length_m: f64,
        z_normals: &[f64],
    ) -> Self {
        let n = z_normals.len().max(2);
        let dx = max_range_m / ((n - 1) as f64);
        let phi = if correlation_length_m > 1e-3 {
            (-dx / correlation_length_m).exp()
        } else {
            0.0
        };
        let innov_scale = (1.0 - phi * phi).max(0.0).sqrt();

        let mut xs = Vec::with_capacity(n);
        let mut wz = Vec::with_capacity(n);
        let mut prev = z_normals[0];
        xs.push(0.0);
        wz.push(prev * sigma_crosswind_mps);
        for (i, &zi) in z_normals.iter().enumerate().skip(1) {
            prev = phi * prev + innov_scale * zi;
            xs.push(i as f64 * dx);
            wz.push(prev * sigma_crosswind_mps);
        }
        let gust_z_spline = PchipSpline::new(xs, wz).expect("valid AR(1) wind knots");
        Self::CorrelatedGusts {
            base_wind_mps,
            gust_z_spline,
            gust_y_spline: None,
        }
    }

    /// Sample 3D wind velocity (m/s) at ballistic position `pos` and time `t`.
    #[inline]
    pub fn sample(&self, pos: Vec3, _t: f64) -> Vec3 {
        match self {
            Self::Calm => Vec3::ZERO,
            Self::Uniform(w) => *w,
            Self::MultiZone(zones) => sample_multi_zone(zones, pos.x),
            Self::BoundaryLayer {
                ref_wind_mps,
                ref_height_m,
                muzzle_agl_m,
                roughness_length_m,
                terrain,
            } => {
                let z0 = roughness_length_m.max(1e-4);
                let z_ref = ref_height_m.max(z0 * 2.0);
                let terrain_y = terrain.as_ref().map(|t| t.height_at(pos.x)).unwrap_or(0.0);
                let z_agl = (muzzle_agl_m + pos.y - terrain_y).max(z0 * 1.1);
                let scale = (z_agl / z0).ln() / (z_ref / z0).ln();
                *ref_wind_mps * scale
            }
            Self::CorrelatedGusts {
                base_wind_mps,
                gust_z_spline,
                gust_y_spline,
            } => {
                let dz = gust_z_spline.eval(pos.x);
                let dy = gust_y_spline.as_ref().map(|s| s.eval(pos.x)).unwrap_or(0.0);
                *base_wind_mps + Vec3::new(0.0, dy, dz)
            }
            Self::Grid3D {
                origin,
                spacing,
                nx,
                ny,
                nz,
                data,
            } => sample_grid_3d(*origin, *spacing, *nx, *ny, *nz, data, pos),
        }
    }
}

#[inline]
fn smoothstep(t: f64) -> f64 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

fn sample_multi_zone(zones: &[WindZone], range_x: f64) -> Vec3 {
    if zones.is_empty() {
        return Vec3::ZERO;
    }
    let mut w = zones[0].velocity_mps;
    for zone in zones.iter().skip(1) {
        let half = 0.5 * zone.blend_width_m.max(0.0);
        if half <= 1e-6 {
            if range_x >= zone.start_range_m {
                w = zone.velocity_mps;
            }
        } else {
            let t = (range_x - (zone.start_range_m - half)) / (2.0 * half);
            if t >= 1.0 {
                w = zone.velocity_mps;
            } else if t > 0.0 {
                w = w.lerp(zone.velocity_mps, smoothstep(t));
            }
        }
    }
    w
}

fn sample_grid_3d(
    origin: Vec3,
    spacing: Vec3,
    nx: usize,
    ny: usize,
    nz: usize,
    data: &[Vec3],
    pos: Vec3,
) -> Vec3 {
    if nx < 2 || ny < 2 || nz < 2 || data.len() < nx * ny * nz {
        return Vec3::ZERO;
    }
    let fx = ((pos.x - origin.x) / spacing.x).clamp(0.0, (nx - 1) as f64 - 1e-9);
    let fy = ((pos.y - origin.y) / spacing.y).clamp(0.0, (ny - 1) as f64 - 1e-9);
    let fz = ((pos.z - origin.z) / spacing.z).clamp(0.0, (nz - 1) as f64 - 1e-9);

    let ix = fx.floor() as usize;
    let iy = fy.floor() as usize;
    let iz = fz.floor() as usize;
    let tx = fx - ix as f64;
    let ty = fy - iy as f64;
    let tz = fz - iz as f64;

    let idx = |x: usize, y: usize, z: usize| x * ny * nz + y * nz + z;

    let c000 = data[idx(ix, iy, iz)];
    let c001 = data[idx(ix, iy, iz + 1)];
    let c010 = data[idx(ix, iy + 1, iz)];
    let c011 = data[idx(ix, iy + 1, iz + 1)];
    let c100 = data[idx(ix + 1, iy, iz)];
    let c101 = data[idx(ix + 1, iy, iz + 1)];
    let c110 = data[idx(ix + 1, iy + 1, iz)];
    let c111 = data[idx(ix + 1, iy + 1, iz + 1)];

    let c00 = c000.lerp(c100, tx);
    let c01 = c001.lerp(c101, tx);
    let c10 = c010.lerp(c110, tx);
    let c11 = c011.lerp(c111, tx);

    let c0 = c00.lerp(c10, ty);
    let c1 = c01.lerp(c11, ty);
    c0.lerp(c1, tz)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_wind_conventions() {
        let w9 = WindField::from_speed_and_clock(10.0, 9.0).sample(Vec3::ZERO, 0.0);
        assert!(w9.x.abs() < 1e-12);
        assert!((w9.z - 10.0).abs() < 1e-12);

        let w12 = WindField::from_speed_and_clock(10.0, 12.0).sample(Vec3::ZERO, 0.0);
        assert!((w12.x + 10.0).abs() < 1e-12);
        assert!(w12.z.abs() < 1e-12);
    }

    #[test]
    fn multi_zone_smooth_blend() {
        let field = WindField::MultiZone(vec![
            WindZone {
                start_range_m: 0.0,
                velocity_mps: Vec3::new(0.0, 0.0, 4.0),
                blend_width_m: 0.0,
            },
            WindZone {
                start_range_m: 500.0,
                velocity_mps: Vec3::new(0.0, 1.0, -4.0),
                blend_width_m: 100.0,
            },
        ]);
        let before = field.sample(Vec3::new(400.0, 0.0, 0.0), 0.0);
        let mid = field.sample(Vec3::new(500.0, 0.0, 0.0), 0.0);
        let after = field.sample(Vec3::new(600.0, 0.0, 0.0), 0.0);
        assert!((before.z - 4.0).abs() < 1e-12);
        assert!(mid.z.abs() < 1e-12);
        assert!((mid.y - 0.5).abs() < 1e-12);
        assert!((after.z + 4.0).abs() < 1e-12);
    }

    #[test]
    fn canyon_terrain_amplifies_mid_valley_abl_wind() {
        let field = WindField::BoundaryLayer {
            ref_wind_mps: Vec3::new(0.0, 0.0, 5.0),
            ref_height_m: 1.5,
            muzzle_agl_m: 1.5,
            roughness_length_m: 0.03,
            terrain: Some(TerrainProfile::canyon_valley(1000.0, 60.0)),
        };
        let at_muzzle = field.sample(Vec3::new(0.0, 0.0, 0.0), 0.0);
        let over_canyon = field.sample(Vec3::new(500.0, 5.0, 0.0), 0.0);
        assert!((at_muzzle.z - 5.0).abs() < 1e-6);
        assert!(
            over_canyon.z > 8.5,
            "Expected strong ABL shear over 60m canyon, got {:.2} m/s",
            over_canyon.z
        );
    }
}
