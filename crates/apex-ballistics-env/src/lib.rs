//! Environmental physics for precision rifle & ELR exterior ballistics:
//! - CIPM-2007 moist air density (Picard et al., *Metrologia* 2008)
//! - Cramer (1993) humid speed of sound (*J. Acoust. Soc. Am.*)
//! - Vertical tropospheric lapse-rate stratification
//! - 3D wind fields (uniform, smooth multi-zone with updrafts, ABL log shear, 3D grids)
//! - WGS-84 Somigliana gravity & exact 3D Coriolis + Eötvös acceleration

pub mod atmosphere;
pub mod geodesy;
pub mod wind;

pub use atmosphere::{Atmosphere, AtmosphericSounding, CachedAtmosphere, LocalAirState, MirageReport};
pub use geodesy::{Geodesy, earth_curvature_drop_m};
pub use wind::{TerrainProfile, WindField, WindZone};

use apex_ballistics_units::Vec3;

/// Complete environmental context sampled by exterior ballistics solvers.
#[derive(Debug, Clone)]
pub struct Environment {
    pub atmosphere: Atmosphere,
    pub wind: WindField,
    pub geodesy: Geodesy,
}

impl Default for Environment {
    fn default() -> Self {
        Self {
            atmosphere: Atmosphere::icao_sea_level(),
            wind: WindField::Calm,
            geodesy: Geodesy::default(),
        }
    }
}

impl Environment {
    /// Sample air density, speed of sound, temperature, and pressure at ballistic position `pos`.
    #[inline]
    pub fn air_at(&self, pos: Vec3) -> LocalAirState {
        self.atmosphere.at_relative_altitude(pos.y)
    }

    /// Sample 3D wind velocity vector `(wx_head_tail, wy_updraft, wz_cross_right)` in m/s.
    #[inline]
    pub fn wind_at(&self, pos: Vec3, t: f64) -> Vec3 {
        self.wind.sample(pos, t)
    }
}
