//! WGS-84 Somigliana gravity, true spherical/curved-Earth gravity rotation inside the ODE,
//! exact rotating-Earth Coriolis + Eötvös acceleration, and Earth curvature drop geometry.

use apex_ballistics_units::{EARTH_OMEGA_RAD_S, EARTH_RADIUS_MEAN_M, G0, Vec3, deg_to_rad};

/// Geodetic and Earth-rotation configuration for a shooting position.
#[derive(Debug, Clone, Copy)]
pub struct Geodesy {
    /// Enable Coriolis and Eötvös apparent accelerations.
    pub enable_coriolis: bool,
    /// Enable WGS-84 latitude/altitude-dependent gravity (vs constant `G0`).
    pub enable_wgs84_gravity: bool,
    /// Rotate the gravitational acceleration vector continuously along the curved WGS-84 Earth normal
    /// during ODE integration (exact spherical geodesy for 2,000–4,000+ m ELR flights).
    pub enable_curved_earth_gravity: bool,
    /// Shooter latitude in degrees (`+` Northern Hemisphere, `-` Southern Hemisphere).
    pub latitude_deg: f64,
    /// True firing azimuth in degrees clockwise from True North (`0=N, 90=E, 180=S, 270=W`).
    pub azimuth_deg: f64,
    /// Shooter altitude above sea level (m).
    pub altitude_m: f64,
}

impl Default for Geodesy {
    fn default() -> Self {
        Self {
            enable_coriolis: false,
            enable_wgs84_gravity: false,
            enable_curved_earth_gravity: false,
            latitude_deg: 45.0,
            azimuth_deg: 0.0,
            altitude_m: 0.0,
        }
    }
}

impl Geodesy {
    /// Create an active WGS-84 + Coriolis/Eötvös configuration.
    pub fn enabled(latitude_deg: f64, azimuth_deg: f64, altitude_m: f64) -> Self {
        Self {
            enable_coriolis: true,
            enable_wgs84_gravity: true,
            enable_curved_earth_gravity: false,
            latitude_deg,
            azimuth_deg,
            altitude_m,
        }
    }

    /// Earth rotation vector `Omega_E` projected into local ballistic `(x=downrange, y=up, z=right)`.
    #[inline]
    pub fn omega_earth_local(&self) -> Vec3 {
        let phi = deg_to_rad(self.latitude_deg);
        let psi = deg_to_rad(self.azimuth_deg);
        Vec3::new(
            EARTH_OMEGA_RAD_S * phi.cos() * psi.cos(),
            EARTH_OMEGA_RAD_S * phi.sin(),
            -EARTH_OMEGA_RAD_S * phi.cos() * psi.sin(),
        )
    }

    /// Scalar gravitational acceleration magnitude `g(phi, h)` at relative altitude `delta_y_m`.
    #[inline]
    pub fn gravity_magnitude(&self, delta_y_m: f64) -> f64 {
        if !self.enable_wgs84_gravity {
            return G0;
        }
        let phi = deg_to_rad(self.latitude_deg);
        let sin2 = phi.sin().powi(2);
        const GE: f64 = 9.780_325_335_9;
        const K: f64 = 0.001_931_852_652_41;
        const E2: f64 = 0.006_694_379_990_14;
        let g_surface = GE * (1.0 + K * sin2) / (1.0 - E2 * sin2).sqrt();
        let h = self.altitude_m + delta_y_m;
        g_surface * (1.0 - 2.0 * h / EARTH_RADIUS_MEAN_M)
    }

    /// Flat-horizon gravitational acceleration `(0, -g, 0)` at relative altitude `delta_y_m`.
    #[inline]
    pub fn gravity_vec(&self, delta_y_m: f64) -> Vec3 {
        Vec3::new(0.0, -self.gravity_magnitude(delta_y_m), 0.0)
    }

    /// Full 3D gravitational acceleration vector at ballistic position `pos`, optionally rotated
    /// toward the true Earth center `(0, -R_E, 0)` for curved-Earth ELR geodesy!
    #[inline]
    pub fn gravity_vec_at(&self, pos: Vec3) -> Vec3 {
        if !self.enable_curved_earth_gravity {
            return self.gravity_vec(pos.y);
        }
        let r_center = Vec3::new(pos.x, EARTH_RADIUS_MEAN_M + self.altitude_m + pos.y, pos.z);
        let r_mag = r_center.norm();
        let h_eff = r_mag - EARTH_RADIUS_MEAN_M - self.altitude_m;
        let g_mag = self.gravity_magnitude(h_eff);
        // Point directly toward Earth center
        -(r_center / r_mag) * g_mag
    }

    /// Exact apparent Coriolis + Eötvös acceleration `-2 (Omega_E × V)` in m/s^2.
    #[inline]
    pub fn coriolis_accel(&self, velocity: Vec3) -> Vec3 {
        if !self.enable_coriolis {
            return Vec3::ZERO;
        }
        let omega = self.omega_earth_local();
        -2.0 * omega.cross(velocity)
    }
}

/// Apparent downward drop (m, positive downward) of a level target due to Earth curvature at range `r`.
#[inline]
pub fn earth_curvature_drop_m(range_m: f64) -> f64 {
    (range_m * range_m) / (2.0 * EARTH_RADIUS_MEAN_M)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coriolis_and_eotvos_signs() {
        let v = Vec3::new(800.0, 0.0, 0.0);
        let north = Geodesy::enabled(45.0, 0.0, 0.0).coriolis_accel(v);
        assert!(north.z > 0.0);
        assert!(north.y.abs() < 1e-12);

        let east = Geodesy::enabled(0.0, 90.0, 0.0).coriolis_accel(v);
        assert!(east.y > 0.0);
        assert!(east.z.abs() < 1e-12);

        let west = Geodesy::enabled(0.0, 270.0, 0.0).coriolis_accel(v);
        assert!((west.y + east.y).abs() < 1e-12);

        let south_sh = Geodesy::enabled(-45.0, 180.0, 0.0).coriolis_accel(v);
        assert!(south_sh.z < 0.0);
    }

    #[test]
    fn curved_earth_gravity_tilts_back_toward_center() {
        let mut g = Geodesy::enabled(45.0, 0.0, 0.0);
        g.enable_curved_earth_gravity = true;
        let gv = g.gravity_vec_at(Vec3::new(3000.0, 100.0, 0.0));
        // At 3000m downrange, gravity pulls slightly backward (-x) toward Earth's center!
        assert!(gv.x < -0.004 && gv.x > -0.006, "Unexpected curved gx: {}", gv.x);
        assert!(gv.y < -9.7);
    }

    #[test]
    fn earth_curvature_at_2000m() {
        let drop = earth_curvature_drop_m(2000.0);
        assert!((drop - 0.3139).abs() < 0.002);
    }
}
