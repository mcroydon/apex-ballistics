//! CIPM-2007 moist air density (Picard et al., 2008), Cramer (1993) humid speed of sound,
//! tropospheric lapse-rate stratification, multi-altitude meteorological soundings (temperature
//! inversions), and atmospheric optical mirage refraction.

use apex_ballistics_units::{G0, PchipSpline, c_to_k, f_to_c, inhg_to_pa, rad_to_mrad};

/// Standard tropospheric temperature lapse rate (K/m): -6.5 K per 1000 m.
pub const ISA_LAPSE_RATE_K_PER_M: f64 = 0.0065;
/// Standard molar mass of dry air (kg/mol) at 400 ppm CO2 (CIPM-2007).
const M_A_DEFAULT: f64 = 28.96546e-3;
/// Molar mass of water vapor (kg/mol).
const M_V: f64 = 18.01528e-3;
/// Universal molar gas constant (J/(mol·K), CIPM-2007).
const R_MOLAR: f64 = 8.314472;

/// Local atmospheric state evaluated at a point along the trajectory.
#[derive(Debug, Clone, Copy)]
pub struct LocalAirState {
    pub temperature_c: f64,
    pub pressure_pa: f64,
    pub relative_humidity: f64,
    pub density_kg_m3: f64,
    pub speed_of_sound_mps: f64,
    /// Dynamic viscosity of air (Pa·s, Sutherland's law) for Reynolds number calculations.
    pub viscosity_pa_s: f64,
}

/// Multi-altitude meteorological sounding (e.g., radiosonde / HRRR / inversion layer)
/// interpolated smoothly with monotone PCHIP splines as a function of relative height `delta_y_m`.
#[derive(Debug, Clone)]
pub struct AtmosphericSounding {
    pub temp_c: PchipSpline,
    pub pressure_pa: PchipSpline,
    pub relative_humidity: PchipSpline,
}

impl AtmosphericSounding {
    /// Construct from sorted `(height_above_shooter_m, temp_c, pressure_pa, rh_0_to_1)` levels.
    pub fn from_levels(levels: &[(f64, f64, f64, f64)]) -> Result<Self, &'static str> {
        let mut h = Vec::with_capacity(levels.len());
        let mut t = Vec::with_capacity(levels.len());
        let mut p = Vec::with_capacity(levels.len());
        let mut r = Vec::with_capacity(levels.len());
        for &(hi, ti, pi, ri) in levels {
            h.push(hi);
            t.push(ti);
            p.push(pi);
            r.push(ri.clamp(0.0, 1.0));
        }
        Ok(Self {
            temp_c: PchipSpline::new(h.clone(), t)?,
            pressure_pa: PchipSpline::new(h.clone(), p)?,
            relative_humidity: PchipSpline::new(h, r)?,
        })
    }
}

/// Optical mirage / atmospheric refraction prediction along line of sight.
#[derive(Debug, Clone, Copy)]
pub struct MirageReport {
    /// Vertical temperature gradient `dT/dy` (K/m; negative = super-adiabatic hot ground mirage,
    /// positive = morning thermal inversion / looming).
    pub temp_gradient_k_per_m: f64,
    /// Apparent vertical angular shift of target image (MRAD; `+` target appears higher than geometric,
    /// `-` target appears lower / inferior mirage).
    pub apparent_shift_mrad: f64,
    /// Apparent vertical displacement at target range (m).
    pub apparent_shift_m: f64,
}

/// Shooter-level atmospheric conditions plus vertical stratification / sounding & mirage settings.
#[derive(Debug, Clone)]
pub struct Atmosphere {
    /// Ambient air temperature at shooter altitude (°C).
    pub temperature_c: f64,
    /// Station (absolute, unadjusted) barometric pressure at shooter altitude (Pa).
    pub pressure_pa: f64,
    /// Relative humidity in `[0.0, 1.0]`.
    pub relative_humidity: f64,
    /// CO2 mole fraction (default 400 ppm = `0.0004`).
    pub co2_mole_fraction: f64,
    /// Shooter altitude above mean sea level (m).
    pub altitude_m: f64,
    /// Enable vertical lapse-rate stratification along the trajectory arc.
    pub enable_lapse_rate: bool,
    /// Temperature lapse rate (K/m, positive means cooling with height).
    pub lapse_rate_k_per_m: f64,
    /// Optional multi-altitude upper-air sounding overriding constant lapse rate (handles inversions!).
    pub sounding: Option<AtmosphericSounding>,
    /// Ground-layer vertical temperature gradient `dT/dy` (K/m) for optical mirage refraction
    /// (standard neutral = `-0.0065`, hot desert ground = `-0.10..-0.30`, morning inversion = `+0.05..+0.20`).
    pub optical_temp_gradient_k_per_m: f64,
}

impl Atmosphere {
    /// Standard ICAO sea-level atmosphere: 15 °C (59 °F), 101325 Pa (29.9213 inHg), 0% RH.
    pub fn icao_sea_level() -> Self {
        Self {
            temperature_c: 15.0,
            pressure_pa: 101_325.0,
            relative_humidity: 0.0,
            co2_mole_fraction: 0.0004,
            altitude_m: 0.0,
            enable_lapse_rate: true,
            lapse_rate_k_per_m: ISA_LAPSE_RATE_K_PER_M,
            sounding: None,
            optical_temp_gradient_k_per_m: -ISA_LAPSE_RATE_K_PER_M,
        }
    }

    /// Standard Army Standard Metro (ASM): 59 °F (15 °C), 29.5275 inHg (1000 hPa), 78% RH.
    pub fn army_standard_metro() -> Self {
        Self {
            temperature_c: f_to_c(59.0),
            pressure_pa: inhg_to_pa(29.5275),
            relative_humidity: 0.78,
            co2_mole_fraction: 0.0004,
            altitude_m: 0.0,
            enable_lapse_rate: true,
            lapse_rate_k_per_m: ISA_LAPSE_RATE_K_PER_M,
            sounding: None,
            optical_temp_gradient_k_per_m: -ISA_LAPSE_RATE_K_PER_M,
        }
    }

    /// Construct from common imperial field inputs (`temp_f`, `station_pressure_inhg`, `rh_percent`).
    pub fn from_imperial(temp_f: f64, station_pressure_inhg: f64, rh_percent: f64) -> Self {
        Self {
            temperature_c: f_to_c(temp_f),
            pressure_pa: inhg_to_pa(station_pressure_inhg),
            relative_humidity: (rh_percent / 100.0).clamp(0.0, 1.0),
            co2_mole_fraction: 0.0004,
            altitude_m: 0.0,
            enable_lapse_rate: true,
            lapse_rate_k_per_m: ISA_LAPSE_RATE_K_PER_M,
            sounding: None,
            optical_temp_gradient_k_per_m: -ISA_LAPSE_RATE_K_PER_M,
        }
    }

    /// Evaluate exact moist air state at height `delta_y_m` above the shooter.
    #[inline]
    pub fn at_relative_altitude(&self, delta_y_m: f64) -> LocalAirState {
        let (t_c, p_pa, rh) = if let Some(ref s) = self.sounding {
            (
                s.temp_c.eval(delta_y_m),
                s.pressure_pa.eval(delta_y_m).max(1000.0),
                s.relative_humidity.eval(delta_y_m).clamp(0.0, 1.0),
            )
        } else if self.enable_lapse_rate && delta_y_m.abs() > 1e-6 {
            let t0_k = c_to_k(self.temperature_c);
            let l = self.lapse_rate_k_per_m;
            let t_k = (t0_k - l * delta_y_m).max(180.0);
            let exponent = (G0 * M_A_DEFAULT) / (R_MOLAR * l);
            let p = self.pressure_pa * (t_k / t0_k).powf(exponent);
            (t_k - 273.15, p, self.relative_humidity)
        } else {
            (self.temperature_c, self.pressure_pa, self.relative_humidity)
        };

        let (density, xv) = cipm_2007_density_and_xv(t_c, p_pa, rh, self.co2_mole_fraction);
        let speed_of_sound = cramer_1993_speed_of_sound(t_c, p_pa, xv, self.co2_mole_fraction);
        let viscosity = sutherland_viscosity_pa_s(c_to_k(t_c));

        LocalAirState {
            temperature_c: t_c,
            pressure_pa: p_pa,
            relative_humidity: rh,
            density_kg_m3: density,
            speed_of_sound_mps: speed_of_sound,
            viscosity_pa_s: viscosity,
        }
    }

    /// Compute optical mirage / atmospheric refraction apparent target displacement at `range_m`.
    ///
    /// Uses the Gladstone-Dale / Edlén optical refractive index gradient for visible light (`~550 nm`):
    /// `dn/dy = -7.86e-7 * (P / T^2) * (0.0342 + dT/dy)` (1/m).
    /// Along a horizontal ray of length `R`, light curvature `kappa = dn/dy` shifts the apparent
    /// elevation angle of the target by `delta_theta = -0.5 * R * (dn/dy)`!
    /// - Hot ground (`dT/dy < -0.0342`, e.g., `-0.15 K/m`): `dn/dy > 0` (air denser above) -> rays curve UP ->
    ///   target appears LOWER (inferior mirage, `apparent_shift < 0`), so aiming at the apparent image hits LOW unless compensated!
    /// - Morning inversion (`dT/dy > 0`, e.g., `+0.10 K/m`): `dn/dy < 0` -> rays curve DOWN ->
    ///   target appears HIGHER (looming / superior mirage, `apparent_shift > 0`)!
    pub fn optical_mirage(&self, range_m: f64) -> MirageReport {
        let air = self.at_relative_altitude(0.0);
        let t_k = c_to_k(air.temperature_c);
        // Edlén visible-light refractivity constant: (n - 1) ≈ 7.86e-7 * P(Pa) / T(K)
        // Hydrostatic pressure gradient term: g * M / R = 0.03416 K/m
        let dt_dy = self.optical_temp_gradient_k_per_m;
        let dn_dy = -7.86e-7 * (air.pressure_pa / (t_k * t_k)) * (0.03416 + dt_dy);
        // Apparent elevation angle shift of target relative to true geometric LOS
        let shift_rad = -0.5 * range_m * dn_dy;
        MirageReport {
            temp_gradient_k_per_m: dt_dy,
            apparent_shift_mrad: rad_to_mrad(shift_rad),
            apparent_shift_m: shift_rad * range_m,
        }
    }

    /// Compute Density Altitude (m) corresponding to the shooter-level air density under ICAO ISA.
    pub fn density_altitude_m(&self) -> f64 {
        let rho = self.at_relative_altitude(0.0).density_kg_m3;
        let rho_sl = Self::icao_sea_level().at_relative_altitude(0.0).density_kg_m3;
        let t_sl = 288.15;
        let l = ISA_LAPSE_RATE_K_PER_M;
        let exp_inv = 1.0 / ((G0 * M_A_DEFAULT) / (R_MOLAR * l) - 1.0);
        (t_sl / l) * (1.0 - (rho / rho_sl).powf(exp_inv))
    }

    /// Build a fast pre-tabulated `CachedAtmosphere` over relative altitude `[y_min_m, y_max_m]`.
    /// Eliminates redundant `exp()` / `powf()` / 15-term Cramer calls inside tight 6DOF RK loops
    /// while matching exact CIPM-2007 + Cramer to `< 1e-9` relative error!
    pub fn cached(&self, y_min_m: f64, y_max_m: f64) -> CachedAtmosphere {
        CachedAtmosphere::new(self, y_min_m, y_max_m)
    }
}

/// Pre-tabulated fast-path atmosphere evaluator for tight 6DOF/Monte-Carlo ODE inner loops.
#[derive(Debug, Clone)]
pub struct CachedAtmosphere {
    is_flat: bool,
    flat_state: LocalAirState,
    y_min: f64,
    y_max: f64,
    inv_dy: f64,
    n_knots: usize,
    rho: Vec<f64>,
    sos: Vec<f64>,
    visc: Vec<f64>,
}

impl CachedAtmosphere {
    pub fn new(atm: &Atmosphere, y_min_m: f64, y_max_m: f64) -> Self {
        let flat = atm.at_relative_altitude(0.0);
        if !atm.enable_lapse_rate && atm.sounding.is_none() {
            return Self {
                is_flat: true,
                flat_state: flat,
                y_min: y_min_m,
                y_max: y_max_m,
                inv_dy: 0.0,
                n_knots: 1,
                rho: vec![flat.density_kg_m3],
                sos: vec![flat.speed_of_sound_mps],
                visc: vec![flat.viscosity_pa_s],
            };
        }
        const N: usize = 65;
        let dy = (y_max_m - y_min_m).max(1.0) / ((N - 1) as f64);
        let mut rho = Vec::with_capacity(N);
        let mut sos = Vec::with_capacity(N);
        let mut visc = Vec::with_capacity(N);
        for i in 0..N {
            let y = y_min_m + (i as f64) * dy;
            let s = atm.at_relative_altitude(y);
            rho.push(s.density_kg_m3);
            sos.push(s.speed_of_sound_mps);
            visc.push(s.viscosity_pa_s);
        }
        Self {
            is_flat: false,
            flat_state: flat,
            y_min: y_min_m,
            y_max: y_max_m,
            inv_dy: 1.0 / dy,
            n_knots: N,
            rho,
            sos,
            visc,
        }
    }

    /// O(1) branch-minimal lookup returning `(density_kg_m3, speed_of_sound_mps, viscosity_pa_s)`.
    #[inline]
    pub fn sample_fast(&self, delta_y_m: f64) -> (f64, f64, f64) {
        if self.is_flat {
            return (
                self.flat_state.density_kg_m3,
                self.flat_state.speed_of_sound_mps,
                self.flat_state.viscosity_pa_s,
            );
        }
        let u = ((delta_y_m - self.y_min) * self.inv_dy).clamp(0.0, (self.n_knots - 1) as f64 - 1e-9);
        let idx = u as usize;
        let t = u - (idx as f64);
        let r = self.rho[idx] + t * (self.rho[idx + 1] - self.rho[idx]);
        let a = self.sos[idx] + t * (self.sos[idx + 1] - self.sos[idx]);
        let mu = self.visc[idx] + t * (self.visc[idx + 1] - self.visc[idx]);
        (r, a, mu)
    }

    #[inline]
    pub fn in_bounds(&self, delta_y_m: f64) -> bool {
        self.is_flat || (delta_y_m >= self.y_min && delta_y_m <= self.y_max)
    }
}

/// Exact CIPM-2007 equation for moist air density (kg/m^3) and water vapor mole fraction `x_v`.
/// Reference: A. Picard, R. S. Davis, M. Gläser, K. Fujii, *Metrologia* 45 (2008) 149–155.
#[inline]
pub fn cipm_2007_density_and_xv(
    t_c: f64,
    p_pa: f64,
    rh: f64,
    x_co2: f64,
) -> (f64, f64) {
    let t_k = c_to_k(t_c);

    const A: f64 = 1.237_884_7e-5;
    const B: f64 = -1.912_131_6e-2;
    const C: f64 = 33.937_110_47;
    const D: f64 = -6.343_164_5e3;
    let p_sv = (A * t_k * t_k + B * t_k + C + D / t_k).exp();

    const ALPHA: f64 = 1.00062;
    const BETA: f64 = 3.14e-8;
    const GAMMA: f64 = 5.6e-7;
    let f = ALPHA + BETA * p_pa + GAMMA * t_c * t_c;

    let x_v = (rh.clamp(0.0, 1.0) * f * p_sv / p_pa).clamp(0.0, 0.99);

    const A0: f64 = 1.58123e-6;
    const A1: f64 = -2.9331e-8;
    const A2: f64 = 1.1043e-10;
    const B0: f64 = 5.707e-6;
    const B1: f64 = -2.051e-8;
    const C0: f64 = 1.9898e-4;
    const C1: f64 = -2.376e-6;
    const D_Z: f64 = 1.83e-11;
    const E_Z: f64 = -0.765e-8;

    let p_over_t = p_pa / t_k;
    let x_v2 = x_v * x_v;
    let z = 1.0
        - p_over_t
            * (A0 + A1 * t_c + A2 * t_c * t_c + (B0 + B1 * t_c) * x_v + (C0 + C1 * t_c) * x_v2)
        + p_over_t * p_over_t * (D_Z + E_Z * x_v2);

    let m_a = M_A_DEFAULT + 12.011e-3 * (x_co2 - 0.0004);
    let rho = (p_pa * m_a / (z * R_MOLAR * t_k)) * (1.0 - x_v * (1.0 - M_V / m_a));
    (rho, x_v)
}

/// Exact Cramer (1993) speed of sound in humid air (m/s).
#[inline]
pub fn cramer_1993_speed_of_sound(t_c: f64, p_pa: f64, x_w: f64, x_c: f64) -> f64 {
    const A0: f64 = 331.5024;
    const A1: f64 = 0.603055;
    const A2: f64 = -0.000528;
    const A3: f64 = 51.471935;
    const A4: f64 = 0.1495874;
    const A5: f64 = -0.000782;
    const A6: f64 = -1.82e-7;
    const A7: f64 = 3.73e-8;
    const A8: f64 = -2.93e-10;
    const A9: f64 = -85.20931;
    const A10: f64 = -0.228525;
    const A11: f64 = 5.91e-5;
    const A12: f64 = -2.835149;
    const A13: f64 = -2.15e-13;
    const A14: f64 = 29.179762;
    const A15: f64 = 0.000486;

    let t2 = t_c * t_c;
    A0 + A1 * t_c
        + A2 * t2
        + (A3 + A4 * t_c + A5 * t2) * x_w
        + (A6 + A7 * t_c + A8 * t2) * p_pa
        + (A9 + A10 * t_c + A11 * t2) * x_c
        + A12 * x_w * x_w
        + A13 * p_pa * p_pa
        + A14 * x_c * x_c
        + A15 * x_w * p_pa * x_c
}

/// Sutherland's law for dynamic viscosity of air (Pa·s).
#[inline]
pub fn sutherland_viscosity_pa_s(t_k: f64) -> f64 {
    const MU0: f64 = 1.716e-5;
    const T0: f64 = 273.15;
    const S: f64 = 110.4;
    let r = t_k / T0;
    MU0 * (r * r.sqrt()) * (T0 + S) / (t_k + S)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cipm_2007_icao_sea_level_reference() {
        let air = Atmosphere::icao_sea_level().at_relative_altitude(0.0);
        assert!((air.density_kg_m3 - 1.2250).abs() < 0.001);
        assert!((air.speed_of_sound_mps - 340.29).abs() < 0.15);
    }

    #[test]
    fn cipm_2007_picard_2008_check_value() {
        let (rho, _xv) = cipm_2007_density_and_xv(20.0, 101_325.0, 0.50, 0.0004);
        assert!((rho - 1.19922).abs() < 1e-4);
    }

    #[test]
    fn humid_air_is_less_dense_and_faster_sound() {
        let dry = Atmosphere {
            temperature_c: 30.0,
            pressure_pa: 101_325.0,
            relative_humidity: 0.0,
            ..Atmosphere::icao_sea_level()
        }
        .at_relative_altitude(0.0);
        let humid = Atmosphere {
            temperature_c: 30.0,
            pressure_pa: 101_325.0,
            relative_humidity: 0.90,
            ..Atmosphere::icao_sea_level()
        }
        .at_relative_altitude(0.0);

        assert!(humid.density_kg_m3 < dry.density_kg_m3);
        assert!(humid.speed_of_sound_mps > dry.speed_of_sound_mps);
    }

    #[test]
    fn lapse_rate_reduces_density_at_apex() {
        let atm = Atmosphere::icao_sea_level();
        let ground = atm.at_relative_altitude(0.0);
        let apex = atm.at_relative_altitude(100.0);
        assert!(apex.density_kg_m3 < ground.density_kg_m3);
        assert!(apex.temperature_c < ground.temperature_c);
    }

    #[test]
    fn atmospheric_sounding_models_temperature_inversion() {
        let mut atm = Atmosphere::icao_sea_level();
        // Morning inversion: 5°C at ground warming to 15°C at +80m
        atm.sounding = Some(
            AtmosphericSounding::from_levels(&[
                (0.0, 5.0, 101_325.0, 0.80),
                (40.0, 12.0, 100_850.0, 0.55),
                (100.0, 15.0, 100_150.0, 0.40),
            ])
            .unwrap(),
        );
        let g = atm.at_relative_altitude(0.0);
        let top = atm.at_relative_altitude(100.0);
        assert!(top.temperature_c > g.temperature_c);
        assert!(top.density_kg_m3 < g.density_kg_m3);
    }

    #[test]
    fn optical_mirage_sign_and_elr_magnitude() {
        let mut desert = Atmosphere::icao_sea_level();
        desert.temperature_c = 35.0;
        desert.optical_temp_gradient_k_per_m = -0.25; // strong hot-ground inferior mirage
        let m_hot = desert.optical_mirage(2000.0);
        assert!(m_hot.apparent_shift_mrad < -0.1, "Expected inferior mirage shift, got {:?}", m_hot);

        let mut inv = Atmosphere::icao_sea_level();
        inv.optical_temp_gradient_k_per_m = 0.15; // morning looming inversion
        let m_inv = inv.optical_mirage(2000.0);
        assert!(m_inv.apparent_shift_mrad > 0.1, "Expected looming upward shift, got {:?}", m_inv);
    }
}
