//! Physical constants and exact unit conversions between SI and imperial/ballistic units.

use core::f64::consts::PI;

// --- Fundamental & Geodetic Constants ---

/// Standard gravitational acceleration (m/s^2)
pub const G0: f64 = 9.80665;
/// WGS-84 Earth mean equatorial radius (m)
pub const EARTH_RADIUS_EQUATORIAL_M: f64 = 6_378_137.0;
/// WGS-84 Earth mean volumetric radius (m)
pub const EARTH_RADIUS_MEAN_M: f64 = 6_371_008.8;
/// Earth sidereal angular rotation rate (rad/s)
pub const EARTH_OMEGA_RAD_S: f64 = 7.292_115_0e-5;

// --- Length Conversions ---

pub const METERS_PER_INCH: f64 = 0.0254;
pub const METERS_PER_FOOT: f64 = 0.3048;
pub const METERS_PER_YARD: f64 = 0.9144;
pub const METERS_PER_MILE: f64 = 1609.344;

#[inline]
pub fn inches_to_m(inches: f64) -> f64 {
    inches * METERS_PER_INCH
}
#[inline]
pub fn m_to_inches(m: f64) -> f64 {
    m / METERS_PER_INCH
}
#[inline]
pub fn feet_to_m(ft: f64) -> f64 {
    ft * METERS_PER_FOOT
}
#[inline]
pub fn m_to_feet(m: f64) -> f64 {
    m / METERS_PER_FOOT
}
#[inline]
pub fn yards_to_m(yd: f64) -> f64 {
    yd * METERS_PER_YARD
}
#[inline]
pub fn m_to_yards(m: f64) -> f64 {
    m / METERS_PER_YARD
}

// --- Mass Conversions ---

/// Exact kilograms per pound-mass (avoirdupois)
pub const KG_PER_LB: f64 = 0.453_592_37;
/// Exact grains per pound-mass
pub const GRAINS_PER_LB: f64 = 7000.0;
/// Exact kilograms per grain
pub const KG_PER_GRAIN: f64 = KG_PER_LB / GRAINS_PER_LB;

#[inline]
pub fn grains_to_kg(gr: f64) -> f64 {
    gr * KG_PER_GRAIN
}
#[inline]
pub fn kg_to_grains(kg: f64) -> f64 {
    kg / KG_PER_GRAIN
}
#[inline]
pub fn lb_to_kg(lb: f64) -> f64 {
    lb * KG_PER_LB
}
#[inline]
pub fn kg_to_lb(kg: f64) -> f64 {
    kg / KG_PER_LB
}

// --- Velocity Conversions ---

#[inline]
pub fn fps_to_mps(fps: f64) -> f64 {
    fps * METERS_PER_FOOT
}
#[inline]
pub fn mps_to_fps(mps: f64) -> f64 {
    mps / METERS_PER_FOOT
}
#[inline]
pub fn mph_to_mps(mph: f64) -> f64 {
    mph * (METERS_PER_MILE / 3600.0)
}
#[inline]
pub fn mps_to_mph(mps: f64) -> f64 {
    mps / (METERS_PER_MILE / 3600.0)
}

// --- Angle Conversions ---

/// Radians per true Minute of Angle (1/60 degree)
pub const RAD_PER_MOA: f64 = PI / (180.0 * 60.0);
/// Radians per milliradian (MRAD / MIL, true 1/1000 rad)
pub const RAD_PER_MRAD: f64 = 1.0e-3;
/// Radians per degree
pub const RAD_PER_DEG: f64 = PI / 180.0;

#[inline]
pub fn deg_to_rad(deg: f64) -> f64 {
    deg * RAD_PER_DEG
}
#[inline]
pub fn rad_to_deg(rad: f64) -> f64 {
    rad / RAD_PER_DEG
}
#[inline]
pub fn moa_to_rad(moa: f64) -> f64 {
    moa * RAD_PER_MOA
}
#[inline]
pub fn rad_to_moa(rad: f64) -> f64 {
    rad / RAD_PER_MOA
}
#[inline]
pub fn mrad_to_rad(mrad: f64) -> f64 {
    mrad * RAD_PER_MRAD
}
#[inline]
pub fn rad_to_mrad(rad: f64) -> f64 {
    rad / RAD_PER_MRAD
}

/// Convert linear deflection `offset` at `range` into true MOA (exact `atan2`).
#[inline]
pub fn linear_to_moa(offset_m: f64, range_m: f64) -> f64 {
    if range_m.abs() < 1e-12 {
        0.0
    } else {
        rad_to_moa(offset_m.atan2(range_m))
    }
}

/// Convert linear deflection `offset` at `range` into true MRAD (exact `atan2`).
#[inline]
pub fn linear_to_mrad(offset_m: f64, range_m: f64) -> f64 {
    if range_m.abs() < 1e-12 {
        0.0
    } else {
        rad_to_mrad(offset_m.atan2(range_m))
    }
}

// --- Temperature & Pressure Conversions ---

#[inline]
pub fn c_to_k(c: f64) -> f64 {
    c + 273.15
}
#[inline]
pub fn k_to_c(k: f64) -> f64 {
    k - 273.15
}
#[inline]
pub fn f_to_c(f: f64) -> f64 {
    (f - 32.0) * (5.0 / 9.0)
}
#[inline]
pub fn c_to_f(c: f64) -> f64 {
    c * (9.0 / 5.0) + 32.0
}
#[inline]
pub fn f_to_k(f: f64) -> f64 {
    c_to_k(f_to_c(f))
}

/// Pascals per inch of mercury (at 0°C, standard aerospace/ballistics definition)
pub const PA_PER_INHG: f64 = 3386.388_640_341;
/// Pascals per hectopascal / millibar
pub const PA_PER_HPA: f64 = 100.0;
/// Pascals per psi
pub const PA_PER_PSI: f64 = 6894.757_293_168;

#[inline]
pub fn inhg_to_pa(inhg: f64) -> f64 {
    inhg * PA_PER_INHG
}
#[inline]
pub fn pa_to_inhg(pa: f64) -> f64 {
    pa / PA_PER_INHG
}
#[inline]
pub fn hpa_to_pa(hpa: f64) -> f64 {
    hpa * PA_PER_HPA
}
#[inline]
pub fn pa_to_hpa(pa: f64) -> f64 {
    pa / PA_PER_HPA
}
#[inline]
pub fn psi_to_pa(psi: f64) -> f64 {
    psi * PA_PER_PSI
}
#[inline]
pub fn pa_to_psi(pa: f64) -> f64 {
    pa / PA_PER_PSI
}

// --- Energy & Ballistic Coefficient Conversions ---

/// Exact conversion factor from lb/in^2 (imperial BC/SD) to kg/m^2 (SI)
pub const KG_M2_PER_LB_IN2: f64 = KG_PER_LB / (METERS_PER_INCH * METERS_PER_INCH);

/// Joules per foot-pound
pub const JOULES_PER_FTLB: f64 = 1.355_817_948_331_400_4;

#[inline]
pub fn bc_imp_to_si(bc_lb_in2: f64) -> f64 {
    bc_lb_in2 * KG_M2_PER_LB_IN2
}
#[inline]
pub fn bc_si_to_imp(bc_kg_m2: f64) -> f64 {
    bc_kg_m2 / KG_M2_PER_LB_IN2
}
#[inline]
pub fn joules_to_ftlb(j: f64) -> f64 {
    j / JOULES_PER_FTLB
}
#[inline]
pub fn ftlb_to_joules(ftlb: f64) -> f64 {
    ftlb * JOULES_PER_FTLB
}

/// Convert barrel twist (inches per turn, positive = right-hand, negative = left-hand)
/// and muzzle velocity (m/s) into axial spin rate `p0` (rad/s).
#[inline]
pub fn twist_inches_to_spin_rad_s(twist_inches: f64, mv_mps: f64) -> f64 {
    if twist_inches.abs() < 1e-12 {
        0.0
    } else {
        let twist_m = inches_to_m(twist_inches);
        (2.0 * PI * mv_mps) / twist_m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_roundtrips() {
        assert!((m_to_yards(yards_to_m(1000.0)) - 1000.0).abs() < 1e-12);
        assert!((kg_to_grains(grains_to_kg(175.0)) - 175.0).abs() < 1e-12);
        assert!((mps_to_fps(fps_to_mps(2600.0)) - 2600.0).abs() < 1e-12);
        assert!((pa_to_inhg(inhg_to_pa(29.92)) - 29.92).abs() < 1e-12);
        assert!((bc_imp_to_si(1.0) - 703.069_579_64).abs() < 1e-6);
        assert!((f_to_c(59.0) - 15.0).abs() < 1e-12);
    }

    #[test]
    fn spin_rate_sanity() {
        // 2600 fps in a 1:10" twist -> 2600 * 12 / 10 = 3120 rev/s = 187,200 RPM
        let p = twist_inches_to_spin_rad_s(10.0, fps_to_mps(2600.0));
        let rps = p / (2.0 * PI);
        assert!((rps - 3120.0).abs() < 1e-6);
    }
}
