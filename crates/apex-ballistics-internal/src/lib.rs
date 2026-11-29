//! STANAG 4367 lumped-parameter thermodynamic internal ballistics, 12-element tapered barrel FEM,
//! transitional muzzle-plume coupling, and chronograph powder-lot calibration.

pub mod barrel_fem;
pub mod transitional;

pub use barrel_fem::{BarrelFemReport, BarrelProfile, solve_barrel_fem};
pub use transitional::{
    ChronoChargePoint, MuzzleDevice, PowderCalibrationResult, TransitionalReport,
    calibrate_powder_lot, evaluate_transitional_plume,
};

use apex_ballistics_units::{DormandPrince5, OdeConfig, Vec3, grains_to_kg, inches_to_m, pa_to_psi, psi_to_pa};
use core::f64::consts::PI;

/// Propellant thermodynamic and burning-rate characterization (STANAG 4367 parameters).
#[derive(Debug, Clone)]
pub struct PropellantSpec {
    pub name: &'static str,
    /// Propellant impetus / force constant `F = R_g * T_flame` (J/kg; typical rifle powders ~950,000–1,080,000 J/kg).
    pub impetus_j_kg: f64,
    /// Ratio of specific heats `gamma` (typical ~1.22–1.25).
    pub gamma: f64,
    /// Solid propellant density `rho_p` (kg/m^3; typical ~1,580–1,620 kg/m^3).
    pub solid_density_kg_m3: f64,
    /// Noble-Abel gas covolume `eta` (m^3/kg; typical ~0.00095–0.00105 m^3/kg).
    pub covolume_m3_kg: f64,
    /// Vieille burning-rate coefficient `u1` normalized by web half-thickness `e1`: `(u1/e1)` in `s^-1 Pa^-alpha`.
    pub burn_rate_coeff: f64,
    /// Vieille pressure exponent `alpha` (typical ~0.78–0.90).
    pub burn_rate_exponent: f64,
    /// Grain form factor `theta` (`< 0` progressive multi-perf, `0` neutral tubular, `> 0` digressive ball).
    pub form_factor_theta: f64,
    /// Fractional burn-rate sensitivity to propellant temperature `d(ln u1)/dT` (`K^-1`; ~0.0010 extruded temp-stable, ~0.0025 ball).
    pub temp_sensitivity_per_k: f64,
}

impl PropellantSpec {
    /// Representative temperature-stable single-base extruded medium rifle powder (Varget / N140 class).
    pub fn extruded_medium_308() -> Self {
        Self {
            name: "Extruded Medium Rifle (Varget/N140 class)",
            impetus_j_kg: 1_015_000.0,
            gamma: 1.23,
            solid_density_kg_m3: 1590.0,
            covolume_m3_kg: 0.00100,
            burn_rate_coeff: 1.02e-4,
            burn_rate_exponent: 0.84,
            form_factor_theta: -0.15, // slightly progressive perforated tubular
            temp_sensitivity_per_k: 0.0009,
        }
    }

    /// Representative slow-burning magnum extruded rifle powder (H4350 / H1000 class).
    pub fn extruded_slow_magnum() -> Self {
        Self {
            name: "Extruded Slow Magnum (H4350/N565 class)",
            impetus_j_kg: 1_035_000.0,
            gamma: 1.23,
            solid_density_kg_m3: 1600.0,
            covolume_m3_kg: 0.00098,
            burn_rate_coeff: 7.5e-5,
            burn_rate_exponent: 0.85,
            form_factor_theta: -0.20,
            temp_sensitivity_per_k: 0.0010,
        }
    }
}

/// Cartridge, chamber, and barrel physical parameters for internal ballistics simulation.
#[derive(Debug, Clone)]
pub struct InternalLoadConfig {
    pub projectile_mass_kg: f64,
    pub bore_diameter_m: f64,
    /// Effective bullet travel from seated base to muzzle crown (m).
    pub barrel_travel_m: f64,
    /// Total barrel length from bolt face to muzzle crown (m) for OBT & harmonic beam model.
    pub barrel_length_m: f64,
    /// Mean barrel outer diameter (m) for cantilever vibration frequency estimation.
    pub barrel_outer_diameter_m: f64,
    /// Internal usable case volume behind seated bullet base `V0` (m^3; 1 cm^3 = 1e-6 m^3).
    pub usable_case_volume_m3: f64,
    /// Propellant charge mass `m_p` (kg).
    pub charge_mass_kg: f64,
    /// Initial primer ignition pressure (Pa; typical ~10–20 MPa).
    pub primer_pressure_pa: f64,
    /// Shot-start engraving / neck-tension pressure (Pa; typical ~20–35 MPa).
    pub shot_start_pressure_pa: f64,
    /// SAAMI / CIP maximum average pressure limit (Pa) for safety warning flag.
    pub saami_max_pressure_pa: f64,
    /// Ambient / cartridge propellant temperature (°C; reference = 21.0 °C).
    pub ammo_temp_c: f64,
    pub propellant: PropellantSpec,
}

impl InternalLoadConfig {
    /// Classic `.308 Win` 175gr SMK reference load (43.5 gr Varget-class, 24" barrel, SAAMI 62,000 psi).
    pub fn reference_308_175smk() -> Self {
        Self {
            projectile_mass_kg: grains_to_kg(175.0),
            bore_diameter_m: inches_to_m(0.308),
            barrel_travel_m: inches_to_m(22.0),
            barrel_length_m: inches_to_m(24.0),
            barrel_outer_diameter_m: inches_to_m(0.82),
            usable_case_volume_m3: 3.22e-6, // ~3.22 cc usable (.308 Win 56gr H2O minus seated 175gr SMK)
            charge_mass_kg: grains_to_kg(43.5),
            primer_pressure_pa: 12.0e6,
            shot_start_pressure_pa: 28.0e6,
            saami_max_pressure_pa: psi_to_pa(62_000.0),
            ammo_temp_c: 21.0,
            propellant: PropellantSpec::extruded_medium_308(),
        }
    }
}

/// Sample point along the interior ballistic pressure-velocity curve.
#[derive(Debug, Clone, Copy)]
pub struct InternalTracePoint {
    pub time_ms: f64,
    pub travel_m: f64,
    pub velocity_mps: f64,
    pub chamber_pressure_pa: f64,
    pub base_pressure_pa: f64,
    pub burn_fraction: f64,
}

/// Barrel harmonic & Optimal Barrel Time (OBT) analysis coupled to 6DOF launch conditions.
#[derive(Debug, Clone, Copy)]
pub struct BarrelHarmonicsReport {
    /// Actual projectile barrel transit time from shot-start to muzzle exit (ms).
    pub barrel_time_ms: f64,
    /// Nearest Chris Long acoustic OBT node (ms).
    pub nearest_obt_node_ms: f64,
    /// Timing offset from nearest OBT node (ms; closer to 0 = tighter vertical node).
    pub obt_offset_ms: f64,
    /// Estimated 1st bending-mode fundamental cantilever frequency of the barrel (Hz).
    pub fundamental_freq_hz: f64,
    /// Estimated muzzle launch tip-off angular rate vector (rad/s) for 6DOF coupling.
    pub estimated_tipoff_rad_s: Vec3,
}

/// Full output of the STANAG 4367 internal ballistics & harmonics solver.
#[derive(Debug, Clone)]
pub struct InternalBallisticsResult {
    pub muzzle_velocity_mps: f64,
    pub peak_pressure_pa: f64,
    pub peak_pressure_psi: f64,
    pub peak_pressure_time_ms: f64,
    pub muzzle_pressure_pa: f64,
    pub burn_completion_pct: f64,
    pub case_fill_ratio_pct: f64,
    pub exceeds_saami_limit: bool,
    pub harmonics: BarrelHarmonicsReport,
    pub trace: Vec<InternalTracePoint>,
}

/// Simulate the complete STANAG 4367 internal ballistic cycle from ignition to muzzle exit.
pub fn simulate_internal_ballistics(cfg: &InternalLoadConfig) -> InternalBallisticsResult {
    let area = 0.25 * PI * cfg.bore_diameter_m * cfg.bore_diameter_m;
    let mp = cfg.charge_mass_kg;
    let m_proj = cfg.projectile_mass_kg;
    // Effective inertial mass with Lagrange gas kinetic energy + bore friction/heat loss factor (~1.04)
    let m_eff = 1.04 * m_proj + mp / 3.0;
    let prop = &cfg.propellant;

    // Temperature-adjusted burn rate
    let temp_mult = (prop.temp_sensitivity_per_k * (cfg.ammo_temp_c - 21.0)).exp();
    let u1_eff = prop.burn_rate_coeff * temp_mult;

    // Case fill ratio (bulk density ~0.60 * solid density for extruded powder)
    let bulk_vol = mp / (0.60 * prop.solid_density_kg_m3);
    let fill_ratio_pct = 100.0 * bulk_vol / cfg.usable_case_volume_m3.max(1e-9);

    // Helper: evaluate chamber pressure P_c and projectile base pressure P_b from state [x, v, z]
    let pressures = |x: f64, v: f64, z_raw: f64| -> (f64, f64) {
        let z = z_raw.clamp(0.0, 1.0);
        // Free volume: V_free = V0 + A*x - (1-z)*m_p/rho_p - z*m_p*eta
        let v_free = (cfg.usable_case_volume_m3 + area * x
            - (1.0 - z) * mp / prop.solid_density_kg_m3
            - z * mp * prop.covolume_m3_kg)
            .max(1e-8);
        // Energy balance (STANAG 4367): P_mean * V_free = m_p * z * F - 0.5*(gamma-1)*m_eff*v^2 - heat_loss
        // (~8% barrel wall heat loss during bore transit)
        let e_gas =
            0.92 * mp * z * prop.impetus_j_kg - 0.5 * (prop.gamma - 1.0) * m_eff * v * v;
        let p_mean = (cfg.primer_pressure_pa + e_gas / v_free).max(cfg.primer_pressure_pa);

        // Lagrange gradient ratio: P_base = P_mean / (1 + mp / (3 * m_proj)), P_breech = P_base * (1 + mp / (2 * m_proj))
        let lagrange_base = 1.0 + mp / (3.0 * m_proj);
        let p_base = p_mean / lagrange_base;
        let p_chamber = p_base * (1.0 + mp / (2.0 * m_proj));
        (p_chamber, p_base)
    };

    // State y = [travel x (m), velocity v (m/s), burn_fraction z in [0, 1]]
    let y0 = [0.0, 0.0, 0.005];
    let mut rhs = |_t: f64, y: &[f64; 3]| -> [f64; 3] {
        let x = y[0].max(0.0);
        let v = y[1].max(0.0);
        let z = y[2].clamp(0.0, 1.0);
        let (p_chamber, p_base) = pressures(x, v, z);

        // Vieille burning rate with grain form function phi(z) = (1 + theta) - 2*theta*z (clamped positive)
        let dz_dt = if z < 1.0 {
            let phi = ((1.0 + prop.form_factor_theta) - 2.0 * prop.form_factor_theta * z).max(0.1);
            let p_mean = 0.5 * (p_chamber + p_base);
            u1_eff * phi * p_mean.powf(prop.burn_rate_exponent)
        } else {
            0.0
        };

        // Projectile acceleration after shot-start engraving pressure is overcome
        let p_res = if x < 0.005 {
            cfg.shot_start_pressure_pa * (1.0 - x / 0.005) + 4.0e6
        } else {
            4.0e6 // steady rifling bore friction (~580 psi)
        };
        let dv_dt = if v > 0.0 || p_base > cfg.shot_start_pressure_pa {
            (area * (p_base - p_res).max(0.0)) / m_eff
        } else {
            0.0
        };

        [v, dv_dt, dz_dt]
    };

    let ode_cfg = OdeConfig {
        rtol: 1e-8,
        atol: 1e-10,
        initial_step: 2e-6,
        min_step: 1e-9,
        max_step: 2.5e-5,
        max_steps: 50_000,
    };
    let mut solver = DormandPrince5::new(0.0, y0, ode_cfg);

    let mut trace = Vec::with_capacity(128);
    let mut peak_p = 0.0_f64;
    let mut peak_t_ms = 0.0_f64;
    let mut exit_state = y0;
    let mut exit_t = 0.0_f64;
    let mut shot_start_t = None;

    while let Some(step) = solver.step(&mut rhs, 0.005) {
        let y = step.y1;
        let (pc, pb) = pressures(y[0], y[1], y[2]);
        if shot_start_t.is_none() && y[1] > 0.5 {
            shot_start_t = Some(step.t1);
        }
        if pc > peak_p {
            peak_p = pc;
            peak_t_ms = step.t1 * 1000.0;
        }
        trace.push(InternalTracePoint {
            time_ms: step.t1 * 1000.0,
            travel_m: y[0],
            velocity_mps: y[1],
            chamber_pressure_pa: pc,
            base_pressure_pa: pb,
            burn_fraction: y[2].clamp(0.0, 1.0),
        });

        if y[0] >= cfg.barrel_travel_m {
            if let Some((t_hit, y_hit)) = step.find_event(|s| s[0] - cfg.barrel_travel_m, 1e-7) {
                exit_t = t_hit;
                exit_state = y_hit;
            } else {
                exit_t = step.t1;
                exit_state = y;
            }
            break;
        }
    }

    let (_pc_muzzle, pb_muzzle) = pressures(exit_state[0], exit_state[1], exit_state[2]);
    let barrel_time_ms = (exit_t - shot_start_t.unwrap_or(0.0)) * 1000.0;
    let harmonics = analyze_barrel_harmonics(cfg, barrel_time_ms);

    InternalBallisticsResult {
        muzzle_velocity_mps: exit_state[1],
        peak_pressure_pa: peak_p,
        peak_pressure_psi: pa_to_psi(peak_p),
        peak_pressure_time_ms: peak_t_ms,
        muzzle_pressure_pa: pb_muzzle,
        burn_completion_pct: 100.0 * exit_state[2].clamp(0.0, 1.0),
        case_fill_ratio_pct: fill_ratio_pct,
        exceeds_saami_limit: peak_p > cfg.saami_max_pressure_pa,
        harmonics,
        trace,
    }
}

/// Compute Chris Long acoustic OBT nodes and 1st-mode Euler-Bernoulli cantilever barrel vibration
/// to estimate 6DOF launch tip-off rate.
fn analyze_barrel_harmonics(cfg: &InternalLoadConfig, barrel_time_ms: f64) -> BarrelHarmonicsReport {
    // Longitudinal acoustic wave speed in 4140/416R rifle steel ≈ 5,150 m/s
    // Round-trip acoustic wave period T_ac = 2 * L / c_steel; quiet muzzle nodes at (k + 0.5) * T_ac
    const C_STEEL_MPS: f64 = 5150.0;
    let t_round_ms = (2.0 * cfg.barrel_length_m / C_STEEL_MPS) * 1000.0;
    let mut best_node = 0.5 * t_round_ms;
    let mut best_err = (barrel_time_ms - best_node).abs();
    for k in 0..12 {
        let node = (k as f64 + 0.5) * t_round_ms;
        let err = (barrel_time_ms - node).abs();
        if err < best_err {
            best_err = err;
            best_node = node;
        }
    }

    // Euler-Bernoulli 1st bending mode for hollow steel tube (E = 205 GPa, rho = 7850 kg/m^3)
    const E_STEEL: f64 = 205.0e9;
    const RHO_STEEL: f64 = 7850.0;
    let ro = 0.5 * cfg.barrel_outer_diameter_m;
    let ri = 0.5 * cfg.bore_diameter_m;
    let i_area = 0.25 * PI * (ro.powi(4) - ri.powi(4)).max(1e-12);
    let a_metal = PI * (ro * ro - ri * ri).max(1e-9);
    // 1st cantilever eigenvalue lambda_1 = 1.8751
    let freq_hz = (1.8751_f64.powi(2) / (2.0 * PI * cfg.barrel_length_m.powi(2)))
        * (E_STEEL * i_area / (RHO_STEEL * a_metal)).sqrt();

    // Small harmonic muzzle angular rate scaled by phase relative to vibration antinode
    let phase = 2.0 * PI * freq_hz * (barrel_time_ms / 1000.0);
    let tipoff_pitch = 0.35 * phase.sin(); // rad/s (typical ~0.1-0.4 rad/s muzzle whip)

    BarrelHarmonicsReport {
        barrel_time_ms,
        nearest_obt_node_ms: best_node,
        obt_offset_ms: barrel_time_ms - best_node,
        fundamental_freq_hz: freq_hz,
        estimated_tipoff_rad_s: Vec3::new(0.0, 0.0, tipoff_pitch),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_ballistics_units::mps_to_fps;

    #[test]
    fn reference_308_load_produces_realistic_pressure_and_mv() {
        let cfg = InternalLoadConfig::reference_308_175smk();
        let res = simulate_internal_ballistics(&cfg);
        let mv_fps = mps_to_fps(res.muzzle_velocity_mps);
        assert!(
            (2400.0..=2850.0).contains(&mv_fps),
            "Unexpected .308 MV: {mv_fps:.1} fps"
        );
        assert!(
            (42_000.0..=64_000.0).contains(&res.peak_pressure_psi),
            "Unexpected .308 peak pressure: {:.0} psi",
            res.peak_pressure_psi
        );
        assert!(res.burn_completion_pct > 90.0);
        assert!(
            (0.8..=1.8).contains(&res.harmonics.barrel_time_ms),
            "Unexpected barrel time: {:.3} ms",
            res.harmonics.barrel_time_ms
        );
    }

    #[test]
    fn hotter_ammo_increases_pressure_and_velocity() {
        let mut cold = InternalLoadConfig::reference_308_175smk();
        cold.ammo_temp_c = 0.0;
        let mut hot = InternalLoadConfig::reference_308_175smk();
        hot.ammo_temp_c = 40.0;
        let r_cold = simulate_internal_ballistics(&cold);
        let r_hot = simulate_internal_ballistics(&hot);
        assert!(r_hot.muzzle_velocity_mps > r_cold.muzzle_velocity_mps);
        assert!(r_hot.peak_pressure_psi > r_cold.peak_pressure_psi);
    }
}
