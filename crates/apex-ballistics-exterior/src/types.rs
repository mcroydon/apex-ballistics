//! Data structures for launch conditions, solver modes, stability diagnostics, and trajectories.

use apex_ballistics_units::{OdeConfig, Vec3, linear_to_moa, linear_to_mrad};

/// Exterior ballistics physics fidelity mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverMode {
    /// Classic 3DOF point-mass (gravity, zero-yaw drag, 3D wind, Coriolis/Eötvös).
    PointMass3Dof,
    /// NATO STANAG 4355 Modified Point Mass (4DOF): tracks axial spin decay, algebraic yaw of repose,
    /// emergent spin drift, yaw-induced drag, and analytical aerodynamic jump.
    ModifiedPointMass4Dof,
    /// Full Rigid-Body 6DOF in McCoy's non-rolling aeroballistic frame: tracks coupled 3D translation,
    /// pointing axis, transverse angular rates, axial spin, epicyclic nutation/precession,
    /// emergent aerodynamic jump, Magnus force/moment, and transonic limit-cycle yaw.
    RigidBody6Dof,
    /// Full Rolling Asymmetric 6DOF (14 states including roll phase `phi`): resolves CG radial
    /// eccentricity (`cg_offset_m`), rotating aerodynamic trim asymmetry (`trim_moment_cm0`),
    /// roll-yaw resonance, and transonic dispersion blowup.
    RollingAsymmetric6Dof,
}

/// Rifle, sight, and muzzle launch boundary conditions.
#[derive(Debug, Clone, Copy)]
pub struct LaunchConditions {
    /// Muzzle velocity (m/s).
    pub muzzle_velocity_mps: f64,
    /// Barrel rifling twist rate in inches per turn (`+` = right-hand, `-` = left-hand).
    pub twist_inches: f64,
    /// Sight height above bore centerline (m).
    pub sight_height_m: f64,
    /// Zero range along line of sight (m).
    pub zero_range_m: f64,
    /// Look / incline angle above horizontal in degrees (`+` uphill, `-` downhill).
    pub incline_deg: f64,
    /// Rifle cant angle clockwise from vertical in degrees.
    pub cant_deg: f64,
    /// Bore elevation angle relative to line-of-sight (rad). Computed by `solve_zero` / `solve_firing_solution`.
    pub bore_elevation_rad: f64,
    /// Bore windage angle relative to line-of-sight (`+` right, rad).
    pub bore_azimuth_rad: f64,
    /// Scope elevation turret tracking calibration factor (`actual_shift / dialed_shift`; default `1.0`).
    /// E.g., `1.015` means dialing `10.0 MRAD` actually moves the bore `10.15 MRAD`.
    pub scope_elevation_tracking_factor: f64,
    /// Scope windage turret tracking calibration factor (default `1.0`).
    pub scope_windage_tracking_factor: f64,
    /// Optional initial launch tip-off transverse angular rate `[wy_yaw_rate, wz_pitch_rate]` (rad/s)
    /// for 6DOF barrel-harmonics / muzzle-blast coupling.
    pub initial_tipoff_rad_s: Vec3,
    /// Optional initial nose yaw offset relative to bore line (rad) for 6DOF perturbation studies.
    pub initial_yaw_rad: f64,
    /// Initial roll phase angle `phi0` at muzzle exit (rad) for `RollingAsymmetric6Dof`.
    pub initial_roll_phase_rad: f64,
}

impl Default for LaunchConditions {
    fn default() -> Self {
        Self {
            muzzle_velocity_mps: 792.48, // 2600 fps
            twist_inches: 10.0,
            sight_height_m: 0.0381, // 1.5 in
            zero_range_m: 91.44,    // 100 yd
            incline_deg: 0.0,
            cant_deg: 0.0,
            bore_elevation_rad: 0.0,
            bore_azimuth_rad: 0.0,
            scope_elevation_tracking_factor: 1.0,
            scope_windage_tracking_factor: 1.0,
            initial_tipoff_rad_s: Vec3::ZERO,
            initial_yaw_rad: 0.0,
            initial_roll_phase_rad: 0.0,
        }
    }
}

/// Integration and sampling controls for trajectory simulation.
#[derive(Debug, Clone)]
pub struct SolverConfig {
    pub mode: SolverMode,
    /// Maximum downrange distance to simulate (m).
    pub max_range_m: f64,
    /// Range increment for dense-output trajectory table points (m).
    pub sample_step_m: f64,
    /// Maximum flight time safeguard (s).
    pub max_time_s: f64,
    /// Include Earth curvature drop in reported drop relative to line of sight.
    pub include_earth_curvature: bool,
    /// Enable live Reynolds-number skin-friction altitude correction (`Delta_Cd_SF(Re)`).
    pub enable_reynolds_drag: bool,
    /// Adaptive DOPRI5 tolerances.
    pub ode: OdeConfig,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            mode: SolverMode::ModifiedPointMass4Dof,
            max_range_m: 1500.0,
            sample_step_m: 100.0,
            max_time_s: 15.0,
            include_earth_curvature: false,
            enable_reynolds_drag: false,
            ode: OdeConfig::default(),
        }
    }
}

/// Gyroscopic and dynamic aeroballistic stability diagnostics at a point along the flight.
#[derive(Debug, Clone, Copy, Default)]
pub struct StabilityMetrics {
    /// Exact gyroscopic stability factor `Sg = (Ix^2 * p^2) / (2 * rho * It * S * d * CMa * v^2)`.
    pub sg: f64,
    /// Murphy dynamic stability factor `Sd`.
    pub sd: f64,
    /// Murphy stability margin `Sd*(2 - Sd) - 1/Sg` (`> 0` means both fast & slow modes are linearly damped).
    pub murphy_margin: f64,
    /// True if linearly gyroscopically and dynamically stable (`Sg > 1` and `murphy_margin > 0`).
    pub is_dynamically_stable: bool,
}

/// Full flight state recorded at a downrange station.
#[derive(Debug, Clone, Copy)]
pub struct TrajectoryPoint {
    pub range_m: f64,
    pub time_s: f64,
    pub position_m: Vec3,
    pub velocity_mps: Vec3,
    pub speed_mps: f64,
    pub mach: f64,
    pub energy_j: f64,
    pub momentum_ns: f64,
    /// Vertical drop relative to line of sight (m; negative = below LOS).
    pub drop_m: f64,
    /// Horizontal windage / drift relative to line of sight (m; positive = right).
    pub drift_m: f64,
    /// Elevation hold/dial correction to hit zero at this range (MRAD; positive = dial UP).
    pub elevation_mrad: f64,
    /// Elevation hold/dial correction (MOA; positive = dial UP).
    pub elevation_moa: f64,
    /// Windage hold/dial correction (MRAD; positive = impact is RIGHT, dial LEFT).
    pub drift_mrad: f64,
    /// Windage hold/dial correction (MOA).
    pub drift_moa: f64,
    /// Axial spin rate (rad/s).
    pub spin_rad_s: f64,
    /// Total angle of attack / yaw magnitude `alpha_t` (deg).
    pub yaw_deg: f64,
    /// Pitch component of yaw (deg; positive = nose up relative to velocity).
    pub pitch_yaw_deg: f64,
    /// Lateral component of yaw (deg; positive = nose right relative to velocity).
    pub lateral_yaw_deg: f64,
    /// Effective total drag coefficient `Cd = Cd0 + Cd_d2 * sin^2(alpha)`.
    pub cd_total: f64,
    /// Local air density (kg/m^3).
    pub air_density_kg_m3: f64,
    /// Gyroscopic & dynamic stability metrics.
    pub stability: StabilityMetrics,
}

impl TrajectoryPoint {
    pub fn with_angular_holds(mut self) -> Self {
        self.elevation_mrad = linear_to_mrad(-self.drop_m, self.range_m);
        self.elevation_moa = linear_to_moa(-self.drop_m, self.range_m);
        self.drift_mrad = linear_to_mrad(self.drift_m, self.range_m);
        self.drift_moa = linear_to_moa(self.drift_m, self.range_m);
        self
    }
}

/// Complete trajectory simulation result and summary statistics.
#[derive(Debug, Clone)]
pub struct Trajectory {
    pub mode: SolverMode,
    pub points: Vec<TrajectoryPoint>,
    pub apex_height_m: f64,
    pub apex_range_m: f64,
    /// Range where projectile crosses Mach 1.2 (transonic entry), if reached.
    pub transonic_range_m: Option<f64>,
    /// Range where projectile crosses Mach 1.0 (subsonic transition), if reached.
    pub subsonic_range_m: Option<f64>,
    /// Maximum total yaw angle observed along the trajectory (deg).
    pub max_yaw_deg: f64,
    /// Number of accepted adaptive ODE steps taken.
    pub ode_steps: usize,
}

/// Exact bore aiming solution to strike a target at a specified range,
/// adjusted for turret tracking calibration and accompanied by optical mirage shift.
#[derive(Debug, Clone, Copy)]
pub struct FiringSolution {
    pub target_range_m: f64,
    pub zero_bore_elevation_rad: f64,
    pub target_bore_elevation_rad: f64,
    pub target_bore_azimuth_rad: f64,
    /// True geometric scope elevation above zero (MRAD; positive = UP).
    pub dial_elevation_mrad: f64,
    /// True geometric scope elevation above zero (MOA; positive = UP).
    pub dial_elevation_moa: f64,
    /// Turret-tracking-adjusted dial elevation (`dial_elevation / scope_elevation_tracking_factor`).
    pub turret_elevation_mrad: f64,
    /// Scope dial windage (MRAD; `+` aim RIGHT, `-` aim LEFT).
    pub dial_windage_mrad: f64,
    pub dial_windage_moa: f64,
    /// Turret-tracking-adjusted windage dial.
    pub turret_windage_mrad: f64,
    /// Apparent vertical shift of target image due to optical mirage (MRAD; `+` target looks higher).
    pub mirage_apparent_shift_mrad: f64,
    pub impact_point: TrajectoryPoint,
}
