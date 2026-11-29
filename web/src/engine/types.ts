export type SolverModeId = '3dof' | '4dof' | '6dof' | 'rolling6dof';
export type WindModeId = 'uniform' | 'canyon' | 'multizone';

export interface PresetSpec {
  id: string;
  label: string;
  tier: string;
  mv_fps: number;
  twist_in: number;
  sight_height_in: number;
  mass_gr: number;
  caliber_in: number;
  length_in: number;
  ix_gcm2: number;
  it_gcm2: number;
  notes: string;
}

export interface TrajectoryPoint {
  yd: number;
  vel_fps: number;
  mach: number;
  energy_ftlb: number;
  drop_in: number;
  elev_mrad: number;
  turret_mrad: number;
  elev_moa: number;
  drift_in: number;
  drift_mrad: number;
  drift_moa: number;
  tof_s: number;
  yaw_deg: number;
  pitch_yaw_deg: number;
  lat_yaw_deg: number;
  spin_krpm: number;
  sg: number;
  sd: number;
  murphy: number;
  stable: boolean;
  cd: number;
}

export interface SolveResult {
  label: string;
  mode: string;
  tier: string;
  ode_steps: number;
  air_density: number;
  speed_of_sound_mps: number;
  density_altitude_ft: number;
  zero_elev_mrad: number;
  zero_wind_mrad: number;
  apex_in: number;
  apex_yd: number;
  max_yaw_deg: number;
  mirage_mrad: number;
  mirage_in: number;
  transonic_yd: number | null;
  subsonic_yd: number | null;
  sens_mv_in_per_10fps: number;
  sens_drag_in_per_pct: number;
  points: TrajectoryPoint[];
  elapsedMs?: number;
}

export interface CompareSolverRow {
  name: string;
  drop_in: number;
  elev_mrad: number;
  drift_in: number;
  drift_mrad: number;
  vel_fps: number;
  tof_s: number;
  max_yaw_deg: number;
  ode_steps: number;
}

export interface CompareResult {
  label: string;
  max_yd: number;
  solvers: CompareSolverRow[];
  elapsedMs?: number;
}

export interface WezErrorRow {
  source: string;
  sigma_v_in: number;
  sigma_h_in: number;
  share_pct: number;
}

export interface WezResult {
  label: string;
  range_yd: number;
  target_in: number;
  samples: number;
  hits: number;
  p_hit_pct: number;
  sigma_v_in: number;
  sigma_h_in: number;
  cep50_in: number;
  error_budget: WezErrorRow[];
  scatter: [number, number, number][]; // [dz_in, dy_in, hit(0|1)]
  elapsedMs?: number;
}

export interface InternalTracePoint {
  t_ms: number;
  travel_in: number;
  vel_fps: number;
  psi: number;
  burn_pct: number;
}

export interface InternalResult {
  propellant: string;
  device: string;
  crown_mv_fps: number;
  plume_mv_fps: number;
  plume_boost_fps: number;
  gas_jet_fps: number;
  peak_psi: number;
  peak_time_ms: number;
  muzzle_psi: number;
  saami_limit_psi: number;
  exceeds_saami: boolean;
  burnout_pct: number;
  fill_pct: number;
  barrel_time_ms: number;
  obt_node_ms: number;
  obt_offset_ms: number;
  mode1_hz: number;
  mode2_hz: number;
  droop_in: number;
  suppressor_poi_mrad: number;
  tipoff_rad_s: number;
  trace: InternalTracePoint[];
  elapsedMs?: number;
}

export interface TerminalResult {
  label: string;
  range_yd: number;
  vel_fps: number;
  mach: number;
  energy_ftlb: number;
  energy_j: number;
  reliable_expansion: boolean;
  gel_pen_in: number;
  gel_pen_cm: number;
  peak_dedx_j_cm: number;
  temp_cav_cm3: number;
  max_cav_dia_cm: number;
  momentum_ns: number;
  v50_fps: number;
  likely_perforates: boolean;
  ar500_pitting_risk: boolean;
}

export interface FieldToolsResult {
  label: string;
  mover: {
    intercept_yd: number;
    tof_s: number;
    lead_in: number;
    lead_mrad: number;
    lead_moa: number;
    elev_mrad: number;
  };
  danger_space: {
    near_yd: number;
    far_yd: number;
    total_yd: number;
  };
  mpbr: {
    zero_yd: number;
    mpbr_yd: number;
    max_rise_in: number;
  };
}

export interface SurrogateCurvePoint {
  mach: number;
  mcdrag: number;
  pinn_cd: number;
  g7_cd: number;
  gp_cd: number;
  gp_sigma: number;
  cd_head: number;
  cd_sf: number;
  cd_bt: number;
  cd_base: number;
  cl_a: number;
  cm_a: number;
  cm_q: number;
  cm_pa: number;
}

export interface SurrogateResult {
  net_label: string;
  hidden: number;
  bt_deg: number;
  curves: SurrogateCurvePoint[];
  elapsedMs?: number;
}

export interface TruingResult {
  iterations: number;
  rmse_before_in: number;
  rmse_after_in: number;
  mv_fit_fps: number;
  mv_sigma_fps: number;
  mv_truth_fps: number;
  temp_fit: number;
  temp_sigma: number;
  temp_truth: number;
  tracking_fit: number;
  tracking_sigma: number;
  tracking_truth: number;
  aff_fit: number;
  aff_sigma: number;
  aff_truth: number;
  powder_rmse_before_fps: number;
  powder_rmse_after_fps: number;
  powder_iters: number;
  elapsedMs?: number;
}

export interface ShotParams {
  preset: string;
  mode: SolverModeId;
  mv_fps: number;
  twist: number;
  sight_height_in: number;
  zero_yd: number;
  max_yd: number;
  step_yd: number;
  wind_mph: number;
  wind_clock: number;
  wind_mode: WindModeId;
  canyon_depth_m: number;
  temp_f: number;
  pressure_inhg: number;
  rh_pct: number;
  coriolis: boolean;
  lat_deg: number;
  azim_deg: number;
  incline_deg: number;
  cant_deg: number;
  scope_tracking: number;
  mirage_grad: number;
  reynolds: boolean;
  curved_earth: boolean;
  curvature: boolean;
  aff: number;
  dsf: number;
  cg_offset_in: number;
  trim_cm0: number;
  roll_deg: number;
  // Custom projectile overrides when preset === 'custom'
  mass_gr: number;
  caliber_in: number;
  length_in: number;
  bc: number;
  drag_fn: 'g7' | 'g1';
  use_pinn: boolean;
}
