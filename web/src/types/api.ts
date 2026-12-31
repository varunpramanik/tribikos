export type EngineName = "mojo" | "python";

export type ScalingStatus = "SAFE" | "WARNING" | "CRITICAL_GYPSUM_SCALE";

export type SolverStatusLabel =
  | "INFEASIBLE_OR_NONCONVERGED"
  | "OK"
  | "DORMANT_OR_BPE_CHOKED";

export type CenterRayAlignmentRegime =
  | "ALWAYS_INSIDE_CONE"
  | "SOMETIMES_INSIDE_CONE"
  | "OUTSIDE_CONE_THROUGHOUT";

export type OpticalTrackingMode = 0 | 1;

export const RHO_DISTILLATE_REF_KG_M3 = 998.2336;
export const T_REF_K = 273.15;
export const U_WALL_FILMWISE_W_M2_K = 2200.0;
export const U_WALL_DROPWISE_W_M2_K = 5200.0;

export interface ActiveROMSummary {
  revision: number;
  sha256_short: string;
  format_version: number;
  description: string;
  t_n_pitch_s: number;
  damping_zeta: number;
  period_min_s: number;
  period_max_s: number;
  num_points: number;
}

export interface HydrodynamicROM {
  format_version: number;
  description: string;
  t_n_pitch_s: number;
  damping_zeta: number;
  period_grid_s: number[];
  rao_pitch: number[];
}

export interface ROMStatusResponse {
  active: boolean;
  summary: ActiveROMSummary | null;
  rom: HydrodynamicROM | null;
}

export interface HealthResponse {
  status: "ok";
  mojo_available: boolean;
  default_engine: EngineName;
  physical_cores_default: number;
  ffi_abi_version: number;
  version: string;
  author: string;
  active_rom: ActiveROMSummary | null;
}

export interface SimulationConfig {
  aperture_area_m2: number;
  concentration_ratio: number;
  n_stages: number;
  u_wall_w_m2_k: number;
  a_wall_m2: number;
  u_hull_0_w_m2_k: number;
  k_wave_hull: number;
  u_hull_override_w_m2_k: number | null;
  a_hull_m2: number;
  t_sea_k: number;
  s_sea_kg_kg: number;
  t_amb_k: number;
  recovery_ratio: number;
  holdup_mass_1_kg: number;
  u_win_w_m2_k: number;
  ua_shell_w_k: number;
  tau_clean: number;
  tau_spray: number;
  alpha_vol: number;
  sigma_beam_rad: number;
  hs_m: number;
  tp_s: number;
  damping_zeta: number;
  t_n_pitch_s: number;
  theta_max_override_rad: number | null;
  optical_tracking_mode: OpticalTrackingMode;
  latitude_deg: number;
  day_of_year: number;
  peak_dni_w_m2: number;
  peak_dhi_w_m2: number;
}

export interface PresetItem {
  id: string;
  label: string;
  description: string;
  config: SimulationConfig;
}

export interface PresetsResponse {
  presets: PresetItem[];
}

export interface SimulationKPIs {
  is_partial: boolean;
  audit_passed: boolean | null;
  m_distillate_total_kg: number | null;
  gor: number | null;
  t_k_1_peak: number;
  s_max_kg_kg: number;
  q_solar_total_j: number | null;
  q_loss_1_total_j: number | null;
  q_hull_total_j: number | null;
  exergy_thermal_in_total_j: number | null;
  residual_water_mass: number | null;
  residual_salt_mass: number | null;
  residual_energy: number | null;
  solver_status_code: number;
  solver_status_label: SolverStatusLabel;
  ffi_abi_version_echo: number;
  yield_liters: number | null;
  specific_yield_l_m2: number | null;
  yield_liters_day: number | null;
  specific_yield_l_m2_day: number | null;
  specific_thermal_energy_kwh_m3: number | null;
  t_1_peak_c: number;
  s_max_g_kg: number;
  scaling_status: ScalingStatus;
  run_wide_min_scaling_margin_k: number;
  sampled_min_scaling_margin_k: number | null;
  limiting_stage_index: number;
  alkaline_scale_advisory: boolean;
  near_scaling_threshold: boolean;
}

export interface DiurnalTelemetry {
  time_s: number[];
  time_hours: number[];
  dni_w_m2: number[];
  dhi_w_m2: number[];
  solar_zenith_deg: number[];
  t_1_c: Array<number | null>;
  t_crit_stage1_hemi_c: Array<number | null>;
  t_crit_alkaline_c: number;
  s_1_g_kg: Array<number | null>;
  distillate_rate_l_hr: Array<number | null>;
  q_solar_w: Array<number | null>;
  q_loss_1_w: Array<number | null>;
  q_hull_w: Array<number | null>;
  sampled_min_scaling_margin_k_series: Array<number | null>;
  step_status_code: number[];
}

export interface StageWaterfallItem {
  stage_index: number;
  t_k_peak: number;
  t_c_peak: number;
  t_v_k_peak: number;
  t_v_c_peak: number;
  bpe_peak_k: number;
  salinity_peak_kg_kg: number;
  salinity_peak_g_kg: number;
  t_crit_peak_c: number;
  run_wide_min_scaling_margin_k: number;
  stage_scaling_status: ScalingStatus;
  alkaline_scale_advisory: boolean;
  m_distillate_kg: number | null;
  yield_liters: number | null;
  yield_liters_day: number | null;
  q_wall_in_peak_w: number;
  q_condense_out_peak_w: number;
  prescribed_area_m2: number;
  condenser_surface: "interstage_wall" | "hull_condenser";
  peak_wall_heat_flux_w_m2: number;
  peak_condense_out_heat_flux_w_m2: number;
  equiv_area_at_10kw_m2: number;
}

export interface StageCascadeWaterfall {
  is_partial: boolean;
  k_peak: number | null;
  t_peak_s: number | null;
  t_peak_hours: number | null;
  a_wall_m2: number;
  a_hull_m2: number;
  u_wall_w_m2_k: number;
  u_hull_eff_w_m2_k: number;
  q_hull_peak_w: number | null;
  reference_heat_flux_w_m2: number;
  stages: StageWaterfallItem[];
}

export interface EnergyExergyBreakdown {
  is_partial: boolean;
  energy_balance_closed: boolean;
  exergy_loss_1_available: boolean;
  e_ap_inc_j: number | null;
  e_loss_opt_j: number | null;
  q_solar_total_j: number | null;
  q_loss_1_total_j: number | null;
  q_hull_total_j: number | null;
  delta_h_streams_net_j: number | null;
  delta_h_1_j: number | null;
  exergy_thermal_in_j: number | null;
  exergy_loss_1_j: number | null;
  w_min_sep_j_kg: number;
  w_rev_bench_j: number | null;
  exergy_unalloc_j: number | null;
}

export interface OpticsWaveTelemetry {
  u_hull_eff_w_m2_k: number;
  theta_accept_rad: number;
  theta_accept_deg: number;
  theta_max_rad: number;
  theta_max_deg: number;
  reference_time_s: number;
  reference_time_hours: number;
  reference_label: string;
  reference_solar_zenith_rad: number;
  reference_solar_zenith_deg: number;
  pointing_bias_rad: number;
  pointing_bias_deg: number;
  pointing_error_min_rad: number;
  pointing_error_min_deg: number;
  pointing_error_max_rad: number;
  pointing_error_max_deg: number;
  center_ray_alignment_regime: CenterRayAlignmentRegime;
  wave_averaged_capture_noon: number;
  focal_spill_warning: boolean;
  active_rom_summary: ActiveROMSummary | null;
}

export interface SimulateRequest {
  config: SimulationConfig;
  engine?: EngineName | null;
  dt_s?: number;
  duration_s?: number;
}

export interface SimulateResponse {
  engine: EngineName;
  solve_time_ms: number;
  rho_distillate_ref_kg_m3: number;
  horizon_duration_s: number;
  completed_duration_s: number | null;
  is_standard_24h: boolean;
  run_completed: boolean;
  last_valid_step_index: number | null;
  last_valid_time_s: number | null;
  last_valid_time_hours: number | null;
  first_failed_step_index: number | null;
  first_failed_time_s: number | null;
  first_failed_time_hours: number | null;
  config: SimulationConfig;
  kpis: SimulationKPIs;
  diurnal: DiurnalTelemetry;
  stage_waterfall: StageCascadeWaterfall;
  energy_exergy: EnergyExergyBreakdown;
  optics_wave: OpticsWaveTelemetry;
}

export interface SweepRequest {
  config: SimulationConfig;
  stages?: number[];
  concentrations?: number[];
  engine?: EngineName | null;
  dt_s?: number;
  duration_s?: number;
  num_workers?: number;
}

export interface SweepResponse {
  engine: EngineName;
  solve_time_ms: number;
  num_workers_used: number;
  grid_cells: number;
  horizon_duration_s: number;
  is_standard_24h: boolean;
  infeasible_cell_count: number;
  stages: number[];
  concentrations: number[];
  aperture_area_m2: number;
  rho_distillate_ref_kg_m3: number;
  m_distillate_kg: Array<Array<number | null>>;
  gor: Array<Array<number | null>>;
  t_k_1_peak: Array<Array<number | null>>;
  min_scaling_margin_k: Array<Array<number | null>>;
  cell_status_code: number[][];
  yield_liters: Array<Array<number | null>>;
  specific_yield_l_m2: Array<Array<number | null>>;
  yield_liters_day: Array<Array<number | null>>;
  specific_yield_l_m2_day: Array<Array<number | null>>;
  t_1_peak_c: Array<Array<number | null>>;
  active_rom_summary: ActiveROMSummary | null;
}
