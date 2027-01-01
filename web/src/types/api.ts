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

export type FeasibilityVerdict = "PASS" | "FAIL" | "UNDETERMINED" | "NOT_APPLICABLE";
export type UncertaintyMode = "interval_box" | "fixed_nominal";
export type StageSealMode = "float_orifice" | "gravity_loop_seal";
export type SealVerificationStatus =
  | "NOT_APPLICABLE"
  | "ASSUMED_MECHANICAL_TRAP_UNVERIFIED"
  | "PASSIVE_LOOP_UNVERIFIED";
export type BallastMaterial = "cast_iron" | "steel_shot" | "concrete" | "lead";
export type UnknownInputKey =
  | "stage_module_height_m"
  | "ballast_density_kg_m3"
  | "dome_areal_mass_kg_m2"
  | "insulation_thickness_m";

export const RHO_DISTILLATE_REF_KG_M3 = 998.2336;
export const T_REF_K = 273.15;
export const U_WALL_FILMWISE_W_M2_K = 2200.0;
export const U_WALL_DROPWISE_W_M2_K = 5200.0;

export interface FeasibilityOptions {
  uncertainty_mode: UncertaintyMode;
  stage_seal_mode: StageSealMode;
  ballast_material: BallastMaterial;
  ballast_z_offset_m: number;
  retained_product_mass_kg: number;
  free_surface_baffle_count: number;
  unknown_inputs: UnknownInputKey[];
}

export const DEFAULT_FEASIBILITY_OPTIONS: FeasibilityOptions = {
  uncertainty_mode: "interval_box",
  stage_seal_mode: "float_orifice",
  ballast_material: "cast_iron",
  ballast_z_offset_m: 0.0,
  retained_product_mass_kg: 0.0,
  free_surface_baffle_count: 1,
  unknown_inputs: [],
};

export interface FeasibilityRequest {
  config: SimulationConfig;
  options: FeasibilityOptions;
  stage_vapor_temps_k?: number[] | null;
}

export interface UncertainScalar {
  low: number;
  nominal: number;
  high: number;
  unit: string;
}

export interface CheckVerdict {
  name: string;
  verdict: FeasibilityVerdict;
  margin: UncertainScalar | null;
  limiting_component: string;
  reason: string;
}

export interface SparHullGeometry {
  collar_radius_m: number;
  collar_draft_m: number;
  spar_radius_m: number;
  spar_bottom_depth_m: number;
  plate_radius_m: number;
  plate_bottom_depth_m: number;
  freeboard_height_m: number;
  collar_diameter_m: number;
  spar_diameter_m: number;
  plate_diameter_m: number;
  spar_length_m: number;
  plate_thickness_m: number;
  collar_total_height_m: number;
}

export interface HullHydrostatics {
  rho_sw_kg_m3: number;
  v_collar_m3: number;
  v_spar_m3: number;
  v_plate_m3: number;
  v_disp_m3: number;
  m_disp_kg: number;
  z_b_m: number;
  i_wp_m4: number;
  bm_m: number;
  z_m_m: number;
}

export interface M4HydrostaticFixture {
  hydrostatics: HullHydrostatics;
  assumed_z_g_m: number;
  gm_uncorrected_m: number;
  note: string;
}

export interface AreaComparison {
  aperture_area_m2: number;
  aperture_diameter_m: number;
  collar_outer_diameter_m: number;
  radial_overhang_m: number;
  overhang_area_m2: number;
  receiver_area_m2: number;
  receiver_window_diameter_m: number;
  receiver_window_thickness_m: number;
  spar_gross_diameter_m: number;
  spar_gross_area_m2: number;
  spar_usable_diameter_m: number;
  spar_usable_area_m2: number;
  collar_usable_diameter_m: number;
  collar_usable_area_m2: number;
  spar_receiver_gross_margin_m: number;
  spar_receiver_usable_margin_m: number;
  spar_receiver_fits: boolean;
  collar_receiver_radial_margin_m: number;
  collar_receiver_axial_margin_m: number;
  a_wall_m2: number;
  a_wall_excess_m2: number;
  folded_hx_extra_height_per_stage_m: number;
}

export interface ComponentMassEntry {
  name: string;
  category: "dry" | "operating_liquid" | "ballast";
  mass_kg: number;
  z_bottom_m: number;
  z_top_m: number;
  z_cm_m: number;
  origin: string;
}

export interface MassBudgetSummary {
  displaced_mass_kg: number;
  dry_mass_kg: UncertainScalar | null;
  operating_liquid_mass_kg: UncertainScalar | null;
  unballasted_operating_mass_kg: UncertainScalar | null;
  required_ballast_mass_kg: UncertainScalar | null;
  required_ballast_volume_m3: UncertainScalar | null;
  available_ballast_volume_m3: UncertainScalar | null;
  ballast_height_m: UncertainScalar | null;
  ballast_z_cm_m: UncertainScalar | null;
  ballast_density_kg_m3: UncertainScalar | null;
  components_nominal: ComponentMassEntry[];
}

export interface StabilitySummary {
  balanced_draft_nominal: boolean;
  z_b_m: number;
  z_m_m: number;
  bm_m: number;
  i_wp_m4: number;
  z_g_m: UncertainScalar | null;
  gm_uncorrected_m: UncertainScalar | null;
  gm_free_surface_correction_m: UncertainScalar | null;
  gm_effective_m: UncertainScalar | null;
  provisional_note: string;
}

export interface ScaleSectionBlock {
  label: string;
  category: string;
  z_bottom_m: number;
  z_top_m: number;
  r_inner_m: number;
  r_outer_m: number;
}

export interface ScaleSectionGeometry {
  hull: SparHullGeometry;
  waterline_z_m: number;
  z_b_m: number;
  z_g_m: number | null;
  z_m_m: number;
  aperture_radius_m: number;
  receiver_window_radius_m: number;
  collar_usable_radius_m: number;
  spar_usable_radius_m: number;
  blocks: ScaleSectionBlock[];
}

export interface SealHydraulicsAdvisory {
  seal_mode: StageSealMode;
  verification_status: SealVerificationStatus;
  pressure_and_routing_verified: boolean;
  max_single_module_static_head_m: number;
  max_single_module_static_head_kpa: number;
  snapshot_max_delta_p_kpa: number | null;
  snapshot_required_static_head_m: number | null;
  snapshot_head_shortfall_flag: boolean;
  note: string;
}

export interface UncertaintySensitivityEntry {
  parameter: string;
  unit: string;
  input_low: number;
  input_nominal: number;
  input_high: number;
  spare_height_swing_m: number;
  spare_height_low_m: number;
  spare_height_high_m: number;
  gm_eff_swing_m: number | null;
  verdict: FeasibilityVerdict;
}

export interface PhysicalFeasibilityResponse {
  solve_time_ms: number;
  uncertainty_mode: UncertaintyMode;
  options_applied: FeasibilityOptions;
  overall_verdict: FeasibilityVerdict;
  first_failing_constraint: string | null;
  first_failing_margin: UncertainScalar | null;
  first_failing_reason: string;
  fit_check: CheckVerdict;
  mass_balance_check: CheckVerdict;
  stability_check: CheckVerdict;
  spar_spare_height_m: UncertainScalar | null;
  spar_pre_ballast_height_m: UncertainScalar | null;
  hull: SparHullGeometry;
  hydrostatics: HullHydrostatics;
  m4_fixture: M4HydrostaticFixture;
  areas: AreaComparison;
  mass_budget: MassBudgetSummary;
  stability: StabilitySummary;
  section_geometry: ScaleSectionGeometry;
  seal_advisory: SealHydraulicsAdvisory;
  m4_rao_reference_only: boolean;
  m4_rao_reference_reason: string;
  missing_inputs: string[];
  corner_count: number;
  top_uncertainties: UncertaintySensitivityEntry[];
}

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
  feasibility_options?: FeasibilityOptions;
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
  physical_feasibility: PhysicalFeasibilityResponse;
}

export interface SweepRequest {
  config: SimulationConfig;
  stages?: number[];
  concentrations?: number[];
  engine?: EngineName | null;
  dt_s?: number;
  duration_s?: number;
  num_workers?: number;
  feasibility_options?: FeasibilityOptions;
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
  physical_feasibility_verdict: FeasibilityVerdict[][];
  physical_spare_height_nominal_m: Array<Array<number | null>>;
  active_rom_summary: ActiveROMSummary | null;
}
