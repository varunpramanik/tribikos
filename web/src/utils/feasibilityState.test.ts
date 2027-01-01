import type {
  FeasibilityOptions,
  FeasibilityVerdict,
  PhysicalFeasibilityResponse,
  SealHydraulicsAdvisory,
  SimulationConfig,
} from "../types/api.ts";
import {
  buildFeasibilityInputKey,
  resolveFeasibilityViewState,
  type EvaluatedFeasibilityRecord,
} from "./feasibilityState.ts";

function assertEqual<T>(actual: T, expected: T, label: string): void {
  if (actual !== expected) {
    throw new Error(`${label}: expected ${String(expected)}, got ${String(actual)}`);
  }
}

const BASE_CONFIG: SimulationConfig = {
  aperture_area_m2: 4.0,
  concentration_ratio: 5.0,
  n_stages: 3,
  u_wall_w_m2_k: 5200.0,
  a_wall_m2: 0.02,
  u_hull_0_w_m2_k: 2500.0,
  k_wave_hull: 1200.0,
  u_hull_override_w_m2_k: null,
  a_hull_m2: 0.05,
  t_sea_k: 293.15,
  s_sea_kg_kg: 0.035,
  t_amb_k: 293.15,
  recovery_ratio: 0.45,
  holdup_mass_1_kg: 12.0,
  u_win_w_m2_k: 6.0,
  ua_shell_w_k: 0.8,
  tau_clean: 0.92,
  tau_spray: 0.95,
  alpha_vol: 0.96,
  sigma_beam_rad: 0.02,
  hs_m: 0.8,
  tp_s: 10.0,
  damping_zeta: 0.35,
  t_n_pitch_s: 14.0,
  theta_max_override_rad: null,
  optical_tracking_mode: 0,
  latitude_deg: 32.7157,
  day_of_year: 172,
  peak_dni_w_m2: 950.0,
  peak_dhi_w_m2: 110.0,
};

const BASE_OPTIONS: FeasibilityOptions = {
  uncertainty_mode: "interval_box",
  stage_seal_mode: "gravity_loop_seal",
  ballast_material: "cast_iron",
  ballast_z_offset_m: 0.0,
  retained_product_mass_kg: 0.0,
  free_surface_baffle_count: 1,
  unknown_inputs: [],
};

function stubResponse(verdict: FeasibilityVerdict): PhysicalFeasibilityResponse {
  const seal_advisory: SealHydraulicsAdvisory = {
    seal_mode: "gravity_loop_seal",
    verification_status: "PASSIVE_LOOP_UNVERIFIED",
    pressure_and_routing_verified: false,
    max_single_module_static_head_m: 0.62,
    max_single_module_static_head_kpa: 6.23,
    snapshot_max_delta_p_kpa: null,
    snapshot_required_static_head_m: null,
    snapshot_head_shortfall_flag: false,
    note: "Passive loop-seal pressure capacity and U-leg routing are unverified in M5.",
  };
  return {
    overall_verdict: verdict,
    seal_advisory,
  } as unknown as PhysicalFeasibilityResponse;
}

// 1. Evaluated PASS at (N=3, 4 m², 5x, gravity_loop_seal, Δz=0.0)
const passKey = buildFeasibilityInputKey(BASE_CONFIG, BASE_OPTIONS);
const passRecord: EvaluatedFeasibilityRecord = {
  inputKey: passKey,
  response: stubResponse("PASS"),
};
const state1 = resolveFeasibilityViewState(passRecord, BASE_CONFIG, BASE_OPTIONS, false);
assertEqual(state1.isCurrent, true, "Step 1 isCurrent");
assertEqual(state1.currentFeasibility?.overall_verdict, "PASS", "Step 1 verdict");
assertEqual(state1.stalePreviewFeasibility, null, "Step 1 stalePreview");
assertEqual(state1.headerStatus, "CURRENT", "Step 1 headerStatus");

// 2. User edits ballast_z_offset_m -> +2.50 m while standalone /api/feasibility is in flight
const raisedOptions: FeasibilityOptions = {
  ...BASE_OPTIONS,
  ballast_z_offset_m: 2.5,
};
const state2 = resolveFeasibilityViewState(passRecord, BASE_CONFIG, raisedOptions, true);
assertEqual(state2.isCurrent, false, "Step 2 isCurrent");
assertEqual(state2.currentFeasibility, null, "Step 2 suppresses stale PASS");
assertEqual(
  state2.stalePreviewFeasibility?.overall_verdict,
  "PASS",
  "Step 2 keeps drawing preview only",
);
assertEqual(state2.headerStatus, "PENDING", "Step 2 headerStatus");

// 3. Standalone /api/feasibility fails (e.g. HTTP 503 -> busy becomes false)
const state3 = resolveFeasibilityViewState(passRecord, BASE_CONFIG, raisedOptions, false);
assertEqual(state3.isCurrent, false, "Step 3 isCurrent");
assertEqual(state3.currentFeasibility, null, "Step 3 suppresses stale PASS on 503");
assertEqual(state3.headerStatus, "UNAVAILABLE", "Step 3 headerStatus");

// 4. Older SimulateResponse fallback record (evaluated at Δz=0) is rejected while UI has Δz=2.50
const olderSimFallbackRecord: EvaluatedFeasibilityRecord = {
  inputKey: buildFeasibilityInputKey(BASE_CONFIG, BASE_OPTIONS),
  response: stubResponse("PASS"),
};
const state4 = resolveFeasibilityViewState(
  olderSimFallbackRecord,
  BASE_CONFIG,
  raisedOptions,
  false,
);
assertEqual(state4.isCurrent, false, "Step 4 older simulate fallback rejected");
assertEqual(state4.currentFeasibility, null, "Step 4 suppresses stale simulate PASS");
assertEqual(state4.headerStatus, "UNAVAILABLE", "Step 4 headerStatus");

// 5. Retry succeeds at Δz=2.50 with FAIL
const failRecord: EvaluatedFeasibilityRecord = {
  inputKey: buildFeasibilityInputKey(BASE_CONFIG, raisedOptions),
  response: stubResponse("FAIL"),
};
const state5 = resolveFeasibilityViewState(failRecord, BASE_CONFIG, raisedOptions, false);
assertEqual(state5.isCurrent, true, "Step 5 isCurrent");
assertEqual(state5.currentFeasibility?.overall_verdict, "FAIL", "Step 5 verdict");
assertEqual(state5.stalePreviewFeasibility, null, "Step 5 stalePreview");
assertEqual(state5.headerStatus, "CURRENT", "Step 5 headerStatus");

// 6. Unknown-input array ordering is canonicalized
const keyOrderA = buildFeasibilityInputKey(BASE_CONFIG, {
  ...BASE_OPTIONS,
  unknown_inputs: ["stage_module_height_m", "ballast_density_kg_m3"],
});
const keyOrderB = buildFeasibilityInputKey(BASE_CONFIG, {
  ...BASE_OPTIONS,
  unknown_inputs: ["ballast_density_kg_m3", "stage_module_height_m"],
});
assertEqual(keyOrderA, keyOrderB, "Step 6 canonical unknown_inputs ordering");

console.log(
  "PASS: Feasibility stale-verdict suppression & input-key matching verified (Steps 1-6).",
);
