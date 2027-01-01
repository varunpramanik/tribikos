import type {
  FeasibilityOptions,
  PhysicalFeasibilityResponse,
  SimulationConfig,
} from "../types/api.ts";

export interface EvaluatedFeasibilityRecord {
  inputKey: string;
  response: PhysicalFeasibilityResponse;
}

export type FeasibilityHeaderStatus = "CURRENT" | "PENDING" | "UNAVAILABLE";

export interface ResolvedFeasibilityViewState {
  activeInputKey: string;
  isCurrent: boolean;
  currentFeasibility: PhysicalFeasibilityResponse | null;
  stalePreviewFeasibility: PhysicalFeasibilityResponse | null;
  headerStatus: FeasibilityHeaderStatus;
}

/**
 * Build a deterministic canonical key over all simulation and M5 packaging
 * inputs so stale verdicts from prior inputs can never be displayed as current.
 */
export function buildFeasibilityInputKey(
  config: SimulationConfig,
  options: FeasibilityOptions,
): string {
  const sortedConfigEntries = Object.keys(config)
    .sort()
    .map((key) => [key, config[key as keyof SimulationConfig]] as const);

  const normalizedOptions = {
    uncertainty_mode: options.uncertainty_mode,
    stage_seal_mode: options.stage_seal_mode,
    ballast_material: options.ballast_material,
    ballast_z_offset_m: options.ballast_z_offset_m,
    retained_product_mass_kg: options.retained_product_mass_kg,
    free_surface_baffle_count: options.free_surface_baffle_count,
    unknown_inputs: [...options.unknown_inputs].sort(),
  };

  return JSON.stringify({
    config: sortedConfigEntries,
    options: normalizedOptions,
  });
}

/**
 * Resolve what M5 feasibility data may be shown for the active `(config, options)`.
 * Any mismatch between `record.inputKey` and `activeInputKey` strictly suppresses
 * `currentFeasibility` (returning `null`) so outdated `PASS`/`FAIL`/`UNDETERMINED`
 * verdicts can never remain visible on pending or failed refreshes.
 */
export function resolveFeasibilityViewState(
  record: EvaluatedFeasibilityRecord | null,
  config: SimulationConfig,
  options: FeasibilityOptions,
  busy: boolean,
): ResolvedFeasibilityViewState {
  const activeInputKey = buildFeasibilityInputKey(config, options);

  if (record !== null && record.inputKey === activeInputKey) {
    return {
      activeInputKey,
      isCurrent: true,
      currentFeasibility: record.response,
      stalePreviewFeasibility: null,
      headerStatus: "CURRENT",
    };
  }

  return {
    activeInputKey,
    isCurrent: false,
    currentFeasibility: null,
    stalePreviewFeasibility: record ? record.response : null,
    headerStatus: busy ? "PENDING" : "UNAVAILABLE",
  };
}
