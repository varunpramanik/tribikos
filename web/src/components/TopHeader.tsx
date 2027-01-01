import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Compass,
  Cpu,
  Droplets,
  Flame,
  Gauge,
  HelpCircle,
  Loader2,
  Ruler,
  ShieldAlert,
  Sparkles,
  Zap,
} from "lucide-react";
import type {
  EngineName,
  HealthResponse,
  PhysicalFeasibilityResponse,
  PresetItem,
  ScalingStatus,
  SimulateResponse,
} from "../types/api";
import type { FeasibilityHeaderStatus } from "../utils/feasibilityState";
import { formatFixed, formatHoursHHMM, formatMs, formatSigned } from "../utils/format";

export interface BenchmarkSnapshot {
  mojoMs: number;
  pythonMs: number;
  speedup: number;
}

interface TopHeaderProps {
  health: HealthResponse | null;
  engine: EngineName;
  onEngineChange: (engine: EngineName) => void;
  presets: PresetItem[];
  activePresetId: string | null;
  onSelectPreset: (preset: PresetItem) => void;
  simulation: SimulateResponse | null;
  feasibility: PhysicalFeasibilityResponse | null;
  feasibilityStatus: FeasibilityHeaderStatus;
  isLoading: boolean;
  isSlowSolve: boolean;
  isBenchmarking: boolean;
  benchmark: BenchmarkSnapshot | null;
  onBenchmarkBoth: () => void;
  onOpenExplainer: () => void;
  apiError: { status: number; detail: string } | null;
}

function scalingBadgeClasses(status: ScalingStatus): string {
  switch (status) {
    case "SAFE":
      return "border-emerald-500/40 bg-emerald-950/55 text-emerald-200";
    case "WARNING":
      return "border-amber-500/50 bg-amber-950/55 text-amber-200";
    case "CRITICAL_GYPSUM_SCALE":
      return "border-rose-500/60 bg-rose-950/65 text-rose-200";
  }
}

export function TopHeader({
  health,
  engine,
  onEngineChange,
  presets,
  activePresetId,
  onSelectPreset,
  simulation,
  feasibility,
  feasibilityStatus,
  isLoading,
  isSlowSolve,
  isBenchmarking,
  benchmark,
  onBenchmarkBoth,
  onOpenExplainer,
  apiError,
}: TopHeaderProps) {
  const kpis = simulation?.kpis;
  const mojoAvailable = health ? health.mojo_available : true;

  const isFailed = Boolean(
    simulation && (!simulation.run_completed || simulation.kpis.solver_status_code === -1),
  );
  const isNon24hComplete = Boolean(
    simulation && simulation.run_completed && !simulation.is_standard_24h,
  );
  const validHHMM =
    simulation && simulation.last_valid_time_hours !== null
      ? formatHoursHHMM(simulation.last_valid_time_hours)
      : "none";
  const failHHMM =
    simulation && simulation.first_failed_time_hours !== null
      ? formatHoursHHMM(simulation.first_failed_time_hours)
      : "--:--";

  return (
    <header className="shrink-0 border-b border-slate-800/90 bg-[#0a1020]/95 px-4 py-2.5">
      {/* Row 1: Wordmark + Engine Switcher + Presets + Explainer Trigger */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        {/* Wordmark */}
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-cyan-500/35 bg-cyan-950/50 text-cyan-300 shadow-inner">
            <Droplets className="h-5 w-5" aria-hidden="true" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-bold tracking-tight text-slate-50 leading-none">
                Tribikos
              </h1>
              <span className="rounded-full border border-slate-700/80 bg-slate-900/90 px-2 py-0.5 text-[10px] font-medium text-slate-300">
                Apache-2.0 · {health?.author ?? "Varun Pramanik"}
              </span>
              {health && (
                <span className="hidden sm:inline rounded border border-slate-800 bg-slate-950/70 px-1.5 py-0.5 font-mono-num text-[10px] text-slate-400">
                  v{health.version} · ABI v{health.ffi_abi_version}
                </span>
              )}
            </div>
            <p className="text-[11px] text-slate-400 mt-0.5">
              Solar-Concentrating MED Buoy Workbench
            </p>
          </div>
        </div>

        {/* Engine Switcher + Live Solve Timing + Benchmark Both */}
        <div className="flex flex-wrap items-center gap-2">
          <div
            role="group"
            aria-label="Simulation compute engine"
            className="inline-flex items-center rounded-lg border border-slate-700/80 bg-slate-950/90 p-0.5"
          >
            <button
              type="button"
              disabled={!mojoAvailable}
              title={
                mojoAvailable
                  ? "Native Mojo 1.3+ AVX2 SIMD shared library (src/tribikos/tribikos_kernels.so)"
                  : "Mojo shared library unavailable — run `make build-mojo` to enable"
              }
              aria-pressed={engine === "mojo"}
              onClick={() => onEngineChange("mojo")}
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors min-h-[28px] ${
                engine === "mojo"
                  ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/40"
                  : mojoAvailable
                    ? "text-slate-400 hover:text-slate-200 border border-transparent"
                    : "text-slate-600 cursor-not-allowed border border-transparent"
              }`}
            >
              <Zap className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
              <span>Mojo AVX2 (.so)</span>
            </button>
            <button
              type="button"
              title="Reference Python / SciPy RK45 + IAPWS-IF97 multi-physics oracle"
              aria-pressed={engine === "python"}
              onClick={() => onEngineChange("python")}
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors min-h-[28px] ${
                engine === "python"
                  ? "bg-amber-500/20 text-amber-200 border border-amber-400/40"
                  : "text-slate-400 hover:text-slate-200 border border-transparent"
              }`}
            >
              <Cpu className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
              <span>Python SciPy</span>
            </button>
          </div>

          <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/75 px-2.5 py-1 text-xs">
            <span className="text-slate-400">Solve:</span>
            <span className="font-mono-num font-semibold text-slate-100">
              {simulation ? formatMs(simulation.solve_time_ms) : "—"}
            </span>
            {simulation && (
              <span className="text-[10px] uppercase tracking-wider text-slate-400">
                ({simulation.engine})
              </span>
            )}
          </div>

          <button
            type="button"
            disabled={!mojoAvailable || isBenchmarking}
            onClick={onBenchmarkBoth}
            title="Run both Mojo AVX2 and Python SciPy on the active buoy configuration to measure real speedup"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/90 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-200 hover:border-cyan-400/60 hover:text-cyan-200 disabled:opacity-50 min-h-[30px]"
          >
            {isBenchmarking ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-300" aria-hidden="true" />
            ) : (
              <Activity className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
            )}
            <span>{isBenchmarking ? "Benchmarking…" : "Benchmark Both"}</span>
          </button>

          {benchmark && (
            <span
              className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-950/60 px-2.5 py-0.5 font-mono-num text-[11px] font-semibold text-emerald-200"
              title={`Mojo: ${formatMs(benchmark.mojoMs)} vs Python SciPy: ${formatMs(benchmark.pythonMs)}`}
            >
              <Zap className="h-3 w-3 text-emerald-400" aria-hidden="true" />
              {benchmark.speedup >= 10
                ? `${Math.round(benchmark.speedup)}× faster`
                : `${benchmark.speedup.toFixed(1)}× faster`}
              <span className="font-normal text-emerald-300/80 hidden xl:inline">
                ({formatMs(benchmark.mojoMs)} vs {formatMs(benchmark.pythonMs)})
              </span>
            </span>
          )}

          {/* Mandatory Discovery Explainer Trigger */}
          <button
            type="button"
            onClick={onOpenExplainer}
            className="inline-flex items-center gap-1.5 rounded-lg border border-violet-400/50 bg-violet-950/60 px-3 py-1 text-xs font-semibold text-violet-100 hover:bg-violet-900/70 hover:border-violet-300 min-h-[30px] shadow-sm"
          >
            <Compass className="h-3.5 w-3.5 text-violet-300" aria-hidden="true" />
            <span>Wave-Pitch Explainer</span>
          </button>
        </div>
      </div>

      {/* Row 2: Scenario Preset Pills + Honest Non-Blocking Solve Progress Indicator */}
      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/70 pt-2">
        <div
          role="group"
          aria-label="Scenario presets"
          className="flex flex-wrap items-center gap-1.5"
        >
          <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400 mr-1">
            Presets:
          </span>
          {presets.map((preset) => {
            const isActive = activePresetId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                title={preset.description}
                aria-pressed={isActive}
                onClick={() => onSelectPreset(preset)}
                className={`rounded-full px-2.5 py-1 text-xs font-medium transition-colors min-h-[26px] ${
                  isActive
                    ? "border border-cyan-400/70 bg-cyan-500/20 text-cyan-100"
                    : "border border-slate-700/80 bg-slate-900/80 text-slate-300 hover:border-slate-500 hover:text-white"
                }`}
              >
                {preset.label}
              </button>
            );
          })}
          {activePresetId === null && (
            <span className="rounded-full border border-sky-500/40 bg-sky-950/50 px-2.5 py-0.5 text-[11px] font-medium text-sky-200">
              Custom
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 min-h-[22px]">
          {feasibility !== null ? (
            <span
              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-mono-num text-[11px] font-semibold ${
                feasibility.overall_verdict === "PASS"
                  ? "border-emerald-500/50 bg-emerald-950/60 text-emerald-200"
                  : feasibility.overall_verdict === "FAIL"
                    ? "border-rose-500/60 bg-rose-950/65 text-rose-200"
                    : "border-amber-500/55 bg-amber-950/65 text-amber-200"
              }`}
              title={
                feasibility.spar_spare_height_m !== null
                  ? `M5 Physical Packaging & Stability (separate from thermal yield): ${feasibility.first_failing_reason} | Spare H = ${feasibility.spar_spare_height_m.nominal.toFixed(2)} m`
                  : `M5 Physical Packaging & Stability (separate from thermal yield): ${feasibility.first_failing_reason} | Unknown input (${feasibility.missing_inputs.join(", ")})`
              }
            >
              <Ruler className="h-3 w-3" aria-hidden="true" />
              <span>M5 Physical:</span>
              {feasibility.overall_verdict === "PASS" && (
                <CheckCircle2 className="h-3 w-3 text-emerald-300" aria-hidden="true" />
              )}
              {feasibility.overall_verdict === "FAIL" && (
                <ShieldAlert className="h-3 w-3 text-rose-300" aria-hidden="true" />
              )}
              {feasibility.overall_verdict === "UNDETERMINED" && (
                <HelpCircle className="h-3 w-3 text-amber-300" aria-hidden="true" />
              )}
              <span>{feasibility.overall_verdict}</span>
            </span>
          ) : feasibilityStatus === "PENDING" ? (
            <span
              role="status"
              className="inline-flex items-center gap-1 rounded-full border border-cyan-500/45 bg-cyan-950/55 px-2.5 py-0.5 font-mono-num text-[11px] font-semibold text-cyan-200"
              title="Evaluating M5 physical packaging and hydrostatic stability for the active inputs (prior verdict suppressed)"
            >
              <Loader2 className="h-3 w-3 animate-spin text-cyan-300" aria-hidden="true" />
              <span>M5 Physical: Updating…</span>
            </span>
          ) : (
            <span
              role="status"
              className="inline-flex items-center gap-1 rounded-full border border-rose-500/55 bg-rose-950/65 px-2.5 py-0.5 font-mono-num text-[11px] font-semibold text-rose-200"
              title="M5 physical feasibility check is unavailable or failed for the active inputs — prior verdict suppressed"
            >
              <ShieldAlert className="h-3 w-3 text-rose-300" aria-hidden="true" />
              <span>M5 Physical: UNAVAILABLE</span>
            </span>
          )}
          {isLoading && (
            <div
              role="status"
              className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/40 bg-cyan-950/60 px-2.5 py-0.5 text-[11px] text-cyan-200"
            >
              <Loader2 className="h-3 w-3 animate-spin text-cyan-300" aria-hidden="true" />
              <span>{isSlowSolve ? "Still solving…" : "Solving…"}</span>
            </div>
          )}
        </div>
      </div>

      {/* Row 3: Primary KPI Strip */}
      <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
        {/* KPI 1: Freshwater Yield (strictly WITHHELD when run fails) */}
        <div
          className={`rounded-lg border px-3 py-2 ${
            isFailed
              ? "border-rose-500/50 bg-rose-950/35"
              : "border-slate-800/90 bg-slate-900/70"
          }`}
        >
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>
              {isFailed
                ? "Freshwater Yield"
                : isNon24hComplete && simulation
                  ? `Normalized Yield Rate (${(simulation.horizon_duration_s / 3600).toFixed(1)}h run)`
                  : "Daily Freshwater Yield"}
            </span>
            <Droplets
              className={`h-3.5 w-3.5 ${isFailed ? "text-rose-400" : "text-cyan-400"}`}
              aria-hidden="true"
            />
          </div>
          {!kpis ? (
            <div className="mt-0.5 font-mono-num text-lg font-bold text-slate-50">—</div>
          ) : isFailed || kpis.yield_liters_day === null ? (
            <div className="mt-0.5 flex flex-wrap items-baseline justify-between gap-1.5">
              <span className="font-mono-num text-base font-bold text-rose-300">WITHHELD</span>
              <span className="font-mono-num text-[11px] text-rose-200/90">
                Last valid: {validHHMM} · Failed: {failHHMM}
              </span>
            </div>
          ) : (
            <div className="mt-0.5 flex items-baseline gap-2">
              <span className="font-mono-num text-lg font-bold text-slate-50">
                {formatFixed(kpis.yield_liters_day, 2)}
              </span>
              <span className="text-xs text-slate-400">L/day</span>
              <span className="ml-auto font-mono-num text-xs font-medium text-cyan-300">
                {isNon24hComplete
                  ? `Interval: ${formatFixed(kpis.yield_liters, 2)} L`
                  : `${formatFixed(kpis.specific_yield_l_m2_day, 2)} L/(m²·d)`}
              </span>
            </div>
          )}
        </div>

        {/* KPI 2: GOR & Specific Thermal Energy (strictly WITHHELD when run fails) */}
        <div
          className={`rounded-lg border px-3 py-2 ${
            isFailed
              ? "border-rose-500/40 bg-rose-950/25"
              : "border-slate-800/90 bg-slate-900/70"
          }`}
        >
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>Gain Output Ratio (GOR)</span>
            <Gauge className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
          </div>
          {!kpis ? (
            <div className="mt-0.5 font-mono-num text-lg font-bold text-slate-50">—</div>
          ) : isFailed || kpis.is_partial || kpis.gor === null ? (
            <div className="mt-0.5 flex flex-wrap items-baseline justify-between gap-2">
              <span className="font-mono-num text-base font-bold text-rose-300">WITHHELD</span>
              <span className="font-mono-num text-[11px] text-rose-200/85">
                Halted in ({validHHMM}, {failHHMM}]
              </span>
            </div>
          ) : (
            <div className="mt-0.5 flex items-baseline gap-2">
              <span className="font-mono-num text-lg font-bold text-slate-50">
                {formatFixed(kpis.gor, 2)}
              </span>
              <span className="ml-auto font-mono-num text-xs text-slate-300">
                {kpis.specific_thermal_energy_kwh_m3 === null ? (
                  "— (Dormant)"
                ) : (
                  <>
                    {formatFixed(kpis.specific_thermal_energy_kwh_m3, 1)} kWh<sub>th</sub>/m³
                  </>
                )}
              </span>
            </div>
          )}
        </div>

        {/* KPI 3: Peak Stage-1 Temp */}
        <div
          className={`rounded-lg border px-3 py-2 ${
            isFailed
              ? "border-rose-500/40 bg-rose-950/25"
              : "border-slate-800/90 bg-slate-900/70"
          }`}
        >
          <div className="flex items-center justify-between gap-1.5 text-[11px] text-slate-400">
            <span>Peak Stage-1 Brine Temp</span>
            <div className="flex items-center gap-1.5">
              {isFailed && (
                <span className="rounded border border-rose-500/60 bg-rose-950/80 px-1.5 py-0.5 text-[10px] font-semibold text-rose-200">
                  Halted (Status −1)
                </span>
              )}
              <Flame className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
            </div>
          </div>
          <div className="mt-0.5 flex flex-wrap items-baseline gap-2">
            <span className="font-mono-num text-lg font-bold text-slate-50">
              {kpis ? `${formatFixed(kpis.t_1_peak_c, 2)} °C` : "—"}
            </span>
            <span className="ml-auto font-mono-num text-[11px] text-slate-400">
              {!kpis ? (
                "—"
              ) : isFailed ? (
                <>
                  Pre-halt peak (&lt; {failHHMM}) · S<sub>max</sub> {formatFixed(kpis.s_max_g_kg, 1)}{" "}
                  g/kg
                </>
              ) : (
                <>
                  {formatFixed(kpis.t_k_1_peak, 2)} K · S<sub>max</sub>{" "}
                  {formatFixed(kpis.s_max_g_kg, 1)} g/kg
                </>
              )}
            </span>
          </div>
        </div>

        {/* KPI 4: Run-Wide Scaling Status Badge */}
        <div
          className={`rounded-lg border px-3 py-2 ${
            kpis
              ? scalingBadgeClasses(kpis.scaling_status)
              : "border-slate-800 bg-slate-900/70 text-slate-300"
          }`}
        >
          <div className="flex items-center justify-between gap-1.5 text-[11px]">
            <span className="font-semibold uppercase tracking-wide flex items-center gap-1">
              {kpis?.scaling_status === "SAFE" && (
                <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              {kpis?.scaling_status === "WARNING" && (
                <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              {kpis?.scaling_status === "CRITICAL_GYPSUM_SCALE" && (
                <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span>{kpis ? kpis.scaling_status : "SCALING STATUS"}</span>
            </span>
            <div className="flex items-center gap-1 flex-wrap justify-end">
              {kpis?.alkaline_scale_advisory && (
                <span
                  className="rounded border border-amber-400/60 bg-amber-950/80 px-1.5 py-0.5 text-[10px] font-semibold text-amber-200"
                  title="Independent CaCO3 alkaline scale advisory when any stage exceeds 80 °C"
                >
                  Alkaline &gt;80°C Advisory
                </span>
              )}
              {kpis?.near_scaling_threshold && (
                <span
                  className="inline-flex items-center gap-0.5 rounded border border-cyan-400/50 bg-cyan-950/80 px-1.5 py-0.5 text-[10px] font-semibold text-cyan-200"
                  title="Run-wide minimum scaling margin lies within ±0.15 K of the 0.0 K critical or 3.0 K warning threshold"
                >
                  <Sparkles className="h-2.5 w-2.5" aria-hidden="true" />
                  Near scaling threshold
                </span>
              )}
            </div>
          </div>
          <div className="mt-1 font-mono-num text-xs font-semibold">
            {kpis
              ? isFailed || kpis.is_partial
                ? `Pre-Halt Min Margin (< ${failHHMM}): ${formatSigned(kpis.run_wide_min_scaling_margin_k, 2)} K (Limiting: Stage ${kpis.limiting_stage_index})`
                : `Run-Wide Min Margin: ${formatSigned(kpis.run_wide_min_scaling_margin_k, 2)} K (Limiting: Stage ${kpis.limiting_stage_index})`
              : "Run-Wide Min Margin: —"}
          </div>
        </div>
      </div>

      {/* Solver Status Banners & HTTP 422 Domain-Bound Alert */}
      {apiError && (
        <div
          role="alert"
          className="mt-2 flex items-start gap-2 rounded-lg border border-rose-500/60 bg-rose-950/75 px-3 py-2 text-xs text-rose-100"
        >
          <ShieldAlert className="h-4 w-4 shrink-0 text-rose-300 mt-0.5" aria-hidden="true" />
          <div>
            <span className="font-semibold">
              {apiError.status === 422
                ? "Physical Domain Bound Violated (HTTP 422 — showing last valid telemetry): "
                : `API Request Error (HTTP ${apiError.status}): `}
            </span>
            <span className="font-mono-num">{apiError.detail}</span>
          </div>
        </div>
      )}

      {kpis && kpis.solver_status_code === 1 && (
        <div
          role="status"
          className="mt-2 flex items-center gap-2 rounded-lg border border-amber-500/50 bg-amber-950/60 px-3 py-1.5 text-xs text-amber-100"
        >
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-300" aria-hidden="true" />
          <span>
            <strong>DORMANT_OR_BPE_CHOKED (Status 1):</strong> Zero distillate produced over the
            modeled horizon — available temperature drop does not exceed cumulative Boiling Point
            Elevation (∑BPE) across {simulation?.config.n_stages} stages or solar input is below
            threshold.
          </span>
        </div>
      )}

      {isFailed && (
        <div
          role="alert"
          className="mt-2 flex items-center gap-2 rounded-lg border border-rose-500/70 bg-rose-950/80 px-3 py-1.5 text-xs text-rose-100"
        >
          <ShieldAlert className="h-4 w-4 shrink-0 text-rose-300" aria-hidden="true" />
          <span>
            <strong>INFEASIBLE_OR_NONCONVERGED (Status −1):</strong> Last valid plotted sample{" "}
            <span className="font-mono-num font-semibold">t = {validHHMM}</span> · First failed
            sample <span className="font-mono-num font-semibold">t = {failHHMM}</span> solar time —
            daily &amp; partial cumulative totals withheld. The solver reached a model limit or
            could not converge.
          </span>
        </div>
      )}
    </header>
  );
}
