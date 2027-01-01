import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  deleteRom,
  fetchHealth,
  fetchPresets,
  postFeasibility,
  postRom,
  postSimulate,
  postSweep,
} from "./api/client";
import { BuoySchematic } from "./components/BuoySchematic";
import { ControlRail } from "./components/ControlRail";
import {
  PhysicalFeasibilityPanel,
  type Zone3ViewMode,
} from "./components/PhysicalFeasibilityPanel";
import { TelemetryDeck, type TelemetryTabId } from "./components/TelemetryDeck";
import { TopHeader, type BenchmarkSnapshot } from "./components/TopHeader";
import { WavePitchExplainerModal } from "./components/WavePitchExplainerModal";
import {
  DEFAULT_FEASIBILITY_OPTIONS,
  type ActiveROMSummary,
  type EngineName,
  type FeasibilityOptions,
  type HealthResponse,
  type HydrodynamicROM,
  type PresetItem,
  type SimulateResponse,
  type SimulationConfig,
  type SweepResponse,
} from "./types/api";
import type { ImportedBuoyAngles } from "./utils/explainerMath";
import {
  buildFeasibilityInputKey,
  resolveFeasibilityViewState,
  type EvaluatedFeasibilityRecord,
} from "./utils/feasibilityState";
import { configMatchesPreset } from "./utils/format";

const DEFAULT_FALLBACK_CONFIG: SimulationConfig = {
  aperture_area_m2: 2.0,
  concentration_ratio: 5.0,
  n_stages: 6,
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

function thermalSweepFingerprint(
  cfg: SimulationConfig,
  romSummary: ActiveROMSummary | null,
  romRevision: number,
): string {
  const { n_stages: _n, concentration_ratio: _c, ...rest } = cfg;
  return JSON.stringify({
    rest,
    romRevision,
    rom: romSummary
      ? {
          revision: romSummary.revision,
          sha256_short: romSummary.sha256_short,
        }
      : null,
  });
}

function sweepFingerprint(
  cfg: SimulationConfig,
  romSummary: ActiveROMSummary | null,
  romRevision: number,
  feasibilityOptions: FeasibilityOptions,
): string {
  const { n_stages: _n, concentration_ratio: _c, ...rest } = cfg;
  return JSON.stringify({
    rest,
    romRevision,
    rom: romSummary
      ? {
          revision: romSummary.revision,
          sha256_short: romSummary.sha256_short,
        }
      : null,
    feasibilityOptions,
  });
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [config, setConfig] = useState<SimulationConfig>(DEFAULT_FALLBACK_CONFIG);
  const [engine, setEngine] = useState<EngineName>("mojo");
  const [initialized, setInitialized] = useState(false);

  // Simulation state
  const [simulation, setSimulation] = useState<SimulateResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [isSlowSolve, setIsSlowSolve] = useState(false);
  const [apiError, setApiError] = useState<{ status: number; detail: string } | null>(null);

  // Milestone 5 standalone physical feasibility state (keyed to exact (config, options); never re-runs 24-hr thermal ODE)
  const [feasibilityOptions, setFeasibilityOptions] = useState<FeasibilityOptions>(
    DEFAULT_FEASIBILITY_OPTIONS,
  );
  const [evaluatedFeasibility, setEvaluatedFeasibility] =
    useState<EvaluatedFeasibilityRecord | null>(null);
  const [feasibilityBusy, setFeasibilityBusy] = useState(false);
  const [feasibilityError, setFeasibilityError] = useState<string | null>(null);
  const [feasRetryNonce, setFeasRetryNonce] = useState(0);
  const [zone3View, setZone3View] = useState<Zone3ViewMode>("split");

  // Benchmark Both state
  const [isBenchmarking, setIsBenchmarking] = useState(false);
  const [benchmark, setBenchmark] = useState<BenchmarkSnapshot | null>(null);

  // ROM state
  const [activeRom, setActiveRom] = useState<ActiveROMSummary | null>(null);
  const [romBusy, setRomBusy] = useState(false);
  const [romError, setRomError] = useState<string | null>(null);
  const [romRevision, setRomRevision] = useState(0);

  // Telemetry tab & 2D Sweep state
  const [activeTab, setActiveTab] = useState<TelemetryTabId>("diurnal");
  const [sweep, setSweep] = useState<SweepResponse | null>(null);
  const [sweepFingerprintVal, setSweepFingerprintVal] = useState<string | null>(null);
  const [sweepLoading, setSweepLoading] = useState(false);
  const [sweepError, setSweepError] = useState<string | null>(null);

  // Explainer <dialog> modal state
  const [explainerOpen, setExplainerOpen] = useState(false);

  // Request cancellation & monotonic ID guards
  const simAbortRef = useRef<AbortController | null>(null);
  const simReqIdRef = useRef(0);
  const feasAbortRef = useRef<AbortController | null>(null);
  const feasReqIdRef = useRef(0);
  const configRef = useRef<SimulationConfig>(config);
  configRef.current = config;
  const feasOptionsRef = useRef<FeasibilityOptions>(feasibilityOptions);
  feasOptionsRef.current = feasibilityOptions;
  const simulationRef = useRef<SimulateResponse | null>(simulation);
  simulationRef.current = simulation;
  const sweepAbortRef = useRef<AbortController | null>(null);
  const sweepReqIdRef = useRef(0);
  const benchAbortRef = useRef<AbortController | null>(null);
  const benchReqIdRef = useRef(0);
  const engineRef = useRef<EngineName>(engine);
  engineRef.current = engine;
  const autoSweepTriggeredForRef = useRef<string | null>(null);

  // 1. Bootstrap health & presets on mount
  useEffect(() => {
    const controller = new AbortController();
    void (async () => {
      try {
        const [h, p] = await Promise.all([
          fetchHealth(controller.signal),
          fetchPresets(controller.signal),
        ]);
        if (controller.signal.aborted) return;
        setHealth(h);
        setEngine(h.default_engine);
        setActiveRom(h.active_rom);
        setPresets(p.presets);
        if (p.presets[0]) {
          setConfig(p.presets[0].config);
        }
        setInitialized(true);
      } catch (err) {
        if (controller.signal.aborted) return;
        const detail =
          err instanceof ApiError
            ? err.detail
            : err instanceof Error
              ? err.message
              : "Failed to contact Tribikos API";
        setApiError({ status: err instanceof ApiError ? err.status : 0, detail });
        setInitialized(true);
      }
    })();

    return () => controller.abort();
  }, []);

  // Determine whether current config matches one of the 4 frozen presets
  const activePresetId = useMemo(() => {
    for (const preset of presets) {
      if (
        configMatchesPreset(
          config as unknown as Record<string, unknown>,
          preset.config as unknown as Record<string, unknown>,
        )
      ) {
        return preset.id;
      }
    }
    return null;
  }, [config, presets]);

  // 2. Debounced /api/simulate (intentionally excludes feasibilityOptions so M5 edits keep thermal run intact)
  useEffect(() => {
    if (!initialized) return;

    const debounceTimer = window.setTimeout(() => {
      simAbortRef.current?.abort();
      const controller = new AbortController();
      simAbortRef.current = controller;
      const reqId = ++simReqIdRef.current;
      const startFeasReqId = feasReqIdRef.current;
      const simConfigUsed = config;
      const simFeasOptionsUsed = feasOptionsRef.current;
      const simInputKey = buildFeasibilityInputKey(simConfigUsed, simFeasOptionsUsed);

      setIsLoading(true);
      setIsSlowSolve(false);
      const slowTimer = window.setTimeout(() => {
        if (simReqIdRef.current === reqId) {
          setIsSlowSolve(true);
        }
      }, 500);

      void postSimulate(
        { config: simConfigUsed, engine, feasibility_options: simFeasOptionsUsed },
        controller.signal,
      )
        .then((res) => {
          if (simReqIdRef.current !== reqId) return;
          window.clearTimeout(slowTimer);
          setSimulation(res);
          setActiveRom(res.optics_wave.active_rom_summary);
          const currentActiveKey = buildFeasibilityInputKey(
            configRef.current,
            feasOptionsRef.current,
          );
          if (feasReqIdRef.current === startFeasReqId && simInputKey === currentActiveKey) {
            setEvaluatedFeasibility({
              inputKey: simInputKey,
              response: res.physical_feasibility,
            });
            setFeasibilityError(null);
            setFeasibilityBusy(false);
          }
          setApiError(null);
          setIsLoading(false);
          setIsSlowSolve(false);
        })
        .catch((err: unknown) => {
          window.clearTimeout(slowTimer);
          if (controller.signal.aborted || simReqIdRef.current !== reqId) return;
          if (err instanceof ApiError) {
            setApiError({ status: err.status, detail: err.detail });
          } else {
            setApiError({
              status: 0,
              detail: err instanceof Error ? err.message : "Network error",
            });
          }
          setIsLoading(false);
          setIsSlowSolve(false);
        });
    }, 220);

    return () => {
      window.clearTimeout(debounceTimer);
    };
  }, [config, engine, romRevision, initialized]);

  // 2b. Lightweight 60 ms debounced standalone /api/feasibility (< 5 ms) on config, feasibilityOptions, or retry
  useEffect(() => {
    if (!initialized) return;

    // Synchronously invalidate any in-flight /api/simulate feasibility sync before the 60 ms debounce timer
    feasAbortRef.current?.abort();
    const reqId = ++feasReqIdRef.current;
    const reqConfig = config;
    const reqOptions = feasibilityOptions;
    const reqInputKey = buildFeasibilityInputKey(reqConfig, reqOptions);

    setFeasibilityBusy(true);
    setFeasibilityError(null);

    const timer = window.setTimeout(() => {
      const controller = new AbortController();
      feasAbortRef.current = controller;

      const curSim = simulationRef.current;
      const candidateStages =
        curSim !== null &&
        curSim.run_completed &&
        curSim.kpis.solver_status_code === 0 &&
        reqConfig.n_stages >= 2 &&
        curSim.stage_waterfall.stages.length === reqConfig.n_stages &&
        JSON.stringify(curSim.config) === JSON.stringify(reqConfig)
          ? curSim.stage_waterfall.stages
          : null;
      const matchingSnapshotTemps =
        candidateStages !== null &&
        candidateStages.every(
          (s) =>
            Number.isFinite(s.t_v_k_peak) && s.t_v_k_peak >= 275.15 && s.t_v_k_peak <= 410.15,
        )
          ? candidateStages.map((s) => s.t_v_k_peak)
          : undefined;

      void postFeasibility(
        {
          config: reqConfig,
          options: reqOptions,
          ...(matchingSnapshotTemps ? { stage_vapor_temps_k: matchingSnapshotTemps } : {}),
        },
        controller.signal,
      )
        .then((res) => {
          if (feasReqIdRef.current !== reqId) return;
          setEvaluatedFeasibility({ inputKey: reqInputKey, response: res });
          setFeasibilityError(null);
          setFeasibilityBusy(false);
        })
        .catch((err: unknown) => {
          if (controller.signal.aborted || feasReqIdRef.current !== reqId) return;
          setFeasibilityError(
            err instanceof ApiError
              ? `HTTP ${err.status}: ${err.detail}`
              : err instanceof Error
                ? err.message
                : "Feasibility evaluation failed",
          );
          setFeasibilityBusy(false);
        });
    }, 60);

    return () => {
      window.clearTimeout(timer);
    };
  }, [config, feasibilityOptions, initialized, feasRetryNonce]);

  // Cancel any in-flight benchmark and invalidate speedup badge on config/ROM/engine change or unmount
  useEffect(() => {
    benchAbortRef.current?.abort();
    benchAbortRef.current = null;
    benchReqIdRef.current += 1;
    setIsBenchmarking(false);
    setBenchmark(null);
  }, [config, romRevision, engine]);

  useEffect(() => {
    return () => {
      simAbortRef.current?.abort();
      feasAbortRef.current?.abort();
      sweepAbortRef.current?.abort();
      benchAbortRef.current?.abort();
    };
  }, []);

  const thermalSweepFp = useMemo(
    () => thermalSweepFingerprint(config, activeRom, romRevision),
    [config, activeRom, romRevision],
  );
  const currentSweepFp = useMemo(
    () => sweepFingerprint(config, activeRom, romRevision, feasibilityOptions),
    [config, activeRom, romRevision, feasibilityOptions],
  );
  const sweepStale = sweepFingerprintVal !== null && sweepFingerprintVal !== currentSweepFp;

  const clearAndCancelSweep = useCallback(() => {
    sweepAbortRef.current?.abort();
    sweepAbortRef.current = null;
    sweepReqIdRef.current += 1;
    setSweepLoading(false);
    setSweep(null);
    setSweepFingerprintVal(null);
    setSweepError(null);
    autoSweepTriggeredForRef.current = null;
  }, []);

  // 3. On-demand 2D Trade-Space Sweep
  const runSweep = useCallback(
    (opts?: { engineOverride?: EngineName; compact?: boolean }) => {
      sweepAbortRef.current?.abort();
      const controller = new AbortController();
      sweepAbortRef.current = controller;
      const reqId = ++sweepReqIdRef.current;

      const targetEngine = opts?.engineOverride ?? engine;
      const stages = opts?.compact ? [1, 6, 12] : undefined;
      const concentrations = opts?.compact ? [2, 6, 12] : undefined;
      const dtS = opts?.compact ? 300.0 : undefined;
      const optsUsed = feasOptionsRef.current;

      setSweepLoading(true);
      setSweepError(null);

      void postSweep(
        {
          config,
          engine: targetEngine,
          stages,
          concentrations,
          dt_s: dtS,
          num_workers: health?.physical_cores_default ?? 2,
          feasibility_options: optsUsed,
        },
        controller.signal,
      )
        .then((res) => {
          if (sweepReqIdRef.current !== reqId) return;
          setSweep(res);
          setSweepFingerprintVal(
            sweepFingerprint(config, res.active_rom_summary, romRevision, optsUsed),
          );
          setSweepLoading(false);
        })
        .catch((err: unknown) => {
          if (controller.signal.aborted || sweepReqIdRef.current !== reqId) return;
          setSweepError(
            err instanceof ApiError
              ? `HTTP ${err.status}: ${err.detail}`
              : err instanceof Error
                ? err.message
                : "Sweep failed",
          );
          setSweepLoading(false);
        });
    },
    [config, engine, health?.physical_cores_default, romRevision],
  );

  // Auto-trigger sweep ONCE when Tab 3 opens on a preset in mojo mode (never on M5 option edits, slider drag, or mid-ROM swap)
  useEffect(() => {
    if (
      activeTab === "exergy" &&
      initialized &&
      !romBusy &&
      engine === "mojo" &&
      (health?.mojo_available ?? true) &&
      activePresetId !== null &&
      !sweepLoading &&
      autoSweepTriggeredForRef.current !== `${activePresetId}:${thermalSweepFp}`
    ) {
      autoSweepTriggeredForRef.current = `${activePresetId}:${thermalSweepFp}`;
      runSweep();
    }
  }, [
    activeTab,
    initialized,
    romBusy,
    engine,
    health?.mojo_available,
    activePresetId,
    thermalSweepFp,
    sweepLoading,
    runSweep,
  ]);

  // 4. Benchmark Both (Mojo AVX2 vs Python SciPy on active config)
  const handleBenchmarkBoth = useCallback(() => {
    if (isBenchmarking) return;
    benchAbortRef.current?.abort();
    const controller = new AbortController();
    benchAbortRef.current = controller;
    const reqId = ++benchReqIdRef.current;
    const startSimReqId = simReqIdRef.current;

    setIsBenchmarking(true);
    setApiError(null);

    void (async () => {
      try {
        const mj = await postSimulate(
          { config, engine: "mojo", feasibility_options: feasOptionsRef.current },
          controller.signal,
        );
        const py = await postSimulate(
          { config, engine: "python", feasibility_options: feasOptionsRef.current },
          controller.signal,
        );
        if (controller.signal.aborted || benchReqIdRef.current !== reqId) return;
        const speedup = py.solve_time_ms / Math.max(mj.solve_time_ms, 1e-6);
        setBenchmark({
          mojoMs: mj.solve_time_ms,
          pythonMs: py.solve_time_ms,
          speedup,
        });
        if (simReqIdRef.current === startSimReqId) {
          setSimulation(engineRef.current === "mojo" ? mj : py);
        }
      } catch (err) {
        if (controller.signal.aborted || benchReqIdRef.current !== reqId) return;
        if (err instanceof ApiError) {
          setApiError({ status: err.status, detail: err.detail });
        } else {
          setApiError({
            status: 0,
            detail: err instanceof Error ? err.message : "Benchmark failed",
          });
        }
      } finally {
        if (benchReqIdRef.current === reqId) {
          benchAbortRef.current = null;
          setIsBenchmarking(false);
        }
      }
    })();
  }, [config, isBenchmarking]);

  // 5. ROM upload & reset (aborts & invalidates any prior/in-flight 2D sweep immediately)
  const handleUploadRom = useCallback(
    async (rom: HydrodynamicROM) => {
      clearAndCancelSweep();
      setRomBusy(true);
      setRomError(null);
      try {
        const resp = await postRom(rom);
        setActiveRom(resp.summary);
        setRomRevision((r) => r + 1);
      } catch (err) {
        setRomError(
          err instanceof ApiError
            ? `HTTP ${err.status}: ${err.detail}`
            : err instanceof Error
              ? err.message
              : "ROM upload failed",
        );
      } finally {
        setRomBusy(false);
      }
    },
    [clearAndCancelSweep],
  );

  const handleResetRom = useCallback(async () => {
    clearAndCancelSweep();
    setRomBusy(true);
    setRomError(null);
    try {
      await deleteRom();
      setActiveRom(null);
      setRomRevision((r) => r + 1);
    } catch (err) {
      setRomError(err instanceof Error ? err.message : "ROM reset failed");
    } finally {
      setRomBusy(false);
    }
  }, [clearAndCancelSweep]);

  const handlePatchConfig = useCallback((patch: Partial<SimulationConfig>) => {
    setConfig((prev) => ({ ...prev, ...patch }));
  }, []);

  const handlePatchFeasibilityOptions = useCallback((patch: Partial<FeasibilityOptions>) => {
    setFeasibilityOptions((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleResetFeasibilityOptions = useCallback(() => {
    setFeasibilityOptions(DEFAULT_FEASIBILITY_OPTIONS);
  }, []);

  const handleRetryFeasibility = useCallback(() => {
    setFeasRetryNonce((n) => n + 1);
  }, []);

  const handleSelectPreset = useCallback((preset: PresetItem) => {
    setConfig(preset.config);
  }, []);

  const handleSelectOperatingPoint = useCallback((nStages: number, concRatio: number) => {
    setConfig((prev) => ({
      ...prev,
      n_stages: nStages,
      concentration_ratio: concRatio,
    }));
  }, []);

  // Single-response full-precision buoy angles for the Wave-Pitch Explainer
  const currentBuoyAngles = useMemo<ImportedBuoyAngles | null>(
    () =>
      simulation
        ? {
            thetaMaxDeg: simulation.optics_wave.theta_max_deg,
            tpS: simulation.config.tp_s,
            acceptHalfDeg: simulation.optics_wave.theta_accept_deg,
            sigmaBeamRad: simulation.config.sigma_beam_rad,
            concentrationRatio: simulation.config.concentration_ratio,
          }
        : null,
    [simulation],
  );

  // Strictly key M5 feasibility display to active (config, feasibilityOptions) — never fall back to stale SimulateResponse
  const feasibilityView = useMemo(
    () =>
      resolveFeasibilityViewState(
        evaluatedFeasibility,
        config,
        feasibilityOptions,
        feasibilityBusy || !initialized,
      ),
    [evaluatedFeasibility, config, feasibilityOptions, feasibilityBusy, initialized],
  );

  const mainGridClass =
    zone3View === "thermal"
      ? "grid grid-cols-1 lg:grid-cols-[minmax(310px,384px)_1fr] min-h-0 min-w-0 lg:overflow-hidden"
      : zone3View === "packaging"
        ? "grid grid-cols-1 lg:grid-cols-[minmax(360px,460px)_1fr] min-h-0 min-w-0 lg:overflow-hidden"
        : "grid grid-cols-1 lg:grid-cols-[minmax(330px,390px)_1fr] xl:grid-cols-[minmax(268px,295px)_minmax(328px,368px)_minmax(475px,1fr)] min-h-0 min-w-0 xl:overflow-hidden";

  const shellOverflowClass =
    zone3View === "split"
      ? "flex min-h-dvh xl:h-dvh xl:overflow-hidden flex-col bg-[var(--surface-canvas)] text-[var(--text-primary)]"
      : "flex min-h-dvh lg:h-dvh lg:overflow-hidden flex-col bg-[var(--surface-canvas)] text-[var(--text-primary)]";

  const bodyOverflowClass =
    zone3View === "split"
      ? "grid flex-1 grid-cols-1 lg:grid-cols-[276px_1fr] min-h-0 xl:overflow-hidden"
      : "grid flex-1 grid-cols-1 lg:grid-cols-[276px_1fr] min-h-0 lg:overflow-hidden";

  return (
    <div className={shellOverflowClass}>
      {/* Zone 1: Top Header & Primary KPI Strip */}
      <TopHeader
        health={health}
        engine={engine}
        onEngineChange={setEngine}
        presets={presets}
        activePresetId={activePresetId}
        onSelectPreset={handleSelectPreset}
        simulation={simulation}
        feasibility={feasibilityView.currentFeasibility}
        feasibilityStatus={feasibilityView.headerStatus}
        isLoading={isLoading}
        isSlowSolve={isSlowSolve}
        isBenchmarking={isBenchmarking}
        benchmark={benchmark}
        onBenchmarkBoth={handleBenchmarkBoth}
        onOpenExplainer={() => setExplainerOpen(true)}
        apiError={apiError}
      />

      {/* Zones 2, 3 & 4: Bounded Desktop Engineering Workbench */}
      <div className={bodyOverflowClass}>
        {/* Zone 2: Left Control Rail */}
        <ControlRail
          config={config}
          onPatchConfig={handlePatchConfig}
          activeRom={activeRom}
          romBusy={romBusy}
          romError={romError}
          onUploadRom={handleUploadRom}
          onResetRom={handleResetRom}
        />

        {/* Zone 3 (Thermal / To-Scale M5 / Split) + Zone 4 inside semantic <main> landmark */}
        <main className={mainGridClass}>
          {(zone3View === "thermal" || zone3View === "split") && (
            <BuoySchematic
              simulation={simulation}
              onOpenExplainer={() => setExplainerOpen(true)}
              zone3View={zone3View}
              onZone3ViewChange={setZone3View}
              m4RaoReferenceOnly={
                feasibilityView.currentFeasibility?.m4_rao_reference_only ?? false
              }
              m4RaoReferenceReason={
                feasibilityView.currentFeasibility?.m4_rao_reference_reason ?? ""
              }
            />
          )}

          {(zone3View === "packaging" || zone3View === "split") && (
            <PhysicalFeasibilityPanel
              feasibility={feasibilityView.currentFeasibility}
              stalePreviewFeasibility={feasibilityView.stalePreviewFeasibility}
              headerStatus={feasibilityView.headerStatus}
              options={feasibilityOptions}
              busy={feasibilityBusy}
              error={feasibilityError}
              zone3View={zone3View}
              onZone3ViewChange={setZone3View}
              onPatchOptions={handlePatchFeasibilityOptions}
              onResetOptions={handleResetFeasibilityOptions}
              onRetry={handleRetryFeasibility}
            />
          )}

          {/* Zone 4: Right Telemetry Deck (3 Accessible Tabs) */}
          <TelemetryDeck
            activeTab={activeTab}
            onTabChange={setActiveTab}
            simulation={simulation}
            engine={engine}
            mojoAvailable={health?.mojo_available ?? true}
            sweep={sweep}
            sweepLoading={sweepLoading}
            sweepStale={sweepStale}
            sweepError={sweepError}
            onRunSweep={runSweep}
            onSelectOperatingPoint={handleSelectOperatingPoint}
          />
        </main>
      </div>

      {/* Mandatory Interactive Wave-Pitch Explainer Modal (<dialog>) */}
      <WavePitchExplainerModal
        open={explainerOpen}
        onClose={() => setExplainerOpen(false)}
        currentBuoyAngles={currentBuoyAngles}
      />
    </div>
  );
}
