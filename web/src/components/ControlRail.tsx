import { useRef, useState, type ChangeEvent } from "react";
import { AlertTriangle, Layers, RotateCcw, Sun, Upload, Waves } from "lucide-react";
import {
  T_REF_K,
  U_WALL_DROPWISE_W_M2_K,
  U_WALL_FILMWISE_W_M2_K,
  type ActiveROMSummary,
  type HydrodynamicROM,
  type OpticalTrackingMode,
  type SimulationConfig,
} from "../types/api";
import { SliderField } from "./SliderField";

interface ControlRailProps {
  config: SimulationConfig;
  onPatchConfig: (patch: Partial<SimulationConfig>) => void;
  activeRom: ActiveROMSummary | null;
  romBusy: boolean;
  romError: string | null;
  onUploadRom: (rom: HydrodynamicROM) => Promise<void>;
  onResetRom: () => Promise<void>;
}

export function ControlRail({
  config,
  onPatchConfig,
  activeRom,
  romBusy,
  romError,
  onUploadRom,
  onResetRom,
}: ControlRailProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [localParseError, setLocalParseError] = useState<string | null>(null);

  const isDropwise = Math.abs(config.u_wall_w_m2_k - U_WALL_DROPWISE_W_M2_K) <=
    Math.abs(config.u_wall_w_m2_k - U_WALL_FILMWISE_W_M2_K);

  const seaTempC = config.t_sea_k - T_REF_K;

  const isTpOutOfRomRange = Boolean(
    activeRom &&
      (config.tp_s < activeRom.period_min_s - 1e-9 ||
        config.tp_s > activeRom.period_max_s + 1e-9),
  );
  const isNarrowRomGrid = Boolean(
    activeRom &&
      (activeRom.period_min_s > 2.0 + 1e-9 || activeRom.period_max_s < 30.0 - 1e-9),
  );

  async function handleFileChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    setLocalParseError(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as HydrodynamicROM;
      await onUploadRom(parsed);
    } catch (err) {
      setLocalParseError(
        err instanceof Error ? `Invalid JSON file: ${err.message}` : "Failed to parse ROM JSON",
      );
    }
  }

  return (
    <aside
      aria-label="Engineering parameters"
      className="flex flex-col gap-3 min-h-0 overflow-y-auto border-r border-slate-800/90 bg-[#0b1222]/90 p-3.5"
    >
      <div className="flex items-center justify-between border-b border-slate-800/80 pb-2">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Bounded Engineering Inputs
        </h2>
        <span className="font-mono-num text-[10px] text-slate-500">FFI ABI v1</span>
      </div>

      {/* Group 1: Optics & Geometry */}
      <fieldset className="space-y-3 rounded-lg border border-slate-800/90 bg-slate-950/50 p-3">
        <legend className="flex items-center gap-1.5 px-1 text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
          <Sun className="h-3.5 w-3.5" aria-hidden="true" />
          Optics &amp; Geometry
        </legend>

        <SliderField
          label="Aperture Area"
          symbol="A_ap"
          unit="m²"
          value={config.aperture_area_m2}
          min={0.25}
          max={25.0}
          step={0.01}
          decimals={2}
          showNumericInput
          tooltip="Solar collector aperture area [0.25–25.0 m²]. Directly scales incident DNI/DHI power and receiver absorber area A_abs = A_ap / C."
          onChange={(val) => onPatchConfig({ aperture_area_m2: val })}
        />

        <SliderField
          label="Concentration Ratio"
          symbol="C"
          unit="×"
          value={config.concentration_ratio}
          min={1.0}
          max={15.0}
          step={0.5}
          decimals={1}
          tooltip="Geometric concentration ratio C [1.0–15.0×]. Sets 2D meridional acceptance half-angle θ_accept = arcsin(1/C) and cuts quartz window loss area A_abs = A_ap / C."
          onChange={(val) => onPatchConfig({ concentration_ratio: val })}
        />

        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-200">Optical Tracking Mode</span>
            <span className="font-mono-num text-[10px] text-slate-400">
              mode={config.optical_tracking_mode}
            </span>
          </div>
          <div
            role="group"
            aria-label="Optical tracking mode"
            className="grid grid-cols-2 gap-1 rounded-md border border-slate-800 bg-slate-900/90 p-0.5"
          >
            {(
              [
                [0, "Idealized Diurnal"],
                [1, "Fixed Zenith"],
              ] as Array<[OpticalTrackingMode, string]>
            ).map(([mode, label]) => {
              const active = config.optical_tracking_mode === mode;
              return (
                <button
                  key={mode}
                  type="button"
                  aria-pressed={active}
                  onClick={() => onPatchConfig({ optical_tracking_mode: mode })}
                  className={`rounded px-2 py-1.5 text-[11px] font-medium transition-colors ${
                    active
                      ? "bg-cyan-500/20 text-cyan-100 border border-cyan-400/50"
                      : "text-slate-400 hover:text-slate-200 border border-transparent"
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>
        </div>

        <SliderField
          label="Spray Fouling Factor"
          symbol="τ_spray"
          unit=""
          value={config.tau_spray}
          min={0.5}
          max={1.0}
          step={0.01}
          decimals={2}
          tooltip="Optical transmittance multiplier [0.50–1.00] accounting for dried marine salt-spray haze on the dome."
          onChange={(val) => onPatchConfig({ tau_spray: val })}
        />
      </fieldset>

      {/* Group 2: MED Cascade */}
      <fieldset className="space-y-3 rounded-lg border border-slate-800/90 bg-slate-950/50 p-3">
        <legend className="flex items-center gap-1.5 px-1 text-[11px] font-semibold uppercase tracking-wider text-sky-300">
          <Layers className="h-3.5 w-3.5" aria-hidden="true" />
          MED Cascade
        </legend>

        <SliderField
          label="MED Stage Count"
          symbol="N"
          unit="stages"
          value={config.n_stages}
          min={1}
          max={12}
          step={1}
          decimals={0}
          accentColor="#38bdf8"
          tooltip="Number of opaque variable-pressure distillation stages [1–12]. Extra effects recycle latent heat but accumulate parasitic BPE."
          onChange={(val) => onPatchConfig({ n_stages: Math.round(val) })}
        />

        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-200">Wall Condensation Regime</span>
            <span className="font-mono-num text-[10px] text-slate-400">
              {Math.round(config.u_wall_w_m2_k)} W/(m²·K)
            </span>
          </div>
          <div
            role="group"
            aria-label="Wall condensation regime"
            className="grid grid-cols-2 gap-1 rounded-md border border-slate-800 bg-slate-900/90 p-0.5"
          >
            <button
              type="button"
              aria-pressed={isDropwise}
              onClick={() => onPatchConfig({ u_wall_w_m2_k: U_WALL_DROPWISE_W_M2_K })}
              className={`rounded px-2 py-1.5 text-[11px] font-medium transition-colors ${
                isDropwise
                  ? "bg-sky-500/20 text-sky-100 border border-sky-400/50"
                  : "text-slate-400 hover:text-slate-200 border border-transparent"
              }`}
            >
              Dropwise (5,200)
            </button>
            <button
              type="button"
              aria-pressed={!isDropwise}
              onClick={() => onPatchConfig({ u_wall_w_m2_k: U_WALL_FILMWISE_W_M2_K })}
              className={`rounded px-2 py-1.5 text-[11px] font-medium transition-colors ${
                !isDropwise
                  ? "bg-amber-500/20 text-amber-100 border border-amber-400/50"
                  : "text-slate-400 hover:text-slate-200 border border-transparent"
              }`}
            >
              Filmwise (2,200)
            </button>
          </div>
        </div>

        <SliderField
          label="Recovery Ratio"
          symbol="R_w"
          unit=""
          value={config.recovery_ratio}
          min={0.1}
          max={0.65}
          step={0.01}
          decimals={2}
          accentColor="#38bdf8"
          tooltip="Total distillate-to-feed mass recovery fraction [0.10–0.65]. Higher recovery raises brine salinity concentration factor CF = 1/(1 - R_w) and lowers CaSO4 scaling margin."
          onChange={(val) => onPatchConfig({ recovery_ratio: val })}
        />
      </fieldset>

      {/* Group 3: Metocean & Hydrodynamics */}
      <fieldset className="space-y-3 rounded-lg border border-slate-800/90 bg-slate-950/50 p-3">
        <legend className="flex items-center gap-1.5 px-1 text-[11px] font-semibold uppercase tracking-wider text-emerald-300">
          <Waves className="h-3.5 w-3.5" aria-hidden="true" />
          Metocean &amp; Hydrodynamics
        </legend>

        <SliderField
          label="Significant Wave Height"
          symbol="H_s"
          unit="m"
          value={config.hs_m}
          min={0.0}
          max={15.0}
          step={0.1}
          decimals={1}
          accentColor="#10b981"
          tooltip="Significant sea-state wave height [0.0–15.0 m]. Increases spar pitch amplitude Θ_max (optical spill) while enhancing wave-assisted hull condenser cooling U_hull."
          onChange={(val) => onPatchConfig({ hs_m: val })}
        />

        <SliderField
          label="Peak Wave Period"
          symbol="T_p"
          unit="s"
          value={config.tp_s}
          min={2.0}
          max={30.0}
          step={0.5}
          decimals={1}
          accentColor="#10b981"
          tooltip="Dominant ocean swell peak period [2.0–30.0 s]. Spar pitch resonance occurs near T_n = 14.0 s."
          onChange={(val) => onPatchConfig({ tp_s: val })}
        />

        <SliderField
          label="Spar Pitch Damping"
          symbol="ζ"
          unit=""
          value={config.damping_zeta}
          min={0.05}
          max={0.8}
          step={0.01}
          decimals={2}
          accentColor="#10b981"
          tooltip="Heave-plate / hydrodynamic spar pitch damping ratio [0.05–0.80]. Lower damping amplifies pitch near T_p ≈ T_n."
          onChange={(val) => onPatchConfig({ damping_zeta: val })}
        />

        <SliderField
          label="Ambient Sea Temp"
          symbol="T_sea"
          unit="°C"
          value={seaTempC}
          min={5.0}
          max={40.0}
          step={0.5}
          decimals={1}
          accentColor="#10b981"
          tooltip="Ambient ocean sink & feed seawater temperature [5.0–40.0 °C]. Synchronously updates t_sea_k and t_amb_k in Kelvin."
          onChange={(valC) => {
            const k = Number((valC + T_REF_K).toFixed(4));
            onPatchConfig({ t_sea_k: k, t_amb_k: k });
          }}
        />
      </fieldset>

      {/* Group 4: Level-2 Hydrodynamic ROM Upload */}
      <div className="space-y-2 rounded-lg border border-slate-800/90 bg-slate-950/50 p-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            Level-2 Pitch RAO ROM
          </h3>
          <span
            className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
              activeRom
                ? "border border-emerald-500/50 bg-emerald-950/60 text-emerald-200"
                : "border border-slate-700 bg-slate-900 text-slate-400"
            }`}
          >
            {activeRom ? "Custom ROM Active" : "Analytical RAO"}
          </span>
        </div>

        {activeRom && (
          <div className="space-y-1.5">
            <div className="rounded border border-emerald-500/30 bg-emerald-950/25 px-2 py-1.5 text-[11px] text-emerald-100/90">
              <div className="font-medium truncate" title={activeRom.description}>
                {activeRom.description || "Uploaded rom_hydrodynamics.json"}
              </div>
              <div className="font-mono-num text-[10px] text-emerald-300/80 mt-0.5">
                rev #{activeRom.revision} ({activeRom.sha256_short.slice(0, 8)}) ·{" "}
                {activeRom.num_points} pts · T ∈ [{activeRom.period_min_s.toFixed(1)},{" "}
                {activeRom.period_max_s.toFixed(1)}] s · T<sub>n</sub>={activeRom.t_n_pitch_s}s
              </div>
              <div className="font-mono-num text-[10px] text-emerald-200/85 mt-0.5">
                Nominal ζ = {activeRom.damping_zeta.toFixed(2)} (overrides ζ slider)
              </div>
            </div>

            {isTpOutOfRomRange ? (
              <div
                role="status"
                className="flex items-start gap-1.5 rounded border border-amber-500/50 bg-amber-950/50 px-2 py-1.5 text-[10.5px] text-amber-100 leading-snug"
              >
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-300 mt-0.5" aria-hidden="true" />
                <span>
                  <span className="font-mono-num">
                    T<sub>p</sub> = {config.tp_s.toFixed(1)} s
                  </span>{" "}
                  lies outside uploaded ROM table{" "}
                  <span className="font-mono-num">
                    [{activeRom.period_min_s.toFixed(1)}, {activeRom.period_max_s.toFixed(1)}] s
                  </span>{" "}
                  — solver clamps RAO to nearest endpoint.
                </span>
              </div>
            ) : isNarrowRomGrid ? (
              <div
                role="status"
                className="flex items-start gap-1.5 rounded border border-amber-500/35 bg-amber-950/25 px-2 py-1 text-[10px] text-amber-200/90 leading-snug"
              >
                <AlertTriangle className="h-3 w-3 shrink-0 text-amber-300/90 mt-0.5" aria-hidden="true" />
                <span>
                  Partial period table{" "}
                  <span className="font-mono-num">
                    [{activeRom.period_min_s.toFixed(1)}, {activeRom.period_max_s.toFixed(1)}] s
                  </span>{" "}
                  (slider spans 2.0–30.0 s); outside periods clamp to endpoints.
                </span>
              </div>
            ) : null}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-1.5">
          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            aria-label="Upload rom_hydrodynamics.json"
            className="visually-hidden"
            onChange={(e) => void handleFileChange(e)}
          />
          <button
            type="button"
            disabled={romBusy}
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 hover:border-cyan-400/60 hover:text-cyan-200 disabled:opacity-50"
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{romBusy ? "Uploading…" : "Load rom_hydrodynamics.json"}</span>
          </button>

          {activeRom && (
            <button
              type="button"
              disabled={romBusy}
              onClick={() => void onResetRom()}
              className="inline-flex items-center gap-1 rounded-md border border-rose-500/40 bg-rose-950/40 px-2 py-1.5 text-[11px] font-medium text-rose-200 hover:bg-rose-950/70 disabled:opacity-50"
              title="Reset server pitch RAO back to the analytical damped harmonic spar model"
            >
              <RotateCcw className="h-3 w-3" aria-hidden="true" />
              <span>Reset</span>
            </button>
          )}
        </div>

        {(localParseError || romError) && (
          <p role="alert" className="text-[11px] text-rose-300 leading-snug">
            {localParseError ?? romError}
          </p>
        )}
      </div>
    </aside>
  );
}
