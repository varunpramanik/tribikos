import { useMemo, useState } from "react";
import { AlertTriangle, Grid, Info, Loader2, Play, ShieldAlert, Zap } from "lucide-react";
import type { PlotClickEvent, PlotData, PlotLayout } from "plotly.js-dist-min";
import type { EngineName, SimulateResponse, SweepResponse } from "../types/api";
import {
  formatFixed,
  formatHoursHHMM,
  formatKilojoules,
  formatMegajoules,
  formatMs,
  formatSigned,
} from "../utils/format";
import { PlotlyChart } from "./PlotlyChart";

type SweepMetric = "specific_yield_l_m2_day" | "yield_liters_day" | "gor";

interface ExergyTradespaceTabProps {
  simulation: SimulateResponse;
  engine: EngineName;
  mojoAvailable: boolean;
  sweep: SweepResponse | null;
  sweepLoading: boolean;
  sweepStale: boolean;
  sweepError: string | null;
  onRunSweep: (opts?: { engineOverride?: EngineName; compact?: boolean }) => void;
  onSelectOperatingPoint: (nStages: number, concRatio: number) => void;
}

export function ExergyTradespaceTab({
  simulation,
  engine,
  mojoAvailable,
  sweep,
  sweepLoading,
  sweepStale,
  sweepError,
  onRunSweep,
  onSelectOperatingPoint,
}: ExergyTradespaceTabProps) {
  const [metric, setMetric] = useState<SweepMetric>("specific_yield_l_m2_day");
  const { energy_exergy: ee, config } = simulation;

  const isFailed = !simulation.run_completed || !ee.energy_balance_closed;
  const validHHMM =
    simulation.last_valid_time_hours !== null
      ? formatHoursHHMM(simulation.last_valid_time_hours)
      : "none";
  const failHHMM =
    simulation.first_failed_time_hours !== null
      ? formatHoursHHMM(simulation.first_failed_time_hours)
      : "--:--";
  const horizonLabel = simulation.is_standard_24h
    ? "24-Hr"
    : `${(simulation.horizon_duration_s / 3600).toFixed(1)}-Hr`;

  // --- Closed First-Law Energy Split (MJ) — only rendered when energy_balance_closed ---
  const firstLawValuesMJ = useMemo(
    () => [
      (ee.e_ap_inc_j ?? 0) / 1e6,
      (ee.e_loss_opt_j ?? 0) / 1e6,
      (ee.q_loss_1_total_j ?? 0) / 1e6,
      (ee.q_hull_total_j ?? 0) / 1e6,
      (ee.delta_h_streams_net_j ?? 0) / 1e6,
      (ee.delta_h_1_j ?? 0) / 1e6,
    ],
    [ee],
  );

  const firstLawData = useMemo<PlotData[]>(() => {
    const labels = [
      "Incident Aperture E_ap",
      "Optical Loss E_opt",
      "Receiver Loss Q_loss,1",
      "Hull Condenser Q_hull",
      "Net Streams ΔH_streams",
      "Boiler Storage ΔH₁",
    ];
    return [
      {
        type: "bar",
        orientation: "h",
        y: [...labels].reverse(),
        x: [...firstLawValuesMJ].reverse(),
        marker: {
          color: [
            "#a78bfa",
            "#38bdf8",
            "#0ea5e9",
            "#f97316",
            "#64748b",
            "#fbbf24",
          ],
        },
        text: [...firstLawValuesMJ].reverse().map((v) => `${v.toFixed(2)} MJ`),
        textposition: "outside",
        cliponaxis: false,
        textfont: { size: 10, color: "#cbd5e1" },
      },
    ];
  }, [firstLawValuesMJ]);

  const firstLawLayout = useMemo<PlotLayout>(() => {
    const maxValMj = Math.max(1, firstLawValuesMJ.reduce((m, v) => Math.max(m, v), 0));
    const minValMj = firstLawValuesMJ.reduce((m, v) => Math.min(m, v), 0);
    const xMin = minValMj < 0 ? Math.min(minValMj * 1.25, -0.24 * maxValMj) : 0;
    return {
      margin: { t: 8, r: 72, b: 32, l: 152 },
      xaxis: {
        title: { text: "Energy (MJ)", font: { size: 10 } },
        range: [xMin, maxValMj * 1.2],
        zeroline: true,
        zerolinecolor: "rgba(148,163,184,0.35)",
        zerolinewidth: 1,
        gridcolor: "rgba(148,163,184,0.12)",
      },
      yaxis: { automargin: true },
      showlegend: false,
    };
  }, [firstLawValuesMJ]);

  // --- 2D Trade-Space Heatmap (Strictly Masked & Uninterpolated Across status === -1) ---
  const metricLabel =
    metric === "specific_yield_l_m2_day"
      ? "Specific Yield (L/(m²·day))"
      : metric === "yield_liters_day"
        ? "Daily Yield (L/day)"
        : "Gain Output Ratio (GOR)";

  const infeasibleCellCount = useMemo(() => {
    if (!sweep) return 0;
    if (typeof sweep.infeasible_cell_count === "number") {
      return sweep.infeasible_cell_count;
    }
    let count = 0;
    for (const row of sweep.cell_status_code) {
      for (const code of row) {
        if (code === -1) count += 1;
      }
    }
    return count;
  }, [sweep]);

  // Detect whether the active (N, C) point falls on a status === -1 cell in a fresh sweep
  const activeOperatingPointFailedInSweep = useMemo(() => {
    if (!sweep || sweepStale) return false;
    const rowIdx = sweep.stages.findIndex((n) => n === config.n_stages);
    const colIdx = sweep.concentrations.findIndex(
      (c) => Math.abs(c - config.concentration_ratio) < 1e-6,
    );
    if (rowIdx < 0 || colIdx < 0) return false;
    return sweep.cell_status_code[rowIdx]?.[colIdx] === -1;
  }, [sweep, sweepStale, config.n_stages, config.concentration_ratio]);

  const heatmapData = useMemo<PlotData[]>(() => {
    if (!sweep) return [];

    const rawMetric =
      metric === "specific_yield_l_m2_day"
        ? sweep.specific_yield_l_m2_day
        : metric === "yield_liters_day"
          ? sweep.yield_liters_day
          : sweep.gor;

    // Defensively mask status === -1 to null across metric AND scaling contour grids
    const maskedMetric: Array<Array<number | null>> = sweep.cell_status_code.map(
      (statusRow, i) =>
        statusRow.map((code, j) => {
          if (code === -1) return null;
          const val = rawMetric[i]?.[j];
          return val !== null && val !== undefined && Number.isFinite(val) ? val : null;
        }),
    );

    const maskedScaling: Array<Array<number | null>> = sweep.cell_status_code.map(
      (statusRow, i) =>
        statusRow.map((code, j) => {
          if (code === -1) return null;
          const val = sweep.min_scaling_margin_k[i]?.[j];
          return val !== null && val !== undefined && Number.isFinite(val) ? val : null;
        }),
    );

    const unavailableOverlay: Array<Array<number | null>> = sweep.cell_status_code.map(
      (statusRow) => statusRow.map((code) => (code === -1 ? 1 : null)),
    );

    const physVerdicts = sweep.physical_feasibility_verdict ?? [];
    const physSpare = sweep.physical_spare_height_nominal_m ?? [];
    const customPhysicalLabels: string[][] = sweep.stages.map((_, i) =>
      sweep.concentrations.map((__, j) => {
        const verdict = physVerdicts[i]?.[j] ?? "UNDETERMINED";
        const spare = physSpare[i]?.[j];
        const spareTxt =
          spare !== null && spare !== undefined && Number.isFinite(spare)
            ? ` (nom spare = ${spare >= 0 ? "+" : ""}${spare.toFixed(2)} m)`
            : "";
        return `${verdict}${spareTxt}`;
      }),
    );

    const physFailX: number[] = [];
    const physFailY: number[] = [];
    const physUndetX: number[] = [];
    const physUndetY: number[] = [];
    sweep.stages.forEach((nVal, i) => {
      sweep.concentrations.forEach((cVal, j) => {
        const v = physVerdicts[i]?.[j];
        if (v === "FAIL") {
          physFailX.push(cVal);
          physFailY.push(nVal);
        } else if (v === "UNDETERMINED") {
          physUndetX.push(cVal);
          physUndetY.push(nVal);
        }
      });
    });

    return [
      {
        type: "heatmap",
        x: sweep.concentrations,
        y: sweep.stages,
        z: maskedMetric,
        customdata: customPhysicalLabels,
        zsmooth: false,
        connectgaps: false,
        hoverongaps: false,
        colorscale: "Viridis",
        colorbar: {
          title: { text: metricLabel, side: "right", font: { size: 10 } },
          thickness: 12,
          len: 0.92,
        },
        hovertemplate:
          "C = %{x:.1f}×<br>Stages N = %{y}<br>" +
          `${metricLabel}: %{z:.2f}<br>` +
          "Physical M5: %{customdata}<extra></extra>",
      },
      {
        type: "heatmap",
        name: "Unavailable (Status −1)",
        x: sweep.concentrations,
        y: sweep.stages,
        z: unavailableOverlay,
        customdata: customPhysicalLabels,
        zsmooth: false,
        zmin: 0,
        zmax: 1,
        showscale: false,
        hoverongaps: false,
        colorscale: [
          [0, "rgba(136, 19, 55, 0.52)"],
          [1, "rgba(136, 19, 55, 0.52)"],
        ],
        hovertemplate:
          "C = %{x:.1f}×<br>Stages N = %{y}<br>" +
          "<b>UNAVAILABLE — Failed Solve (Status −1)</b><br>" +
          "The solver reached a model limit or could not converge.<br>" +
          "Physical M5: %{customdata}<extra></extra>",
      },
      {
        type: "scatter",
        mode: "markers",
        name: "M5 Physical Fail",
        x: physFailX,
        y: physFailY,
        marker: {
          symbol: "x",
          size: 9,
          color: "#fb7185",
          line: { color: "#020617", width: 1.3 },
        },
        hoverinfo: "skip",
      },
      {
        type: "scatter",
        mode: "markers",
        name: "M5 Physical Undetermined",
        x: physUndetX,
        y: physUndetY,
        marker: {
          symbol: "diamond",
          size: 8.5,
          color: "rgba(2, 6, 23, 0.85)",
          line: { color: "#fbbf24", width: 2.0 },
        },
        hoverinfo: "skip",
      },
      {
        type: "contour",
        name: "3.0 K Warning",
        x: sweep.concentrations,
        y: sweep.stages,
        z: maskedScaling,
        connectgaps: false,
        showscale: false,
        contours: {
          coloring: "none",
          start: 3.0,
          end: 3.0,
          size: 1,
          showlabels: true,
          labelfont: { size: 9, color: "#fcd34d" },
        },
        line: { color: "#f59e0b", width: 2, dash: "dash" },
        hoverinfo: "skip",
      },
      {
        type: "contour",
        name: "0.0 K Critical Gypsum",
        x: sweep.concentrations,
        y: sweep.stages,
        z: maskedScaling,
        connectgaps: false,
        showscale: false,
        contours: {
          coloring: "none",
          start: 0.0,
          end: 0.0,
          size: 1,
          showlabels: true,
          labelfont: { size: 9, color: "#fda4af" },
        },
        line: { color: "#f43f5e", width: 2.5 },
        hoverinfo: "skip",
      },
      {
        type: "scatter",
        mode: "markers",
        name: "Active Operating Point",
        x: [config.concentration_ratio],
        y: [config.n_stages],
        marker: {
          symbol: "cross-thin",
          size: 15,
          color: "#ffffff",
          line: {
            color:
              activeOperatingPointFailedInSweep || !simulation.run_completed
                ? "#fb7185"
                : "#22d3ee",
            width: 2.5,
          },
        },
        hovertemplate: `Active: C = ${config.concentration_ratio.toFixed(1)}×, N = ${config.n_stages}${
          activeOperatingPointFailedInSweep || !simulation.run_completed
            ? " (FAILED / Status −1)"
            : ""
        }<extra></extra>`,
      },
    ];
  }, [
    sweep,
    metric,
    metricLabel,
    config.concentration_ratio,
    config.n_stages,
    activeOperatingPointFailedInSweep,
    simulation.run_completed,
  ]);

  const heatmapLayout = useMemo<PlotLayout>(
    () => ({
      margin: { t: 12, r: 74, b: 38, l: 48 },
      xaxis: {
        title: { text: "Concentration Ratio C (×)", font: { size: 10 } },
        gridcolor: "rgba(148,163,184,0.12)",
      },
      yaxis: {
        title: { text: "MED Stage Count N", font: { size: 10 } },
        dtick: 1,
        gridcolor: "rgba(148,163,184,0.12)",
      },
      showlegend: false,
    }),
    [],
  );

  function handlePlotClick(evt: PlotClickEvent) {
    const pt = evt.points?.[0];
    if (!pt) return;
    const xVal = typeof pt.x === "number" ? pt.x : Number(pt.x);
    const yVal = typeof pt.y === "number" ? pt.y : Number(pt.y);
    if (Number.isFinite(xVal) && Number.isFinite(yVal)) {
      const clampedN = Math.max(1, Math.min(12, Math.round(yVal)));
      const clampedC = Math.max(1, Math.min(15, Math.round(xVal * 2) / 2));
      onSelectOperatingPoint(clampedN, clampedC);
    }
  }

  return (
    <div className="space-y-3">
      {/* Sections 1 & 2: Closed First-Law Energy & Second-Law Diagnostics (withheld on failed runs) */}
      {isFailed ? (
        <div
          role="alert"
          className="rounded-lg border border-rose-500/60 bg-rose-950/35 p-3.5 space-y-2"
        >
          <div className="flex items-start gap-2">
            <ShieldAlert className="h-4 w-4 shrink-0 text-rose-300 mt-0.5" aria-hidden="true" />
            <div>
              <h3 className="text-xs font-semibold text-rose-100">
                Closed Energy &amp; Exergy Balance Withheld (Failed Run — Status −1)
              </h3>
              <p className="mt-1 font-mono-num text-[11px] text-rose-200">
                Last valid plotted sample: <strong>t = {validHHMM}</strong> · First failed sample:{" "}
                <strong>t = {failHHMM}</strong>
              </p>
              <p className="mt-1 text-[11px] text-rose-200/90 leading-snug">
                All cumulative First-Law energy and Second-Law exergy integrals are withheld as{" "}
                <span className="font-mono-num">null</span> on incomplete runs because internal{" "}
                <span className="font-mono-num">RK45</span> substeps halted inside{" "}
                <span className="font-mono-num">({validHHMM}, {failHHMM}]</span> before completing
                the modeled horizon, leaving no aligned closed-horizon energy budget.
              </p>
            </div>
          </div>
        </div>
      ) : (
        <>
          {/* Section 1: Closed First-Law Energy Split */}
          <div className="rounded-lg border border-slate-800/90 bg-slate-950/60 p-2.5">
            <h3 className="text-xs font-semibold text-slate-200 mb-1">
              Closed {horizonLabel} First-Law Energy Balance (MJ)
            </h3>
            <PlotlyChart
              data={firstLawData}
              layout={firstLawLayout}
              height={185}
              ariaLabel="Closed First-Law energy split across optical loss, receiver loss, hull rejection, streams, and boiler storage"
            />
          </div>

          {/* Section 2: Scoped Second-Law Reference Diagnostics */}
          <div className="rounded-lg border border-slate-800/90 bg-slate-950/70 p-3 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-xs font-semibold text-slate-200">
                Scoped Second-Law Reference Diagnostics (Dead State T₀ = T_sea)
              </h3>
              <span className="font-mono-num text-[10px] text-slate-400">
                w_min,sep = {formatFixed(ee.w_min_sep_j_kg / 1000, 2)} kJ/kg
              </span>
            </div>

            <div className="grid grid-cols-2 lg:grid-cols-4 gap-2 text-xs">
              <div className="rounded border border-slate-800 bg-slate-900/70 px-2.5 py-2">
                <div className="text-[10px] text-slate-400">Thermal Exergy In Ξ_in</div>
                <div className="mt-0.5 font-mono-num text-sm font-semibold text-amber-200">
                  {formatMegajoules(ee.exergy_thermal_in_j, 3)}
                </div>
                <div className="font-mono-num text-[10px] text-slate-500">
                  {formatKilojoules(ee.exergy_thermal_in_j, 1)}
                </div>
              </div>

              <div className="rounded border border-slate-800 bg-slate-900/70 px-2.5 py-2">
                <div className="text-[10px] text-slate-400">Receiver Exergy Loss Ξ_loss,1</div>
                {!ee.exergy_loss_1_available || ee.exergy_loss_1_j === null ? (
                  <>
                    <div className="mt-0.5 font-mono-num text-sm font-semibold text-slate-400">
                      Unavailable
                    </div>
                    <div className="text-[10px] text-slate-500">Coarse output sampling</div>
                  </>
                ) : (
                  <>
                    <div className="mt-0.5 font-mono-num text-sm font-semibold text-orange-300">
                      {formatMegajoules(ee.exergy_loss_1_j, 3)}
                    </div>
                    <div className="font-mono-num text-[10px] text-slate-500">
                      {formatKilojoules(ee.exergy_loss_1_j, 1)}
                    </div>
                  </>
                )}
              </div>

              <div className="rounded border border-slate-800 bg-slate-900/70 px-2.5 py-2">
                <div className="text-[10px] text-slate-400">Rev. Separation Bench W_rev</div>
                <div className="mt-0.5 font-mono-num text-sm font-semibold text-emerald-300">
                  {formatKilojoules(ee.w_rev_bench_j, 2)}
                </div>
                <div className="font-mono-num text-[10px] text-slate-500">
                  {formatMegajoules(ee.w_rev_bench_j, 4)}
                </div>
              </div>

              <div className="rounded border border-slate-800 bg-slate-900/70 px-2.5 py-2">
                <div className="text-[10px] text-slate-400">Signed Unallocated Ξ_unalloc</div>
                {!ee.exergy_loss_1_available || ee.exergy_unalloc_j === null ? (
                  <>
                    <div className="mt-0.5 font-mono-num text-sm font-semibold text-slate-400">
                      Unavailable
                    </div>
                    <div className="text-[10px] text-slate-500">Coarse output sampling</div>
                  </>
                ) : (
                  <>
                    <div
                      className={`mt-0.5 font-mono-num text-sm font-semibold ${
                        ee.exergy_unalloc_j < 0 ? "text-violet-300" : "text-sky-200"
                      }`}
                    >
                      {formatSigned(ee.exergy_unalloc_j / 1e6, 3)} MJ
                    </div>
                    <div className="font-mono-num text-[10px] text-slate-500">
                      {formatSigned(ee.exergy_unalloc_j / 1e3, 1)} kJ
                    </div>
                  </>
                )}
              </div>
            </div>

            <p className="flex items-start gap-1.5 text-[11px] text-slate-400 leading-snug">
              <Info className="h-3.5 w-3.5 shrink-0 text-sky-400 mt-0.5" aria-hidden="true" />
              <span>
                Per <span className="font-mono-num text-slate-300">PHYSICS_SPEC.md §4.4</span>,{" "}
                <strong className="text-slate-300">Ξ_unalloc = Ξ_in − Ξ_loss,1 − W_rev,bench</strong>{" "}
                is reported strictly signed (never clamped) and bundles internal heat-transfer
                irreversibility, warm brine/distillate exit streams, and stored Stage-1 thermal
                exergy <span className="font-mono-num text-slate-300">ΔB₁</span> — it is not pure
                exergy destruction alone.
              </span>
            </p>
          </div>
        </>
      )}

      {/* Section 3: Live 2D Trade-Space Heatmap (N x C) */}
      <div className="rounded-lg border border-slate-800/90 bg-slate-950/70 p-3 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="flex items-center gap-1.5 text-xs font-semibold text-slate-100">
              <Grid className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
              Live 2D Trade-Space Explorer: {metricLabel} (click cell to apply)
            </h3>
            {sweep && (
              <p className="font-mono-num text-[10px] text-slate-400 mt-0.5">
                {sweep.grid_cells} cells solved in {formatMs(sweep.solve_time_ms)} ({sweep.engine},{" "}
                {sweep.num_workers_used} worker{sweep.num_workers_used > 1 ? "s" : ""})
                {!sweep.is_standard_24h &&
                  ` · ${(sweep.horizon_duration_s / 3600).toFixed(1)}h horizon`}
              </p>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {sweepStale && sweep && (
              <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/50 bg-amber-950/60 px-2 py-0.5 text-[10px] font-medium text-amber-200">
                <AlertTriangle className="h-3 w-3" aria-hidden="true" />
                Stale — click Run 2D Sweep to refresh
              </span>
            )}

            {infeasibleCellCount > 0 && (
              <span
                className="inline-flex items-center gap-1 rounded-full border border-rose-500/60 bg-rose-950/70 px-2 py-0.5 text-[10px] font-semibold text-rose-200"
                title="One or more grid cells returned solver status -1 (INFEASIBLE_OR_NONCONVERGED) and are masked uninterpolated"
              >
                <ShieldAlert className="h-3 w-3 text-rose-300" aria-hidden="true" />
                {infeasibleCellCount} unavailable (Status −1) cell
                {infeasibleCellCount > 1 ? "s" : ""}
              </span>
            )}

            <button
              type="button"
              disabled={sweepLoading}
              onClick={() =>
                onRunSweep(
                  engine === "python" && mojoAvailable ? { engineOverride: "mojo" } : undefined,
                )
              }
              className="inline-flex items-center gap-1.5 rounded-md border border-cyan-500/50 bg-cyan-950/60 px-2.5 py-1 text-xs font-semibold text-cyan-100 hover:bg-cyan-900/70 disabled:opacity-50"
            >
              {sweepLoading ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              ) : engine === "python" && mojoAvailable ? (
                <Zap className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
              ) : (
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span>
                {sweepLoading
                  ? "Running 2D Sweep…"
                  : engine === "python" && mojoAvailable
                    ? "Run Fast Mojo AVX2 Sweep (12×15)"
                    : "Run 2D Trade-Space Sweep"}
              </span>
            </button>
          </div>
        </div>

        {/* Active Operating Point Failed Callout */}
        {(activeOperatingPointFailedInSweep || !simulation.run_completed) && (
          <div
            role="alert"
            className="flex items-center gap-2 rounded-md border border-rose-500/60 bg-rose-950/55 px-2.5 py-1.5 text-[11px] text-rose-100"
          >
            <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-rose-300" aria-hidden="true" />
            <span>
              Selected operating point{" "}
              <strong className="font-mono-num">
                (N = {config.n_stages}, C = {config.concentration_ratio.toFixed(1)}×)
              </strong>{" "}
              returned <strong>Status −1</strong> (the solver reached a model limit or could not
              converge) — masked out of valid yield &amp; contour surfaces.
            </span>
          </div>
        )}

        {/* Accurate Python Engine Sweep Guidance */}
        {engine === "python" && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-amber-500/40 bg-amber-950/35 px-2.5 py-1.5 text-[11px] text-amber-100">
            <span>
              Python SciPy RK45 takes ~15–28 s per cell (~40–80 min for a full 180-cell sequential
              grid on Kaby Lake). Use Mojo AVX2 (12×15 in ~2–3 s) or run a coarse preview:
            </span>
            <div className="flex flex-wrap items-center gap-1.5">
              {mojoAvailable && (
                <button
                  type="button"
                  disabled={sweepLoading}
                  onClick={() => onRunSweep({ engineOverride: "mojo" })}
                  className="inline-flex items-center gap-1 rounded border border-cyan-400/50 bg-cyan-950/70 px-2 py-0.5 text-[11px] font-medium text-cyan-100 hover:bg-cyan-900/70"
                >
                  <Zap className="h-3 w-3 text-cyan-300" aria-hidden="true" />
                  Fast Mojo AVX2 (12×15, ~2–3 s)
                </button>
              )}
              <button
                type="button"
                disabled={sweepLoading}
                onClick={() => onRunSweep({ engineOverride: "python", compact: true })}
                className="rounded border border-amber-400/50 bg-amber-950/70 px-2 py-0.5 text-[11px] font-medium text-amber-100 hover:bg-amber-900/70"
              >
                3×3 Coarse Python Preview (~1–2 min)
              </button>
            </div>
          </div>
        )}

        {/* Metric Toggle + Non-Overlapping HTML Legend */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div
            role="group"
            aria-label="Heatmap metric"
            className="inline-flex rounded-md border border-slate-800 bg-slate-900/90 p-0.5 text-[11px]"
          >
            {(
              [
                ["specific_yield_l_m2_day", "Specific Yield (L/m²·d)"],
                ["yield_liters_day", "Total Yield (L/d)"],
                ["gor", "GOR"],
              ] as Array<[SweepMetric, string]>
            ).map(([key, lbl]) => (
              <button
                key={key}
                type="button"
                aria-pressed={metric === key}
                onClick={() => setMetric(key)}
                className={`rounded px-2 py-1 font-medium transition-colors ${
                  metric === key
                    ? "bg-cyan-500/20 text-cyan-100 border border-cyan-400/40"
                    : "text-slate-400 hover:text-slate-200 border border-transparent"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-3 text-[10px] text-slate-300">
            <span className="inline-flex items-center gap-1">
              <span className="font-mono-num font-bold text-cyan-300 text-xs leading-none">+</span>
              Active Operating Point
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="inline-block h-2.5 w-3 rounded-[2px] border border-rose-500/60 bg-rose-900/65" />
              Unavailable (Status −1)
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="inline-block h-0.5 w-4 bg-rose-500" />
              0.0 K Critical Gypsum
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-amber-400" />
              3.0 K Warning
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="font-mono-num font-bold text-rose-400 leading-none">✕</span>
              M5 Physical Fail
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-2.5 w-2.5 rotate-45 border-[1.5px] border-amber-400 bg-slate-950"
                aria-hidden="true"
              />
              M5 Undetermined
            </span>
          </div>
        </div>

        {sweepError && (
          <div
            role="alert"
            className="rounded border border-rose-500/50 bg-rose-950/60 px-2.5 py-1.5 text-xs text-rose-200"
          >
            Sweep error: {sweepError}
          </div>
        )}

        {sweep ? (
          <>
            <PlotlyChart
              data={heatmapData}
              layout={heatmapLayout}
              height={285}
              ariaLabel="2D discrete heatmap of daily freshwater yield across stage count N and concentration ratio C with uninterpolated unavailable cells, M5 physical feasibility markers, and gypsum scaling contour curves"
              onClick={handlePlotClick}
            />
            <p className="text-[10.5px] text-slate-400 leading-snug">
              Heatmap shading shows <strong>thermal performance</strong>; overlaid{" "}
              <span className="font-mono-num font-bold text-rose-300">✕</span> (FAIL) and{" "}
              <span
                className="mx-0.5 inline-block h-2 w-2 rotate-45 border-[1.5px] border-amber-400 bg-slate-950 align-middle"
                aria-hidden="true"
              />{" "}
              (UNDETERMINED) markers track{" "}
              <strong>M5 physical packaging &amp; hydrostatic feasibility</strong> on the fixed
              reference hull (unmarked valid cells pass M5).
            </p>
          </>
        ) : (
          <div className="flex h-[240px] flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-slate-700/80 bg-slate-900/40 text-center px-4">
            {sweepLoading ? (
              <>
                <Loader2 className="h-6 w-6 animate-spin text-cyan-400" aria-hidden="true" />
                <p className="text-xs text-slate-300">
                  Evaluating 2D trade-space grid across physical cores…
                </p>
              </>
            ) : (
              <>
                <Grid className="h-6 w-6 text-slate-500" aria-hidden="true" />
                <p className="text-xs text-slate-400">
                  Click <strong>Run 2D Trade-Space Sweep</strong> to map Stages N ∈ [1..12] ×
                  Concentration C ∈ [1..15×] with overlaid gypsum scaling contours.
                </p>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
