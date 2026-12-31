import { useMemo } from "react";
import { ShieldAlert } from "lucide-react";
import type { PlotData, PlotLayout } from "plotly.js-dist-min";
import type { ScalingStatus, SimulateResponse } from "../types/api";
import { formatFixed, formatHoursHHMM, formatSigned } from "../utils/format";
import { PlotlyChart } from "./PlotlyChart";

interface CascadeTabProps {
  simulation: SimulateResponse;
}

function stageStatusPill(status: ScalingStatus): string {
  switch (status) {
    case "SAFE":
      return "bg-emerald-950/70 text-emerald-300 border-emerald-500/40";
    case "WARNING":
      return "bg-amber-950/70 text-amber-300 border-amber-500/50";
    case "CRITICAL_GYPSUM_SCALE":
      return "bg-rose-950/80 text-rose-200 border-rose-500/60";
  }
}

export function CascadeTab({ simulation }: CascadeTabProps) {
  const { stage_waterfall: wf, kpis } = simulation;
  const stages = wf.stages;
  const peakTimeStr = wf.t_peak_hours !== null ? formatHoursHHMM(wf.t_peak_hours) : "none";
  const isPartial = !simulation.run_completed || wf.is_partial;
  const isNon24hComplete = simulation.run_completed && !simulation.is_standard_24h;
  const validHHMM =
    simulation.last_valid_time_hours !== null
      ? formatHoursHHMM(simulation.last_valid_time_hours)
      : "none";
  const failHHMM =
    simulation.first_failed_time_hours !== null
      ? formatHoursHHMM(simulation.first_failed_time_hours)
      : "--:--";

  const stageLabels = useMemo(
    () => stages.map((s) => `S${s.stage_index}`),
    [stages],
  );

  const barValues = useMemo(
    () => stages.map((s) => s.yield_liters_day ?? s.yield_liters ?? 0),
    [stages],
  );

  const maxStageBar = useMemo(
    () => barValues.reduce((m, v) => Math.max(m, v), 0),
    [barValues],
  );

  const tempBpeData = useMemo<PlotData[]>(
    () => [
      {
        type: "scatter",
        mode: "lines+markers",
        name: "Brine Temp T_C (°C)",
        x: stageLabels,
        y: stages.map((s) => s.t_c_peak),
        line: { color: "#f97316", width: 2.2 },
        marker: { size: 7, color: "#fb923c" },
      },
      {
        type: "scatter",
        mode: "lines+markers",
        name: "Vapor Sat Temp T_v (°C)",
        x: stageLabels,
        y: stages.map((s) => s.t_v_c_peak),
        line: { color: "#38bdf8", width: 2, dash: "dot" },
        marker: { size: 6, color: "#7dd3fc" },
      },
      {
        type: "bar",
        name: "Parasitic BPE (K)",
        x: stageLabels,
        y: stages.map((s) => s.bpe_peak_k),
        yaxis: "y2",
        marker: { color: "rgba(244, 63, 94, 0.55)", line: { color: "#fb7185", width: 1 } },
        width: 0.42,
      },
    ],
    [stageLabels, stages],
  );

  const tempBpeLayout = useMemo<PlotLayout>(
    () => ({
      margin: { t: 30, r: 52, b: 28, l: 48 },
      xaxis: { gridcolor: "rgba(148,163,184,0.12)" },
      yaxis: {
        title: { text: "Temperature (°C)", font: { size: 10 } },
        gridcolor: "rgba(148,163,184,0.12)",
      },
      yaxis2: {
        title: { text: "BPE (K)", font: { size: 10, color: "#fda4af" } },
        overlaying: "y",
        side: "right",
        rangemode: "tozero",
        showgrid: false,
      },
      legend: {
        orientation: "h",
        y: 1.04,
        yanchor: "bottom",
        x: 0,
        font: { size: 10 },
      },
    }),
    [],
  );

  const yieldData = useMemo<PlotData[]>(
    () => [
      {
        type: "bar",
        name: "Stage Yield (L/day)",
        x: stageLabels,
        y: barValues,
        marker: {
          color: stages.map((s) =>
            s.stage_scaling_status === "CRITICAL_GYPSUM_SCALE"
              ? "#f43f5e"
              : s.stage_scaling_status === "WARNING"
                ? "#f59e0b"
                : "#22d3ee",
          ),
        },
        text: barValues.map((v) => `${v.toFixed(2)} L`),
        textposition: "outside",
        cliponaxis: false,
        textfont: { size: 10, color: "#cbd5e1" },
      },
    ],
    [stageLabels, stages, barValues],
  );

  const yieldLayout = useMemo<PlotLayout>(
    () => ({
      margin: { t: 18, r: 16, b: 28, l: 48 },
      xaxis: { gridcolor: "rgba(148,163,184,0.12)" },
      yaxis: {
        title: { text: "L / day", font: { size: 10 } },
        range: [0, Math.max(0.5, maxStageBar * 1.24)],
        gridcolor: "rgba(148,163,184,0.12)",
      },
      showlegend: false,
    }),
    [maxStageBar],
  );

  return (
    <div className="space-y-3">
      {isPartial && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-rose-500/65 bg-rose-950/75 px-3 py-2 text-xs text-rose-100"
        >
          <ShieldAlert className="h-4 w-4 shrink-0 text-rose-300 mt-0.5" aria-hidden="true" />
          <span>
            <strong>
              Saved Valid-Sample Snapshot (t = {peakTimeStr}; solver later failed between{" "}
              {validHHMM} and {failHHMM})
            </strong>{" "}
            — cumulative stage volumes withheld.
          </span>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-cyan-500/30 bg-cyan-950/25 px-3 py-1.5 text-xs">
        <span className="font-semibold text-cyan-100">
          {isPartial
            ? `Saved Valid-Sample Snapshot (t = ${peakTimeStr})`
            : `Peak-Production Snapshot (t = ${peakTimeStr})`}
        </span>
        <span className="font-mono-num text-[11px] text-slate-300">
          A_wall = {wf.a_wall_m2.toFixed(3)} m² · A_hull = {wf.a_hull_m2.toFixed(3)} m² · U_wall ={" "}
          {Math.round(wf.u_wall_w_m2_k)} W/(m²·K) · U_hull,eff ={" "}
          {Math.round(wf.u_hull_eff_w_m2_k)} W/(m²·K)
        </span>
      </div>

      <div className="rounded-lg border border-slate-800/90 bg-slate-950/60 p-2.5">
        <h3 className="text-xs font-semibold text-slate-200 mb-1">
          {isPartial ? "Saved Valid-Sample Snapshot" : "Peak-Production Snapshot"} (t = {peakTimeStr}
          ): Stage Temps &amp; Parasitic BPE
        </h3>
        <PlotlyChart
          data={tempBpeData}
          layout={tempBpeLayout}
          height={205}
          ariaLabel="Per-stage brine temperature, vapor saturation temperature, and parasitic BPE chart"
        />
      </div>

      {isPartial ? (
        <div
          role="status"
          className="rounded-lg border border-rose-500/50 bg-rose-950/30 p-3 text-xs text-rose-100 space-y-1"
        >
          <div className="font-semibold text-rose-200 flex items-center gap-1.5">
            <ShieldAlert className="h-4 w-4 text-rose-300" aria-hidden="true" />
            <span>Per-Stage Cumulative Distillate Totals Withheld (Status −1)</span>
          </div>
          <p className="text-[11px] text-rose-200/90 leading-snug">
            Cumulative per-stage distillate totals (
            <span className="font-mono-num">m_distillate_kg</span>,{" "}
            <span className="font-mono-num">yield_liters</span>,{" "}
            <span className="font-mono-num">yield_liters_day</span>) are withheld on{" "}
            <strong>Status −1</strong> runs because internal{" "}
            <span className="font-mono-num">RK45</span> substeps halted between{" "}
            <span className="font-mono-num">{validHHMM}</span> and{" "}
            <span className="font-mono-num">{failHHMM}</span> without a shared grid-sample cutoff.
          </p>
        </div>
      ) : (
        <div className="rounded-lg border border-slate-800/90 bg-slate-950/60 p-2.5">
          <h3 className="text-xs font-semibold text-slate-200 mb-1">
            {isNon24hComplete
              ? `Normalized Daily Yield per Stage (${(simulation.horizon_duration_s / 3600).toFixed(1)}h run, L/day)`
              : "24-Hr Cumulative Freshwater Yield per Stage (L/day)"}
          </h3>
          <PlotlyChart
            data={yieldData}
            layout={yieldLayout}
            height={175}
            ariaLabel="Per-stage freshwater distillate output bar chart"
          />
        </div>
      )}

      {/* Semantic Engineering Table */}
      <div className="overflow-x-auto rounded-lg border border-slate-800/90 bg-slate-950/70">
        <table className="w-full border-collapse text-left text-[11px]">
          <caption className="border-b border-slate-800/80 bg-slate-900/60 px-3 py-1.5 text-left text-xs font-semibold text-slate-200">
            Stage Cascade Telemetry —{" "}
            {isPartial
              ? `Saved Valid-Sample Snapshot (t = ${peakTimeStr}; failed in (${validHHMM}, ${failHHMM}])`
              : `Peak-Production Snapshot (t = ${peakTimeStr})`}
          </caption>
          <thead>
            <tr className="border-b border-slate-800 text-[10px] uppercase tracking-wider text-slate-400">
              <th scope="col" className="px-2.5 py-2">Stage</th>
              <th scope="col" className="px-2 py-2 text-right">T_brine (°C)</th>
              <th scope="col" className="px-2 py-2 text-right">T_vapor (°C)</th>
              <th scope="col" className="px-2 py-2 text-right">BPE (K)</th>
              <th scope="col" className="px-2 py-2 text-right">Salinity (g/kg)</th>
              <th scope="col" className="px-2 py-2 text-right">
                {isPartial ? "Pre-Halt Margin" : "Run-Wide Margin"}
              </th>
              <th scope="col" className="px-2 py-2 text-right">
                {isPartial ? "Stage Yield" : isNon24hComplete ? "Rate (Interval)" : "24-Hr Yield"}
              </th>
              <th scope="col" className="px-2 py-2 text-right">Peak Flux (kW/m²)</th>
              <th scope="col" className="px-2.5 py-2 text-right">A_eq @10 kW/m²</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70 font-mono-num">
            {stages.map((st) => {
              const isLimiting = kpis.limiting_stage_index === st.stage_index;
              const surfaceTag =
                st.condenser_surface === "hull_condenser" ? "hull" : "wall";
              return (
                <tr
                  key={st.stage_index}
                  className={isLimiting ? "bg-slate-900/80" : "hover:bg-slate-900/40"}
                >
                  <th
                    scope="row"
                    className="px-2.5 py-1.5 font-semibold text-slate-100 whitespace-nowrap"
                  >
                    S{st.stage_index}
                    {isLimiting && (
                      <span className="ml-1 text-[9px] text-cyan-300 font-sans uppercase">
                        (Lim)
                      </span>
                    )}
                  </th>
                  <td className="px-2 py-1.5 text-right text-slate-100">
                    {formatFixed(st.t_c_peak, 2)}
                  </td>
                  <td className="px-2 py-1.5 text-right text-sky-200">
                    {formatFixed(st.t_v_c_peak, 2)}
                  </td>
                  <td className="px-2 py-1.5 text-right text-rose-300">
                    {formatFixed(st.bpe_peak_k, 3)}
                  </td>
                  <td className="px-2 py-1.5 text-right text-slate-200">
                    {formatFixed(st.salinity_peak_g_kg, 2)}
                  </td>
                  <td className="px-2 py-1.5 text-right whitespace-nowrap">
                    <span
                      className={`inline-block rounded border px-1.5 py-0.5 text-[10px] font-semibold ${stageStatusPill(
                        st.stage_scaling_status,
                      )}`}
                    >
                      {formatSigned(st.run_wide_min_scaling_margin_k, 2)} K
                    </span>
                  </td>
                  <td className="px-2 py-1.5 text-right whitespace-nowrap">
                    {isPartial || st.yield_liters === null || st.yield_liters_day === null ? (
                      <span className="text-rose-300 font-semibold">Withheld</span>
                    ) : isNon24hComplete ? (
                      <span className="text-cyan-200">
                        {formatFixed(st.yield_liters_day, 2)} L/d{" "}
                        <span className="text-slate-400">({formatFixed(st.yield_liters, 2)} L)</span>
                      </span>
                    ) : (
                      <span className="text-cyan-200">
                        {formatFixed(st.yield_liters_day, 2)} L/d
                      </span>
                    )}
                  </td>
                  <td className="px-2 py-1.5 text-right text-slate-200 whitespace-nowrap">
                    {formatFixed(st.peak_condense_out_heat_flux_w_m2 / 1000, 2)}{" "}
                    <span className="text-[9px] text-slate-400">({surfaceTag})</span>
                  </td>
                  <td className="px-2.5 py-1.5 text-right text-slate-200">
                    {formatFixed(st.equiv_area_at_10kw_m2, 3)} m²
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
