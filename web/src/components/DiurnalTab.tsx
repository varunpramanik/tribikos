import { useMemo, useState } from "react";
import { CheckCircle2, ChevronDown, ChevronRight, ShieldAlert } from "lucide-react";
import type { PlotData, PlotLayout } from "plotly.js-dist-min";
import type { SimulateResponse } from "../types/api";
import { formatHoursHHMM, formatScientific, formatSigned } from "../utils/format";
import { PlotlyChart } from "./PlotlyChart";

interface DiurnalTabProps {
  simulation: SimulateResponse;
}

export function DiurnalTab({ simulation }: DiurnalTabProps) {
  const [residualsOpen, setResidualsOpen] = useState(false);
  const { diurnal, kpis } = simulation;

  const isFailed = !simulation.run_completed;
  const failIdx = simulation.first_failed_step_index ?? 0;
  const validHHMM =
    simulation.last_valid_time_hours !== null
      ? formatHoursHHMM(simulation.last_valid_time_hours)
      : "none";
  const failHHMM =
    simulation.first_failed_time_hours !== null
      ? formatHoursHHMM(simulation.first_failed_time_hours)
      : "--:--";
  const horizonHours = Math.max(1, simulation.horizon_duration_s / 3600);
  const xRange = useMemo<[number, number]>(
    () => (simulation.is_standard_24h ? [0, 24] : [0, horizonHours]),
    [simulation.is_standard_24h, horizonHours],
  );

  // Defensively mask post-failure indices to null (API already masks, never flatline)
  const maskedSeries = useMemo(() => {
    const mask = (arr: Array<number | null>): Array<number | null> =>
      isFailed ? arr.map((v, idx) => (idx >= failIdx ? null : v)) : arr;
    return {
      qSolarW: mask(diurnal.q_solar_w),
      t1C: mask(diurnal.t_1_c),
      tCritHemiC: mask(diurnal.t_crit_stage1_hemi_c),
      distillateLHr: mask(diurnal.distillate_rate_l_hr),
    };
  }, [diurnal, isFailed, failIdx]);

  const failMarkerShapes = useMemo(() => {
    if (!isFailed || simulation.first_failed_time_hours === null) {
      return [];
    }
    return [
      {
        type: "line",
        xref: "x",
        yref: "paper",
        x0: simulation.first_failed_time_hours,
        x1: simulation.first_failed_time_hours,
        y0: 0,
        y1: 1,
        line: { color: "#f43f5e", width: 1.5, dash: "dash" },
      },
    ];
  }, [isFailed, simulation.first_failed_time_hours]);

  const solarData = useMemo<PlotData[]>(
    () => [
      {
        type: "scatter",
        mode: "lines",
        name: "DNI (W/m²)",
        x: diurnal.time_hours,
        y: diurnal.dni_w_m2,
        line: { color: "#fbbf24", width: 2 },
        fill: "tozeroy",
        fillcolor: "rgba(251, 191, 36, 0.08)",
      },
      {
        type: "scatter",
        mode: "lines",
        name: "DHI (W/m²)",
        x: diurnal.time_hours,
        y: diurnal.dhi_w_m2,
        line: { color: "#38bdf8", width: 1.7, dash: "dot" },
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Absorbed Q̇_solar (W)",
        x: diurnal.time_hours,
        y: maskedSeries.qSolarW,
        yaxis: "y2",
        connectgaps: false,
        line: { color: "#f97316", width: 2 },
      },
    ],
    [diurnal, maskedSeries.qSolarW],
  );

  const solarLayout = useMemo<PlotLayout>(
    () => ({
      margin: { t: 30, r: 54, b: 32, l: 48 },
      shapes: failMarkerShapes,
      xaxis: {
        title: { text: "Local Solar Time (hr)", font: { size: 10 } },
        range: xRange,
        dtick: simulation.is_standard_24h ? 4 : undefined,
        gridcolor: "rgba(148,163,184,0.12)",
      },
      yaxis: {
        title: { text: "W/m²", font: { size: 10 } },
        rangemode: "tozero",
        gridcolor: "rgba(148,163,184,0.12)",
      },
      yaxis2: {
        title: { text: "Q̇_solar (W)", font: { size: 10, color: "#fb923c" } },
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
    [failMarkerShapes, xRange, simulation.is_standard_24h],
  );

  const tempData = useMemo<PlotData[]>(
    () => [
      {
        type: "scatter",
        mode: "lines",
        name: "Stage-1 Brine T₁ (°C)",
        x: diurnal.time_hours,
        y: maskedSeries.t1C,
        connectgaps: false,
        line: { color: "#22d3ee", width: 2.2 },
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Hemihydrate Limit T_crit,1 (°C)",
        x: diurnal.time_hours,
        y: maskedSeries.tCritHemiC,
        connectgaps: false,
        line: { color: "#f43f5e", width: 1.8, dash: "dash" },
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Alkaline Advisory (80 °C)",
        x: xRange,
        y: [diurnal.t_crit_alkaline_c, diurnal.t_crit_alkaline_c],
        line: { color: "#f59e0b", width: 1.4, dash: "dot" },
      },
    ],
    [diurnal, maskedSeries.t1C, maskedSeries.tCritHemiC, xRange],
  );

  const tempLayout = useMemo<PlotLayout>(
    () => ({
      margin: { t: 30, r: 20, b: 32, l: 48 },
      shapes: failMarkerShapes,
      xaxis: {
        title: { text: "Local Solar Time (hr)", font: { size: 10 } },
        range: xRange,
        dtick: simulation.is_standard_24h ? 4 : undefined,
        gridcolor: "rgba(148,163,184,0.12)",
      },
      yaxis: {
        title: { text: "Temperature (°C)", font: { size: 10 } },
        gridcolor: "rgba(148,163,184,0.12)",
      },
      legend: {
        orientation: "h",
        y: 1.04,
        yanchor: "bottom",
        x: 0,
        font: { size: 10 },
      },
    }),
    [failMarkerShapes, xRange, simulation.is_standard_24h],
  );

  const flowData = useMemo<PlotData[]>(
    () => [
      {
        type: "scatter",
        mode: "lines",
        name: "Distillate Flow (L/hr)",
        x: diurnal.time_hours,
        y: maskedSeries.distillateLHr,
        connectgaps: false,
        line: { color: isFailed ? "#fb7185" : "#10b981", width: 2.2 },
        fill: "tozeroy",
        fillcolor: isFailed ? "rgba(244, 63, 94, 0.12)" : "rgba(16, 185, 129, 0.14)",
      },
    ],
    [diurnal.time_hours, maskedSeries.distillateLHr, isFailed],
  );

  const flowLayout = useMemo<PlotLayout>(
    () => ({
      margin: { t: 12, r: 20, b: 32, l: 48 },
      shapes: failMarkerShapes,
      xaxis: {
        title: { text: "Local Solar Time (hr)", font: { size: 10 } },
        range: xRange,
        dtick: simulation.is_standard_24h ? 4 : undefined,
        gridcolor: "rgba(148,163,184,0.12)",
      },
      yaxis: {
        title: { text: "L / hr", font: { size: 10 } },
        rangemode: "tozero",
        gridcolor: "rgba(148,163,184,0.12)",
      },
      showlegend: false,
    }),
    [failMarkerShapes, xRange, simulation.is_standard_24h],
  );

  const massOk = kpis.residual_water_mass !== null && kpis.residual_water_mass < 1e-6;
  const saltOk = kpis.residual_salt_mass !== null && kpis.residual_salt_mass < 1e-6;
  const energyOk = kpis.residual_energy !== null && kpis.residual_energy < 1e-5;
  const auditPassed = kpis.audit_passed;
  const horizonLabel = simulation.is_standard_24h
    ? "24-Hr"
    : `${(simulation.horizon_duration_s / 3600).toFixed(1)}-Hr`;

  const sampledMarginText =
    kpis.sampled_min_scaling_margin_k !== null
      ? `${formatSigned(kpis.sampled_min_scaling_margin_k, 2)} K`
      : "—";

  return (
    <div className="space-y-3">
      {isFailed && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-rose-500/65 bg-rose-950/75 px-3 py-2 text-xs text-rose-100"
        >
          <ShieldAlert className="h-4 w-4 shrink-0 text-rose-300 mt-0.5" aria-hidden="true" />
          <span>
            <strong>Incomplete Solve (Status −1):</strong> Last valid plotted sample{" "}
            <span className="font-mono-num font-semibold">t = {validHHMM}</span> · First failed
            sample <span className="font-mono-num font-semibold">t = {failHHMM}</span> solar time.
            Cumulative totals and conservation residuals are withheld because internal{" "}
            <span className="font-mono-num">RK45</span> substeps stopped inside{" "}
            <span className="font-mono-num">({validHHMM}, {failHHMM}]</span>.
          </span>
        </div>
      )}

      <div className="rounded-lg border border-slate-800/90 bg-slate-950/60 p-2.5">
        <h3 className="text-xs font-semibold text-slate-200 mb-1">
          Solar Irradiance (DNI / DHI) &amp; Absorbed Boiler Power
        </h3>
        <PlotlyChart
          data={solarData}
          layout={solarLayout}
          height={190}
          ariaLabel="Diurnal DNI, DHI irradiance and absorbed solar thermal power chart"
        />
      </div>

      <div className="rounded-lg border border-slate-800/90 bg-slate-950/60 p-2.5">
        <h3 className="text-xs font-semibold text-slate-200 mb-1">
          Stage-1 Brine Temperature vs. Retrograde Scaling Thresholds
          {isFailed && (
            <span className="ml-2 font-mono-num text-[10px] font-medium text-rose-300">
              (Valid ≤ {validHHMM} · Failed {failHHMM})
            </span>
          )}
        </h3>
        <PlotlyChart
          data={tempData}
          layout={tempLayout}
          height={195}
          ariaLabel="Stage-1 brine temperature trajectory compared against hemihydrate and alkaline scaling limits"
        />
        <p className="mt-1 px-1 text-[11px] text-slate-400">
          {isFailed ? (
            <>
              Plotted curve shows discrete valid samples ≤{" "}
              <span className="font-mono-num text-slate-300">{validHHMM}</span> (sampled min margin
              over valid samples ≤ {validHHMM}:{" "}
              <span className="font-mono-num text-slate-200">{sampledMarginText}</span>); safety
              badges enforce the{" "}
              <strong className="text-slate-200">
                pre-halt trajectory min margin (&lt; {failHHMM})
              </strong>{" "}
              :{" "}
              <span className="font-mono-num text-cyan-200">
                {formatSigned(kpis.run_wide_min_scaling_margin_k, 2)} K
              </span>{" "}
              at Stage {kpis.limiting_stage_index}.
            </>
          ) : (
            <>
              Plotted curve shows discrete sampled points (sampled min margin{" "}
              <span className="font-mono-num text-slate-200">{sampledMarginText}</span>); safety
              badges enforce the{" "}
              <strong className="text-slate-200">continuous run-wide minimum margin</strong> (
              <span className="font-mono-num text-cyan-200">
                {formatSigned(kpis.run_wide_min_scaling_margin_k, 2)} K
              </span>{" "}
              at Stage {kpis.limiting_stage_index}).
            </>
          )}
        </p>
      </div>

      <div className="rounded-lg border border-slate-800/90 bg-slate-950/60 p-2.5">
        <h3 className="text-xs font-semibold text-slate-200 mb-1">
          Hourly Freshwater Distillate Flow Rate (L/hr)
          {isFailed && (
            <span className="ml-2 font-mono-num text-[10px] font-medium text-rose-300">
              (Valid samples ≤ {validHHMM})
            </span>
          )}
        </h3>
        <PlotlyChart
          data={flowData}
          layout={flowLayout}
          height={165}
          ariaLabel="Hourly freshwater distillate production rate in liters per hour"
        />
      </div>

      {/* Collapsible First-Law Conservation Residuals Drawer */}
      <div
        className={`rounded-lg border ${
          isFailed
            ? "border-rose-500/50 bg-rose-950/20"
            : "border-slate-800/90 bg-slate-950/70"
        }`}
      >
        <h3 className="m-0">
          <button
            type="button"
            aria-expanded={residualsOpen}
            onClick={() => setResidualsOpen((v) => !v)}
            className="flex w-full items-center justify-between px-3 py-2 text-left text-xs font-semibold text-slate-200 hover:bg-slate-900/60 rounded-lg"
          >
            <span className="flex items-center gap-1.5">
              {residualsOpen ? (
                <ChevronDown className="h-4 w-4 text-cyan-300" aria-hidden="true" />
              ) : (
                <ChevronRight className="h-4 w-4 text-slate-400" aria-hidden="true" />
              )}
              <span>
                {isFailed || auditPassed === null
                  ? "First-Law Conservation Residuals (Withheld — Incomplete Run)"
                  : `First-Law Conservation Residuals (${horizonLabel} Integral Audit)`}
              </span>
            </span>
            {isFailed || auditPassed === null ? (
              <span className="inline-flex items-center gap-1 rounded-full border border-rose-500/60 bg-rose-950/80 px-2 py-0.5 text-[10px] font-semibold text-rose-200">
                <ShieldAlert className="h-3 w-3" aria-hidden="true" />
                WITHHELD (FAILED BY {failHHMM})
              </span>
            ) : (
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${
                  auditPassed
                    ? "border border-emerald-500/40 bg-emerald-950/60 text-emerald-200"
                    : "border border-amber-500/50 bg-amber-950/60 text-amber-200"
                }`}
              >
                {auditPassed ? (
                  <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                ) : (
                  <ShieldAlert className="h-3 w-3" aria-hidden="true" />
                )}
                {auditPassed ? "ALL WITHIN SPEC" : "CHECK BOUNDS"}
              </span>
            )}
          </button>
        </h3>

        {residualsOpen && (
          <div className="border-t border-slate-800/80 p-3 space-y-2.5 text-xs">
            {(isFailed || auditPassed === null) && (
              <p className="rounded border border-rose-500/45 bg-rose-950/40 px-2.5 py-1.5 text-[11px] text-rose-200 leading-snug">
                Conservation residuals are withheld on incomplete runs because internal{" "}
                <span className="font-mono-num">RK45</span> substeps stopped inside{" "}
                <span className="font-mono-num">({validHHMM}, {failHHMM}]</span> with no closed
                horizon integral.
              </p>
            )}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
              {[
                {
                  label: "Water Mass ε_mass",
                  value: kpis.residual_water_mass,
                  limit: "< 1e-6",
                  ok: massOk,
                },
                {
                  label: "Salt Mass ε_salt",
                  value: kpis.residual_salt_mass,
                  limit: "< 1e-6",
                  ok: saltOk,
                },
                {
                  label: "First-Law Energy ε_energy",
                  value: kpis.residual_energy,
                  limit: "< 1e-5",
                  ok: energyOk,
                },
              ].map((row) => (
                <div
                  key={row.label}
                  className="rounded border border-slate-800 bg-slate-900/70 px-2.5 py-2"
                >
                  <div className="text-[11px] text-slate-400">{row.label}</div>
                  {isFailed || auditPassed === null || row.value === null ? (
                    <div className="mt-0.5 space-y-0.5">
                      <div className="font-mono-num font-semibold text-rose-300">WITHHELD</div>
                      <div className="font-mono-num text-[10px] text-slate-400">
                        Unaligned partial halt in ({validHHMM}, {failHHMM}]
                      </div>
                    </div>
                  ) : (
                    <div className="mt-0.5 flex items-baseline justify-between gap-2">
                      <span className="font-mono-num font-semibold text-slate-100">
                        {formatScientific(row.value, 2)}
                      </span>
                      <span
                        className={`font-mono-num text-[10px] font-semibold ${
                          row.ok ? "text-emerald-300" : "text-rose-300"
                        }`}
                      >
                        {row.ok ? `PASS (${row.limit})` : `EXCEEDS ${row.limit}`}
                      </span>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
