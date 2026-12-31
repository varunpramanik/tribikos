import { useMemo, useState } from "react";
import { CheckCircle2, ChevronDown, ChevronRight, ShieldAlert } from "lucide-react";
import type { PlotData, PlotLayout } from "plotly.js-dist-min";
import type { SimulateResponse } from "../types/api";
import { formatScientific, formatSigned } from "../utils/format";
import { PlotlyChart } from "./PlotlyChart";

interface DiurnalTabProps {
  simulation: SimulateResponse;
}

export function DiurnalTab({ simulation }: DiurnalTabProps) {
  const [residualsOpen, setResidualsOpen] = useState(false);
  const { diurnal, kpis } = simulation;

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
        y: diurnal.q_solar_w,
        yaxis: "y2",
        line: { color: "#f97316", width: 2 },
      },
    ],
    [diurnal],
  );

  const solarLayout = useMemo<PlotLayout>(
    () => ({
      margin: { t: 30, r: 54, b: 32, l: 48 },
      xaxis: {
        title: { text: "Local Solar Time (hr)", font: { size: 10 } },
        range: [0, 24],
        dtick: 4,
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
    [],
  );

  const tempData = useMemo<PlotData[]>(
    () => [
      {
        type: "scatter",
        mode: "lines",
        name: "Stage-1 Brine T₁ (°C)",
        x: diurnal.time_hours,
        y: diurnal.t_1_c,
        line: { color: "#22d3ee", width: 2.2 },
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Hemihydrate Limit T_crit,1 (°C)",
        x: diurnal.time_hours,
        y: diurnal.t_crit_stage1_hemi_c,
        line: { color: "#f43f5e", width: 1.8, dash: "dash" },
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Alkaline Advisory (80 °C)",
        x: [0, 24],
        y: [diurnal.t_crit_alkaline_c, diurnal.t_crit_alkaline_c],
        line: { color: "#f59e0b", width: 1.4, dash: "dot" },
      },
    ],
    [diurnal],
  );

  const tempLayout = useMemo<PlotLayout>(
    () => ({
      margin: { t: 30, r: 20, b: 32, l: 48 },
      xaxis: {
        title: { text: "Local Solar Time (hr)", font: { size: 10 } },
        range: [0, 24],
        dtick: 4,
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
    [],
  );

  const flowData = useMemo<PlotData[]>(
    () => [
      {
        type: "scatter",
        mode: "lines",
        name: "Distillate Flow (L/hr)",
        x: diurnal.time_hours,
        y: diurnal.distillate_rate_l_hr,
        line: { color: "#10b981", width: 2.2 },
        fill: "tozeroy",
        fillcolor: "rgba(16, 185, 129, 0.14)",
      },
    ],
    [diurnal],
  );

  const flowLayout = useMemo<PlotLayout>(
    () => ({
      margin: { t: 12, r: 20, b: 32, l: 48 },
      xaxis: {
        title: { text: "Local Solar Time (hr)", font: { size: 10 } },
        range: [0, 24],
        dtick: 4,
        gridcolor: "rgba(148,163,184,0.12)",
      },
      yaxis: {
        title: { text: "L / hr", font: { size: 10 } },
        rangemode: "tozero",
        gridcolor: "rgba(148,163,184,0.12)",
      },
      showlegend: false,
    }),
    [],
  );

  const massOk = kpis.residual_water_mass < 1e-6;
  const saltOk = kpis.residual_salt_mass < 1e-6;
  const energyOk = kpis.residual_energy < 1e-5;

  return (
    <div className="space-y-3">
      <div className="rounded-lg border border-slate-800/90 bg-slate-950/60 p-2.5">
        <h3 className="text-xs font-semibold text-slate-200 mb-1">
          Solar Irradiance (DNI / DHI) &amp; Absorbed Boiler Power
        </h3>
        <PlotlyChart
          data={solarData}
          layout={solarLayout}
          height={190}
          ariaLabel="24-hour DNI, DHI irradiance and absorbed solar thermal power chart"
        />
      </div>

      <div className="rounded-lg border border-slate-800/90 bg-slate-950/60 p-2.5">
        <h3 className="text-xs font-semibold text-slate-200 mb-1">
          Stage-1 Brine Temperature vs. Retrograde Scaling Thresholds
        </h3>
        <PlotlyChart
          data={tempData}
          layout={tempLayout}
          height={195}
          ariaLabel="Stage-1 brine temperature trajectory compared against hemihydrate and alkaline scaling limits"
        />
        <p className="mt-1 px-1 text-[11px] text-slate-400">
          Plotted curve shows <span className="font-mono-num text-slate-300">60 s</span> sampled
          points (sampled min margin{" "}
          <span className="font-mono-num text-slate-200">
            {formatSigned(kpis.sampled_min_scaling_margin_k, 2)} K
          </span>
          ); safety badges enforce the{" "}
          <strong className="text-slate-200">continuous run-wide minimum margin</strong> (
          <span className="font-mono-num text-cyan-200">
            {formatSigned(kpis.run_wide_min_scaling_margin_k, 2)} K
          </span>{" "}
          at Stage {kpis.limiting_stage_index}).
        </p>
      </div>

      <div className="rounded-lg border border-slate-800/90 bg-slate-950/60 p-2.5">
        <h3 className="text-xs font-semibold text-slate-200 mb-1">
          Hourly Freshwater Distillate Flow Rate (L/hr)
        </h3>
        <PlotlyChart
          data={flowData}
          layout={flowLayout}
          height={165}
          ariaLabel="24-hour hourly freshwater distillate production rate in liters per hour"
        />
      </div>

      {/* Collapsible First-Law Conservation Residuals Drawer */}
      <div className="rounded-lg border border-slate-800/90 bg-slate-950/70">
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
              <span>First-Law Conservation Residuals (24-Hr Integral Audit)</span>
            </span>
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${
                massOk && saltOk && energyOk
                  ? "border border-emerald-500/40 bg-emerald-950/60 text-emerald-200"
                  : "border border-amber-500/50 bg-amber-950/60 text-amber-200"
              }`}
            >
              {massOk && saltOk && energyOk ? (
                <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
              ) : (
                <ShieldAlert className="h-3 w-3" aria-hidden="true" />
              )}
              {massOk && saltOk && energyOk ? "ALL WITHIN SPEC" : "CHECK BOUNDS"}
            </span>
          </button>
        </h3>

        {residualsOpen && (
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 border-t border-slate-800/80 p-3 text-xs">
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
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
