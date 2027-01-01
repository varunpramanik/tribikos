import { useState, type ReactNode } from "react";
import {
  AlertTriangle,
  Anchor,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  HelpCircle,
  Info,
  Loader2,
  RotateCcw,
  Ruler,
  Scale,
  ShieldAlert,
} from "lucide-react";
import {
  DEFAULT_FEASIBILITY_OPTIONS,
  type BallastMaterial,
  type CheckVerdict,
  type FeasibilityOptions,
  type FeasibilityVerdict,
  type PhysicalFeasibilityResponse,
  type ScaleSectionBlock,
  type StageSealMode,
  type UncertainScalar,
  type UncertaintyMode,
  type UnknownInputKey,
} from "../types/api";
import type { FeasibilityHeaderStatus } from "../utils/feasibilityState";
import { formatFixed, formatMs, formatSigned } from "../utils/format";
import { SliderField } from "./SliderField";

export type Zone3ViewMode = "thermal" | "packaging" | "split";

interface PhysicalFeasibilityPanelProps {
  feasibility: PhysicalFeasibilityResponse | null;
  stalePreviewFeasibility: PhysicalFeasibilityResponse | null;
  headerStatus: FeasibilityHeaderStatus;
  options: FeasibilityOptions;
  busy: boolean;
  error: string | null;
  zone3View: Zone3ViewMode;
  onZone3ViewChange: (mode: Zone3ViewMode) => void;
  onPatchOptions: (patch: Partial<FeasibilityOptions>) => void;
  onResetOptions: () => void;
  onRetry: () => void;
}

function verdictPillClass(verdict: FeasibilityVerdict): string {
  switch (verdict) {
    case "PASS":
      return "border-emerald-500/50 bg-emerald-950/70 text-emerald-200";
    case "FAIL":
      return "border-rose-500/60 bg-rose-950/75 text-rose-200";
    case "UNDETERMINED":
      return "border-amber-500/55 bg-amber-950/70 text-amber-200";
    case "NOT_APPLICABLE":
      return "border-slate-600/60 bg-slate-900/80 text-slate-300";
  }
}

function verdictCardClass(verdict: FeasibilityVerdict): string {
  switch (verdict) {
    case "PASS":
      return "border-emerald-500/35 bg-emerald-950/20";
    case "FAIL":
      return "border-rose-500/55 bg-rose-950/25";
    case "UNDETERMINED":
      return "border-amber-500/50 bg-amber-950/20";
    case "NOT_APPLICABLE":
      return "border-slate-700/80 bg-slate-900/50";
  }
}

function formatUncertain(
  scalar: UncertainScalar | null,
  mode: UncertaintyMode,
  digits = 3,
  signed = false,
): string {
  if (!scalar) return "—";
  const fmt = (v: number) => (signed ? formatSigned(v, digits) : formatFixed(v, digits));
  if (mode === "fixed_nominal" || Math.abs(scalar.high - scalar.low) < 1e-9) {
    return `${fmt(scalar.nominal)} ${scalar.unit}`.trim();
  }
  return `${fmt(scalar.nominal)} [${fmt(scalar.low)}, ${fmt(scalar.high)}] ${scalar.unit}`.trim();
}

function blockStyle(category: string): {
  fill: string;
  fillOpacity: number;
  stroke: string;
  dash?: string;
} {
  switch (category) {
    case "optics":
      return { fill: "#38bdf8", fillOpacity: 0.24, stroke: "#7dd3fc" };
    case "hull":
      return { fill: "#475569", fillOpacity: 0.82, stroke: "#94a3b8" };
    case "receiver":
      return { fill: "#22d3ee", fillOpacity: 0.72, stroke: "#a5f3fc" };
    case "rejected_ghost":
      return { fill: "#f43f5e", fillOpacity: 0.18, stroke: "#fb7185", dash: "6 4" };
    case "liquid":
      return { fill: "#0ea5e9", fillOpacity: 0.58, stroke: "#38bdf8" };
    case "equipment":
      return { fill: "#8b5cf6", fillOpacity: 0.52, stroke: "#c4b5fd" };
    case "stage":
      return { fill: "#f59e0b", fillOpacity: 0.62, stroke: "#fcd34d" };
    case "condenser":
      return { fill: "#0d9488", fillOpacity: 0.68, stroke: "#2dd4bf" };
    case "storage":
      return { fill: "#3b82f6", fillOpacity: 0.65, stroke: "#93c5fd" };
    case "ballast":
      return { fill: "#64748b", fillOpacity: 0.88, stroke: "#cbd5e1" };
    default:
      return { fill: "#334155", fillOpacity: 0.5, stroke: "#94a3b8" };
  }
}

function renderBlockRects(
  block: ScaleSectionBlock,
  u: number,
  strokeW: number,
  idx: number,
) {
  const style = blockStyle(block.category);
  const yTop = -block.z_top_m * u;
  const h = Math.max(0.5, (block.z_top_m - block.z_bottom_m) * u);
  const tooltip = `${block.label}: z ∈ [${block.z_bottom_m.toFixed(3)}, ${block.z_top_m.toFixed(3)}] m, Ø = ${(2 * block.r_outer_m).toFixed(3)} m`;

  if (block.r_inner_m > 1e-4 && block.r_outer_m > block.r_inner_m) {
    const w = (block.r_outer_m - block.r_inner_m) * u;
    return (
      <g key={`${block.label}-${idx}`}>
        <title>{tooltip}</title>
        <rect
          x={(-block.r_outer_m * u).toFixed(2)}
          y={yTop.toFixed(2)}
          width={w.toFixed(2)}
          height={h.toFixed(2)}
          fill={style.fill}
          fillOpacity={style.fillOpacity}
          stroke={style.stroke}
          strokeWidth={strokeW}
          strokeDasharray={style.dash}
        />
        <rect
          x={(block.r_inner_m * u).toFixed(2)}
          y={yTop.toFixed(2)}
          width={w.toFixed(2)}
          height={h.toFixed(2)}
          fill={style.fill}
          fillOpacity={style.fillOpacity}
          stroke={style.stroke}
          strokeWidth={strokeW}
          strokeDasharray={style.dash}
        />
      </g>
    );
  }

  return (
    <g key={`${block.label}-${idx}`}>
      <title>{tooltip}</title>
      <rect
        x={(-block.r_outer_m * u).toFixed(2)}
        y={yTop.toFixed(2)}
        width={(2 * block.r_outer_m * u).toFixed(2)}
        height={h.toFixed(2)}
        fill={style.fill}
        fillOpacity={style.fillOpacity}
        stroke={style.stroke}
        strokeWidth={strokeW}
        strokeDasharray={style.dash}
      />
    </g>
  );
}

const UNKNOWN_TOGGLE_ITEMS: Array<{ key: UnknownInputKey; label: string }> = [
  { key: "stage_module_height_m", label: "Stage Height" },
  { key: "ballast_density_kg_m3", label: "Ballast Density" },
  { key: "dome_areal_mass_kg_m2", label: "Dome Mass" },
  { key: "insulation_thickness_m", label: "Insulation" },
];

const BALLAST_OPTIONS: Array<{ id: BallastMaterial; label: string }> = [
  { id: "cast_iron", label: "Cast Iron (6.8)" },
  { id: "steel_shot", label: "Steel Shot (4.6)" },
  { id: "concrete", label: "Concrete (2.4)" },
  { id: "lead", label: "Lead (11.1)" },
];

export function PhysicalFeasibilityPanel({
  feasibility,
  stalePreviewFeasibility,
  headerStatus,
  options,
  busy,
  error,
  zone3View,
  onZone3ViewChange,
  onPatchOptions,
  onResetOptions,
  onRetry,
}: PhysicalFeasibilityPanelProps) {
  const [ledgerOpen, setLedgerOpen] = useState(false);
  const [detailsOpen, setDetailsOpen] = useState(true);

  const mode = options.uncertainty_mode;
  const isStalePreview = feasibility === null && stalePreviewFeasibility !== null;
  const svgSource = feasibility ?? stalePreviewFeasibility;
  const sec = svgSource?.section_geometry;
  const hull = svgSource?.hull;
  const svgAreas = svgSource?.areas;
  const svgStability = svgSource?.stability;

  const areas = feasibility?.areas;
  const stability = feasibility?.stability;
  const massBudget = feasibility?.mass_budget;

  // True 1:1 isotropic SVG coordinate system: U = 100 SVG units per meter on BOTH X and Y
  const U = 100;
  const blocks = sec?.blocks ?? [];
  const domeTopZ = blocks
    .filter((b) => b.category === "optics")
    .reduce((m, b) => Math.max(m, b.z_top_m), hull?.freeboard_height_m ?? 0.3);

  const zMinData = hull
    ? Math.min(-hull.plate_bottom_depth_m, ...blocks.map((b) => b.z_bottom_m))
    : -3.88;
  const zMaxData = hull
    ? Math.max(hull.freeboard_height_m + 0.35, 1.2, domeTopZ, ...blocks.map((b) => b.z_top_m))
    : 1.2;

  const rMaxData =
    sec && hull
      ? Math.max(
          hull.plate_radius_m,
          sec.aperture_radius_m,
          sec.receiver_window_radius_m,
          ...blocks.map((b) => b.r_outer_m),
        )
      : 0.9;

  // Compute raw data bounds in isotropic SVG units first, then scale margins proportionally with kScale
  const dataHalfWidth = rMaxData * U;
  const dataTopY = -Math.max(domeTopZ, zMaxData) * U;
  const dataBottomY = Math.max(hull ? hull.plate_bottom_depth_m : 3.88, -zMinData) * U;
  const dataWidth = 2 * dataHalfWidth;
  const dataHeight = dataBottomY - dataTopY;

  const kScale = Math.max(dataWidth / 210, dataHeight / 450, 1.0);
  const strokeThin = 1.0 * kScale;
  const strokeMed = 1.5 * kScale;
  const fontSm = 9.0 * kScale;
  const fontXs = 8.0 * kScale;

  const leftMargin = 92 * kScale;
  const rightMargin = 116 * kScale;
  const topMargin = 36 * kScale;
  const bottomMargin = 34 * kScale;

  const vbMinX = -dataHalfWidth - leftMargin;
  const vbWidth = dataWidth + leftMargin + rightMargin;
  const vbMinY = dataTopY - topMargin;
  const vbHeight = dataHeight + topMargin + bottomMargin;

  const rulerX = -dataHalfWidth - 18 * kScale;
  const markerX = dataHalfWidth + 16 * kScale;

  // Compute vertically repelled hydrostatic center label positions (M, B, G) so near-zero GM never collides
  interface HydroMarker {
    id: "M" | "B" | "G";
    yExact: number;
    yLabel: number;
    label: string;
    stroke: string;
    fill: string;
    textFill: string;
    dashed: boolean;
    radius: number;
  }

  const hydroMarkers: HydroMarker[] = [];
  if (sec && svgStability) {
    hydroMarkers.push({
      id: "M",
      yExact: -sec.z_m_m * U,
      yLabel: -sec.z_m_m * U,
      label: `M ${sec.z_m_m.toFixed(2)}m`,
      stroke: "#10b981",
      fill: "#10b981",
      textFill: "#6ee7b7",
      dashed: true,
      radius: 3.5 * kScale,
    });
    hydroMarkers.push({
      id: "B",
      yExact: -sec.z_b_m * U,
      yLabel: -sec.z_b_m * U,
      label: `B ${sec.z_b_m.toFixed(2)}m`,
      stroke: "#22d3ee",
      fill: "#22d3ee",
      textFill: "#67e8f9",
      dashed: true,
      radius: 3.5 * kScale,
    });
    if (sec.z_g_m !== null) {
      const gmPos = Boolean(svgStability.gm_effective_m && svgStability.gm_effective_m.nominal > 0);
      hydroMarkers.push({
        id: "G",
        yExact: -sec.z_g_m * U,
        yLabel: -sec.z_g_m * U,
        label: `G ${sec.z_g_m.toFixed(2)}m`,
        stroke: gmPos ? "#fbbf24" : "#f43f5e",
        fill: gmPos ? "#fbbf24" : "#f43f5e",
        textFill: gmPos ? "#fde68a" : "#fda4af",
        dashed: false,
        radius: 3.8 * kScale,
      });
    }

    hydroMarkers.sort((a, b) => a.yExact - b.yExact);
    const minLabelGap = 15 * kScale;
    for (let i = 1; i < hydroMarkers.length; i += 1) {
      const prev = hydroMarkers[i - 1]!;
      const curr = hydroMarkers[i]!;
      if (curr.yLabel < prev.yLabel + minLabelGap) {
        curr.yLabel = prev.yLabel + minLabelGap;
      }
    }
    if (hydroMarkers.length > 0) {
      const meanShift =
        hydroMarkers.reduce((acc, m) => acc + (m.yLabel - m.yExact), 0) / hydroMarkers.length;
      const topLimit = vbMinY + 12 * kScale;
      const botLimit = vbMinY + vbHeight - 12 * kScale;
      for (const m of hydroMarkers) {
        m.yLabel -= meanShift;
      }
      if (hydroMarkers[0]!.yLabel < topLimit) {
        const push = topLimit - hydroMarkers[0]!.yLabel;
        for (const m of hydroMarkers) m.yLabel += push;
      }
      const last = hydroMarkers[hydroMarkers.length - 1]!;
      if (last.yLabel > botLimit) {
        const pull = last.yLabel - botLimit;
        for (const m of hydroMarkers) m.yLabel -= pull;
      }
    }
  }

  const hasUnknownInputs = Boolean(
    feasibility &&
      (feasibility.missing_inputs.length > 0 || feasibility.spar_spare_height_m === null),
  );

  const rulerTicks = hull
    ? [
        { z: domeTopZ, lbl: `+${domeTopZ.toFixed(2)}` },
        { z: hull.freeboard_height_m, lbl: `+${hull.freeboard_height_m.toFixed(2)}` },
        { z: 0.0, lbl: "0.00 WL" },
        { z: -hull.collar_draft_m, lbl: `-${hull.collar_draft_m.toFixed(2)}` },
        { z: -1.0, lbl: "-1.00" },
        { z: -2.0, lbl: "-2.00" },
        { z: -3.0, lbl: "-3.00" },
        { z: -hull.spar_bottom_depth_m, lbl: `-${hull.spar_bottom_depth_m.toFixed(2)}` },
        { z: -hull.plate_bottom_depth_m, lbl: `-${hull.plate_bottom_depth_m.toFixed(2)}` },
      ]
    : [];

  const isDefaultOptions =
    options.uncertainty_mode === DEFAULT_FEASIBILITY_OPTIONS.uncertainty_mode &&
    options.stage_seal_mode === DEFAULT_FEASIBILITY_OPTIONS.stage_seal_mode &&
    options.ballast_material === DEFAULT_FEASIBILITY_OPTIONS.ballast_material &&
    options.ballast_z_offset_m === DEFAULT_FEASIBILITY_OPTIONS.ballast_z_offset_m &&
    options.retained_product_mass_kg === DEFAULT_FEASIBILITY_OPTIONS.retained_product_mass_kg &&
    options.free_surface_baffle_count === DEFAULT_FEASIBILITY_OPTIONS.free_surface_baffle_count &&
    options.unknown_inputs.length === 0;

  function toggleUnknownInput(key: UnknownInputKey) {
    const exists = options.unknown_inputs.includes(key);
    onPatchOptions({
      unknown_inputs: exists
        ? options.unknown_inputs.filter((k) => k !== key)
        : [...options.unknown_inputs, key],
    });
  }

  function renderVerdictCard(check: CheckVerdict, extraNote?: string, advisoryNode?: ReactNode) {
    const isWithheldStability =
      check.verdict === "NOT_APPLICABLE" && check.name.toLowerCase().includes("stability");
    return (
      <div
        key={check.name}
        className={`rounded-lg border p-2 text-[11px] space-y-1 ${verdictCardClass(check.verdict)}`}
      >
        <div className="flex items-center justify-between gap-1.5">
          <span className="font-semibold text-slate-100 leading-tight">{check.name}</span>
          <span
            className={`shrink-0 rounded-full border px-1.5 py-0.5 font-mono-num text-[9.5px] font-bold ${verdictPillClass(check.verdict)}`}
          >
            {check.verdict === "NOT_APPLICABLE" ? "N/A" : check.verdict}
          </span>
        </div>
        <div className="font-mono-num text-[10.5px] font-semibold text-slate-100">
          {isWithheldStability
            ? "Withheld (unbalanced draft)"
            : check.margin
              ? formatUncertain(check.margin, mode, 3, true)
              : "Undetermined"}
        </div>
        <div className="text-[10px] text-slate-300 leading-snug">
          <span className="text-slate-400">Limiting:</span>{" "}
          <span className="font-mono-num text-slate-200">{check.limiting_component}</span>
        </div>
        <p className="text-[10px] text-slate-400 leading-snug">{check.reason}</p>
        {advisoryNode}
        {extraNote && (
          <p className="text-[9.5px] text-sky-300/90 leading-snug border-t border-slate-800/70 pt-1">
            {extraNote}
          </p>
        )}
      </div>
    );
  }

  return (
    <section
      aria-label="To-scale physical packaging and hydrostatic stability panel"
      className="flex flex-col min-h-0 min-w-0 lg:overflow-y-auto border-r border-slate-800/90 bg-[#080f1f] p-3.5 gap-2.5"
    >
      {/* Header + Overall Verdict + 3-Way Zone 3 View Toggle */}
      <div className="shrink-0 space-y-2 border-b border-slate-800/80 pb-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <Ruler className="h-3.5 w-3.5 shrink-0 text-cyan-300" aria-hidden="true" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-100 truncate">
              To-Scale Packaging &amp; Stability (M5)
            </h2>
          </div>

          <div className="flex items-center gap-1.5">
            {(busy || headerStatus === "PENDING") && (
              <Loader2 className="h-3 w-3 animate-spin text-cyan-300" aria-hidden="true" />
            )}
            {feasibility && (
              <span
                className="font-mono-num text-[10px] text-slate-400"
                title={`Evaluated certified interval bounds + ${feasibility.corner_count.toLocaleString()} corner witness(es) in ${formatMs(feasibility.solve_time_ms)}`}
              >
                {formatMs(feasibility.solve_time_ms)}
              </span>
            )}
            {feasibility !== null ? (
              <span
                className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono-num text-[10px] font-bold ${verdictPillClass(
                  feasibility.overall_verdict,
                )}`}
              >
                {feasibility.overall_verdict === "PASS" && (
                  <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                )}
                {feasibility.overall_verdict === "FAIL" && (
                  <ShieldAlert className="h-3 w-3" aria-hidden="true" />
                )}
                {feasibility.overall_verdict === "UNDETERMINED" && (
                  <HelpCircle className="h-3 w-3" aria-hidden="true" />
                )}
                <span>{feasibility.overall_verdict}</span>
              </span>
            ) : headerStatus === "PENDING" ? (
              <span
                role="status"
                className="inline-flex items-center gap-1 rounded-full border border-cyan-500/45 bg-cyan-950/60 px-2 py-0.5 font-mono-num text-[10px] font-bold text-cyan-200"
              >
                <span>Updating…</span>
              </span>
            ) : (
              <span
                role="status"
                className="inline-flex items-center gap-1 rounded-full border border-rose-500/60 bg-rose-950/75 px-2 py-0.5 font-mono-num text-[10px] font-bold text-rose-200"
              >
                <ShieldAlert className="h-3 w-3" aria-hidden="true" />
                <span>UNAVAILABLE</span>
              </span>
            )}
          </div>
        </div>

        {/* Shared 3-way view mode toggle */}
        <div
          role="group"
          aria-label="Zone 3 schematic view mode"
          className="grid grid-cols-3 gap-1 rounded-md border border-slate-800 bg-slate-950/90 p-0.5 text-[10.5px]"
        >
          {(
            [
              ["thermal", "Thermal"],
              ["packaging", "To-Scale M5"],
              ["split", "Split Both"],
            ] as Array<[Zone3ViewMode, string]>
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              aria-pressed={zone3View === id}
              onClick={() => onZone3ViewChange(id)}
              className={`rounded px-2 py-1 font-medium transition-colors ${
                zone3View === id
                  ? "bg-cyan-500/20 text-cyan-100 border border-cyan-400/50"
                  : "text-slate-400 hover:text-slate-200 border border-transparent"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="shrink-0 flex items-center justify-between gap-2 rounded-md border border-rose-500/60 bg-rose-950/70 px-2.5 py-1.5 text-[11px] text-rose-100"
        >
          <span className="min-w-0">Feasibility screening error: {error}</span>
          <button
            type="button"
            onClick={onRetry}
            className="shrink-0 inline-flex items-center gap-1 rounded border border-rose-300/60 bg-rose-900/70 px-2 py-0.5 text-[10.5px] font-semibold text-rose-50 hover:bg-rose-800/80"
          >
            <RotateCcw className="h-3 w-3" aria-hidden="true" />
            Retry
          </button>
        </div>
      )}

      {feasibility === null && !error && (
        <div
          role="status"
          className={`shrink-0 rounded-lg border px-2.5 py-2 text-[11px] leading-snug ${
            headerStatus === "PENDING"
              ? "border-cyan-500/45 bg-cyan-950/35 text-cyan-100"
              : "border-rose-500/55 bg-rose-950/45 text-rose-100"
          }`}
        >
          {headerStatus === "PENDING" ? (
            <div className="flex items-center gap-1.5">
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-cyan-300" aria-hidden="true" />
              <span>
                Updating M5 packaging &amp; hydrostatic stability for current inputs (prior verdict
                suppressed)…
              </span>
            </div>
          ) : (
            <div className="flex items-center justify-between gap-2">
              <span>M5 verdicts unavailable for current inputs (prior verdict suppressed).</span>
              <button
                type="button"
                onClick={onRetry}
                className="shrink-0 inline-flex items-center gap-1 rounded border border-rose-300/60 bg-rose-900/70 px-2 py-0.5 text-[10.5px] font-semibold text-rose-50 hover:bg-rose-800/80"
              >
                <RotateCcw className="h-3 w-3" aria-hidden="true" />
                Retry
              </button>
            </div>
          )}
        </div>
      )}

      {feasibility !== null && (
        <>
          {/* First Failing / Limiting Constraint Highlight */}
          {(feasibility.first_failing_constraint ||
            feasibility.overall_verdict !== "PASS") && (
            <div
              role="status"
              className={`shrink-0 rounded-lg border px-2.5 py-2 text-[11px] leading-snug ${
                feasibility.overall_verdict === "FAIL"
                  ? "border-rose-500/60 bg-rose-950/45 text-rose-100"
                  : "border-amber-500/55 bg-amber-950/40 text-amber-100"
              }`}
            >
              <div className="flex items-start gap-1.5">
                {feasibility.overall_verdict === "FAIL" ? (
                  <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-rose-300 mt-0.5" aria-hidden="true" />
                ) : (
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-300 mt-0.5" aria-hidden="true" />
                )}
                <div className="min-w-0">
                  <div className="font-semibold">
                    {feasibility.overall_verdict === "FAIL"
                      ? `First failing constraint: ${feasibility.first_failing_constraint ?? "Layout"}`
                      : `Limiting / Undetermined: ${feasibility.first_failing_constraint ?? "Uncertain range"}`}
                    {feasibility.first_failing_margin && (
                      <span className="ml-1.5 font-mono-num">
                        ({formatUncertain(feasibility.first_failing_margin, mode, 3, true)})
                      </span>
                    )}
                  </div>
                  <p className="mt-0.5 text-[10.5px] opacity-90">
                    {feasibility.first_failing_reason}
                  </p>
                  {feasibility.missing_inputs.length > 0 && (
                    <p className="mt-1 font-mono-num text-[10px] text-amber-200">
                      Missing decisive inputs: {feasibility.missing_inputs.join(", ")}
                    </p>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* DD-09 M4 Pitch-RAO Reference-Only Notice */}
          {feasibility.m4_rao_reference_only && (
            <div className="shrink-0 flex items-start gap-1.5 rounded-lg border border-sky-500/40 bg-sky-950/35 px-2.5 py-1.5 text-[10.5px] text-sky-100 leading-snug">
              <Info className="h-3.5 w-3.5 shrink-0 text-sky-300 mt-0.5" aria-hidden="true" />
              <span>
                <strong>DD-09 M4 Pitch-RAO Reference Only:</strong>{" "}
                {feasibility.m4_rao_reference_reason}
              </span>
            </div>
          )}

          {/* 3 Separate Verdict Cards: Fit (+ Seal Hydraulics Advisory) | Mass & Waterline | Stability (GM) */}
          <div className="shrink-0 grid grid-cols-1 gap-1.5">
            {renderVerdictCard(
              feasibility.fit_check,
              undefined,
              feasibility.seal_advisory.verification_status === "PASSIVE_LOOP_UNVERIFIED" ? (
                <div
                  role="status"
                  className={`mt-1.5 rounded border px-2 py-1.5 text-[10px] leading-snug space-y-0.5 ${
                    feasibility.seal_advisory.snapshot_head_shortfall_flag
                      ? "border-rose-500/60 bg-rose-950/55 text-rose-100"
                      : "border-amber-500/50 bg-amber-950/45 text-amber-100"
                  }`}
                >
                  <div className="flex flex-wrap items-center gap-1.5 font-semibold">
                    {feasibility.seal_advisory.snapshot_head_shortfall_flag ? (
                      <>
                        <ShieldAlert
                          className="h-3 w-3 shrink-0 text-rose-300"
                          aria-hidden="true"
                        />
                        <span>Snapshot Seal Head Shortfall</span>
                      </>
                    ) : (
                      <>
                        <AlertTriangle
                          className="h-3 w-3 shrink-0 text-amber-300"
                          aria-hidden="true"
                        />
                        <span>Passive Loop-Seal ΔP &amp; Routing Unverified</span>
                      </>
                    )}
                    {feasibility.seal_advisory.snapshot_max_delta_p_kpa !== null &&
                      feasibility.seal_advisory.snapshot_required_static_head_m !== null && (
                        <span className="font-mono-num text-[9.5px] opacity-90">
                          (ΔP={feasibility.seal_advisory.snapshot_max_delta_p_kpa.toFixed(2)} kPa →
                          Δh={feasibility.seal_advisory.snapshot_required_static_head_m.toFixed(2)}m
                          vs {feasibility.seal_advisory.max_single_module_static_head_m.toFixed(2)}m
                          module)
                        </span>
                      )}
                  </div>
                  <p className="opacity-90">{feasibility.seal_advisory.note}</p>
                </div>
              ) : feasibility.seal_advisory.verification_status ===
                "ASSUMED_MECHANICAL_TRAP_UNVERIFIED" ? (
                <div
                  role="status"
                  className="mt-1.5 rounded border border-slate-700/80 bg-slate-900/75 px-2 py-1.5 text-[10px] leading-snug text-slate-200 space-y-0.5"
                >
                  <div className="flex flex-wrap items-center gap-1.5 font-semibold text-slate-100">
                    <Info className="h-3 w-3 shrink-0 text-sky-300" aria-hidden="true" />
                    <span>Mechanical Float-Orifice Trap Assumed (Valve Unverified)</span>
                  </div>
                  <p className="text-slate-300">{feasibility.seal_advisory.note}</p>
                </div>
              ) : undefined,
            )}
            {renderVerdictCard(feasibility.mass_balance_check)}
            {renderVerdictCard(
              feasibility.stability_check,
              "Positive GM only indicates a small-angle restoring tendency near upright; large-angle righting & storm survival remain open (DD-09).",
            )}
          </div>
        </>
      )}

      {/* True 1:1 Isotropic-Scale Dimensioned Cross-Section SVG (watermarked preview only when stale) */}
      {sec && hull && svgAreas && svgStability && (
        <div className="shrink-0 rounded-lg border border-slate-800/90 bg-slate-950/75 p-2 space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-1.5 text-[10.5px]">
            <span className="font-semibold text-slate-200">
              1:1 Isotropic Cross-Section (px/m<sub>x</sub> = px/m<sub>y</sub>)
            </span>
            {isStalePreview ? (
              <span className="inline-flex items-center gap-1 rounded border border-amber-500/60 bg-amber-950/70 px-1.5 py-0.5 font-mono-num text-[9.5px] font-bold text-amber-200">
                <AlertTriangle className="h-3 w-3 shrink-0 text-amber-300" aria-hidden="true" />
                STALE PREVIEW — Inputs Changed (Verdict Suppressed)
              </span>
            ) : (
              <span
                className={`font-mono-num text-[10px] ${
                  feasibility?.spar_spare_height_m === null ? "text-amber-300" : "text-cyan-300"
                }`}
              >
                Spare H ={" "}
                {feasibility && feasibility.spar_spare_height_m !== null
                  ? formatUncertain(feasibility.spar_spare_height_m, mode, 2, true)
                  : "Undetermined"}
              </span>
            )}
          </div>
          {!isStalePreview && hasUnknownInputs && (
            <div className="inline-flex items-center gap-1 rounded border border-amber-500/45 bg-amber-950/45 px-2 py-0.5 text-[10px] text-amber-200">
              <AlertTriangle className="h-3 w-3 shrink-0 text-amber-300" aria-hidden="true" />
              <span>Nominal preview geometry (unknown input)</span>
            </div>
          )}

          <div className="flex items-center justify-center">
            <svg
              role="img"
              aria-label={
                isStalePreview
                  ? "Stale preview buoy cross-section geometry — inputs changed and verdicts suppressed."
                  : `True 1-to-1 isotropic scale buoy cross-section. Aperture diameter ${svgAreas.aperture_diameter_m.toFixed(2)} m, collar diameter ${hull.collar_diameter_m.toFixed(2)} m, spar diameter ${hull.spar_diameter_m.toFixed(2)} m, ${
                      feasibility && feasibility.spar_spare_height_m !== null
                        ? `spare spar height ${feasibility.spar_spare_height_m.nominal.toFixed(2)} m`
                        : "spare spar height undetermined"
                    }.`
              }
              viewBox={`${vbMinX.toFixed(1)} ${vbMinY.toFixed(1)} ${vbWidth.toFixed(1)} ${vbHeight.toFixed(1)}`}
              preserveAspectRatio="xMidYMid meet"
              className={`w-full h-[360px] select-none rounded bg-[#060c1a] ${
                isStalePreview ? "opacity-55" : ""
              }`}
            >
                  {/* Sky (z > 0) and Sea (z <= 0) Backdrop */}
                  <rect
                    x={vbMinX}
                    y={vbMinY}
                    width={vbWidth}
                    height={Math.max(0, 0 - vbMinY)}
                    fill="#091326"
                  />
                  <rect
                    x={vbMinX}
                    y={0}
                    width={vbWidth}
                    height={Math.max(0, vbMinY + vbHeight)}
                    fill="#071e35"
                    fillOpacity="0.88"
                  />

                  {/* Design Waterline z = 0.00 m */}
                  <line
                    x1={vbMinX}
                    y1={0}
                    x2={vbMinX + vbWidth}
                    y2={0}
                    stroke="#38bdf8"
                    strokeWidth={strokeMed}
                    strokeDasharray={`${6 * kScale} ${4 * kScale}`}
                  />

                  {/* Axisymmetric Centerline r = 0 */}
                  <line
                    x1={0}
                    y1={vbMinY + 6 * kScale}
                    x2={0}
                    y2={vbMinY + vbHeight - 6 * kScale}
                    stroke="#475569"
                    strokeWidth={strokeThin * 0.8}
                    strokeDasharray={`${4 * kScale} ${4 * kScale}`}
                  />

                  {/* Usable Spar Inner Envelope Guide (Insulation + Service Chase Deduction) */}
                  <rect
                    x={(-sec.spar_usable_radius_m * U).toFixed(2)}
                    y={(hull.collar_draft_m * U).toFixed(2)}
                    width={(2 * sec.spar_usable_radius_m * U).toFixed(2)}
                    height={(hull.spar_length_m * U).toFixed(2)}
                    fill="none"
                    stroke="#64748b"
                    strokeWidth={strokeThin * 0.85}
                    strokeDasharray={`${3 * kScale} ${3 * kScale}`}
                  />

                  {/* Axisymmetric Section Blocks (true physical coordinates, zero shrinking!) */}
                  {blocks.map((block, idx) => renderBlockRects(block, U, strokeThin, idx))}

                  {/* Explicit Rejected Flat Receiver Label when !svgAreas.spar_receiver_fits */}
                  {!svgAreas.spar_receiver_fits && (() => {
                    const isGrossFail = svgAreas.spar_receiver_gross_margin_m < 0;
                    const labelText = isGrossFail
                      ? `Spar Ø${hull.spar_diameter_m.toFixed(2)}m < D_win (→ collar)`
                      : `Spar bore Ø${svgAreas.spar_usable_diameter_m.toFixed(2)}m < D_win (→ collar)`;
                    const pillCenterY = hull.collar_draft_m * U + 18 * kScale;
                    const pillW = (isGrossFail ? 164 : 186) * kScale;
                    const pillH = 14 * kScale;
                    return (
                      <g>
                        <rect
                          x={(-pillW / 2).toFixed(1)}
                          y={(pillCenterY - pillH / 2).toFixed(1)}
                          width={pillW.toFixed(1)}
                          height={pillH.toFixed(1)}
                          rx={3 * kScale}
                          fill="rgba(2, 6, 23, 0.88)"
                          stroke="rgba(251, 113, 133, 0.45)"
                          strokeWidth={0.8 * kScale}
                        />
                        <text
                          x={0}
                          y={(pillCenterY + fontXs * 0.34).toFixed(1)}
                          textAnchor="middle"
                          fill="#fda4af"
                          fontSize={fontXs}
                          fontWeight="700"
                          fontFamily="monospace"
                        >
                          {labelText}
                        </text>
                      </g>
                    );
                  })()}

                  {/* Left Vertical Elevation Meter Ruler */}
                  <line
                    x1={rulerX}
                    y1={-domeTopZ * U}
                    x2={rulerX}
                    y2={hull.plate_bottom_depth_m * U}
                    stroke="#64748b"
                    strokeWidth={strokeThin}
                  />
                  {rulerTicks.map((tk, i) => {
                    const ty = -tk.z * U;
                    const isWaterline = tk.z === 0;
                    const hideDenseSparBottomLabel =
                      Math.abs(tk.z - -hull.spar_bottom_depth_m) < 1e-6 &&
                      (hull.plate_bottom_depth_m - hull.spar_bottom_depth_m) * U < fontXs * 1.25;
                    return (
                      <g key={`${tk.lbl}-${i}`}>
                        <line
                          x1={rulerX - 4 * kScale}
                          y1={ty}
                          x2={rulerX + 4 * kScale}
                          y2={ty}
                          stroke={isWaterline ? "#38bdf8" : "#94a3b8"}
                          strokeWidth={strokeThin}
                        />
                        {!hideDenseSparBottomLabel && (
                          <text
                            x={rulerX - 6 * kScale}
                            y={isWaterline ? ty - 3.5 * kScale : ty + fontXs * 0.35}
                            textAnchor="end"
                            fill={isWaterline ? "#7dd3fc" : "#94a3b8"}
                            fontSize={fontXs}
                            fontWeight={isWaterline ? "700" : "400"}
                            fontFamily="monospace"
                          >
                            {tk.lbl}
                          </text>
                        )}
                      </g>
                    );
                  })}

                  {/* Top Optical Aperture Diameter Dimension Line (D_ap) */}
                  <g>
                    <line
                      x1={-sec.aperture_radius_m * U}
                      y1={dataTopY - 12 * kScale}
                      x2={sec.aperture_radius_m * U}
                      y2={dataTopY - 12 * kScale}
                      stroke="#7dd3fc"
                      strokeWidth={strokeThin}
                    />
                    <text
                      x={0}
                      y={dataTopY - 18 * kScale}
                      textAnchor="middle"
                      fill="#bae6fd"
                      fontSize={fontSm}
                      fontFamily="monospace"
                    >
                      D_ap={svgAreas.aperture_diameter_m.toFixed(2)}m · D_win=
                      {svgAreas.receiver_window_diameter_m.toFixed(2)}m
                    </text>
                  </g>

                  {/* Bottom Hull Diameter Reference Caption (positioned below protruding stacks) */}
                  <text
                    x={0}
                    y={dataBottomY + 20 * kScale}
                    textAnchor="middle"
                    fill="#94a3b8"
                    fontSize={fontXs}
                    fontFamily="monospace"
                  >
                    Collar Ø{hull.collar_diameter_m.toFixed(2)}m · Spar Ø
                    {hull.spar_diameter_m.toFixed(2)}m · Plate Ø{hull.plate_diameter_m.toFixed(2)}m
                  </text>

                  {/* Right Hydrostatic Centers: M (z_M), B (z_B), and Balanced G (z_G) with Vertical Label Repulsion */}
                  <g>
                    {sec.z_g_m !== null && (
                      <line
                        x1={markerX - 8 * kScale}
                        y1={-sec.z_m_m * U}
                        x2={markerX - 8 * kScale}
                        y2={-sec.z_g_m * U}
                        stroke={
                          svgStability.gm_effective_m && svgStability.gm_effective_m.nominal > 0
                            ? "#10b981"
                            : "#f43f5e"
                        }
                        strokeWidth={strokeMed * 1.2}
                      />
                    )}

                    {hydroMarkers.map((mk) => {
                      const pillX = markerX + 10 * kScale;
                      const pillW = 56 * kScale;
                      const pillH = 12 * kScale;
                      return (
                        <g key={mk.id}>
                          {/* Horizontal guide from hull outer edge to true elevation dot */}
                          <line
                            x1={hull.spar_radius_m * U}
                            y1={mk.yExact}
                            x2={markerX}
                            y2={mk.yExact}
                            stroke={mk.stroke}
                            strokeWidth={strokeThin}
                            strokeDasharray={
                              mk.dashed ? `${3 * kScale} ${2 * kScale}` : undefined
                            }
                          />
                          {/* Leader line from true elevation dot to repelled label pill */}
                          <line
                            x1={markerX}
                            y1={mk.yExact}
                            x2={pillX}
                            y2={mk.yLabel}
                            stroke={mk.stroke}
                            strokeWidth={strokeThin * 0.9}
                            strokeOpacity="0.85"
                          />
                          {/* Exact true-scale elevation dot */}
                          <circle
                            cx={markerX}
                            cy={mk.yExact}
                            r={mk.radius}
                            fill={mk.fill}
                            stroke="#020617"
                            strokeWidth={strokeThin}
                          />
                          {/* Staggered dark label pill */}
                          <rect
                            x={pillX}
                            y={mk.yLabel - pillH / 2}
                            width={pillW}
                            height={pillH}
                            rx={2.5 * kScale}
                            fill="rgba(2, 6, 23, 0.88)"
                            stroke={mk.stroke}
                            strokeOpacity="0.55"
                            strokeWidth={0.75 * kScale}
                          />
                          <text
                            x={pillX + 3.5 * kScale}
                            y={mk.yLabel + fontXs * 0.34}
                            fill={mk.textFill}
                            fontSize={fontXs}
                            fontWeight="700"
                            fontFamily="monospace"
                          >
                            {mk.label}
                          </text>
                        </g>
                      );
                    })}
                  </g>
                </svg>
              </div>

              {/* Compact Legend + GM / FSC Readout */}
              <div className="flex flex-wrap items-center justify-between gap-1.5 text-[9.5px] text-slate-400">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1">
                    <span className="inline-block h-2 w-2 rounded-xs bg-sky-400/70" />
                    Optics
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="inline-block h-2 w-2 rounded-xs bg-cyan-400" />
                    Window
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="inline-block h-2 w-2 rounded-xs bg-amber-400" />
                    Stages
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="inline-block h-2 w-2 rounded-xs bg-teal-500" />
                    Condenser
                  </span>
                  {options.retained_product_mass_kg > 0 && (
                    <span className="inline-flex items-center gap-1">
                      <span className="inline-block h-2 w-2 rounded-xs bg-blue-500" />
                      Storage
                    </span>
                  )}
                  <span className="inline-flex items-center gap-1">
                    <span className="inline-block h-2 w-2 rounded-xs bg-slate-400" />
                    Ballast
                  </span>
                </div>
                {!isStalePreview &&
                  stability?.gm_effective_m &&
                  stability?.gm_free_surface_correction_m && (
                    <span className="font-mono-num text-slate-300">
                      GM<sub>eff</sub>={formatSigned(stability.gm_effective_m.nominal, 3)}m (FSC −
                      {stability.gm_free_surface_correction_m.nominal.toFixed(3)}m)
                    </span>
                  )}
              </div>
            </div>
          )}

          {/* Direct-Manipulation Packaging & Loading Controls (always available; does NOT re-run thermal ODE) */}
          <fieldset className="shrink-0 space-y-2.5 rounded-lg border border-slate-800/90 bg-slate-950/60 p-2.5">
            <legend className="flex items-center gap-1.5 px-1 text-[10.5px] font-semibold uppercase tracking-wider text-cyan-300">
              <Anchor className="h-3.5 w-3.5" aria-hidden="true" />
              Packaging &amp; Loading Controls
            </legend>

            {/* Uncertainty Mode Toggle */}
            <div className="space-y-1">
              <div className="flex items-center justify-between gap-2 text-[11px]">
                <span className="font-medium text-slate-200">Uncertainty Envelope</span>
                <span
                  className="font-mono-num text-[10px] text-slate-400"
                  title="Certified interval bounds + 16,384 corner witnesses in 14-D Range Box mode"
                >
                  {options.uncertainty_mode === "interval_box"
                    ? `Certified box + ${(feasibility?.corner_count ?? 16384).toLocaleString()} witnesses`
                    : "1 nominal point"}
                </span>
              </div>
              <div
                role="group"
                aria-label="Uncertainty evaluation mode"
                className="grid grid-cols-2 gap-1 rounded-md border border-slate-800 bg-slate-900/90 p-0.5 text-[10.5px]"
              >
                {(
                  [
                    [
                      "interval_box",
                      "14-D Range Box",
                      "Certified interval bounds + 16,384 corner witnesses",
                    ],
                    ["fixed_nominal", "Fixed Nominal", "Single deterministic nominal point"],
                  ] as Array<[UncertaintyMode, string, string]>
                ).map(([m, lbl, tip]) => (
                  <button
                    key={m}
                    type="button"
                    title={tip}
                    aria-pressed={options.uncertainty_mode === m}
                    onClick={() => onPatchOptions({ uncertainty_mode: m })}
                    className={`rounded px-2 py-1 font-medium transition-colors ${
                      options.uncertainty_mode === m
                        ? "bg-cyan-500/20 text-cyan-100 border border-cyan-400/50"
                        : "text-slate-400 hover:text-slate-200 border border-transparent"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            {/* Inter-Stage Seal Mode */}
            <div className="space-y-1">
              <span className="block text-[11px] font-medium text-slate-200">
                Inter-Stage Hydraulic Seal
              </span>
              <div
                role="group"
                aria-label="Inter-stage seal mode"
                className="grid grid-cols-2 gap-1 rounded-md border border-slate-800 bg-slate-900/90 p-0.5 text-[10.5px]"
              >
                {(
                  [
                    ["float_orifice", "Float-Orifice (0.33m)"],
                    ["gravity_loop_seal", "Gravity U-Seal (0.62m)"],
                  ] as Array<[StageSealMode, string]>
                ).map(([s, lbl]) => (
                  <button
                    key={s}
                    type="button"
                    aria-pressed={options.stage_seal_mode === s}
                    onClick={() => onPatchOptions({ stage_seal_mode: s })}
                    className={`rounded px-2 py-1 font-medium transition-colors ${
                      options.stage_seal_mode === s
                        ? "bg-amber-500/20 text-amber-100 border border-amber-400/50"
                        : "text-slate-400 hover:text-slate-200 border border-transparent"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            {/* Ballast Material */}
            <div className="space-y-1">
              <span className="block text-[11px] font-medium text-slate-200">
                Ballast Material (t/m³)
              </span>
              <div
                role="group"
                aria-label="Ballast material"
                className="grid grid-cols-2 gap-1 text-[10.5px]"
              >
                {BALLAST_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={options.ballast_material === opt.id}
                    onClick={() => onPatchOptions({ ballast_material: opt.id })}
                    className={`rounded border px-2 py-1 font-medium transition-colors ${
                      options.ballast_material === opt.id
                        ? "border-sky-400/60 bg-sky-500/20 text-sky-100"
                        : "border-slate-800 bg-slate-900/80 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Ballast Vertical Offset Slider */}
            <SliderField
              label="Ballast Vertical Offset"
              symbol="Δz"
              unit="m"
              value={options.ballast_z_offset_m}
              min={0.0}
              max={2.5}
              step={0.05}
              decimals={2}
              accentColor="#f59e0b"
              tooltip="Raise solid ballast upward by Δz at constant displacement to observe z_G shifting upward and crossing z_M (GM < 0)."
              onChange={(val) => onPatchOptions({ ballast_z_offset_m: val })}
            />

            {/* Onboard Water Storage Slider */}
            <SliderField
              label="Onboard Water Storage"
              symbol="m_store"
              unit="kg"
              value={options.retained_product_mass_kg}
              min={0}
              max={1500}
              step={25}
              decimals={0}
              accentColor="#38bdf8"
              tooltip="Retained freshwater mass held onboard [0–1,500 kg]. Default 0 kg = Continuous Freshwater Export."
              onChange={(val) => onPatchOptions({ retained_product_mass_kg: Math.round(val) })}
            />

            {/* Unknown-Input Test Toggles + Reset */}
            <div className="space-y-1.5 border-t border-slate-800/80 pt-2">
              <div className="flex items-center justify-between gap-2 text-[10.5px]">
                <span className="font-medium text-slate-300">Unknown-Input Test (→ UNDETERMINED)</span>
                {!isDefaultOptions && (
                  <button
                    type="button"
                    onClick={onResetOptions}
                    className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-[10px] text-slate-200 hover:border-cyan-400/60"
                  >
                    <RotateCcw className="h-2.5 w-2.5" aria-hidden="true" />
                    Reset M5 Defaults
                  </button>
                )}
              </div>
              <div className="flex flex-wrap gap-1">
                {UNKNOWN_TOGGLE_ITEMS.map((item) => {
                  const active = options.unknown_inputs.includes(item.key);
                  return (
                    <button
                      key={item.key}
                      type="button"
                      aria-pressed={active}
                      onClick={() => toggleUnknownInput(item.key)}
                      className={`rounded-full border px-2 py-0.5 text-[10px] font-medium transition-colors ${
                        active
                          ? "border-amber-400/70 bg-amber-500/20 text-amber-100"
                          : "border-slate-700/80 bg-slate-900 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {active ? `Unknown: ${item.label}` : `Mark ${item.label} Unknown`}
                    </button>
                  );
                })}
              </div>
            </div>
          </fieldset>

          {/* Compact Engineering Breakdown: Areas + Top Uncertainties + Mass Ledger + M4 Fixture (strictly current) */}
          {feasibility && areas && massBudget && (
            <div className="shrink-0 space-y-2">
              {/* Collapsible Areas & Uncertainties Drawer */}
              <div className="rounded-lg border border-slate-800/90 bg-slate-950/65">
                <h3 className="m-0">
                  <button
                    type="button"
                    aria-expanded={detailsOpen}
                    onClick={() => setDetailsOpen((v) => !v)}
                    className="flex w-full items-center justify-between px-2.5 py-1.5 text-left text-[11px] font-semibold text-slate-200 hover:bg-slate-900/60 rounded-lg"
                  >
                    <span className="flex items-center gap-1.5">
                      {detailsOpen ? (
                        <ChevronDown className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
                      ) : (
                        <ChevronRight className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                      )}
                      <span>Area Distinction &amp; Dominant Uncertainties</span>
                    </span>
                  </button>
                </h3>

                {detailsOpen && (
                  <div className="border-t border-slate-800/80 p-2.5 space-y-2.5 text-[10.5px]">
                    {/* Area Distinction Table */}
                    <div className="grid grid-cols-2 gap-1.5 font-mono-num">
                      <div className="rounded border border-slate-800 bg-slate-900/70 p-1.5">
                        <div className="text-[9.5px] text-slate-400">Optical Aperture A<sub>ap</sub></div>
                        <div className="font-semibold text-sky-200">
                          {areas.aperture_area_m2.toFixed(2)} m² (Ø{areas.aperture_diameter_m.toFixed(2)}m)
                        </div>
                        <div className="text-[9.5px] text-slate-400">
                          Overhang: {formatSigned(areas.radial_overhang_m, 3)} m/side
                        </div>
                      </div>
                      <div className="rounded border border-slate-800 bg-slate-900/70 p-1.5">
                        <div className="text-[9.5px] text-slate-400">Receiver A<sub>abs</sub> = A<sub>ap</sub>/C</div>
                        <div className="font-semibold text-cyan-200">
                          {areas.receiver_area_m2.toFixed(3)} m² (Ø{areas.receiver_window_diameter_m.toFixed(2)}m)
                        </div>
                        <div
                          className={`text-[9.5px] leading-snug ${
                            areas.spar_receiver_fits ? "text-emerald-300" : "text-rose-300"
                          }`}
                          title={`One-sided radial clearances — spar usable: ${formatSigned(areas.spar_receiver_usable_margin_m, 3)} m/side, spar gross: ${formatSigned(areas.spar_receiver_gross_margin_m, 3)} m/side, collar usable: ${formatSigned(areas.collar_receiver_radial_margin_m, 3)} m/side`}
                        >
                          {areas.spar_receiver_fits
                            ? `Fits spar (${formatSigned(areas.spar_receiver_usable_margin_m, 2)} m/side)`
                            : `Spar ${formatSigned(areas.spar_receiver_usable_margin_m, 2)} m/side (gross ${formatSigned(areas.spar_receiver_gross_margin_m, 2)}) → collar ${formatSigned(areas.collar_receiver_radial_margin_m, 2)} m/side`}
                        </div>
                      </div>
                      <div className="rounded border border-slate-800 bg-slate-900/70 p-1.5">
                        <div className="text-[9.5px] text-slate-400">Heat-Transfer A<sub>wall</sub></div>
                        <div className="font-semibold text-slate-100">
                          {areas.a_wall_m2.toFixed(3)} m²/stage
                        </div>
                        <div className="text-[9.5px] text-slate-400">
                          Folded extra H: {formatSigned(areas.folded_hx_extra_height_per_stage_m, 3)} m
                        </div>
                      </div>
                      <div className="rounded border border-slate-800 bg-slate-900/70 p-1.5">
                        <div className="text-[9.5px] text-slate-400">Usable Spar Section</div>
                        <div className="font-semibold text-slate-100">
                          {areas.spar_usable_area_m2.toFixed(3)} m² (Ø{areas.spar_usable_diameter_m.toFixed(2)}m)
                        </div>
                        <div className="text-[9.5px] text-slate-400">
                          Gross: {areas.spar_gross_area_m2.toFixed(3)} m²
                        </div>
                      </div>
                    </div>

                    {/* Dominant Uncertainties Ranking */}
                    {feasibility.top_uncertainties.length > 0 && (
                      <div className="space-y-1">
                        <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                          Dominant Uncertain Assumptions (Spare-Height Swing)
                        </div>
                        <div className="space-y-1">
                          {feasibility.top_uncertainties.slice(0, 5).map((uItem, idx) => {
                            const maxSwing = Math.max(
                              0.05,
                              feasibility.top_uncertainties[0]?.spare_height_swing_m ?? 1,
                            );
                            const barPct = Math.min(
                              100,
                              (uItem.spare_height_swing_m / maxSwing) * 100,
                            );
                            return (
                              <div key={uItem.parameter} className="space-y-0.5">
                                <div className="flex items-center justify-between gap-2 font-mono-num text-[10px]">
                                  <span className="text-slate-200 truncate">
                                    #{idx + 1} {uItem.parameter}
                                  </span>
                                  <span className="shrink-0 text-amber-200">
                                    ΔH={uItem.spare_height_swing_m.toFixed(2)}m
                                    {uItem.gm_eff_swing_m !== null &&
                                      ` · ΔGM=${uItem.gm_eff_swing_m.toFixed(3)}m`}
                                  </span>
                                </div>
                                <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                                  <div
                                    className={`h-full ${idx === 0 ? "bg-amber-400" : "bg-cyan-500/80"}`}
                                    style={{ width: `${Math.max(4, barPct)}%` }}
                                  />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Separated Mass Ledger + Collapsible Component Table + M4 Fixture Note */}
              <div className="rounded-lg border border-slate-800/90 bg-slate-950/65 p-2.5 space-y-2 text-[10.5px]">
                <div className="flex items-center justify-between gap-2">
                  <span className="flex items-center gap-1.5 font-semibold text-slate-200">
                    <Scale className="h-3.5 w-3.5 text-emerald-300" aria-hidden="true" />
                    Separated Mass Ledger (z = 0.00 m)
                  </span>
                  <span className="font-mono-num text-[10px] text-emerald-300">
                    Displaced: {massBudget.displaced_mass_kg.toFixed(1)} kg
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-1.5 font-mono-num">
                  <div className="rounded border border-slate-800 bg-slate-900/70 p-1.5">
                    <div className="text-[9.5px] text-slate-400">Dry Mass</div>
                    {massBudget.dry_mass_kg !== null ? (
                      <div className="font-semibold text-slate-100">
                        {massBudget.dry_mass_kg.nominal.toFixed(1)} kg
                      </div>
                    ) : (
                      <>
                        <div className="font-semibold text-amber-200">Undetermined</div>
                        <div className="text-[9px] text-slate-400">unknown input</div>
                      </>
                    )}
                  </div>
                  <div className="rounded border border-slate-800 bg-slate-900/70 p-1.5">
                    <div className="text-[9.5px] text-slate-400">Op. Liquid</div>
                    {massBudget.operating_liquid_mass_kg !== null ? (
                      <div className="font-semibold text-sky-200">
                        {massBudget.operating_liquid_mass_kg.nominal.toFixed(1)} kg
                      </div>
                    ) : (
                      <>
                        <div className="font-semibold text-amber-200">Undetermined</div>
                        <div className="text-[9px] text-slate-400">unknown input</div>
                      </>
                    )}
                  </div>
                  <div className="rounded border border-slate-800 bg-slate-900/70 p-1.5">
                    <div className="text-[9.5px] text-slate-400">Req. Ballast</div>
                    {massBudget.required_ballast_mass_kg !== null ? (
                      <div
                        className={`font-semibold ${
                          massBudget.required_ballast_mass_kg.nominal < 0
                            ? "text-rose-300"
                            : "text-amber-200"
                        }`}
                      >
                        {massBudget.required_ballast_mass_kg.nominal.toFixed(1)} kg
                      </div>
                    ) : (
                      <>
                        <div className="font-semibold text-amber-200">Undetermined</div>
                        <div className="text-[9px] text-slate-400">unknown input</div>
                      </>
                    )}
                  </div>
                </div>

                {/* Collapsible Component Mass Breakdown */}
                {hasUnknownInputs || massBudget.components_nominal.length === 0 ? (
                  <div className="rounded border border-amber-500/35 bg-amber-950/30 px-2 py-1.5 text-[10px] text-amber-200/90">
                    Component mass breakdown withheld while decisive input is unknown
                  </div>
                ) : (
                  <>
                    <button
                      type="button"
                      aria-expanded={ledgerOpen}
                      onClick={() => setLedgerOpen((v) => !v)}
                      className="flex w-full items-center justify-between rounded border border-slate-800/80 bg-slate-900/60 px-2 py-1 text-[10.5px] font-medium text-slate-300 hover:text-white"
                    >
                      <span>
                        Component Breakdown ({massBudget.components_nominal.length} items, nominal)
                      </span>
                      {ledgerOpen ? (
                        <ChevronDown className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
                      ) : (
                        <ChevronRight className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                      )}
                    </button>

                    {ledgerOpen && (
                      <div className="overflow-x-auto rounded border border-slate-800">
                        <table className="w-full border-collapse text-left text-[10px]">
                          <thead>
                            <tr className="border-b border-slate-800 bg-slate-900/80 text-[9.5px] uppercase text-slate-400">
                              <th scope="col" className="px-1.5 py-1">Component</th>
                              <th scope="col" className="px-1.5 py-1 text-right">Mass</th>
                              <th scope="col" className="px-1.5 py-1 text-right">z<sub>cm</sub></th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/70 font-mono-num">
                            {massBudget.components_nominal.map((c) => (
                              <tr key={c.name} title={c.origin}>
                                <td className="px-1.5 py-1 text-slate-200 font-sans">
                                  <div className="font-medium leading-tight">{c.name}</div>
                                  <div className="text-[9px] text-slate-500 truncate max-w-[180px]">
                                    {c.category} · {c.origin}
                                  </div>
                                </td>
                                <td className="px-1.5 py-1 text-right text-slate-100 whitespace-nowrap">
                                  {c.mass_kg.toFixed(1)} kg
                                </td>
                                <td className="px-1.5 py-1 text-right text-cyan-200 whitespace-nowrap">
                                  {c.z_cm_m.toFixed(2)} m
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </>
                )}

                {/* Separate M4 Ideal-Cylinder Fixture Reference (never mixed with calculated z_G) */}
                <div className="rounded border border-slate-800/90 bg-slate-900/50 px-2 py-1.5 text-[10px] text-slate-400 leading-snug">
                  <strong className="text-slate-300">M4 Ideal-Cylinder Fixture (separate):</strong>{" "}
                  V<sub>disp</sub>={feasibility.m4_fixture.hydrostatics.v_disp_m3.toFixed(4)} m³, m
                  <sub>disp</sub>={feasibility.m4_fixture.hydrostatics.m_disp_kg.toFixed(1)} kg, z
                  <sub>B</sub>={feasibility.m4_fixture.hydrostatics.z_b_m.toFixed(4)} m; with
                  assumed M4 z<sub>G</sub>={feasibility.m4_fixture.assumed_z_g_m.toFixed(3)} m →
                  uncorrected GM={formatSigned(feasibility.m4_fixture.gm_uncorrected_m, 3)} m.
                </div>
              </div>
            </div>
          )}
    </section>
  );
}
