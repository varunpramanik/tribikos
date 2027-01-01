import { AlertTriangle, Compass, ShieldAlert, Waves } from "lucide-react";
import type { CenterRayAlignmentRegime, SimulateResponse } from "../types/api";
import { formatFixed, formatHoursHHMM } from "../utils/format";
import type { Zone3ViewMode } from "./PhysicalFeasibilityPanel";

interface BuoySchematicProps {
  simulation: SimulateResponse | null;
  onOpenExplainer: () => void;
  zone3View?: Zone3ViewMode;
  onZone3ViewChange?: (mode: Zone3ViewMode) => void;
  m4RaoReferenceOnly?: boolean;
  m4RaoReferenceReason?: string;
}

/**
 * Map stage temperature [°C] onto a perceptually clear marine thermal palette
 * (cool ocean teal at 20 °C -> amber at 70 °C -> coral/crimson at 115 °C).
 */
function tempToStageFill(tempC: number): string {
  const t = Math.max(0, Math.min(1, (tempC - 20) / 95));
  if (t < 0.35) {
    const u = t / 0.35;
    const r = Math.round(14 + u * (34 - 14));
    const g = Math.round(116 + u * (197 - 116));
    const b = Math.round(144 + u * (160 - 144));
    return `rgb(${r}, ${g}, ${b})`;
  }
  if (t < 0.7) {
    const u = (t - 0.35) / 0.35;
    const r = Math.round(34 + u * (245 - 34));
    const g = Math.round(197 + u * (158 - 197));
    const b = Math.round(160 + u * (11 - 160));
    return `rgb(${r}, ${g}, ${b})`;
  }
  const u = (t - 0.7) / 0.3;
  const r = Math.round(245 + u * (225 - 245));
  const g = Math.round(158 + u * (29 - 158));
  const b = Math.round(11 + u * (72 - 11));
  return `rgb(${r}, ${g}, ${b})`;
}

/** Generate inward-grooved Fresnel prism sawtooth polyline points across [xStart, xEnd]. */
function buildFresnelSawtoothPoints(
  xStart: number,
  xEnd: number,
  yTop: number,
  yTip: number,
  teeth: number,
): string {
  const pts: string[] = [];
  const pitch = (xEnd - xStart) / teeth;
  for (let i = 0; i < teeth; i++) {
    const x0 = xStart + i * pitch;
    const xMid = x0 + pitch * 0.5;
    const x1 = x0 + pitch;
    pts.push(`${x0.toFixed(1)},${yTop}`);
    pts.push(`${xMid.toFixed(1)},${yTip}`);
    if (i === teeth - 1) {
      pts.push(`${x1.toFixed(1)},${yTop}`);
    }
  }
  return pts.join(" ");
}

const FRESNEL_TEETH_POINTS = buildFresnelSawtoothPoints(110, 250, 130, 135, 14);

function conePalette(regime: CenterRayAlignmentRegime | undefined): {
  fillId: string;
  stroke: string;
  axis: string;
  dot: string;
  rayColor: string;
  rayDashed: boolean;
} {
  switch (regime) {
    case "OUTSIDE_CONE_THROUGHOUT":
      return {
        fillId: "url(#coneGradOutside)",
        stroke: "#fb7185",
        axis: "#fda4af",
        dot: "#fda4af",
        rayColor: "#fb7185",
        rayDashed: true,
      };
    case "SOMETIMES_INSIDE_CONE":
      return {
        fillId: "url(#coneGradPartial)",
        stroke: "#f59e0b",
        axis: "#fcd34d",
        dot: "#fcd34d",
        rayColor: "#fbbf24",
        rayDashed: true,
      };
    default:
      return {
        fillId: "url(#coneGradOk)",
        stroke: "#22d3ee",
        axis: "#67e8f9",
        dot: "#67e8f9",
        rayColor: "#fbbf24",
        rayDashed: false,
      };
  }
}

export function BuoySchematic({
  simulation,
  onOpenExplainer,
  zone3View,
  onZone3ViewChange,
  m4RaoReferenceOnly = false,
  m4RaoReferenceReason = "",
}: BuoySchematicProps) {
  const optics = simulation?.optics_wave;
  const waterfall = simulation?.stage_waterfall;
  const kpis = simulation?.kpis;
  const stages = waterfall?.stages ?? [];

  const thetaMaxDeg = optics?.theta_max_deg ?? 0;
  const thetaAcceptDeg = optics?.theta_accept_deg ?? 11.54;
  const sunZenithDeg = optics?.reference_solar_zenith_deg ?? 0;
  const trackingMode = simulation?.config.optical_tracking_mode ?? 0;
  const regime = optics?.center_ray_alignment_regime;
  const palette = conePalette(regime);

  // Concentration-coupled CPC throat half-width (wide at 1x, tightly funneled at 15x)
  const concRatio = simulation?.config.concentration_ratio ?? 5.0;
  const throatHalfW = Math.round(22 + 24 / Math.sqrt(Math.max(1, concRatio)));

  // True-angle hull pitch (zero unlabeled clamping across full [0, 45°] domain)
  const hullPitchDeg = thetaMaxDeg;
  // Optical axis orientation in world SVG coordinates (clockwise from Zenith 0°):
  // - DIURNAL_TRACKING (mode 0): aimed at Sun + hull pitch excursion (sunZenithDeg + thetaMaxDeg)
  // - FIXED_ZENITH (mode 1): upright-mounted axis rocked by hull pitch (0° + thetaMaxDeg)
  const opticalAxisDeg = trackingMode === 0 ? sunZenithDeg + hullPitchDeg : hullPitchDeg;

  // Exact world coordinates of rotated flat Fresnel aperture focal vertex (180, 128)
  // pivoted around waterline center (180, 226) -> 0.00 px optical ray parallax
  const pivotX = 180;
  const pivotY = 226;
  const apertureFocalLocalY = 128;
  const tiltRad = (hullPitchDeg * Math.PI) / 180;
  const apX = pivotX + (pivotY - apertureFocalLocalY) * Math.sin(tiltRad);
  const apY = pivotY - (pivotY - apertureFocalLocalY) * Math.cos(tiltRad);

  // Exact true-angle circular-sector acceptance cone (supports full (0°, 90°] including C=1x 180° hemisphere)
  const coneLen = 92;
  const acceptRad = (Math.max(0.2, Math.min(90, thetaAcceptDeg)) * Math.PI) / 180;
  const sectorX = coneLen * Math.sin(acceptRad);
  const sectorY = coneLen * Math.cos(acceptRad);
  const coneSectorPath = `M 0 0 L ${(-sectorX).toFixed(2)} ${(-sectorY).toFixed(2)} A ${coneLen} ${coneLen} 0 0 1 ${sectorX.toFixed(2)} ${(-sectorY).toFixed(2)} Z`;

  // True-angle incoming Solar Beam & Sun orb at +sunZenithDeg from vertical, terminating at (apX, apY)
  const sunRad = (sunZenithDeg * Math.PI) / 180;
  const sunLen = 96;
  const sunX = apX + sunLen * Math.sin(sunRad);
  const sunY = apY - sunLen * Math.cos(sunRad);
  const sunPerpX = Math.cos(sunRad);
  const sunPerpY = Math.sin(sunRad);

  // Stack N stages cleanly inside the double-walled MED cutaway (y = 194 .. 382, height = 188 px)
  const stackTop = 194;
  const stackHeight = 188;
  const nStages = Math.max(1, stages.length);
  const gap = nStages > 8 ? 2 : 3;
  const stageH = (stackHeight - gap * (nStages - 1)) / nStages;

  const peakTimeLabel =
    waterfall && waterfall.t_peak_hours !== null
      ? formatHoursHHMM(waterfall.t_peak_hours)
      : "none";
  const flipZenithLabel = sunZenithDeg > 2 || apX > 250;
  const flipSunLabel = sunX > 286;

  return (
    <section
      aria-label="Interactive spar-buoy cross-section schematic"
      className="flex flex-col min-h-0 lg:overflow-y-auto border-r border-slate-800/90 bg-[#080e1c] p-3.5"
    >
      {/* Header with Explicit Separate Stage & Optics Reference Timestamps */}
      <div className="shrink-0 space-y-2 pb-2 border-b border-slate-800/80">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Interactive Spar-Buoy Cross-Section
            </h2>
            <p className="font-mono-num text-[10.5px] text-cyan-300/90 mt-0.5">
              {simulation && !simulation.run_completed
                ? "Partial Pre-Failure Stage Temps"
                : "Peak-Production Stage Temps"}{" "}
              (t = {peakTimeLabel})
            </p>
            <p className="font-mono-num text-[10.5px] text-amber-200/90">
              Optics Reference:{" "}
              {optics
                ? `${optics.reference_label} (θ_sun = ${formatFixed(optics.reference_solar_zenith_deg, 1)}°)`
                : "Solar Noon"}
            </p>
          </div>

          <div className="flex items-center gap-1.5">
            {regime === "OUTSIDE_CONE_THROUGHOUT" ? (
              <button
                type="button"
                onClick={onOpenExplainer}
                className="inline-flex items-center gap-1 rounded-full border border-rose-500/70 bg-rose-950/80 px-2.5 py-1 text-[10.5px] font-semibold text-rose-100 hover:bg-rose-900/80"
                title="Center ray stays outside ±θ_accept across the entire wave cycle at the reference Sun angle — click to explore"
              >
                <AlertTriangle className="h-3.5 w-3.5 text-rose-300" aria-hidden="true" />
                <span>Outside Cone Throughout · Explore Why →</span>
              </button>
            ) : regime === "SOMETIMES_INSIDE_CONE" ? (
              <button
                type="button"
                onClick={onOpenExplainer}
                className="inline-flex items-center gap-1 rounded-full border border-amber-500/70 bg-amber-950/80 px-2.5 py-1 text-[10.5px] font-semibold text-amber-100 hover:bg-amber-900/80"
                title="Center ray swings into and out of ±θ_accept during each wave cycle — click to explore"
              >
                <AlertTriangle className="h-3.5 w-3.5 text-amber-300" aria-hidden="true" />
                <span>Partial Wave Spill · Explore Why →</span>
              </button>
            ) : (
              <span className="rounded-full border border-emerald-500/40 bg-emerald-950/50 px-2.5 py-0.5 text-[10.5px] font-medium text-emerald-200">
                Always Inside Cone ({optics?.reference_label ?? "Noon"})
              </span>
            )}
          </div>
        </div>

        {zone3View && onZone3ViewChange && (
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
        )}
      </div>

      {/* Top 3 Non-Overlapping Optical Telemetry Chips (Hard-Cone Pointing Error vs Gaussian Capture) */}
      <div className="shrink-0 mt-2 grid grid-cols-3 gap-1.5 font-mono-num text-[11px]">
        <div
          className={`min-w-0 rounded-md border px-1.5 py-1 ${
            regime === "OUTSIDE_CONE_THROUGHOUT"
              ? "border-rose-500/60 bg-rose-950/35"
              : regime === "SOMETIMES_INSIDE_CONE"
                ? "border-amber-500/50 bg-amber-950/30"
                : "border-slate-800 bg-slate-950/75"
          }`}
          title={
            optics
              ? `Pointing error |e|: bias ${formatFixed(optics.pointing_bias_deg, 1)}° ± wave pitch ${formatFixed(thetaMaxDeg, 1)}°`
              : "Pointing error |e| over wave cycle"
          }
        >
          <div className="truncate text-[10px] text-slate-400" title="Pointing Error |e|">
            Err |e|
          </div>
          <div
            className={`truncate font-semibold ${
              regime === "OUTSIDE_CONE_THROUGHOUT"
                ? "text-rose-200"
                : regime === "SOMETIMES_INSIDE_CONE"
                  ? "text-amber-200"
                  : "text-slate-100"
            }`}
          >
            {optics
              ? `${formatFixed(optics.pointing_error_min_deg, 1)}°–${formatFixed(optics.pointing_error_max_deg, 1)}°`
              : "—"}
          </div>
          <div
            className="truncate text-[9px] text-slate-400"
            title={
              optics
                ? `Bias ${formatFixed(optics.pointing_bias_deg, 1)}° ± wave pitch ${formatFixed(thetaMaxDeg, 1)}°`
                : undefined
            }
          >
            b={formatFixed(optics?.pointing_bias_deg, 1)}° ±{formatFixed(thetaMaxDeg, 1)}°
          </div>
        </div>
        <div
          className="min-w-0 rounded-md border border-slate-800 bg-slate-950/75 px-1.5 py-1"
          title={`Acceptance half-angle ±θ_a = ±${formatFixed(thetaAcceptDeg, 1)}° at concentration C = ${concRatio.toFixed(1)}×`}
        >
          <div className="truncate text-[10px] text-slate-400" title="Acceptance Cone ±θ_a">
            Cone ±θ
          </div>
          <div className="truncate font-semibold text-cyan-200">
            ±{formatFixed(thetaAcceptDeg, 1)}°
          </div>
          <div className="truncate text-[9px] text-slate-400">C = {concRatio.toFixed(1)}×</div>
        </div>
        <div
          className="min-w-0 rounded-md border border-slate-800 bg-slate-950/75 px-1.5 py-1"
          title="Wave-averaged Gaussian beam capture η̄_cap (256-phase erf)"
        >
          <div
            className="truncate text-[10px] text-slate-400"
            title="Wave-averaged Gaussian beam capture η̄_cap"
          >
            Capture η̄
          </div>
          <div className="truncate font-semibold text-amber-200">
            {optics ? `${(optics.wave_averaged_capture_noon * 100).toFixed(1)}%` : "—"}
          </div>
          <div className="truncate text-[9px] text-slate-400" title="256-phase erf quadrature">
            256-pt erf
          </div>
        </div>
      </div>

      {/* Live True-Angle Engineering Cross-Section SVG (widened viewBox prevents clipping up to 45° pitch) */}
      <div className="relative shrink-0 flex items-center justify-center min-h-[320px] py-1.5">
        <svg
          role="img"
          aria-label={`Oceanographic MED buoy cross-section. Stage temperatures at ${peakTimeLabel}; optics at ${optics?.reference_label ?? "Solar Noon"} with Sun zenith ${formatFixed(sunZenithDeg, 1)} degrees, hull pitch ${formatFixed(hullPitchDeg, 1)} degrees, acceptance cone plus or minus ${formatFixed(thetaAcceptDeg, 1)} degrees across ${nStages} MED stages.`}
          viewBox="-18 0 396 496"
          className="w-full max-w-[380px] h-auto max-h-[495px] select-none rounded-lg overflow-hidden"
        >
          <defs>
            <linearGradient id="skyGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#091226" />
              <stop offset="100%" stopColor="#0f1d38" />
            </linearGradient>
            <linearGradient id="seaGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#0b2944" stopOpacity="0.88" />
              <stop offset="100%" stopColor="#061529" stopOpacity="0.98" />
            </linearGradient>
            <linearGradient id="coneGradOk" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.06" />
              <stop offset="100%" stopColor="#22d3ee" stopOpacity="0.28" />
            </linearGradient>
            <linearGradient id="coneGradPartial" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#f59e0b" stopOpacity="0.08" />
              <stop offset="100%" stopColor="#f59e0b" stopOpacity="0.30" />
            </linearGradient>
            <linearGradient id="coneGradOutside" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#f43f5e" stopOpacity="0.08" />
              <stop offset="100%" stopColor="#f43f5e" stopOpacity="0.32" />
            </linearGradient>
            <linearGradient id="cpcMirrorGrad" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.24" />
              <stop offset="50%" stopColor="#0f172a" stopOpacity="0.65" />
              <stop offset="100%" stopColor="#7dd3fc" stopOpacity="0.22" />
            </linearGradient>
            <linearGradient id="hullSponsonGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#334155" />
              <stop offset="100%" stopColor="#1e293b" />
            </linearGradient>
          </defs>

          {/* Sky & Sea background covering full widened viewBox [-18, 378] */}
          <rect x="-18" y="0" width="396" height={pivotY} fill="url(#skyGrad)" />
          <path
            d="M -18 226 Q 31 218 81 226 T 180 226 T 279 226 T 378 226 L 378 496 L -18 496 Z"
            fill="url(#seaGrad)"
          />
          <path
            d="M -18 226 Q 31 218 81 226 T 180 226 T 279 226 T 378 226"
            fill="none"
            stroke="#38bdf8"
            strokeWidth="2"
            strokeOpacity="0.65"
          />

          {/* Vertical Zenith 0° Reference Axis anchored at exact rotated focal vertex (apX, apY) */}
          <line
            x1={apX.toFixed(2)}
            y1="14"
            x2={apX.toFixed(2)}
            y2={apY.toFixed(2)}
            stroke="#64748b"
            strokeWidth="1"
            strokeDasharray="4 4"
            strokeOpacity="0.65"
          />
          <text
            x={(flipZenithLabel ? apX - 6 : apX + 6).toFixed(1)}
            y="22"
            textAnchor={flipZenithLabel ? "end" : "start"}
            fill="#94a3b8"
            fontSize="9.5"
            fontFamily="monospace"
          >
            Zenith 0°
          </text>

          {/* Waterline & Sea State Labels (clear of chined floatation hull even at 45° pitch) */}
          <text x="-10" y="218" fill="#7dd3fc" fontSize="9" fontFamily="monospace">
            Waterline
          </text>
          <text x="-10" y="242" fill="#38bdf8" fontSize="9" fontFamily="monospace">
            H_s = {formatFixed(simulation?.config.hs_m, 1)} m
          </text>
          <text x="-10" y="256" fill="#38bdf8" fontSize="9" fontFamily="monospace">
            T_sea = {simulation ? formatFixed(simulation.config.t_sea_k - 273.15, 1) : "—"} °C
          </text>

          {/* Tilted Oceanographic MED Buoy Hull Assembly pivoted around waterline (180, 226) by TRUE hullPitchDeg */}
          <g transform={`rotate(${hullPitchDeg.toFixed(2)}, ${pivotX}, ${pivotY})`}>
            {/* 1. Starboard Marine Navigation & Metocean Sensor Mast */}
            <g>
              <line x1="262" y1="182" x2="262" y2="114" stroke="#94a3b8" strokeWidth="2" />
              <line x1="262" y1="166" x2="274" y2="182" stroke="#64748b" strokeWidth="1.3" />
              <line x1="251" y1="126" x2="273" y2="126" stroke="#cbd5e1" strokeWidth="1.3" />
              <circle cx="250" cy="126" r="2.2" fill="#94a3b8" />
              <circle cx="274" cy="126" r="2.2" fill="#94a3b8" />
              <circle cx="262" cy="112" r="4.5" fill="#f59e0b" fillOpacity="0.28" />
              <circle
                cx="262"
                cy="112"
                r="2.4"
                fill="#fbbf24"
                stroke="#fef08a"
                strokeWidth="0.8"
              />
            </g>

            {/* 2. Upward-Flaring Trapezoidal CPC Funnel + Flat Sawtooth Fresnel Aperture Plate */}
            <path
              d={`M 106 130 Q 116 158 ${180 - throatHalfW} 178 L ${180 + throatHalfW} 178 Q 244 158 254 130 Z`}
              fill="url(#cpcMirrorGrad)"
              stroke="#7dd3fc"
              strokeWidth="1.6"
            />
            <line x1="106" y1="130" x2="96" y2="182" stroke="#475569" strokeWidth="1.8" />
            <line x1="254" y1="130" x2="264" y2="182" stroke="#475569" strokeWidth="1.8" />

            {/* Converging internal optical rays funneling into quartz throat */}
            {[-52, 0, 52].map((dxTop, i) => {
              const tx = 180 + dxTop;
              const bx = 180 + (i - 1) * (throatHalfW * 0.45);
              return (
                <line
                  key={dxTop}
                  x1={tx}
                  y1="135"
                  x2={bx.toFixed(1)}
                  y2="177"
                  stroke={palette.rayColor}
                  strokeWidth={i === 1 ? "1.4" : "1.0"}
                  strokeOpacity={palette.rayDashed ? "0.45" : "0.75"}
                  strokeDasharray={palette.rayDashed ? "3 3" : undefined}
                />
              );
            })}

            {/* Inward-grooved sawtooth Fresnel lens prism teeth */}
            <polyline
              points={FRESNEL_TEETH_POINTS}
              fill="none"
              stroke="#bae6fd"
              strokeWidth="1.15"
              strokeOpacity="0.88"
            />

            {/* Flat horizontal aluminum Fresnel aperture bezel plate (centered at y = 128) */}
            <rect
              x="104"
              y="125"
              width="152"
              height="5"
              rx="1"
              fill="#334155"
              stroke="#94a3b8"
              strokeWidth="1.2"
            />

            {/* 3. Wide Angular Chined NOAA-Style Floatation Hull (y = 182 .. 240) */}
            <polygon
              points="82,182 278,182 284,202 238,240 122,240 76,202"
              fill="url(#hullSponsonGrad)"
              stroke="#64748b"
              strokeWidth="1.6"
            />
            <g stroke="#475569" strokeWidth="1.1" strokeOpacity="0.85">
              <line x1="82" y1="202" x2="122" y2="184" />
              <line x1="82" y1="202" x2="122" y2="238" />
              <line x1="76" y1="202" x2="122" y2="202" />
              <line x1="278" y1="202" x2="238" y2="184" />
              <line x1="278" y1="202" x2="238" y2="238" />
              <line x1="284" y1="202" x2="238" y2="202" />
            </g>
            {/* Flush port seawater intake screen louvers below waterline */}
            <g stroke="#38bdf8" strokeWidth="1.2" strokeOpacity="0.8">
              <line x1="103" y1="224" x2="113" y2="232" />
              <line x1="106" y1="221" x2="116" y2="229" />
              <line x1="109" y1="218" x2="119" y2="226" />
            </g>

            {/* Flush Quartz Receiver Window seated directly in deck bulkhead */}
            <rect
              x={180 - throatHalfW}
              y="177"
              width={throatHalfW * 2}
              height="6"
              rx="1"
              fill="#e0f2fe"
              fillOpacity="0.85"
              stroke="#38bdf8"
              strokeWidth="1.1"
            />

            {/* 4. Central Double-Walled MED Cascade Pressure Casing */}
            <rect
              x="122"
              y="184"
              width="116"
              height="204"
              rx="2"
              fill="#0b1325"
              stroke="#64748b"
              strokeWidth="1.8"
            />
            <rect
              x="122"
              y="186"
              width="7"
              height="200"
              fill="#1e293b"
              stroke="#475569"
              strokeWidth="0.9"
            />
            <rect
              x="231"
              y="186"
              width="7"
              height="200"
              fill="#1e293b"
              stroke="#475569"
              strokeWidth="0.9"
            />

            {/* Dynamically Rendered 1..N Stacked Opaque MED Stages */}
            {stages.map((st, idx) => {
              const y = stackTop + idx * (stageH + gap);
              const fill = tempToStageFill(st.t_c_peak);
              const isLimiting = kpis?.limiting_stage_index === st.stage_index;
              const isCritical = st.stage_scaling_status === "CRITICAL_GYPSUM_SCALE";
              const isWarning = st.stage_scaling_status === "WARNING";
              const strokeColor = isCritical
                ? "#fda4af"
                : isWarning
                  ? "#fcd34d"
                  : isLimiting
                    ? "#e2e8f0"
                    : "rgba(15,23,42,0.85)";
              const showText = stageH >= 13;

              return (
                <g key={st.stage_index}>
                  <rect
                    x="132"
                    y={y}
                    width="96"
                    height={stageH}
                    rx="1.5"
                    fill={fill}
                    fillOpacity="0.92"
                    stroke={strokeColor}
                    strokeWidth={isCritical || isWarning ? 1.8 : 0.9}
                  />
                  {idx === 0 && stageH >= 14 && (
                    <g fill="#020617" fillOpacity="0.45">
                      {[146, 158, 170, 182, 194, 206, 216].map((cx) => (
                        <circle key={cx} cx={cx} cy={y + 3.2} r="1.1" />
                      ))}
                    </g>
                  )}
                  {showText && (
                    <text
                      x="180"
                      y={y + stageH / 2 + 3.2}
                      textAnchor="middle"
                      fill="#020617"
                      fontSize={nStages > 8 ? "8.5" : "9.5"}
                      fontWeight="700"
                      fontFamily="monospace"
                    >
                      S{st.stage_index}: {st.t_c_peak.toFixed(1)}°C
                      {st.stage_index === 1 ? " (Vol)" : ""}
                    </text>
                  )}
                  {(isCritical || isWarning || st.alkaline_scale_advisory) && (
                    <circle
                      cx="234.5"
                      cy={y + stageH / 2}
                      r="3.2"
                      fill={isCritical ? "#f43f5e" : "#f59e0b"}
                      stroke="#020617"
                      strokeWidth="0.9"
                    />
                  )}
                </g>
              );
            })}

            {/* 5. Submerged Tapered Finned Hull Condenser Sump */}
            {[392, 399, 406, 413, 420, 427].map((fy, i) => {
              const wallInset = ((fy - 388) / 44) * 24;
              const outerTipInset = i * 2.2;
              const portOuterX = 96 + outerTipInset;
              const portInnerX = 122 + wallInset + 2;
              const stbdInnerX = 238 - wallInset - 2;
              const stbdOuterX = 264 - outerTipInset;
              return (
                <g key={fy}>
                  <rect
                    x={portOuterX.toFixed(1)}
                    y={fy}
                    width={(portInnerX - portOuterX).toFixed(1)}
                    height="2.8"
                    rx="0.5"
                    fill="#0284c7"
                    stroke="#38bdf8"
                    strokeWidth="0.7"
                  />
                  <rect
                    x={stbdInnerX.toFixed(1)}
                    y={fy}
                    width={(stbdOuterX - stbdInnerX).toFixed(1)}
                    height="2.8"
                    rx="0.5"
                    fill="#0284c7"
                    stroke="#38bdf8"
                    strokeWidth="0.7"
                  />
                </g>
              );
            })}

            <polygon
              points="122,388 238,388 214,432 146,432"
              fill="#17253d"
              stroke="#64748b"
              strokeWidth="1.6"
            />
            <text
              x="180"
              y="413"
              textAnchor="middle"
              fill="#cbd5e1"
              fontSize="8.5"
              fontWeight="600"
              fontFamily="monospace"
            >
              Hull Condenser
            </text>

            {/* 6. Open Diagonal Steel Truss Frame & Thin Sharp-Edged Heave Plate */}
            <g stroke="#64748b" strokeWidth="1.8" strokeLinecap="square">
              <line x1="148" y1="432" x2="108" y2="456" />
              <line x1="212" y1="432" x2="252" y2="456" />
              <line x1="180" y1="432" x2="180" y2="456" />
            </g>
            <g stroke="#475569" strokeWidth="1.2">
              <line x1="148" y1="432" x2="180" y2="456" />
              <line x1="212" y1="432" x2="180" y2="456" />
            </g>
            <rect
              x="98"
              y="456"
              width="164"
              height="5"
              rx="1"
              fill="#334155"
              stroke="#94a3b8"
              strokeWidth="1.1"
            />

            {/* Mooring Padeye Shackle & Catenary Mooring Line */}
            <circle
              cx="180"
              cy="464.5"
              r="3.2"
              fill="none"
              stroke="#94a3b8"
              strokeWidth="1.4"
            />
            <path
              d="M 180 468 Q 181 479 185 490"
              fill="none"
              stroke="#64748b"
              strokeWidth="1.4"
              strokeDasharray="3 3"
            />
            <text x="191" y="484" fill="#64748b" fontSize="8" fontFamily="monospace">
              Mooring
            </text>
          </g>

          {/* True-Angle Circular-Sector Acceptance Cone anchored at world focal vertex (apX, apY) */}
          <g transform={`translate(${apX.toFixed(2)}, ${apY.toFixed(2)}) rotate(${opticalAxisDeg.toFixed(2)})`}>
            <path
              d={coneSectorPath}
              fill={palette.fillId}
              stroke={palette.stroke}
              strokeWidth="1.35"
              strokeDasharray="4 3"
            />
            <line
              x1="0"
              y1="0"
              x2="0"
              y2={-coneLen}
              stroke={palette.axis}
              strokeWidth="1.15"
              strokeOpacity="0.88"
            />
          </g>

          {/* True-Angle Collimated Incoming Solar Beam & Sun Orb at +sunZenithDeg terminating at (apX, apY) */}
          {[-22, 22].map((off) => (
            <line
              key={off}
              x1={(sunX + sunPerpX * off).toFixed(2)}
              y1={(sunY + sunPerpY * off).toFixed(2)}
              x2={(apX + sunPerpX * off).toFixed(2)}
              y2={(apY + sunPerpY * off).toFixed(2)}
              stroke="#fbbf24"
              strokeWidth="1.1"
              strokeOpacity="0.30"
              strokeDasharray="5 4"
            />
          ))}
          <line
            x1={sunX.toFixed(2)}
            y1={sunY.toFixed(2)}
            x2={apX.toFixed(2)}
            y2={apY.toFixed(2)}
            stroke="#fbbf24"
            strokeWidth="2.1"
            strokeOpacity="0.95"
          />
          <circle
            cx={sunX.toFixed(2)}
            cy={sunY.toFixed(2)}
            r="6.5"
            fill="#fbbf24"
            stroke="#fef08a"
            strokeWidth="1.3"
          />
          <text
            x={(flipSunLabel ? sunX - 10 : sunX + 10).toFixed(1)}
            y={Math.max(14, sunY + 3).toFixed(1)}
            textAnchor={flipSunLabel ? "end" : "start"}
            fill="#fde68a"
            fontSize="9"
            fontFamily="monospace"
          >
            Sun {sunZenithDeg.toFixed(1)}°
          </text>

          {/* Exact Focal Target Dot at world aperture center (apX, apY) */}
          <circle
            cx={apX.toFixed(2)}
            cy={apY.toFixed(2)}
            r="2.8"
            fill={palette.dot}
            stroke="#020617"
            strokeWidth="1"
          />
        </svg>
      </div>

      {/* True-Angle Orientation Caption */}
      <p className="shrink-0 mb-2 text-center font-mono-num text-[10px] text-slate-400">
        True angles shown at {optics?.reference_label ?? "Solar Noon"}:{" "}
        {trackingMode === 0 ? (
          <>
            Tracked axis (θ<sub>sun</sub> + Θ<sub>max</sub>)
          </>
        ) : (
          <>
            Fixed upright axis (0° + Θ<sub>max</sub>)
          </>
        )}
      </p>

      {/* Bottom Non-Overlapping Hull Condenser Stat Chips */}
      <div className="shrink-0 mb-2 grid grid-cols-2 gap-1.5 font-mono-num text-[11px]">
        <div className="rounded-md border border-sky-500/35 bg-sky-950/30 px-2.5 py-1.5 flex items-center justify-between gap-2">
          <span className="text-[10px] text-sky-300">U_hull,eff</span>
          <strong className="text-slate-100">
            {optics ? `${Math.round(optics.u_hull_eff_w_m2_k)}` : "—"} W/(m²·K)
          </strong>
        </div>
        <div className="rounded-md border border-sky-500/35 bg-sky-950/30 px-2.5 py-1.5 flex items-center justify-between gap-2">
          <span className="text-[10px] text-sky-300">Q̇_hull peak</span>
          <strong className="text-sky-200">
            {waterfall && waterfall.q_hull_peak_w !== null
              ? `${Math.round(waterfall.q_hull_peak_w)} W`
              : "—"}
          </strong>
        </div>
      </div>

      {/* Bottom Legend & Quick Diagnostics */}
      <div className="shrink-0 space-y-2 border-t border-slate-800/80 pt-2 text-[11px]">
        <div className="flex items-center justify-between gap-2 text-slate-400">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-16 rounded-full bg-gradient-to-r from-[#0e7490] via-[#f59e0b] to-[#e11d48]" />
            <span className="font-mono-num text-[10px]">20°C → 115°C</span>
          </span>
          <span className="font-mono-num text-[10px] text-slate-300">
            Limiting: Stage {kpis?.limiting_stage_index ?? "—"}
          </span>
        </div>

        <div className="flex min-w-0 items-center justify-between gap-2">
          <span className="flex min-w-0 flex-1 items-center gap-1 text-[10px] text-slate-400">
            <Waves className="h-3 w-3 shrink-0 text-sky-400" aria-hidden="true" />
            <span
              className="truncate"
              title={
                optics?.active_rom_summary
                  ? optics.active_rom_summary.description
                  : "Analytical damped harmonic pitch RAO"
              }
            >
              {optics?.active_rom_summary
                ? `ROM: ${optics.active_rom_summary.description}`
                : "Analytical damped harmonic pitch RAO"}
            </span>
          </span>
          {m4RaoReferenceOnly && (
            <span
              className="inline-flex shrink-0 items-center rounded-full border border-sky-500/45 bg-sky-950/60 px-1.5 py-0.5 font-mono-num text-[9.5px] font-semibold text-sky-200"
              title={
                m4RaoReferenceReason ||
                "DD-09: M4 pitch RAO is a reference envelope only for modified packaging/loading"
              }
            >
              DD-09 Ref
            </span>
          )}
          {kpis?.scaling_status === "CRITICAL_GYPSUM_SCALE" && (
            <span className="inline-flex shrink-0 items-center gap-1 text-[10px] font-semibold text-rose-300">
              <ShieldAlert className="h-3 w-3 shrink-0" aria-hidden="true" />
              Stage {kpis.limiting_stage_index} gypsum breach
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={onOpenExplainer}
          className="w-full flex items-center justify-center gap-1.5 rounded-md border border-violet-500/35 bg-violet-950/35 px-2.5 py-1.5 text-[11px] font-medium text-violet-200 hover:bg-violet-950/65 hover:border-violet-400/60"
        >
          <Compass className="h-3.5 w-3.5 text-violet-300" aria-hidden="true" />
          <span>Interactive Explainer: When can a fixed mount catch more sunlight?</span>
        </button>
      </div>
    </section>
  );
}
