import { AlertTriangle, Compass, ShieldAlert, Waves } from "lucide-react";
import type { SimulateResponse } from "../types/api";
import { formatFixed, formatHoursHHMM } from "../utils/format";

interface BuoySchematicProps {
  simulation: SimulateResponse | null;
  onOpenExplainer: () => void;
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

export function BuoySchematic({ simulation, onOpenExplainer }: BuoySchematicProps) {
  const optics = simulation?.optics_wave;
  const waterfall = simulation?.stage_waterfall;
  const kpis = simulation?.kpis;
  const stages = waterfall?.stages ?? [];

  const thetaMaxDeg = optics?.theta_max_deg ?? 0;
  const thetaAcceptDeg = optics?.theta_accept_deg ?? 11.54;
  const focalSpill = optics?.focal_spill_warning ?? false;
  const visualTiltDeg = Math.min(36, thetaMaxDeg);

  // Concentration-coupled CPC throat half-width (wide at 1x, tightly funneled at 15x)
  const concRatio = simulation?.config.concentration_ratio ?? 5.0;
  const throatHalfW = Math.round(22 + 24 / Math.sqrt(Math.max(1, concRatio)));

  // Exact world coordinates of rotated flat Fresnel aperture focal vertex (180, 128)
  // pivoted around waterline center (180, 226) -> 0.00 px optical ray parallax
  const pivotX = 180;
  const pivotY = 226;
  const apertureFocalLocalY = 128;
  const tiltRad = (visualTiltDeg * Math.PI) / 180;
  const apX = pivotX + (pivotY - apertureFocalLocalY) * Math.sin(tiltRad);
  const apY = pivotY - (pivotY - apertureFocalLocalY) * Math.cos(tiltRad);

  // Acceptance cone geometry anchored right at flat top Fresnel aperture (180, 128)
  const coneLen = 104;
  const acceptRad = (Math.min(58, thetaAcceptDeg) * Math.PI) / 180;
  const coneDx = Math.sin(acceptRad) * coneLen;
  const coneDy = Math.cos(acceptRad) * coneLen;

  // Stack N stages cleanly inside the double-walled MED cutaway (y = 194 .. 382, height = 188 px)
  const stackTop = 194;
  const stackHeight = 188;
  const nStages = Math.max(1, stages.length);
  const gap = nStages > 8 ? 2 : 3;
  const stageH = (stackHeight - gap * (nStages - 1)) / nStages;

  const peakTimeLabel = waterfall ? formatHoursHHMM(waterfall.t_peak_hours) : "--:--";
  const flipZenithLabel = apX > 250;

  return (
    <section
      aria-label="Interactive spar-buoy cross-section schematic"
      className="flex flex-col border-r border-slate-800/90 bg-[#080e1c] p-3.5"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-slate-800/80">
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Interactive Spar-Buoy Cross-Section
          </h2>
          <p className="font-mono-num text-[11px] text-cyan-300/90 mt-0.5">
            Peak-Production Snapshot (t = {peakTimeLabel})
          </p>
        </div>

        <div className="flex items-center gap-1.5">
          {focalSpill ? (
            <button
              type="button"
              onClick={onOpenExplainer}
              className="inline-flex items-center gap-1 rounded-full border border-rose-500/70 bg-rose-950/80 px-2.5 py-1 text-[11px] font-semibold text-rose-100 hover:bg-rose-900/80"
              title="Wave pitch amplitude Θ_max exceeds concentrator acceptance half-angle θ_accept — click to explore wave-pitch dynamics"
            >
              <AlertTriangle className="h-3.5 w-3.5 text-rose-300" aria-hidden="true" />
              <span>FOCAL BEAM SPILL</span>
              <span className="text-rose-200/90 underline ml-1">Explore Why →</span>
            </button>
          ) : (
            <span className="rounded-full border border-emerald-500/40 bg-emerald-950/50 px-2.5 py-0.5 text-[11px] font-medium text-emerald-200">
              Optical Lock (Θₘₐₓ ≤ θₐ)
            </span>
          )}
        </div>
      </div>

      {/* Top Non-Overlapping Optical Telemetry Chips */}
      <div className="mt-2 grid grid-cols-3 gap-1.5 font-mono-num text-[11px]">
        <div
          className={`rounded-md border px-1.5 py-1 ${
            focalSpill
              ? "border-rose-500/60 bg-rose-950/35"
              : "border-slate-800 bg-slate-950/75"
          }`}
        >
          <div className="text-[10px] text-slate-400 whitespace-nowrap">Pitch Θₘₐₓ</div>
          <div className={`font-semibold ${focalSpill ? "text-rose-200" : "text-slate-100"}`}>
            ±{formatFixed(thetaMaxDeg, 1)}°
          </div>
        </div>
        <div className="rounded-md border border-slate-800 bg-slate-950/75 px-1.5 py-1">
          <div className="text-[10px] text-slate-400 whitespace-nowrap">Cone ±θₐ</div>
          <div className="font-semibold text-cyan-200">±{formatFixed(thetaAcceptDeg, 1)}°</div>
        </div>
        <div className="rounded-md border border-slate-800 bg-slate-950/75 px-1.5 py-1">
          <div className="text-[10px] text-slate-400 whitespace-nowrap">Noon η̄_cap</div>
          <div className="font-semibold text-amber-200">
            {optics ? `${(optics.wave_averaged_capture_noon * 100).toFixed(1)}%` : "—"}
          </div>
        </div>
      </div>

      {/* Live Engineering Cross-Section SVG */}
      <div className="relative flex-1 flex items-center justify-center min-h-[370px] py-1.5">
        <svg
          role="img"
          aria-label={`Oceanographic MED buoy cross-section at peak production ${peakTimeLabel}. Pitch amplitude ${formatFixed(thetaMaxDeg, 1)} degrees versus optical acceptance cone plus or minus ${formatFixed(thetaAcceptDeg, 1)} degrees across ${nStages} MED stages.`}
          viewBox="0 0 360 492"
          className="w-full max-w-[368px] h-auto max-h-[505px] select-none rounded-lg overflow-hidden"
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
            <linearGradient id="coneGradSpill" x1="0" y1="0" x2="0" y2="1">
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

          {/* Sky & Sea background */}
          <rect x="0" y="0" width="360" height={pivotY} fill="url(#skyGrad)" />
          <path
            d="M 0 226 Q 45 218 90 226 T 180 226 T 270 226 T 360 226 L 360 492 L 0 492 Z"
            fill="url(#seaGrad)"
          />
          <path
            d="M 0 226 Q 45 218 90 226 T 180 226 T 270 226 T 360 226"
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

          {/* Waterline & Sea State Labels (clear of chined floatation hull) */}
          <text x="8" y="218" fill="#7dd3fc" fontSize="9" fontFamily="monospace">
            Waterline
          </text>
          <text x="8" y="242" fill="#38bdf8" fontSize="9" fontFamily="monospace">
            Hₛ = {formatFixed(simulation?.config.hs_m, 1)} m
          </text>
          <text x="8" y="256" fill="#38bdf8" fontSize="9" fontFamily="monospace">
            T_sea = {simulation ? formatFixed(simulation.config.t_sea_k - 273.15, 1) : "—"} °C
          </text>

          {/* Tilted Oceanographic MED Buoy Assembly pivoted around waterline (180, 226) */}
          <g transform={`rotate(${visualTiltDeg.toFixed(2)}, ${pivotX}, ${pivotY})`}>
            {/* 1. Optical Acceptance Cone ±θ_accept anchored at flat Fresnel aperture (180, 128) */}
            <polygon
              points={`${pivotX},${apertureFocalLocalY} ${(pivotX - coneDx).toFixed(1)},${(apertureFocalLocalY - coneDy).toFixed(1)} ${(pivotX + coneDx).toFixed(1)},${(apertureFocalLocalY - coneDy).toFixed(1)}`}
              fill={focalSpill ? "url(#coneGradSpill)" : "url(#coneGradOk)"}
              stroke={focalSpill ? "#fb7185" : "#22d3ee"}
              strokeWidth="1.35"
              strokeDasharray="4 3"
            />
            <line
              x1={pivotX}
              y1={apertureFocalLocalY}
              x2={pivotX}
              y2={apertureFocalLocalY - coneLen}
              stroke={focalSpill ? "#fda4af" : "#67e8f9"}
              strokeWidth="1.15"
              strokeOpacity="0.85"
            />

            {/* 2. Starboard Marine Navigation & Metocean Sensor Mast */}
            <g>
              <line
                x1="262"
                y1="182"
                x2="262"
                y2="114"
                stroke="#94a3b8"
                strokeWidth="2"
              />
              {/* Diagonal deck stanchion brace */}
              <line
                x1="262"
                y1="166"
                x2="274"
                y2="182"
                stroke="#64748b"
                strokeWidth="1.3"
              />
              {/* Anemometer crossbar & cups */}
              <line
                x1="251"
                y1="126"
                x2="273"
                y2="126"
                stroke="#cbd5e1"
                strokeWidth="1.3"
              />
              <circle cx="250" cy="126" r="2.2" fill="#94a3b8" />
              <circle cx="274" cy="126" r="2.2" fill="#94a3b8" />
              {/* Marine amber navigation beacon LED */}
              <circle
                cx="262"
                cy="112"
                r="4.5"
                fill="#f59e0b"
                fillOpacity="0.28"
              />
              <circle
                cx="262"
                cy="112"
                r="2.4"
                fill="#fbbf24"
                stroke="#fef08a"
                strokeWidth="0.8"
              />
            </g>

            {/* 3. Upward-Flaring Trapezoidal CPC Funnel + Flat Sawtooth Fresnel Aperture Plate */}
            {/* Reflective CPC parabolic/trapezoidal mirror cavity flush onto deck bulkhead */}
            <path
              d={`M 106 130 Q 116 158 ${180 - throatHalfW} 178 L ${180 + throatHalfW} 178 Q 244 158 254 130 Z`}
              fill="url(#cpcMirrorGrad)"
              stroke="#7dd3fc"
              strokeWidth="1.6"
            />
            {/* Structural outer funnel side struts connecting wide Fresnel bezel to chined deck */}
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
                  stroke={focalSpill ? "#fb7185" : "#fbbf24"}
                  strokeWidth={i === 1 ? "1.4" : "1.0"}
                  strokeOpacity={focalSpill ? "0.45" : "0.75"}
                  strokeDasharray={focalSpill ? "3 3" : undefined}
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

            {/* 4. Wide Angular Chined NOAA-Style Floatation Hull (y = 182 .. 240) */}
            <polygon
              points="82,182 278,182 284,202 238,240 122,240 76,202"
              fill="url(#hullSponsonGrad)"
              stroke="#64748b"
              strokeWidth="1.6"
            />
            {/* Internal diagonal structural gusset ribs in port & starboard sponsons */}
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

            {/* Flush Quartz Receiver Window seated directly in deck bulkhead (zero gap) */}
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

            {/* 5. Central Double-Walled MED Cascade Pressure Casing (sharp industrial corners) */}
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
            {/* Port & Starboard vacuum-jacket / distillate manifold side rails */}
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
                  {/* Stage-1 volumetric carbon-seed stipples under the quartz window */}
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

            {/* 6. Submerged Tapered Finned Hull Condenser Sump (y = 388 .. 432) */}
            {/* Sharp horizontal machined condenser plate fins bonded flush to tapered sump wall */}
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

            {/* Tapered trapezoidal hull condenser sump */}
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

            {/* 7. Open Diagonal Steel Truss Frame & Thin Sharp-Edged Heave Plate */}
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
            <text
              x="191"
              y="484"
              fill="#64748b"
              fontSize="8"
              fontFamily="monospace"
            >
              Mooring
            </text>

            {/* Exact Focal Target Dot at Flat Fresnel Aperture Center (180, 128) */}
            <circle
              cx={pivotX}
              cy={apertureFocalLocalY}
              r="2.8"
              fill={focalSpill ? "#fda4af" : "#67e8f9"}
              stroke="#020617"
              strokeWidth="1"
            />
          </g>

          {/* Collimated Incoming Solar Beam Rays terminating at exact rotated focal vertex (apX, apY) */}
          {[-26, 26].map((dxRay) => (
            <line
              key={dxRay}
              x1={(apX + dxRay).toFixed(2)}
              y1="22"
              x2={(apX + dxRay).toFixed(2)}
              y2={(apY - 10).toFixed(2)}
              stroke="#fbbf24"
              strokeWidth="1.15"
              strokeOpacity="0.36"
              strokeDasharray="5 4"
            />
          ))}
          <line
            x1={apX.toFixed(2)}
            y1="22"
            x2={apX.toFixed(2)}
            y2={apY.toFixed(2)}
            stroke="#fbbf24"
            strokeWidth="2.1"
            strokeOpacity="0.95"
          />
          <polygon
            points={`${apX.toFixed(2)},${(apY - 3).toFixed(2)} ${(apX - 3.8).toFixed(2)},${(apY - 11).toFixed(2)} ${(apX + 3.8).toFixed(2)},${(apY - 11).toFixed(2)}`}
            fill="#fbbf24"
            fillOpacity="0.95"
          />
        </svg>
      </div>

      {/* Bottom Non-Overlapping Hull Condenser Stat Chips */}
      <div className="mb-2 grid grid-cols-2 gap-1.5 font-mono-num text-[11px]">
        <div className="rounded-md border border-sky-500/35 bg-sky-950/30 px-2.5 py-1.5 flex items-center justify-between gap-2">
          <span className="text-[10px] text-sky-300">U_hull,eff</span>
          <strong className="text-slate-100">
            {optics ? `${Math.round(optics.u_hull_eff_w_m2_k)}` : "—"} W/(m²·K)
          </strong>
        </div>
        <div className="rounded-md border border-sky-500/35 bg-sky-950/30 px-2.5 py-1.5 flex items-center justify-between gap-2">
          <span className="text-[10px] text-sky-300">Q̇_hull peak</span>
          <strong className="text-sky-200">
            {waterfall ? `${Math.round(waterfall.q_hull_peak_w)} W` : "—"}
          </strong>
        </div>
      </div>

      {/* Bottom Legend & Quick Diagnostics */}
      <div className="space-y-2 border-t border-slate-800/80 pt-2 text-[11px]">
        <div className="flex items-center justify-between gap-2 text-slate-400">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-16 rounded-full bg-gradient-to-r from-[#0e7490] via-[#f59e0b] to-[#e11d48]" />
            <span className="font-mono-num text-[10px]">20°C → 115°C</span>
          </span>
          <span className="font-mono-num text-[10px] text-slate-300">
            Limiting: Stage {kpis?.limiting_stage_index ?? "—"}
          </span>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1 text-[10px] text-slate-400">
            <Waves className="h-3 w-3 text-sky-400" aria-hidden="true" />
            {optics?.active_rom_summary
              ? `ROM: ${optics.active_rom_summary.description}`
              : "Analytical damped harmonic pitch RAO"}
          </span>
          {kpis?.scaling_status === "CRITICAL_GYPSUM_SCALE" && (
            <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-rose-300">
              <ShieldAlert className="h-3 w-3" aria-hidden="true" />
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
