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

export function BuoySchematic({ simulation, onOpenExplainer }: BuoySchematicProps) {
  const optics = simulation?.optics_wave;
  const waterfall = simulation?.stage_waterfall;
  const kpis = simulation?.kpis;
  const stages = waterfall?.stages ?? [];

  const thetaMaxDeg = optics?.theta_max_deg ?? 0;
  const thetaAcceptDeg = optics?.theta_accept_deg ?? 11.54;
  const focalSpill = optics?.focal_spill_warning ?? false;
  const visualTiltDeg = Math.min(36, thetaMaxDeg);

  // Exact world coordinates of the rotated dome focal vertex (180, 146) pivoted around waterline (180, 226)
  const pivotX = 180;
  const pivotY = 226;
  const domeFocalLocalY = 146;
  const tiltRad = (visualTiltDeg * Math.PI) / 180;
  const apX = pivotX + (pivotY - domeFocalLocalY) * Math.sin(tiltRad);
  const apY = pivotY - (pivotY - domeFocalLocalY) * Math.cos(tiltRad);

  // Acceptance cone geometry anchored at concentrator dome focal vertex (180, 146) inside rotated group
  const coneLen = 114;
  const acceptRad = (Math.min(58, thetaAcceptDeg) * Math.PI) / 180;
  const coneDx = Math.sin(acceptRad) * coneLen;
  const coneDy = Math.cos(acceptRad) * coneLen;

  // Stack N stages cleanly inside the spar column (y = 204 .. 388, height = 184 px)
  const stackTop = 204;
  const stackHeight = 184;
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

      {/* Top Non-Overlapping Optical Telemetry Chips (replaces cramped SVG overlay box) */}
      <div className="mt-2 grid grid-cols-3 gap-1.5 font-mono-num text-[11px]">
        <div
          className={`rounded-md border px-2 py-1 ${
            focalSpill
              ? "border-rose-500/60 bg-rose-950/35"
              : "border-slate-800 bg-slate-950/75"
          }`}
        >
          <div className="text-[9.5px] text-slate-400">Pitch Θₘₐₓ</div>
          <div className={`font-semibold ${focalSpill ? "text-rose-200" : "text-slate-100"}`}>
            ±{formatFixed(thetaMaxDeg, 1)}°
          </div>
        </div>
        <div className="rounded-md border border-slate-800 bg-slate-950/75 px-2 py-1">
          <div className="text-[9.5px] text-slate-400">Accept ±θₐ</div>
          <div className="font-semibold text-cyan-200">±{formatFixed(thetaAcceptDeg, 1)}°</div>
        </div>
        <div className="rounded-md border border-slate-800 bg-slate-950/75 px-2 py-1">
          <div className="text-[9.5px] text-slate-400">Noon η̄_cap</div>
          <div className="font-semibold text-amber-200">
            {optics ? `${(optics.wave_averaged_capture_noon * 100).toFixed(1)}%` : "—"}
          </div>
        </div>
      </div>

      {/* Live SVG Cross-Section */}
      <div className="relative flex-1 flex items-center justify-center min-h-[370px] py-1.5">
        <svg
          role="img"
          aria-label={`Spar-buoy schematic at peak production ${peakTimeLabel}. Pitch amplitude ${formatFixed(thetaMaxDeg, 1)} degrees versus optical acceptance cone plus or minus ${formatFixed(thetaAcceptDeg, 1)} degrees across ${nStages} MED stages.`}
          viewBox="0 0 360 482"
          className="w-full max-w-[368px] h-auto max-h-[500px] select-none rounded-lg overflow-hidden"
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
            <linearGradient id="domeGlass" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor="#bae6fd" stopOpacity="0.35" />
              <stop offset="100%" stopColor="#0284c7" stopOpacity="0.14" />
            </linearGradient>
          </defs>

          {/* Sky & Sea background */}
          <rect x="0" y="0" width="360" height={pivotY} fill="url(#skyGrad)" />
          <path
            d="M 0 226 Q 45 218 90 226 T 180 226 T 270 226 T 360 226 L 360 482 L 0 482 Z"
            fill="url(#seaGrad)"
          />
          <path
            d="M 0 226 Q 45 218 90 226 T 180 226 T 270 226 T 360 226"
            fill="none"
            stroke="#38bdf8"
            strokeWidth="2"
            strokeOpacity="0.65"
          />

          {/* Vertical Zenith 0° Reference Axis anchored directly at rotated focal vertex (apX, apY) */}
          <line
            x1={apX.toFixed(2)}
            y1="16"
            x2={apX.toFixed(2)}
            y2={apY.toFixed(2)}
            stroke="#64748b"
            strokeWidth="1"
            strokeDasharray="4 4"
            strokeOpacity="0.65"
          />
          <text
            x={(flipZenithLabel ? apX - 6 : apX + 6).toFixed(1)}
            y="24"
            textAnchor={flipZenithLabel ? "end" : "start"}
            fill="#94a3b8"
            fontSize="9.5"
            fontFamily="monospace"
          >
            Zenith 0°
          </text>

          {/* Waterline Tag */}
          <text x="10" y="216" fill="#7dd3fc" fontSize="9.5" fontFamily="monospace">
            Waterline (Hₛ={formatFixed(simulation?.config.hs_m, 1)} m)
          </text>
          <text x="10" y="241" fill="#38bdf8" fontSize="9.5" fontFamily="monospace">
            T_sea = {simulation ? formatFixed(simulation.config.t_sea_k - 273.15, 1) : "—"} °C
          </text>

          {/* Tilted Spar Buoy Assembly pivoted around waterline center (180, 226) */}
          <g transform={`rotate(${visualTiltDeg.toFixed(2)}, ${pivotX}, ${pivotY})`}>
            {/* Acceptance Cone ±θ_accept anchored at local focal vertex (180, 146) */}
            <polygon
              points={`${pivotX},${domeFocalLocalY} ${(pivotX - coneDx).toFixed(1)},${(domeFocalLocalY - coneDy).toFixed(1)} ${(pivotX + coneDx).toFixed(1)},${(domeFocalLocalY - coneDy).toFixed(1)}`}
              fill={focalSpill ? "url(#coneGradSpill)" : "url(#coneGradOk)"}
              stroke={focalSpill ? "#fb7185" : "#22d3ee"}
              strokeWidth="1.35"
              strokeDasharray="4 3"
            />
            {/* Optical axis centerline */}
            <line
              x1={pivotX}
              y1={domeFocalLocalY}
              x2={pivotX}
              y2={domeFocalLocalY - coneLen}
              stroke={focalSpill ? "#fda4af" : "#67e8f9"}
              strokeWidth="1.15"
              strokeOpacity="0.85"
            />

            {/* Faceted Concentrator Dome (Fresnel / CPC) */}
            <path
              d="M 122 174 Q 130 124 180 120 Q 230 124 238 174 Z"
              fill="url(#domeGlass)"
              stroke="#7dd3fc"
              strokeWidth="1.8"
            />
            <path
              d="M 136 168 Q 146 136 180 132 Q 214 136 224 168"
              fill="none"
              stroke="#bae6fd"
              strokeWidth="0.9"
              strokeOpacity="0.55"
            />

            {/* Quartz Receiver Window */}
            <rect
              x="148"
              y="174"
              width="64"
              height="8"
              rx="2"
              fill="#e0f2fe"
              fillOpacity="0.75"
              stroke="#38bdf8"
              strokeWidth="1"
            />

            {/* Buoyancy Collar / Floatation Ring */}
            <rect
              x="114"
              y="184"
              width="132"
              height="20"
              rx="6"
              fill="#1e293b"
              stroke="#475569"
              strokeWidth="1.5"
            />

            {/* Outer Insulated Spar Column Housing */}
            <rect
              x="130"
              y="198"
              width="100"
              height="218"
              rx="8"
              fill="#0f172a"
              stroke="#64748b"
              strokeWidth="1.8"
            />

            {/* Dynamically Rendered 1..N Stacked MED Stages */}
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
                    : "rgba(15,23,42,0.75)";
              const showText = stageH >= 13;

              return (
                <g key={st.stage_index}>
                  <rect
                    x="136"
                    y={y}
                    width="88"
                    height={stageH}
                    rx="3"
                    fill={fill}
                    fillOpacity="0.92"
                    stroke={strokeColor}
                    strokeWidth={isCritical || isWarning ? 1.8 : 0.9}
                  />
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
                      cx="228"
                      cy={y + stageH / 2}
                      r="3.5"
                      fill={isCritical ? "#f43f5e" : "#f59e0b"}
                      stroke="#020617"
                      strokeWidth="1"
                    />
                  )}
                </g>
              );
            })}

            {/* Submerged Wave-Assisted Cooling Fins */}
            {[398, 410, 422, 434].map((fy) => (
              <g key={fy}>
                <polygon
                  points={`130,${fy} 104,${fy + 4} 130,${fy + 8}`}
                  fill="#0284c7"
                  fillOpacity="0.7"
                  stroke="#38bdf8"
                  strokeWidth="0.9"
                />
                <polygon
                  points={`230,${fy} 256,${fy + 4} 230,${fy + 8}`}
                  fill="#0284c7"
                  fillOpacity="0.7"
                  stroke="#38bdf8"
                  strokeWidth="0.9"
                />
              </g>
            ))}

            {/* Ballast Heave Plate */}
            <rect
              x="148"
              y="416"
              width="64"
              height="32"
              rx="6"
              fill="#1e293b"
              stroke="#475569"
              strokeWidth="1.5"
            />
            <rect
              x="116"
              y="448"
              width="128"
              height="9"
              rx="4"
              fill="#334155"
              stroke="#64748b"
              strokeWidth="1.2"
            />
            <text
              x="180"
              y="436"
              textAnchor="middle"
              fill="#cbd5e1"
              fontSize="8.5"
              fontFamily="monospace"
            >
              Hull Condenser
            </text>

            {/* Focal Target Dot at exact local vertex (180, 146) */}
            <circle
              cx={pivotX}
              cy={domeFocalLocalY}
              r="2.8"
              fill={focalSpill ? "#fda4af" : "#67e8f9"}
              stroke="#020617"
              strokeWidth="1"
            />
          </g>

          {/* Collimated Incoming Solar Beam Rays terminating at exact rotated focal vertex (apX, apY) */}
          {[-24, 24].map((dxRay) => (
            <line
              key={dxRay}
              x1={(apX + dxRay).toFixed(2)}
              y1="26"
              x2={(apX + dxRay).toFixed(2)}
              y2={(apY - 12).toFixed(2)}
              stroke="#fbbf24"
              strokeWidth="1.15"
              strokeOpacity="0.38"
              strokeDasharray="5 4"
            />
          ))}
          <line
            x1={apX.toFixed(2)}
            y1="26"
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

      {/* Bottom Non-Overlapping Hull Condenser Stat Chips (replaces cramped SVG overlay box) */}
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
