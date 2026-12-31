import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Compass, Pause, Play, RotateCcw, Sparkles, X } from "lucide-react";
import {
  DEFAULT_SIGMA_BEAM_RAD,
  EXPLAINER_ACCEPT_MAX_DEG,
  EXPLAINER_ACCEPT_MIN_DEG,
  EXPLAINER_THETA_MAX_MAX_DEG,
  EXPLAINER_THETA_MAX_MIN_DEG,
  EXPLAINER_TP_MAX_S,
  EXPLAINER_TP_MIN_S,
  evaluateWavePitchComparison,
  instantaneousPitchState,
  validateImportedBuoyAngles,
  type ImportedBuoyAngles,
  type TimeInterval,
} from "../utils/explainerMath";
import { SliderField } from "./SliderField";

interface WavePitchExplainerModalProps {
  open: boolean;
  onClose: () => void;
  currentBuoyAngles: ImportedBuoyAngles | null;
}

interface MiniBuoyProps {
  title: string;
  subtitle: string;
  restAngleDeg: number;
  pitchDeg: number;
  sunAngleDeg: number;
  acceptHalfDeg: number;
  aligned: boolean;
  accentHex: string;
}

function ExplainerBuoySvg({
  title,
  subtitle,
  restAngleDeg,
  pitchDeg,
  sunAngleDeg,
  acceptHalfDeg,
  aligned,
  accentHex,
}: MiniBuoyProps) {
  const axisAngleDeg = restAngleDeg + pitchDeg;
  const offAxisErrDeg = Math.abs(axisAngleDeg - sunAngleDeg);

  // Single shared gimbal focal vertex so the cone vertex NEVER translates (0.00 px parallax)
  const focalX = 150;
  const focalY = 158;
  const waterlineY = 168;

  // Exact true-angle circular-sector acceptance cone supporting up to 90° (180° hemisphere at C = 1x)
  const coneLen = 114;
  const halfRad = (Math.max(0.2, Math.min(90, acceptHalfDeg)) * Math.PI) / 180;
  const sx = coneLen * Math.sin(halfRad);
  const sy = coneLen * Math.cos(halfRad);
  const coneSectorPath = `M ${focalX} ${focalY} L ${(focalX - sx).toFixed(2)} ${(focalY - sy).toFixed(2)} A ${coneLen} ${coneLen} 0 0 1 ${(focalX + sx).toFixed(2)} ${(focalY - sy).toFixed(2)} Z`;

  // Stationary Sun orb & principal incident Sun ray terminating at exact focal vertex (focalX, focalY)
  const sunRad = (sunAngleDeg * Math.PI) / 180;
  const sunLen = 128;
  const sunX = focalX + Math.sin(sunRad) * sunLen;
  const sunY = focalY - Math.cos(sunRad) * sunLen;

  // Perpendicular unit vector for subtle parallel collimated side-rays
  const perpX = Math.cos(sunRad);
  const perpY = Math.sin(sunRad);
  const sideOffsets = [-26, 26];

  // Flip Sun label to left of orb when near right edge so Sun 60° never clips
  const flipSunLabel = sunX > 220;

  return (
    <div
      className={`rounded-xl border p-3 transition-colors ${
        aligned
          ? "border-amber-400/70 bg-amber-950/20 shadow-[0_0_24px_rgba(251,191,36,0.12)]"
          : "border-slate-800 bg-slate-950/70"
      }`}
    >
      <div className="flex items-start justify-between gap-2 mb-1.5">
        <div>
          <h3 className="text-xs font-semibold text-slate-100">{title}</h3>
          <p className="text-[11px] text-slate-400">{subtitle}</p>
        </div>
        <span
          className={`rounded-full px-2 py-0.5 font-mono-num text-[10px] font-bold uppercase tracking-wider ${
            aligned
              ? "border border-amber-400/70 bg-amber-500/25 text-amber-200"
              : "border border-slate-700 bg-slate-900 text-slate-400"
          }`}
        >
          {aligned ? "ALIGNED" : "OFF-AXIS"}
        </span>
      </div>

      <svg
        role="img"
        aria-label={`${title}: hull pitch ${pitchDeg.toFixed(1)} degrees, optical axis ${axisAngleDeg.toFixed(1)} degrees, Sun at ${sunAngleDeg.toFixed(1)} degrees, acceptance half-angle ${acceptHalfDeg.toFixed(2)} degrees, off-axis error ${offAxisErrDeg.toFixed(1)} degrees, currently ${aligned ? "aligned" : "off-axis"}`}
        viewBox="0 0 300 220"
        className="w-full h-[205px] select-none rounded-lg overflow-hidden"
      >
        {/* Sky & Water Backdrop */}
        <rect x="0" y="0" width="300" height={waterlineY} fill="#070d1c" />
        <rect
          x="0"
          y={waterlineY}
          width="300"
          height={220 - waterlineY}
          fill="#08243d"
          fillOpacity="0.88"
        />
        <line
          x1="0"
          y1={waterlineY}
          x2="300"
          y2={waterlineY}
          stroke="#38bdf8"
          strokeWidth="1.5"
          strokeOpacity="0.65"
        />

        {/* Vertical Zenith 0° Reference Guide terminating at (focalX, focalY) */}
        <line
          x1={focalX}
          y1="14"
          x2={focalX}
          y2={focalY}
          stroke="#475569"
          strokeWidth="1"
          strokeDasharray="3 4"
        />
        <text
          x={focalX - 10}
          y="22"
          textAnchor="end"
          fill="#64748b"
          fontSize="9"
          fontFamily="monospace"
        >
          0°
        </text>

        {/* Subtle Parallel Collimated Side-Rays in Sky Background */}
        {sideOffsets.map((off) => {
          const sx1 = sunX + perpX * off;
          const sy1 = sunY + perpY * off;
          const sx2 = focalX + perpX * off;
          const sy2 = focalY + perpY * off;
          return (
            <line
              key={off}
              x1={sx1.toFixed(1)}
              y1={sy1.toFixed(1)}
              x2={sx2.toFixed(1)}
              y2={Math.min(waterlineY - 4, sy2).toFixed(1)}
              stroke="#fbbf24"
              strokeWidth="1"
              strokeOpacity="0.18"
              strokeDasharray="4 4"
            />
          );
        })}

        {/* Rocking Oceanographic Chined Buoy Hull pivoted directly around (focalX, focalY) */}
        <g transform={`rotate(${pitchDeg.toFixed(2)}, ${focalX}, ${focalY})`}>
          {/* Starboard mini sensor mast */}
          <line
            x1={focalX + 32}
            y1={focalY + 8}
            x2={focalX + 32}
            y2={focalY - 10}
            stroke="#94a3b8"
            strokeWidth="1.3"
          />
          <circle cx={focalX + 32} cy={focalY - 11.5} r="1.8" fill="#fbbf24" />
          {/* Wide angular chined floatation hull */}
          <polygon
            points={`${focalX - 36},${focalY + 8} ${focalX + 36},${focalY + 8} ${focalX + 40},${focalY + 15} ${focalX + 18},${focalY + 27} ${focalX - 18},${focalY + 27} ${focalX - 40},${focalY + 15}`}
            fill="#273549"
            stroke="#64748b"
            strokeWidth="1.3"
          />
          <line
            x1={focalX - 39}
            y1={focalY + 15}
            x2={focalX + 39}
            y2={focalY + 15}
            stroke="#475569"
            strokeWidth="0.9"
          />
          {/* Sharp-edged central MED casing + miniature condenser fins */}
          <rect
            x={focalX - 16}
            y={focalY + 26}
            width="32"
            height="19"
            rx="1"
            fill="#0f172a"
            stroke="#64748b"
            strokeWidth="1.2"
          />
          {[36, 41].map((dyFin) => (
            <g key={dyFin}>
              <rect x={focalX - 23} y={focalY + dyFin} width="7" height="2" fill="#0284c7" />
              <rect x={focalX + 16} y={focalY + dyFin} width="7" height="2" fill="#0284c7" />
            </g>
          ))}
          {/* Open V-truss struts + thin horizontal heave-damping plate */}
          <g stroke="#64748b" strokeWidth="1.2">
            <line x1={focalX - 11} y1={focalY + 45} x2={focalX - 22} y2={focalY + 53} />
            <line x1={focalX + 11} y1={focalY + 45} x2={focalX + 22} y2={focalY + 53} />
            <line x1={focalX} y1={focalY + 45} x2={focalX} y2={focalY + 53} />
          </g>
          <rect
            x={focalX - 27}
            y={focalY + 53}
            width="54"
            height="3"
            rx="0.5"
            fill="#334155"
            stroke="#94a3b8"
            strokeWidth="0.9"
          />
        </g>

        {/* Flat-Top Fresnel/CPC Funnel, Optical Axis & True-Angle Circular Sector ±Δ° Cone anchored at (focalX, focalY) */}
        <g transform={`rotate(${axisAngleDeg.toFixed(2)}, ${focalX}, ${focalY})`}>
          <path
            d={coneSectorPath}
            fill={aligned ? "#fbbf24" : accentHex}
            fillOpacity={aligned ? "0.34" : "0.14"}
            stroke={aligned ? "#fde047" : accentHex}
            strokeWidth={aligned ? "1.8" : "1.2"}
            strokeDasharray="4 3"
          />
          {/* Optical axis centerline */}
          <line
            x1={focalX}
            y1={focalY}
            x2={focalX}
            y2={focalY - coneLen}
            stroke={aligned ? "#fef08a" : accentHex}
            strokeWidth="1.25"
            strokeOpacity="0.9"
          />
          {/* Upward-flaring trapezoidal CPC funnel tapering down to flush quartz window */}
          <polygon
            points={`${focalX - 20},${focalY} ${focalX + 20},${focalY} ${focalX + 10},${focalY + 10} ${focalX - 10},${focalY + 10}`}
            fill={aligned ? "#fde68a" : "#38bdf8"}
            fillOpacity="0.32"
            stroke={aligned ? "#fbbf24" : accentHex}
            strokeWidth="1.4"
          />
          {/* Flat top Fresnel aperture bezel */}
          <rect
            x={focalX - 21}
            y={focalY - 2}
            width="42"
            height="3.2"
            rx="0.5"
            fill="#334155"
            stroke={aligned ? "#fde047" : accentHex}
            strokeWidth="1"
          />
        </g>

        {/* Principal Incident Sun Ray terminating at the exact cone vertex (focalX, focalY) */}
        <line
          x1={sunX.toFixed(2)}
          y1={sunY.toFixed(2)}
          x2={focalX}
          y2={focalY}
          stroke="#fbbf24"
          strokeWidth={aligned ? "2.4" : "1.5"}
          strokeOpacity={aligned ? "1" : "0.75"}
          strokeDasharray={aligned ? undefined : "5 4"}
        />

        {/* Stationary Sun Orb & Clip-Safe Label */}
        <circle
          cx={sunX.toFixed(2)}
          cy={sunY.toFixed(2)}
          r="8.5"
          fill="#fbbf24"
          fillOpacity={aligned ? "1" : "0.85"}
          stroke="#fef08a"
          strokeWidth="1.5"
        />
        <text
          x={flipSunLabel ? sunX - 13 : sunX + 13}
          y={Math.max(16, sunY + 3)}
          textAnchor={flipSunLabel ? "end" : "start"}
          fill="#fde68a"
          fontSize="9"
          fontFamily="monospace"
        >
          Sun {sunAngleDeg.toFixed(0)}°
        </text>

        {/* Crisp Gimbal Focal Target Dot at exact concurrency point (focalX, focalY) */}
        <circle
          cx={focalX}
          cy={focalY}
          r="2.8"
          fill={aligned ? "#fef08a" : accentHex}
          stroke="#020617"
          strokeWidth="1"
        />
      </svg>

      {/* Clean HTML Monospace Footer Bar */}
      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded-md border border-slate-800/80 bg-slate-900/75 px-2.5 py-1 font-mono-num text-[11px]">
        <span className="text-slate-400">
          Hull Pitch:{" "}
          <strong className="text-slate-200">
            {pitchDeg >= 0 ? "+" : ""}
            {pitchDeg.toFixed(1)}°
          </strong>
        </span>
        <span className="text-slate-400">
          Optical Axis:{" "}
          <strong className="text-cyan-200">
            {axisAngleDeg >= 0 ? "+" : ""}
            {axisAngleDeg.toFixed(1)}°
          </strong>
        </span>
        <span className="text-slate-400">
          Off-Axis Error:{" "}
          <strong className={aligned ? "text-amber-200" : "text-slate-200"}>
            {offAxisErrDeg.toFixed(1)}°
          </strong>
        </span>
      </div>
    </div>
  );
}

function TimelineBar({
  label,
  tpS,
  currentTimeS,
  intervals,
  durationS,
  colorClass,
}: {
  label: string;
  tpS: number;
  currentTimeS: number;
  intervals: TimeInterval[];
  durationS: number;
  colorClass: string;
}) {
  const playheadPct = tpS > 0 ? (currentTimeS / tpS) * 100 : 0;

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-[11px]">
        <span className="font-medium text-slate-200">{label}</span>
        <span className="font-mono-num font-semibold text-slate-100">
          {durationS.toFixed(2)} s / {tpS.toFixed(1)} s{" "}
          <span className="text-slate-400">
            ({tpS > 0 ? ((durationS / tpS) * 100).toFixed(1) : "0.0"}%)
          </span>
        </span>
      </div>
      <div className="relative h-5 w-full overflow-hidden rounded border border-slate-700/80 bg-slate-900/90">
        {intervals.map((iv, idx) => {
          const leftPct = (iv.startS / tpS) * 100;
          const widthPct = ((iv.endS - iv.startS) / tpS) * 100;
          return (
            <div
              key={idx}
              className={`absolute top-0 bottom-0 ${colorClass}`}
              style={{ left: `${leftPct}%`, width: `${Math.max(0.5, widthPct)}%` }}
            />
          );
        })}
        <div
          className="absolute top-0 bottom-0 w-px bg-slate-500/50"
          style={{ left: "25%" }}
          title="Peak +Θ_max turnaround (slowest pitch speed)"
        />
        <div
          className="absolute top-0 bottom-0 w-px bg-slate-500/50"
          style={{ left: "75%" }}
          title="Trough −Θ_max turnaround (slowest pitch speed)"
        />
        <div
          className="absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_6px_#fff]"
          style={{ left: `${playheadPct}%` }}
        />
      </div>
    </div>
  );
}

export function WavePitchExplainerModal({
  open,
  onClose,
  currentBuoyAngles,
}: WavePitchExplainerModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  // Default to the High-Pitch Reversal teaching example (±30°, Tp=14 s, Sun=30°, ±4°)
  const [thetaMaxDeg, setThetaMaxDeg] = useState(30);
  const [sunAngleDeg, setSunAngleDeg] = useState(30);
  const [acceptHalfDeg, setAcceptHalfDeg] = useState(4);
  const [tpS, setTpS] = useState(14);
  const [sigmaBeamRad, setSigmaBeamRad] = useState(DEFAULT_SIGMA_BEAM_RAD);
  const [importError, setImportError] = useState<string | null>(null);

  // Respect prefers-reduced-motion on initial playback state
  const [isPlaying, setIsPlaying] = useState(() => {
    if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
      return !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    }
    return true;
  });
  const [speed, setSpeed] = useState<0.25 | 0.5 | 1>(0.5);
  const [timeS, setTimeS] = useState(0);

  // Open / close native <dialog> via showModal()
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Native close listener + light-dismiss fallback for browsers lacking closedBy
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleClose = () => {
      dialog.returnValue = "";
      onClose();
    };
    dialog.addEventListener("close", handleClose);

    let cleanupFallback: (() => void) | null = null;
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      let pressedOutside = false;
      const isOutside = (e: PointerEvent) => {
        const r = dialog.getBoundingClientRect();
        return (
          e.clientX < r.left ||
          e.clientX > r.right ||
          e.clientY < r.top ||
          e.clientY > r.bottom
        );
      };
      const onDown = (e: PointerEvent) => {
        pressedOutside = isOutside(e);
      };
      const onUp = (e: PointerEvent) => {
        if (pressedOutside && isOutside(e) && dialog.open) {
          dialog.close();
        }
      };
      dialog.addEventListener("pointerdown", onDown);
      dialog.addEventListener("pointerup", onUp);
      cleanupFallback = () => {
        dialog.removeEventListener("pointerdown", onDown);
        dialog.removeEventListener("pointerup", onUp);
      };
    }

    return () => {
      dialog.removeEventListener("close", handleClose);
      cleanupFallback?.();
    };
  }, [onClose]);

  // Animation loop while modal is open & playing
  useEffect(() => {
    if (!open || !isPlaying) return;
    let rafId = 0;
    let lastTs = performance.now();

    const tick = (now: number) => {
      const dtSec = Math.min(0.1, (now - lastTs) / 1000);
      lastTs = now;
      setTimeS((prev) => (prev + dtSec * speed) % tpS);
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [open, isPlaying, speed, tpS]);

  const metrics = useMemo(
    () =>
      evaluateWavePitchComparison({
        tpS,
        thetaMaxDeg,
        sunAngleDeg,
        acceptHalfDeg,
        sigmaBeamRad,
      }),
    [tpS, thetaMaxDeg, sunAngleDeg, acceptHalfDeg, sigmaBeamRad],
  );

  const pitchState = instantaneousPitchState(timeS, tpS, thetaMaxDeg);
  const trackingAligned = Math.abs(pitchState.pitchDeg) <= acceptHalfDeg;
  const fixedAligned = Math.abs(pitchState.pitchDeg - sunAngleDeg) <= acceptHalfDeg;

  const speedPct =
    pitchState.maxSpeedDegS > 1e-6
      ? (pitchState.angularSpeedDegS / pitchState.maxSpeedDegS) * 100
      : 0;
  const isCalm = thetaMaxDeg === 0;
  const isTurnaroundDwell = !isCalm && speedPct < 35;

  function loadHighPitchReversal() {
    setImportError(null);
    setThetaMaxDeg(30);
    setSunAngleDeg(30);
    setAcceptHalfDeg(4);
    setTpS(14);
    setSigmaBeamRad(DEFAULT_SIGMA_BEAM_RAD);
    setTimeS(0);
  }

  function loadModeratePitchNormal() {
    setImportError(null);
    setThetaMaxDeg(5);
    setSunAngleDeg(30);
    setAcceptHalfDeg(4);
    setTpS(14);
    setSigmaBeamRad(DEFAULT_SIGMA_BEAM_RAD);
    setTimeS(0);
  }

  function loadCurrentBuoy() {
    const validated = validateImportedBuoyAngles(currentBuoyAngles);
    if (!validated.ok) {
      setImportError(validated.reason);
      return;
    }
    setImportError(null);
    setThetaMaxDeg(validated.values.thetaMaxDeg);
    setTpS(validated.values.tpS);
    setAcceptHalfDeg(validated.values.acceptHalfDeg);
    setSigmaBeamRad(validated.values.sigmaBeamRad);
    setTimeS(0);
  }

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="wave-pitch-explainer-title"
      className="tribikos-dialog"
      {...({ closedby: "any" } as Record<string, string>)}
    >
      {/* Modal Header */}
      <div className="flex items-start justify-between gap-3 border-b border-slate-800 bg-[#0d162a] px-5 py-3.5">
        <div className="flex items-start gap-2.5">
          <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-violet-400/50 bg-violet-950/70 text-violet-200">
            <Compass className="h-4 w-4" aria-hidden="true" />
          </div>
          <div>
            <h2 id="wave-pitch-explainer-title" className="text-base font-bold text-slate-50">
              When can a fixed mount catch more sunlight?
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              A rocking buoy whips fastest through its upright center (0°) and slows nearly to a
              stop at each wave turnaround (±Θ<sub>max</sub>). Your main workbench simulation
              remains untouched.
            </p>
          </div>
        </div>
        <button
          type="button"
          autoFocus
          aria-label="Close wave-pitch explainer"
          onClick={() => dialogRef.current?.close()}
          className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-700 bg-slate-900 text-slate-300 hover:border-cyan-400 hover:text-white"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      {/* Scrollable Body */}
      <div className="overflow-y-auto p-5 space-y-4">
        {/* Preset Comparison Pills */}
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Compare Cases:
            </span>
            <button
              type="button"
              onClick={loadHighPitchReversal}
              className={`rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                thetaMaxDeg === 30 && sunAngleDeg === 30 && acceptHalfDeg === 4 && tpS === 14
                  ? "border-amber-400/70 bg-amber-500/20 text-amber-100"
                  : "border-slate-700 bg-slate-900 text-slate-300 hover:border-amber-400/60"
              }`}
            >
              High-Pitch Reversal (±30°, Fixed Wins: 2.33 s vs 1.19 s)
            </button>
            <button
              type="button"
              onClick={loadModeratePitchNormal}
              className={`rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                thetaMaxDeg === 5 && sunAngleDeg === 30 && acceptHalfDeg === 4 && tpS === 14
                  ? "border-cyan-400/70 bg-cyan-500/20 text-cyan-100"
                  : "border-slate-700 bg-slate-900 text-slate-300 hover:border-cyan-400/60"
              }`}
            >
              Moderate-Pitch Normal (±5°, Tracking Wins: 8.26 s vs 0.00 s)
            </button>
            <button
              type="button"
              disabled={!currentBuoyAngles}
              onClick={loadCurrentBuoy}
              className="inline-flex items-center gap-1 rounded-full border border-violet-400/50 bg-violet-950/60 px-3 py-1 text-xs font-medium text-violet-100 hover:bg-violet-900/70 disabled:opacity-50"
            >
              <Sparkles className="h-3 w-3" aria-hidden="true" />
              {currentBuoyAngles ? (
                <>
                  Load Current Buoy Angles (Θ={currentBuoyAngles.thetaMaxDeg.toFixed(2)}°, T
                  <sub>p</sub>={currentBuoyAngles.tpS.toFixed(1)}s, ±
                  {currentBuoyAngles.acceptHalfDeg.toFixed(2)}°)
                </>
              ) : (
                "Load Current Buoy Angles (waiting for telemetry…)"
              )}
            </button>
          </div>
          <p className="text-[11px] text-slate-400">
            Sun zenith angle <span className="font-mono-num text-slate-300">θ_sun ({sunAngleDeg}°)</span>{" "}
            remains an independent assumption so you can test the imported buoy optics at any Sun
            elevation.
          </p>
          {importError && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-lg border border-rose-500/60 bg-rose-950/70 px-3 py-2 text-xs text-rose-100"
            >
              <AlertTriangle className="h-4 w-4 shrink-0 text-rose-300 mt-0.5" aria-hidden="true" />
              <span>
                <strong>Import declined (no silent clamping):</strong> {importError}
              </span>
            </div>
          )}
        </div>

        {/* Synchronized Side-by-Side Animated Buoys */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
          <ExplainerBuoySvg
            title="1. Idealized Tracking Mount"
            subtitle={`Optical axis rests aimed at Sun (${sunAngleDeg}°) + pitch θ(t)`}
            restAngleDeg={sunAngleDeg}
            pitchDeg={pitchState.pitchDeg}
            sunAngleDeg={sunAngleDeg}
            acceptHalfDeg={acceptHalfDeg}
            aligned={trackingAligned}
            accentHex="#22d3ee"
          />
          <ExplainerBuoySvg
            title="2. Fixed Zenith Mount"
            subtitle="Optical axis rests upright (0°) + pitch θ(t)"
            restAngleDeg={0}
            pitchDeg={pitchState.pitchDeg}
            sunAngleDeg={sunAngleDeg}
            acceptHalfDeg={acceptHalfDeg}
            aligned={fixedAligned}
            accentHex="#a78bfa"
          />
        </div>

        {/* Playback Controls + Scrubber + Instantaneous Angular Pitch Speed Meter */}
        <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3.5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setIsPlaying((p) => !p)}
                className="inline-flex items-center gap-1.5 rounded-md border border-cyan-500/50 bg-cyan-950/60 px-3 py-1 text-xs font-semibold text-cyan-100 hover:bg-cyan-900/70"
              >
                {isPlaying ? (
                  <>
                    <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                    Pause
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    Play
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => {
                  setTimeS(0);
                  setIsPlaying(true);
                }}
                className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-200 hover:border-slate-500"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                Replay
              </button>

              <div
                role="group"
                aria-label="Animation playback speed"
                className="ml-1 inline-flex rounded-md border border-slate-800 bg-slate-900 p-0.5 text-[11px]"
              >
                {([0.25, 0.5, 1] as const).map((sp) => (
                  <button
                    key={sp}
                    type="button"
                    aria-pressed={speed === sp}
                    onClick={() => setSpeed(sp)}
                    className={`rounded px-2 py-0.5 font-mono-num ${
                      speed === sp
                        ? "bg-slate-700 text-white font-semibold"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {sp}×
                  </button>
                ))}
              </div>
            </div>

            {/* Instantaneous Pitch & Angular Speed Meter */}
            <div className="flex flex-wrap items-center gap-3 text-xs">
              <span className="font-mono-num text-slate-300">
                t = <strong className="text-white">{timeS.toFixed(2)} s</strong> / {tpS.toFixed(1)}{" "}
                s
              </span>
              <span className="font-mono-num text-slate-300">
                θ(t) ={" "}
                <strong className="text-cyan-200">
                  {pitchState.pitchDeg >= 0 ? "+" : ""}
                  {pitchState.pitchDeg.toFixed(1)}°
                </strong>
              </span>
              <div className="flex items-center gap-2">
                <span className="font-mono-num text-[11px] text-slate-300">
                  |θ̇(t)| = <strong>{pitchState.angularSpeedDegS.toFixed(1)} °/s</strong>
                </span>
                <div className="h-2.5 w-24 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full transition-all duration-75 ${
                      isCalm
                        ? "bg-slate-500"
                        : isTurnaroundDwell
                          ? "bg-amber-400"
                          : "bg-cyan-400"
                    }`}
                    style={{ width: `${speedPct.toFixed(1)}%` }}
                  />
                </div>
                <span
                  className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                    isCalm
                      ? "bg-slate-800 text-slate-300 border border-slate-600/60"
                      : isTurnaroundDwell
                        ? "bg-amber-950/80 text-amber-200 border border-amber-500/50"
                        : "bg-cyan-950/80 text-cyan-200 border border-cyan-500/40"
                  }`}
                >
                  {isCalm
                    ? "Calm / Stationary"
                    : isTurnaroundDwell
                      ? "Slow Turnaround Dwell"
                      : "Fast Center Crossing"}
                </span>
              </div>
            </div>
          </div>

          {/* Timeline Scrubber */}
          <div className="space-y-2">
            <label htmlFor="explainer-scrubber" className="visually-hidden">
              Scrub wave cycle time
            </label>
            <input
              id="explainer-scrubber"
              type="range"
              min={0}
              max={tpS}
              step={0.02}
              value={Math.min(tpS, timeS)}
              onChange={(e) => {
                setIsPlaying(false);
                setTimeS(Number(e.target.value));
              }}
              style={{
                ["--slider-progress" as string]: `${(timeS / Math.max(tpS, 0.01)) * 100}%`,
              }}
              className="tribikos-slider"
            />

            <TimelineBar
              label="Idealized Tracking Alignment Windows (θ_pitch ∈ [−Δ, +Δ])"
              tpS={tpS}
              currentTimeS={timeS}
              intervals={metrics.trackingIntervals}
              durationS={metrics.trackingTimeS}
              colorClass="bg-cyan-400/75"
            />
            <TimelineBar
              label="Fixed Zenith Alignment Windows (θ_pitch ∈ [θ_sun − Δ, θ_sun + Δ])"
              tpS={tpS}
              currentTimeS={timeS}
              intervals={metrics.fixedIntervals}
              durationS={metrics.fixedTimeS}
              colorClass="bg-amber-400/80"
            />
            <div className="flex justify-between font-mono-num text-[10px] text-slate-500">
              <span>0 s (0° fast)</span>
              <span>
                {(tpS * 0.25).toFixed(2)} s (+Θ<sub>max</sub> slow dwell)
              </span>
              <span>{(tpS * 0.5).toFixed(2)} s (0° fast)</span>
              <span>
                {(tpS * 0.75).toFixed(2)} s (−Θ<sub>max</sub> slow dwell)
              </span>
              <span>{tpS.toFixed(1)} s</span>
            </div>
          </div>
        </div>

        {/* Interactive Assumption Sliders (matching full ControlRail / SimulationConfig ranges) */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
          <SliderField
            label="Pitch Amplitude"
            symbol="Θ_max"
            unit="°"
            value={thetaMaxDeg}
            min={EXPLAINER_THETA_MAX_MIN_DEG}
            max={EXPLAINER_THETA_MAX_MAX_DEG}
            step={0.1}
            decimals={2}
            tooltip="Sinusoidal wave-pitch amplitude ±Θ_max [0°–45°]."
            onChange={(v) => {
              setImportError(null);
              setThetaMaxDeg(v);
            }}
          />
          <SliderField
            label="Sun Zenith Angle"
            symbol="θ_sun"
            unit="°"
            value={sunAngleDeg}
            min={0}
            max={60}
            step={1}
            decimals={0}
            accentColor="#fbbf24"
            tooltip="Independent Sun angle measured from vertical zenith [0°–60°]."
            onChange={setSunAngleDeg}
          />
          <SliderField
            label="Acceptance Half-Angle"
            symbol="±Δ"
            unit="°"
            value={acceptHalfDeg}
            min={EXPLAINER_ACCEPT_MIN_DEG}
            max={EXPLAINER_ACCEPT_MAX_DEG}
            step={0.1}
            decimals={2}
            accentColor="#a78bfa"
            tooltip="Hard-cone half-angle Δ [1°–90°]. Maps to equivalent concentration C = 1 / sin(Δ) (90° = 1× non-concentrating hemisphere)."
            onChange={(v) => {
              setImportError(null);
              setAcceptHalfDeg(v);
            }}
          />
          <SliderField
            label="Wave Period"
            symbol="T_p"
            unit="s"
            value={tpS}
            min={EXPLAINER_TP_MIN_S}
            max={EXPLAINER_TP_MAX_S}
            step={0.5}
            decimals={1}
            accentColor="#10b981"
            tooltip="Regular sinusoidal wave period T_p [2.0–30.0 s]."
            onChange={(v) => {
              setImportError(null);
              setTpS(v);
              setTimeS((prev) => prev % v);
            }}
          />
        </div>

        {/* Explicitly Distinguished 3 Quantities + Modeling Assumptions */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-3 text-xs">
          <div className="rounded-lg border border-cyan-500/35 bg-cyan-950/20 p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
              1. Time in Alignment (Hard Cone, s / wave)
            </div>
            <div className="mt-1.5 space-y-1 font-mono-num">
              <div className="flex justify-between">
                <span className="text-slate-300">Idealized Tracking:</span>
                <strong className="text-cyan-100">{metrics.trackingTimeS.toFixed(2)} s</strong>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-300">Fixed Zenith:</span>
                <strong className="text-amber-200">{metrics.fixedTimeS.toFixed(2)} s</strong>
              </div>
            </div>
            <p className="mt-1.5 text-[11px] text-slate-400 leading-snug">
              Exact analytical <span className="font-mono-num">arcsin</span> integral (independent
              of animation frame rate) for a hard{" "}
              <span className="font-mono-num">±{acceptHalfDeg.toFixed(2)}°</span> cutoff.
            </p>
          </div>

          <div className="rounded-lg border border-violet-500/35 bg-violet-950/20 p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-violet-300">
              2. Simulated Gaussian Beam Capture (η̄ %)
            </div>
            <div className="mt-1.5 space-y-1 font-mono-num">
              <div className="flex justify-between">
                <span className="text-slate-300">Idealized Tracking:</span>
                <strong className="text-cyan-100">{metrics.trackingGaussianPct.toFixed(2)}%</strong>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-300">Fixed Zenith:</span>
                <strong className="text-amber-200">{metrics.fixedGaussianPct.toFixed(2)}%</strong>
              </div>
            </div>
            <p className="mt-1.5 text-[11px] text-slate-400 leading-snug">
              Matches solver 256-phase midpoint Gaussian <span className="font-mono-num">erf</span>{" "}
              optics (<span className="font-mono-num">C = {metrics.equivalentC.toFixed(2)}×</span>,{" "}
              <span className="font-mono-num">σ_beam = {sigmaBeamRad.toFixed(3)} rad</span>).
            </p>
          </div>

          <div className="rounded-lg border border-slate-700/80 bg-slate-900/60 p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
              3. Full 24-Hr Freshwater Yield (L/day) &amp; Limits
            </div>
            <p className="mt-1.5 text-[11px] text-slate-300 leading-snug">
              Both metrics above evaluate a <em>single</em> regular sinusoidal wave at fixed Sun
              angle. Full workbench <strong>Daily Freshwater Yield (L/day)</strong> integrates
              changing diurnal Sun zenith, diffuse DHI (<span className="font-mono-num">1/C</span>),
              thermal holdup, and MED BPE choking. Real ocean seas have irregular wave-group
              amplitudes that soften turnaround dwell.
            </p>
          </div>
        </div>

        {/* Future Discovery Widget Candidates */}
        <div className="rounded-lg border border-slate-800/80 bg-slate-950/50 px-3 py-2 text-[11px] text-slate-400">
          <strong className="text-slate-300">Planned Workbench Discovery Explainers:</strong>{" "}
          (a) <em>Why can adding extra MED effects stall daily freshwater yield via cumulative BPE choking?</em>{" "}
          · (b) <em>How can Gain Output Ratio (GOR) rise while daily freshwater yield falls?</em>
        </div>
      </div>
    </dialog>
  );
}
