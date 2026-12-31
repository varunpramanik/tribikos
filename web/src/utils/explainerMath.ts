/**
 * Frame-rate-independent analytical wave-pitch alignment math, import validation,
 * and 256-phase Gaussian beam-capture optics matching src/tribikos/physics/optics.py.
 */

export const DEG_TO_RAD = Math.PI / 180;
export const RAD_TO_DEG = 180 / Math.PI;
export const WAVE_PHASE_QUADRATURE_POINTS = 256;
export const DEFAULT_SIGMA_BEAM_RAD = 0.020;

export const EXPLAINER_THETA_MAX_MIN_DEG = 0;
export const EXPLAINER_THETA_MAX_MAX_DEG = 45;
export const EXPLAINER_ACCEPT_MIN_DEG = 1;
export const EXPLAINER_ACCEPT_MAX_DEG = 90;
export const EXPLAINER_TP_MIN_S = 2;
export const EXPLAINER_TP_MAX_S = 30;
export const EXPLAINER_SIGMA_MIN_RAD = 0.005;
export const EXPLAINER_SIGMA_MAX_RAD = 0.25;

const INV_SQRT2 = 1 / Math.SQRT2;

const SIN_WAVE_PHASES_256: Float64Array = (() => {
  const arr = new Float64Array(WAVE_PHASE_QUADRATURE_POINTS);
  for (let k = 0; k < WAVE_PHASE_QUADRATURE_POINTS; k++) {
    const phi = -0.5 * Math.PI + ((k + 0.5) * Math.PI) / WAVE_PHASE_QUADRATURE_POINTS;
    arr[k] = Math.sin(phi);
  }
  return arr;
})();

function clampUnit(x: number): number {
  return Math.max(-1, Math.min(1, x));
}

export interface ImportedBuoyAngles {
  thetaMaxDeg: number;
  tpS: number;
  acceptHalfDeg: number;
  sigmaBeamRad: number;
  concentrationRatio?: number;
}

export type ValidateImportedAnglesResult =
  | { ok: true; values: ImportedBuoyAngles }
  | { ok: false; reason: string };

/**
 * Strictly validate buoy angles imported from a completed/current simulation response
 * without silently clamping or rounding out-of-range values.
 */
export function validateImportedBuoyAngles(
  input: ImportedBuoyAngles | null,
): ValidateImportedAnglesResult {
  if (input === null) {
    return {
      ok: false,
      reason: "No simulation telemetry is loaded yet to import buoy angles from.",
    };
  }

  const { thetaMaxDeg, tpS, acceptHalfDeg, sigmaBeamRad } = input;

  if (
    !Number.isFinite(thetaMaxDeg) ||
    thetaMaxDeg < EXPLAINER_THETA_MAX_MIN_DEG ||
    thetaMaxDeg > EXPLAINER_THETA_MAX_MAX_DEG
  ) {
    return {
      ok: false,
      reason: `Pitch amplitude Θ_max = ${thetaMaxDeg} ° is outside the explainer's supported [${EXPLAINER_THETA_MAX_MIN_DEG.toFixed(1)}, ${EXPLAINER_THETA_MAX_MAX_DEG.toFixed(1)}] ° range.`,
    };
  }

  if (
    !Number.isFinite(acceptHalfDeg) ||
    acceptHalfDeg < EXPLAINER_ACCEPT_MIN_DEG ||
    acceptHalfDeg > EXPLAINER_ACCEPT_MAX_DEG
  ) {
    return {
      ok: false,
      reason: `Acceptance half-angle Δ = ${acceptHalfDeg} ° is outside the explainer's supported [${EXPLAINER_ACCEPT_MIN_DEG.toFixed(1)}, ${EXPLAINER_ACCEPT_MAX_DEG.toFixed(1)}] ° range.`,
    };
  }

  if (
    !Number.isFinite(tpS) ||
    tpS < EXPLAINER_TP_MIN_S ||
    tpS > EXPLAINER_TP_MAX_S
  ) {
    return {
      ok: false,
      reason: `Wave period Tp = ${tpS} s is outside the explainer's supported [${EXPLAINER_TP_MIN_S.toFixed(1)}, ${EXPLAINER_TP_MAX_S.toFixed(1)}] s range.`,
    };
  }

  if (
    !Number.isFinite(sigmaBeamRad) ||
    sigmaBeamRad < EXPLAINER_SIGMA_MIN_RAD ||
    sigmaBeamRad > EXPLAINER_SIGMA_MAX_RAD
  ) {
    return {
      ok: false,
      reason: `Beam dispersion σ_beam = ${sigmaBeamRad} rad is outside the explainer's supported [${EXPLAINER_SIGMA_MIN_RAD}, ${EXPLAINER_SIGMA_MAX_RAD}] rad range.`,
    };
  }

  return {
    ok: true,
    values: {
      thetaMaxDeg,
      tpS,
      acceptHalfDeg,
      sigmaBeamRad,
      concentrationRatio: input.concentrationRatio,
    },
  };
}

/**
 * High-accuracy error function erf(x) (Abramowitz & Stegun 7.1.26, max err < 1.5e-7).
 */
export function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const poly =
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
    t;
  return sign * (1 - poly * Math.exp(-ax * ax));
}

/**
 * Exact frame-rate-independent duration [s] per wave period `tpS` during which
 * `theta_pitch(t) = thetaMaxDeg * sin(2*pi*t/tpS)` lies inside `[windowLoDeg, windowHiDeg]`.
 */
export function timeInAlignmentS(
  tpS: number,
  thetaMaxDeg: number,
  windowLoDeg: number,
  windowHiDeg: number,
): number {
  if (tpS <= 0 || windowHiDeg <= windowLoDeg) {
    return 0;
  }
  const amp = Math.abs(thetaMaxDeg);
  if (amp === 0) {
    return 0 >= windowLoDeg && 0 <= windowHiDeg ? tpS : 0;
  }
  const uLo = clampUnit(windowLoDeg / amp);
  const uHi = clampUnit(windowHiDeg / amp);
  if (uHi <= uLo) {
    return 0;
  }
  return (tpS / Math.PI) * (Math.asin(uHi) - Math.asin(uLo));
}

export interface TimeInterval {
  startS: number;
  endS: number;
}

/**
 * Exact analytical intervals `[startS, endS] ⊆ [0, tpS]` where
 * `theta_pitch(t) = thetaMaxDeg * sin(2*pi*t/tpS)` is inside `[windowLoDeg, windowHiDeg]`.
 */
export function alignmentIntervalsS(
  tpS: number,
  thetaMaxDeg: number,
  windowLoDeg: number,
  windowHiDeg: number,
): TimeInterval[] {
  if (tpS <= 0 || windowHiDeg <= windowLoDeg) {
    return [];
  }
  const amp = Math.abs(thetaMaxDeg);
  if (amp === 0) {
    return 0 >= windowLoDeg && 0 <= windowHiDeg ? [{ startS: 0, endS: tpS }] : [];
  }
  const uLo = clampUnit(windowLoDeg / amp);
  const uHi = clampUnit(windowHiDeg / amp);
  if (uHi <= uLo) {
    return [];
  }

  const rawPhases: Array<[number, number]> = [];

  if (uHi > 0) {
    const pLo = Math.max(0, uLo);
    const pHi = uHi;
    if (pHi > pLo) {
      const aLo = Math.asin(pLo);
      const aHi = Math.asin(pHi);
      rawPhases.push([aLo, aHi]);
      rawPhases.push([Math.PI - aHi, Math.PI - aLo]);
    }
  }

  if (uLo < 0) {
    const nLo = uLo;
    const nHi = Math.min(0, uHi);
    if (nHi > nLo) {
      const aLo = Math.asin(nLo);
      const aHi = Math.asin(nHi);
      rawPhases.push([Math.PI - aHi, Math.PI - aLo]);
      rawPhases.push([2 * Math.PI + aLo, 2 * Math.PI + aHi]);
    }
  }

  if (rawPhases.length === 0) {
    return [];
  }

  rawPhases.sort((a, b) => a[0] - b[0]);
  const merged: Array<[number, number]> = [];
  for (const seg of rawPhases) {
    const last = merged[merged.length - 1];
    if (last && seg[0] <= last[1] + 1e-9) {
      last[1] = Math.max(last[1], seg[1]);
    } else {
      merged.push([seg[0], seg[1]]);
    }
  }

  const scale = tpS / (2 * Math.PI);
  return merged
    .filter(([a, b]) => b - a > 1e-9)
    .map(([a, b]) => ({ startS: a * scale, endS: b * scale }));
}

/**
 * Instantaneous pitch angle [deg] and angular speed [deg/s] for sinusoidal pitch
 * `theta_pitch(t) = thetaMaxDeg * sin(2*pi*t / tpS)`.
 */
export function instantaneousPitchState(
  tS: number,
  tpS: number,
  thetaMaxDeg: number,
): { pitchDeg: number; angularVelDegS: number; angularSpeedDegS: number; maxSpeedDegS: number } {
  const omega = (2 * Math.PI) / Math.max(tpS, 1e-6);
  const phase = omega * tS;
  const pitchDeg = thetaMaxDeg * Math.sin(phase);
  const angularVelDegS = thetaMaxDeg * omega * Math.cos(phase);
  return {
    pitchDeg,
    angularVelDegS,
    angularSpeedDegS: Math.abs(angularVelDegS),
    maxSpeedDegS: Math.abs(thetaMaxDeg) * omega,
  };
}

/**
 * Exact 256-phase midpoint Gaussian wave-averaged capture efficiency matching
 * `src/tribikos/physics/optics.py::wave_averaged_capture`.
 *
 * Maps hard acceptance half-angle `acceptHalfDeg` to `C = 1 / sin(acceptHalfRad)`
 * so `arcsin(1 / C) == acceptHalfRad` verbatim.
 */
export function waveAveragedGaussianCapture(
  acceptHalfDeg: number,
  thetaMaxDeg: number,
  thetaBiasDeg: number,
  sigmaBeamRad: number = DEFAULT_SIGMA_BEAM_RAD,
): { etaBar: number; equivalentC: number } {
  const thetaAcceptRad = Math.max(1e-4, Math.min(Math.PI / 2, acceptHalfDeg * DEG_TO_RAD));
  const equivalentC = 1 / Math.sin(thetaAcceptRad);
  const thetaMaxRad = Math.abs(thetaMaxDeg) * DEG_TO_RAD;
  const thetaBiasRad = thetaBiasDeg * DEG_TO_RAD;
  const scale = INV_SQRT2 / sigmaBeamRad;

  if (thetaMaxRad === 0) {
    const absErr = Math.abs(thetaBiasRad);
    const eta =
      0.5 *
      (erf((thetaAcceptRad - absErr) * scale) + erf((thetaAcceptRad + absErr) * scale));
    return { etaBar: eta, equivalentC };
  }

  let acc = 0;
  for (let k = 0; k < WAVE_PHASE_QUADRATURE_POINTS; k++) {
    const sinPhi = SIN_WAVE_PHASES_256[k] ?? 0;
    const absErr = Math.abs(thetaBiasRad + thetaMaxRad * sinPhi);
    acc +=
      0.5 *
      (erf((thetaAcceptRad - absErr) * scale) + erf((thetaAcceptRad + absErr) * scale));
  }
  return { etaBar: acc / WAVE_PHASE_QUADRATURE_POINTS, equivalentC };
}

export interface ExplainerComparisonMetrics {
  trackingTimeS: number;
  fixedTimeS: number;
  trackingFractionPct: number;
  fixedFractionPct: number;
  trackingIntervals: TimeInterval[];
  fixedIntervals: TimeInterval[];
  trackingGaussianPct: number;
  fixedGaussianPct: number;
  equivalentC: number;
  winnerHardCone: "fixed" | "tracking" | "tie";
  winnerGaussian: "fixed" | "tracking" | "tie";
}

export function evaluateWavePitchComparison(params: {
  tpS: number;
  thetaMaxDeg: number;
  sunAngleDeg: number;
  acceptHalfDeg: number;
  sigmaBeamRad?: number;
}): ExplainerComparisonMetrics {
  const {
    tpS,
    thetaMaxDeg,
    sunAngleDeg,
    acceptHalfDeg,
    sigmaBeamRad = DEFAULT_SIGMA_BEAM_RAD,
  } = params;

  const trackingLo = -acceptHalfDeg;
  const trackingHi = acceptHalfDeg;
  const fixedLo = sunAngleDeg - acceptHalfDeg;
  const fixedHi = sunAngleDeg + acceptHalfDeg;

  const trackingTimeS = timeInAlignmentS(tpS, thetaMaxDeg, trackingLo, trackingHi);
  const fixedTimeS = timeInAlignmentS(tpS, thetaMaxDeg, fixedLo, fixedHi);

  const trackingIntervals = alignmentIntervalsS(tpS, thetaMaxDeg, trackingLo, trackingHi);
  const fixedIntervals = alignmentIntervalsS(tpS, thetaMaxDeg, fixedLo, fixedHi);

  const trackingGauss = waveAveragedGaussianCapture(
    acceptHalfDeg,
    thetaMaxDeg,
    0,
    sigmaBeamRad,
  );
  const fixedGauss = waveAveragedGaussianCapture(
    acceptHalfDeg,
    thetaMaxDeg,
    sunAngleDeg,
    sigmaBeamRad,
  );

  const winnerHardCone =
    Math.abs(fixedTimeS - trackingTimeS) < 1e-4
      ? "tie"
      : fixedTimeS > trackingTimeS
        ? "fixed"
        : "tracking";

  const winnerGaussian =
    Math.abs(fixedGauss.etaBar - trackingGauss.etaBar) < 1e-5
      ? "tie"
      : fixedGauss.etaBar > trackingGauss.etaBar
        ? "fixed"
        : "tracking";

  return {
    trackingTimeS,
    fixedTimeS,
    trackingFractionPct: tpS > 0 ? (trackingTimeS / tpS) * 100 : 0,
    fixedFractionPct: tpS > 0 ? (fixedTimeS / tpS) * 100 : 0,
    trackingIntervals,
    fixedIntervals,
    trackingGaussianPct: trackingGauss.etaBar * 100,
    fixedGaussianPct: fixedGauss.etaBar * 100,
    equivalentC: trackingGauss.equivalentC,
    winnerHardCone,
    winnerGaussian,
  };
}
