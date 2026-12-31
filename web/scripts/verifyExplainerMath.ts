import assert from "node:assert/strict";
import {
  alignmentIntervalsS,
  evaluateWavePitchComparison,
  timeInAlignmentS,
  waveAveragedGaussianCapture,
} from "../src/utils/explainerMath.ts";

function approxEqual(actual: number, expected: number, tol: number, label: string): void {
  const diff = Math.abs(actual - expected);
  assert.ok(
    diff <= tol,
    `${label}: expected ${expected} ± ${tol}, got ${actual} (diff=${diff})`,
  );
}

// 1. Teaching Case A: High-Pitch Reversal (±30°, Tp=14 s, Sun=30°, ±4° window)
const highPitch = evaluateWavePitchComparison({
  tpS: 14,
  thetaMaxDeg: 30,
  sunAngleDeg: 30,
  acceptHalfDeg: 4,
});

approxEqual(highPitch.trackingTimeS, 1.1919064361, 1e-9, "±30° tracking time [s]");
approxEqual(highPitch.fixedTimeS, 2.3276116007, 1e-9, "±30° fixed zenith time [s]");
assert.equal(highPitch.trackingTimeS.toFixed(2), "1.19");
assert.equal(highPitch.fixedTimeS.toFixed(2), "2.33");
approxEqual(highPitch.trackingGaussianPct / 100, 0.0852000062, 1e-6, "±30° tracking Gaussian η̄");
approxEqual(highPitch.fixedGaussianPct / 100, 0.1644496856, 1e-6, "±30° fixed Gaussian η̄");
assert.equal(highPitch.winnerHardCone, "fixed");
assert.equal(highPitch.winnerGaussian, "fixed");

// Verify exact timeline interval sum matches closed-form arcsin duration
const sumHighTrack = highPitch.trackingIntervals.reduce((s, iv) => s + (iv.endS - iv.startS), 0);
const sumHighFixed = highPitch.fixedIntervals.reduce((s, iv) => s + (iv.endS - iv.startS), 0);
approxEqual(sumHighTrack, highPitch.trackingTimeS, 1e-9, "±30° tracking intervals sum");
approxEqual(sumHighFixed, highPitch.fixedTimeS, 1e-9, "±30° fixed intervals sum");

// 2. Teaching Case B: Moderate-Pitch Normal (±5°, Tp=14 s, Sun=30°, ±4° window)
const modPitch = evaluateWavePitchComparison({
  tpS: 14,
  thetaMaxDeg: 5,
  sunAngleDeg: 30,
  acceptHalfDeg: 4,
});

approxEqual(modPitch.trackingTimeS, 8.2646825884, 1e-9, "±5° tracking time [s]");
approxEqual(modPitch.fixedTimeS, 0.0, 1e-9, "±5° fixed zenith time [s]");
assert.equal(modPitch.trackingTimeS.toFixed(2), "8.26");
assert.equal(modPitch.fixedTimeS.toFixed(2), "0.00");
approxEqual(modPitch.trackingGaussianPct / 100, 0.6282752874, 1e-6, "±5° tracking Gaussian η̄");
approxEqual(modPitch.fixedGaussianPct / 100, 0.0, 1e-9, "±5° fixed Gaussian η̄");
assert.equal(modPitch.winnerHardCone, "tracking");
assert.equal(modPitch.winnerGaussian, "tracking");

const sumModTrack = modPitch.trackingIntervals.reduce((s, iv) => s + (iv.endS - iv.startS), 0);
const sumModFixed = modPitch.fixedIntervals.reduce((s, iv) => s + (iv.endS - iv.startS), 0);
approxEqual(sumModTrack, modPitch.trackingTimeS, 1e-9, "±5° tracking intervals sum");
approxEqual(sumModFixed, modPitch.fixedTimeS, 1e-9, "±5° fixed intervals sum");

// 3. Calm Sea edge case (thetaMaxDeg = 0)
assert.equal(timeInAlignmentS(14, 0, -4, 4), 14);
assert.equal(timeInAlignmentS(14, 0, 26, 34), 0);
assert.equal(alignmentIntervalsS(14, 0, -4, 4).length, 1);
assert.equal(alignmentIntervalsS(14, 0, 26, 34).length, 0);

// 4. Cross-check 256-phase Gaussian capture against PHYSICS_SPEC TV-OPT-2E-1 / 2E-2
// C = 15 -> theta_accept = asin(1/15) = 3.8225537268 deg, theta_max = 0.50 rad = 28.6478897565 deg
const acceptC15Deg = (Math.asin(1 / 15) * 180) / Math.PI;
const thetaMax050Deg = (0.5 * 180) / Math.PI;
const tvOpt2e1 = waveAveragedGaussianCapture(acceptC15Deg, thetaMax050Deg, 0, 0.020);
const tvOpt2e2 = waveAveragedGaussianCapture(acceptC15Deg, thetaMax050Deg, thetaMax050Deg, 0.020);
assert.ok(tvOpt2e2.etaBar > tvOpt2e1.etaBar, "Bias at turning point must outperform bias=0");

console.log("PASS: Wave-Pitch Explainer analytical & 256-phase Gaussian optics verified.");
console.log(
  `  High-Pitch (±30°): Tracking = ${highPitch.trackingTimeS.toFixed(4)} s (Gauss ${highPitch.trackingGaussianPct.toFixed(2)}%) vs Fixed Zenith = ${highPitch.fixedTimeS.toFixed(4)} s (Gauss ${highPitch.fixedGaussianPct.toFixed(2)}%) [C_eq=${highPitch.equivalentC.toFixed(2)}x]`,
);
console.log(
  `  Mod-Pitch  (±5°):  Tracking = ${modPitch.trackingTimeS.toFixed(4)} s (Gauss ${modPitch.trackingGaussianPct.toFixed(2)}%) vs Fixed Zenith = ${modPitch.fixedTimeS.toFixed(4)} s (Gauss ${modPitch.fixedGaussianPct.toFixed(2)}%)`,
);
console.log(
  `  C=15, Θ=0.50 rad:  Tracking η̄ = ${(tvOpt2e1.etaBar * 100).toFixed(3)}% vs Fixed@Θ η̄ = ${(tvOpt2e2.etaBar * 100).toFixed(3)}%`,
);
