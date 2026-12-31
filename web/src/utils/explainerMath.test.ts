import {
  alignmentIntervalsS,
  evaluateWavePitchComparison,
  timeInAlignmentS,
  validateImportedBuoyAngles,
  waveAveragedGaussianCapture,
} from "./explainerMath.ts";

function assertTrue(condition: boolean, message: string): void {
  if (!condition) {
    throw new Error(`Assertion failed: ${message}`);
  }
}

function assertEqual<T>(actual: T, expected: T, label: string): void {
  if (actual !== expected) {
    throw new Error(`${label}: expected ${String(expected)}, got ${String(actual)}`);
  }
}

function approxEqual(actual: number, expected: number, tol: number, label: string): void {
  const diff = Math.abs(actual - expected);
  if (!(diff <= tol)) {
    throw new Error(`${label}: expected ${expected} ± ${tol}, got ${actual} (diff=${diff})`);
  }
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
assertEqual(highPitch.trackingTimeS.toFixed(2), "1.19", "±30° tracking rounded");
assertEqual(highPitch.fixedTimeS.toFixed(2), "2.33", "±30° fixed rounded");
approxEqual(highPitch.trackingGaussianPct / 100, 0.0852000062, 1e-6, "±30° tracking Gaussian η̄");
approxEqual(highPitch.fixedGaussianPct / 100, 0.1644496856, 1e-6, "±30° fixed Gaussian η̄");
assertEqual(highPitch.winnerHardCone, "fixed", "±30° hard-cone winner");
assertEqual(highPitch.winnerGaussian, "fixed", "±30° Gaussian winner");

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
assertEqual(modPitch.trackingTimeS.toFixed(2), "8.26", "±5° tracking rounded");
assertEqual(modPitch.fixedTimeS.toFixed(2), "0.00", "±5° fixed rounded");
approxEqual(modPitch.trackingGaussianPct / 100, 0.6282752874, 1e-6, "±5° tracking Gaussian η̄");
approxEqual(modPitch.fixedGaussianPct / 100, 0.0, 1e-9, "±5° fixed Gaussian η̄");
assertEqual(modPitch.winnerHardCone, "tracking", "±5° hard-cone winner");
assertEqual(modPitch.winnerGaussian, "tracking", "±5° Gaussian winner");

const sumModTrack = modPitch.trackingIntervals.reduce((s, iv) => s + (iv.endS - iv.startS), 0);
const sumModFixed = modPitch.fixedIntervals.reduce((s, iv) => s + (iv.endS - iv.startS), 0);
approxEqual(sumModTrack, modPitch.trackingTimeS, 1e-9, "±5° tracking intervals sum");
approxEqual(sumModFixed, modPitch.fixedTimeS, 1e-9, "±5° fixed intervals sum");

// 3. Calm Sea edge case (thetaMaxDeg = 0)
assertEqual(timeInAlignmentS(14, 0, -4, 4), 14, "Calm tracking full period");
assertEqual(timeInAlignmentS(14, 0, 26, 34), 0, "Calm fixed out-of-window");
assertEqual(alignmentIntervalsS(14, 0, -4, 4).length, 1, "Calm tracking interval count");
assertEqual(alignmentIntervalsS(14, 0, 26, 34).length, 0, "Calm fixed interval count");

// 4. Full-precision C = 1x San Diego import (wide 90° hemisphere cone, zero clamping!)
const importC1 = validateImportedBuoyAngles({
  thetaMaxDeg: 0.67247,
  tpS: 10.0,
  acceptHalfDeg: 90.0,
  sigmaBeamRad: 0.020,
  concentrationRatio: 1.0,
});
assertTrue(importC1.ok, "C=1x import must be accepted");
if (importC1.ok) {
  const c1Eval = evaluateWavePitchComparison({
    tpS: importC1.values.tpS,
    thetaMaxDeg: importC1.values.thetaMaxDeg,
    sunAngleDeg: 30.0,
    acceptHalfDeg: importC1.values.acceptHalfDeg,
    sigmaBeamRad: importC1.values.sigmaBeamRad,
  });
  approxEqual(c1Eval.equivalentC, 1.0, 1e-12, "C=1x equivalentC");
  approxEqual(c1Eval.trackingTimeS, 10.0, 1e-9, "C=1x tracking time");
  approxEqual(c1Eval.fixedTimeS, 10.0, 1e-9, "C=1x fixed time");
}

// 5. Full-precision C = 2x (30.0°) and C = 15x (asin(1/15) = 3.8225537268°) imports
const importC2 = validateImportedBuoyAngles({
  thetaMaxDeg: 4.5,
  tpS: 2.0,
  acceptHalfDeg: 30.0,
  sigmaBeamRad: 0.020,
  concentrationRatio: 2.0,
});
assertTrue(importC2.ok, "C=2x at Tp=2.0 s must be accepted");
if (importC2.ok) {
  const c2Eval = evaluateWavePitchComparison({
    tpS: importC2.values.tpS,
    thetaMaxDeg: importC2.values.thetaMaxDeg,
    sunAngleDeg: 30.0,
    acceptHalfDeg: importC2.values.acceptHalfDeg,
    sigmaBeamRad: importC2.values.sigmaBeamRad,
  });
  approxEqual(c2Eval.equivalentC, 2.0, 1e-12, "C=2x equivalentC");
}

const acceptC15Deg = (Math.asin(1 / 15) * 180) / Math.PI;
const importC15 = validateImportedBuoyAngles({
  thetaMaxDeg: 7.561234,
  tpS: 30.0,
  acceptHalfDeg: acceptC15Deg,
  sigmaBeamRad: 0.020,
  concentrationRatio: 15.0,
});
assertTrue(importC15.ok, "C=15x at Tp=30.0 s must be accepted");
if (importC15.ok) {
  const c15Eval = evaluateWavePitchComparison({
    tpS: importC15.values.tpS,
    thetaMaxDeg: importC15.values.thetaMaxDeg,
    sunAngleDeg: 30.0,
    acceptHalfDeg: importC15.values.acceptHalfDeg,
    sigmaBeamRad: importC15.values.sigmaBeamRad,
  });
  approxEqual(c15Eval.equivalentC, 15.0, 1e-12, "C=15x unrounded equivalentC");
}

// 6. Out-of-range import rejection (zero silent clamping)
const rejectNull = validateImportedBuoyAngles(null);
assertTrue(!rejectNull.ok, "null import must be declined");

const rejectTpLow = validateImportedBuoyAngles({
  thetaMaxDeg: 5.0,
  tpS: 1.0,
  acceptHalfDeg: 10.0,
  sigmaBeamRad: 0.020,
});
assertTrue(!rejectTpLow.ok, "tpS=1.0 must be declined");
if (!rejectTpLow.ok) {
  assertTrue(
    rejectTpLow.reason.includes("Tp = 1") && rejectTpLow.reason.includes("[2.0, 30.0]"),
    `unexpected reason: ${rejectTpLow.reason}`,
  );
}

const rejectAcceptLow = validateImportedBuoyAngles({
  thetaMaxDeg: 5.0,
  tpS: 10.0,
  acceptHalfDeg: 0.2,
  sigmaBeamRad: 0.020,
});
assertTrue(!rejectAcceptLow.ok, "acceptHalfDeg=0.2 must be declined");
if (!rejectAcceptLow.ok) {
  assertTrue(
    rejectAcceptLow.reason.includes("0.2") && rejectAcceptLow.reason.includes("[1.0, 90.0]"),
    `unexpected reason: ${rejectAcceptLow.reason}`,
  );
}

// 7. Cross-check 256-phase Gaussian capture against PHYSICS_SPEC TV-OPT-2E-1 / 2E-2
const thetaMax050Deg = (0.5 * 180) / Math.PI;
const tvOpt2e1 = waveAveragedGaussianCapture(acceptC15Deg, thetaMax050Deg, 0, 0.020);
const tvOpt2e2 = waveAveragedGaussianCapture(acceptC15Deg, thetaMax050Deg, thetaMax050Deg, 0.020);
assertTrue(tvOpt2e2.etaBar > tvOpt2e1.etaBar, "Bias at turning point must outperform bias=0");

console.log("PASS: Wave-Pitch Explainer analytical, import-validation & 256-phase Gaussian optics verified.");
console.log(
  `  High-Pitch (±30°): Tracking = ${highPitch.trackingTimeS.toFixed(4)} s (Gauss ${highPitch.trackingGaussianPct.toFixed(2)}%) vs Fixed Zenith = ${highPitch.fixedTimeS.toFixed(4)} s (Gauss ${highPitch.fixedGaussianPct.toFixed(2)}%) [C_eq=${highPitch.equivalentC.toFixed(2)}x]`,
);
console.log(
  `  Mod-Pitch  (±5°):  Tracking = ${modPitch.trackingTimeS.toFixed(4)} s (Gauss ${modPitch.trackingGaussianPct.toFixed(2)}%) vs Fixed Zenith = ${modPitch.fixedTimeS.toFixed(4)} s (Gauss ${modPitch.fixedGaussianPct.toFixed(2)}%)`,
);
console.log(
  `  Full-Range Import: C=1x (90°, 10.00 s/10.00 s), C=2x (30°, Tp=2 s), C=15x (3.8226°, Tp=30 s, C_eq=15.000000x), OOR declined cleanly`,
);
