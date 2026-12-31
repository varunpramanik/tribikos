export function formatFixed(
  value: number | null | undefined,
  digits = 2,
  fallback = "—",
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  return value.toFixed(digits);
}

export function formatSigned(
  value: number | null | undefined,
  digits = 2,
  fallback = "—",
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  const sign = value >= 0 ? "+" : "";
  return `${sign}${value.toFixed(digits)}`;
}

export function formatScientific(
  value: number | null | undefined,
  digits = 2,
  fallback = "—",
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  if (value === 0) {
    return "0.00e+0";
  }
  return value.toExponential(digits);
}

export function formatHoursHHMM(hours: number | null | undefined): string {
  if (hours === null || hours === undefined || !Number.isFinite(hours)) {
    return "--:--";
  }
  const totalMinutes = Math.round(Math.max(0, Math.min(24 * 60, hours * 60)));
  const hh = Math.floor(totalMinutes / 60);
  const mm = totalMinutes % 60;
  return `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
}

export function formatMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) {
    return "—";
  }
  if (ms < 10) {
    return `${ms.toFixed(2)} ms`;
  }
  if (ms < 1000) {
    return `${ms.toFixed(1)} ms`;
  }
  return `${(ms / 1000).toFixed(2)} s`;
}

export function formatMegajoules(joules: number | null | undefined, digits = 2): string {
  if (joules === null || joules === undefined || !Number.isFinite(joules)) {
    return "—";
  }
  return `${(joules / 1e6).toFixed(digits)} MJ`;
}

export function formatKilojoules(joules: number | null | undefined, digits = 1): string {
  if (joules === null || joules === undefined || !Number.isFinite(joules)) {
    return "—";
  }
  return `${(joules / 1e3).toFixed(digits)} kJ`;
}

export function clamp(val: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, val));
}

export function configMatchesPreset(
  a: Record<string, unknown>,
  b: Record<string, unknown>,
): boolean {
  const keys = Object.keys(b);
  for (const k of keys) {
    const va = a[k];
    const vb = b[k];
    if (typeof va === "number" && typeof vb === "number") {
      if (Math.abs(va - vb) > 1e-6) {
        return false;
      }
    } else if (va !== vb) {
      return false;
    }
  }
  return true;
}
