import type {
  FeasibilityRequest,
  HealthResponse,
  HydrodynamicROM,
  PhysicalFeasibilityResponse,
  PresetsResponse,
  ROMStatusResponse,
  SimulateRequest,
  SimulateResponse,
  SweepRequest,
  SweepResponse,
} from "../types/api";

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

function extractErrorDetail(body: unknown, fallback: string): string {
  if (typeof body === "string" && body.trim().length > 0) {
    return body;
  }
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") {
      return detail;
    }
    if (Array.isArray(detail)) {
      const msgs = detail
        .map((item) => {
          if (item && typeof item === "object" && "msg" in item) {
            const loc = Array.isArray((item as { loc?: unknown[] }).loc)
              ? (item as { loc: unknown[] }).loc.join(".")
              : "";
            const msg = String((item as { msg: unknown }).msg);
            return loc ? `${loc}: ${msg}` : msg;
          }
          return JSON.stringify(item);
        })
        .filter(Boolean);
      if (msgs.length > 0) {
        return msgs.join("; ");
      }
    }
  }
  return fallback;
}

async function requestJson<T>(
  url: string,
  init?: RequestInit,
): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let parsed: unknown = null;
    try {
      parsed = await response.json();
    } catch {
      try {
        parsed = await response.text();
      } catch {
        parsed = null;
      }
    }
    throw new ApiError(
      response.status,
      extractErrorDetail(parsed, `HTTP ${response.status} ${response.statusText}`),
    );
  }

  return (await response.json()) as T;
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health", { method: "GET", signal });
}

export function fetchPresets(signal?: AbortSignal): Promise<PresetsResponse> {
  return requestJson<PresetsResponse>("/api/presets", { method: "GET", signal });
}

export function postSimulate(
  payload: SimulateRequest,
  signal?: AbortSignal,
): Promise<SimulateResponse> {
  return requestJson<SimulateResponse>("/api/simulate", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export function postSweep(
  payload: SweepRequest,
  signal?: AbortSignal,
): Promise<SweepResponse> {
  return requestJson<SweepResponse>("/api/sweep", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export function postFeasibility(
  payload: FeasibilityRequest,
  signal?: AbortSignal,
): Promise<PhysicalFeasibilityResponse> {
  return requestJson<PhysicalFeasibilityResponse>("/api/feasibility", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export function postRom(
  rom: HydrodynamicROM,
  signal?: AbortSignal,
): Promise<ROMStatusResponse> {
  return requestJson<ROMStatusResponse>("/api/rom", {
    method: "POST",
    body: JSON.stringify(rom),
    signal,
  });
}

export function deleteRom(signal?: AbortSignal): Promise<ROMStatusResponse> {
  return requestJson<ROMStatusResponse>("/api/rom", {
    method: "DELETE",
    signal,
  });
}
