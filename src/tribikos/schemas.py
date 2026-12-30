"""Base-SI boundary schema constants, Pydantic v2 models, and Mojo 1.3+ FFI ABI contracts.

Per ``PHYSICS_SPEC.md`` §1, all public solver interfaces, state vectors, and
Python ↔ Mojo FFI buffers operate strictly in **base SI units**:

- Absolute temperature: ``K`` (brine domain ``[278.15, 408.15] K``;
  vapor saturation domain ``[275.15, 410.15] K``)
- Pressure: ``Pa`` (valid domain ``[700, 335_000] Pa``)
- Mass: ``kg`` (including total freshwater yield ``M_distillate_total_kg``)
- Energy / enthalpy / exergy: ``J`` (specific enthalpy in ``J/kg``, reference
  ``h_sw(273.15 K, s) = 0``)
- Mass flow rate: ``kg/s``
- Salinity (mass fraction): ``kg_salt/kg_sw`` (valid domain ``[0.0, 0.120] kg/kg``)
- Specific heat capacity: ``J/(kg*K)`` (valid domain ``[3550, 4280] J/(kg*K)``;
  min ``3599.39`` at ``278.15 K, s=0.120``, max ``4275.67`` at ``408.15 K, s=0.0``)

Unit conversions to ``°C``, ``g/kg``, or liters (``L``, ``L/(m^2*day)``) via
``RHO_DISTILLATE_REF_KG_M3`` are strictly restricted to empirical correlation
internals or to the API/UI display serialization boundary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

# ---------------------------------------------------------------------------
# Locked Physical & Display-Boundary Constants (PHYSICS_SPEC.md §1 & §2.5)
# ---------------------------------------------------------------------------
T_REF_K: float = 273.15
S_STD_KG_PER_KG: float = 0.035
G_M_PER_S2: float = 9.80665
SIGMA_SB_W_PER_M2_K4: float = 5.670374419e-8
CP_VAPOR_J_PER_KG_K: float = 1884.0
H_FG_REF_J_PER_KG: float = 2_256_596.0
# Locked 20 °C pure-distillate reference density used ONLY at the API/UI layer
# to convert base-SI freshwater mass (kg) to display liters (L).
RHO_DISTILLATE_REF_KG_M3: float = 998.2336

U_WALL_FILMWISE_W_M2_K: float = 2200.0
U_WALL_DROPWISE_W_M2_K: float = 5200.0

# ---------------------------------------------------------------------------
# Locked 8-Term Chebyshev -> Horner ln(P_sat_w(T_v)) Polynomial (Pa)
# Domain: [275.15, 410.15] K, normalized u = (2*T_v - 685.30) / 135.0 in [-1, 1]
# Verified max relative error on exponentiated P_sat: 4.906e-7 (< 1e-6) vs IAPWS97
# ---------------------------------------------------------------------------
PSAT_T_MIN_K: float = 275.15
PSAT_T_MAX_K: float = 410.15
LN_PSAT_HORNER_COEFFS: tuple[float, ...] = (
    1.03265330816270158e01,
    2.92914769223448390e00,
    -6.61506004622161803e-01,
    1.41430981071319017e-01,
    -2.75661347071012412e-02,
    5.49181551968302983e-03,
    -1.43953289721565603e-03,
    3.52555317306269044e-04,
)

# ---------------------------------------------------------------------------
# Mojo 1.3+ Zero-Copy FFI ABI Contract (Mirrored in docs/ARCHITECTURE.md §4.3)
# ---------------------------------------------------------------------------
FFI_ABI_VERSION: int = 1
MAX_STAGES: int = 12
SIGMA_BEAM_MIN_RAD: float = 0.005
SIGMA_BEAM_MAX_RAD: float = 0.25
WAVE_PHASE_QUADRATURE_POINTS: int = 256

_F8_LE = np.dtype("<f8")


class OpticalTrackingMode(IntEnum):
    """Dome optical axis tracking mode encoded in ``ParamIdx.OPTICAL_TRACKING_MODE``."""

    DIURNAL_TRACKING = 0
    FIXED_ZENITH = 1


class SolverStatusCode(IntEnum):
    """Discrete status codes returned by single diurnal solves and sweep cells."""

    INFEASIBLE_OR_NONCONVERGED = -1
    OK = 0
    DORMANT_OR_BPE_CHOKED = 1


class CondensationRegime(StrEnum):
    """Evaporator/condenser wall condensation regime for Stages 2..N."""

    FILMWISE = "filmwise"
    DROPWISE = "dropwise"

    def u_wall_w_m2_k(self) -> float:
        """Return canonical overall wall HTC ``U_wall`` in ``W/(m^2*K)``."""
        if self is CondensationRegime.FILMWISE:
            return U_WALL_FILMWISE_W_M2_K
        return U_WALL_DROPWISE_W_M2_K


class ScalingStatus(StrEnum):
    """Retrograde ``CaSO4`` scaling margin status classification."""

    SAFE = "SAFE"
    WARNING = "WARNING"
    CRITICAL_GYPSUM_SCALE = "CRITICAL_GYPSUM_SCALE"


class ParamIdx(IntEnum):
    """Zero-ellipsis index map for the 20-element 1-D ``params_f64`` FFI vector (base SI)."""

    APERTURE_AREA_M2 = 0
    CONCENTRATION_RATIO = 1
    N_STAGES = 2
    U_WALL_W_M2_K = 3
    A_WALL_M2 = 4
    U_HULL_W_M2_K = 5
    A_HULL_M2 = 6
    T_SEA_K = 7
    S_SEA_KG_KG = 8
    T_AMB_K = 9
    RECOVERY_RATIO = 10
    HOLDUP_MASS_1_KG = 11
    U_WIN_W_M2_K = 12
    UA_SHELL_W_K = 13
    TAU_CLEAN = 14
    TAU_SPRAY = 15
    ALPHA_VOL = 16
    SIGMA_BEAM_RAD = 17
    THETA_MAX_RAD = 18
    OPTICAL_TRACKING_MODE = 19


PARAM_VECTOR_LEN: int = len(ParamIdx)


class TelemetryChannelIdx(IntEnum):
    """Row index map for the 8 time-series channels (length ``K`` each) in ``out_telemetry_f64``."""

    T_K_1 = 0
    S_1_KG_KG = 1
    M_DOT_DISTILLATE_TOTAL_KG_S = 2
    Q_SOLAR_W = 3
    Q_LOSS_1_W = 4
    Q_HULL_W = 5
    MIN_SCALING_MARGIN_K = 6
    STEP_STATUS_CODE = 7


TELEMETRY_CHANNEL_COUNT: int = len(TelemetryChannelIdx)


class SummaryIdx(IntEnum):
    """Scalar summary, exergy & residual slots at ``out_telemetry_f64[8*K : 8*K+14]``."""

    M_DISTILLATE_TOTAL_KG = 0
    GOR = 1
    T_K_1_PEAK = 2
    S_MAX_KG_KG = 3
    MIN_SCALING_MARGIN_K = 4
    Q_SOLAR_TOTAL_J = 5
    Q_HULL_TOTAL_J = 6
    Q_LOSS_1_TOTAL_J = 7
    EXERGY_THERMAL_IN_TOTAL_J = 8
    RESIDUAL_WATER_MASS = 9
    RESIDUAL_SALT_MASS = 10
    RESIDUAL_ENERGY = 11
    SOLVER_STATUS_CODE = 12
    FFI_ABI_VERSION_ECHO = 13


SUMMARY_VECTOR_LEN: int = len(SummaryIdx)


class StageProfileFieldIdx(IntEnum):
    """Field index map for per-stage ``(6, MAX_STAGES)`` block at ``out_telemetry_f64[8*K+14:]``."""

    STAGE_T_K_PEAK = 0
    STAGE_T_V_PEAK = 1
    STAGE_BPE_PEAK_K = 2
    STAGE_SALINITY_PEAK_KG_KG = 3
    STAGE_MIN_SCALING_MARGIN_K = 4
    STAGE_M_DISTILLATE_KG = 5


STAGE_PROFILE_FIELD_COUNT: int = len(StageProfileFieldIdx)
STAGE_PROFILE_VECTOR_LEN: int = STAGE_PROFILE_FIELD_COUNT * MAX_STAGES


def telemetry_buffer_len(num_steps: int) -> int:
    """Return exact required 1-D length of ``out_telemetry_f64`` (``8 * K + 86``)."""
    if num_steps < 2:
        raise ValueError(f"num_steps must be >= 2, got {num_steps}")
    return (
        TELEMETRY_CHANNEL_COUNT * num_steps
        + SUMMARY_VECTOR_LEN
        + STAGE_PROFILE_VECTOR_LEN
    )


class SweepPlaneIdx(IntEnum):
    """Plane index map for flat ``out_grid_f64`` reshaped to ``(5, n_stages, n_conc)``."""

    M_DISTILLATE_KG = 0
    GOR = 1
    T_K_1_PEAK = 2
    MIN_SCALING_MARGIN_K = 3
    CELL_STATUS_CODE = 4


SWEEP_PLANE_COUNT: int = len(SweepPlaneIdx)


# ---------------------------------------------------------------------------
# Strict FFI Parameter Vector Validator (docs/ARCHITECTURE.md §4.2 & §4.3)
# ---------------------------------------------------------------------------
_PARAM_INCLUSIVE_BOUNDS: tuple[tuple[ParamIdx, float, float], ...] = (
    (ParamIdx.APERTURE_AREA_M2, 0.25, 25.0),
    (ParamIdx.CONCENTRATION_RATIO, 1.0, 15.0),
    (ParamIdx.U_WALL_W_M2_K, 500.0, 10000.0),
    (ParamIdx.A_WALL_M2, 0.005, 20.0),
    (ParamIdx.U_HULL_W_M2_K, 500.0, 12000.0),
    (ParamIdx.A_HULL_M2, 0.010, 40.0),
    (ParamIdx.T_SEA_K, 278.15, 313.15),
    (ParamIdx.S_SEA_KG_KG, 0.0, 0.060),
    (ParamIdx.T_AMB_K, 273.15, 323.15),
    (ParamIdx.RECOVERY_RATIO, 0.10, 0.65),
    (ParamIdx.HOLDUP_MASS_1_KG, 1.0, 500.0),
    (ParamIdx.U_WIN_W_M2_K, 0.0, 50.0),
    (ParamIdx.UA_SHELL_W_K, 0.0, 50.0),
    (ParamIdx.TAU_SPRAY, 0.50, 1.0),
    (ParamIdx.SIGMA_BEAM_RAD, SIGMA_BEAM_MIN_RAD, SIGMA_BEAM_MAX_RAD),
    (ParamIdx.THETA_MAX_RAD, 0.0, 0.785),
)


def validate_params_f64(params_f64: NDArray[np.float64]) -> None:
    """Validate a packed 20-element base-SI ``params_f64`` FFI vector.

    Enforces dtype (``<f8``), 1-D C-contiguity, exact length ``20``, finiteness,
    all domain bounds from ``docs/ARCHITECTURE.md`` §4.3 Table A, and integer
    encoding tolerances (``< 1e-9``) for ``N_STAGES`` and
    ``OPTICAL_TRACKING_MODE``.
    """
    if not isinstance(params_f64, np.ndarray):
        raise TypeError(f"params_f64 must be a numpy.ndarray, got {type(params_f64).__name__}")
    if params_f64.ndim != 1 or params_f64.shape != (PARAM_VECTOR_LEN,):
        raise ValueError(
            f"params_f64 must have shape ({PARAM_VECTOR_LEN},), got {params_f64.shape}"
        )
    if params_f64.dtype != _F8_LE:
        raise ValueError(f"params_f64 must have dtype '<f8', got {params_f64.dtype!r}")
    if not params_f64.flags.c_contiguous:
        raise ValueError("params_f64 must be C-contiguous")
    if not bool(np.all(np.isfinite(params_f64))):
        raise ValueError("params_f64 contains non-finite values (NaN or Inf)")

    for idx, lo, hi in _PARAM_INCLUSIVE_BOUNDS:
        val = float(params_f64[int(idx)])
        if val < lo or val > hi:
            raise ValueError(f"params_f64[{idx.name}]={val} outside [{lo}, {hi}]")

    for idx in (ParamIdx.TAU_CLEAN, ParamIdx.ALPHA_VOL):
        val = float(params_f64[int(idx)])
        if val <= 0.0 or val > 1.0:
            raise ValueError(f"params_f64[{idx.name}]={val} outside (0.0, 1.0]")

    n_stages_f = float(params_f64[int(ParamIdx.N_STAGES)])
    n_stages_i = round(n_stages_f)
    if abs(n_stages_f - n_stages_i) >= 1.0e-9 or not (1 <= n_stages_i <= MAX_STAGES):
        raise ValueError(
            f"params_f64[N_STAGES]={n_stages_f} must be an integer in 1..{MAX_STAGES}"
        )

    mode_f = float(params_f64[int(ParamIdx.OPTICAL_TRACKING_MODE)])
    mode_i = round(mode_f)
    if abs(mode_f - mode_i) >= 1.0e-9 or mode_i not in (0, 1):
        raise ValueError(
            f"params_f64[OPTICAL_TRACKING_MODE]={mode_f} must be integer 0 or 1"
        )


# ---------------------------------------------------------------------------
# Strict Base-SI Pydantic v2 Domain Models
# ---------------------------------------------------------------------------
class HydrodynamicROM(BaseModel):
    """Schema for drop-in ``rom_hydrodynamics.json`` wave-pitch RAO tables."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: int = Field(default=1, ge=1)
    description: str = ""
    t_n_pitch_s: float = Field(..., gt=0.0, allow_inf_nan=False)
    damping_zeta: float = Field(..., ge=0.05, le=0.80, allow_inf_nan=False)
    period_grid_s: tuple[float, ...]
    rao_pitch: tuple[float, ...]

    @model_validator(mode="after")
    def _validate_grid(self) -> HydrodynamicROM:
        if len(self.period_grid_s) < 2:
            raise ValueError("period_grid_s must contain at least 2 period points")
        if len(self.rao_pitch) != len(self.period_grid_s):
            raise ValueError(
                "rao_pitch length must match period_grid_s length "
                f"({len(self.rao_pitch)} != {len(self.period_grid_s)})"
            )
        prev_t = 0.0
        for i, t_p in enumerate(self.period_grid_s):
            if not math.isfinite(t_p) or t_p <= 0.0:
                raise ValueError(f"period_grid_s[{i}]={t_p} must be finite and > 0")
            if i > 0 and t_p <= prev_t:
                raise ValueError(
                    "period_grid_s must be strictly monotonically increasing "
                    f"(period_grid_s[{i}]={t_p} <= period_grid_s[{i - 1}]={prev_t})"
                )
            prev_t = t_p
        for i, rao in enumerate(self.rao_pitch):
            if not math.isfinite(rao) or rao < 0.0:
                raise ValueError(f"rao_pitch[{i}]={rao} must be finite and >= 0")
        return self

    def interpolate_rao(self, tp_s: float) -> float:
        """Linearly interpolate dimensionless pitch RAO at wave peak period ``tp_s`` [s]."""
        if not math.isfinite(tp_s) or tp_s <= 0.0:
            raise ValueError(f"tp_s must be finite and > 0, got {tp_s}")
        return float(np.interp(tp_s, self.period_grid_s, self.rao_pitch))


class SimulationConfig(BaseModel):
    """Complete base-SI configuration for a 24-hour Tribikos MED buoy simulation.

    Default values match the frozen San Diego Clear Summer compact spar-buoy
    baseline in ``PHYSICS_SPEC.md`` §5.3 (with ``hs_m=0.0`` calm-sea default).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Core 20-parameter FFI inputs (docs/ARCHITECTURE.md §4.3 Table A)
    aperture_area_m2: float = Field(default=2.0, ge=0.25, le=25.0, allow_inf_nan=False)
    concentration_ratio: float = Field(default=5.0, ge=1.0, le=15.0, allow_inf_nan=False)
    n_stages: int = Field(default=6, ge=1, le=MAX_STAGES)
    u_wall_w_m2_k: float = Field(
        default=U_WALL_DROPWISE_W_M2_K, ge=500.0, le=10000.0, allow_inf_nan=False
    )
    a_wall_m2: float = Field(default=0.020, ge=0.005, le=20.0, allow_inf_nan=False)
    u_hull_0_w_m2_k: float = Field(default=2500.0, ge=500.0, le=12000.0, allow_inf_nan=False)
    k_wave_hull: float = Field(default=1200.0, ge=0.0, le=10000.0, allow_inf_nan=False)
    u_hull_override_w_m2_k: float | None = Field(
        default=None, ge=500.0, le=12000.0, allow_inf_nan=False
    )
    a_hull_m2: float = Field(default=0.050, ge=0.010, le=40.0, allow_inf_nan=False)
    t_sea_k: float = Field(default=293.15, ge=278.15, le=313.15, allow_inf_nan=False)
    s_sea_kg_kg: float = Field(default=S_STD_KG_PER_KG, ge=0.0, le=0.060, allow_inf_nan=False)
    t_amb_k: float = Field(default=293.15, ge=273.15, le=323.15, allow_inf_nan=False)
    recovery_ratio: float = Field(default=0.45, ge=0.10, le=0.65, allow_inf_nan=False)
    holdup_mass_1_kg: float = Field(default=12.0, ge=1.0, le=500.0, allow_inf_nan=False)
    u_win_w_m2_k: float = Field(default=6.0, ge=0.0, le=50.0, allow_inf_nan=False)
    ua_shell_w_k: float = Field(default=0.80, ge=0.0, le=50.0, allow_inf_nan=False)
    tau_clean: float = Field(default=0.92, gt=0.0, le=1.0, allow_inf_nan=False)
    tau_spray: float = Field(default=0.95, ge=0.50, le=1.0, allow_inf_nan=False)
    alpha_vol: float = Field(default=0.96, gt=0.0, le=1.0, allow_inf_nan=False)
    sigma_beam_rad: float = Field(
        default=0.020, ge=SIGMA_BEAM_MIN_RAD, le=SIGMA_BEAM_MAX_RAD, allow_inf_nan=False
    )

    # Wave & hydrodynamics forcing inputs
    hs_m: float = Field(default=0.0, ge=0.0, le=15.0, allow_inf_nan=False)
    tp_s: float = Field(default=10.0, gt=0.0, le=30.0, allow_inf_nan=False)
    damping_zeta: float = Field(default=0.35, ge=0.05, le=0.80, allow_inf_nan=False)
    t_n_pitch_s: float = Field(default=14.0, gt=0.0, le=60.0, allow_inf_nan=False)
    theta_max_override_rad: float | None = Field(
        default=None, ge=0.0, le=0.785, allow_inf_nan=False
    )

    # Optical tracking & diurnal solar trajectory inputs
    optical_tracking_mode: OpticalTrackingMode = OpticalTrackingMode.DIURNAL_TRACKING
    latitude_deg: float = Field(default=32.7157, ge=-90.0, le=90.0, allow_inf_nan=False)
    day_of_year: int = Field(default=172, ge=1, le=365)
    peak_dni_w_m2: float = Field(default=950.0, ge=0.0, le=1500.0, allow_inf_nan=False)
    peak_dhi_w_m2: float = Field(default=110.0, ge=0.0, le=1000.0, allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def _default_t_amb_to_t_sea(cls, data: Any) -> Any:
        """Default ambient air temperature ``t_amb_k`` to ``t_sea_k`` when omitted."""
        if isinstance(data, dict) and "t_amb_k" not in data and "t_sea_k" in data:
            copied = dict(data)
            copied["t_amb_k"] = data["t_sea_k"]
            return copied
        return data

    def to_params_f64(self, u_hull_eff: float, theta_max_rad: float) -> NDArray[np.float64]:
        """Pack configuration and resolved wave scalars into a validated ``params_f64`` vector."""
        params = np.empty(PARAM_VECTOR_LEN, dtype=_F8_LE)
        params[int(ParamIdx.APERTURE_AREA_M2)] = self.aperture_area_m2
        params[int(ParamIdx.CONCENTRATION_RATIO)] = self.concentration_ratio
        params[int(ParamIdx.N_STAGES)] = float(self.n_stages)
        params[int(ParamIdx.U_WALL_W_M2_K)] = self.u_wall_w_m2_k
        params[int(ParamIdx.A_WALL_M2)] = self.a_wall_m2
        params[int(ParamIdx.U_HULL_W_M2_K)] = float(u_hull_eff)
        params[int(ParamIdx.A_HULL_M2)] = self.a_hull_m2
        params[int(ParamIdx.T_SEA_K)] = self.t_sea_k
        params[int(ParamIdx.S_SEA_KG_KG)] = self.s_sea_kg_kg
        params[int(ParamIdx.T_AMB_K)] = self.t_amb_k
        params[int(ParamIdx.RECOVERY_RATIO)] = self.recovery_ratio
        params[int(ParamIdx.HOLDUP_MASS_1_KG)] = self.holdup_mass_1_kg
        params[int(ParamIdx.U_WIN_W_M2_K)] = self.u_win_w_m2_k
        params[int(ParamIdx.UA_SHELL_W_K)] = self.ua_shell_w_k
        params[int(ParamIdx.TAU_CLEAN)] = self.tau_clean
        params[int(ParamIdx.TAU_SPRAY)] = self.tau_spray
        params[int(ParamIdx.ALPHA_VOL)] = self.alpha_vol
        params[int(ParamIdx.SIGMA_BEAM_RAD)] = self.sigma_beam_rad
        params[int(ParamIdx.THETA_MAX_RAD)] = float(theta_max_rad)
        params[int(ParamIdx.OPTICAL_TRACKING_MODE)] = float(int(self.optical_tracking_mode))
        validate_params_f64(params)
        return params

    @staticmethod
    def validate_params_f64(params_f64: NDArray[np.float64]) -> None:
        """Validate a 20-element base-SI ``params_f64`` array against FFI ABI v1 bounds."""
        validate_params_f64(params_f64)


class StageProfileEntry(BaseModel):
    """Peak-production snapshot and 24-hour yield telemetry for one MED stage (base SI)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage_index: int = Field(..., ge=1, le=MAX_STAGES)
    t_k_peak: float = Field(..., allow_inf_nan=False)
    t_v_peak: float = Field(..., allow_inf_nan=False)
    bpe_peak_k: float = Field(..., allow_inf_nan=False)
    salinity_peak_kg_kg: float = Field(..., allow_inf_nan=False)
    min_scaling_margin_k: float = Field(..., allow_inf_nan=False)
    m_distillate_kg: float = Field(..., allow_inf_nan=False)


class DiurnalSummary(BaseModel):
    """14-slot scalar summary, exergy, conservation residual, and status contract (base SI)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    m_distillate_total_kg: float = Field(..., allow_inf_nan=False)
    gor: float = Field(..., allow_inf_nan=False)
    t_k_1_peak: float = Field(..., allow_inf_nan=False)
    s_max_kg_kg: float = Field(..., allow_inf_nan=False)
    min_scaling_margin_k: float = Field(..., allow_inf_nan=False)
    q_solar_total_j: float = Field(..., allow_inf_nan=False)
    q_hull_total_j: float = Field(..., allow_inf_nan=False)
    q_loss_1_total_j: float = Field(..., allow_inf_nan=False)
    exergy_thermal_in_total_j: float = Field(..., allow_inf_nan=False)
    residual_water_mass: float = Field(..., allow_inf_nan=False)
    residual_salt_mass: float = Field(..., allow_inf_nan=False)
    residual_energy: float = Field(..., allow_inf_nan=False)
    solver_status_code: SolverStatusCode
    ffi_abi_version_echo: int = Field(default=FFI_ABI_VERSION)


@dataclass(frozen=True, slots=True)
class EnergyExergyDiagnostics:
    """Extended First-Law energy split and scoped Second-Law diagnostics (base SI).

    Populated by the Python reference oracle (and derivable from API telemetry)
    per ``PHYSICS_SPEC.md`` §4.4. ``exergy_unalloc_j`` is strictly signed
    (no ``max(0, ...)`` clamp).
    """

    e_ap_inc_j: float
    e_loss_opt_j: float
    delta_h_streams_net_j: float
    delta_h_1_j: float
    exergy_thermal_in_j: float
    exergy_loss_1_j: float
    w_rev_bench_j: float
    exergy_unalloc_j: float
    k_peak: int


@dataclass(frozen=True, slots=True)
class DiurnalResult:
    """Structured base-SI output from a 24-hour diurnal MED simulation.

    Maps 1-to-1 onto the flat ``out_telemetry_f64`` buffer of length ``8*K + 86``
    defined in ``docs/ARCHITECTURE.md`` §4.3.
    """

    t_k_1: NDArray[np.float64]
    s_1_kg_kg: NDArray[np.float64]
    m_dot_distillate_total_kg_s: NDArray[np.float64]
    q_solar_w: NDArray[np.float64]
    q_loss_1_w: NDArray[np.float64]
    q_hull_w: NDArray[np.float64]
    min_scaling_margin_k: NDArray[np.float64]
    step_status_code: NDArray[np.float64]
    summary: DiurnalSummary
    stage_profiles: tuple[StageProfileEntry, ...]
    time_s: NDArray[np.float64] | None = None
    diagnostics: EnergyExergyDiagnostics | None = None

    @property
    def num_steps(self) -> int:
        """Return number of discrete diurnal telemetry samples ``K``."""
        return int(self.t_k_1.shape[0])

    def to_telemetry_buffer(self) -> NDArray[np.float64]:
        """Serialize this result into a contiguous ``<f8`` buffer of length ``8*K + 86``."""
        return pack_telemetry_buffer(self)

    @classmethod
    def from_telemetry_buffer(
        cls,
        buf: NDArray[np.float64],
        num_steps: int,
        *,
        n_stages: int | None = None,
    ) -> DiurnalResult:
        """Deserialize a contiguous ``<f8`` buffer of length ``8*K + 86``."""
        return unpack_telemetry_buffer(buf, num_steps, n_stages=n_stages)


def pack_telemetry_buffer(result: DiurnalResult) -> NDArray[np.float64]:
    """Pack a ``DiurnalResult`` into a flat ``<f8`` FFI telemetry buffer (``8*K + 86``)."""
    channels: tuple[tuple[TelemetryChannelIdx, NDArray[np.float64]], ...] = (
        (TelemetryChannelIdx.T_K_1, result.t_k_1),
        (TelemetryChannelIdx.S_1_KG_KG, result.s_1_kg_kg),
        (
            TelemetryChannelIdx.M_DOT_DISTILLATE_TOTAL_KG_S,
            result.m_dot_distillate_total_kg_s,
        ),
        (TelemetryChannelIdx.Q_SOLAR_W, result.q_solar_w),
        (TelemetryChannelIdx.Q_LOSS_1_W, result.q_loss_1_w),
        (TelemetryChannelIdx.Q_HULL_W, result.q_hull_w),
        (TelemetryChannelIdx.MIN_SCALING_MARGIN_K, result.min_scaling_margin_k),
        (TelemetryChannelIdx.STEP_STATUS_CODE, result.step_status_code),
    )
    num_steps = result.num_steps
    total_len = telemetry_buffer_len(num_steps)
    buf = np.zeros(total_len, dtype=_F8_LE)

    for ch_idx, arr in channels:
        arr_f8 = np.asarray(arr, dtype=_F8_LE)
        if arr_f8.ndim != 1 or arr_f8.shape != (num_steps,):
            raise ValueError(
                f"Channel {ch_idx.name} must have shape ({num_steps},), got {arr_f8.shape}"
            )
        start = int(ch_idx) * num_steps
        buf[start : start + num_steps] = arr_f8

    base_sum = TELEMETRY_CHANNEL_COUNT * num_steps
    s = result.summary
    buf[base_sum + int(SummaryIdx.M_DISTILLATE_TOTAL_KG)] = s.m_distillate_total_kg
    buf[base_sum + int(SummaryIdx.GOR)] = s.gor
    buf[base_sum + int(SummaryIdx.T_K_1_PEAK)] = s.t_k_1_peak
    buf[base_sum + int(SummaryIdx.S_MAX_KG_KG)] = s.s_max_kg_kg
    buf[base_sum + int(SummaryIdx.MIN_SCALING_MARGIN_K)] = s.min_scaling_margin_k
    buf[base_sum + int(SummaryIdx.Q_SOLAR_TOTAL_J)] = s.q_solar_total_j
    buf[base_sum + int(SummaryIdx.Q_HULL_TOTAL_J)] = s.q_hull_total_j
    buf[base_sum + int(SummaryIdx.Q_LOSS_1_TOTAL_J)] = s.q_loss_1_total_j
    buf[base_sum + int(SummaryIdx.EXERGY_THERMAL_IN_TOTAL_J)] = s.exergy_thermal_in_total_j
    buf[base_sum + int(SummaryIdx.RESIDUAL_WATER_MASS)] = s.residual_water_mass
    buf[base_sum + int(SummaryIdx.RESIDUAL_SALT_MASS)] = s.residual_salt_mass
    buf[base_sum + int(SummaryIdx.RESIDUAL_ENERGY)] = s.residual_energy
    buf[base_sum + int(SummaryIdx.SOLVER_STATUS_CODE)] = float(int(s.solver_status_code))
    buf[base_sum + int(SummaryIdx.FFI_ABI_VERSION_ECHO)] = float(s.ffi_abi_version_echo)

    if len(result.stage_profiles) > MAX_STAGES:
        raise ValueError(
            f"stage_profiles length {len(result.stage_profiles)} exceeds MAX_STAGES={MAX_STAGES}"
        )

    base_stg = base_sum + SUMMARY_VECTOR_LEN
    for expected_idx, entry in enumerate(result.stage_profiles, start=1):
        if entry.stage_index != expected_idx:
            raise ValueError(
                f"stage_profiles must be ordered 1..N; got stage_index={entry.stage_index} "
                f"at position {expected_idx}"
            )
        slot = expected_idx - 1
        buf[base_stg + int(StageProfileFieldIdx.STAGE_T_K_PEAK) * MAX_STAGES + slot] = (
            entry.t_k_peak
        )
        buf[base_stg + int(StageProfileFieldIdx.STAGE_T_V_PEAK) * MAX_STAGES + slot] = (
            entry.t_v_peak
        )
        buf[base_stg + int(StageProfileFieldIdx.STAGE_BPE_PEAK_K) * MAX_STAGES + slot] = (
            entry.bpe_peak_k
        )
        buf[
            base_stg + int(StageProfileFieldIdx.STAGE_SALINITY_PEAK_KG_KG) * MAX_STAGES + slot
        ] = entry.salinity_peak_kg_kg
        buf[
            base_stg + int(StageProfileFieldIdx.STAGE_MIN_SCALING_MARGIN_K) * MAX_STAGES + slot
        ] = entry.min_scaling_margin_k
        buf[base_stg + int(StageProfileFieldIdx.STAGE_M_DISTILLATE_KG) * MAX_STAGES + slot] = (
            entry.m_distillate_kg
        )

    return buf


def unpack_telemetry_buffer(
    buf: NDArray[np.float64],
    num_steps: int,
    *,
    n_stages: int | None = None,
) -> DiurnalResult:
    """Unpack a flat ``<f8`` FFI telemetry buffer (``8*K + 86``) into ``DiurnalResult``."""
    expected_len = telemetry_buffer_len(num_steps)
    if not isinstance(buf, np.ndarray):
        raise TypeError(f"buf must be a numpy.ndarray, got {type(buf).__name__}")
    if buf.ndim != 1 or buf.shape != (expected_len,):
        raise ValueError(f"buf must have shape ({expected_len},), got {buf.shape}")
    if buf.dtype != _F8_LE:
        raise ValueError(f"buf must have dtype '<f8', got {buf.dtype!r}")
    if not buf.flags.c_contiguous:
        raise ValueError("buf must be C-contiguous")

    def _channel(ch: TelemetryChannelIdx) -> NDArray[np.float64]:
        start = int(ch) * num_steps
        return np.array(buf[start : start + num_steps], dtype=_F8_LE, copy=True)

    base_sum = TELEMETRY_CHANNEL_COUNT * num_steps
    abi_echo_f = float(buf[base_sum + int(SummaryIdx.FFI_ABI_VERSION_ECHO)])
    abi_echo_i = round(abi_echo_f)
    if abs(abi_echo_f - abi_echo_i) >= 1.0e-9 or abi_echo_i != FFI_ABI_VERSION:
        raise ValueError(
            f"FFI ABI version mismatch: expected {FFI_ABI_VERSION}, got {abi_echo_f}"
        )

    status_f = float(buf[base_sum + int(SummaryIdx.SOLVER_STATUS_CODE)])
    status_i = round(status_f)
    if abs(status_f - status_i) >= 1.0e-9 or status_i not in (-1, 0, 1):
        raise ValueError(f"Invalid SOLVER_STATUS_CODE in telemetry buffer: {status_f}")

    summary = DiurnalSummary(
        m_distillate_total_kg=float(buf[base_sum + int(SummaryIdx.M_DISTILLATE_TOTAL_KG)]),
        gor=float(buf[base_sum + int(SummaryIdx.GOR)]),
        t_k_1_peak=float(buf[base_sum + int(SummaryIdx.T_K_1_PEAK)]),
        s_max_kg_kg=float(buf[base_sum + int(SummaryIdx.S_MAX_KG_KG)]),
        min_scaling_margin_k=float(buf[base_sum + int(SummaryIdx.MIN_SCALING_MARGIN_K)]),
        q_solar_total_j=float(buf[base_sum + int(SummaryIdx.Q_SOLAR_TOTAL_J)]),
        q_hull_total_j=float(buf[base_sum + int(SummaryIdx.Q_HULL_TOTAL_J)]),
        q_loss_1_total_j=float(buf[base_sum + int(SummaryIdx.Q_LOSS_1_TOTAL_J)]),
        exergy_thermal_in_total_j=float(
            buf[base_sum + int(SummaryIdx.EXERGY_THERMAL_IN_TOTAL_J)]
        ),
        residual_water_mass=float(buf[base_sum + int(SummaryIdx.RESIDUAL_WATER_MASS)]),
        residual_salt_mass=float(buf[base_sum + int(SummaryIdx.RESIDUAL_SALT_MASS)]),
        residual_energy=float(buf[base_sum + int(SummaryIdx.RESIDUAL_ENERGY)]),
        solver_status_code=SolverStatusCode(status_i),
        ffi_abi_version_echo=abi_echo_i,
    )

    base_stg = base_sum + SUMMARY_VECTOR_LEN
    stage_block = buf[base_stg : base_stg + STAGE_PROFILE_VECTOR_LEN].reshape(
        (STAGE_PROFILE_FIELD_COUNT, MAX_STAGES)
    )

    if n_stages is not None:
        if not (1 <= n_stages <= MAX_STAGES):
            raise ValueError(f"n_stages must be in 1..{MAX_STAGES}, got {n_stages}")
        active_stages = n_stages
    else:
        t_k_row = stage_block[int(StageProfileFieldIdx.STAGE_T_K_PEAK)]
        nonzero = np.flatnonzero(t_k_row != 0.0)
        active_stages = int(nonzero[-1]) + 1 if nonzero.size > 0 else 0

    if active_stages < MAX_STAGES:
        unused = stage_block[:, active_stages:]
        if not bool(np.all(unused == 0.0)):
            raise ValueError(
                f"Unused stage profile slots [{active_stages}..{MAX_STAGES - 1}] "
                "must be strictly zero-padded"
            )

    profiles = tuple(
        StageProfileEntry(
            stage_index=slot + 1,
            t_k_peak=float(stage_block[int(StageProfileFieldIdx.STAGE_T_K_PEAK), slot]),
            t_v_peak=float(stage_block[int(StageProfileFieldIdx.STAGE_T_V_PEAK), slot]),
            bpe_peak_k=float(stage_block[int(StageProfileFieldIdx.STAGE_BPE_PEAK_K), slot]),
            salinity_peak_kg_kg=float(
                stage_block[int(StageProfileFieldIdx.STAGE_SALINITY_PEAK_KG_KG), slot]
            ),
            min_scaling_margin_k=float(
                stage_block[int(StageProfileFieldIdx.STAGE_MIN_SCALING_MARGIN_K), slot]
            ),
            m_distillate_kg=float(
                stage_block[int(StageProfileFieldIdx.STAGE_M_DISTILLATE_KG), slot]
            ),
        )
        for slot in range(active_stages)
    )

    return DiurnalResult(
        t_k_1=_channel(TelemetryChannelIdx.T_K_1),
        s_1_kg_kg=_channel(TelemetryChannelIdx.S_1_KG_KG),
        m_dot_distillate_total_kg_s=_channel(TelemetryChannelIdx.M_DOT_DISTILLATE_TOTAL_KG_S),
        q_solar_w=_channel(TelemetryChannelIdx.Q_SOLAR_W),
        q_loss_1_w=_channel(TelemetryChannelIdx.Q_LOSS_1_W),
        q_hull_w=_channel(TelemetryChannelIdx.Q_HULL_W),
        min_scaling_margin_k=_channel(TelemetryChannelIdx.MIN_SCALING_MARGIN_K),
        step_status_code=_channel(TelemetryChannelIdx.STEP_STATUS_CODE),
        summary=summary,
        stage_profiles=profiles,
    )


__all__ = [
    "T_REF_K",
    "S_STD_KG_PER_KG",
    "G_M_PER_S2",
    "SIGMA_SB_W_PER_M2_K4",
    "CP_VAPOR_J_PER_KG_K",
    "H_FG_REF_J_PER_KG",
    "RHO_DISTILLATE_REF_KG_M3",
    "U_WALL_FILMWISE_W_M2_K",
    "U_WALL_DROPWISE_W_M2_K",
    "PSAT_T_MIN_K",
    "PSAT_T_MAX_K",
    "LN_PSAT_HORNER_COEFFS",
    "FFI_ABI_VERSION",
    "MAX_STAGES",
    "SIGMA_BEAM_MIN_RAD",
    "SIGMA_BEAM_MAX_RAD",
    "WAVE_PHASE_QUADRATURE_POINTS",
    "OpticalTrackingMode",
    "SolverStatusCode",
    "CondensationRegime",
    "ScalingStatus",
    "ParamIdx",
    "PARAM_VECTOR_LEN",
    "TelemetryChannelIdx",
    "TELEMETRY_CHANNEL_COUNT",
    "SummaryIdx",
    "SUMMARY_VECTOR_LEN",
    "StageProfileFieldIdx",
    "STAGE_PROFILE_FIELD_COUNT",
    "STAGE_PROFILE_VECTOR_LEN",
    "telemetry_buffer_len",
    "SweepPlaneIdx",
    "SWEEP_PLANE_COUNT",
    "validate_params_f64",
    "HydrodynamicROM",
    "SimulationConfig",
    "StageProfileEntry",
    "DiurnalSummary",
    "EnergyExergyDiagnostics",
    "DiurnalResult",
    "pack_telemetry_buffer",
    "unpack_telemetry_buffer",
]
