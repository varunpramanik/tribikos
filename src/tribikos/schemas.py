"""Base-SI boundary schema constants and Mojo 1.3+ FFI ABI index contracts.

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

Pydantic v2 request/response models and bounded simulation parameter schemas
will be populated here in Milestones 2 and 3.
"""

from __future__ import annotations

from enum import IntEnum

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


class OpticalTrackingMode(IntEnum):
    """Dome optical axis tracking mode encoded in ``ParamIdx.OPTICAL_TRACKING_MODE``."""

    DIURNAL_TRACKING = 0
    FIXED_ZENITH = 1


class SolverStatusCode(IntEnum):
    """Discrete status codes returned by single diurnal solves and sweep cells."""

    INFEASIBLE_OR_NONCONVERGED = -1
    OK = 0
    DORMANT_OR_BPE_CHOKED = 1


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

__all__ = [
    "T_REF_K",
    "S_STD_KG_PER_KG",
    "G_M_PER_S2",
    "SIGMA_SB_W_PER_M2_K4",
    "CP_VAPOR_J_PER_KG_K",
    "H_FG_REF_J_PER_KG",
    "RHO_DISTILLATE_REF_KG_M3",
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
]
