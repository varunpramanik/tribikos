"""Tribikos — Mojo 1.3.0 AVX2 SIMD Pure-SI Simulation Kernels (`FFI_ABI_VERSION = 1`).

Copyright 2026 Varun Pramanik — Apache License 2.0.

Zero-copy pure-SI CPython extension module compiled to
``src/tribikos/tribikos_kernels.so`` targeting x86-64-v3 Kaby Lake
(256-bit AVX2 + FMA, 0 AVX-512 ``zmm`` instructions) with a capped 2-worker
POSIX ``pthread`` tradespace sweep dispatcher.

Exported CPython entry points (registered in ``PyInit_tribikos_kernels``):
  1. ``solve_diurnal_med_mojo`` (6 ``PythonObject`` args)
  2. ``sweep_tradespace_2d_mojo`` (6 ``PythonObject`` args)
  3. ``integrate_wave_optics_mojo`` (4 ``PythonObject`` args)
"""

from std.algorithm import vectorize
from std.ffi import external_call
from std.math import (
    abs,
    asin,
    clamp,
    cos,
    erf,
    exp,
    isfinite,
    log,
    max,
    min,
    round,
    sin,
    sqrt,
)
from std.memory import bitcast
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import PythonModuleBuilder
from std.python.numpy import from_numpy_array
from std.sys import num_physical_cores

# ---------------------------------------------------------------------------
# Frozen FFI ABI v1 Constants & Index Maps (Mirrored from tribikos/schemas.py)
# ---------------------------------------------------------------------------
comptime FFI_ABI_VERSION: Int = 1
comptime MAX_STAGES: Int = 12
comptime PARAM_VECTOR_LEN: Int = 20
comptime TELEMETRY_CHANNEL_COUNT: Int = 8
comptime SUMMARY_VECTOR_LEN: Int = 14
comptime STAGE_PROFILE_FIELD_COUNT: Int = 6
comptime STAGE_PROFILE_VECTOR_LEN: Int = 72
comptime SWEEP_PLANE_COUNT: Int = 5
comptime WAVE_PHASE_QUADRATURE_POINTS: Int = 256
comptime OPTICS_RAY_QUADRATURE_POINTS: Int = 256
comptime SIMD_F64_WIDTH: Int = 4
# Augmented ODE state padded to 7 * 4 = 28 Float64s for aligned 4-wide AVX2 ops
comptime STATE_CAP: Int = 28

# Locked physical constants (PHYSICS_SPEC.md §1)
comptime T_REF_K: Float64 = 273.15
comptime S_STD_KG_PER_KG: Float64 = 0.035
comptime CP_VAPOR_J_PER_KG_K: Float64 = 1884.0
comptime H_FG_REF_J_PER_KG: Float64 = 2256596.0
comptime PI: Float64 = 3.14159265358979323846264338327950288
comptime INV_SQRT2: Float64 = 0.707106781186547524400844362104849039
comptime INV_SQRT_2PI: Float64 = 0.398942280401432677939946059934381868
comptime INV_PHI: Float64 = 0.618033988749894848204586834365638118

# Locked 8-term Chebyshev -> Horner ln(P_sat_w(T_v)) coefficients on [275.15, 410.15] K
comptime PSAT_T_MIN_K: Float64 = 275.15
comptime PSAT_T_MAX_K: Float64 = 410.15
comptime PSAT_T_SUM_K: Float64 = PSAT_T_MIN_K + PSAT_T_MAX_K
comptime PSAT_T_SPAN_K: Float64 = PSAT_T_MAX_K - PSAT_T_MIN_K
comptime LN_PSAT_C0: Float64 = 1.03265330816270158e01
comptime LN_PSAT_C1: Float64 = 2.92914769223448390e00
comptime LN_PSAT_C2: Float64 = -6.61506004622161803e-01
comptime LN_PSAT_C3: Float64 = 1.41430981071319017e-01
comptime LN_PSAT_C4: Float64 = -2.75661347071012412e-02
comptime LN_PSAT_C5: Float64 = 5.49181551968302983e-03
comptime LN_PSAT_C6: Float64 = -1.43953289721565603e-03
comptime LN_PSAT_C7: Float64 = 3.52555317306269044e-04

# Brine domain & numerical guards (PHYSICS_SPEC.md §§1, 4.2, 4.3)
comptime T_BRINE_MIN_K: Float64 = 278.15
comptime T_BRINE_MAX_K: Float64 = 408.15
comptime S_BRINE_MIN_KG_KG: Float64 = 0.0
comptime S_BRINE_MAX_KG_KG: Float64 = 0.120

comptime T_TRIAL_MIN_K: Float64 = 260.0
comptime T_TRIAL_MAX_K: Float64 = 445.0
comptime S_TRIAL_MIN_KG_KG: Float64 = -1.0e-6
comptime S_TRIAL_MAX_KG_KG: Float64 = 0.155
comptime S_SHOOT_POLY_MAX: Float64 = 0.25

comptime TEMP_INV_LO_K: Float64 = 250.0
comptime TEMP_INV_HI_K: Float64 = 455.0
comptime S_INV_MIN_KG_KG: Float64 = -1.0e-6
comptime S_INV_MAX_KG_KG: Float64 = 0.16

comptime T_BOUNDARY_MARGIN_K: Float64 = 5.0
comptime S_BOUNDARY_MARGIN: Float64 = 0.005
comptime CF_LOG_MIN: Float64 = 0.5

comptime SIGMA_BEAM_MIN_RAD: Float64 = 0.005
comptime SIGMA_BEAM_MAX_RAD: Float64 = 0.25

# ParamIdx (0..19)
comptime P_APERTURE_AREA_M2: Int = 0
comptime P_CONCENTRATION_RATIO: Int = 1
comptime P_N_STAGES: Int = 2
comptime P_U_WALL_W_M2_K: Int = 3
comptime P_A_WALL_M2: Int = 4
comptime P_U_HULL_W_M2_K: Int = 5
comptime P_A_HULL_M2: Int = 6
comptime P_T_SEA_K: Int = 7
comptime P_S_SEA_KG_KG: Int = 8
comptime P_T_AMB_K: Int = 9
comptime P_RECOVERY_RATIO: Int = 10
comptime P_HOLDUP_MASS_1_KG: Int = 11
comptime P_U_WIN_W_M2_K: Int = 12
comptime P_UA_SHELL_W_K: Int = 13
comptime P_TAU_CLEAN: Int = 14
comptime P_TAU_SPRAY: Int = 15
comptime P_ALPHA_VOL: Int = 16
comptime P_SIGMA_BEAM_RAD: Int = 17
comptime P_THETA_MAX_RAD: Int = 18
comptime P_OPTICAL_TRACKING_MODE: Int = 19

# TelemetryChannelIdx (0..7)
comptime CH_T_K_1: Int = 0
comptime CH_S_1_KG_KG: Int = 1
comptime CH_M_DOT_DISTILLATE_TOTAL_KG_S: Int = 2
comptime CH_Q_SOLAR_W: Int = 3
comptime CH_Q_LOSS_1_W: Int = 4
comptime CH_Q_HULL_W: Int = 5
comptime CH_MIN_SCALING_MARGIN_K: Int = 6
comptime CH_STEP_STATUS_CODE: Int = 7

# SummaryIdx (0..13)
comptime SUM_M_DISTILLATE_TOTAL_KG: Int = 0
comptime SUM_GOR: Int = 1
comptime SUM_T_K_1_PEAK: Int = 2
comptime SUM_S_MAX_KG_KG: Int = 3
comptime SUM_MIN_SCALING_MARGIN_K: Int = 4
comptime SUM_Q_SOLAR_TOTAL_J: Int = 5
comptime SUM_Q_HULL_TOTAL_J: Int = 6
comptime SUM_Q_LOSS_1_TOTAL_J: Int = 7
comptime SUM_EXERGY_THERMAL_IN_TOTAL_J: Int = 8
comptime SUM_RESIDUAL_WATER_MASS: Int = 9
comptime SUM_RESIDUAL_SALT_MASS: Int = 10
comptime SUM_RESIDUAL_ENERGY: Int = 11
comptime SUM_SOLVER_STATUS_CODE: Int = 12
comptime SUM_FFI_ABI_VERSION_ECHO: Int = 13

# StageProfileFieldIdx (0..5)
comptime STG_T_K_PEAK: Int = 0
comptime STG_T_V_PEAK: Int = 1
comptime STG_BPE_PEAK_K: Int = 2
comptime STG_SALINITY_PEAK_KG_KG: Int = 3
comptime STG_MIN_SCALING_MARGIN_K: Int = 4
comptime STG_M_DISTILLATE_KG: Int = 5

# SweepPlaneIdx (0..4)
comptime SWEEP_M_DISTILLATE_KG: Int = 0
comptime SWEEP_GOR: Int = 1
comptime SWEEP_T_K_1_PEAK: Int = 2
comptime SWEEP_MIN_SCALING_MARGIN_K: Int = 3
comptime SWEEP_CELL_STATUS_CODE: Int = 4

# SolverStatusCode
comptime STATUS_INFEASIBLE: Int = -1
comptime STATUS_OK: Int = 0
comptime STATUS_DORMANT: Int = 1

# Augmented ODE state vector indices (14 scalars + N stage yields)
comptime Y_M_SALT_1: Int = 0
comptime Y_H_1: Int = 1
comptime Y_M_FEED: Int = 2
comptime Y_M_BRINE_N: Int = 3
comptime Y_M_SALT_OUT: Int = 4
comptime Y_Q_SOLAR: Int = 5
comptime Y_Q_LOSS_1: Int = 6
comptime Y_Q_HULL: Int = 7
comptime Y_H_FEED: Int = 8
comptime Y_H_DIST: Int = 9
comptime Y_H_BRINE_N: Int = 10
comptime Y_XI_IN: Int = 11
comptime Y_XI_LOSS_1: Int = 12
comptime Y_E_AP_INC: Int = 13
comptime Y_STAGE_MD_BASE: Int = 14

# SciPy Dormand-Prince RK45 Butcher tableau & 4th-order dense output P matrix
comptime DP_C2: Float64 = 0.2
comptime DP_C3: Float64 = 0.3
comptime DP_C4: Float64 = 0.8
comptime DP_C5: Float64 = 8.0 / 9.0

comptime DP_A21: Float64 = 1.0 / 5.0
comptime DP_A31: Float64 = 3.0 / 40.0
comptime DP_A32: Float64 = 9.0 / 40.0
comptime DP_A41: Float64 = 44.0 / 45.0
comptime DP_A42: Float64 = -56.0 / 15.0
comptime DP_A43: Float64 = 32.0 / 9.0
comptime DP_A51: Float64 = 19372.0 / 6561.0
comptime DP_A52: Float64 = -25360.0 / 2187.0
comptime DP_A53: Float64 = 64448.0 / 6561.0
comptime DP_A54: Float64 = -212.0 / 729.0
comptime DP_A61: Float64 = 9017.0 / 3168.0
comptime DP_A62: Float64 = -355.0 / 33.0
comptime DP_A63: Float64 = 46732.0 / 5247.0
comptime DP_A64: Float64 = 49.0 / 176.0
comptime DP_A65: Float64 = -5103.0 / 18656.0

comptime DP_B1: Float64 = 35.0 / 384.0
comptime DP_B3: Float64 = 500.0 / 1113.0
comptime DP_B4: Float64 = 125.0 / 192.0
comptime DP_B5: Float64 = -2187.0 / 6784.0
comptime DP_B6: Float64 = 11.0 / 84.0

comptime DP_E1: Float64 = -71.0 / 57600.0
comptime DP_E3: Float64 = 71.0 / 16695.0
comptime DP_E4: Float64 = -71.0 / 1920.0
comptime DP_E5: Float64 = 17253.0 / 339200.0
comptime DP_E6: Float64 = -22.0 / 525.0
comptime DP_E7: Float64 = 1.0 / 40.0

comptime DP_P00: Float64 = 1.0
comptime DP_P01: Float64 = -2.8535800653862835
comptime DP_P02: Float64 = 3.0717434641059005
comptime DP_P03: Float64 = -1.1270175653862835

comptime DP_P21: Float64 = 4.023133379230305
comptime DP_P22: Float64 = -6.249321565289
comptime DP_P23: Float64 = 2.675424484351598

comptime DP_P31: Float64 = -3.7324019615885042
comptime DP_P32: Float64 = 10.068970589843675
comptime DP_P33: Float64 = -5.685526961588504

comptime DP_P41: Float64 = 2.5548038301849423
comptime DP_P42: Float64 = -6.399112377351017
comptime DP_P43: Float64 = 3.5219323679207912

comptime DP_P51: Float64 = -1.3744241142186024
comptime DP_P52: Float64 = 3.272657752246729
comptime DP_P53: Float64 = -1.7672812570757455

comptime DP_P61: Float64 = 1.3824689317781436
comptime DP_P62: Float64 = -3.764937863556287
comptime DP_P63: Float64 = 2.382468931778144

comptime RK45_SAFETY: Float64 = 0.9
comptime RK45_MIN_FACTOR: Float64 = 0.2
comptime RK45_MAX_FACTOR: Float64 = 10.0


# ---------------------------------------------------------------------------
# Section 1: Pure Base-SI Seawater Thermophysical Functions (PHYSICS_SPEC §2)
# ---------------------------------------------------------------------------
@inline(.always)
def bpe_sw(t_k: Float64, s: Float64) -> Float64:
    """Sharqawy Eq. (36) boiling point elevation [K] (T_C in degC, s in kg/kg)."""
    var t_c = t_k - T_REF_K
    var t_c2 = t_c * t_c
    var a = -4.584e-4 * t_c2 + 2.823e-1 * t_c + 17.95
    var b = 1.536e-4 * t_c2 + 5.267e-2 * t_c + 6.56
    return (a * s + b) * s


@inline(.always)
def cp_sw(t_k: Float64, s: Float64) -> Float64:
    """Sharqawy Eq. (9) isobaric specific heat [J/(kg*K)] (T_K in K, S=1000*s g/kg)."""
    var s_g = 1000.0 * s
    var s_g2 = s_g * s_g
    var a_c = 5.328 - 9.76e-2 * s_g + 4.04e-4 * s_g2
    var b_c = -6.913e-3 + 7.351e-4 * s_g - 3.15e-6 * s_g2
    var c_c = 9.6e-6 - 1.927e-6 * s_g + 8.23e-9 * s_g2
    var d_c = 2.5e-9 + 1.666e-9 * s_g - 7.125e-12 * s_g2
    return 1000.0 * (((d_c * t_k + c_c) * t_k + b_c) * t_k + a_c)


@inline(.always)
def h_sw(t_k: Float64, s: Float64) -> Float64:
    """Exact analytical quartic integral of cp_sw from T_REF_K = 273.15 K [J/kg]."""
    var s_g = 1000.0 * s
    var s_g2 = s_g * s_g
    var a_c = 5.328 - 9.76e-2 * s_g + 4.04e-4 * s_g2
    var b_c = -6.913e-3 + 7.351e-4 * s_g - 3.15e-6 * s_g2
    var c_c = 9.6e-6 - 1.927e-6 * s_g + 8.23e-9 * s_g2
    var d_c = 2.5e-9 + 1.666e-9 * s_g - 7.125e-12 * s_g2
    var t0 = T_REF_K
    var t1 = t_k
    var dt = t1 - t0
    var t_sum = t1 + t0
    return 1000.0 * dt * (
        a_c
        + 0.5 * b_c * t_sum
        + (c_c / 3.0) * (t1 * t1 + t1 * t0 + t0 * t0)
        + 0.25 * d_c * t_sum * (t1 * t1 + t0 * t0)
    )


@inline(.always)
def h_f_w(t_k: Float64) -> Float64:
    """Pure liquid water specific enthalpy h_{f,w}(T_K) = h_sw(T_K, 0.0) [J/kg]."""
    var t0 = T_REF_K
    var t1 = t_k
    var dt = t1 - t0
    var t_sum = t1 + t0
    return 1000.0 * dt * (
        5.328
        + (0.5 * -6.913e-3) * t_sum
        + (9.6e-6 / 3.0) * (t1 * t1 + t1 * t0 + t0 * t0)
        + (0.25 * 2.5e-9) * t_sum * (t1 * t1 + t0 * t0)
    )


@inline(.always)
def _stage_thermo_simd4(
    t_k: SIMD[DType.float64, SIMD_F64_WIDTH],
    s: SIMD[DType.float64, SIMD_F64_WIDTH],
) -> Tuple[
    SIMD[DType.float64, SIMD_F64_WIDTH],
    SIMD[DType.float64, SIMD_F64_WIDTH],
    SIMD[DType.float64, SIMD_F64_WIDTH],
    SIMD[DType.float64, SIMD_F64_WIDTH],
    SIMD[DType.float64, SIMD_F64_WIDTH],
]:
    """Compute (bpe, t_v, h_liq, latent, h_vap) for 4 MED stages in AVX2 ymm."""
    comptime V = SIMD[DType.float64, SIMD_F64_WIDTH]
    comptime v_tref = V(T_REF_K)
    comptime v_tref2 = V(T_REF_K * T_REF_K)

    # BPE (Sharqawy Eq. 36)
    var t_c = t_k - v_tref
    var t_c2 = t_c * t_c
    var a_bpe = V(-4.584e-4) * t_c2 + V(2.823e-1) * t_c + V(17.95)
    var b_bpe = V(1.536e-4) * t_c2 + V(5.267e-2) * t_c + V(6.56)
    var bpe = (a_bpe * s + b_bpe) * s
    var t_v = t_k - bpe

    # Liquid seawater enthalpy h_sw(t_k, s)
    var s_g = V(1000.0) * s
    var s_g2 = s_g * s_g
    var a_c = V(5.328) - V(9.76e-2) * s_g + V(4.04e-4) * s_g2
    var b_c = V(-6.913e-3) + V(7.351e-4) * s_g - V(3.15e-6) * s_g2
    var c_c = V(9.6e-6) - V(1.927e-6) * s_g + V(8.23e-9) * s_g2
    var d_c = V(2.5e-9) + V(1.666e-9) * s_g - V(7.125e-12) * s_g2
    var dt = t_k - v_tref
    var t_sum = t_k + v_tref
    var t1_sq = t_k * t_k
    var h_liq = V(1000.0) * dt * (
        a_c
        + V(0.5) * b_c * t_sum
        + (c_c * V(1.0 / 3.0)) * (t1_sq + t_k * v_tref + v_tref2)
        + V(0.25) * d_c * t_sum * (t1_sq + v_tref2)
    )

    # Pure-water latent heat h_fg_w(t_v) + BPE superheat
    var tv_c = t_v - v_tref
    var tv_c2 = tv_c * tv_c
    var tv_c3 = tv_c2 * tv_c
    var tv_c4 = tv_c2 * tv_c2
    var h_fg = (
        V(2.501e6)
        - V(2.369e3) * tv_c
        + V(2.678e-1) * tv_c2
        - V(8.103e-3) * tv_c3
        - V(2.079e-5) * tv_c4
    )
    var latent = h_fg + V(CP_VAPOR_J_PER_KG_K) * bpe

    # Pure liquid distillate enthalpy h_f_w(t_v)
    var tv_sum = t_v + v_tref
    var tv_sq = t_v * t_v
    var h_fw = V(1000.0) * tv_c * (
        V(5.328)
        + V(0.5 * -6.913e-3) * tv_sum
        + V(9.6e-6 / 3.0) * (tv_sq + t_v * v_tref + v_tref2)
        + V(0.25 * 2.5e-9) * tv_sum * (tv_sq + v_tref2)
    )
    var h_vap = h_fw + latent
    return (bpe, t_v, h_liq, latent, h_vap)


@inline(.always)
def h_fg_w(t_k: Float64) -> Float64:
    """Sharqawy Eq. (54) pure-water latent heat [J/kg] (T_C in degC)."""
    var t_c = t_k - T_REF_K
    var t_c2 = t_c * t_c
    var t_c3 = t_c2 * t_c
    var t_c4 = t_c2 * t_c2
    return (
        2.501e6
        - 2.369e3 * t_c
        + 2.678e-1 * t_c2
        - 8.103e-3 * t_c3
        - 2.079e-5 * t_c4
    )


@inline(.always)
def h_vapor(t_brine_k: Float64, t_v_k: Float64) -> Float64:
    """Slightly superheated pure water vapor specific enthalpy [J/kg]."""
    return h_f_w(t_v_k) + h_fg_w(t_v_k) + CP_VAPOR_J_PER_KG_K * (t_brine_k - t_v_k)


@inline(.always)
def p_sat_w(t_v_k: Float64) -> Float64:
    """Locked 8-term Chebyshev -> Horner saturation pressure P_{sat,w}(T_v) [Pa]."""
    var u = (2.0 * t_v_k - PSAT_T_SUM_K) / PSAT_T_SPAN_K
    var ln_p = LN_PSAT_C7
    ln_p = ln_p * u + LN_PSAT_C6
    ln_p = ln_p * u + LN_PSAT_C5
    ln_p = ln_p * u + LN_PSAT_C4
    ln_p = ln_p * u + LN_PSAT_C3
    ln_p = ln_p * u + LN_PSAT_C2
    ln_p = ln_p * u + LN_PSAT_C1
    ln_p = ln_p * u + LN_PSAT_C0
    return exp(ln_p)


@inline(.always)
def ulp_f64_pos(x: Float64) -> Float64:
    """Exact IEEE-754 ULP for positive finite normal Float64 (x >= 1.0)."""
    var bits = bitcast[DType.uint64](x)
    return bitcast[DType.float64](bits + 1) - x


def temperature_from_enthalpy_sw(
    h_j_kg: Float64,
    s: Float64,
    t_guess_k: Float64,
    tol_k: Float64 = 5.0e-13,
) -> Tuple[Bool, Float64]:
    """Invert h_sw(T_K, s) = h_j_kg via safeguarded Newton-bisection.

    Exact port of seawater.py: roundoff-aware stopping threshold
    ``max(tol_k, 8.0 * ulp(max(|T_K|, 273.15)))``, max_iter=32 primary loop,
    and guaranteed [250.0, 455.0] K fallback bracket with max_iter=64.
    """
    if not (
        isfinite(h_j_kg) and isfinite(s) and isfinite(t_guess_k) and isfinite(tol_k)
    ):
        return (False, t_guess_k)
    if s < S_INV_MIN_KG_KG or s > S_INV_MAX_KG_KG:
        return (False, t_guess_k)
    var s_eval = max(0.0, s)

    # Precompute Sharqawy Eq. (9) salinity coefficients once outside Newton loop
    var s_g = 1000.0 * s_eval
    var s_g2 = s_g * s_g
    var a_c = 5.328 - 9.76e-2 * s_g + 4.04e-4 * s_g2
    var b_c = -6.913e-3 + 7.351e-4 * s_g - 3.15e-6 * s_g2
    var c_c = 9.6e-6 - 1.927e-6 * s_g + 8.23e-9 * s_g2
    var d_c = 2.5e-9 + 1.666e-9 * s_g - 7.125e-12 * s_g2
    var t0 = T_REF_K
    var t0_sq = t0 * t0

    @inline(.always)
    def eval_h_cp(
        t1: Float64,
    ) {imm a_c, imm b_c, imm c_c, imm d_c, imm t0, imm t0_sq} -> Tuple[Float64, Float64]:
        var dt = t1 - t0
        var t_sum = t1 + t0
        var t1_sq = t1 * t1
        var h_val = 1000.0 * dt * (
            a_c
            + 0.5 * b_c * t_sum
            + (c_c / 3.0) * (t1_sq + t1 * t0 + t0_sq)
            + 0.25 * d_c * t_sum * (t1_sq + t0_sq)
        )
        var cp_val = 1000.0 * (((d_c * t1 + c_c) * t1 + b_c) * t1 + a_c)
        return (h_val, cp_val)

    var t_k = clamp(t_guess_k, TEMP_INV_LO_K, TEMP_INV_HI_K)
    var has_lo = False
    var has_hi = False
    var t_lo: Float64 = TEMP_INV_LO_K
    var t_hi: Float64 = TEMP_INV_HI_K
    var prev_abs_step: Float64 = 1.0e300

    for _ in range(32):
        var hc = eval_h_cp(t_k)
        var res = hc[0] - h_j_kg
        if res == 0.0:
            return (True, t_k)
        if res < 0.0:
            if not has_lo or t_k > t_lo:
                t_lo = t_k
                has_lo = True
        else:
            if not has_hi or t_k < t_hi:
                t_hi = t_k
                has_hi = True

        var eff_tol = max(tol_k, 8.0 * ulp_f64_pos(max(abs(t_k), T_REF_K)))
        if has_lo and has_hi and (t_hi - t_lo) <= eff_tol:
            return (True, 0.5 * (t_lo + t_hi))

        var cp = hc[1]
        if cp <= 0.0 or not isfinite(cp):
            return (False, t_guess_k)

        var step = res / cp
        var abs_step = abs(step)
        if abs_step <= eff_tol:
            return (True, t_k - step)

        var t_cand = t_k - step
        var use_bisect = False
        if has_lo and has_hi:
            if not (t_lo < t_cand and t_cand < t_hi) or abs_step >= 0.9 * prev_abs_step:
                use_bisect = True

        if use_bisect and has_lo and has_hi:
            var t_next = 0.5 * (t_lo + t_hi)
            if t_next == t_lo or t_next == t_hi:
                return (True, t_next)
            t_k = t_next
            prev_abs_step = abs(t_hi - t_lo)
        else:
            if t_cand < TEMP_INV_LO_K or t_cand > TEMP_INV_HI_K:
                break
            t_k = t_cand
            prev_abs_step = abs_step

    # Guaranteed fallback bracket on [250.0, 455.0] K
    var res_lo = eval_h_cp(TEMP_INV_LO_K)[0] - h_j_kg
    var res_hi = eval_h_cp(TEMP_INV_HI_K)[0] - h_j_kg
    if res_lo > 0.0 or res_hi < 0.0:
        return (False, t_guess_k)

    var lo = TEMP_INV_LO_K
    var hi = TEMP_INV_HI_K
    t_k = 0.5 * (lo + hi)
    for _ in range(64):
        var hc = eval_h_cp(t_k)
        var res = hc[0] - h_j_kg
        if res == 0.0:
            return (True, t_k)
        if res < 0.0:
            lo = t_k
        else:
            hi = t_k
        var eff_tol = max(tol_k, 8.0 * ulp_f64_pos(max(abs(t_k), T_REF_K)))
        if (hi - lo) <= eff_tol:
            return (True, 0.5 * (lo + hi))
        var cp = hc[1]
        var t_cand: Float64
        if cp > 0.0 and isfinite(cp):
            t_cand = t_k - res / cp
        else:
            t_cand = 0.5 * (lo + hi)
        if lo < t_cand and t_cand < hi:
            t_k = t_cand
        else:
            var t_next = 0.5 * (lo + hi)
            if t_next == lo or t_next == hi:
                return (True, t_next)
            t_k = t_next

    return (True, 0.5 * (lo + hi))


# ---------------------------------------------------------------------------
# Section 2: Retrograde Mineral Scaling Margins (PHYSICS_SPEC §3)
# ---------------------------------------------------------------------------
@inline(.always)
def stage_scaling_margin_k(
    t_k: Float64, s: Float64, is_volumetric_stage1: Bool
) -> Float64:
    """Dual-surface CaSO4 scaling margin [K]: hemihydrate (Stage 1) vs min(hemi, gypsum)."""
    var cf = s / S_STD_KG_PER_KG
    var ln_cf = log(max(cf, CF_LOG_MIN))
    var t_hemi_c = 122.0 - 38.0 * ln_cf - 6.0 * ln_cf * ln_cf
    if is_volumetric_stage1:
        return (t_hemi_c + T_REF_K) - t_k
    var t_gyp_c = 152.0 - 98.0 * ln_cf
    return (min(t_hemi_c, t_gyp_c) + T_REF_K) - t_k


# ---------------------------------------------------------------------------
# Section 3: AVX2 Vectorized 2D Meridional Wave Optics (PHYSICS_SPEC §4.1)
# ---------------------------------------------------------------------------
def init_sin_wave_phases() -> Array[Float64, WAVE_PHASE_QUADRATURE_POINTS]:
    """Precompute sin(-pi/2 + (k + 0.5) * pi / 256) for 256-pt wave homogenization."""
    var arr = Array[Float64, WAVE_PHASE_QUADRATURE_POINTS](fill=0.0)
    comptime step_phi: Float64 = PI / Float64(WAVE_PHASE_QUADRATURE_POINTS)
    comptime base_phi: Float64 = -0.5 * PI
    for k in range(WAVE_PHASE_QUADRATURE_POINTS):
        arr[k] = sin(base_phi + (Float64(k) + 0.5) * step_phi)
    return arr^


@inline(.always)
def beam_capture_analytical_scalar(
    off_axis_rad: Float64, theta_accept: Float64, inv_sqrt2_sigma: Float64
) -> Float64:
    """Analytical Gaussian ray-bundle capture efficiency in [0, 1]."""
    var abs_err = abs(off_axis_rad)
    return 0.5 * (
        erf((theta_accept - abs_err) * inv_sqrt2_sigma)
        + erf((theta_accept + abs_err) * inv_sqrt2_sigma)
    )


def beam_capture_midpoint_rays_simd(
    off_axis_rad: Float64, theta_accept: Float64, inv_sigma: Float64
) -> Float64:
    """256-ray clipped uniform midpoint quadrature vectorized over 4-wide AVX2 SIMD."""
    var abs_err = abs(off_axis_rad)
    var z_lo = max(-8.0, (-theta_accept - abs_err) * inv_sigma)
    var z_hi = min(8.0, (theta_accept - abs_err) * inv_sigma)
    if z_hi <= z_lo:
        return 0.0

    var dz = (z_hi - z_lo) * (1.0 / Float64(OPTICS_RAY_QUADRATURE_POINTS))
    var acc_vec = SIMD[DType.float64, SIMD_F64_WIDTH](0.0)
    var acc_scalar: Float64 = 0.0

    def body[width: Int](m: Int) {imm z_lo, imm dz, mut acc_vec, mut acc_scalar}:
        comptime if width == SIMD_F64_WIDTH:
            var lane_offs = SIMD[DType.float64, SIMD_F64_WIDTH](0.5, 1.5, 2.5, 3.5)
            var z = SIMD[DType.float64, SIMD_F64_WIDTH](z_lo) + (
                SIMD[DType.float64, SIMD_F64_WIDTH](Float64(m)) + lane_offs
            ) * SIMD[DType.float64, SIMD_F64_WIDTH](dz)
            acc_vec += exp(-0.5 * z * z)
        else:
            for lane in range(width):
                var z_s = z_lo + (Float64(m + lane) + 0.5) * dz
                acc_scalar += exp(-0.5 * z_s * z_s)

    vectorize[SIMD_F64_WIDTH](OPTICS_RAY_QUADRATURE_POINTS, body)
    return (dz * INV_SQRT_2PI) * (acc_vec.reduce_add() + acc_scalar)


def wave_averaged_capture_simd(
    conc_ratio: Float64,
    theta_max_rad: Float64,
    theta_bias_rad: Float64,
    sigma_beam_rad: Float64,
    sin_phases: ImmPointer[Float64, _],
) -> Float64:
    """256-point wave-phase homogenized beam capture vectorized over 4-wide AVX2."""
    var theta_accept = asin(1.0 / conc_ratio)
    var scale = INV_SQRT2 / sigma_beam_rad
    if theta_max_rad == 0.0:
        return beam_capture_analytical_scalar(theta_bias_rad, theta_accept, scale)

    var acc_vec = SIMD[DType.float64, SIMD_F64_WIDTH](0.0)
    var acc_scalar: Float64 = 0.0

    def body[width: Int](k: Int) {
        imm theta_accept,
        imm scale,
        imm theta_max_rad,
        imm theta_bias_rad,
        imm sin_phases,
        mut acc_vec,
        mut acc_scalar,
    }:
        comptime if width == SIMD_F64_WIDTH:
            var s_v = sin_phases.unsafe_load[width=SIMD_F64_WIDTH](k)
            var abs_err = abs(
                SIMD[DType.float64, SIMD_F64_WIDTH](theta_bias_rad)
                + SIMD[DType.float64, SIMD_F64_WIDTH](theta_max_rad) * s_v
            )
            var ta = SIMD[DType.float64, SIMD_F64_WIDTH](theta_accept)
            var sc = SIMD[DType.float64, SIMD_F64_WIDTH](scale)
            acc_vec += 0.5 * (erf((ta - abs_err) * sc) + erf((ta + abs_err) * sc))
        else:
            for lane in range(width):
                var s_s = sin_phases.unsafe_offset(k + lane).unsafe_load()
                var abs_err_s = abs(theta_bias_rad + theta_max_rad * s_s)
                acc_scalar += 0.5 * (
                    erf((theta_accept - abs_err_s) * scale)
                    + erf((theta_accept + abs_err_s) * scale)
                )

    vectorize[SIMD_F64_WIDTH](WAVE_PHASE_QUADRATURE_POINTS, body)
    return (acc_vec.reduce_add() + acc_scalar) * (
        1.0 / Float64(WAVE_PHASE_QUADRATURE_POINTS)
    )


@inline(.always)
def absorbed_solar_power_w(
    dni_w_m2: Float64,
    dhi_w_m2: Float64,
    solar_zenith_rad: Float64,
    aperture_area_m2: Float64,
    concentration_ratio: Float64,
    opt_eff_const: Float64,
    theta_max_rad: Float64,
    sigma_beam_rad: Float64,
    tracking_mode: Int,
    cached_diurnal_eta_bar: Float64,
    sin_phases: ImmPointer[Float64, _],
) -> Float64:
    """Net absorbed solar thermal power Q_dot_solar [W] in Stage 1."""
    var cos_inc = max(0.0, cos(solar_zenith_rad))
    var direct_flux: Float64 = 0.0
    if dni_w_m2 > 0.0 and cos_inc > 0.0:
        var eta_bar: Float64
        if tracking_mode == 0:
            eta_bar = cached_diurnal_eta_bar
        else:
            eta_bar = wave_averaged_capture_simd(
                concentration_ratio,
                theta_max_rad,
                solar_zenith_rad,
                sigma_beam_rad,
                sin_phases,
            )
        direct_flux = dni_w_m2 * cos_inc * eta_bar
    var diffuse_flux = max(0.0, dhi_w_m2) / concentration_ratio
    return opt_eff_const * aperture_area_m2 * (direct_flux + diffuse_flux)


@inline(.always)
def receiver_heat_loss_w(
    t_k_1: Float64,
    t_amb_k: Float64,
    ua_receiver_loss: Float64,
) -> Float64:
    """Geometry-coupled Stage-1 receiver thermal loss Q_dot_loss_1 [W]."""
    return ua_receiver_loss * max(0.0, t_k_1 - t_amb_k)


# ---------------------------------------------------------------------------
# Section 4: Stack-Resident In-Place N-Stage MED Cascade Solver
# ---------------------------------------------------------------------------
struct CascadeResult(Copyable, Movable):
    var status: Int
    var m_dot_feed: Float64
    var m_dot_d_total: Float64
    var q_hull: Float64
    var m_dot_d: Array[Float64, MAX_STAGES]
    var m_dot_b: Array[Float64, MAX_STAGES]
    var t_k: Array[Float64, MAX_STAGES]
    var t_v: Array[Float64, MAX_STAGES]
    var bpe: Array[Float64, MAX_STAGES]
    var s: Array[Float64, MAX_STAGES]

    def __init__(out self):
        self.status = STATUS_DORMANT
        self.m_dot_feed = 0.0
        self.m_dot_d_total = 0.0
        self.q_hull = 0.0
        self.m_dot_d = Array[Float64, MAX_STAGES](fill=0.0)
        self.m_dot_b = Array[Float64, MAX_STAGES](fill=0.0)
        self.t_k = Array[Float64, MAX_STAGES](fill=0.0)
        self.t_v = Array[Float64, MAX_STAGES](fill=0.0)
        self.bpe = Array[Float64, MAX_STAGES](fill=0.0)
        self.s = Array[Float64, MAX_STAGES](fill=0.0)


struct CascadeWarmStart(Copyable, Movable):
    var valid: Bool
    var t_k: Array[Float64, MAX_STAGES]
    var s: Array[Float64, MAX_STAGES]

    def __init__(out self):
        self.valid = False
        self.t_k = Array[Float64, MAX_STAGES](fill=0.0)
        self.s = Array[Float64, MAX_STAGES](fill=0.0)


@inline(.always)
def _domain_valid_stage(
    t_k: Float64, s: Float64, allow_trial_extrapolation: Bool
) -> Bool:
    if not (isfinite(t_k) and isfinite(s)):
        return False
    if allow_trial_extrapolation:
        return (
            T_TRIAL_MIN_K <= t_k
            and t_k <= T_TRIAL_MAX_K
            and S_TRIAL_MIN_KG_KG <= s
            and s <= S_TRIAL_MAX_KG_KG
        )
    return (
        T_BRINE_MIN_K <= t_k
        and t_k <= T_BRINE_MAX_K
        and S_BRINE_MIN_KG_KG <= s
        and s <= S_BRINE_MAX_KG_KG
    )


@inline(.always)
def _fill_dormant_cascade(
    mut res: CascadeResult,
    n_stages: Int,
    t_k_1: Float64,
    s_1: Float64,
    t_sea_k: Float64,
    s_sea: Float64,
):
    res.status = STATUS_DORMANT
    res.m_dot_feed = 0.0
    res.m_dot_d_total = 0.0
    res.q_hull = 0.0
    var bpe_1 = bpe_sw(t_k_1, s_1)
    var bpe_sea = bpe_sw(t_sea_k, s_sea)
    res.t_k[0] = t_k_1
    res.s[0] = s_1
    res.bpe[0] = bpe_1
    res.t_v[0] = t_k_1 - bpe_1
    res.m_dot_d[0] = 0.0
    res.m_dot_b[0] = 0.0
    for i in range(1, n_stages):
        res.t_k[i] = t_sea_k
        res.s[i] = s_sea
        res.bpe[i] = bpe_sea
        res.t_v[i] = t_sea_k - bpe_sea
        res.m_dot_d[i] = 0.0
        res.m_dot_b[i] = 0.0


@inline(.always)
def _fill_infeasible_cascade(
    mut res: CascadeResult,
    n_stages: Int,
    t_k_1: Float64,
    s_1: Float64,
    t_sea_k: Float64,
    s_sea: Float64,
):
    var t_k_safe = clamp(t_k_1, T_BRINE_MIN_K, T_BRINE_MAX_K) if isfinite(t_k_1) else t_sea_k
    var s_1_safe = clamp(s_1, S_BRINE_MIN_KG_KG, S_BRINE_MAX_KG_KG) if isfinite(s_1) else s_sea
    var t_sea_safe = clamp(t_sea_k, T_BRINE_MIN_K, T_BRINE_MAX_K) if isfinite(t_sea_k) else 293.15
    var s_sea_safe = clamp(s_sea, S_BRINE_MIN_KG_KG, S_BRINE_MAX_KG_KG) if isfinite(s_sea) else 0.035
    _fill_dormant_cascade(res, n_stages, t_k_safe, s_1_safe, t_sea_safe, s_sea_safe)
    res.status = STATUS_INFEASIBLE


def _compute_normalized_profile(
    n: Int,
    t_k: Array[Float64, MAX_STAGES],
    s: Array[Float64, MAX_STAGES],
    recovery_ratio: Float64,
    mut x_out: Array[Float64, MAX_STAGES],
    mut y_out: Array[Float64, MAX_STAGES],
    mut bpe_out: Array[Float64, MAX_STAGES],
    mut t_v_out: Array[Float64, MAX_STAGES],
    mut latent_out: Array[Float64, MAX_STAGES],
) -> Bool:
    """Solve feed-normalized vapor/brine fractions using 4-wide AVX2 thermodynamics."""
    var h_liq = Array[Float64, MAX_STAGES](fill=0.0)
    var h_vap = Array[Float64, MAX_STAGES](fill=0.0)
    var a = Array[Float64, MAX_STAGES](fill=0.0)
    var b = Array[Float64, MAX_STAGES](fill=0.0)

    var p_tk = t_k.unsafe_ptr()
    var p_s = s.unsafe_ptr()
    var p_bpe = bpe_out.unsafe_ptr()
    var p_tv = t_v_out.unsafe_ptr()
    var p_hl = h_liq.unsafe_ptr()
    var p_lat = latent_out.unsafe_ptr()
    var p_hv = h_vap.unsafe_ptr()

    # Evaluate stage thermodynamics in 4-wide AVX2 blocks (padded MAX_STAGES = 12)
    var i_vec = 0
    while i_vec + SIMD_F64_WIDTH <= n:
        var res4 = _stage_thermo_simd4(
            p_tk.unsafe_load[width=SIMD_F64_WIDTH](i_vec),
            p_s.unsafe_load[width=SIMD_F64_WIDTH](i_vec),
        )
        p_bpe.unsafe_store[width=SIMD_F64_WIDTH](i_vec, res4[0])
        p_tv.unsafe_store[width=SIMD_F64_WIDTH](i_vec, res4[1])
        p_hl.unsafe_store[width=SIMD_F64_WIDTH](i_vec, res4[2])
        p_lat.unsafe_store[width=SIMD_F64_WIDTH](i_vec, res4[3])
        p_hv.unsafe_store[width=SIMD_F64_WIDTH](i_vec, res4[4])
        i_vec += SIMD_F64_WIDTH

    while i_vec < n:
        var ti = t_k[i_vec]
        var si = s[i_vec]
        var bi = bpe_sw(ti, si)
        var tvi = ti - bi
        var hli = h_sw(ti, si)
        var lati = h_fg_w(tvi) + CP_VAPOR_J_PER_KG_K * bi
        var hvi = h_f_w(tvi) + lati
        bpe_out[i_vec] = bi
        t_v_out[i_vec] = tvi
        h_liq[i_vec] = hli
        latent_out[i_vec] = lati
        h_vap[i_vec] = hvi
        i_vec += 1

    a[0] = 1.0
    b[0] = 0.0
    var cum_a: Float64 = 1.0
    var cum_b: Float64 = 0.0

    for i in range(1, n):
        var denom = h_vap[i] - h_liq[i]
        if denom <= 0.0 or not isfinite(denom):
            return False
        var inv_denom = 1.0 / denom
        var dh = h_liq[i - 1] - h_liq[i]
        var lat_prev = latent_out[i - 1]
        var a_i = (lat_prev * a[i - 1] - dh * cum_a) * inv_denom
        var b_i = (lat_prev * b[i - 1] + dh * (1.0 - cum_b)) * inv_denom
        a[i] = a_i
        b[i] = b_i
        cum_a += a_i
        cum_b += b_i

    if abs(cum_a) < 1.0e-15 or not isfinite(cum_a):
        return False

    var x_0 = (recovery_ratio - cum_b) / cum_a
    var cum_x: Float64 = 0.0
    for i in range(n):
        var xi = a[i] * x_0 + b[i]
        cum_x += xi
        x_out[i] = xi
        y_out[i] = 1.0 - cum_x
    return True


def _solve_stage_i_vapor_fraction(
    t_k_i: Float64,
    y_prev: Float64,
    salt_flux: Float64,
    e_in: Float64,
) -> Tuple[Bool, Float64, Float64, Float64, Float64, Float64]:
    """Solve Stage i enthalpy balance for x_i in (0, y_prev) via guarded Newton."""
    if y_prev <= 1.0e-12:
        return (False, 0.0, 0.0, 0.0, 0.0, 0.0)
    var y_min = max(1.0e-9, salt_flux / S_SHOOT_POLY_MAX if salt_flux > 0.0 else 1.0e-9)
    var x_hi = y_prev - y_min
    if x_hi <= 0.0:
        return (False, 0.0, 0.0, 0.0, 0.0, 0.0)

    @inline(.always)
    def stage_res(
        x_i: Float64,
    ) {imm t_k_i, imm y_prev, imm salt_flux, imm e_in} -> Tuple[
        Float64, Float64, Float64, Float64, Float64, Float64
    ]:
        var y_i = y_prev - x_i
        var s_i = salt_flux / y_i
        var bpe_i = bpe_sw(t_k_i, s_i)
        var t_v_i = t_k_i - bpe_i
        var h_l_i = h_sw(t_k_i, s_i)
        var lat_i = h_fg_w(t_v_i) + CP_VAPOR_J_PER_KG_K * bpe_i
        var h_v_i = h_f_w(t_v_i) + lat_i
        var f_val = x_i * h_v_i + y_i * h_l_i - e_in
        var df_dx = h_v_i - h_l_i
        return (f_val, df_dx, y_i, s_i, bpe_i, lat_i)

    var r_lo = stage_res(0.0)
    var f_lo = r_lo[0]
    var df_lo = r_lo[1]
    if f_lo >= 0.0:
        return (False, 0.0, 0.0, 0.0, 0.0, 0.0)

    var x_cur = -f_lo / max(df_lo, 1.0)
    if x_cur <= 0.0:
        x_cur = 0.5 * x_hi
    elif x_cur >= x_hi:
        x_cur = 0.9 * x_hi

    var lo: Float64 = 0.0
    var hi = x_hi
    var r_hi = stage_res(hi)
    if r_hi[0] < 0.0:
        return (False, 0.0, 0.0, 0.0, 0.0, 0.0)

    var tol_f = 1.0e-12 * max(abs(e_in), 1.0e5)
    for _ in range(30):
        var r = stage_res(x_cur)
        var f_val = r[0]
        var df_dx = r[1]
        if abs(f_val) <= tol_f:
            return (True, x_cur, r[2], r[3], r[4], r[5])
        if f_val < 0.0:
            lo = x_cur
        else:
            hi = x_cur
        if hi - lo <= 1.0e-14 * max(1.0, hi):
            return (True, x_cur, r[2], r[3], r[4], r[5])
        if df_dx > 1.0:
            var x_cand = x_cur - f_val / df_dx
            if lo < x_cand and x_cand < hi:
                x_cur = x_cand
                continue
        x_cur = 0.5 * (lo + hi)

    var r_fin = stage_res(x_cur)
    if abs(r_fin[0]) <= 1.0e-8 * max(abs(e_in), 1.0e5):
        return (True, x_cur, r_fin[2], r_fin[3], r_fin[4], r_fin[5])
    return (False, 0.0, 0.0, 0.0, 0.0, 0.0)


def _forward_march(
    m_dot_f: Float64,
    x_1: Float64,
    n_stages: Int,
    t_k_1: Float64,
    s_1: Float64,
    inv_ua_wall: Float64,
    t_floor_k: Float64,
    mut x: Array[Float64, MAX_STAGES],
    mut y: Array[Float64, MAX_STAGES],
    mut t_k: Array[Float64, MAX_STAGES],
    mut s: Array[Float64, MAX_STAGES],
    mut bpe: Array[Float64, MAX_STAGES],
    mut t_v: Array[Float64, MAX_STAGES],
    mut latent: Array[Float64, MAX_STAGES],
) -> Bool:
    var bpe_1 = bpe_sw(t_k_1, s_1)
    var t_v_1 = t_k_1 - bpe_1
    var lat_1 = h_fg_w(t_v_1) + CP_VAPOR_J_PER_KG_K * bpe_1
    var h_prev = h_sw(t_k_1, s_1)

    x[0] = x_1
    y[0] = 1.0 - x_1
    t_k[0] = t_k_1
    s[0] = s_1
    bpe[0] = bpe_1
    t_v[0] = t_v_1
    latent[0] = lat_1

    var salt_flux = y[0] * s_1
    for i in range(1, n_stages):
        var t_k_i = t_v[i - 1] - m_dot_f * x[i - 1] * latent[i - 1] * inv_ua_wall
        if not isfinite(t_k_i) or t_k_i <= t_floor_k:
            return False
        var e_in = y[i - 1] * h_prev + x[i - 1] * latent[i - 1]
        var solved = _solve_stage_i_vapor_fraction(t_k_i, y[i - 1], salt_flux, e_in)
        if not solved[0]:
            return False
        var x_i = solved[1]
        var y_i = solved[2]
        var s_i = solved[3]
        var bpe_i = solved[4]
        var lat_i = solved[5]
        x[i] = x_i
        y[i] = y_i
        t_k[i] = t_k_i
        s[i] = s_i
        bpe[i] = bpe_i
        t_v[i] = t_k_i - bpe_i
        latent[i] = lat_i
        h_prev = h_sw(t_k_i, s_i)
    return True


@inline(.always)
def _sum_n(arr: Array[Float64, MAX_STAGES], n: Int) -> Float64:
    var total: Float64 = 0.0
    for i in range(n):
        total += arr[i]
    return total


def _solve_inner_x1_for_feed(
    m_dot_f: Float64,
    n_stages: Int,
    t_k_1: Float64,
    s_1: Float64,
    inv_ua_wall: Float64,
    t_sea_k: Float64,
    recovery_ratio: Float64,
    mut x_out: Array[Float64, MAX_STAGES],
    mut y_out: Array[Float64, MAX_STAGES],
    mut t_k_out: Array[Float64, MAX_STAGES],
    mut s_out: Array[Float64, MAX_STAGES],
    mut bpe_out: Array[Float64, MAX_STAGES],
    mut t_v_out: Array[Float64, MAX_STAGES],
    mut lat_out: Array[Float64, MAX_STAGES],
) -> Int:
    """Solve inner monotone root sum(x_i(x_1; m_dot_f)) == recovery_ratio."""
    var t_floor = min(t_sea_k - 15.0, 260.0)
    var x_lo: Float64 = 1.0e-12

    var x_a = Array[Float64, MAX_STAGES](fill=0.0)
    var y_a = Array[Float64, MAX_STAGES](fill=0.0)
    var t_a = Array[Float64, MAX_STAGES](fill=0.0)
    var s_a = Array[Float64, MAX_STAGES](fill=0.0)
    var b_a = Array[Float64, MAX_STAGES](fill=0.0)
    var tv_a = Array[Float64, MAX_STAGES](fill=0.0)
    var lat_a = Array[Float64, MAX_STAGES](fill=0.0)

    var ok_lo = _forward_march(
        m_dot_f, x_lo, n_stages, t_k_1, s_1, inv_ua_wall, t_floor,
        x_a, y_a, t_a, s_a, b_a, tv_a, lat_a,
    )
    if not ok_lo:
        return 1 if m_dot_f > 0.0 else -1

    var g_lo = _sum_n(x_a, n_stages) - recovery_ratio
    if g_lo >= 0.0:
        return 1 if m_dot_f > 0.0 else -1

    var x_hi = recovery_ratio
    var x_b = Array[Float64, MAX_STAGES](fill=0.0)
    var y_b = Array[Float64, MAX_STAGES](fill=0.0)
    var t_b = Array[Float64, MAX_STAGES](fill=0.0)
    var s_b = Array[Float64, MAX_STAGES](fill=0.0)
    var b_b = Array[Float64, MAX_STAGES](fill=0.0)
    var tv_b = Array[Float64, MAX_STAGES](fill=0.0)
    var lat_b = Array[Float64, MAX_STAGES](fill=0.0)

    var ok_hi = _forward_march(
        m_dot_f, x_hi, n_stages, t_k_1, s_1, inv_ua_wall, t_floor,
        x_b, y_b, t_b, s_b, b_b, tv_b, lat_b,
    )
    if not ok_hi:
        var lo_s = x_lo
        var hi_s = x_hi
        var found_hi = False
        var xm = Array[Float64, MAX_STAGES](fill=0.0)
        var ym = Array[Float64, MAX_STAGES](fill=0.0)
        var tm = Array[Float64, MAX_STAGES](fill=0.0)
        var sm = Array[Float64, MAX_STAGES](fill=0.0)
        var bm = Array[Float64, MAX_STAGES](fill=0.0)
        var tvm = Array[Float64, MAX_STAGES](fill=0.0)
        var latm = Array[Float64, MAX_STAGES](fill=0.0)
        for _ in range(50):
            var mid = 0.5 * (lo_s + hi_s)
            var ok_m = _forward_march(
                m_dot_f, mid, n_stages, t_k_1, s_1, inv_ua_wall, t_floor,
                xm, ym, tm, sm, bm, tvm, latm,
            )
            if not ok_m:
                hi_s = mid
            elif _sum_n(xm, n_stages) - recovery_ratio >= 0.0:
                x_hi = mid
                x_b = xm.copy()
                y_b = ym.copy()
                t_b = tm.copy()
                s_b = sm.copy()
                b_b = bm.copy()
                tv_b = tvm.copy()
                lat_b = latm.copy()
                found_hi = True
                break
            else:
                x_lo = mid
                g_lo = _sum_n(xm, n_stages) - recovery_ratio
                lo_s = mid
        if not found_hi:
            return 1

    var g_hi = _sum_n(x_b, n_stages) - recovery_ratio
    if g_hi < 0.0:
        return 1

    if m_dot_f == 0.0 and tv_a[n_stages - 1] <= t_sea_k and tv_b[n_stages - 1] <= t_sea_k:
        x_out = x_b.copy()
        y_out = y_b.copy()
        t_k_out = t_b.copy()
        s_out = s_b.copy()
        bpe_out = b_b.copy()
        t_v_out = tv_b.copy()
        lat_out = lat_b.copy()
        return 0

    var fa = g_lo
    var fb = g_hi
    var a = x_lo
    var b = x_hi
    x_out = x_b.copy()
    y_out = y_b.copy()
    t_k_out = t_b.copy()
    s_out = s_b.copy()
    bpe_out = b_b.copy()
    t_v_out = tv_b.copy()
    lat_out = lat_b.copy()

    var xc = Array[Float64, MAX_STAGES](fill=0.0)
    var yc = Array[Float64, MAX_STAGES](fill=0.0)
    var tc = Array[Float64, MAX_STAGES](fill=0.0)
    var sc = Array[Float64, MAX_STAGES](fill=0.0)
    var bc = Array[Float64, MAX_STAGES](fill=0.0)
    var tvc = Array[Float64, MAX_STAGES](fill=0.0)
    var latc = Array[Float64, MAX_STAGES](fill=0.0)

    for it in range(80):
        var c: Float64
        if abs(fb - fa) > 1.0e-15 and it % 4 != 3:
            c = b - fb * (b - a) / (fb - fa)
            if not (a + 1.0e-6 * (b - a) < c and c < b - 1.0e-6 * (b - a)):
                c = 0.5 * (a + b)
        else:
            c = 0.5 * (a + b)

        var ok_c = _forward_march(
            m_dot_f, c, n_stages, t_k_1, s_1, inv_ua_wall, t_floor,
            xc, yc, tc, sc, bc, tvc, latc,
        )
        if not ok_c:
            b = c
            continue

        var fc = _sum_n(xc, n_stages) - recovery_ratio
        x_out = xc.copy()
        y_out = yc.copy()
        t_k_out = tc.copy()
        s_out = sc.copy()
        bpe_out = bc.copy()
        t_v_out = tvc.copy()
        lat_out = latc.copy()

        if abs(fc) <= 1.0e-13 or (b - a) <= 1.0e-14 * max(1.0, b):
            return 0
        if fc < 0.0:
            a = c
            fa = fc
            fb *= 0.5
        else:
            b = c
            fb = fc
            fa *= 0.5

    return 0


def _solve_cascade_bracketed_shooting(
    t_k_1: Float64,
    s_1: Float64,
    n_stages: Int,
    ua_wall: Float64,
    ua_hull: Float64,
    t_sea_k: Float64,
    recovery_ratio: Float64,
    mut m_dot_f_out: Float64,
    mut x_out: Array[Float64, MAX_STAGES],
    mut y_out: Array[Float64, MAX_STAGES],
    mut t_k_out: Array[Float64, MAX_STAGES],
    mut s_out: Array[Float64, MAX_STAGES],
    mut bpe_out: Array[Float64, MAX_STAGES],
    mut t_v_out: Array[Float64, MAX_STAGES],
    mut lat_out: Array[Float64, MAX_STAGES],
) -> Int:
    """Globally convergent pure-scalar 1-D bracketed shooting solver for N >= 2."""
    var inv_ua_wall = 1.0 / ua_wall
    var inv_ua_hull = 1.0 / ua_hull

    var x0 = Array[Float64, MAX_STAGES](fill=0.0)
    var y0 = Array[Float64, MAX_STAGES](fill=0.0)
    var t0 = Array[Float64, MAX_STAGES](fill=0.0)
    var s0 = Array[Float64, MAX_STAGES](fill=0.0)
    var b0 = Array[Float64, MAX_STAGES](fill=0.0)
    var tv0 = Array[Float64, MAX_STAGES](fill=0.0)
    var lat0 = Array[Float64, MAX_STAGES](fill=0.0)

    var c0 = _solve_inner_x1_for_feed(
        0.0, n_stages, t_k_1, s_1, inv_ua_wall, t_sea_k, recovery_ratio,
        x0, y0, t0, s0, b0, tv0, lat0,
    )
    if c0 != 0:
        return -1

    var h0 = tv0[n_stages - 1] - t_sea_k
    var any_le_sea = False
    for i in range(n_stages):
        if t0[i] <= t_sea_k:
            any_le_sea = True
            break
    if h0 <= 0.0 or any_le_sea:
        return 1

    var dt_total = t_k_1 - t_sea_k
    var r_th_total = Float64(n_stages - 1) * inv_ua_wall + inv_ua_hull
    var avg_x = recovery_ratio / Float64(n_stages)
    var m_lo: Float64 = 0.0
    var h_lo = h0

    var m_hi = max(1.0e-9, (h0 / (avg_x * 2.2e6 * r_th_total)) * 1.5)
    var m_hi_cap = max(1.0, dt_total * max(ua_wall, ua_hull) / (1.0e5 * max(avg_x, 1.0e-4)))

    var xi = Array[Float64, MAX_STAGES](fill=0.0)
    var yi = Array[Float64, MAX_STAGES](fill=0.0)
    var ti = Array[Float64, MAX_STAGES](fill=0.0)
    var si = Array[Float64, MAX_STAGES](fill=0.0)
    var bi = Array[Float64, MAX_STAGES](fill=0.0)
    var tvi = Array[Float64, MAX_STAGES](fill=0.0)
    var lati = Array[Float64, MAX_STAGES](fill=0.0)

    var have_true_bracket = False
    var hit_infeas_wall = False
    var h_hi: Float64 = 0.0
    for _ in range(40):
        var ci = _solve_inner_x1_for_feed(
            m_hi, n_stages, t_k_1, s_1, inv_ua_wall, t_sea_k, recovery_ratio,
            xi, yi, ti, si, bi, tvi, lati,
        )
        if ci != 0:
            hit_infeas_wall = True
            break
        var h_val = (tvi[n_stages - 1] - t_sea_k) - m_hi * xi[n_stages - 1] * lati[n_stages - 1] * inv_ua_hull
        if h_val <= 0.0:
            h_hi = h_val
            have_true_bracket = True
            break
        m_lo = m_hi
        h_lo = h_val
        m_hi *= 2.0
        if m_hi > m_hi_cap * 1.0e4:
            break

    if hit_infeas_wall and not have_true_bracket:
        var feas_lo = m_lo
        var h_feas_lo = h_lo
        var infeas_hi = m_hi
        var has_feas_sol = False
        var xf = Array[Float64, MAX_STAGES](fill=0.0)
        var yf = Array[Float64, MAX_STAGES](fill=0.0)
        var tf = Array[Float64, MAX_STAGES](fill=0.0)
        var sf = Array[Float64, MAX_STAGES](fill=0.0)
        var bf = Array[Float64, MAX_STAGES](fill=0.0)
        var tvf = Array[Float64, MAX_STAGES](fill=0.0)
        var latf = Array[Float64, MAX_STAGES](fill=0.0)

        for _ in range(60):
            var mid = 0.5 * (feas_lo + infeas_hi)
            var cm = _solve_inner_x1_for_feed(
                mid, n_stages, t_k_1, s_1, inv_ua_wall, t_sea_k, recovery_ratio,
                xi, yi, ti, si, bi, tvi, lati,
            )
            if cm != 0:
                infeas_hi = mid
            else:
                var h_mid = (tvi[n_stages - 1] - t_sea_k) - mid * xi[n_stages - 1] * lati[n_stages - 1] * inv_ua_hull
                if h_mid <= 0.0:
                    m_lo = feas_lo
                    h_lo = h_feas_lo
                    m_hi = mid
                    h_hi = h_mid
                    have_true_bracket = True
                    break
                feas_lo = mid
                h_feas_lo = h_mid
                xf = xi.copy()
                yf = yi.copy()
                tf = ti.copy()
                sf = si.copy()
                bf = bi.copy()
                tvf = tvi.copy()
                latf = lati.copy()
                has_feas_sol = True
            if infeas_hi - feas_lo <= 1.0e-12 * max(1.0e-12, infeas_hi):
                break

        if not have_true_bracket:
            if has_feas_sol and feas_lo > 0.0 and abs(h_feas_lo) <= 1.0e-7 * max(1.0, dt_total):
                m_dot_f_out = feas_lo
                x_out = xf.copy()
                y_out = yf.copy()
                t_k_out = tf.copy()
                s_out = sf.copy()
                bpe_out = bf.copy()
                t_v_out = tvf.copy()
                lat_out = latf.copy()
                return 0
            return -1

    if not have_true_bracket:
        return -1

    var fa = h_lo
    var fb = h_hi
    var a = m_lo
    var b = m_hi
    var best_m: Float64 = 0.0
    var best_fc: Float64 = 1.0e300
    var has_best = False
    var xb = Array[Float64, MAX_STAGES](fill=0.0)
    var yb = Array[Float64, MAX_STAGES](fill=0.0)
    var tb = Array[Float64, MAX_STAGES](fill=0.0)
    var sb = Array[Float64, MAX_STAGES](fill=0.0)
    var bb = Array[Float64, MAX_STAGES](fill=0.0)
    var tvb = Array[Float64, MAX_STAGES](fill=0.0)
    var latb = Array[Float64, MAX_STAGES](fill=0.0)

    for it in range(90):
        var c: Float64
        if fb <= 0.0 and fa > 0.0 and abs(fb - fa) > 1.0e-15 and it % 4 != 3:
            c = b - fb * (b - a) / (fb - fa)
            if not (a + 1.0e-4 * (b - a) < c and c < b - 1.0e-4 * (b - a)):
                c = 0.5 * (a + b)
        else:
            c = 0.5 * (a + b)

        var cc = _solve_inner_x1_for_feed(
            c, n_stages, t_k_1, s_1, inv_ua_wall, t_sea_k, recovery_ratio,
            xi, yi, ti, si, bi, tvi, lati,
        )
        if cc != 0:
            b = c
            if (b - a) <= 1.0e-13 * max(1.0e-12, b):
                break
            continue

        var fc = (tvi[n_stages - 1] - t_sea_k) - c * xi[n_stages - 1] * lati[n_stages - 1] * inv_ua_hull
        if abs(fc) < abs(best_fc):
            best_m = c
            best_fc = fc
            xb = xi.copy()
            yb = yi.copy()
            tb = ti.copy()
            sb = si.copy()
            bb = bi.copy()
            tvb = tvi.copy()
            latb = lati.copy()
            has_best = True

        if abs(fc) <= 1.0e-11:
            m_dot_f_out = c
            x_out = xi.copy()
            y_out = yi.copy()
            t_k_out = ti.copy()
            s_out = si.copy()
            bpe_out = bi.copy()
            t_v_out = tvi.copy()
            lat_out = lati.copy()
            return 0
        if (b - a) <= 1.0e-13 * max(1.0e-12, b):
            break

        if fc > 0.0:
            a = c
            fa = fc
            fb *= 0.5
        else:
            b = c
            fb = fc
            fa *= 0.5

    if has_best and best_m > 0.0 and abs(best_fc) <= 1.0e-7 * max(1.0, dt_total):
        m_dot_f_out = best_m
        x_out = xb.copy()
        y_out = yb.copy()
        t_k_out = tb.copy()
        s_out = sb.copy()
        bpe_out = bb.copy()
        t_v_out = tvb.copy()
        lat_out = latb.copy()
        return 0
    return -1


def solve_med_cascade_inplace(
    mut res: CascadeResult,
    t_k_1: Float64,
    s_1: Float64,
    n_stages: Int,
    ua_wall: Float64,
    ua_hull: Float64,
    t_sea_k: Float64,
    s_sea: Float64,
    recovery_ratio: Float64,
    warm: CascadeWarmStart,
    allow_trial_extrapolation: Bool,
):
    """In-place stack-resident N-stage MED cascade solver matching cascade.py 1-to-1."""
    # 1. Domain guard
    if not (
        _domain_valid_stage(t_k_1, s_1, allow_trial_extrapolation)
        and _domain_valid_stage(t_sea_k, s_sea, False)
        and isfinite(ua_wall)
        and ua_wall > 0.0
        and isfinite(ua_hull)
        and ua_hull > 0.0
        and isfinite(recovery_ratio)
        and 0.0 < recovery_ratio
        and recovery_ratio < 1.0
    ):
        _fill_infeasible_cascade(res, n_stages, t_k_1, s_1, t_sea_k, s_sea)
        return

    var s_1_eval = max(0.0, s_1) if allow_trial_extrapolation else s_1

    # 2. Sub-threshold and exact O(1) BPE lower-bound dormant check
    var bpe_1 = bpe_sw(t_k_1, s_1_eval)
    var t_v_1 = t_k_1 - bpe_1
    if t_v_1 <= t_sea_k or (
        n_stages >= 2
        and (t_k_1 - t_sea_k) <= Float64(n_stages) * bpe_sw(t_sea_k, s_1_eval)
    ):
        _fill_dormant_cascade(res, n_stages, t_k_1, s_1_eval, t_sea_k, s_sea)
        return

    # 3. Exact N == 1 analytical path (zero array loops)
    if n_stages == 1:
        var latent_1 = h_fg_w(t_v_1) + CP_VAPOR_J_PER_KG_K * bpe_1
        var q_hull = ua_hull * (t_v_1 - t_sea_k)
        var m_dot_d1 = q_hull / latent_1
        var m_dot_f = m_dot_d1 / recovery_ratio
        res.status = STATUS_OK
        res.m_dot_feed = m_dot_f
        res.m_dot_d_total = m_dot_d1
        res.q_hull = q_hull
        res.m_dot_d[0] = m_dot_d1
        res.m_dot_b[0] = m_dot_f - m_dot_d1
        res.t_k[0] = t_k_1
        res.t_v[0] = t_v_1
        res.bpe[0] = bpe_1
        res.s[0] = s_1_eval
        return

    # 4. Conductance-weighted damped affine fixed-point solver for N >= 2
    var dt_total = t_k_1 - t_sea_k
    var inv_ua_wall = 1.0 / ua_wall
    var inv_ua_hull = 1.0 / ua_hull

    var t_k = Array[Float64, MAX_STAGES](fill=0.0)
    var s = Array[Float64, MAX_STAGES](fill=0.0)
    if warm.valid:
        var warm_dt = warm.t_k[0] - t_sea_k
        var scale_t = dt_total / warm_dt if warm_dt > 1.0e-6 else 1.0
        var scale_s = s_1_eval / warm.s[0] if warm.s[0] > 1.0e-9 else 1.0
        t_k[0] = t_k_1
        s[0] = s_1_eval
        for i in range(1, n_stages):
            t_k[i] = clamp(t_sea_k + (warm.t_k[i] - t_sea_k) * scale_t, t_sea_k, t_k_1)
            s[i] = clamp(warm.s[i] * scale_s, 0.0, S_SHOOT_POLY_MAX)
    else:
        var r_th_total = Float64(n_stages - 1) * inv_ua_wall + inv_ua_hull
        var x_init = recovery_ratio / Float64(n_stages)
        var y_1_init = 1.0 - x_init
        for i in range(n_stages):
            t_k[i] = t_k_1 - dt_total * ((Float64(i) * inv_ua_wall) / r_th_total)
            s[i] = s_1_eval * (y_1_init / (1.0 - Float64(i + 1) * x_init))
        s[0] = s_1_eval

    var fp_ok = False
    var fp_choked = False
    var m_dot_f: Float64 = 0.0

    var x_cur = Array[Float64, MAX_STAGES](fill=0.0)
    var y_cur = Array[Float64, MAX_STAGES](fill=0.0)
    var bpe_cur = Array[Float64, MAX_STAGES](fill=0.0)
    var t_v_cur = Array[Float64, MAX_STAGES](fill=0.0)
    var latent_cur = Array[Float64, MAX_STAGES](fill=0.0)

    var t_eval = Array[Float64, MAX_STAGES](fill=0.0)
    var s_eval = Array[Float64, MAX_STAGES](fill=0.0)
    var r_terms = Array[Float64, MAX_STAGES](fill=0.0)
    var t_new = Array[Float64, MAX_STAGES](fill=0.0)
    var s_new = Array[Float64, MAX_STAGES](fill=0.0)

    # Anderson-1 (type-II) mixing history for superlinear fixed-point convergence
    var has_aa_prev = False
    var aa_g_t = Array[Float64, MAX_STAGES](fill=0.0)
    var aa_g_s = Array[Float64, MAX_STAGES](fill=0.0)
    var aa_r_t = Array[Float64, MAX_STAGES](fill=0.0)
    var aa_r_s = Array[Float64, MAX_STAGES](fill=0.0)

    for iteration in range(45):
        for i in range(n_stages):
            t_eval[i] = clamp(t_k[i], t_sea_k, t_k_1)
            s_eval[i] = clamp(s[i], 0.0, S_SHOOT_POLY_MAX)

        if not _compute_normalized_profile(
            n_stages, t_eval, s_eval, recovery_ratio,
            x_cur, y_cur, bpe_cur, t_v_cur, latent_cur,
        ):
            break

        var sum_bpe: Float64 = 0.0
        var sum_r: Float64 = 0.0
        var bad_xy = False
        for i in range(n_stages):
            var yi = y_cur[i]
            var xi = x_cur[i]
            if yi <= 0.0 or xi <= 0.0:
                bad_xy = True
            sum_bpe += bpe_cur[i]
            var ri = xi * latent_cur[i] * (inv_ua_wall if i < n_stages - 1 else inv_ua_hull)
            r_terms[i] = ri
            sum_r += ri

        if bad_xy:
            break

        var dt_avail = dt_total - sum_bpe
        t_new[0] = t_k_1
        s_new[0] = s_1_eval
        var y0 = y_cur[0]

        if dt_avail <= 0.0:
            has_aa_prev = False
            var max_dt_err: Float64 = 0.0
            var max_ds_err: Float64 = 0.0
            for i in range(1, n_stages):
                var ti_next = max(t_sea_k, t_new[i - 1] - bpe_cur[i - 1])
                var si_next = s_1_eval * (y0 / y_cur[i])
                t_new[i] = ti_next
                s_new[i] = si_next
                var dti = abs(ti_next - t_k[i])
                var dsi = abs(si_next - s[i])
                if dti > max_dt_err:
                    max_dt_err = dti
                if dsi > max_ds_err:
                    max_ds_err = dsi
            for i in range(n_stages):
                t_k[i] = t_new[i]
                s[i] = s_new[i]
            m_dot_f = 0.0
            if max_dt_err < 1.0e-11 and max_ds_err < 1.0e-12:
                fp_choked = True
                fp_ok = True
                break
            continue

        if sum_r <= 0.0:
            break

        m_dot_f = dt_avail / sum_r
        var max_dt_err: Float64 = 0.0
        var max_ds_err: Float64 = 0.0
        for i in range(1, n_stages):
            var ti_next = t_new[i - 1] - bpe_cur[i - 1] - m_dot_f * r_terms[i - 1]
            var si_next = s_1_eval * (y0 / y_cur[i])
            t_new[i] = ti_next
            s_new[i] = si_next
            var dti = abs(ti_next - t_k[i])
            var dsi = abs(si_next - s[i])
            if dti > max_dt_err:
                max_dt_err = dti
            if dsi > max_ds_err:
                max_ds_err = dsi

        if max_dt_err < 1.0e-11 and max_ds_err < 1.0e-12:
            for i in range(1, n_stages):
                t_k[i] = t_new[i]
                s[i] = s_new[i]
            fp_ok = True
            fp_choked = False
            break

        # Apply safeguarded Anderson-1 acceleration during first 20 iterations
        if has_aa_prev and iteration < 20:
            var dot_r_dr: Float64 = 0.0
            var dot_dr_dr: Float64 = 0.0
            for i in range(1, n_stages):
                var rt = t_new[i] - t_k[i]
                var rs = (s_new[i] - s[i]) * 1000.0
                var drt = rt - aa_r_t[i]
                var drs = rs - aa_r_s[i]
                dot_r_dr += rt * drt + rs * drs
                dot_dr_dr += drt * drt + drs * drs
            var beta: Float64 = 0.0
            if dot_dr_dr > 1.0e-30:
                beta = clamp(dot_r_dr / dot_dr_dr, -1.5, 1.5)
            for i in range(1, n_stages):
                var rt = t_new[i] - t_k[i]
                var rs = (s_new[i] - s[i]) * 1000.0
                var t_mix = t_new[i] - beta * (t_new[i] - aa_g_t[i])
                var s_mix = s_new[i] - beta * (s_new[i] - aa_g_s[i])
                aa_g_t[i] = t_new[i]
                aa_g_s[i] = s_new[i]
                aa_r_t[i] = rt
                aa_r_s[i] = rs
                t_k[i] = clamp(t_mix, t_sea_k, t_k_1)
                s[i] = clamp(s_mix, 0.0, S_SHOOT_POLY_MAX)
        else:
            var relax: Float64 = 1.0 if iteration < 20 else 0.5
            for i in range(1, n_stages):
                var rt = t_new[i] - t_k[i]
                var rs = (s_new[i] - s[i]) * 1000.0
                aa_g_t[i] = t_new[i]
                aa_g_s[i] = s_new[i]
                aa_r_t[i] = rt
                aa_r_s[i] = rs
                if relax == 1.0:
                    t_k[i] = t_new[i]
                    s[i] = s_new[i]
                else:
                    t_k[i] = t_k[i] + relax * rt
                    s[i] = s[i] + relax * (s_new[i] - s[i])
            has_aa_prev = True

    if fp_ok and fp_choked:
        _fill_dormant_cascade(res, n_stages, t_k_1, s_1_eval, t_sea_k, s_sea)
        return

    # 5. Recompute final profile & verify full physical closure before accepting
    # fixed-point result; hand off cleanly to 1-D bracketed shooting if any check fails.
    if fp_ok:
        if not _compute_normalized_profile(
            n_stages, t_k, s, recovery_ratio,
            x_cur, y_cur, bpe_cur, t_v_cur, latent_cur,
        ):
            fp_ok = False
        else:
            var sum_bpe_fin: Float64 = 0.0
            var sum_r_fin: Float64 = 0.0
            var sum_x_fin: Float64 = 0.0
            for i in range(n_stages):
                var xi = x_cur[i]
                var yi = y_cur[i]
                if xi <= 0.0 or yi <= 0.0 or not isfinite(xi) or not isfinite(yi):
                    fp_ok = False
                    break
                if i >= 1 and t_v_cur[i - 1] <= t_k[i]:
                    fp_ok = False
                    break
                sum_x_fin += xi
                sum_bpe_fin += bpe_cur[i]
                sum_r_fin += xi * latent_cur[i] * (
                    inv_ua_wall if i < n_stages - 1 else inv_ua_hull
                )
            if fp_ok:
                if (
                    t_v_cur[n_stages - 1] <= t_sea_k
                    or abs(sum_x_fin - recovery_ratio) > 1.0e-7
                    or sum_r_fin <= 0.0
                ):
                    fp_ok = False
                else:
                    var dt_avail_fin = dt_total - sum_bpe_fin
                    if dt_avail_fin <= 0.0:
                        fp_ok = False
                    else:
                        m_dot_f = dt_avail_fin / sum_r_fin
                        if not isfinite(m_dot_f) or m_dot_f <= 0.0:
                            fp_ok = False
            if fp_ok:
                for i in range(1, n_stages):
                    var q_w_i = m_dot_f * x_cur[i - 1] * latent_cur[i - 1]
                    var q_w_cond = ua_wall * (t_v_cur[i - 1] - t_k[i])
                    if abs(q_w_i - q_w_cond) > 1.0e-6 * max(q_w_i, 1.0):
                        fp_ok = False
                        break
            if fp_ok:
                var q_h = m_dot_f * x_cur[n_stages - 1] * latent_cur[n_stages - 1]
                var q_h_cond = ua_hull * (t_v_cur[n_stages - 1] - t_sea_k)
                if abs(q_h - q_h_cond) > 1.0e-6 * max(q_h, 1.0):
                    fp_ok = False

    if not fp_ok:
        var shoot_code = _solve_cascade_bracketed_shooting(
            t_k_1, s_1_eval, n_stages, ua_wall, ua_hull, t_sea_k, recovery_ratio,
            m_dot_f, x_cur, y_cur, t_k, s, bpe_cur, t_v_cur, latent_cur,
        )
        if shoot_code == 1:
            _fill_dormant_cascade(res, n_stages, t_k_1, s_1_eval, t_sea_k, s_sea)
            return
        if shoot_code != 0 or m_dot_f <= 0.0:
            _fill_infeasible_cascade(res, n_stages, t_k_1, s_1, t_sea_k, s_sea)
            return

    # 6. Strict domain, positivity & monotonicity checks
    for i in range(n_stages):
        if not _domain_valid_stage(t_k[i], s[i], allow_trial_extrapolation):
            _fill_infeasible_cascade(res, n_stages, t_k_1, s_1, t_sea_k, s_sea)
            return
        if x_cur[i] <= 0.0 or y_cur[i] <= 0.0:
            _fill_infeasible_cascade(res, n_stages, t_k_1, s_1, t_sea_k, s_sea)
            return

    for i in range(1, n_stages):
        if t_v_cur[i - 1] <= t_k[i]:
            _fill_dormant_cascade(res, n_stages, t_k_1, s_1_eval, t_sea_k, s_sea)
            return
    if t_v_cur[n_stages - 1] <= t_sea_k:
        _fill_dormant_cascade(res, n_stages, t_k_1, s_1_eval, t_sea_k, s_sea)
        return

    # 7. Universal final physical closure check
    var sum_x = _sum_n(x_cur, n_stages)
    if x_cur[0] <= 0.0 or abs(sum_x - recovery_ratio) > 1.0e-7:
        _fill_infeasible_cascade(res, n_stages, t_k_1, s_1, t_sea_k, s_sea)
        return

    res.status = STATUS_OK
    res.m_dot_feed = m_dot_f
    var m_d_tot: Float64 = 0.0
    for i in range(n_stages):
        var mdi = m_dot_f * x_cur[i]
        var mbi = m_dot_f * y_cur[i]
        res.m_dot_d[i] = mdi
        res.m_dot_b[i] = mbi
        res.t_k[i] = t_k[i]
        res.t_v[i] = t_v_cur[i]
        res.bpe[i] = bpe_cur[i]
        res.s[i] = s[i]
        m_d_tot += mdi
    res.m_dot_d_total = m_d_tot

    for i in range(1, n_stages):
        var q_w_i = res.m_dot_d[i - 1] * latent_cur[i - 1]
        var q_w_cond = ua_wall * (t_v_cur[i - 1] - t_k[i])
        if abs(q_w_i - q_w_cond) > 1.0e-6 * max(q_w_i, 1.0):
            _fill_infeasible_cascade(res, n_stages, t_k_1, s_1, t_sea_k, s_sea)
            return

    var q_hull = res.m_dot_d[n_stages - 1] * latent_cur[n_stages - 1]
    var q_hull_cond = ua_hull * (t_v_cur[n_stages - 1] - t_sea_k)
    if abs(q_hull - q_hull_cond) > 1.0e-6 * max(q_hull, 1.0):
        _fill_infeasible_cascade(res, n_stages, t_k_1, s_1, t_sea_k, s_sea)
        return
    res.q_hull = q_hull


# ---------------------------------------------------------------------------
# Section 5: Adaptive Dormand-Prince RK45 Diurnal Solver (PHYSICS_SPEC §4.2)
# ---------------------------------------------------------------------------
struct SweepCellMetrics(Copyable, Movable):
    var m_distillate_kg: Float64
    var gor: Float64
    var t_k_1_peak: Float64
    var min_scaling_margin_k: Float64
    var status_code: Int

    def __init__(out self):
        self.m_distillate_kg = 0.0
        self.gor = 0.0
        self.t_k_1_peak = 0.0
        self.min_scaling_margin_k = 0.0
        self.status_code = STATUS_DORMANT


@inline(.always)
def _near_domain_boundary(t_k_1: Float64, s_1: Float64) -> Bool:
    return (
        t_k_1 >= T_BRINE_MAX_K - T_BOUNDARY_MARGIN_K
        or t_k_1 <= T_BRINE_MIN_K + T_BOUNDARY_MARGIN_K
        or s_1 >= S_BRINE_MAX_KG_KG - S_BOUNDARY_MARGIN
        or s_1 <= S_BRINE_MIN_KG_KG + S_BOUNDARY_MARGIN
    )


@inline(.always)
def _recover_stage1_state(
    m_salt_1: Float64,
    h_1: Float64,
    holdup_mass_1_kg: Float64,
    t_guess_k: Float64,
    allow_trial_extrapolation: Bool,
) -> Tuple[Bool, Float64, Float64]:
    if not (isfinite(m_salt_1) and isfinite(h_1)):
        return (False, t_guess_k, 0.0)
    var s_1 = m_salt_1 / holdup_mass_1_kg
    var s_eval: Float64
    if allow_trial_extrapolation:
        if s_1 < S_TRIAL_MIN_KG_KG or s_1 > S_TRIAL_MAX_KG_KG:
            return (False, t_guess_k, s_1)
        s_eval = max(0.0, s_1)
    else:
        if s_1 < S_BRINE_MIN_KG_KG or s_1 > S_BRINE_MAX_KG_KG:
            return (False, t_guess_k, s_1)
        s_eval = s_1

    var inv = temperature_from_enthalpy_sw(h_1 / holdup_mass_1_kg, s_eval, t_guess_k)
    if not inv[0] or not isfinite(inv[1]):
        return (False, t_guess_k, s_1)
    var t_k_1 = inv[1]
    if allow_trial_extrapolation:
        if t_k_1 < T_TRIAL_MIN_K or t_k_1 > T_TRIAL_MAX_K:
            return (False, t_guess_k, s_1)
    else:
        if t_k_1 < T_BRINE_MIN_K or t_k_1 > T_BRINE_MAX_K:
            return (False, t_guess_k, s_1)
    return (True, t_k_1, s_1)


@inline(.always)
def _dense_poly_weights(u: Float64) -> Array[Float64, 7]:
    """Compute SciPy RK45 4th-order dense output weights p_s(u) for s=0..6."""
    var u2 = u * u
    var u3 = u2 * u
    var u4 = u2 * u2
    var w = Array[Float64, 7](fill=0.0)
    w[0] = DP_P00 * u + DP_P01 * u2 + DP_P02 * u3 + DP_P03 * u4
    w[1] = 0.0
    w[2] = DP_P21 * u2 + DP_P22 * u3 + DP_P23 * u4
    w[3] = DP_P31 * u2 + DP_P32 * u3 + DP_P33 * u4
    w[4] = DP_P41 * u2 + DP_P42 * u3 + DP_P43 * u4
    w[5] = DP_P51 * u2 + DP_P52 * u3 + DP_P53 * u4
    w[6] = DP_P61 * u2 + DP_P62 * u3 + DP_P63 * u4
    return w^


@inline(.always)
def _dense_eval_scalar(
    idx: Int,
    u: Float64,
    h: Float64,
    y_prev: Array[Float64, STATE_CAP],
    k0: Array[Float64, STATE_CAP],
    k2: Array[Float64, STATE_CAP],
    k3: Array[Float64, STATE_CAP],
    k4: Array[Float64, STATE_CAP],
    k5: Array[Float64, STATE_CAP],
    k6: Array[Float64, STATE_CAP],
) -> Float64:
    var w = _dense_poly_weights(u)
    return y_prev[idx] + h * (
        w[0] * k0[idx]
        + w[2] * k2[idx]
        + w[3] * k3[idx]
        + w[4] * k4[idx]
        + w[5] * k5[idx]
        + w[6] * k6[idx]
    )


def _dense_eval_state(
    u: Float64,
    h: Float64,
    y_prev: Array[Float64, STATE_CAP],
    k0: Array[Float64, STATE_CAP],
    k2: Array[Float64, STATE_CAP],
    k3: Array[Float64, STATE_CAP],
    k4: Array[Float64, STATE_CAP],
    k5: Array[Float64, STATE_CAP],
    k6: Array[Float64, STATE_CAP],
    mut y_out: Array[Float64, STATE_CAP],
):
    var w = _dense_poly_weights(u)
    var w0 = SIMD[DType.float64, SIMD_F64_WIDTH](h * w[0])
    var w2 = SIMD[DType.float64, SIMD_F64_WIDTH](h * w[2])
    var w3 = SIMD[DType.float64, SIMD_F64_WIDTH](h * w[3])
    var w4 = SIMD[DType.float64, SIMD_F64_WIDTH](h * w[4])
    var w5 = SIMD[DType.float64, SIMD_F64_WIDTH](h * w[5])
    var w6 = SIMD[DType.float64, SIMD_F64_WIDTH](h * w[6])
    var p_y = y_prev.unsafe_ptr()
    var p0 = k0.unsafe_ptr()
    var p2 = k2.unsafe_ptr()
    var p3 = k3.unsafe_ptr()
    var p4 = k4.unsafe_ptr()
    var p5 = k5.unsafe_ptr()
    var p6 = k6.unsafe_ptr()
    var p_out = y_out.unsafe_ptr()
    comptime for blk in range(STATE_CAP // SIMD_F64_WIDTH):
        comptime off = blk * SIMD_F64_WIDTH
        var v = (
            p_y.unsafe_load[width=SIMD_F64_WIDTH](off)
            + w0 * p0.unsafe_load[width=SIMD_F64_WIDTH](off)
            + w2 * p2.unsafe_load[width=SIMD_F64_WIDTH](off)
            + w3 * p3.unsafe_load[width=SIMD_F64_WIDTH](off)
            + w4 * p4.unsafe_load[width=SIMD_F64_WIDTH](off)
            + w5 * p5.unsafe_load[width=SIMD_F64_WIDTH](off)
            + w6 * p6.unsafe_load[width=SIMD_F64_WIDTH](off)
        )
        p_out.unsafe_store[width=SIMD_F64_WIDTH](off, v)


def _solve_diurnal_core(
    params: ImmPointer[Float64, _],
    time_ptr: ImmPointer[Float64, _],
    dni_ptr: ImmPointer[Float64, _],
    dhi_ptr: ImmPointer[Float64, _],
    zen_ptr: ImmPointer[Float64, _],
    num_steps: Int,
    sin_phases: ImmPointer[Float64, _],
    write_telemetry: Bool,
    out_tel: MutPointer[Float64, MutUnsafeUntrackedOrigin],
    max_substep_s: Float64,
    rtol: Float64,
    atol: Float64,
) -> SweepCellMetrics:
    """Core pure-SI segment-by-segment adaptive Dormand-Prince RK45 solver.

    Zero heap allocations; supports both full telemetry output (8*K + 86) and
    compact 5-metric sweep evaluation.
    """
    var a_ap = params.unsafe_offset(P_APERTURE_AREA_M2).unsafe_load()
    var c_ratio = params.unsafe_offset(P_CONCENTRATION_RATIO).unsafe_load()
    var n_stages = Int(round(params.unsafe_offset(P_N_STAGES).unsafe_load()))
    var u_wall = params.unsafe_offset(P_U_WALL_W_M2_K).unsafe_load()
    var a_wall = params.unsafe_offset(P_A_WALL_M2).unsafe_load()
    var u_hull = params.unsafe_offset(P_U_HULL_W_M2_K).unsafe_load()
    var a_hull = params.unsafe_offset(P_A_HULL_M2).unsafe_load()
    var t_sea = params.unsafe_offset(P_T_SEA_K).unsafe_load()
    var s_sea = params.unsafe_offset(P_S_SEA_KG_KG).unsafe_load()
    var t_amb = params.unsafe_offset(P_T_AMB_K).unsafe_load()
    var r_w = params.unsafe_offset(P_RECOVERY_RATIO).unsafe_load()
    var m_1 = params.unsafe_offset(P_HOLDUP_MASS_1_KG).unsafe_load()
    var u_win = params.unsafe_offset(P_U_WIN_W_M2_K).unsafe_load()
    var ua_shell = params.unsafe_offset(P_UA_SHELL_W_K).unsafe_load()
    var tau_clean = params.unsafe_offset(P_TAU_CLEAN).unsafe_load()
    var tau_spray = params.unsafe_offset(P_TAU_SPRAY).unsafe_load()
    var alpha_vol = params.unsafe_offset(P_ALPHA_VOL).unsafe_load()
    var sigma_beam = params.unsafe_offset(P_SIGMA_BEAM_RAD).unsafe_load()
    var theta_max = params.unsafe_offset(P_THETA_MAX_RAD).unsafe_load()
    var tracking_mode = Int(
        round(params.unsafe_offset(P_OPTICAL_TRACKING_MODE).unsafe_load())
    )

    var ua_wall = u_wall * a_wall
    var ua_hull = u_hull * a_hull
    var ua_loss = u_win * (a_ap / c_ratio) + ua_shell
    var opt_eff_const = tau_clean * tau_spray * alpha_vol
    var h_feed_spec = h_sw(t_sea, s_sea)
    var state_dim = Y_STAGE_MD_BASE + n_stages

    # Precompute wave-averaged capture once in DIURNAL_TRACKING mode
    var cached_diurnal_eta_bar: Float64 = 0.0
    if tracking_mode == 0:
        cached_diurnal_eta_bar = wave_averaged_capture_simd(
            c_ratio, theta_max, 0.0, sigma_beam, sin_phases
        )

    var ua_max = max(max(ua_wall, ua_hull), max(ua_loss, 1.0))
    var tau_char = (m_1 * 3800.0) / ua_max
    var rk45_cap = min(max_substep_s, max(0.05, 0.5 * tau_char))
    var s_1_guaranteed_safe_max = S_BRINE_MAX_KG_KG * (1.0 - r_w)

    # Initial conserved state
    var y0 = Array[Float64, STATE_CAP](fill=0.0)
    y0[Y_M_SALT_1] = m_1 * s_sea
    y0[Y_H_1] = m_1 * h_feed_spec
    var y_cur = y0.copy()

    var t_guess = t_sea
    var warm = CascadeWarmStart()
    var has_last_eval = False
    var last_eval_m_salt: Float64 = 0.0
    var last_eval_h_1: Float64 = 0.0
    # Single reusable stack-resident CascadeResult buffer (eliminates 608-byte copies)
    var cas_buf = CascadeResult()
    var cas_val_buf = CascadeResult()

    # Accepted-trajectory extrema & activity trackers
    var traj_t_k_1_peak = t_sea
    var traj_s_max = s_sea
    var traj_stage_min_margin = Array[Float64, MAX_STAGES](fill=1.0e300)
    var traj_stage_ever_active = Array[Bool, MAX_STAGES](fill=False)
    var traj_any_active = False

    # Segment forcing endpoints (exact piecewise-linear interpolation on [t_a, t_b])
    var seg_ta: Float64 = time_ptr.unsafe_offset(0).unsafe_load()
    var seg_inv_span: Float64 = 0.0
    var seg_dni_a: Float64 = dni_ptr.unsafe_offset(0).unsafe_load()
    var seg_dni_d: Float64 = 0.0
    var seg_dhi_a: Float64 = dhi_ptr.unsafe_offset(0).unsafe_load()
    var seg_dhi_d: Float64 = 0.0
    var seg_zen_a: Float64 = zen_ptr.unsafe_offset(0).unsafe_load()
    var seg_zen_d: Float64 = 0.0

    # Exact zero-approximation scalar cache for FIXED_ZENITH identical theta_z evaluations
    var has_zen_cache = False
    var cached_zen_rad: Float64 = 0.0
    var cached_zen_eta: Float64 = 0.0

    def eval_rhs_trial(
        t_s: Float64,
        y: Array[Float64, STATE_CAP],
        mut dy: Array[Float64, STATE_CAP],
    ) {
        imm a_ap,
        imm c_ratio,
        imm n_stages,
        imm ua_wall,
        imm ua_hull,
        imm ua_loss,
        imm opt_eff_const,
        imm t_sea,
        imm s_sea,
        imm t_amb,
        imm r_w,
        imm m_1,
        imm h_feed_spec,
        imm theta_max,
        imm sigma_beam,
        imm tracking_mode,
        imm cached_diurnal_eta_bar,
        imm sin_phases,
        imm seg_ta,
        imm seg_inv_span,
        imm seg_dni_a,
        imm seg_dni_d,
        imm seg_dhi_a,
        imm seg_dhi_d,
        imm seg_zen_a,
        imm seg_zen_d,
        mut has_zen_cache,
        mut cached_zen_rad,
        mut cached_zen_eta,
        mut t_guess,
        mut warm,
        mut has_last_eval,
        mut last_eval_m_salt,
        mut last_eval_h_1,
        mut cas_buf,
    } -> Bool:
        """Evaluate ODE RHS in-place at trial point; returns True on trial overflow/fault."""
        var m_salt_val = y[Y_M_SALT_1]
        var h_1_val = y[Y_H_1]
        var rec = _recover_stage1_state(m_salt_val, h_1_val, m_1, t_guess, True)
        if not rec[0]:
            return True
        var t_k_1 = rec[1]
        var s_1 = rec[2]
        var s_1_eval = max(0.0, s_1)
        t_guess = t_k_1

        var w_lin = clamp((t_s - seg_ta) * seg_inv_span, 0.0, 1.0)
        var dni = seg_dni_a + w_lin * seg_dni_d
        var dhi = seg_dhi_a + w_lin * seg_dhi_d
        var theta_z = seg_zen_a + w_lin * seg_zen_d

        var cos_inc = max(0.0, cos(theta_z))
        var e_ap_inc_rate = a_ap * (max(0.0, dni) * cos_inc + max(0.0, dhi))
        var direct_flux: Float64 = 0.0
        if dni > 0.0 and cos_inc > 0.0:
            var eta_bar: Float64
            if tracking_mode == 0:
                eta_bar = cached_diurnal_eta_bar
            else:
                if has_zen_cache and theta_z == cached_zen_rad:
                    eta_bar = cached_zen_eta
                else:
                    eta_bar = wave_averaged_capture_simd(
                        c_ratio, theta_max, theta_z, sigma_beam, sin_phases
                    )
                    has_zen_cache = True
                    cached_zen_rad = theta_z
                    cached_zen_eta = eta_bar
            direct_flux = dni * cos_inc * eta_bar
        var q_solar = opt_eff_const * a_ap * (
            direct_flux + max(0.0, dhi) / c_ratio
        )
        var q_loss_1 = receiver_heat_loss_w(t_k_1, t_amb, ua_loss)

        solve_med_cascade_inplace(
            cas_buf, t_k_1, s_1, n_stages, ua_wall, ua_hull, t_sea, s_sea, r_w, warm, True
        )
        if cas_buf.status == STATUS_INFEASIBLE:
            return True
        has_last_eval = True
        last_eval_m_salt = m_salt_val
        last_eval_h_1 = h_1_val
        if cas_buf.status == STATUS_OK:
            warm.valid = True
            for i in range(n_stages):
                warm.t_k[i] = cas_buf.t_k[i]
                warm.s[i] = cas_buf.s[i]
        else:
            warm.valid = False

        var m_dot_f = cas_buf.m_dot_feed
        var m_dot_d1 = cas_buf.m_dot_d[0]
        var m_dot_b1 = cas_buf.m_dot_b[0]
        var m_dot_bn = cas_buf.m_dot_b[n_stages - 1]
        var s_n = cas_buf.s[n_stages - 1]
        var t_k_n = cas_buf.t_k[n_stages - 1]

        var h_1_spec = h_sw(t_k_1, s_1_eval)
        var h_v_1 = h_vapor(t_k_1, cas_buf.t_v[0])

        dy[Y_M_SALT_1] = m_dot_f * s_sea - m_dot_b1 * s_1_eval
        dy[Y_H_1] = (
            q_solar
            - q_loss_1
            + m_dot_f * h_feed_spec
            - m_dot_d1 * h_v_1
            - m_dot_b1 * h_1_spec
        )
        dy[Y_M_FEED] = m_dot_f
        dy[Y_M_BRINE_N] = m_dot_bn
        dy[Y_M_SALT_OUT] = m_dot_bn * s_n
        dy[Y_Q_SOLAR] = q_solar
        dy[Y_Q_LOSS_1] = q_loss_1
        dy[Y_Q_HULL] = cas_buf.q_hull
        dy[Y_H_FEED] = m_dot_f * h_feed_spec

        var h_dist_rate: Float64 = 0.0
        for i in range(n_stages):
            var m_di = cas_buf.m_dot_d[i]
            dy[Y_STAGE_MD_BASE + i] = m_di
            if m_di > 0.0:
                h_dist_rate += m_di * h_f_w(cas_buf.t_v[i])
        dy[Y_H_DIST] = h_dist_rate
        dy[Y_H_BRINE_N] = m_dot_bn * h_sw(t_k_n, s_n) if m_dot_bn > 0.0 else 0.0

        var carnot = max(0.0, 1.0 - t_sea / t_k_1)
        dy[Y_XI_IN] = q_solar * carnot
        dy[Y_XI_LOSS_1] = q_loss_1 * carnot
        dy[Y_E_AP_INC] = e_ap_inc_rate
        return False

    def validate_and_record_accepted(
        y: Array[Float64, STATE_CAP],
        allow_fsal_cache: Bool,
        skip_safe_cascade: Bool,
        mut out_margins: Array[Float64, MAX_STAGES],
    ) {
        imm n_stages,
        imm ua_wall,
        imm ua_hull,
        imm t_sea,
        imm s_sea,
        imm r_w,
        imm m_1,
        imm s_1_guaranteed_safe_max,
        mut t_guess,
        mut warm,
        imm has_last_eval,
        imm last_eval_m_salt,
        imm last_eval_h_1,
        imm cas_buf,
        mut cas_val_buf,
        mut traj_t_k_1_peak,
        mut traj_s_max,
        mut traj_stage_min_margin,
        mut traj_stage_ever_active,
        mut traj_any_active,
    } -> Tuple[Bool, Float64, Float64]:
        for i in range(n_stages):
            out_margins[i] = 1.0e300

        var m_salt_val = y[Y_M_SALT_1]
        var h_1_val = y[Y_H_1]
        var rec = _recover_stage1_state(m_salt_val, h_1_val, m_1, t_guess, False)
        if not rec[0]:
            return (False, t_guess, s_sea)
        var t_k_1 = rec[1]
        var s_1 = rec[2]
        t_guess = t_k_1

        var use_fsal = False
        var solved_local = False
        if allow_fsal_cache and has_last_eval:
            if last_eval_m_salt == m_salt_val and last_eval_h_1 == h_1_val:
                var all_in_dom = True
                for i in range(n_stages):
                    var ti = cas_buf.t_k[i]
                    var si = cas_buf.s[i]
                    if not (
                        T_BRINE_MIN_K <= ti
                        and ti <= T_BRINE_MAX_K
                        and S_BRINE_MIN_KG_KG <= si
                        and si <= S_BRINE_MAX_KG_KG
                    ):
                        all_in_dom = False
                        break
                if all_in_dom:
                    use_fsal = True

        # Restrict skip_safe_cascade strictly to N == 1 so downstream metallic
        # stages (2..N) scaling margins are never hidden at accepted midpoints.
        var skip_n1_safe = (
            skip_safe_cascade and n_stages == 1 and s_1 <= s_1_guaranteed_safe_max
        )
        if not use_fsal and not skip_n1_safe:
            if (t_k_1 - bpe_sw(t_k_1, s_1)) <= t_sea:
                if t_k_1 > traj_t_k_1_peak:
                    traj_t_k_1_peak = t_k_1
                if s_1 > traj_s_max:
                    traj_s_max = s_1
                var sc1_m = stage_scaling_margin_k(t_k_1, s_1, True)
                out_margins[0] = sc1_m
                if sc1_m < traj_stage_min_margin[0]:
                    traj_stage_min_margin[0] = sc1_m
                traj_stage_ever_active[0] = True
                return (True, t_k_1, s_1)

            solve_med_cascade_inplace(
                cas_val_buf, t_k_1, s_1, n_stages, ua_wall, ua_hull,
                t_sea, s_sea, r_w, warm, False,
            )
            if cas_val_buf.status == STATUS_INFEASIBLE:
                return (False, t_k_1, s_1)
            solved_local = True
            if cas_val_buf.status == STATUS_OK:
                warm.valid = True
                for i in range(n_stages):
                    warm.t_k[i] = cas_val_buf.t_k[i]
                    warm.s[i] = cas_val_buf.s[i]

        if t_k_1 > traj_t_k_1_peak:
            traj_t_k_1_peak = t_k_1
        if s_1 > traj_s_max:
            traj_s_max = s_1
        var sc1_m = stage_scaling_margin_k(t_k_1, s_1, True)
        out_margins[0] = sc1_m
        if sc1_m < traj_stage_min_margin[0]:
            traj_stage_min_margin[0] = sc1_m
        traj_stage_ever_active[0] = True

        if use_fsal:
            if cas_buf.status == STATUS_OK:
                traj_any_active = True
                for i in range(1, n_stages):
                    var s_i = cas_buf.s[i]
                    if s_i > traj_s_max:
                        traj_s_max = s_i
                    var m_i = stage_scaling_margin_k(cas_buf.t_k[i], s_i, False)
                    out_margins[i] = m_i
                    if m_i < traj_stage_min_margin[i]:
                        traj_stage_min_margin[i] = m_i
                    traj_stage_ever_active[i] = True
        elif solved_local:
            if cas_val_buf.status == STATUS_OK:
                traj_any_active = True
                for i in range(1, n_stages):
                    var s_i = cas_val_buf.s[i]
                    if s_i > traj_s_max:
                        traj_s_max = s_i
                    var m_i = stage_scaling_margin_k(cas_val_buf.t_k[i], s_i, False)
                    out_margins[i] = m_i
                    if m_i < traj_stage_min_margin[i]:
                        traj_stage_min_margin[i] = m_i
                    traj_stage_ever_active[i] = True
        elif (t_k_1 - bpe_sw(t_k_1, s_1)) > t_sea and n_stages == 1:
            traj_any_active = True

        return (True, t_k_1, s_1)

    # Telemetry sample recorder for grid index k (used only when write_telemetry=True)
    var k_peak_md: Int = 0
    var best_md_dot: Float64 = -1.0
    var k_peak_t1: Int = 0
    var best_t1_sample: Float64 = -1.0e300
    var any_step_fault = False
    var any_step_ok = False
    var warm_post = CascadeWarmStart()
    var cas_post = CascadeResult()

    def record_sample_k(
        k: Int,
        y_k: Array[Float64, STATE_CAP],
        is_faulted: Bool,
    ) {
        imm write_telemetry,
        imm out_tel,
        imm num_steps,
        imm dni_ptr,
        imm dhi_ptr,
        imm zen_ptr,
        imm a_ap,
        imm c_ratio,
        imm n_stages,
        imm ua_wall,
        imm ua_hull,
        imm ua_loss,
        imm opt_eff_const,
        imm t_sea,
        imm s_sea,
        imm t_amb,
        imm r_w,
        imm m_1,
        imm theta_max,
        imm sigma_beam,
        imm tracking_mode,
        imm cached_diurnal_eta_bar,
        imm sin_phases,
        mut t_guess,
        mut warm_post,
        mut cas_post,
        mut traj_t_k_1_peak,
        mut traj_s_max,
        mut traj_stage_min_margin,
        mut traj_stage_ever_active,
        mut traj_any_active,
        mut k_peak_md,
        mut best_md_dot,
        mut k_peak_t1,
        mut best_t1_sample,
        mut any_step_fault,
        mut any_step_ok,
    } -> Bool:
        if not write_telemetry:
            return is_faulted
        var dni_k = dni_ptr.unsafe_offset(k).unsafe_load()
        var dhi_k = dhi_ptr.unsafe_offset(k).unsafe_load()
        var zen_k = zen_ptr.unsafe_offset(k).unsafe_load()
        var q_solar_k = absorbed_solar_power_w(
            dni_k, dhi_k, zen_k, a_ap, c_ratio, opt_eff_const,
            theta_max, sigma_beam, tracking_mode, cached_diurnal_eta_bar, sin_phases,
        )
        out_tel.unsafe_offset(CH_Q_SOLAR_W * num_steps + k).unsafe_store(q_solar_k)

        var rec = _recover_stage1_state(y_k[Y_M_SALT_1], y_k[Y_H_1], m_1, t_guess, False)
        if not rec[0]:
            any_step_fault = True
            out_tel.unsafe_offset(CH_T_K_1 * num_steps + k).unsafe_store(t_guess)
            out_tel.unsafe_offset(CH_S_1_KG_KG * num_steps + k).unsafe_store(s_sea)
            out_tel.unsafe_offset(CH_M_DOT_DISTILLATE_TOTAL_KG_S * num_steps + k).unsafe_store(0.0)
            out_tel.unsafe_offset(CH_Q_LOSS_1_W * num_steps + k).unsafe_store(0.0)
            out_tel.unsafe_offset(CH_Q_HULL_W * num_steps + k).unsafe_store(0.0)
            out_tel.unsafe_offset(CH_MIN_SCALING_MARGIN_K * num_steps + k).unsafe_store(0.0)
            out_tel.unsafe_offset(CH_STEP_STATUS_CODE * num_steps + k).unsafe_store(Float64(STATUS_INFEASIBLE))
            if t_guess > best_t1_sample:
                best_t1_sample = t_guess
                k_peak_t1 = k
            if 0.0 > best_md_dot:
                best_md_dot = 0.0
                k_peak_md = k
            return True

        var t_k_1 = rec[1]
        var s_1 = rec[2]
        t_guess = t_k_1
        var q_loss_k = receiver_heat_loss_w(t_k_1, t_amb, ua_loss)

        solve_med_cascade_inplace(
            cas_post, t_k_1, s_1, n_stages, ua_wall, ua_hull, t_sea, s_sea, r_w, warm_post, False
        )
        if cas_post.status == STATUS_OK:
            warm_post.valid = True
            for i in range(n_stages):
                warm_post.t_k[i] = cas_post.t_k[i]
                warm_post.s[i] = cas_post.s[i]
        else:
            warm_post.valid = False

        var md_tot_k = 0.0 if is_faulted else cas_post.m_dot_d_total
        var q_hull_k = 0.0 if is_faulted else cas_post.q_hull
        var fault_now = is_faulted or (cas_post.status == STATUS_INFEASIBLE)
        var step_code = STATUS_INFEASIBLE if fault_now else cas_post.status
        if fault_now:
            any_step_fault = True
        elif step_code == STATUS_OK:
            any_step_ok = True

        var step_min_margin = stage_scaling_margin_k(cas_post.t_k[0], cas_post.s[0], True)
        for i in range(1, n_stages):
            var mi = stage_scaling_margin_k(cas_post.t_k[i], cas_post.s[i], False)
            if mi < step_min_margin:
                step_min_margin = mi

        if not is_faulted:
            if t_k_1 > traj_t_k_1_peak:
                traj_t_k_1_peak = t_k_1
            var sc1 = stage_scaling_margin_k(cas_post.t_k[0], cas_post.s[0], True)
            if sc1 < traj_stage_min_margin[0]:
                traj_stage_min_margin[0] = sc1
            traj_stage_ever_active[0] = True
            if cas_post.status == STATUS_OK:
                traj_any_active = True
                for i in range(1, n_stages):
                    var mi = stage_scaling_margin_k(cas_post.t_k[i], cas_post.s[i], False)
                    if mi < traj_stage_min_margin[i]:
                        traj_stage_min_margin[i] = mi
                    traj_stage_ever_active[i] = True
                    if cas_post.s[i] > traj_s_max:
                        traj_s_max = cas_post.s[i]
                if cas_post.s[0] > traj_s_max:
                    traj_s_max = cas_post.s[0]
            else:
                if s_1 > traj_s_max:
                    traj_s_max = s_1

        out_tel.unsafe_offset(CH_T_K_1 * num_steps + k).unsafe_store(t_k_1)
        out_tel.unsafe_offset(CH_S_1_KG_KG * num_steps + k).unsafe_store(s_1)
        out_tel.unsafe_offset(CH_M_DOT_DISTILLATE_TOTAL_KG_S * num_steps + k).unsafe_store(md_tot_k)
        out_tel.unsafe_offset(CH_Q_LOSS_1_W * num_steps + k).unsafe_store(q_loss_k)
        out_tel.unsafe_offset(CH_Q_HULL_W * num_steps + k).unsafe_store(q_hull_k)
        out_tel.unsafe_offset(CH_MIN_SCALING_MARGIN_K * num_steps + k).unsafe_store(step_min_margin)
        out_tel.unsafe_offset(CH_STEP_STATUS_CODE * num_steps + k).unsafe_store(Float64(step_code))

        if md_tot_k > best_md_dot:
            best_md_dot = md_tot_k
            k_peak_md = k
        if t_k_1 > best_t1_sample:
            best_t1_sample = t_k_1
            k_peak_t1 = k
        return fault_now

    # Validate initial state at k = 0
    var faulted = False
    var prev_stage_margins = Array[Float64, MAX_STAGES](fill=1.0e300)
    var mid_stage_margins = Array[Float64, MAX_STAGES](fill=1.0e300)
    var end_stage_margins = Array[Float64, MAX_STAGES](fill=1.0e300)
    var tmp_stage_margins = Array[Float64, MAX_STAGES](fill=1.0e300)
    var octile_margins = Array[Float64, 9 * MAX_STAGES](fill=1.0e300)
    var cas_opt_buf = CascadeResult()

    var v0 = validate_and_record_accepted(y0, False, False, prev_stage_margins)
    var t_cur = v0[1]
    var s_cur = v0[2]
    if not v0[0]:
        faulted = True
        for k in range(num_steps):
            _ = record_sample_k(k, y0, True)
    else:
        _ = record_sample_k(0, y_cur, False)

        # Reusable RK45 stage slope buffers (all stack-resident)
        var k0 = Array[Float64, STATE_CAP](fill=0.0)
        var k1 = Array[Float64, STATE_CAP](fill=0.0)
        var k2 = Array[Float64, STATE_CAP](fill=0.0)
        var k3 = Array[Float64, STATE_CAP](fill=0.0)
        var k4 = Array[Float64, STATE_CAP](fill=0.0)
        var k5 = Array[Float64, STATE_CAP](fill=0.0)
        var k6 = Array[Float64, STATE_CAP](fill=0.0)
        var y_tmp = Array[Float64, STATE_CAP](fill=0.0)
        var y_new = Array[Float64, STATE_CAP](fill=0.0)
        var y_dense = Array[Float64, STATE_CAP](fill=0.0)

        var prev_h: Float64 = -1.0
        var has_fsal_k0 = False

        for seg in range(num_steps - 1):
            var dni_k = dni_ptr.unsafe_offset(seg).unsafe_load()
            var dni_k1 = dni_ptr.unsafe_offset(seg + 1).unsafe_load()
            var dhi_k = dhi_ptr.unsafe_offset(seg).unsafe_load()
            var dhi_k1 = dhi_ptr.unsafe_offset(seg + 1).unsafe_load()
            var zen_k = zen_ptr.unsafe_offset(seg).unsafe_load()
            var zen_k1 = zen_ptr.unsafe_offset(seg + 1).unsafe_load()

            # Exact O(1) quiescent nighttime interval skip (never skips lit/zenith pulses)
            if (
                dni_k <= 0.0
                and dni_k1 <= 0.0
                and dhi_k <= 0.0
                and dhi_k1 <= 0.0
                and t_cur <= t_amb
                and (t_cur - bpe_sw(t_cur, s_cur)) <= t_sea
            ):
                has_fsal_k0 = False
                if record_sample_k(seg + 1, y_cur, False):
                    faulted = True
                    for k_rem in range(seg + 2, num_steps):
                        _ = record_sample_k(k_rem, y_cur, True)
                    break
                continue

            var t_a = time_ptr.unsafe_offset(seg).unsafe_load()
            var t_b = time_ptr.unsafe_offset(seg + 1).unsafe_load()
            var span = t_b - t_a
            seg_ta = t_a
            seg_inv_span = 1.0 / span
            seg_dni_a = dni_k
            seg_dni_d = dni_k1 - dni_k
            seg_dhi_a = dhi_k
            seg_dhi_d = dhi_k1 - dhi_k
            seg_zen_a = zen_k
            seg_zen_d = zen_k1 - zen_k

            var seg_max_step = min(span, rk45_cap)
            var t_sub = t_a
            if not has_fsal_k0:
                if eval_rhs_trial(t_sub, y_cur, k0):
                    faulted = True
                    for k_rem in range(seg + 1, num_steps):
                        _ = record_sample_k(k_rem, y_cur, True)
                    break

            # SciPy select_initial_step (Hairer-Norsett-Wanner) when no prev_h
            var h_abs: Float64
            if prev_h > 0.0:
                h_abs = min(seg_max_step, prev_h)
            else:
                var d0_sq: Float64 = 0.0
                var d1_sq: Float64 = 0.0
                for i in range(state_dim):
                    var sc = atol + abs(y_cur[i]) * rtol
                    var r0 = y_cur[i] / sc
                    var r1 = k0[i] / sc
                    d0_sq += r0 * r0
                    d1_sq += r1 * r1
                var d0 = sqrt(d0_sq / Float64(state_dim))
                var d1 = sqrt(d1_sq / Float64(state_dim))
                var h0: Float64
                if d0 < 1.0e-5 or d1 < 1.0e-5:
                    h0 = 1.0e-6
                else:
                    h0 = 0.01 * d0 / d1
                if h0 > seg_max_step:
                    h0 = seg_max_step
                for i in range(state_dim):
                    y_tmp[i] = y_cur[i] + h0 * k0[i]
                if eval_rhs_trial(t_sub + h0, y_tmp, k1):
                    h_abs = min(seg_max_step, max(1.0e-4, 0.1 * h0))
                else:
                    var d2_sq: Float64 = 0.0
                    for i in range(state_dim):
                        var sc = atol + abs(y_cur[i]) * rtol
                        var r2 = (k1[i] - k0[i]) / sc
                        d2_sq += r2 * r2
                    var d2 = sqrt(d2_sq / Float64(state_dim)) / h0
                    var h1: Float64
                    if d1 <= 1.0e-15 and d2 <= 1.0e-15:
                        h1 = max(1.0e-6, h0 * 1.0e-3)
                    else:
                        h1 = (0.01 / max(d1, d2)) ** 0.2
                    h_abs = min(seg_max_step, min(100.0 * h0, h1))

            var seg_faulted = False
            while t_sub < t_b:
                var min_step = 10.0 * ulp_f64_pos(max(abs(t_sub), 1.0))
                if h_abs > seg_max_step:
                    h_abs = seg_max_step
                elif h_abs < min_step:
                    h_abs = min_step

                var step_accepted = False
                var step_rejected = False
                var h_used: Float64 = 0.0

                while not step_accepted:
                    if h_abs < min_step:
                        seg_faulted = True
                        break
                    var h_before_clip = h_abs
                    var t_next = t_sub + h_abs
                    var clipped_to_tb = t_next >= t_b
                    if clipped_to_tb:
                        t_next = t_b
                    h_used = t_next - t_sub
                    if h_used <= 0.0:
                        seg_faulted = True
                        break

                    # 4-wide AVX2 SIMD stage updates across padded STATE_CAP = 28
                    var p_yc = y_cur.unsafe_ptr()
                    var p_k0 = k0.unsafe_ptr()
                    var p_k1 = k1.unsafe_ptr()
                    var p_k2 = k2.unsafe_ptr()
                    var p_k3 = k3.unsafe_ptr()
                    var p_k4 = k4.unsafe_ptr()
                    var p_k5 = k5.unsafe_ptr()
                    var p_yt = y_tmp.unsafe_ptr()
                    var p_yn = y_new.unsafe_ptr()

                    # Stage 2
                    var c21 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A21)
                    comptime for blk in range(STATE_CAP // SIMD_F64_WIDTH):
                        comptime off = blk * SIMD_F64_WIDTH
                        p_yt.unsafe_store[width=SIMD_F64_WIDTH](
                            off,
                            p_yc.unsafe_load[width=SIMD_F64_WIDTH](off)
                            + c21 * p_k0.unsafe_load[width=SIMD_F64_WIDTH](off),
                        )
                    var bad = eval_rhs_trial(t_sub + DP_C2 * h_used, y_tmp, k1)

                    # Stage 3
                    if not bad:
                        var c31 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A31)
                        var c32 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A32)
                        comptime for blk in range(STATE_CAP // SIMD_F64_WIDTH):
                            comptime off = blk * SIMD_F64_WIDTH
                            p_yt.unsafe_store[width=SIMD_F64_WIDTH](
                                off,
                                p_yc.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c31 * p_k0.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c32 * p_k1.unsafe_load[width=SIMD_F64_WIDTH](off),
                            )
                        bad = eval_rhs_trial(t_sub + DP_C3 * h_used, y_tmp, k2)

                    # Stage 4
                    if not bad:
                        var c41 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A41)
                        var c42 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A42)
                        var c43 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A43)
                        comptime for blk in range(STATE_CAP // SIMD_F64_WIDTH):
                            comptime off = blk * SIMD_F64_WIDTH
                            p_yt.unsafe_store[width=SIMD_F64_WIDTH](
                                off,
                                p_yc.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c41 * p_k0.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c42 * p_k1.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c43 * p_k2.unsafe_load[width=SIMD_F64_WIDTH](off),
                            )
                        bad = eval_rhs_trial(t_sub + DP_C4 * h_used, y_tmp, k3)

                    # Stage 5
                    if not bad:
                        var c51 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A51)
                        var c52 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A52)
                        var c53 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A53)
                        var c54 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A54)
                        comptime for blk in range(STATE_CAP // SIMD_F64_WIDTH):
                            comptime off = blk * SIMD_F64_WIDTH
                            p_yt.unsafe_store[width=SIMD_F64_WIDTH](
                                off,
                                p_yc.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c51 * p_k0.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c52 * p_k1.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c53 * p_k2.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c54 * p_k3.unsafe_load[width=SIMD_F64_WIDTH](off),
                            )
                        bad = eval_rhs_trial(t_sub + DP_C5 * h_used, y_tmp, k4)

                    # Stage 6
                    if not bad:
                        var c61 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A61)
                        var c62 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A62)
                        var c63 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A63)
                        var c64 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A64)
                        var c65 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_A65)
                        comptime for blk in range(STATE_CAP // SIMD_F64_WIDTH):
                            comptime off = blk * SIMD_F64_WIDTH
                            p_yt.unsafe_store[width=SIMD_F64_WIDTH](
                                off,
                                p_yc.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c61 * p_k0.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c62 * p_k1.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c63 * p_k2.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c64 * p_k3.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + c65 * p_k4.unsafe_load[width=SIMD_F64_WIDTH](off),
                            )
                        bad = eval_rhs_trial(t_next, y_tmp, k5)

                    # Stage 7 (5th-order candidate y_new + FSAL k6)
                    if not bad:
                        var b1 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_B1)
                        var b3 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_B3)
                        var b4 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_B4)
                        var b5 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_B5)
                        var b6 = SIMD[DType.float64, SIMD_F64_WIDTH](h_used * DP_B6)
                        comptime for blk in range(STATE_CAP // SIMD_F64_WIDTH):
                            comptime off = blk * SIMD_F64_WIDTH
                            p_yn.unsafe_store[width=SIMD_F64_WIDTH](
                                off,
                                p_yc.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + b1 * p_k0.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + b3 * p_k2.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + b4 * p_k3.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + b5 * p_k4.unsafe_load[width=SIMD_F64_WIDTH](off)
                                + b6 * p_k5.unsafe_load[width=SIMD_F64_WIDTH](off),
                            )
                        bad = eval_rhs_trial(t_next, y_new, k6)

                    if bad:
                        h_abs = h_used * 0.5
                        step_rejected = True
                        if h_abs < 1.0e-6:
                            seg_faulted = True
                            break
                        continue

                    # Error norm across active state_dim
                    var err_sq: Float64 = 0.0
                    for i in range(state_dim):
                        var err_i = h_used * (
                            DP_E1 * k0[i]
                            + DP_E3 * k2[i]
                            + DP_E4 * k3[i]
                            + DP_E5 * k4[i]
                            + DP_E6 * k5[i]
                            + DP_E7 * k6[i]
                        )
                        var scale_i = atol + max(abs(y_cur[i]), abs(y_new[i])) * rtol
                        var ratio = err_i / scale_i
                        err_sq += ratio * ratio
                    var err_norm = sqrt(err_sq / Float64(state_dim))

                    if not isfinite(err_norm):
                        seg_faulted = True
                        break

                    if err_norm < 1.0:
                        var factor: Float64
                        if err_norm == 0.0:
                            factor = RK45_MAX_FACTOR
                        else:
                            factor = min(
                                RK45_MAX_FACTOR,
                                RK45_SAFETY * (err_norm ** -0.2),
                            )
                        if step_rejected:
                            factor = min(1.0, factor)
                        var next_h = h_used * factor
                        # Do not carry artificially tiny boundary-sliver step size into next knot
                        if clipped_to_tb and not step_rejected and h_before_clip > next_h:
                            h_abs = h_before_clip
                        else:
                            h_abs = next_h
                        step_accepted = True
                    else:
                        var factor = max(
                            RK45_MIN_FACTOR,
                            RK45_SAFETY * (err_norm ** -0.2),
                        )
                        h_abs = h_used * factor
                        step_rejected = True

                if seg_faulted:
                    break

                # Strict accepted-trajectory endpoint validation (reusing FSAL cascade)
                var h1_prev = y_cur[Y_H_1]
                var dh1_prev = k0[Y_H_1]
                var h1_next = y_new[Y_H_1]
                var dh1_next = k6[Y_H_1]
                var t_prev_state = t_cur
                var s_prev_state = s_cur

                var v_end = validate_and_record_accepted(
                    y_new, True, True, end_stage_margins
                )
                if not v_end[0]:
                    seg_faulted = True
                    break
                var t_end_s = v_end[1]
                var s_end_s = v_end[2]

                # Dense-output midpoint validation (never skips Stages 2..N when active)
                _dense_eval_state(0.5, h_used, y_cur, k0, k2, k3, k4, k5, k6, y_dense)
                var h1_mid = y_dense[Y_H_1]
                var v_mid = validate_and_record_accepted(
                    y_dense, False, True, mid_stage_margins
                )
                if not v_mid[0]:
                    seg_faulted = True
                    break
                var t_mid_s = v_mid[1]
                var s_mid_s = v_mid[2]

                # Golden-section interior H_1(t) peak refinement
                var has_local_peak = (dh1_prev > 0.0 and dh1_next < 0.0) or (
                    h1_mid > h1_prev and h1_mid > h1_next
                )
                if has_local_peak:
                    var ga: Float64 = 0.0
                    var gb: Float64 = 1.0
                    var gc = gb - INV_PHI * (gb - ga)
                    var gd = ga + INV_PHI * (gb - ga)
                    var fc = _dense_eval_scalar(Y_H_1, gc, h_used, y_cur, k0, k2, k3, k4, k5, k6)
                    var fd = _dense_eval_scalar(Y_H_1, gd, h_used, y_cur, k0, k2, k3, k4, k5, k6)
                    for _ in range(26):
                        if fc < fd:
                            ga = gc
                            gc = gd
                            fc = fd
                            gd = ga + INV_PHI * (gb - ga)
                            fd = _dense_eval_scalar(Y_H_1, gd, h_used, y_cur, k0, k2, k3, k4, k5, k6)
                        else:
                            gb = gd
                            gd = gc
                            fd = fc
                            gc = gb - INV_PHI * (gb - ga)
                            fc = _dense_eval_scalar(Y_H_1, gc, h_used, y_cur, k0, k2, k3, k4, k5, k6)
                    var u_star = 0.5 * (ga + gb)
                    _dense_eval_state(u_star, h_used, y_cur, k0, k2, k3, k4, k5, k6, y_dense)
                    var v_star = validate_and_record_accepted(
                        y_dense, False, False, tmp_stage_margins
                    )
                    if not v_star[0]:
                        seg_faulted = True
                        break

                # Multi-stage (1..N) 9-point octile + golden-section scaling margin trough search
                # Captures off-midpoint & downstream-stage dips without requiring m_mid < min(m_prev, m_end).
                var needs_trough_scan = False
                var sal_or_cool = (
                    dh1_prev <= 0.0
                    or dh1_next <= 0.0
                    or abs(s_end_s - s_prev_state) > 1.0e-9 * max(1.0, s_prev_state)
                )
                for i in range(n_stages):
                    var mp = prev_stage_margins[i]
                    var mm = mid_stage_margins[i]
                    var me = end_stage_margins[i]
                    var m_min3 = min(mp, min(mm, me))
                    if m_min3 >= 1.0e200:
                        continue
                    var near_min = (m_min3 <= traj_stage_min_margin[i] + 1.0) or (m_min3 <= 4.0)
                    if not near_min:
                        continue
                    if mp >= 1.0e200 or mm >= 1.0e200 or me >= 1.0e200:
                        needs_trough_scan = True
                        break
                    var curv = mp - 2.0 * mm + me
                    var interior_vertex = (mm < min(mp, me)) or (
                        curv > -1.0e-6 and abs(me - mp) <= 3.0 * max(curv, 0.0) + 1.0e-6
                    )
                    if interior_vertex or (m_min3 <= 4.0 and (sal_or_cool or curv > -1.0e-6)):
                        needs_trough_scan = True
                        break

                var scanned_octiles = False
                if needs_trough_scan:
                    scanned_octiles = True
                    for i in range(n_stages):
                        octile_margins[0 * MAX_STAGES + i] = prev_stage_margins[i]
                        octile_margins[4 * MAX_STAGES + i] = mid_stage_margins[i]
                        octile_margins[8 * MAX_STAGES + i] = end_stage_margins[i]

                    var oct_idxs = [1, 2, 3, 5, 6, 7]
                    for oi in range(6):
                        var q = oct_idxs[oi]
                        var u_q = 0.125 * Float64(q)
                        _dense_eval_state(u_q, h_used, y_cur, k0, k2, k3, k4, k5, k6, y_dense)
                        var v_oct = validate_and_record_accepted(
                            y_dense, False, False, tmp_stage_margins
                        )
                        if not v_oct[0]:
                            seg_faulted = True
                            break
                        for i in range(n_stages):
                            octile_margins[q * MAX_STAGES + i] = tmp_stage_margins[i]
                    if seg_faulted:
                        break

                    # Per-stage 24-iter golden-section minimization on bracket [u_{q-1}, u_{q+1}]
                    for stg_i in range(n_stages):
                        var q_best = 0
                        var m_best = octile_margins[0 * MAX_STAGES + stg_i]
                        for q in range(1, 9):
                            var mq = octile_margins[q * MAX_STAGES + stg_i]
                            if mq < m_best:
                                m_best = mq
                                q_best = q
                        if m_best >= 1.0e200:
                            continue
                        if m_best > traj_stage_min_margin[stg_i] + 0.25:
                            continue

                        var q_lo = q_best - 1 if q_best > 0 else 0
                        var q_hi = q_best + 1 if q_best < 8 else 8
                        var ma = 0.125 * Float64(q_lo)
                        var mb = 0.125 * Float64(q_hi)

                        def eval_stage_margin_dense(
                            u_q: Float64,
                        ) {
                            imm stg_i,
                            imm n_stages,
                            imm ua_wall,
                            imm ua_hull,
                            imm t_sea,
                            imm s_sea,
                            imm r_w,
                            imm h_used,
                            imm m_1,
                            imm t_mid_s,
                            imm y_cur,
                            imm k0,
                            imm k2,
                            imm k3,
                            imm k4,
                            imm k5,
                            imm k6,
                            imm warm,
                            mut cas_opt_buf,
                        } -> Float64:
                            var ms_q = _dense_eval_scalar(
                                Y_M_SALT_1, u_q, h_used, y_cur, k0, k2, k3, k4, k5, k6
                            )
                            var h1_q = _dense_eval_scalar(
                                Y_H_1, u_q, h_used, y_cur, k0, k2, k3, k4, k5, k6
                            )
                            var rq = _recover_stage1_state(ms_q, h1_q, m_1, t_mid_s, True)
                            if not rq[0]:
                                return 1.0e6
                            var tk1_q = rq[1]
                            var s1_q = max(0.0, rq[2])
                            if stg_i == 0:
                                return stage_scaling_margin_k(tk1_q, s1_q, True)
                            solve_med_cascade_inplace(
                                cas_opt_buf, tk1_q, s1_q, n_stages, ua_wall, ua_hull,
                                t_sea, s_sea, r_w, warm, True,
                            )
                            if cas_opt_buf.status != STATUS_OK:
                                return 1.0e6
                            return stage_scaling_margin_k(
                                cas_opt_buf.t_k[stg_i], cas_opt_buf.s[stg_i], False
                            )

                        var mc = mb - INV_PHI * (mb - ma)
                        var md = ma + INV_PHI * (mb - ma)
                        var fmc = eval_stage_margin_dense(mc)
                        var fmd = eval_stage_margin_dense(md)
                        for _ in range(24):
                            if fmc > fmd:
                                ma = mc
                                mc = md
                                fmc = fmd
                                md = ma + INV_PHI * (mb - ma)
                                fmd = eval_stage_margin_dense(md)
                            else:
                                mb = md
                                md = mc
                                fmd = fmc
                                mc = mb - INV_PHI * (mb - ma)
                                fmc = eval_stage_margin_dense(mc)
                        var u_mstar = 0.5 * (ma + mb)
                        _dense_eval_state(
                            u_mstar, h_used, y_cur, k0, k2, k3, k4, k5, k6, y_dense
                        )
                        var v_mstar = validate_and_record_accepted(
                            y_dense, False, False, tmp_stage_margins
                        )
                        if not v_mstar[0]:
                            seg_faulted = True
                            break
                    if seg_faulted:
                        break

                # Boundary-proximity interior scan (skip if octiles already validated)
                if not scanned_octiles and (
                    _near_domain_boundary(t_prev_state, s_prev_state)
                    or _near_domain_boundary(t_mid_s, s_mid_s)
                    or _near_domain_boundary(t_end_s, s_end_s)
                ):
                    var fracs = [0.125, 0.25, 0.375, 0.625, 0.75, 0.875]
                    for fi in range(6):
                        _dense_eval_state(
                            fracs[fi], h_used, y_cur, k0, k2, k3, k4, k5, k6, y_dense
                        )
                        var v_in = validate_and_record_accepted(
                            y_dense, False, False, tmp_stage_margins
                        )
                        if not v_in[0]:
                            seg_faulted = True
                            break
                    if seg_faulted:
                        break

                # Commit accepted step (FSAL: k0 <- k6; carry endpoint margins)
                y_cur = y_new.copy()
                k0 = k6.copy()
                prev_stage_margins = end_stage_margins.copy()
                t_cur = t_end_s
                s_cur = s_end_s
                t_sub += h_used
                if t_sub >= t_b - 1.0e-12 * max(1.0, abs(t_b)):
                    t_sub = t_b
                prev_h = h_abs

            if seg_faulted:
                faulted = True
                for k_rem in range(seg + 1, num_steps):
                    _ = record_sample_k(k_rem, y_cur, True)
                break

            # Continuous forcing across knot time_s[seg + 1] preserves FSAL k0!
            has_fsal_k0 = True

            if record_sample_k(seg + 1, y_cur, False):
                faulted = True
                for k_rem in range(seg + 2, num_steps):
                    _ = record_sample_k(k_rem, y_cur, True)
                break

    # Finalize summary & per-stage metrics
    var m_d_total: Float64 = 0.0
    for i in range(n_stages):
        m_d_total += y_cur[Y_STAGE_MD_BASE + i]

    var overall_status: Int
    if faulted or any_step_fault:
        overall_status = STATUS_INFEASIBLE
    elif traj_any_active or m_d_total > 0.0 or any_step_ok:
        overall_status = STATUS_OK
    else:
        overall_status = STATUS_DORMANT

    # Fill fallback scaling margins for stages that never activated
    var k_peak = k_peak_md if best_md_dot > 0.0 else k_peak_t1
    for i in range(n_stages):
        if not traj_stage_ever_active[i]:
            if i == 0:
                var t_s0 = (
                    out_tel.unsafe_offset(CH_T_K_1 * num_steps + k_peak).unsafe_load()
                    if write_telemetry
                    else t_cur
                )
                var s_s0 = (
                    out_tel.unsafe_offset(CH_S_1_KG_KG * num_steps + k_peak).unsafe_load()
                    if write_telemetry
                    else s_cur
                )
                traj_stage_min_margin[0] = stage_scaling_margin_k(t_s0, s_s0, True)
            else:
                traj_stage_min_margin[i] = stage_scaling_margin_k(t_sea, s_sea, False)

    var min_scaling_margin_overall = traj_stage_min_margin[0]
    for i in range(1, n_stages):
        if traj_stage_min_margin[i] < min_scaling_margin_overall:
            min_scaling_margin_overall = traj_stage_min_margin[i]

    var q_solar_total = y_cur[Y_Q_SOLAR]
    var gor = (m_d_total * H_FG_REF_J_PER_KG) / max(q_solar_total, 1.0)

    if write_telemetry:
        var m_f_total = y_cur[Y_M_FEED]
        var m_b_n_total = y_cur[Y_M_BRINE_N]
        var m_salt_out_total = y_cur[Y_M_SALT_OUT]
        var q_loss_1_total = y_cur[Y_Q_LOSS_1]
        var q_hull_total = y_cur[Y_Q_HULL]
        var h_feed_total = y_cur[Y_H_FEED]
        var h_dist_total = y_cur[Y_H_DIST]
        var h_brine_n_total = y_cur[Y_H_BRINE_N]
        var xi_in_total = y_cur[Y_XI_IN]

        var delta_m_salt_1 = y_cur[Y_M_SALT_1] - y0[Y_M_SALT_1]
        var delta_h_1 = y_cur[Y_H_1] - y0[Y_H_1]

        var residual_water_mass = abs(m_f_total - (m_d_total + m_b_n_total)) / max(
            m_f_total, max(m_1, 1.0)
        )
        var m_salt_in = m_f_total * s_sea
        var residual_salt_mass = abs(m_salt_in - m_salt_out_total - delta_m_salt_1) / max(
            m_salt_in, max(m_1 * s_sea, 1.0e-3)
        )
        var e_in = q_solar_total + h_feed_total
        var e_out = h_dist_total + h_brine_n_total + q_loss_1_total + q_hull_total
        var residual_energy = abs(e_in - e_out - delta_h_1) / max(
            q_solar_total, max(e_in, 1.0)
        )

        var base_sum = TELEMETRY_CHANNEL_COUNT * num_steps
        out_tel.unsafe_offset(base_sum + SUM_M_DISTILLATE_TOTAL_KG).unsafe_store(m_d_total)
        out_tel.unsafe_offset(base_sum + SUM_GOR).unsafe_store(gor)
        out_tel.unsafe_offset(base_sum + SUM_T_K_1_PEAK).unsafe_store(traj_t_k_1_peak)
        out_tel.unsafe_offset(base_sum + SUM_S_MAX_KG_KG).unsafe_store(traj_s_max)
        out_tel.unsafe_offset(base_sum + SUM_MIN_SCALING_MARGIN_K).unsafe_store(
            min_scaling_margin_overall
        )
        out_tel.unsafe_offset(base_sum + SUM_Q_SOLAR_TOTAL_J).unsafe_store(q_solar_total)
        out_tel.unsafe_offset(base_sum + SUM_Q_HULL_TOTAL_J).unsafe_store(q_hull_total)
        out_tel.unsafe_offset(base_sum + SUM_Q_LOSS_1_TOTAL_J).unsafe_store(q_loss_1_total)
        out_tel.unsafe_offset(base_sum + SUM_EXERGY_THERMAL_IN_TOTAL_J).unsafe_store(
            xi_in_total
        )
        out_tel.unsafe_offset(base_sum + SUM_RESIDUAL_WATER_MASS).unsafe_store(
            residual_water_mass
        )
        out_tel.unsafe_offset(base_sum + SUM_RESIDUAL_SALT_MASS).unsafe_store(
            residual_salt_mass
        )
        out_tel.unsafe_offset(base_sum + SUM_RESIDUAL_ENERGY).unsafe_store(residual_energy)
        out_tel.unsafe_offset(base_sum + SUM_SOLVER_STATUS_CODE).unsafe_store(
            Float64(overall_status)
        )
        out_tel.unsafe_offset(base_sum + SUM_FFI_ABI_VERSION_ECHO).unsafe_store(
            Float64(FFI_ABI_VERSION)
        )

        # Peak-production stage snapshot at k_peak + strict zero-padding [N..11]
        var t1_peak_snap = out_tel.unsafe_offset(CH_T_K_1 * num_steps + k_peak).unsafe_load()
        var s1_peak_snap = out_tel.unsafe_offset(CH_S_1_KG_KG * num_steps + k_peak).unsafe_load()
        var empty_warm = CascadeWarmStart()
        var peak_cas = CascadeResult()
        solve_med_cascade_inplace(
            peak_cas, t1_peak_snap, s1_peak_snap, n_stages, ua_wall, ua_hull,
            t_sea, s_sea, r_w, empty_warm, False,
        )

        var base_stg = base_sum + SUMMARY_VECTOR_LEN
        for slot in range(MAX_STAGES):
            if slot < n_stages:
                out_tel.unsafe_offset(base_stg + STG_T_K_PEAK * MAX_STAGES + slot).unsafe_store(
                    peak_cas.t_k[slot]
                )
                out_tel.unsafe_offset(base_stg + STG_T_V_PEAK * MAX_STAGES + slot).unsafe_store(
                    peak_cas.t_v[slot]
                )
                out_tel.unsafe_offset(base_stg + STG_BPE_PEAK_K * MAX_STAGES + slot).unsafe_store(
                    peak_cas.bpe[slot]
                )
                out_tel.unsafe_offset(
                    base_stg + STG_SALINITY_PEAK_KG_KG * MAX_STAGES + slot
                ).unsafe_store(peak_cas.s[slot])
                out_tel.unsafe_offset(
                    base_stg + STG_MIN_SCALING_MARGIN_K * MAX_STAGES + slot
                ).unsafe_store(traj_stage_min_margin[slot])
                out_tel.unsafe_offset(
                    base_stg + STG_M_DISTILLATE_KG * MAX_STAGES + slot
                ).unsafe_store(y_cur[Y_STAGE_MD_BASE + slot])
            else:
                comptime for f_idx in range(STAGE_PROFILE_FIELD_COUNT):
                    out_tel.unsafe_offset(
                        base_stg + f_idx * MAX_STAGES + slot
                    ).unsafe_store(0.0)

    var out_m = SweepCellMetrics()
    out_m.m_distillate_kg = m_d_total
    out_m.gor = gor
    out_m.t_k_1_peak = traj_t_k_1_peak
    out_m.min_scaling_margin_k = min_scaling_margin_overall
    out_m.status_code = overall_status
    return out_m^


# ---------------------------------------------------------------------------
# Section 6: 2-Worker POSIX pthread Tradespace Sweep Dispatcher (No Python API)
# ---------------------------------------------------------------------------
struct SweepWorkerContext:
    var params_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin]
    var stages_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin]
    var conc_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin]
    var time_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin]
    var dni_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin]
    var dhi_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin]
    var zen_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin]
    var sin_phases_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin]
    var out_grid_ptr: MutPointer[Float64, MutUnsafeUntrackedOrigin]
    var n_stages_len: Int
    var n_conc_len: Int
    var num_steps: Int
    var worker_id: Int
    var num_workers: Int

    def __init__(
        out self,
        params_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin],
        stages_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin],
        conc_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin],
        time_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin],
        dni_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin],
        dhi_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin],
        zen_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin],
        sin_phases_ptr: ImmPointer[Float64, ImmUnsafeUntrackedOrigin],
        out_grid_ptr: MutPointer[Float64, MutUnsafeUntrackedOrigin],
        n_stages_len: Int,
        n_conc_len: Int,
        num_steps: Int,
        worker_id: Int,
        num_workers: Int,
    ):
        self.params_ptr = params_ptr
        self.stages_ptr = stages_ptr
        self.conc_ptr = conc_ptr
        self.time_ptr = time_ptr
        self.dni_ptr = dni_ptr
        self.dhi_ptr = dhi_ptr
        self.zen_ptr = zen_ptr
        self.sin_phases_ptr = sin_phases_ptr
        self.out_grid_ptr = out_grid_ptr
        self.n_stages_len = n_stages_len
        self.n_conc_len = n_conc_len
        self.num_steps = num_steps
        self.worker_id = worker_id
        self.num_workers = num_workers


def _run_sweep_worker(ctx_ptr: ImmPointer[SweepWorkerContext, _]):
    """Pure-Mojo worker loop with load-balanced disjoint row/cell assignment."""
    var n_s = ctx_ptr[].n_stages_len
    var n_c = ctx_ptr[].n_conc_len
    var plane_stride = n_s * n_c
    var num_steps = ctx_ptr[].num_steps
    var params_src = ctx_ptr[].params_ptr
    var stages_ptr = ctx_ptr[].stages_ptr
    var conc_ptr = ctx_ptr[].conc_ptr
    var time_ptr = ctx_ptr[].time_ptr
    var dni_ptr = ctx_ptr[].dni_ptr
    var dhi_ptr = ctx_ptr[].dhi_ptr
    var zen_ptr = ctx_ptr[].zen_ptr
    var sin_ptr = ctx_ptr[].sin_phases_ptr
    var out_ptr = ctx_ptr[].out_grid_ptr
    var worker_id = ctx_ptr[].worker_id
    var num_workers = ctx_ptr[].num_workers

    var local_params = Array[Float64, PARAM_VECTOR_LEN](fill=0.0)
    for idx in range(PARAM_VECTOR_LEN):
        local_params[idx] = params_src.unsafe_offset(idx).unsafe_load()
    var dummy_tel = MutPointer[Float64, MutUnsafeUntrackedOrigin](unsafe_from_address=8)

    # Balanced disjoint partition:
    # - For n_s >= 2 with 2 workers, fold-interleave rows so low-N and high-N rows
    #   balance symmetrically across workers while each worker owns whole contiguous rows.
    # - For n_s == 1 with 2 workers, split columns [0, mid) and [mid, n_c).
    var total_cells = plane_stride
    for cell_idx in range(total_cells):
        var i = cell_idx // n_c
        var j = cell_idx % n_c
        if num_workers == 2:
            var owner: Int
            if n_s >= 2:
                var fold_parity = i if i < (n_s // 2) else (n_s - 1 - i)
                owner = (fold_parity + (1 if i >= (n_s // 2) else 0)) & 1
            else:
                owner = 0 if j < (n_c // 2) else 1
            if owner != worker_id:
                continue

        local_params[P_N_STAGES] = stages_ptr.unsafe_offset(i).unsafe_load()
        local_params[P_CONCENTRATION_RATIO] = conc_ptr.unsafe_offset(j).unsafe_load()

        var lp_ptr = local_params.unsafe_ptr()
        # Hit every forcing knot; cap RK45 at 60s in DIURNAL_TRACKING and 10s in FIXED_ZENITH
        var sweep_max_substep: Float64 = (
            60.0 if Int(round(local_params[P_OPTICAL_TRACKING_MODE])) == 0 else 10.0
        )
        var m = _solve_diurnal_core(
            lp_ptr, time_ptr, dni_ptr, dhi_ptr, zen_ptr, num_steps, sin_ptr,
            False, dummy_tel, sweep_max_substep, 1.0e-7, 1.0e-9,
        )

        # Borderline scaling-threshold refinement (+/-0.15 K around 0.0 K and 3.0 K)
        # matching solve_diurnal_med_mojo to prevent categorical misclassification.
        if m.status_code != STATUS_INFEASIBLE and (
            abs(m.min_scaling_margin_k) <= 0.15
            or abs(m.min_scaling_margin_k - 3.0) <= 0.15
        ):
            m = _solve_diurnal_core(
                lp_ptr, time_ptr, dni_ptr, dhi_ptr, zen_ptr, num_steps, sin_ptr,
                False, dummy_tel, 0.25, 1.0e-9, 1.0e-11,
            )

        var cell_off = i * n_c + j
        out_ptr.unsafe_offset(SWEEP_M_DISTILLATE_KG * plane_stride + cell_off).unsafe_store(
            m.m_distillate_kg
        )
        out_ptr.unsafe_offset(SWEEP_GOR * plane_stride + cell_off).unsafe_store(m.gor)
        out_ptr.unsafe_offset(SWEEP_T_K_1_PEAK * plane_stride + cell_off).unsafe_store(
            m.t_k_1_peak
        )
        out_ptr.unsafe_offset(
            SWEEP_MIN_SCALING_MARGIN_K * plane_stride + cell_off
        ).unsafe_store(m.min_scaling_margin_k)
        out_ptr.unsafe_offset(SWEEP_CELL_STATUS_CODE * plane_stride + cell_off).unsafe_store(
            Float64(m.status_code)
        )


def _sweep_pthread_entry(
    raw_arg: MutPointer[NoneType, MutUnsafeUntrackedOrigin]
) abi(.c) -> MutPointer[NoneType, MutUnsafeUntrackedOrigin]:
    var ctx_ptr = raw_arg.unsafe_bitcast[SweepWorkerContext]()
    _run_sweep_worker(ctx_ptr)
    return raw_arg


# ---------------------------------------------------------------------------
# Section 7: Pre-Write Entry Guards & CPython ValueError / TypeError Helpers
# ---------------------------------------------------------------------------
def _set_py_error(exc_type_name: String, msg: String) -> PythonObject:
    """Set a genuine Python exception (ValueError / TypeError / RuntimeError) and return NULL."""
    try:
        var builtins = Python.import_module("builtins")
        var exc_cls = builtins.__getattr__(exc_type_name)
        var exc_inst = exc_cls(msg)
        external_call["PyErr_SetObject", NoneType](
            exc_cls._obj_ptr,
            exc_inst._obj_ptr,
        )
        _ = exc_cls
        _ = exc_inst
    except _:
        pass
    return PythonObject(from_owned=PyObjectPtr())


def _check_ndarray_1d_f8(
    obj: PythonObject,
    name: String,
    require_writable: Bool,
    builtins: PythonObject,
    np_mod: PythonObject,
    f8_le: PythonObject,
) raises -> Tuple[Bool, String, String]:
    """Validate 1-D C-contiguous native little-endian <f8 NumPy ndarray before any borrow."""
    if not Bool(builtins.isinstance(obj, np_mod.ndarray)):
        return (False, "TypeError", name + " must be a numpy.ndarray")
    if Int(py=obj.ndim) != 1:
        return (False, "ValueError", name + " must be a 1-D numpy.ndarray")
    if not Bool(obj.dtype == f8_le):
        return (False, "ValueError", name + " must have native little-endian dtype '<f8'")
    if not Bool(obj.flags.c_contiguous):
        return (False, "ValueError", name + " must be C-contiguous")
    if require_writable and not Bool(obj.flags.writeable):
        return (False, "ValueError", name + " must be writable")
    return (True, "", "")


@inline(.always)
def _buffers_overlap(a_addr: Int, a_len: Int, b_addr: Int, b_len: Int) -> Bool:
    """Full byte-range overlap check for two Float64 buffers."""
    if a_len <= 0 or b_len <= 0:
        return False
    var a_bytes = a_len * 8
    var b_bytes = b_len * 8
    return not (a_addr + a_bytes <= b_addr or b_addr + b_bytes <= a_addr)


def _all_finite_ptr(ptr: ImmPointer[Float64, _], n: Int) -> Bool:
    for i in range(n):
        if not isfinite(ptr.unsafe_offset(i).unsafe_load()):
            return False
    return True


def _strictly_increasing_ptr(ptr: ImmPointer[Float64, _], n: Int) -> Bool:
    for i in range(n - 1):
        if not (ptr.unsafe_offset(i + 1).unsafe_load() > ptr.unsafe_offset(i).unsafe_load()):
            return False
    return True


def _validate_params_ptr(p: ImmPointer[Float64, _]) -> Tuple[Bool, String]:
    """Exact mirror of schemas.validate_params_f64 domain & integer guards."""
    if not _all_finite_ptr(p, PARAM_VECTOR_LEN):
        return (False, "params_f64 contains non-finite values (NaN or Inf)")

    var v0 = p.unsafe_offset(P_APERTURE_AREA_M2).unsafe_load()
    if v0 < 0.25 or v0 > 25.0:
        return (False, "params_f64[APERTURE_AREA_M2] outside [0.25, 25.0]")
    var v1 = p.unsafe_offset(P_CONCENTRATION_RATIO).unsafe_load()
    if v1 < 1.0 or v1 > 15.0:
        return (False, "params_f64[CONCENTRATION_RATIO] outside [1.0, 15.0]")

    var v2 = p.unsafe_offset(P_N_STAGES).unsafe_load()
    var v2_i = Int(round(v2))
    if abs(v2 - Float64(v2_i)) >= 1.0e-9 or v2_i < 1 or v2_i > MAX_STAGES:
        return (False, "params_f64[N_STAGES] must be an integer in 1..12")

    var v3 = p.unsafe_offset(P_U_WALL_W_M2_K).unsafe_load()
    if v3 < 500.0 or v3 > 10000.0:
        return (False, "params_f64[U_WALL_W_M2_K] outside [500.0, 10000.0]")
    var v4 = p.unsafe_offset(P_A_WALL_M2).unsafe_load()
    if v4 < 0.005 or v4 > 20.0:
        return (False, "params_f64[A_WALL_M2] outside [0.005, 20.0]")
    var v5 = p.unsafe_offset(P_U_HULL_W_M2_K).unsafe_load()
    if v5 < 500.0 or v5 > 12000.0:
        return (False, "params_f64[U_HULL_W_M2_K] outside [500.0, 12000.0]")
    var v6 = p.unsafe_offset(P_A_HULL_M2).unsafe_load()
    if v6 < 0.010 or v6 > 40.0:
        return (False, "params_f64[A_HULL_M2] outside [0.010, 40.0]")
    var v7 = p.unsafe_offset(P_T_SEA_K).unsafe_load()
    if v7 < 278.15 or v7 > 313.15:
        return (False, "params_f64[T_SEA_K] outside [278.15, 313.15]")
    var v8 = p.unsafe_offset(P_S_SEA_KG_KG).unsafe_load()
    if v8 < 0.0 or v8 > 0.060:
        return (False, "params_f64[S_SEA_KG_KG] outside [0.0, 0.060]")
    var v9 = p.unsafe_offset(P_T_AMB_K).unsafe_load()
    if v9 < 273.15 or v9 > 323.15:
        return (False, "params_f64[T_AMB_K] outside [273.15, 323.15]")
    var v10 = p.unsafe_offset(P_RECOVERY_RATIO).unsafe_load()
    if v10 < 0.10 or v10 > 0.65:
        return (False, "params_f64[RECOVERY_RATIO] outside [0.10, 0.65]")
    var v11 = p.unsafe_offset(P_HOLDUP_MASS_1_KG).unsafe_load()
    if v11 < 1.0 or v11 > 500.0:
        return (False, "params_f64[HOLDUP_MASS_1_KG] outside [1.0, 500.0]")
    var v12 = p.unsafe_offset(P_U_WIN_W_M2_K).unsafe_load()
    if v12 < 0.0 or v12 > 50.0:
        return (False, "params_f64[U_WIN_W_M2_K] outside [0.0, 50.0]")
    var v13 = p.unsafe_offset(P_UA_SHELL_W_K).unsafe_load()
    if v13 < 0.0 or v13 > 50.0:
        return (False, "params_f64[UA_SHELL_W_K] outside [0.0, 50.0]")
    var v14 = p.unsafe_offset(P_TAU_CLEAN).unsafe_load()
    if v14 <= 0.0 or v14 > 1.0:
        return (False, "params_f64[TAU_CLEAN] outside (0.0, 1.0]")
    var v15 = p.unsafe_offset(P_TAU_SPRAY).unsafe_load()
    if v15 < 0.50 or v15 > 1.0:
        return (False, "params_f64[TAU_SPRAY] outside [0.50, 1.0]")
    var v16 = p.unsafe_offset(P_ALPHA_VOL).unsafe_load()
    if v16 <= 0.0 or v16 > 1.0:
        return (False, "params_f64[ALPHA_VOL] outside (0.0, 1.0]")
    var v17 = p.unsafe_offset(P_SIGMA_BEAM_RAD).unsafe_load()
    if v17 < SIGMA_BEAM_MIN_RAD or v17 > SIGMA_BEAM_MAX_RAD:
        return (False, "params_f64[SIGMA_BEAM_RAD] outside [0.005, 0.25]")
    var v18 = p.unsafe_offset(P_THETA_MAX_RAD).unsafe_load()
    if v18 < 0.0 or v18 > 0.785:
        return (False, "params_f64[THETA_MAX_RAD] outside [0.0, 0.785]")

    var v19 = p.unsafe_offset(P_OPTICAL_TRACKING_MODE).unsafe_load()
    var v19_i = Int(round(v19))
    if abs(v19 - Float64(v19_i)) >= 1.0e-9 or (v19_i != 0 and v19_i != 1):
        return (False, "params_f64[OPTICAL_TRACKING_MODE] must be integer 0 or 1")

    return (True, "")


# ---------------------------------------------------------------------------
# Section 8: Exported CPython Entry Points (FFI ABI v1)
# ---------------------------------------------------------------------------
def integrate_wave_optics_mojo(
    off_axis_rad: PythonObject,
    conc_ratio_obj: PythonObject,
    sigma_beam_rad_obj: PythonObject,
    out_eta_f64: PythonObject,
) raises -> PythonObject:
    """Evaluate 256-ray clipped midpoint capture efficiency in-place (4 args)."""
    var builtins = Python.import_module("builtins")
    var np_mod = Python.import_module("numpy")
    var f8_le = np_mod.dtype("<f8")

    # Validate array types, contiguity, dtype, writability BEFORE any write
    var chk_in = _check_ndarray_1d_f8(
        off_axis_rad, "off_axis_rad", False, builtins, np_mod, f8_le
    )
    if not chk_in[0]:
        return _set_py_error(chk_in[1], chk_in[2])
    var chk_out = _check_ndarray_1d_f8(
        out_eta_f64, "out_eta_f64", True, builtins, np_mod, f8_le
    )
    if not chk_out[0]:
        return _set_py_error(chk_out[1], chk_out[2])

    # Validate scalar floats (reject Python bool & NumPy np.bool_ with TypeError)
    if Bool(builtins.isinstance(conc_ratio_obj, builtins.bool)) or Bool(
        builtins.isinstance(conc_ratio_obj, np_mod.bool_)
    ):
        return _set_py_error("TypeError", "conc_ratio must be a float, not bool")
    if Bool(builtins.isinstance(sigma_beam_rad_obj, builtins.bool)) or Bool(
        builtins.isinstance(sigma_beam_rad_obj, np_mod.bool_)
    ):
        return _set_py_error("TypeError", "sigma_beam_rad must be a float, not bool")

    var conc_ratio: Float64
    var sigma_beam_rad: Float64
    try:
        conc_ratio = Float64(py=conc_ratio_obj)
    except _:
        return _set_py_error("TypeError", "conc_ratio must be a real number")
    try:
        sigma_beam_rad = Float64(py=sigma_beam_rad_obj)
    except _:
        return _set_py_error("TypeError", "sigma_beam_rad must be a real number")

    if not isfinite(conc_ratio) or conc_ratio < 1.0 or conc_ratio > 15.0:
        return _set_py_error("ValueError", "conc_ratio must be finite and in [1.0, 15.0]")
    if (
        not isfinite(sigma_beam_rad)
        or sigma_beam_rad < SIGMA_BEAM_MIN_RAD
        or sigma_beam_rad > SIGMA_BEAM_MAX_RAD
    ):
        return _set_py_error(
            "ValueError", "sigma_beam_rad must be finite and in [0.005, 0.25]"
        )

    var out_mut = out_eta_f64
    var in_span = from_numpy_array[DType.float64](off_axis_rad)
    var out_span = from_numpy_array[DType.float64](out_mut)
    var n = len(in_span)
    if len(out_span) != n:
        _ = off_axis_rad
        _ = out_mut
        return _set_py_error(
            "ValueError", "out_eta_f64 length must equal off_axis_rad length"
        )

    var in_ptr = in_span.unsafe_ptr()
    var out_ptr = out_span.unsafe_ptr().unsafe_mut_cast[True]()
    if _buffers_overlap(Int(in_ptr), n, Int(out_ptr), n):
        _ = off_axis_rad
        _ = out_mut
        return _set_py_error(
            "ValueError", "out_eta_f64 overlaps with off_axis_rad memory"
        )

    if not _all_finite_ptr(in_ptr, n):
        _ = off_axis_rad
        _ = out_mut
        return _set_py_error(
            "ValueError", "off_axis_rad contains non-finite values (NaN or Inf)"
        )

    # All preconditions verified; now compute in-place
    var theta_accept = asin(1.0 / conc_ratio)
    var inv_sigma = 1.0 / sigma_beam_rad
    for k in range(n):
        var err_k = in_ptr.unsafe_offset(k).unsafe_load()
        out_ptr.unsafe_offset(k).unsafe_store(
            beam_capture_midpoint_rays_simd(err_k, theta_accept, inv_sigma)
        )

    # Pin owning NumPy handles past raw pointer usage
    _ = off_axis_rad
    _ = out_mut
    return PythonObject(n)


def solve_diurnal_med_mojo(
    params_f64: PythonObject,
    time_s: PythonObject,
    dni_w_m2: PythonObject,
    dhi_w_m2: PythonObject,
    solar_zenith_rad: PythonObject,
    out_telemetry_f64: PythonObject,
) raises -> PythonObject:
    """Integrate 24-hr MED buoy ODE in pure base SI and write 8*K + 86 buffer (6 args)."""
    var builtins = Python.import_module("builtins")
    var np_mod = Python.import_module("numpy")
    var f8_le = np_mod.dtype("<f8")

    var c0 = _check_ndarray_1d_f8(params_f64, "params_f64", False, builtins, np_mod, f8_le)
    if not c0[0]:
        return _set_py_error(c0[1], c0[2])
    var c1 = _check_ndarray_1d_f8(time_s, "time_s", False, builtins, np_mod, f8_le)
    if not c1[0]:
        return _set_py_error(c1[1], c1[2])
    var c2 = _check_ndarray_1d_f8(dni_w_m2, "dni_w_m2", False, builtins, np_mod, f8_le)
    if not c2[0]:
        return _set_py_error(c2[1], c2[2])
    var c3 = _check_ndarray_1d_f8(dhi_w_m2, "dhi_w_m2", False, builtins, np_mod, f8_le)
    if not c3[0]:
        return _set_py_error(c3[1], c3[2])
    var c4 = _check_ndarray_1d_f8(
        solar_zenith_rad, "solar_zenith_rad", False, builtins, np_mod, f8_le
    )
    if not c4[0]:
        return _set_py_error(c4[1], c4[2])
    var c5 = _check_ndarray_1d_f8(
        out_telemetry_f64, "out_telemetry_f64", True, builtins, np_mod, f8_le
    )
    if not c5[0]:
        return _set_py_error(c5[1], c5[2])

    var out_mut = out_telemetry_f64
    var p_span = from_numpy_array[DType.float64](params_f64)
    var t_span = from_numpy_array[DType.float64](time_s)
    var dni_span = from_numpy_array[DType.float64](dni_w_m2)
    var dhi_span = from_numpy_array[DType.float64](dhi_w_m2)
    var zen_span = from_numpy_array[DType.float64](solar_zenith_rad)
    var out_span = from_numpy_array[DType.float64](out_mut)

    if len(p_span) != PARAM_VECTOR_LEN:
        _ = params_f64
        _ = out_mut
        return _set_py_error("ValueError", "params_f64 must have length 20")

    var num_steps = len(t_span)
    if num_steps < 2:
        return _set_py_error("ValueError", "time_s must have length K >= 2")
    if (
        len(dni_span) != num_steps
        or len(dhi_span) != num_steps
        or len(zen_span) != num_steps
    ):
        return _set_py_error(
            "ValueError",
            "time_s, dni_w_m2, dhi_w_m2, and solar_zenith_rad must have equal length K",
        )

    var expected_out_len = (
        TELEMETRY_CHANNEL_COUNT * num_steps
        + SUMMARY_VECTOR_LEN
        + STAGE_PROFILE_VECTOR_LEN
    )
    if len(out_span) != expected_out_len:
        return _set_py_error(
            "ValueError", "out_telemetry_f64 must have length 8 * K + 86"
        )

    var p_ptr = p_span.unsafe_ptr()
    var t_ptr = t_span.unsafe_ptr()
    var dni_ptr = dni_span.unsafe_ptr()
    var dhi_ptr = dhi_span.unsafe_ptr()
    var zen_ptr = zen_span.unsafe_ptr()
    var out_ptr = out_span.unsafe_ptr().unsafe_mut_cast[True]()
    var out_addr = Int(out_ptr)

    if (
        _buffers_overlap(Int(p_ptr), PARAM_VECTOR_LEN, out_addr, expected_out_len)
        or _buffers_overlap(Int(t_ptr), num_steps, out_addr, expected_out_len)
        or _buffers_overlap(Int(dni_ptr), num_steps, out_addr, expected_out_len)
        or _buffers_overlap(Int(dhi_ptr), num_steps, out_addr, expected_out_len)
        or _buffers_overlap(Int(zen_ptr), num_steps, out_addr, expected_out_len)
    ):
        return _set_py_error(
            "ValueError", "out_telemetry_f64 overlaps with an input buffer"
        )

    var p_chk = _validate_params_ptr(p_ptr)
    if not p_chk[0]:
        return _set_py_error("ValueError", p_chk[1])

    if not (
        _all_finite_ptr(t_ptr, num_steps)
        and _all_finite_ptr(dni_ptr, num_steps)
        and _all_finite_ptr(dhi_ptr, num_steps)
        and _all_finite_ptr(zen_ptr, num_steps)
    ):
        return _set_py_error("ValueError", "Forcing arrays contain non-finite values")

    if not _strictly_increasing_ptr(t_ptr, num_steps):
        return _set_py_error(
            "ValueError", "time_s must be strictly monotonically increasing"
        )

    # All entry guards passed — execute pure-SI RK45 diurnal solver
    var sin_phases = init_sin_wave_phases()
    var out_untracked = MutPointer[Float64, MutUnsafeUntrackedOrigin](
        unsafe_from_address=out_addr
    )
    var metrics = _solve_diurnal_core(
        p_ptr,
        t_ptr,
        dni_ptr,
        dhi_ptr,
        zen_ptr,
        num_steps,
        sin_phases.unsafe_ptr(),
        True,
        out_untracked,
        10.0,
        1.0e-7,
        1.0e-9,
    )

    # Consistent borderline scaling-threshold refinement (+/-0.15 K around 0.0 K & 3.0 K)
    if metrics.status_code != STATUS_INFEASIBLE and (
        abs(metrics.min_scaling_margin_k) <= 0.15
        or abs(metrics.min_scaling_margin_k - 3.0) <= 0.15
    ):
        metrics = _solve_diurnal_core(
            p_ptr,
            t_ptr,
            dni_ptr,
            dhi_ptr,
            zen_ptr,
            num_steps,
            sin_phases.unsafe_ptr(),
            True,
            out_untracked,
            0.25,
            1.0e-9,
            1.0e-11,
        )

    # Pin owning handles past all raw pointer writes
    _ = sin_phases
    _ = params_f64
    _ = time_s
    _ = dni_w_m2
    _ = dhi_w_m2
    _ = solar_zenith_rad
    _ = out_mut
    return PythonObject(metrics.status_code)


def sweep_tradespace_2d_mojo(
    params_f64: PythonObject,
    stages_f64: PythonObject,
    conc_f64: PythonObject,
    forcing_f64: PythonObject,
    out_grid_f64: PythonObject,
    num_workers_obj: PythonObject,
) raises -> PythonObject:
    """Evaluate 2D (n_stages x n_conc) tradespace across <= 2 POSIX worker threads (6 args)."""
    var builtins = Python.import_module("builtins")
    var np_mod = Python.import_module("numpy")
    var f8_le = np_mod.dtype("<f8")

    var c0 = _check_ndarray_1d_f8(params_f64, "params_f64", False, builtins, np_mod, f8_le)
    if not c0[0]:
        return _set_py_error(c0[1], c0[2])
    var c1 = _check_ndarray_1d_f8(stages_f64, "stages_f64", False, builtins, np_mod, f8_le)
    if not c1[0]:
        return _set_py_error(c1[1], c1[2])
    var c2 = _check_ndarray_1d_f8(conc_f64, "conc_f64", False, builtins, np_mod, f8_le)
    if not c2[0]:
        return _set_py_error(c2[1], c2[2])
    var c3 = _check_ndarray_1d_f8(forcing_f64, "forcing_f64", False, builtins, np_mod, f8_le)
    if not c3[0]:
        return _set_py_error(c3[1], c3[2])
    var c4 = _check_ndarray_1d_f8(
        out_grid_f64, "out_grid_f64", True, builtins, np_mod, f8_le
    )
    if not c4[0]:
        return _set_py_error(c4[1], c4[2])

    # Validate num_workers: integer >= 1 (reject bool/np.bool_ with TypeError; clamp huge ints safely)
    if Bool(builtins.isinstance(num_workers_obj, builtins.bool)) or Bool(
        builtins.isinstance(num_workers_obj, np_mod.bool_)
    ):
        return _set_py_error("TypeError", "num_workers must be an integer >= 1, not bool")
    var is_int_like = Bool(
        builtins.isinstance(num_workers_obj, builtins.int)
    ) or Bool(builtins.isinstance(num_workers_obj, np_mod.integer))
    if not is_int_like:
        return _set_py_error("ValueError", "num_workers must be an integer >= 1")
    if Bool(num_workers_obj < 1):
        return _set_py_error("ValueError", "num_workers must be >= 1")
    var num_workers_req: Int
    if Bool(num_workers_obj > 2):
        num_workers_req = 2
    else:
        num_workers_req = Int(py=num_workers_obj)

    var out_mut = out_grid_f64
    var p_span = from_numpy_array[DType.float64](params_f64)
    var stg_span = from_numpy_array[DType.float64](stages_f64)
    var conc_span = from_numpy_array[DType.float64](conc_f64)
    var forc_span = from_numpy_array[DType.float64](forcing_f64)
    var out_span = from_numpy_array[DType.float64](out_mut)

    if len(p_span) != PARAM_VECTOR_LEN:
        return _set_py_error("ValueError", "params_f64 must have length 20")
    var n_s = len(stg_span)
    var n_c = len(conc_span)
    if n_s < 1 or n_c < 1:
        return _set_py_error(
            "ValueError", "stages_f64 and conc_f64 must each have length >= 1"
        )
    var forc_len = len(forc_span)
    if forc_len < 8 or (forc_len % 4) != 0:
        return _set_py_error(
            "ValueError", "forcing_f64 must have length 4 * K with K >= 2"
        )
    var num_steps = forc_len // 4
    var total_cells = n_s * n_c
    var expected_grid_len = SWEEP_PLANE_COUNT * total_cells
    if len(out_span) != expected_grid_len:
        return _set_py_error(
            "ValueError", "out_grid_f64 must have length 5 * len(stages_f64) * len(conc_f64)"
        )

    var p_ptr = p_span.unsafe_ptr()
    var stg_ptr = stg_span.unsafe_ptr()
    var conc_ptr = conc_span.unsafe_ptr()
    var forc_ptr = forc_span.unsafe_ptr()
    var out_ptr = out_span.unsafe_ptr().unsafe_mut_cast[True]()
    var out_addr = Int(out_ptr)

    if (
        _buffers_overlap(Int(p_ptr), PARAM_VECTOR_LEN, out_addr, expected_grid_len)
        or _buffers_overlap(Int(stg_ptr), n_s, out_addr, expected_grid_len)
        or _buffers_overlap(Int(conc_ptr), n_c, out_addr, expected_grid_len)
        or _buffers_overlap(Int(forc_ptr), forc_len, out_addr, expected_grid_len)
    ):
        return _set_py_error(
            "ValueError", "out_grid_f64 overlaps with an input buffer"
        )

    var p_chk = _validate_params_ptr(p_ptr)
    if not p_chk[0]:
        return _set_py_error("ValueError", p_chk[1])

    if not _all_finite_ptr(forc_ptr, forc_len):
        return _set_py_error("ValueError", "forcing_f64 contains non-finite values")
    if not _strictly_increasing_ptr(forc_ptr, num_steps):
        return _set_py_error(
            "ValueError", "forcing_f64 time_s segment must be strictly increasing"
        )

    for i in range(n_s):
        var sv = stg_ptr.unsafe_offset(i).unsafe_load()
        if not isfinite(sv):
            return _set_py_error("ValueError", "stages_f64 contains non-finite value")
        var si = Int(round(sv))
        if abs(sv - Float64(si)) >= 1.0e-9 or si < 1 or si > MAX_STAGES:
            return _set_py_error(
                "ValueError", "stages_f64 entries must be integers in 1..12"
            )

    for j in range(n_c):
        var cv = conc_ptr.unsafe_offset(j).unsafe_load()
        if not isfinite(cv) or cv < 1.0 or cv > 15.0:
            return _set_py_error(
                "ValueError", "conc_f64 entries must be finite and in [1.0, 15.0]"
            )

    # All entry guards verified; prepare shared read-only pointers & worker cap
    var hw_cap = min(max(1, num_physical_cores()), 2)
    var effective_workers = clamp(num_workers_req, 1, hw_cap)

    var sin_phases = init_sin_wave_phases()
    var p_unt = ImmPointer[Float64, ImmUnsafeUntrackedOrigin](unsafe_from_address=Int(p_ptr))
    var stg_unt = ImmPointer[Float64, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(stg_ptr)
    )
    var conc_unt = ImmPointer[Float64, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(conc_ptr)
    )
    var time_unt = ImmPointer[Float64, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(forc_ptr)
    )
    var dni_unt = ImmPointer[Float64, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(forc_ptr.unsafe_offset(num_steps))
    )
    var dhi_unt = ImmPointer[Float64, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(forc_ptr.unsafe_offset(2 * num_steps))
    )
    var zen_unt = ImmPointer[Float64, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(forc_ptr.unsafe_offset(3 * num_steps))
    )
    var sin_unt = ImmPointer[Float64, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(sin_phases.unsafe_ptr())
    )
    var out_unt = MutPointer[Float64, MutUnsafeUntrackedOrigin](
        unsafe_from_address=out_addr
    )

    if effective_workers == 1 or total_cells < 2:
        var ctx = SweepWorkerContext(
            p_unt, stg_unt, conc_unt, time_unt, dni_unt, dhi_unt, zen_unt,
            sin_unt, out_unt, n_s, n_c, num_steps, 0, 1,
        )
        _run_sweep_worker(Pointer(to=ctx))
        _ = ctx
    else:
        var ctx0 = SweepWorkerContext(
            p_unt, stg_unt, conc_unt, time_unt, dni_unt, dhi_unt, zen_unt,
            sin_unt, out_unt, n_s, n_c, num_steps, 0, 2,
        )
        var ctx1 = SweepWorkerContext(
            p_unt, stg_unt, conc_unt, time_unt, dni_unt, dhi_unt, zen_unt,
            sin_unt, out_unt, n_s, n_c, num_steps, 1, 2,
        )

        var tid0: UInt64 = 0
        var tid1: UInt64 = 0
        var fn_ptr = _sweep_pthread_entry
        var rc0 = external_call["pthread_create", Int32](
            Pointer(to=tid0),
            Int(0),
            fn_ptr,
            Pointer(to=ctx0),
        )
        if rc0 != 0:
            _ = ctx0
            _ = ctx1
            _ = sin_phases
            _ = params_f64
            _ = stages_f64
            _ = conc_f64
            _ = forcing_f64
            _ = out_mut
            return _set_py_error("RuntimeError", "pthread_create failed for worker 0")

        var rc1 = external_call["pthread_create", Int32](
            Pointer(to=tid1),
            Int(0),
            fn_ptr,
            Pointer(to=ctx1),
        )
        if rc1 != 0:
            # Mandatory cleanup: join already-started worker 0 before raising
            _ = external_call["pthread_join", Int32](tid0, Int(0))
            _ = ctx0
            _ = ctx1
            _ = sin_phases
            _ = params_f64
            _ = stages_f64
            _ = conc_f64
            _ = forcing_f64
            _ = out_mut
            return _set_py_error("RuntimeError", "pthread_create failed for worker 1")

        _ = external_call["pthread_join", Int32](tid0, Int(0))
        _ = external_call["pthread_join", Int32](tid1, Int(0))
        _ = ctx0
        _ = ctx1

    # Pin all owning Python handles strictly AFTER pthread_join completes
    _ = sin_phases
    _ = params_f64
    _ = stages_f64
    _ = conc_f64
    _ = forcing_f64
    _ = out_mut
    return PythonObject(total_cells)


@export
def PyInit_tribikos_kernels() abi(.c) -> PythonObject:
    try:
        var m = PythonModuleBuilder("tribikos_kernels")
        m.def_function[solve_diurnal_med_mojo]("solve_diurnal_med_mojo")
        m.def_function[sweep_tradespace_2d_mojo]("sweep_tradespace_2d_mojo")
        m.def_function[integrate_wave_optics_mojo]("integrate_wave_optics_mojo")
        return m.finalize()
    except e:
        abort(String("failed to initialize tribikos_kernels: ", e))
