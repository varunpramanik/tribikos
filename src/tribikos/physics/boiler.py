"""Module B — Conservative extensive Stage-1 volumetric boiler diurnal ODE solver.

Implements ``PHYSICS_SPEC.md`` §§4.2–4.4 strictly in base SI units:
- Pre-solve unified parameter validation via ``config.to_params_f64(u_hull_eff, theta_max_rad)``.
- Integrates conserved extensive Stage-1 state ``[M_salt_1, H_1]`` alongside
  exact cumulative boundary mass, salt, enthalpy, energy, and exergy fluxes so
  whole-system 24-hour conservation closes without post-hoc trapezoidal drift.
- Geometry-coupled Stage-1 receiver loss ``A_abs(C) = A_ap / C``.
- Piecewise-linear interpolation of discrete forcing arrays at every internal
  ODE substep, matching Mojo FFI forcing identically.
- Interval-by-interval adaptive ``scipy.integrate.RK45`` reference oracle
  (never stepping over narrow forcing pulses or piecewise-linear knots) and
  stability-bounded substepped fixed-order ``RK4`` integrator.
- Exact accepted-trajectory domain checking, local peak refinement, run-wide
  extrema & activity tracking (``T_K_1_PEAK``, ``S_MAX_KG_KG``,
  ``MIN_SCALING_MARGIN_K``, ``STAGE_MIN_SCALING_MARGIN_K``,
  ``SOLVER_STATUS_CODE``), and consistent ``STEP_STATUS_CODE`` latching.
- Deterministic peak-production stage snapshot (``k_peak``), whole-run status
  precedence (``-1 > 0 > 1``), and FFI ABI v1 telemetry packaging.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import RK45  # type: ignore[import-untyped]

from tribikos.physics.cascade import (
    S_BRINE_MAX_KG_KG,
    S_BRINE_MIN_KG_KG,
    T_BRINE_MAX_K,
    T_BRINE_MIN_K,
    CascadeSolution,
    effective_hull_u_w_m2_k,
    solve_med_cascade,
)
from tribikos.physics.optics import (
    DiurnalForcing,
    absorbed_solar_power_w,
    generate_diurnal_forcing,
    interpolate_forcing_linear,
    max_pitch_amplitude_rad,
    wave_averaged_capture,
)
from tribikos.physics.scaling import evaluate_stage_scaling
from tribikos.physics.seawater import (
    bpe_sw,
    h_f_w,
    h_sw,
    h_vapor,
    temperature_from_enthalpy_sw,
    w_min_separation_j_kg,
)
from tribikos.schemas import (
    FFI_ABI_VERSION,
    H_FG_REF_J_PER_KG,
    DiurnalResult,
    DiurnalSummary,
    EnergyExergyDiagnostics,
    HydrodynamicROM,
    OpticalTrackingMode,
    SimulationConfig,
    SolverStatusCode,
    StageProfileEntry,
)

_F8_LE = np.dtype("<f8")

# Safe mathematical guard rails for unaccepted RK trial stage evaluations
_T_TRIAL_MIN_K = 260.0
_T_TRIAL_MAX_K = 445.0
_S_TRIAL_MIN_KG_KG = -1.0e-6
_S_TRIAL_MAX_KG_KG = 0.155

# Boundary-proximity thresholds for dense interior excursion scanning
_T_BOUNDARY_MARGIN_K = 5.0
_S_BOUNDARY_MARGIN = 0.005

# Golden-section constant for 1-D peak/trough refinement on accepted substeps
_INV_PHI = 0.5 * (math.sqrt(5.0) - 1.0)

# Augmented ODE state indices (14 scalar invariants + N per-stage yields)
_IDX_M_SALT_1 = 0
_IDX_H_1 = 1
_IDX_M_FEED = 2
_IDX_M_BRINE_N = 3
_IDX_M_SALT_OUT = 4
_IDX_Q_SOLAR = 5
_IDX_Q_LOSS_1 = 6
_IDX_Q_HULL = 7
_IDX_H_FEED = 8
_IDX_H_DIST = 9
_IDX_H_BRINE_N = 10
_IDX_XI_IN = 11
_IDX_XI_LOSS_1 = 12
_IDX_E_AP_INC = 13
_IDX_STAGE_MD_BASE = 14


class _TrialStageOverflowError(Exception):
    """Internal signal raised when an unaccepted RK trial stage leaves mathematical guards."""


def receiver_heat_loss_w(
    t_k_1: float,
    t_amb_k: float,
    aperture_area_m2: float,
    concentration_ratio: float,
    u_win_w_m2_k: float,
    ua_shell_w_k: float,
) -> float:
    """Geometry-coupled Stage-1 receiver thermal loss ``Q_dot_loss_1`` [W]."""
    dt = max(0.0, t_k_1 - t_amb_k)
    return (u_win_w_m2_k * (aperture_area_m2 / concentration_ratio) + ua_shell_w_k) * dt


def _characteristic_thermal_tau_s(
    *,
    holdup_mass_1_kg: float,
    u_wall_w_m2_k: float,
    a_wall_m2: float,
    u_hull_w_m2_k: float,
    a_hull_m2: float,
    u_win_w_m2_k: float,
    aperture_area_m2: float,
    concentration_ratio: float,
    ua_shell_w_k: float,
) -> float:
    """Estimate Stage-1 thermal relaxation time constant ``tau_char`` [s]."""
    ua_loss = u_win_w_m2_k * (aperture_area_m2 / concentration_ratio) + ua_shell_w_k
    ua_max = max(u_wall_w_m2_k * a_wall_m2, u_hull_w_m2_k * a_hull_m2, ua_loss, 1.0)
    return (holdup_mass_1_kg * 3800.0) / ua_max


def _recover_stage1_state(
    m_salt_1: float,
    h_1: float,
    holdup_mass_1_kg: float,
    t_guess_k: float,
    *,
    allow_trial_extrapolation: bool = False,
) -> tuple[float, float] | None:
    """Recover ``(t_k_1, s_1)`` from conserved ``(M_salt_1, H_1)``, or ``None`` if out of domain."""
    if not (math.isfinite(m_salt_1) and math.isfinite(h_1)):
        return None
    s_1 = m_salt_1 / holdup_mass_1_kg
    if allow_trial_extrapolation:
        if s_1 < _S_TRIAL_MIN_KG_KG or s_1 > _S_TRIAL_MAX_KG_KG:
            return None
        s_eval = max(0.0, s_1)
    else:
        if s_1 < S_BRINE_MIN_KG_KG or s_1 > S_BRINE_MAX_KG_KG:
            return None
        s_eval = s_1

    try:
        t_k_1 = temperature_from_enthalpy_sw(
            h_1 / holdup_mass_1_kg, s_eval, t_guess_k=t_guess_k
        )
    except ValueError:
        return None

    if not math.isfinite(t_k_1):
        return None
    if allow_trial_extrapolation:
        if t_k_1 < _T_TRIAL_MIN_K or t_k_1 > _T_TRIAL_MAX_K:
            return None
    else:
        if t_k_1 < T_BRINE_MIN_K or t_k_1 > T_BRINE_MAX_K:
            return None
    return t_k_1, s_1


def _near_domain_boundary(t_k_1: float, s_1: float) -> bool:
    """Return True when Stage-1 state is close enough to bounds to scan interior peaks."""
    return (
        t_k_1 >= T_BRINE_MAX_K - _T_BOUNDARY_MARGIN_K
        or t_k_1 <= T_BRINE_MIN_K + _T_BOUNDARY_MARGIN_K
        or s_1 >= S_BRINE_MAX_KG_KG - _S_BOUNDARY_MARGIN
        or s_1 <= S_BRINE_MIN_KG_KG + _S_BOUNDARY_MARGIN
    )


def _hermite_eval(
    u: float,
    h: float,
    y0: NDArray[np.float64],
    dy0: NDArray[np.float64],
    y1: NDArray[np.float64],
    dy1: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate cubic Hermite interpolant on ``u in [0, 1]`` for an accepted RK4 step."""
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = (u3 - 2.0 * u2 + u) * h
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = (u3 - u2) * h
    return h00 * y0 + h10 * dy0 + h01 * y1 + h11 * dy1


def _golden_section_max_time(
    t_lo: float,
    t_hi: float,
    eval_scalar: Callable[[float], float],
    iters: int = 26,
) -> float:
    """Locate the maximizer of a smooth 1-D scalar on ``[t_lo, t_hi]``."""
    a = t_lo
    b = t_hi
    c = b - _INV_PHI * (b - a)
    d = a + _INV_PHI * (b - a)
    fc = eval_scalar(c)
    fd = eval_scalar(d)
    for _ in range(iters):
        if fc < fd:
            a = c
            c = d
            fc = fd
            d = a + _INV_PHI * (b - a)
            fd = eval_scalar(d)
        else:
            b = d
            d = c
            fd = fc
            c = b - _INV_PHI * (b - a)
            fc = eval_scalar(c)
    return 0.5 * (a + b)


def solve_diurnal_med_python(
    config: SimulationConfig,
    forcing: DiurnalForcing | None = None,
    *,
    dt_s: float = 60.0,
    duration_s: float = 86400.0,
    rom: HydrodynamicROM | None = None,
    integrator: Literal["rk45", "rk4_substep"] = "rk45",
    max_substep_s: float = 10.0,
    _rk45_rtol: float = 1.0e-7,
    _rk45_atol: float = 1.0e-9,
    _refine_borderline: bool = True,
) -> DiurnalResult:
    """Integrate the coupled 24-hour MED buoy ODE system in pure base SI units.

    Parameters
    ----------
    config:
        Bounded base-SI simulation configuration.
    forcing:
        Optional pre-built ``DiurnalForcing``. When ``None``, generated via
        ``generate_diurnal_forcing(config, dt_s=dt_s, duration_s=duration_s)``.
    dt_s, duration_s:
        Grid spacing and total horizon used when ``forcing is None``.
    rom:
        Optional drop-in ``HydrodynamicROM`` (``rom_hydrodynamics.json``).
    integrator:
        ``"rk45"`` (default segment-by-segment adaptive ``RK45`` oracle) or
        ``"rk4_substep"`` (stability-bounded fixed-order RK4 reference).
    max_substep_s:
        Upper ceiling on internal integration step size (default ``10.0 s``).
    """
    if integrator not in ("rk45", "rk4_substep"):
        raise ValueError(f"Unsupported integrator {integrator!r}; use 'rk45' or 'rk4_substep'")
    if not math.isfinite(max_substep_s) or max_substep_s <= 0.0:
        raise ValueError(f"max_substep_s must be finite and > 0, got {max_substep_s}")

    # Resolve wave-dependent parameters once per stationary sea-state window
    u_hull_eff = (
        config.u_hull_override_w_m2_k
        if config.u_hull_override_w_m2_k is not None
        else effective_hull_u_w_m2_k(
            config.hs_m,
            config.tp_s,
            u_hull_0=config.u_hull_0_w_m2_k,
            k_wave=config.k_wave_hull,
        )
    )
    theta_max_rad = (
        config.theta_max_override_rad
        if config.theta_max_override_rad is not None
        else max_pitch_amplitude_rad(
            config.hs_m,
            config.tp_s,
            config.damping_zeta,
            t_n_pitch_s=config.t_n_pitch_s,
            rom=rom,
        )
    )

    # Unified pre-solve FFI ABI v1 parameter validation (matches native packer exactly)
    config.to_params_f64(u_hull_eff=u_hull_eff, theta_max_rad=theta_max_rad)

    diurnal_forcing = (
        forcing
        if forcing is not None
        else generate_diurnal_forcing(config, dt_s=dt_s, duration_s=duration_s)
    )
    time_s = diurnal_forcing.time_s
    num_steps = diurnal_forcing.num_steps

    # Pre-evaluate wave-cycle homogenized capture once in DIURNAL_TRACKING mode
    cached_diurnal_eta_bar: float | None = None
    if config.optical_tracking_mode is OpticalTrackingMode.DIURNAL_TRACKING:
        cached_diurnal_eta_bar = wave_averaged_capture(
            concentration_ratio=config.concentration_ratio,
            theta_max_rad=theta_max_rad,
            theta_bias_rad=0.0,
            sigma_beam_rad=config.sigma_beam_rad,
        )

    n_stages = config.n_stages
    m_1 = config.holdup_mass_1_kg
    t_sea = config.t_sea_k
    s_sea = config.s_sea_kg_kg
    t_amb = config.t_amb_k
    h_feed_spec = h_sw(t_sea, s_sea)
    c_ratio = config.concentration_ratio
    a_ap = config.aperture_area_m2

    state_dim = _IDX_STAGE_MD_BASE + n_stages
    y0 = np.zeros(state_dim, dtype=_F8_LE)
    y0[_IDX_M_SALT_1] = m_1 * s_sea
    y0[_IDX_H_1] = m_1 * h_feed_spec

    tau_char = _characteristic_thermal_tau_s(
        holdup_mass_1_kg=m_1,
        u_wall_w_m2_k=config.u_wall_w_m2_k,
        a_wall_m2=config.a_wall_m2,
        u_hull_w_m2_k=u_hull_eff,
        a_hull_m2=config.a_hull_m2,
        u_win_w_m2_k=config.u_win_w_m2_k,
        aperture_area_m2=a_ap,
        concentration_ratio=c_ratio,
        ua_shell_w_k=config.ua_shell_w_k,
    )

    t_guess_box = [t_sea]
    warm_box: list[tuple[list[float], list[float]] | None] = [None]
    # Exact cache of the most recent RHS cascade evaluation (for FSAL zero-cost reuse)
    last_eval_box: list[tuple[float, float, CascadeSolution] | None] = [None]
    s_1_guaranteed_safe_max = S_BRINE_MAX_KG_KG * (1.0 - config.recovery_ratio)

    # Accepted-trajectory extrema & activity trackers (PHYSICS_SPEC.md §§4.3–4.4)
    traj_t_k_1_peak = t_sea
    traj_s_max = s_sea
    traj_stage_min_margin = [math.inf] * n_stages
    traj_stage_ever_active = [False] * n_stages
    traj_any_active = False

    def evaluate_rhs_trial(t_s: float, y: NDArray[np.float64]) -> tuple[NDArray[np.float64], bool]:
        """Evaluate ODE RHS during unaccepted RK trial stage evaluations."""
        dy = np.zeros(state_dim, dtype=_F8_LE)
        m_salt_val = float(y[_IDX_M_SALT_1])
        h_1_val = float(y[_IDX_H_1])
        recovered = _recover_stage1_state(
            m_salt_val,
            h_1_val,
            m_1,
            t_guess_box[0],
            allow_trial_extrapolation=True,
        )
        if recovered is None:
            return dy, True
        t_k_1, s_1 = recovered
        s_1_eval = max(0.0, s_1)
        t_guess_box[0] = t_k_1

        dni, dhi, theta_z = interpolate_forcing_linear(t_s, diurnal_forcing)
        cos_inc = max(0.0, math.cos(theta_z))
        e_ap_inc_rate = a_ap * (max(0.0, dni) * cos_inc + max(0.0, dhi))

        q_solar = absorbed_solar_power_w(
            dni,
            dhi,
            theta_z,
            aperture_area_m2=a_ap,
            concentration_ratio=c_ratio,
            tau_clean=config.tau_clean,
            tau_spray=config.tau_spray,
            alpha_vol=config.alpha_vol,
            theta_max_rad=theta_max_rad,
            sigma_beam_rad=config.sigma_beam_rad,
            optical_tracking_mode=config.optical_tracking_mode,
            cached_diurnal_eta_bar=cached_diurnal_eta_bar,
        )
        q_loss_1 = receiver_heat_loss_w(
            t_k_1,
            t_amb,
            a_ap,
            c_ratio,
            config.u_win_w_m2_k,
            config.ua_shell_w_k,
        )

        cas = solve_med_cascade(
            t_k_1=t_k_1,
            s_1=s_1,
            n_stages=n_stages,
            u_wall_w_m2_k=config.u_wall_w_m2_k,
            a_wall_m2=config.a_wall_m2,
            u_hull_w_m2_k=u_hull_eff,
            a_hull_m2=config.a_hull_m2,
            t_sea_k=t_sea,
            s_sea=s_sea,
            recovery_ratio=config.recovery_ratio,
            compute_scaling=False,
            warm_start=warm_box[0],
            allow_trial_extrapolation=True,
        )
        if cas.status is SolverStatusCode.INFEASIBLE_OR_NONCONVERGED:
            return dy, True
        last_eval_box[0] = (m_salt_val, h_1_val, cas)
        if cas.status is SolverStatusCode.OK:
            warm_box[0] = (list(cas.t_k_stages), list(cas.s_stages_kg_kg))
        else:
            warm_box[0] = None

        m_dot_f = cas.m_dot_feed_kg_s
        m_dot_d1 = cas.m_dot_distillate_stages_kg_s[0]
        m_dot_b1 = cas.m_dot_brine_stages_kg_s[0]
        m_dot_bn = cas.m_dot_brine_stages_kg_s[n_stages - 1]
        s_n = cas.s_stages_kg_kg[n_stages - 1]
        t_k_n = cas.t_k_stages[n_stages - 1]

        h_1_spec = h_sw(t_k_1, s_1_eval)
        h_v_1 = h_vapor(t_k_1, cas.t_v_stages[0])

        dy[_IDX_M_SALT_1] = m_dot_f * s_sea - m_dot_b1 * s_1_eval
        dy[_IDX_H_1] = (
            q_solar
            - q_loss_1
            + m_dot_f * h_feed_spec
            - m_dot_d1 * h_v_1
            - m_dot_b1 * h_1_spec
        )
        dy[_IDX_M_FEED] = m_dot_f
        dy[_IDX_M_BRINE_N] = m_dot_bn
        dy[_IDX_M_SALT_OUT] = m_dot_bn * s_n
        dy[_IDX_Q_SOLAR] = q_solar
        dy[_IDX_Q_LOSS_1] = q_loss_1
        dy[_IDX_Q_HULL] = cas.q_hull_w
        dy[_IDX_H_FEED] = m_dot_f * h_feed_spec

        h_dist_rate = 0.0
        for i in range(n_stages):
            m_di = cas.m_dot_distillate_stages_kg_s[i]
            dy[_IDX_STAGE_MD_BASE + i] = m_di
            if m_di > 0.0:
                h_dist_rate += m_di * h_f_w(cas.t_v_stages[i])
        dy[_IDX_H_DIST] = h_dist_rate
        dy[_IDX_H_BRINE_N] = m_dot_bn * h_sw(t_k_n, s_n) if m_dot_bn > 0.0 else 0.0

        carnot_factor = max(0.0, 1.0 - t_sea / t_k_1)
        dy[_IDX_XI_IN] = q_solar * carnot_factor
        dy[_IDX_XI_LOSS_1] = q_loss_1 * carnot_factor
        dy[_IDX_E_AP_INC] = e_ap_inc_rate
        return dy, False

    def validate_and_record_accepted(
        y: NDArray[np.float64],
        *,
        allow_fsal_cache: bool = False,
        skip_safe_cascade: bool = False,
    ) -> tuple[bool, float, float, list[float]]:
        """Strictly validate an accepted trajectory point and update run-wide extrema."""
        nonlocal traj_t_k_1_peak, traj_s_max, traj_any_active

        stage_margins = [math.inf] * n_stages
        m_salt_val = float(y[_IDX_M_SALT_1])
        h_1_val = float(y[_IDX_H_1])
        recovered = _recover_stage1_state(
            m_salt_val,
            h_1_val,
            m_1,
            t_guess_box[0],
            allow_trial_extrapolation=False,
        )
        if recovered is None:
            return False, t_guess_box[0], s_sea, stage_margins
        t_k_1, s_1 = recovered
        t_guess_box[0] = t_k_1

        cas: CascadeSolution | None = None
        if allow_fsal_cache and last_eval_box[0] is not None:
            cm, ch, c_sol = last_eval_box[0]
            if cm == m_salt_val and ch == h_1_val:
                # Verify all stages of the cached trial solution lie strictly inside domain
                if all(
                    T_BRINE_MIN_K <= ti <= T_BRINE_MAX_K
                    and S_BRINE_MIN_KG_KG <= si <= S_BRINE_MAX_KG_KG
                    for ti, si in zip(c_sol.t_k_stages, c_sol.s_stages_kg_kg, strict=True)
                ):
                    cas = c_sol

        # Restrict skip_safe_cascade strictly to N == 1 so downstream metallic
        # stages (2..N) scaling margins are never hidden at accepted midpoints.
        skip_n1_safe = (
            skip_safe_cascade and n_stages == 1 and s_1 <= s_1_guaranteed_safe_max
        )
        if cas is None and not skip_n1_safe:
            # When Stage 1 is sub-threshold (T_{v,1} <= T_sea), cascade is O(1) dormant
            if (t_k_1 - bpe_sw(t_k_1, s_1)) <= t_sea:
                if t_k_1 > traj_t_k_1_peak:
                    traj_t_k_1_peak = t_k_1
                if s_1 > traj_s_max:
                    traj_s_max = s_1
                sc1_m = evaluate_stage_scaling(t_k_1, s_1, is_volumetric_stage1=True).margin_k
                stage_margins[0] = sc1_m
                if sc1_m < traj_stage_min_margin[0]:
                    traj_stage_min_margin[0] = sc1_m
                traj_stage_ever_active[0] = True
                return True, t_k_1, s_1, stage_margins

            cas = solve_med_cascade(
                t_k_1=t_k_1,
                s_1=s_1,
                n_stages=n_stages,
                u_wall_w_m2_k=config.u_wall_w_m2_k,
                a_wall_m2=config.a_wall_m2,
                u_hull_w_m2_k=u_hull_eff,
                a_hull_m2=config.a_hull_m2,
                t_sea_k=t_sea,
                s_sea=s_sea,
                recovery_ratio=config.recovery_ratio,
                compute_scaling=False,
                warm_start=warm_box[0],
                allow_trial_extrapolation=False,
            )
            if cas.status is SolverStatusCode.INFEASIBLE_OR_NONCONVERGED:
                return False, t_k_1, s_1, stage_margins
            if cas.status is SolverStatusCode.OK:
                warm_box[0] = (list(cas.t_k_stages), list(cas.s_stages_kg_kg))

        # Record accepted-trajectory extrema & activity
        if t_k_1 > traj_t_k_1_peak:
            traj_t_k_1_peak = t_k_1
        if s_1 > traj_s_max:
            traj_s_max = s_1

        sc1_m = evaluate_stage_scaling(t_k_1, s_1, is_volumetric_stage1=True).margin_k
        stage_margins[0] = sc1_m
        if sc1_m < traj_stage_min_margin[0]:
            traj_stage_min_margin[0] = sc1_m
        traj_stage_ever_active[0] = True

        if cas is not None and cas.status is SolverStatusCode.OK:
            traj_any_active = True
            for i in range(1, n_stages):
                s_i = cas.s_stages_kg_kg[i]
                if s_i > traj_s_max:
                    traj_s_max = s_i
                m_i = evaluate_stage_scaling(
                    cas.t_k_stages[i], s_i, is_volumetric_stage1=False
                ).margin_k
                stage_margins[i] = m_i
                if m_i < traj_stage_min_margin[i]:
                    traj_stage_min_margin[i] = m_i
                traj_stage_ever_active[i] = True
        elif cas is None and (t_k_1 - bpe_sw(t_k_1, s_1)) > t_sea and n_stages == 1:
            traj_any_active = True

        return True, t_k_1, s_1, stage_margins

    def refine_accepted_step_margins(
        s_prev_val: float,
        s_end_val: float,
        t_mid_guess: float,
        prev_margins: list[float],
        mid_margins: list[float],
        end_margins: list[float],
        dh1_prev_val: float,
        dh1_next_val: float,
        eval_state_u: Callable[[float], NDArray[np.float64]],
    ) -> tuple[bool, bool]:
        """Multi-stage (1..N) 9-point octile + golden-section trough refinement on [0, 1]."""
        sal_or_cool = (
            dh1_prev_val <= 0.0
            or dh1_next_val <= 0.0
            or abs(s_end_val - s_prev_val) > 1.0e-9 * max(1.0, s_prev_val)
        )
        needs_trough_scan = False
        for i in range(n_stages):
            mp = prev_margins[i]
            mm = mid_margins[i]
            me = end_margins[i]
            m_min3 = min(mp, mm, me)
            if not math.isfinite(m_min3):
                continue
            if not (m_min3 <= traj_stage_min_margin[i] + 1.0 or m_min3 <= 4.0):
                continue
            if not (math.isfinite(mp) and math.isfinite(mm) and math.isfinite(me)):
                needs_trough_scan = True
                break
            curv = mp - 2.0 * mm + me
            interior_vertex = (mm < min(mp, me)) or (
                curv > -1.0e-6 and abs(me - mp) <= 3.0 * max(curv, 0.0) + 1.0e-6
            )
            if interior_vertex or (m_min3 <= 4.0 and (sal_or_cool or curv > -1.0e-6)):
                needs_trough_scan = True
                break

        if not needs_trough_scan:
            return True, False

        octile_grid: list[list[float]] = [[math.inf] * n_stages for _ in range(9)]
        octile_grid[0] = prev_margins
        octile_grid[4] = mid_margins
        octile_grid[8] = end_margins
        for q in (1, 2, 3, 5, 6, 7):
            y_oct = eval_state_u(0.125 * float(q))
            ok_oct, _, _, m_oct = validate_and_record_accepted(y_oct)
            if not ok_oct:
                return False, True
            octile_grid[q] = m_oct

        for stg_i in range(n_stages):
            q_best = 0
            m_best = octile_grid[0][stg_i]
            for q in range(1, 9):
                mq = octile_grid[q][stg_i]
                if mq < m_best:
                    m_best = mq
                    q_best = q
            if not math.isfinite(m_best) or m_best > traj_stage_min_margin[stg_i] + 0.25:
                continue

            u_lo = 0.125 * float(max(0, q_best - 1))
            u_hi = 0.125 * float(min(8, q_best + 1))

            def _neg_stage_margin(
                u_q: float,
                s_idx: int = stg_i,
                t_g: float = t_mid_guess,
            ) -> float:
                yq = eval_state_u(u_q)
                rec = _recover_stage1_state(
                    float(yq[_IDX_M_SALT_1]),
                    float(yq[_IDX_H_1]),
                    m_1,
                    t_g,
                    allow_trial_extrapolation=True,
                )
                if rec is None:
                    return -1.0e6
                tk1_q, s1_raw = rec
                s1_q = max(0.0, s1_raw)
                if s_idx == 0:
                    return -evaluate_stage_scaling(
                        tk1_q, s1_q, is_volumetric_stage1=True
                    ).margin_k
                cas_q = solve_med_cascade(
                    t_k_1=tk1_q,
                    s_1=s1_q,
                    n_stages=n_stages,
                    u_wall_w_m2_k=config.u_wall_w_m2_k,
                    a_wall_m2=config.a_wall_m2,
                    u_hull_w_m2_k=u_hull_eff,
                    a_hull_m2=config.a_hull_m2,
                    t_sea_k=t_sea,
                    s_sea=s_sea,
                    recovery_ratio=config.recovery_ratio,
                    compute_scaling=False,
                    warm_start=warm_box[0],
                    allow_trial_extrapolation=True,
                )
                if cas_q.status is not SolverStatusCode.OK:
                    return -1.0e6
                return -evaluate_stage_scaling(
                    cas_q.t_k_stages[s_idx],
                    cas_q.s_stages_kg_kg[s_idx],
                    is_volumetric_stage1=False,
                ).margin_k

            u_mstar = _golden_section_max_time(u_lo, u_hi, _neg_stage_margin, iters=24)
            y_mstar = eval_state_u(u_mstar)
            ok_mstar, _, _, _ = validate_and_record_accepted(y_mstar)
            if not ok_mstar:
                return False, True

        return True, True

    def is_exact_quiescent_interval(
        k: int,
        t_k_1: float,
        s_1: float,
    ) -> bool:
        """Return True iff ``dy(t, y) == 0`` identically on ``[time_s[k], time_s[k + 1]]``."""
        if (
            float(diurnal_forcing.dni_w_m2[k]) > 0.0
            or float(diurnal_forcing.dni_w_m2[k + 1]) > 0.0
            or float(diurnal_forcing.dhi_w_m2[k]) > 0.0
            or float(diurnal_forcing.dhi_w_m2[k + 1]) > 0.0
        ):
            return False
        if t_k_1 > t_amb:
            return False
        return (t_k_1 - bpe_sw(t_k_1, s_1)) <= t_sea

    y_history = np.zeros((state_dim, num_steps), dtype=_F8_LE)
    fault_from_idx: int | None = None

    ok0, t_cur, s_cur, prev_stage_margins = validate_and_record_accepted(y0)
    y_history[:, 0] = y0
    if not ok0:
        fault_from_idx = 0
        y_history[:, :] = y0[:, np.newaxis]
    else:
        y_cur = y0.copy()

        if integrator == "rk45":
            rk45_cap = min(max_substep_s, max(0.05, 0.5 * tau_char))

            def rhs_rk45(t_s: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
                dy, overflow = evaluate_rhs_trial(t_s, y)
                if overflow:
                    raise _TrialStageOverflowError
                return dy

            prev_h: float | None = None
            for k in range(num_steps - 1):
                if is_exact_quiescent_interval(k, t_cur, s_cur):
                    y_history[:, k + 1] = y_cur
                    continue

                t_a = float(time_s[k])
                t_b = float(time_s[k + 1])
                span = t_b - t_a
                seg_max_step = min(span, rk45_cap)
                first_step = (
                    min(seg_max_step, prev_h)
                    if prev_h is not None and prev_h > 0.0
                    else None
                )

                try:
                    stepper = RK45(
                        rhs_rk45,
                        t_a,
                        y_cur,
                        t_b,
                        max_step=seg_max_step,
                        rtol=_rk45_rtol,
                        atol=_rk45_atol,
                        first_step=first_step,
                    )
                except _TrialStageOverflowError:
                    fault_from_idx = k + 1
                    y_history[:, k + 1 :] = y_cur[:, np.newaxis]
                    break

                interval_faulted = False
                while stepper.status == "running":
                    t_prev = float(stepper.t)
                    t_prev_state = t_cur
                    s_prev_state = s_cur
                    h1_prev = float(y_cur[_IDX_H_1])
                    dh1_prev = float(stepper.f[_IDX_H_1])
                    try:
                        stepper.step()
                    except _TrialStageOverflowError:
                        interval_faulted = True
                        break
                    if stepper.status == "failed":
                        interval_faulted = True
                        break

                    t_next = float(stepper.t)
                    y_next = np.asarray(stepper.y, dtype=_F8_LE)
                    h1_next = float(y_next[_IDX_H_1])
                    dh1_next = float(stepper.f[_IDX_H_1])

                    ok_end, t_end_s, s_end_s, end_stage_margins = validate_and_record_accepted(
                        y_next, allow_fsal_cache=True, skip_safe_cascade=True
                    )
                    if not ok_end:
                        interval_faulted = True
                        break

                    # Always validate dense-output midpoint (never skips Stages 2..N when active)
                    dense = stepper.dense_output()
                    y_mid = np.asarray(dense(0.5 * (t_prev + t_next)), dtype=_F8_LE)
                    h1_mid = float(y_mid[_IDX_H_1])
                    ok_mid, t_mid_s, s_mid_s, mid_stage_margins = validate_and_record_accepted(
                        y_mid, skip_safe_cascade=True
                    )
                    if not ok_mid:
                        interval_faulted = True
                        break

                    # Refine exact interior local maximum of H_1(t) whenever bracketed
                    has_local_peak = (dh1_prev > 0.0 and dh1_next < 0.0) or (
                        h1_mid > h1_prev and h1_mid > h1_next
                    )
                    if has_local_peak:
                        def _dense_h1(t_q: float, d_fn: Any = dense) -> float:
                            return float(d_fn(t_q)[_IDX_H_1])

                        t_peak_star = _golden_section_max_time(t_prev, t_next, _dense_h1)
                        y_star = np.asarray(dense(t_peak_star), dtype=_F8_LE)
                        ok_star, _, _, _ = validate_and_record_accepted(y_star)
                        if not ok_star:
                            interval_faulted = True
                            break

                    # Multi-stage (1..N) 9-point octile + golden-section margin trough refinement
                    def _eval_dense_u(
                        u_q: float,
                        d_fn: Any = dense,
                        ta_s: float = t_prev,
                        dt_s_step: float = t_next - t_prev,
                    ) -> NDArray[np.float64]:
                        return np.asarray(d_fn(ta_s + u_q * dt_s_step), dtype=_F8_LE)

                    ok_trough, scanned_octiles = refine_accepted_step_margins(
                        s_prev_state,
                        s_end_s,
                        t_mid_s,
                        prev_stage_margins,
                        mid_stage_margins,
                        end_stage_margins,
                        dh1_prev,
                        dh1_next,
                        _eval_dense_u,
                    )
                    if not ok_trough:
                        interval_faulted = True
                        break

                    # Also scan interior points when approaching domain boundaries
                    if not scanned_octiles and (
                        _near_domain_boundary(t_prev_state, s_prev_state)
                        or _near_domain_boundary(t_mid_s, s_mid_s)
                        or _near_domain_boundary(t_end_s, s_end_s)
                    ):
                        for frac in (0.125, 0.25, 0.375, 0.625, 0.75, 0.875):
                            y_in = np.asarray(
                                dense(t_prev + frac * (t_next - t_prev)), dtype=_F8_LE
                            )
                            ok_in, _, _, _ = validate_and_record_accepted(y_in)
                            if not ok_in:
                                interval_faulted = True
                                break
                        if interval_faulted:
                            break

                    y_cur = y_next
                    t_cur = t_end_s
                    s_cur = s_end_s
                    prev_stage_margins = end_stage_margins
                    prev_h = float(stepper.step_size)

                if interval_faulted:
                    fault_from_idx = k + 1
                    y_history[:, k + 1 :] = y_cur[:, np.newaxis]
                    break

                y_history[:, k + 1] = y_cur
        else:
            # Stability-bounded fixed-order RK4 substepping (never clips state)
            dt_sub_limit = min(max_substep_s, max(0.01, 0.20 * tau_char))

            for k in range(num_steps - 1):
                if is_exact_quiescent_interval(k, t_cur, s_cur):
                    y_history[:, k + 1] = y_cur
                    continue

                t_a = float(time_s[k])
                t_b = float(time_s[k + 1])
                span = t_b - t_a
                n_sub = max(1, math.ceil(span / dt_sub_limit))
                h_nom = span / float(n_sub)

                interval_faulted = False
                t_sub = t_a
                remaining = span
                while remaining > 1.0e-12:
                    h = min(h_nom, remaining)
                    step_done = False
                    halvings = 0
                    while not step_done:
                        k1, bad1 = evaluate_rhs_trial(t_sub, y_cur)
                        if bad1:
                            interval_faulted = True
                            break
                        k2, bad2 = evaluate_rhs_trial(t_sub + 0.5 * h, y_cur + 0.5 * h * k1)
                        k3, bad3 = evaluate_rhs_trial(t_sub + 0.5 * h, y_cur + 0.5 * h * k2)
                        k4, bad4 = evaluate_rhs_trial(t_sub + h, y_cur + h * k3)
                        if bad2 or bad3 or bad4:
                            if halvings < 6:
                                h *= 0.5
                                halvings += 1
                                continue
                            interval_faulted = True
                            break

                        y_next = y_cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                        # Evaluate RHS at y_next first so FSAL cache updates Stages 2..N
                        # scaling margins & s_max inside validate_and_record_accepted at zero cost.
                        dy_end, bad_end = evaluate_rhs_trial(t_sub + h, y_next)
                        ok_next, t_next_s, s_next_s, end_stage_margins = (
                            validate_and_record_accepted(
                                y_next, allow_fsal_cache=(not bad_end), skip_safe_cascade=True
                            )
                        )
                        if not ok_next:
                            interval_faulted = True
                            break

                        # Cubic Hermite midpoint & local-peak refinement on [t_sub, t_sub + h]
                        dy_end_use = k4 if bad_end else dy_end
                        y_mid = _hermite_eval(0.5, h, y_cur, k1, y_next, dy_end_use)
                        h1_prev = float(y_cur[_IDX_H_1])
                        h1_mid = float(y_mid[_IDX_H_1])
                        h1_next = float(y_next[_IDX_H_1])

                        ok_mid, t_mid_s, s_mid_s, mid_stage_margins = (
                            validate_and_record_accepted(y_mid, skip_safe_cascade=True)
                        )
                        if not ok_mid:
                            interval_faulted = True
                            break

                        has_local_peak = (
                            float(k1[_IDX_H_1]) > 0.0 and float(dy_end_use[_IDX_H_1]) < 0.0
                        ) or (h1_mid > h1_prev and h1_mid > h1_next)
                        if has_local_peak:
                            def _hermite_h1(
                                u_q: float,
                                hh: float = h,
                                y0_s: NDArray[np.float64] = y_cur,
                                d0_s: NDArray[np.float64] = k1,
                                y1_s: NDArray[np.float64] = y_next,
                                d1_s: NDArray[np.float64] = dy_end_use,
                            ) -> float:
                                return float(
                                    _hermite_eval(u_q, hh, y0_s, d0_s, y1_s, d1_s)[_IDX_H_1]
                                )

                            u_star = _golden_section_max_time(0.0, 1.0, _hermite_h1)
                            y_star = _hermite_eval(u_star, h, y_cur, k1, y_next, dy_end_use)
                            ok_star, _, _, _ = validate_and_record_accepted(y_star)
                            if not ok_star:
                                interval_faulted = True
                                break

                        def _eval_hermite_u(
                            u_q: float,
                            hh: float = h,
                            y0_s: NDArray[np.float64] = y_cur,
                            d0_s: NDArray[np.float64] = k1,
                            y1_s: NDArray[np.float64] = y_next,
                            d1_s: NDArray[np.float64] = dy_end_use,
                        ) -> NDArray[np.float64]:
                            return _hermite_eval(u_q, hh, y0_s, d0_s, y1_s, d1_s)

                        ok_trough, scanned_octiles = refine_accepted_step_margins(
                            s_cur,
                            s_next_s,
                            t_mid_s,
                            prev_stage_margins,
                            mid_stage_margins,
                            end_stage_margins,
                            float(k1[_IDX_H_1]),
                            float(dy_end_use[_IDX_H_1]),
                            _eval_hermite_u,
                        )
                        if not ok_trough:
                            interval_faulted = True
                            break

                        if not scanned_octiles and (
                            _near_domain_boundary(t_cur, s_cur)
                            or _near_domain_boundary(t_mid_s, s_mid_s)
                            or _near_domain_boundary(t_next_s, s_next_s)
                        ):
                            for frac in (0.25, 0.75):
                                y_in = _hermite_eval(frac, h, y_cur, k1, y_next, dy_end_use)
                                ok_in, _, _, _ = validate_and_record_accepted(y_in)
                                if not ok_in:
                                    interval_faulted = True
                                    break
                            if interval_faulted:
                                break

                        y_cur = y_next
                        t_cur = t_next_s
                        s_cur = s_next_s
                        prev_stage_margins = end_stage_margins
                        t_sub += h
                        remaining = t_b - t_sub
                        step_done = True

                    if interval_faulted:
                        break

                if interval_faulted:
                    fault_from_idx = k + 1
                    y_history[:, k + 1 :] = y_cur[:, np.newaxis]
                    break

                y_history[:, k + 1] = y_cur

    # -----------------------------------------------------------------------
    # Post-process discrete output channels, per-stage tracking & snapshot
    # -----------------------------------------------------------------------
    t_k_1_arr = np.empty(num_steps, dtype=_F8_LE)
    s_1_arr = np.empty(num_steps, dtype=_F8_LE)
    m_dot_d_tot_arr = np.empty(num_steps, dtype=_F8_LE)
    q_solar_arr = np.empty(num_steps, dtype=_F8_LE)
    q_loss_1_arr = np.empty(num_steps, dtype=_F8_LE)
    q_hull_arr = np.empty(num_steps, dtype=_F8_LE)
    min_margin_arr = np.empty(num_steps, dtype=_F8_LE)
    step_status_arr = np.empty(num_steps, dtype=_F8_LE)

    t_guess_post = t_sea
    warm_post: tuple[list[float], list[float]] | None = None
    cascade_snapshots: list[CascadeSolution | None] = [None] * num_steps

    for k in range(num_steps):
        dni_k = float(diurnal_forcing.dni_w_m2[k])
        dhi_k = float(diurnal_forcing.dhi_w_m2[k])
        zen_k = float(diurnal_forcing.solar_zenith_rad[k])
        q_solar_k = absorbed_solar_power_w(
            dni_k,
            dhi_k,
            zen_k,
            aperture_area_m2=a_ap,
            concentration_ratio=c_ratio,
            tau_clean=config.tau_clean,
            tau_spray=config.tau_spray,
            alpha_vol=config.alpha_vol,
            theta_max_rad=theta_max_rad,
            sigma_beam_rad=config.sigma_beam_rad,
            optical_tracking_mode=config.optical_tracking_mode,
            cached_diurnal_eta_bar=cached_diurnal_eta_bar,
        )
        q_solar_arr[k] = q_solar_k

        recovered = _recover_stage1_state(
            float(y_history[_IDX_M_SALT_1, k]),
            float(y_history[_IDX_H_1, k]),
            m_1,
            t_guess_post,
            allow_trial_extrapolation=False,
        )
        is_faulted_step = fault_from_idx is not None and k >= fault_from_idx

        if recovered is None:
            if fault_from_idx is None:
                fault_from_idx = k
            t_k_1_arr[k] = t_guess_post
            s_1_arr[k] = s_sea
            m_dot_d_tot_arr[k] = 0.0
            q_loss_1_arr[k] = 0.0
            q_hull_arr[k] = 0.0
            min_margin_arr[k] = 0.0
            step_status_arr[k] = float(int(SolverStatusCode.INFEASIBLE_OR_NONCONVERGED))
            continue

        t_k_1, s_1 = recovered
        t_guess_post = t_k_1
        t_k_1_arr[k] = t_k_1
        s_1_arr[k] = s_1
        q_loss_1_arr[k] = receiver_heat_loss_w(
            t_k_1, t_amb, a_ap, c_ratio, config.u_win_w_m2_k, config.ua_shell_w_k
        )

        cas = solve_med_cascade(
            t_k_1=t_k_1,
            s_1=s_1,
            n_stages=n_stages,
            u_wall_w_m2_k=config.u_wall_w_m2_k,
            a_wall_m2=config.a_wall_m2,
            u_hull_w_m2_k=u_hull_eff,
            a_hull_m2=config.a_hull_m2,
            t_sea_k=t_sea,
            s_sea=s_sea,
            recovery_ratio=config.recovery_ratio,
            warm_start=warm_post,
        )
        cascade_snapshots[k] = cas
        if cas.status is SolverStatusCode.OK:
            warm_post = (list(cas.t_k_stages), list(cas.s_stages_kg_kg))
        else:
            warm_post = None

        m_dot_d_tot_arr[k] = 0.0 if is_faulted_step else cas.m_dot_distillate_total_kg_s
        q_hull_arr[k] = 0.0 if is_faulted_step else cas.q_hull_w

        if is_faulted_step or cas.status is SolverStatusCode.INFEASIBLE_OR_NONCONVERGED:
            if fault_from_idx is None:
                fault_from_idx = k
            step_status_arr[k] = float(int(SolverStatusCode.INFEASIBLE_OR_NONCONVERGED))
        else:
            step_status_arr[k] = float(int(cas.status))

        # Merge sampled points with continuous accepted-trajectory extrema
        if not is_faulted_step:
            if t_k_1 > traj_t_k_1_peak:
                traj_t_k_1_peak = t_k_1
            sc_1_margin = cas.scaling_stages[0].margin_k
            if sc_1_margin < traj_stage_min_margin[0]:
                traj_stage_min_margin[0] = sc_1_margin
            traj_stage_ever_active[0] = True

            if cas.status is SolverStatusCode.OK:
                traj_any_active = True
                for i in range(1, n_stages):
                    m_i = cas.scaling_stages[i].margin_k
                    if m_i < traj_stage_min_margin[i]:
                        traj_stage_min_margin[i] = m_i
                    traj_stage_ever_active[i] = True
                traj_s_max = max(traj_s_max, max(cas.s_stages_kg_kg))
            else:
                traj_s_max = max(traj_s_max, s_1)

        min_margin_arr[k] = min(sc.margin_k for sc in cas.scaling_stages)

    y_end = y_history[:, -1]
    stage_md_totals = [float(y_end[_IDX_STAGE_MD_BASE + i]) for i in range(n_stages)]
    m_d_total = sum(stage_md_totals)

    # Whole-run status precedence: -1 > 0 > 1 across continuous accepted trajectory
    if fault_from_idx is not None or bool(np.any(step_status_arr == -1.0)):
        overall_status = SolverStatusCode.INFEASIBLE_OR_NONCONVERGED
    elif traj_any_active or m_d_total > 0.0 or bool(np.any(step_status_arr == 0.0)):
        overall_status = SolverStatusCode.OK
    else:
        overall_status = SolverStatusCode.DORMANT_OR_BPE_CHOKED

    # Deterministic Peak-Production Snapshot index k_peak (sampled grid, smallest index on ties)
    if float(np.max(m_dot_d_tot_arr)) > 0.0:
        k_peak = int(np.argmax(m_dot_d_tot_arr))
    else:
        k_peak = int(np.argmax(t_k_1_arr))

    peak_cas = cascade_snapshots[k_peak]
    if peak_cas is None:
        peak_cas = solve_med_cascade(
            t_k_1=float(t_k_1_arr[k_peak]),
            s_1=float(s_1_arr[k_peak]),
            n_stages=n_stages,
            u_wall_w_m2_k=config.u_wall_w_m2_k,
            a_wall_m2=config.a_wall_m2,
            u_hull_w_m2_k=u_hull_eff,
            a_hull_m2=config.a_hull_m2,
            t_sea_k=t_sea,
            s_sea=s_sea,
            recovery_ratio=config.recovery_ratio,
        )

    # Populate StageProfileEntry tuple (1..N)
    stage_profiles_list: list[StageProfileEntry] = []
    for i in range(n_stages):
        if not traj_stage_ever_active[i]:
            t_snap = t_sea if i > 0 else float(t_k_1_arr[k_peak])
            s_snap = s_sea if i > 0 else float(s_1_arr[k_peak])
            traj_stage_min_margin[i] = evaluate_stage_scaling(
                t_snap, s_snap, is_volumetric_stage1=(i == 0)
            ).margin_k

        stage_profiles_list.append(
            StageProfileEntry(
                stage_index=i + 1,
                t_k_peak=peak_cas.t_k_stages[i],
                t_v_peak=peak_cas.t_v_stages[i],
                bpe_peak_k=peak_cas.bpe_stages_k[i],
                salinity_peak_kg_kg=peak_cas.s_stages_kg_kg[i],
                min_scaling_margin_k=traj_stage_min_margin[i],
                m_distillate_kg=stage_md_totals[i],
            )
        )
    stage_profiles = tuple(stage_profiles_list)

    # Exact whole-system 24-hour conservation residuals
    m_f_total = float(y_end[_IDX_M_FEED])
    m_b_n_total = float(y_end[_IDX_M_BRINE_N])
    m_salt_out_total = float(y_end[_IDX_M_SALT_OUT])
    q_solar_total = float(y_end[_IDX_Q_SOLAR])
    q_loss_1_total = float(y_end[_IDX_Q_LOSS_1])
    q_hull_total = float(y_end[_IDX_Q_HULL])
    h_feed_total = float(y_end[_IDX_H_FEED])
    h_dist_total = float(y_end[_IDX_H_DIST])
    h_brine_n_total = float(y_end[_IDX_H_BRINE_N])
    xi_in_total = float(y_end[_IDX_XI_IN])
    xi_loss_1_total = float(y_end[_IDX_XI_LOSS_1])
    e_ap_inc_total = float(y_end[_IDX_E_AP_INC])

    delta_m_salt_1 = float(y_end[_IDX_M_SALT_1] - y0[_IDX_M_SALT_1])
    delta_h_1 = float(y_end[_IDX_H_1] - y0[_IDX_H_1])

    residual_water_mass = abs(m_f_total - (m_d_total + m_b_n_total)) / max(m_f_total, m_1, 1.0)
    m_salt_in = m_f_total * s_sea
    residual_salt_mass = abs(m_salt_in - m_salt_out_total - delta_m_salt_1) / max(
        m_salt_in, m_1 * s_sea, 1.0e-3
    )

    e_in = q_solar_total + h_feed_total
    e_out = h_dist_total + h_brine_n_total + q_loss_1_total + q_hull_total
    residual_energy = abs(e_in - e_out - delta_h_1) / max(q_solar_total, e_in, 1.0)

    gor = (m_d_total * H_FG_REF_J_PER_KG) / max(q_solar_total, 1.0)
    min_scaling_margin_overall = min(entry.min_scaling_margin_k for entry in stage_profiles)

    # Consistent borderline scaling-threshold refinement (+/-0.15 K around 0.0 K & 3.0 K)
    if (
        integrator == "rk45"
        and _refine_borderline
        and max_substep_s > 0.25
        and overall_status is not SolverStatusCode.INFEASIBLE_OR_NONCONVERGED
        and (
            abs(min_scaling_margin_overall) <= 0.15
            or abs(min_scaling_margin_overall - 3.0) <= 0.15
        )
    ):
        total_span_s = float(time_s[-1] - time_s[0])
        if total_span_s <= 1800.0:
            return solve_diurnal_med_python(
                config,
                forcing=diurnal_forcing,
                rom=rom,
                integrator="rk45",
                max_substep_s=0.25,
                _rk45_rtol=1.0e-9,
                _rk45_atol=1.0e-11,
                _refine_borderline=False,
            )

        # Long-horizon borderline run: refine only the near-minimum active window
        near_idxs = np.flatnonzero(min_margin_arr <= min_scaling_margin_overall + 2.5)
        if near_idxs.size > 0:
            k_win_lo = max(0, int(near_idxs[0]) - 5)
            k_win_hi = min(num_steps - 1, int(near_idxs[-1]) + 5)
            y_win = y_history[:, k_win_lo].copy()
            ok_w0, _, s_w_cur, prev_w_margins = validate_and_record_accepted(y_win)
            if ok_w0:
                def _rhs_win(t_s: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
                    dy, overflow = evaluate_rhs_trial(t_s, y)
                    if overflow:
                        raise _TrialStageOverflowError
                    return dy

                for kw in range(k_win_lo, k_win_hi):
                    ta_w = float(time_s[kw])
                    tb_w = float(time_s[kw + 1])
                    try:
                        st_w = RK45(
                            _rhs_win,
                            ta_w,
                            y_win,
                            tb_w,
                            max_step=min(tb_w - ta_w, 0.25),
                            rtol=1.0e-9,
                            atol=1.0e-11,
                        )
                    except _TrialStageOverflowError:
                        break
                    win_fault = False
                    while st_w.status == "running":
                        tp_w = float(st_w.t)
                        dh_p_w = float(st_w.f[_IDX_H_1])
                        try:
                            st_w.step()
                        except _TrialStageOverflowError:
                            win_fault = True
                            break
                        if st_w.status == "failed":
                            win_fault = True
                            break
                        tn_w = float(st_w.t)
                        yn_w = np.asarray(st_w.y, dtype=_F8_LE)
                        dh_n_w = float(st_w.f[_IDX_H_1])
                        ok_we, _, s_we, end_w_m = validate_and_record_accepted(
                            yn_w, allow_fsal_cache=True, skip_safe_cascade=True
                        )
                        if not ok_we:
                            win_fault = True
                            break
                        dn_w = st_w.dense_output()
                        ym_w = np.asarray(dn_w(0.5 * (tp_w + tn_w)), dtype=_F8_LE)
                        ok_wm, t_wm, _, mid_w_m = validate_and_record_accepted(
                            ym_w, skip_safe_cascade=True
                        )
                        if not ok_wm:
                            win_fault = True
                            break

                        def _eval_win_u(
                            u_q: float,
                            d_fn: Any = dn_w,
                            ta_s: float = tp_w,
                            dt_s_step: float = tn_w - tp_w,
                        ) -> NDArray[np.float64]:
                            return np.asarray(d_fn(ta_s + u_q * dt_s_step), dtype=_F8_LE)

                        ok_wt, _ = refine_accepted_step_margins(
                            s_w_cur,
                            s_we,
                            t_wm,
                            prev_w_margins,
                            mid_w_m,
                            end_w_m,
                            dh_p_w,
                            dh_n_w,
                            _eval_win_u,
                        )
                        if not ok_wt:
                            win_fault = True
                            break
                        y_win = yn_w
                        s_w_cur = s_we
                        prev_w_margins = end_w_m
                    if win_fault:
                        break

                stage_profiles = tuple(
                    StageProfileEntry(
                        stage_index=entry.stage_index,
                        t_k_peak=entry.t_k_peak,
                        t_v_peak=entry.t_v_peak,
                        bpe_peak_k=entry.bpe_peak_k,
                        salinity_peak_kg_kg=entry.salinity_peak_kg_kg,
                        min_scaling_margin_k=traj_stage_min_margin[idx_p],
                        m_distillate_kg=entry.m_distillate_kg,
                    )
                    for idx_p, entry in enumerate(stage_profiles)
                )
                min_scaling_margin_overall = min(
                    entry.min_scaling_margin_k for entry in stage_profiles
                )

    # First-Law energy split & scoped Second-Law diagnostics (signed, unclamped)
    w_rev_bench = m_d_total * w_min_separation_j_kg(t_sea, s_sea, config.recovery_ratio)
    exergy_unalloc = xi_in_total - xi_loss_1_total - w_rev_bench
    diagnostics = EnergyExergyDiagnostics(
        e_ap_inc_j=e_ap_inc_total,
        e_loss_opt_j=e_ap_inc_total - q_solar_total,
        delta_h_streams_net_j=(h_dist_total + h_brine_n_total - h_feed_total),
        delta_h_1_j=delta_h_1,
        exergy_thermal_in_j=xi_in_total,
        exergy_loss_1_j=xi_loss_1_total,
        w_rev_bench_j=w_rev_bench,
        exergy_unalloc_j=exergy_unalloc,
        k_peak=k_peak,
    )

    summary = DiurnalSummary(
        m_distillate_total_kg=m_d_total,
        gor=gor,
        t_k_1_peak=traj_t_k_1_peak,
        s_max_kg_kg=traj_s_max,
        min_scaling_margin_k=min_scaling_margin_overall,
        q_solar_total_j=q_solar_total,
        q_hull_total_j=q_hull_total,
        q_loss_1_total_j=q_loss_1_total,
        exergy_thermal_in_total_j=xi_in_total,
        residual_water_mass=residual_water_mass,
        residual_salt_mass=residual_salt_mass,
        residual_energy=residual_energy,
        solver_status_code=overall_status,
        ffi_abi_version_echo=FFI_ABI_VERSION,
    )

    return DiurnalResult(
        t_k_1=t_k_1_arr,
        s_1_kg_kg=s_1_arr,
        m_dot_distillate_total_kg_s=m_dot_d_tot_arr,
        q_solar_w=q_solar_arr,
        q_loss_1_w=q_loss_1_arr,
        q_hull_w=q_hull_arr,
        min_scaling_margin_k=min_margin_arr,
        step_status_code=step_status_arr,
        summary=summary,
        stage_profiles=stage_profiles,
        time_s=np.array(time_s, dtype=_F8_LE, copy=True),
        diagnostics=diagnostics,
    )


__all__ = [
    "receiver_heat_loss_w",
    "solve_diurnal_med_python",
]
