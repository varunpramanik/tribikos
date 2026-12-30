"""Module B — Conservative extensive Stage-1 volumetric boiler diurnal ODE solver.

Implements ``PHYSICS_SPEC.md`` §§4.2–4.4 strictly in base SI units:
- Integrates conserved extensive Stage-1 state ``[M_salt_1, H_1]`` alongside
  exact cumulative boundary mass, salt, enthalpy, energy, and exergy fluxes so
  whole-system 24-hour conservation closes without post-hoc trapezoidal drift.
- Geometry-coupled Stage-1 receiver loss ``A_abs(C) = A_ap / C``.
- Piecewise-linear interpolation of discrete forcing arrays at every internal
  ODE substep, matching Mojo FFI forcing identically.
- Interval-by-interval adaptive ``scipy.integrate.RK45`` reference oracle
  (never stepping over narrow forcing pulses or piecewise-linear knots) and
  stability-bounded substepped fixed-order ``RK4`` integrator.
- Exact accepted-trajectory domain checking (avoiding false positives on
  unaccepted RK trial stages while catching mid-interval domain excursions) and
  consistent ``STEP_STATUS_CODE`` -> ``SOLVER_STATUS_CODE`` propagation.
- Deterministic peak-production stage snapshot (``k_peak``), whole-run status
  precedence (``-1 > 0 > 1``), and FFI ABI v1 telemetry packaging.
"""

from __future__ import annotations

import math
from typing import Literal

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


def solve_diurnal_med_python(
    config: SimulationConfig,
    forcing: DiurnalForcing | None = None,
    *,
    dt_s: float = 60.0,
    duration_s: float = 86400.0,
    rom: HydrodynamicROM | None = None,
    integrator: Literal["rk45", "rk4_substep"] = "rk45",
    max_substep_s: float = 10.0,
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

    diurnal_forcing = (
        forcing
        if forcing is not None
        else generate_diurnal_forcing(config, dt_s=dt_s, duration_s=duration_s)
    )
    time_s = diurnal_forcing.time_s
    num_steps = diurnal_forcing.num_steps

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
    # Strict Stage-1 salinity bound guaranteeing terminal s_N < s_1 / (1 - R_w) <= S_BRINE_MAX
    s_1_guaranteed_safe_max = S_BRINE_MAX_KG_KG * (1.0 - config.recovery_ratio)

    def evaluate_rhs_trial(t_s: float, y: NDArray[np.float64]) -> tuple[NDArray[np.float64], bool]:
        """Evaluate ODE RHS during unaccepted RK trial stage evaluations."""
        dy = np.zeros(state_dim, dtype=_F8_LE)
        recovered = _recover_stage1_state(
            float(y[_IDX_M_SALT_1]),
            float(y[_IDX_H_1]),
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

    def validate_accepted_state(
        y: NDArray[np.float64],
        *,
        skip_safe_cascade: bool = False,
    ) -> tuple[bool, float, float]:
        """Strictly validate an accepted trajectory point against ``PHYSICS_SPEC.md`` bounds."""
        recovered = _recover_stage1_state(
            float(y[_IDX_M_SALT_1]),
            float(y[_IDX_H_1]),
            m_1,
            t_guess_box[0],
            allow_trial_extrapolation=False,
        )
        if recovered is None:
            return False, t_guess_box[0], s_sea
        t_k_1, s_1 = recovered
        t_guess_box[0] = t_k_1

        # When T_K_1 is strictly in [278.15, 408.15] K, T_sea is in [278.15, 313.15] K,
        # and s_1 <= 0.120 * (1 - R_w) guarantees s_N < s_1 / (1 - R_w) <= 0.120,
        # all intermediate stages are mathematically bounded inside the correlation domain
        # whenever the step's RHS evaluation already succeeded without infeasibility.
        if skip_safe_cascade and s_1 <= s_1_guaranteed_safe_max:
            return True, t_k_1, s_1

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
            return False, t_k_1, s_1
        if cas.status is SolverStatusCode.OK:
            warm_box[0] = (list(cas.t_k_stages), list(cas.s_stages_kg_kg))
        return True, t_k_1, s_1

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

    ok0, t_cur, s_cur = validate_accepted_state(y0)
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
                        rtol=1.0e-7,
                        atol=1.0e-9,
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
                    # RK45 is FSAL: rhs_rk45 already evaluated solve_med_cascade at (t_next, y_next)
                    ok_end, t_end_s, s_end_s = validate_accepted_state(
                        y_next, skip_safe_cascade=True
                    )
                    if not ok_end:
                        interval_faulted = True
                        break

                    # Always validate dense-output midpoint; scan finer interior
                    # points when trajectory approaches a domain boundary.
                    dense = stepper.dense_output()
                    y_mid = np.asarray(dense(0.5 * (t_prev + t_next)), dtype=_F8_LE)
                    ok_mid, t_mid_s, s_mid_s = validate_accepted_state(
                        y_mid, skip_safe_cascade=True
                    )
                    if not ok_mid:
                        interval_faulted = True
                        break

                    if (
                        _near_domain_boundary(t_prev_state, s_prev_state)
                        or _near_domain_boundary(t_mid_s, s_mid_s)
                        or _near_domain_boundary(t_end_s, s_end_s)
                    ):
                        for frac in (
                            0.0625,
                            0.125,
                            0.1875,
                            0.25,
                            0.3125,
                            0.375,
                            0.4375,
                            0.5625,
                            0.625,
                            0.6875,
                            0.75,
                            0.8125,
                            0.875,
                            0.9375,
                        ):
                            y_in = np.asarray(
                                dense(t_prev + frac * (t_next - t_prev)), dtype=_F8_LE
                            )
                            ok_in, _, _ = validate_accepted_state(y_in)
                            if not ok_in:
                                interval_faulted = True
                                break
                        if interval_faulted:
                            break

                    y_cur = y_next
                    t_cur = t_end_s
                    s_cur = s_end_s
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
                        ok_next, t_next_s, s_next_s = validate_accepted_state(
                            y_next, skip_safe_cascade=True
                        )
                        if not ok_next:
                            interval_faulted = True
                            break

                        # Check cubic Hermite midpoint when approaching a domain boundary
                        if _near_domain_boundary(t_cur, s_cur) or _near_domain_boundary(
                            t_next_s, s_next_s
                        ):
                            y_mid = 0.5 * (y_cur + y_next) + (h / 8.0) * (k1 - k4)
                            ok_mid, _, _ = validate_accepted_state(y_mid)
                            if not ok_mid:
                                interval_faulted = True
                                break

                        y_cur = y_next
                        t_cur = t_next_s
                        s_cur = s_next_s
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

    stage_min_margin = [math.inf] * n_stages
    stage_ever_active = [False] * n_stages
    s_max = s_sea
    t_guess_post = t_sea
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
        )
        cascade_snapshots[k] = cas
        m_dot_d_tot_arr[k] = 0.0 if is_faulted_step else cas.m_dot_distillate_total_kg_s
        q_hull_arr[k] = 0.0 if is_faulted_step else cas.q_hull_w

        if is_faulted_step or cas.status is SolverStatusCode.INFEASIBLE_OR_NONCONVERGED:
            if fault_from_idx is None:
                fault_from_idx = k
            step_status_arr[k] = float(int(SolverStatusCode.INFEASIBLE_OR_NONCONVERGED))
        else:
            step_status_arr[k] = float(int(cas.status))

        # Track Stage-1 scaling margin across ALL valid steps; Stages 2..N across active steps
        sc_1_margin = cas.scaling_stages[0].margin_k
        if sc_1_margin < stage_min_margin[0]:
            stage_min_margin[0] = sc_1_margin
        stage_ever_active[0] = True

        if not is_faulted_step and cas.status is SolverStatusCode.OK:
            for i in range(1, n_stages):
                m_i = cas.scaling_stages[i].margin_k
                if m_i < stage_min_margin[i]:
                    stage_min_margin[i] = m_i
                stage_ever_active[i] = True
            s_max = max(s_max, max(cas.s_stages_kg_kg))
        else:
            s_max = max(s_max, s_1)

        min_margin_arr[k] = min(sc.margin_k for sc in cas.scaling_stages)

    # Whole-run status precedence: -1 > 0 > 1 (always consistent with step_status_arr)
    if fault_from_idx is not None or bool(np.any(step_status_arr == -1.0)):
        overall_status = SolverStatusCode.INFEASIBLE_OR_NONCONVERGED
    elif bool(np.any(step_status_arr == 0.0)):
        overall_status = SolverStatusCode.OK
    else:
        overall_status = SolverStatusCode.DORMANT_OR_BPE_CHOKED

    # Deterministic Peak-Production Snapshot index k_peak (smallest index on ties)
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
    y_end = y_history[:, -1]
    stage_md_totals = [float(y_end[_IDX_STAGE_MD_BASE + i]) for i in range(n_stages)]
    stage_profiles_list: list[StageProfileEntry] = []
    for i in range(n_stages):
        if not stage_ever_active[i]:
            t_snap = t_sea if i > 0 else float(t_k_1_arr[k_peak])
            s_snap = s_sea if i > 0 else float(s_1_arr[k_peak])
            stage_min_margin[i] = evaluate_stage_scaling(
                t_snap, s_snap, is_volumetric_stage1=(i == 0)
            ).margin_k

        stage_profiles_list.append(
            StageProfileEntry(
                stage_index=i + 1,
                t_k_peak=peak_cas.t_k_stages[i],
                t_v_peak=peak_cas.t_v_stages[i],
                bpe_peak_k=peak_cas.bpe_stages_k[i],
                salinity_peak_kg_kg=peak_cas.s_stages_kg_kg[i],
                min_scaling_margin_k=stage_min_margin[i],
                m_distillate_kg=stage_md_totals[i],
            )
        )
    stage_profiles = tuple(stage_profiles_list)

    # Exact whole-system 24-hour conservation residuals
    m_f_total = float(y_end[_IDX_M_FEED])
    m_d_total = sum(stage_md_totals)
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
    t_k_1_peak = float(np.max(t_k_1_arr))
    min_scaling_margin_overall = min(entry.min_scaling_margin_k for entry in stage_profiles)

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
        t_k_1_peak=t_k_1_peak,
        s_max_kg_kg=s_max,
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
