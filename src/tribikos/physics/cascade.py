"""Module C — N-stage forward-feed opaque MED cascade & submerged hull condenser.

Implements ``PHYSICS_SPEC.md`` §4.3 strictly in base SI units:
- Wave-assisted submerged hull conductance ``U_hull(Hs, Tp)``.
- Out-of-domain guard (``T_K in [278.15, 408.15] K``, ``s in [0.0, 0.120] kg/kg``)
  returning ``SolverStatusCode.INFEASIBLE_OR_NONCONVERGED (-1)``.
- Exact ``N = 1`` analytical hull boundary and smooth feed-normalized affine
  marching solver for ``N in 2..12`` without unbracketed Jacobian chatter near
  dawn/dusk BPE-choking transitions.
- Prescribed-temperature Stage-1 steady control-volume solver for ``TV-LIM-3A``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from tribikos.physics.scaling import StageScalingResult, evaluate_stage_scaling
from tribikos.physics.seawater import bpe_sw, h_f_w, h_fg_w, h_sw, h_vapor
from tribikos.schemas import CP_VAPOR_J_PER_KG_K, MAX_STAGES, SolverStatusCode

T_BRINE_MIN_K: float = 278.15
T_BRINE_MAX_K: float = 408.15
S_BRINE_MIN_KG_KG: float = 0.0
S_BRINE_MAX_KG_KG: float = 0.120

# Extended mathematical guard rails used ONLY during unaccepted RK trial stage evaluations
_T_TRIAL_MIN_K: float = 260.0
_T_TRIAL_MAX_K: float = 445.0
_S_TRIAL_MIN_KG_KG: float = -1.0e-6
_S_TRIAL_MAX_KG_KG: float = 0.155


def effective_hull_u_w_m2_k(
    hs_m: float,
    tp_s: float,
    u_hull_0: float = 2500.0,
    k_wave: float = 1200.0,
) -> float:
    """Return wave-assisted submerged hull condenser HTC ``U_hull`` [W/(m^2*K)]."""
    if not all(math.isfinite(v) for v in (hs_m, tp_s, u_hull_0, k_wave)):
        raise ValueError("Inputs to effective_hull_u_w_m2_k must be finite")
    if hs_m < 0.0:
        raise ValueError(f"hs_m must be >= 0, got {hs_m}")
    if tp_s <= 0.0:
        raise ValueError(f"tp_s must be > 0, got {tp_s}")
    if hs_m == 0.0:
        return u_hull_0
    return u_hull_0 + k_wave * math.pow(math.pi * hs_m / tp_s, 0.8)


@dataclass(frozen=True, slots=True)
class CascadeSolution:
    """Quasi-steady ``N``-stage MED cascade solution at a single Stage-1 state (base SI)."""

    status: SolverStatusCode
    m_dot_feed_kg_s: float
    m_dot_distillate_stages_kg_s: tuple[float, ...]
    m_dot_distillate_total_kg_s: float
    m_dot_brine_stages_kg_s: tuple[float, ...]
    t_k_stages: tuple[float, ...]
    t_v_stages: tuple[float, ...]
    bpe_stages_k: tuple[float, ...]
    s_stages_kg_kg: tuple[float, ...]
    q_wall_stages_w: tuple[float, ...]
    q_hull_w: float
    scaling_stages: tuple[StageScalingResult, ...]


def _dormant_solution(
    *,
    n_stages: int,
    t_k_1: float,
    s_1: float,
    t_sea_k: float,
    s_sea: float,
) -> CascadeSolution:
    """Construct a zero-flow ``DORMANT_OR_BPE_CHOKED`` cascade result."""
    bpe_1 = bpe_sw(t_k_1, s_1)
    bpe_sea = bpe_sw(t_sea_k, s_sea)

    t_k_stages = (t_k_1,) + (t_sea_k,) * (n_stages - 1)
    s_stages = (s_1,) + (s_sea,) * (n_stages - 1)
    bpe_stages = (bpe_1,) + (bpe_sea,) * (n_stages - 1)
    t_v_stages = tuple(t_k_stages[i] - bpe_stages[i] for i in range(n_stages))
    zeros = (0.0,) * n_stages
    scaling_stages = tuple(
        evaluate_stage_scaling(
            t_k_stages[i], s_stages[i], is_volumetric_stage1=(i == 0)
        )
        for i in range(n_stages)
    )
    return CascadeSolution(
        status=SolverStatusCode.DORMANT_OR_BPE_CHOKED,
        m_dot_feed_kg_s=0.0,
        m_dot_distillate_stages_kg_s=zeros,
        m_dot_distillate_total_kg_s=0.0,
        m_dot_brine_stages_kg_s=zeros,
        t_k_stages=t_k_stages,
        t_v_stages=t_v_stages,
        bpe_stages_k=bpe_stages,
        s_stages_kg_kg=s_stages,
        q_wall_stages_w=zeros,
        q_hull_w=0.0,
        scaling_stages=scaling_stages,
    )


def _infeasible_solution(
    *,
    n_stages: int,
    t_k_1: float,
    s_1: float,
    t_sea_k: float,
    s_sea: float,
) -> CascadeSolution:
    """Construct a zero-flow ``INFEASIBLE_OR_NONCONVERGED (-1)`` cascade result."""
    t_k_safe = min(max(t_k_1, T_BRINE_MIN_K), T_BRINE_MAX_K) if math.isfinite(t_k_1) else t_sea_k
    s_1_safe = (
        min(max(s_1, S_BRINE_MIN_KG_KG), S_BRINE_MAX_KG_KG) if math.isfinite(s_1) else s_sea
    )
    t_sea_safe = (
        min(max(t_sea_k, T_BRINE_MIN_K), T_BRINE_MAX_K) if math.isfinite(t_sea_k) else 293.15
    )
    s_sea_safe = (
        min(max(s_sea, S_BRINE_MIN_KG_KG), S_BRINE_MAX_KG_KG) if math.isfinite(s_sea) else 0.035
    )
    base = _dormant_solution(
        n_stages=n_stages,
        t_k_1=t_k_safe,
        s_1=s_1_safe,
        t_sea_k=t_sea_safe,
        s_sea=s_sea_safe,
    )
    return CascadeSolution(
        status=SolverStatusCode.INFEASIBLE_OR_NONCONVERGED,
        m_dot_feed_kg_s=0.0,
        m_dot_distillate_stages_kg_s=base.m_dot_distillate_stages_kg_s,
        m_dot_distillate_total_kg_s=0.0,
        m_dot_brine_stages_kg_s=base.m_dot_brine_stages_kg_s,
        t_k_stages=base.t_k_stages,
        t_v_stages=base.t_v_stages,
        bpe_stages_k=base.bpe_stages_k,
        s_stages_kg_kg=base.s_stages_kg_kg,
        q_wall_stages_w=base.q_wall_stages_w,
        q_hull_w=0.0,
        scaling_stages=base.scaling_stages,
    )


def _domain_valid_stage(
    t_k: float,
    s: float,
    *,
    allow_trial_extrapolation: bool = False,
) -> bool:
    if not (math.isfinite(t_k) and math.isfinite(s)):
        return False
    if allow_trial_extrapolation:
        return (
            _T_TRIAL_MIN_K <= t_k <= _T_TRIAL_MAX_K
            and _S_TRIAL_MIN_KG_KG <= s <= _S_TRIAL_MAX_KG_KG
        )
    return (
        T_BRINE_MIN_K <= t_k <= T_BRINE_MAX_K
        and S_BRINE_MIN_KG_KG <= s <= S_BRINE_MAX_KG_KG
    )


def _compute_normalized_profile(
    t_k: list[float],
    s: list[float],
    recovery_ratio: float,
) -> tuple[list[float], list[float], list[float], list[float], list[float]] | None:
    """Solve feed-normalized vapor/brine fractions ``(x, y, bpe, t_v, latent)``.

    Given trial stage temperatures ``t_k`` and salinities ``s``, solves the exact
    linear inter-stage enthalpy balances ``x_i = a_i * x_1 + b_i`` subject to
    ``sum(x_i) = recovery_ratio``.
    """
    n = len(t_k)
    bpe = [0.0] * n
    t_v = [0.0] * n
    h_liq = [0.0] * n
    h_vap = [0.0] * n
    latent = [0.0] * n

    for i in range(n):
        ti = t_k[i]
        si = s[i]
        bi = bpe_sw(ti, si)
        tvi = ti - bi
        hli = h_sw(ti, si)
        lati = h_fg_w(tvi) + CP_VAPOR_J_PER_KG_K * bi
        hvi = h_f_w(tvi) + lati
        bpe[i] = bi
        t_v[i] = tvi
        h_liq[i] = hli
        latent[i] = lati
        h_vap[i] = hvi

    a = [0.0] * n
    b = [0.0] * n
    a[0] = 1.0
    b[0] = 0.0
    cum_a = 1.0
    cum_b = 0.0

    for i in range(1, n):
        denom = h_vap[i] - h_liq[i]
        if denom <= 0.0 or not math.isfinite(denom):
            return None
        dh = h_liq[i - 1] - h_liq[i]
        lat_prev = latent[i - 1]
        a_i = (lat_prev * a[i - 1] - dh * cum_a) / denom
        b_i = (lat_prev * b[i - 1] + dh * (1.0 - cum_b)) / denom
        a[i] = a_i
        b[i] = b_i
        cum_a += a_i
        cum_b += b_i

    if abs(cum_a) < 1.0e-15 or not math.isfinite(cum_a):
        return None

    x_0 = (recovery_ratio - cum_b) / cum_a
    x = [0.0] * n
    y = [0.0] * n
    cum_x = 0.0
    for i in range(n):
        xi = a[i] * x_0 + b[i]
        cum_x += xi
        x[i] = xi
        y[i] = 1.0 - cum_x

    return x, y, bpe, t_v, latent


def solve_med_cascade(
    *,
    t_k_1: float,
    s_1: float,
    n_stages: int,
    u_wall_w_m2_k: float,
    a_wall_m2: float,
    u_hull_w_m2_k: float,
    a_hull_m2: float,
    t_sea_k: float,
    s_sea: float,
    recovery_ratio: float,
    compute_scaling: bool = True,
    warm_start: tuple[list[float], list[float]] | None = None,
    allow_trial_extrapolation: bool = False,
) -> CascadeSolution:
    """Solve the quasi-steady ``N``-stage forward-feed MED cascade (base SI).

    Returns explicit ``SolverStatusCode``:
    - ``0`` (``OK``): strictly monotonic positive-flux solution inside domain.
    - ``1`` (``DORMANT_OR_BPE_CHOKED``): ``T_{v,1} <= T_sea`` or cumulative
      ``sum(BPE_i)`` chokes the thermal span (returns zero flows).
    - ``-1`` (``INFEASIBLE_OR_NONCONVERGED``): out-of-domain temperature/salinity
      or non-convergence on an otherwise feasible thermal span.
    """
    if not (1 <= n_stages <= MAX_STAGES):
        raise ValueError(f"n_stages must be in 1..{MAX_STAGES}, got {n_stages}")

    # 1. Out-of-domain guard first
    if not (
        _domain_valid_stage(t_k_1, s_1, allow_trial_extrapolation=allow_trial_extrapolation)
        and _domain_valid_stage(t_sea_k, s_sea)
        and math.isfinite(u_wall_w_m2_k)
        and u_wall_w_m2_k > 0.0
        and math.isfinite(a_wall_m2)
        and a_wall_m2 > 0.0
        and math.isfinite(u_hull_w_m2_k)
        and u_hull_w_m2_k > 0.0
        and math.isfinite(a_hull_m2)
        and a_hull_m2 > 0.0
        and math.isfinite(recovery_ratio)
        and 0.0 < recovery_ratio < 1.0
    ):
        return _infeasible_solution(
            n_stages=n_stages, t_k_1=t_k_1, s_1=s_1, t_sea_k=t_sea_k, s_sea=s_sea
        )

    s_1_eval = max(0.0, s_1) if allow_trial_extrapolation else s_1

    # 2. Sub-threshold Stage-1 vapor check (T_{v,1} <= T_sea)
    bpe_1 = bpe_sw(t_k_1, s_1_eval)
    t_v_1 = t_k_1 - bpe_1
    if t_v_1 <= t_sea_k:
        return _dormant_solution(
            n_stages=n_stages, t_k_1=t_k_1, s_1=s_1_eval, t_sea_k=t_sea_k, s_sea=s_sea
        )

    ua_wall = u_wall_w_m2_k * a_wall_m2
    ua_hull = u_hull_w_m2_k * a_hull_m2

    # 3. Exact N = 1 analytical path
    if n_stages == 1:
        latent_1 = h_fg_w(t_v_1) + CP_VAPOR_J_PER_KG_K * bpe_1
        q_hull = ua_hull * (t_v_1 - t_sea_k)
        m_dot_d1 = q_hull / latent_1
        m_dot_f = m_dot_d1 / recovery_ratio
        m_dot_b1 = m_dot_f - m_dot_d1
        scaling_1 = (
            (evaluate_stage_scaling(t_k_1, s_1_eval, is_volumetric_stage1=True),)
            if compute_scaling
            else ()
        )
        return CascadeSolution(
            status=SolverStatusCode.OK,
            m_dot_feed_kg_s=m_dot_f,
            m_dot_distillate_stages_kg_s=(m_dot_d1,),
            m_dot_distillate_total_kg_s=m_dot_d1,
            m_dot_brine_stages_kg_s=(m_dot_b1,),
            t_k_stages=(t_k_1,),
            t_v_stages=(t_v_1,),
            bpe_stages_k=(bpe_1,),
            s_stages_kg_kg=(s_1_eval,),
            q_wall_stages_w=(0.0,),
            q_hull_w=q_hull,
            scaling_stages=scaling_1,
        )

    # 4. Smooth feed-normalized affine fixed-point marching solver for N >= 2
    dt_total = t_k_1 - t_sea_k
    if warm_start is not None and len(warm_start[0]) == n_stages and len(warm_start[1]) == n_stages:
        t_k = list(warm_start[0])
        s = list(warm_start[1])
        t_k[0] = t_k_1
        s[0] = s_1_eval
    else:
        t_k = [
            t_k_1 - dt_total * (float(i) / float(n_stages))
            for i in range(n_stages)
        ]
        # Initial salinity profile assuming equal vapor split x_i = R_w / N
        x_init = recovery_ratio / float(n_stages)
        y_1_init = 1.0 - x_init
        s = [s_1_eval * (y_1_init / (1.0 - float(i + 1) * x_init)) for i in range(n_stages)]
        s[0] = s_1_eval

    converged = False
    choked = False
    m_dot_f = 0.0
    x_cur: list[float] = []
    y_cur: list[float] = []
    bpe_cur: list[float] = []
    t_v_cur: list[float] = []
    latent_cur: list[float] = []

    inv_ua_wall = 1.0 / ua_wall
    inv_ua_hull = 1.0 / ua_hull
    t_eval = [0.0] * n_stages
    s_eval = [0.0] * n_stages
    r_terms = [0.0] * n_stages
    t_new = [0.0] * n_stages
    s_new = [0.0] * n_stages

    max_iter = 120
    for iteration in range(max_iter):
        for i in range(n_stages):
            ti = t_k[i]
            if ti < t_sea_k:
                ti = t_sea_k
            elif ti > t_k_1:
                ti = t_k_1
            t_eval[i] = ti

            si = s[i]
            if si < 0.0:
                si = 0.0
            elif si > 0.20:
                si = 0.20
            s_eval[i] = si

        prof = _compute_normalized_profile(t_eval, s_eval, recovery_ratio)
        if prof is None:
            return _infeasible_solution(
                n_stages=n_stages, t_k_1=t_k_1, s_1=s_1, t_sea_k=t_sea_k, s_sea=s_sea
            )
        x_cur, y_cur, bpe_cur, t_v_cur, latent_cur = prof

        sum_bpe = 0.0
        sum_r = 0.0
        bad_y = False
        bad_x = False
        for i in range(n_stages):
            yi = y_cur[i]
            xi = x_cur[i]
            if yi <= 0.0:
                bad_y = True
            if xi <= 0.0:
                bad_x = True
            sum_bpe += bpe_cur[i]
            ri = xi * latent_cur[i] * (inv_ua_wall if i < n_stages - 1 else inv_ua_hull)
            r_terms[i] = ri
            sum_r += ri

        if bad_y:
            return _infeasible_solution(
                n_stages=n_stages, t_k_1=t_k_1, s_1=s_1, t_sea_k=t_sea_k, s_sea=s_sea
            )

        dt_avail = dt_total - sum_bpe
        t_new[0] = t_k_1
        s_new[0] = s_1_eval
        y0 = y_cur[0]

        if dt_avail <= 0.0:
            # Test zero-flow limiting profile to confirm genuine BPE choking.
            max_dt_err = 0.0
            max_ds_err = 0.0
            for i in range(1, n_stages):
                ti_next = t_new[i - 1] - bpe_cur[i - 1]
                if ti_next < t_sea_k:
                    ti_next = t_sea_k
                si_next = s_1_eval * (y0 / y_cur[i])
                t_new[i] = ti_next
                s_new[i] = si_next
                dti = abs(ti_next - t_k[i])
                dsi = abs(si_next - s[i])
                if dti > max_dt_err:
                    max_dt_err = dti
                if dsi > max_ds_err:
                    max_ds_err = dsi
            t_k[:] = t_new
            s[:] = s_new
            m_dot_f = 0.0
            if max_dt_err < 1.0e-11 and max_ds_err < 1.0e-12:
                choked = True
                converged = True
                break
            continue

        if sum_r <= 0.0 or bad_x:
            return _infeasible_solution(
                n_stages=n_stages, t_k_1=t_k_1, s_1=s_1, t_sea_k=t_sea_k, s_sea=s_sea
            )

        m_dot_f = dt_avail / sum_r
        relax = 1.0 if iteration < 40 else 0.5
        max_dt_err = 0.0
        max_ds_err = 0.0
        for i in range(1, n_stages):
            ti_next = t_new[i - 1] - bpe_cur[i - 1] - m_dot_f * r_terms[i - 1]
            si_next = s_1_eval * (y0 / y_cur[i])
            t_new[i] = ti_next
            s_new[i] = si_next
            dti = abs(ti_next - t_k[i])
            dsi = abs(si_next - s[i])
            if dti > max_dt_err:
                max_dt_err = dti
            if dsi > max_ds_err:
                max_ds_err = dsi
            if relax == 1.0:
                t_k[i] = ti_next
                s[i] = si_next
            else:
                t_k[i] = t_k[i] + relax * (ti_next - t_k[i])
                s[i] = s[i] + relax * (si_next - s[i])

        if max_dt_err < 1.0e-11 and max_ds_err < 1.0e-12:
            converged = True
            choked = False
            break

    if not converged:
        return _infeasible_solution(
            n_stages=n_stages, t_k_1=t_k_1, s_1=s_1, t_sea_k=t_sea_k, s_sea=s_sea
        )

    if choked or m_dot_f <= 0.0:
        return _dormant_solution(
            n_stages=n_stages, t_k_1=t_k_1, s_1=s_1, t_sea_k=t_sea_k, s_sea=s_sea
        )

    # Final exact recomputation at converged (t_k, s)
    prof_final = _compute_normalized_profile(t_k, s, recovery_ratio)
    if prof_final is None:
        return _infeasible_solution(
            n_stages=n_stages, t_k_1=t_k_1, s_1=s_1, t_sea_k=t_sea_k, s_sea=s_sea
        )
    x_cur, y_cur, bpe_cur, t_v_cur, latent_cur = prof_final

    # Strict domain & positivity checks on converged active state
    for i in range(n_stages):
        if not _domain_valid_stage(
            t_k[i], s[i], allow_trial_extrapolation=allow_trial_extrapolation
        ):
            return _infeasible_solution(
                n_stages=n_stages, t_k_1=t_k_1, s_1=s_1, t_sea_k=t_sea_k, s_sea=s_sea
            )
        if x_cur[i] <= 0.0 or y_cur[i] <= 0.0:
            return _infeasible_solution(
                n_stages=n_stages, t_k_1=t_k_1, s_1=s_1, t_sea_k=t_sea_k, s_sea=s_sea
            )

    # Strict monotonicity check: T_{v,i-1} > T_{K,i} and T_{v,N} > T_sea
    for i in range(1, n_stages):
        if t_v_cur[i - 1] <= t_k[i]:
            return _dormant_solution(
                n_stages=n_stages, t_k_1=t_k_1, s_1=s_1, t_sea_k=t_sea_k, s_sea=s_sea
            )
    if t_v_cur[n_stages - 1] <= t_sea_k:
        return _dormant_solution(
            n_stages=n_stages, t_k_1=t_k_1, s_1=s_1, t_sea_k=t_sea_k, s_sea=s_sea
        )

    m_dot_d = tuple(m_dot_f * xi for xi in x_cur)
    m_dot_b = tuple(m_dot_f * yi for yi in y_cur)
    m_dot_d_total = sum(m_dot_d)

    q_wall_list = [0.0] + [m_dot_d[i - 1] * latent_cur[i - 1] for i in range(1, n_stages)]
    q_hull = m_dot_d[n_stages - 1] * latent_cur[n_stages - 1]

    scaling_stages = (
        tuple(
            evaluate_stage_scaling(t_k[i], s[i], is_volumetric_stage1=(i == 0))
            for i in range(n_stages)
        )
        if compute_scaling
        else ()
    )

    return CascadeSolution(
        status=SolverStatusCode.OK,
        m_dot_feed_kg_s=m_dot_f,
        m_dot_distillate_stages_kg_s=m_dot_d,
        m_dot_distillate_total_kg_s=m_dot_d_total,
        m_dot_brine_stages_kg_s=m_dot_b,
        t_k_stages=tuple(t_k),
        t_v_stages=tuple(t_v_cur),
        bpe_stages_k=tuple(bpe_cur),
        s_stages_kg_kg=tuple(s),
        q_wall_stages_w=tuple(q_wall_list),
        q_hull_w=q_hull,
        scaling_stages=scaling_stages,
    )


@dataclass(frozen=True, slots=True)
class PrescribedStage1SteadyResult:
    """Steady-state Stage-1 control-volume balance at prescribed ``T_K_1`` (``TV-LIM-3A``)."""

    m_dot_d1_kg_s: float
    m_dot_feed_kg_s: float
    m_dot_b1_kg_s: float
    s_1_kg_kg: float
    t_v_1_k: float
    q_hull_w: float
    ua_hull_required_w_k: float
    energy_balance_residual: float


def solve_prescribed_stage1_steady(
    q_net_w: float,
    t_k_1: float,
    t_feed_k: float,
    s_feed: float,
    recovery_ratio: float,
) -> PrescribedStage1SteadyResult:
    """Solve steady-state Stage-1 mass/salt/enthalpy balance at prescribed ``T_K_1``.

    Used by ``TV-LIM-3A`` (``PHYSICS_SPEC.md`` §5.3) to verify the unpreheated
    single-stage latent ceiling and required hull conductance to a sea at
    ``t_feed_k``.
    """
    if q_net_w <= 0.0:
        raise ValueError(f"q_net_w must be > 0, got {q_net_w}")
    if not (0.0 < recovery_ratio < 1.0):
        raise ValueError(f"recovery_ratio must be in (0, 1), got {recovery_ratio}")

    s_1 = s_feed / (1.0 - recovery_ratio)
    bpe_1 = bpe_sw(t_k_1, s_1)
    t_v_1 = t_k_1 - bpe_1
    h_feed = h_sw(t_feed_k, s_feed)
    h_brine = h_sw(t_k_1, s_1)
    h_v1 = h_vapor(t_k_1, t_v_1)

    denom = (
        h_v1
        + ((1.0 - recovery_ratio) / recovery_ratio) * h_brine
        - (1.0 / recovery_ratio) * h_feed
    )
    m_dot_d1 = q_net_w / denom
    m_dot_f = m_dot_d1 / recovery_ratio
    m_dot_b1 = m_dot_f - m_dot_d1

    latent_1 = h_v1 - h_f_w(t_v_1)
    q_hull = m_dot_d1 * latent_1
    if t_v_1 <= t_feed_k:
        raise ValueError(f"t_v_1={t_v_1} must exceed t_feed_k={t_feed_k}")
    ua_hull_req = q_hull / (t_v_1 - t_feed_k)

    # Exact control-volume energy residual
    residual = (
        abs(q_net_w + m_dot_f * h_feed - m_dot_d1 * h_v1 - m_dot_b1 * h_brine) / q_net_w
    )
    return PrescribedStage1SteadyResult(
        m_dot_d1_kg_s=m_dot_d1,
        m_dot_feed_kg_s=m_dot_f,
        m_dot_b1_kg_s=m_dot_b1,
        s_1_kg_kg=s_1,
        t_v_1_k=t_v_1,
        q_hull_w=q_hull,
        ua_hull_required_w_k=ua_hull_req,
        energy_balance_residual=residual,
    )


__all__ = [
    "T_BRINE_MIN_K",
    "T_BRINE_MAX_K",
    "S_BRINE_MIN_KG_KG",
    "S_BRINE_MAX_KG_KG",
    "effective_hull_u_w_m2_k",
    "CascadeSolution",
    "solve_med_cascade",
    "PrescribedStage1SteadyResult",
    "solve_prescribed_stage1_steady",
]
