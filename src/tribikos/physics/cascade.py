"""Module C — N-stage forward-feed opaque MED cascade & submerged hull condenser.

Implements ``PHYSICS_SPEC.md`` §4.3 strictly in base SI units:
- Wave-assisted submerged hull conductance ``U_hull(Hs, Tp)``.
- Out-of-domain guard (``T_K in [278.15, 408.15] K``, ``s in [0.0, 0.120] kg/kg``)
  returning ``SolverStatusCode.INFEASIBLE_OR_NONCONVERGED (-1)``.
- Exact ``N = 1`` analytical hull boundary, conductance-weighted fast affine
  fixed-point solver, and a pure-scalar globally convergent 1-D bracketed
  forward-marching shooting fallback for ``N in 2..12`` (portable 1-to-1 to
  Mojo 1.3+ in Milestone 2.5 with zero ``scipy`` dependency).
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

# Upper salinity cap for safe polynomial evaluation during intermediate shooting searches
_S_SHOOT_POLY_MAX: float = 0.25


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
    compute_scaling: bool = True,
) -> CascadeSolution:
    """Construct a zero-flow ``DORMANT_OR_BPE_CHOKED`` cascade result."""
    bpe_1 = bpe_sw(t_k_1, s_1)
    bpe_sea = bpe_sw(t_sea_k, s_sea)

    t_k_stages = (t_k_1,) + (t_sea_k,) * (n_stages - 1)
    s_stages = (s_1,) + (s_sea,) * (n_stages - 1)
    bpe_stages = (bpe_1,) + (bpe_sea,) * (n_stages - 1)
    t_v_stages = tuple(t_k_stages[i] - bpe_stages[i] for i in range(n_stages))
    zeros = (0.0,) * n_stages
    scaling_stages = (
        tuple(
            evaluate_stage_scaling(
                t_k_stages[i], s_stages[i], is_volumetric_stage1=(i == 0)
            )
            for i in range(n_stages)
        )
        if compute_scaling
        else ()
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
    compute_scaling: bool = True,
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
        compute_scaling=compute_scaling,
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


# ---------------------------------------------------------------------------
# Pure-Scalar Globally Convergent 1-D Bracketed Forward-Marching Fallback
# ---------------------------------------------------------------------------
def _solve_stage_i_vapor_fraction(
    t_k_i: float,
    y_prev: float,
    salt_flux: float,
    e_in: float,
    s_prev: float,
) -> tuple[float, float, float, float, float] | None:
    """Solve Stage ``i`` enthalpy balance for ``x_i in (0, y_prev)`` via guarded Newton.

    Returns ``(x_i, y_i, s_i, bpe_i, latent_i)`` or ``None`` if no valid root exists.
    """
    if y_prev <= 1.0e-12:
        return None
    # Upper physical bound on x_i keeping s_i <= _S_SHOOT_POLY_MAX
    y_min = max(1.0e-9, salt_flux / _S_SHOOT_POLY_MAX if salt_flux > 0.0 else 1.0e-9)
    x_hi = y_prev - y_min
    if x_hi <= 0.0:
        return None

    def stage_res(x_i: float) -> tuple[float, float, float, float, float, float]:
        y_i = y_prev - x_i
        s_i = salt_flux / y_i
        bpe_i = bpe_sw(t_k_i, s_i)
        t_v_i = t_k_i - bpe_i
        h_l_i = h_sw(t_k_i, s_i)
        lat_i = h_fg_w(t_v_i) + CP_VAPOR_J_PER_KG_K * bpe_i
        h_v_i = h_f_w(t_v_i) + lat_i
        f_val = x_i * h_v_i + y_i * h_l_i - e_in
        df_dx = h_v_i - h_l_i
        return f_val, df_dx, y_i, s_i, bpe_i, lat_i

    f_lo, df_lo, _, _, _, _ = stage_res(0.0)
    if f_lo >= 0.0:
        # Even x_i = 0 over-predicts enthalpy (e.g. T_k_i > T_k_prev)
        return None

    # Tight linear initial estimate using s_prev properties
    x_cur = -f_lo / max(df_lo, 1.0)
    if x_cur <= 0.0:
        x_cur = 0.5 * x_hi
    elif x_cur >= x_hi:
        x_cur = 0.9 * x_hi

    lo = 0.0
    hi = x_hi
    f_hi, _, _, _, _, _ = stage_res(hi)
    if f_hi < 0.0:
        return None

    for _ in range(30):
        f_val, df_dx, y_i, s_i, bpe_i, lat_i = stage_res(x_cur)
        if abs(f_val) <= 1.0e-12 * max(abs(e_in), 1.0e5):
            return x_cur, y_i, s_i, bpe_i, lat_i
        if f_val < 0.0:
            lo = x_cur
        else:
            hi = x_cur
        if hi - lo <= 1.0e-14 * max(1.0, hi):
            return x_cur, y_i, s_i, bpe_i, lat_i

        # Guarded Newton step falling back to bisection if outside (lo, hi)
        if df_dx > 1.0:
            x_cand = x_cur - f_val / df_dx
            if lo < x_cand < hi:
                x_cur = x_cand
                continue
        x_cur = 0.5 * (lo + hi)

    f_val, _, y_i, s_i, bpe_i, lat_i = stage_res(x_cur)
    if abs(f_val) <= 1.0e-8 * max(abs(e_in), 1.0e5):
        return x_cur, y_i, s_i, bpe_i, lat_i
    return None


def _forward_march(
    *,
    m_dot_f: float,
    x_1: float,
    n_stages: int,
    t_k_1: float,
    s_1: float,
    ua_wall: float,
    t_floor_k: float,
) -> tuple[
    bool,
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]:
    """March forward from Stage 1 to Stage ``N`` at trial ``(m_dot_f, x_1)``.

    Returns ``(ok, x, y, t_k, s, bpe, t_v, latent)``. ``ok`` is ``False`` when
    a stage temperature drops below ``t_floor_k`` or the stage balance cannot
    stay inside ``y_i > 0``.
    """
    x = [0.0] * n_stages
    y = [0.0] * n_stages
    t_k = [0.0] * n_stages
    s = [0.0] * n_stages
    bpe = [0.0] * n_stages
    t_v = [0.0] * n_stages
    latent = [0.0] * n_stages

    bpe_1 = bpe_sw(t_k_1, s_1)
    t_v_1 = t_k_1 - bpe_1
    lat_1 = h_fg_w(t_v_1) + CP_VAPOR_J_PER_KG_K * bpe_1
    h_prev = h_sw(t_k_1, s_1)

    x[0] = x_1
    y[0] = 1.0 - x_1
    t_k[0] = t_k_1
    s[0] = s_1
    bpe[0] = bpe_1
    t_v[0] = t_v_1
    latent[0] = lat_1

    salt_flux = y[0] * s_1
    inv_ua_wall = 1.0 / ua_wall

    for i in range(1, n_stages):
        t_k_i = t_v[i - 1] - m_dot_f * x[i - 1] * latent[i - 1] * inv_ua_wall
        if not math.isfinite(t_k_i) or t_k_i <= t_floor_k:
            return False, x, y, t_k, s, bpe, t_v, latent

        e_in = y[i - 1] * h_prev + x[i - 1] * latent[i - 1]
        solved = _solve_stage_i_vapor_fraction(t_k_i, y[i - 1], salt_flux, e_in, s[i - 1])
        if solved is None:
            return False, x, y, t_k, s, bpe, t_v, latent

        x_i, y_i, s_i, bpe_i, lat_i = solved
        t_v_i = t_k_i - bpe_i
        x[i] = x_i
        y[i] = y_i
        t_k[i] = t_k_i
        s[i] = s_i
        bpe[i] = bpe_i
        t_v[i] = t_v_i
        latent[i] = lat_i
        h_prev = h_sw(t_k_i, s_i)

    return True, x, y, t_k, s, bpe, t_v, latent


def _solve_inner_x1_for_feed(
    *,
    m_dot_f: float,
    n_stages: int,
    t_k_1: float,
    s_1: float,
    ua_wall: float,
    t_sea_k: float,
    recovery_ratio: float,
) -> tuple[
    int,
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]:
    """Solve inner monotone root ``sum(x_i(x_1; m_dot_f)) == recovery_ratio`` for ``x_1``.

    Returns ``(code, x, y, t_k, s, bpe, t_v, latent)`` where:
    - ``code == 0``: unique root ``x_1 in (0, recovery_ratio)`` found.
    - ``code == 1``: ``m_dot_f`` is too large (temperature drop hit floor or flashing >= R_w).
    - ``code == -1``: infeasible even at ``m_dot_f == 0``.
    """
    t_floor = min(t_sea_k - 15.0, 260.0)
    empty: list[float] = []

    # Check lower endpoint x_1 -> 0+
    x_lo = 1.0e-12
    ok_lo, x_a, y_a, t_a, s_a, b_a, tv_a, lat_a = _forward_march(
        m_dot_f=m_dot_f,
        x_1=x_lo,
        n_stages=n_stages,
        t_k_1=t_k_1,
        s_1=s_1,
        ua_wall=ua_wall,
        t_floor_k=t_floor,
    )
    if not ok_lo:
        return (1 if m_dot_f > 0.0 else -1), empty, empty, empty, empty, empty, empty, empty

    g_lo = sum(x_a) - recovery_ratio
    if g_lo >= 0.0:
        # Pure flashing already meets/exceeds R_w at x_1 -> 0+
        return (1 if m_dot_f > 0.0 else -1), empty, empty, empty, empty, empty, empty, empty

    # Find valid upper bracket x_hi <= recovery_ratio where sum(x) >= recovery_ratio
    x_hi = recovery_ratio
    ok_hi, x_b, y_b, t_b, s_b, b_b, tv_b, lat_b = _forward_march(
        m_dot_f=m_dot_f,
        x_1=x_hi,
        n_stages=n_stages,
        t_k_1=t_k_1,
        s_1=s_1,
        ua_wall=ua_wall,
        t_floor_k=t_floor,
    )
    # If x_hi = R_w drops T_k below floor because m_dot_f * R_w is huge, shrink x_hi
    if not ok_hi:
        lo_s = x_lo
        hi_s = x_hi
        found_hi = False
        for _ in range(50):
            mid = 0.5 * (lo_s + hi_s)
            ok_m, xm, ym, tm, sm, bm, tvm, latm = _forward_march(
                m_dot_f=m_dot_f,
                x_1=mid,
                n_stages=n_stages,
                t_k_1=t_k_1,
                s_1=s_1,
                ua_wall=ua_wall,
                t_floor_k=t_floor,
            )
            if not ok_m:
                hi_s = mid
            elif sum(xm) - recovery_ratio >= 0.0:
                x_hi = mid
                x_b, y_b, t_b, s_b, b_b, tv_b, lat_b = xm, ym, tm, sm, bm, tvm, latm
                found_hi = True
                break
            else:
                x_lo = mid
                g_lo = sum(xm) - recovery_ratio
                lo_s = mid
        if not found_hi:
            # Temperature collapsed before sum(x) could reach R_w -> m_dot_f too large
            return 1, empty, empty, empty, empty, empty, empty, empty

    g_hi = sum(x_b) - recovery_ratio
    if g_hi < 0.0:
        return 1, empty, empty, empty, empty, empty, empty, empty

    # At m_dot_f == 0, if both bracket endpoints already have T_{v,N} <= T_sea,
    # the zero-flow cascade is provably BPE-choked without running Illinois iterations.
    if m_dot_f == 0.0 and tv_a[n_stages - 1] <= t_sea_k and tv_b[n_stages - 1] <= t_sea_k:
        return 0, x_b, y_b, t_b, s_b, b_b, tv_b, lat_b

    # Illinois / safeguarded secant-bisection on [x_lo, x_hi]
    fa = g_lo
    fb = g_hi
    a = x_lo
    b = x_hi
    x_best, y_best, t_best, s_best, b_best, tv_best, lat_best = (
        x_b,
        y_b,
        t_b,
        s_b,
        b_b,
        tv_b,
        lat_b,
    )

    for it in range(80):
        if abs(fb - fa) > 1.0e-15 and it % 4 != 3:
            c = b - fb * (b - a) / (fb - fa)
            if not (a + 1.0e-6 * (b - a) < c < b - 1.0e-6 * (b - a)):
                c = 0.5 * (a + b)
        else:
            c = 0.5 * (a + b)

        ok_c, xc, yc, tc, sc, bc, tvc, latc = _forward_march(
            m_dot_f=m_dot_f,
            x_1=c,
            n_stages=n_stages,
            t_k_1=t_k_1,
            s_1=s_1,
            ua_wall=ua_wall,
            t_floor_k=t_floor,
        )
        if not ok_c:
            b = c
            continue

        fc = sum(xc) - recovery_ratio
        x_best, y_best, t_best, s_best, b_best, tv_best, lat_best = (
            xc,
            yc,
            tc,
            sc,
            bc,
            tvc,
            latc,
        )
        if abs(fc) <= 1.0e-13 or (b - a) <= 1.0e-14 * max(1.0, b):
            return 0, x_best, y_best, t_best, s_best, b_best, tv_best, lat_best

        if fc < 0.0:
            a = c
            fa = fc
            fb *= 0.5
        else:
            b = c
            fb = fc
            fa *= 0.5

    return 0, x_best, y_best, t_best, s_best, b_best, tv_best, lat_best


def _solve_cascade_bracketed_shooting(
    *,
    t_k_1: float,
    s_1: float,
    n_stages: int,
    ua_wall: float,
    ua_hull: float,
    t_sea_k: float,
    recovery_ratio: float,
) -> tuple[
    int,
    float,
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]:
    """Globally convergent pure-scalar 1-D bracketed shooting solver for ``N >= 2``.

    Returns ``(code, m_dot_f, x, y, t_k, s, bpe, t_v, latent)`` where:
    - ``code == 0``: converged positive-flux root ``m_dot_f > 0``.
    - ``code == 1``: provably BPE-choked (``T_{v,N}(0+) <= T_sea``).
    - ``code == -1``: infeasible / failed to bracket.
    """
    empty: list[float] = []
    inv_ua_hull = 1.0 / ua_hull

    # 1. Exact thermodynamic choking test at m_dot_f = 0+
    c0, x0, y0, t0, s0, b0, tv0, lat0 = _solve_inner_x1_for_feed(
        m_dot_f=0.0,
        n_stages=n_stages,
        t_k_1=t_k_1,
        s_1=s_1,
        ua_wall=ua_wall,
        t_sea_k=t_sea_k,
        recovery_ratio=recovery_ratio,
    )
    if c0 != 0:
        return -1, 0.0, empty, empty, empty, empty, empty, empty, empty

    h0 = tv0[n_stages - 1] - t_sea_k
    if h0 <= 0.0 or any(ti <= t_sea_k for ti in t0):
        return 1, 0.0, empty, empty, empty, empty, empty, empty, empty

    # 2. Bracket outer monotone hull residual H(m_dot_f) = (T_{v,N} - T_sea) - Q_hull / UA_hull
    dt_total = t_k_1 - t_sea_k
    r_th_total = (float(n_stages - 1) / ua_wall) + inv_ua_hull
    avg_x = recovery_ratio / float(n_stages)
    m_lo = 0.0
    h_lo = h0

    m_hi = max(1.0e-9, (h0 / (avg_x * 2.2e6 * r_th_total)) * 1.5)
    m_hi_cap = max(1.0, dt_total * max(ua_wall, ua_hull) / (1.0e5 * max(avg_x, 1.0e-4)))

    have_true_bracket = False
    hit_infeas_wall = False
    h_hi = 0.0
    for _ in range(40):
        ci, xi, yi, ti, si, bi, tvi, lati = _solve_inner_x1_for_feed(
            m_dot_f=m_hi,
            n_stages=n_stages,
            t_k_1=t_k_1,
            s_1=s_1,
            ua_wall=ua_wall,
            t_sea_k=t_sea_k,
            recovery_ratio=recovery_ratio,
        )
        if ci != 0:
            # m_hi exceeded the feasible flash / temperature envelope before H crossed zero
            hit_infeas_wall = True
            break
        h_val = (tvi[n_stages - 1] - t_sea_k) - m_hi * xi[n_stages - 1] * lati[
            n_stages - 1
        ] * inv_ua_hull
        if h_val <= 0.0:
            h_hi = h_val
            have_true_bracket = True
            break
        m_lo = m_hi
        h_lo = h_val
        m_hi *= 2.0
        if m_hi > m_hi_cap * 1.0e4:
            break

    # If the upper probe hit the downstream brine-flashing ceiling (ci != 0),
    # bisect to locate either a true sign-change bracket or the flash boundary m_f_flash_max.
    if hit_infeas_wall and not have_true_bracket:
        feas_lo = m_lo
        h_feas_lo = h_lo
        infeas_hi = m_hi
        feas_sol: tuple[
            list[float],
            list[float],
            list[float],
            list[float],
            list[float],
            list[float],
            list[float],
        ] | None = None
        for _ in range(60):
            mid = 0.5 * (feas_lo + infeas_hi)
            cm, xm, ym, tm, sm, bm, tvm, latm = _solve_inner_x1_for_feed(
                m_dot_f=mid,
                n_stages=n_stages,
                t_k_1=t_k_1,
                s_1=s_1,
                ua_wall=ua_wall,
                t_sea_k=t_sea_k,
                recovery_ratio=recovery_ratio,
            )
            if cm != 0:
                infeas_hi = mid
            else:
                h_mid = (tvm[n_stages - 1] - t_sea_k) - mid * xm[n_stages - 1] * latm[
                    n_stages - 1
                ] * inv_ua_hull
                if h_mid <= 0.0:
                    m_lo = feas_lo
                    h_lo = h_feas_lo
                    m_hi = mid
                    h_hi = h_mid
                    have_true_bracket = True
                    break
                feas_lo = mid
                h_feas_lo = h_mid
                feas_sol = (xm, ym, tm, sm, bm, tvm, latm)

            if infeas_hi - feas_lo <= 1.0e-12 * max(1.0e-12, infeas_hi):
                break

        if not have_true_bracket:
            # At m_f_flash_max, if H is still strictly positive, no positive-x_1 root exists
            if (
                feas_sol is not None
                and feas_lo > 0.0
                and abs(h_feas_lo) <= 1.0e-7 * max(1.0, dt_total)
            ):
                xm, ym, tm, sm, bm, tvm, latm = feas_sol
                return 0, feas_lo, xm, ym, tm, sm, bm, tvm, latm
            return -1, 0.0, empty, empty, empty, empty, empty, empty, empty

    if not have_true_bracket:
        return -1, 0.0, empty, empty, empty, empty, empty, empty, empty

    # 3. Safeguarded secant-bisection (Illinois) on true sign-change bracket [m_lo, m_hi]
    fa = h_lo
    fb = h_hi
    a = m_lo
    b = m_hi
    best_m = 0.0
    best_fc = math.inf
    best_sol: tuple[
        list[float],
        list[float],
        list[float],
        list[float],
        list[float],
        list[float],
        list[float],
    ] | None = None

    for it in range(90):
        if fb <= 0.0 and fa > 0.0 and abs(fb - fa) > 1.0e-15 and it % 4 != 3:
            c = b - fb * (b - a) / (fb - fa)
            if not (a + 1.0e-4 * (b - a) < c < b - 1.0e-4 * (b - a)):
                c = 0.5 * (a + b)
        else:
            c = 0.5 * (a + b)

        cc, xc, yc, tc, sc, bc, tvc, latc = _solve_inner_x1_for_feed(
            m_dot_f=c,
            n_stages=n_stages,
            t_k_1=t_k_1,
            s_1=s_1,
            ua_wall=ua_wall,
            t_sea_k=t_sea_k,
            recovery_ratio=recovery_ratio,
        )
        if cc != 0:
            # Never forge a fake negative fb; shrink upper bracket only
            b = c
            if (b - a) <= 1.0e-13 * max(1.0e-12, b):
                break
            continue

        fc = (tvc[n_stages - 1] - t_sea_k) - c * xc[n_stages - 1] * latc[
            n_stages - 1
        ] * inv_ua_hull
        if abs(fc) < abs(best_fc):
            best_m = c
            best_fc = fc
            best_sol = (xc, yc, tc, sc, bc, tvc, latc)

        if abs(fc) <= 1.0e-11:
            return 0, c, xc, yc, tc, sc, bc, tvc, latc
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

    if (
        best_sol is not None
        and best_m > 0.0
        and abs(best_fc) <= 1.0e-7 * max(1.0, dt_total)
    ):
        xc, yc, tc, sc, bc, tvc, latc = best_sol
        return 0, best_m, xc, yc, tc, sc, bc, tvc, latc
    return -1, 0.0, empty, empty, empty, empty, empty, empty, empty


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
            n_stages=n_stages,
            t_k_1=t_k_1,
            s_1=s_1,
            t_sea_k=t_sea_k,
            s_sea=s_sea,
            compute_scaling=compute_scaling,
        )

    s_1_eval = max(0.0, s_1) if allow_trial_extrapolation else s_1

    # 2. Sub-threshold Stage-1 vapor check (T_{v,1} <= T_sea) and exact O(1) BPE lower-bound check:
    # Since BPE(T, s) is strictly increasing in both T >= T_sea and s >= s_1,
    # sum_{i=1}^N BPE(T_i, s_i) >= N * BPE(T_sea, s_1) for any monotonic active cascade.
    bpe_1 = bpe_sw(t_k_1, s_1_eval)
    t_v_1 = t_k_1 - bpe_1
    if t_v_1 <= t_sea_k or (
        n_stages >= 2 and (t_k_1 - t_sea_k) <= float(n_stages) * bpe_sw(t_sea_k, s_1_eval)
    ):
        return _dormant_solution(
            n_stages=n_stages,
            t_k_1=t_k_1,
            s_1=s_1_eval,
            t_sea_k=t_sea_k,
            s_sea=s_sea,
            compute_scaling=compute_scaling,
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

    # 4. Conductance-weighted fast affine fixed-point path for N >= 2
    dt_total = t_k_1 - t_sea_k
    inv_ua_wall = 1.0 / ua_wall
    inv_ua_hull = 1.0 / ua_hull

    if warm_start is not None and len(warm_start[0]) == n_stages and len(warm_start[1]) == n_stages:
        t_k = list(warm_start[0])
        s = list(warm_start[1])
        t_k[0] = t_k_1
        s[0] = s_1_eval
    else:
        # Conductance-weighted cold-start temperature profile (resistance proportional to 1/UA)
        r_th_total = float(n_stages - 1) * inv_ua_wall + inv_ua_hull
        t_k = [
            t_k_1 - dt_total * ((float(i) * inv_ua_wall) / r_th_total)
            for i in range(n_stages)
        ]
        x_init = recovery_ratio / float(n_stages)
        y_1_init = 1.0 - x_init
        s = [s_1_eval * (y_1_init / (1.0 - float(i + 1) * x_init)) for i in range(n_stages)]
        s[0] = s_1_eval

    fp_ok = False
    fp_choked = False
    m_dot_f = 0.0
    x_cur: list[float] = []
    y_cur: list[float] = []
    bpe_cur: list[float] = []
    t_v_cur: list[float] = []
    latent_cur: list[float] = []

    t_eval = [0.0] * n_stages
    s_eval = [0.0] * n_stages
    r_terms = [0.0] * n_stages
    t_new = [0.0] * n_stages
    s_new = [0.0] * n_stages

    for iteration in range(45):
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
            elif si > _S_SHOOT_POLY_MAX:
                si = _S_SHOOT_POLY_MAX
            s_eval[i] = si

        prof = _compute_normalized_profile(t_eval, s_eval, recovery_ratio)
        if prof is None:
            break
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

        if bad_y or bad_x:
            # Hand off cleanly to globally convergent 1-D bracketed shooting solver
            break

        dt_avail = dt_total - sum_bpe
        t_new[0] = t_k_1
        s_new[0] = s_1_eval
        y0 = y_cur[0]

        if dt_avail <= 0.0:
            # Fast O(N) zero-flow BPE-choking verification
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
                fp_choked = True
                fp_ok = True
                break
            continue

        if sum_r <= 0.0:
            break

        m_dot_f = dt_avail / sum_r
        relax = 1.0 if iteration < 20 else 0.5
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
            fp_ok = True
            fp_choked = False
            break

    if fp_ok and fp_choked:
        return _dormant_solution(
            n_stages=n_stages,
            t_k_1=t_k_1,
            s_1=s_1_eval,
            t_sea_k=t_sea_k,
            s_sea=s_sea,
            compute_scaling=compute_scaling,
        )

    # 5. Recompute final properties & verify full closure before accepting fixed-point;
    # hand off cleanly to exact bracketed shooting if any invariant fails.
    if fp_ok:
        prof_final = _compute_normalized_profile(t_k, s, recovery_ratio)
        if prof_final is None:
            fp_ok = False
        else:
            x_cur, y_cur, bpe_cur, t_v_cur, latent_cur = prof_final
            if (
                any(xi <= 0.0 or not math.isfinite(xi) for xi in x_cur)
                or any(yi <= 0.0 or not math.isfinite(yi) for yi in y_cur)
                or any(t_v_cur[i - 1] <= t_k[i] for i in range(1, n_stages))
                or t_v_cur[n_stages - 1] <= t_sea_k
                or abs(sum(x_cur) - recovery_ratio) > 1.0e-7
            ):
                fp_ok = False
            else:
                dt_avail_fin = dt_total - sum(bpe_cur)
                sum_r_fin = sum(
                    x_cur[i]
                    * latent_cur[i]
                    * (inv_ua_wall if i < n_stages - 1 else inv_ua_hull)
                    for i in range(n_stages)
                )
                if dt_avail_fin <= 0.0 or sum_r_fin <= 0.0:
                    fp_ok = False
                else:
                    m_dot_f = dt_avail_fin / sum_r_fin
                    if not math.isfinite(m_dot_f) or m_dot_f <= 0.0:
                        fp_ok = False
                    else:
                        for i in range(1, n_stages):
                            q_w_i = m_dot_f * x_cur[i - 1] * latent_cur[i - 1]
                            q_w_cond = ua_wall * (t_v_cur[i - 1] - t_k[i])
                            if abs(q_w_i - q_w_cond) > 1.0e-6 * max(q_w_i, 1.0):
                                fp_ok = False
                                break
                        if fp_ok:
                            q_h = m_dot_f * x_cur[n_stages - 1] * latent_cur[n_stages - 1]
                            q_h_cond = ua_hull * (t_v_cur[n_stages - 1] - t_sea_k)
                            if abs(q_h - q_h_cond) > 1.0e-6 * max(q_h, 1.0):
                                fp_ok = False

    if not fp_ok:
        shoot_code, m_dot_f, x_cur, y_cur, t_k, s, bpe_cur, t_v_cur, latent_cur = (
            _solve_cascade_bracketed_shooting(
                t_k_1=t_k_1,
                s_1=s_1_eval,
                n_stages=n_stages,
                ua_wall=ua_wall,
                ua_hull=ua_hull,
                t_sea_k=t_sea_k,
                recovery_ratio=recovery_ratio,
            )
        )
        if shoot_code == 1:
            return _dormant_solution(
                n_stages=n_stages,
                t_k_1=t_k_1,
                s_1=s_1_eval,
                t_sea_k=t_sea_k,
                s_sea=s_sea,
                compute_scaling=compute_scaling,
            )
        if shoot_code != 0 or m_dot_f <= 0.0:
            return _infeasible_solution(
                n_stages=n_stages,
                t_k_1=t_k_1,
                s_1=s_1,
                t_sea_k=t_sea_k,
                s_sea=s_sea,
                compute_scaling=compute_scaling,
            )

    # 6. Strict domain, positivity & monotonicity checks on converged active state
    for i in range(n_stages):
        if not _domain_valid_stage(
            t_k[i], s[i], allow_trial_extrapolation=allow_trial_extrapolation
        ):
            return _infeasible_solution(
                n_stages=n_stages,
                t_k_1=t_k_1,
                s_1=s_1,
                t_sea_k=t_sea_k,
                s_sea=s_sea,
                compute_scaling=compute_scaling,
            )
        if x_cur[i] <= 0.0 or y_cur[i] <= 0.0:
            return _infeasible_solution(
                n_stages=n_stages,
                t_k_1=t_k_1,
                s_1=s_1,
                t_sea_k=t_sea_k,
                s_sea=s_sea,
                compute_scaling=compute_scaling,
            )

    for i in range(1, n_stages):
        if t_v_cur[i - 1] <= t_k[i]:
            return _dormant_solution(
                n_stages=n_stages,
                t_k_1=t_k_1,
                s_1=s_1_eval,
                t_sea_k=t_sea_k,
                s_sea=s_sea,
                compute_scaling=compute_scaling,
            )
    if t_v_cur[n_stages - 1] <= t_sea_k:
        return _dormant_solution(
            n_stages=n_stages,
            t_k_1=t_k_1,
            s_1=s_1_eval,
            t_sea_k=t_sea_k,
            s_sea=s_sea,
            compute_scaling=compute_scaling,
        )

    m_dot_d = tuple(m_dot_f * xi for xi in x_cur)
    m_dot_b = tuple(m_dot_f * yi for yi in y_cur)
    m_dot_d_total = sum(m_dot_d)

    q_wall_list = [0.0] + [m_dot_d[i - 1] * latent_cur[i - 1] for i in range(1, n_stages)]
    q_hull = m_dot_d[n_stages - 1] * latent_cur[n_stages - 1]

    # 7. Universal final physical closure invariant (recovery, walls, hull)
    if x_cur[0] <= 0.0 or abs(sum(x_cur) - recovery_ratio) > 1.0e-7:
        return _infeasible_solution(
            n_stages=n_stages,
            t_k_1=t_k_1,
            s_1=s_1,
            t_sea_k=t_sea_k,
            s_sea=s_sea,
            compute_scaling=compute_scaling,
        )
    for i in range(1, n_stages):
        q_wall_cond = ua_wall * (t_v_cur[i - 1] - t_k[i])
        if abs(q_wall_list[i] - q_wall_cond) > 1.0e-6 * max(q_wall_list[i], 1.0):
            return _infeasible_solution(
                n_stages=n_stages,
                t_k_1=t_k_1,
                s_1=s_1,
                t_sea_k=t_sea_k,
                s_sea=s_sea,
                compute_scaling=compute_scaling,
            )
    q_hull_cond = ua_hull * (t_v_cur[n_stages - 1] - t_sea_k)
    if abs(q_hull - q_hull_cond) > 1.0e-6 * max(q_hull, 1.0):
        return _infeasible_solution(
            n_stages=n_stages,
            t_k_1=t_k_1,
            s_1=s_1,
            t_sea_k=t_sea_k,
            s_sea=s_sea,
            compute_scaling=compute_scaling,
        )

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
