"""Seawater and pure-water thermophysical correlations in pure base SI units.

Implements ``PHYSICS_SPEC.md`` §2 and §4.4 based on Sharqawy, Lienhard V, &
Zubair (2010), *"Thermophysical properties of seawater: a review of existing
correlations and data,"* Desalination and Water Treatment, 16, 354–380
(including the 2011 MIT unit-errata sheet).

All public interfaces strictly accept and return **base SI units**:
- Temperature ``t_k``, ``t_v_k`` in Kelvin (``K``)
- Salinity ``s`` in mass fraction (``kg_salt/kg_sw``)
- Specific heat capacity in ``J/(kg*K)``
- Specific enthalpy and reversible separation work in ``J/kg``
- Density in ``kg/m^3``
- Pressure in ``Pa``
- Thermal exergy in ``J``

Mixed empirical internal units (Celsius ``T_C`` and ``g/kg`` salinity ``S``)
remain strictly local inside each correlation body.
"""

from __future__ import annotations

import math

from iapws import IAPWS97  # type: ignore[import-untyped]
from iapws.iapws97 import _PSat_T  # type: ignore[import-untyped]

from tribikos.schemas import (
    CP_VAPOR_J_PER_KG_K,
    LN_PSAT_HORNER_COEFFS,
    PSAT_T_MAX_K,
    PSAT_T_MIN_K,
    T_REF_K,
)

_PSAT_T_SUM_K: float = PSAT_T_MIN_K + PSAT_T_MAX_K
_PSAT_T_SPAN_K: float = PSAT_T_MAX_K - PSAT_T_MIN_K


def _bpe_coeffs_c(t_c: float) -> tuple[float, float]:
    """Return Sharqawy Eq. (36) quadratic coefficients ``(A(T_C), B(T_C))``."""
    t_c2 = t_c * t_c
    a = -4.584e-4 * t_c2 + 2.823e-1 * t_c + 17.95
    b = 1.536e-4 * t_c2 + 5.267e-2 * t_c + 6.56
    return a, b


def _cp_sw_coeffs(s: float) -> tuple[float, float, float, float]:
    """Return Sharqawy Eq. (9) polynomial coefficients in ``kJ/(kg*K)`` basis."""
    # Eq. (9) requires salinity S in g/kg = 1000 * s.
    s_g = 1000.0 * s
    s_g2 = s_g * s_g
    a_c = 5.328 - 9.76e-2 * s_g + 4.04e-4 * s_g2
    b_c = -6.913e-3 + 7.351e-4 * s_g - 3.15e-6 * s_g2
    c_c = 9.6e-6 - 1.927e-6 * s_g + 8.23e-9 * s_g2
    d_c = 2.5e-9 + 1.666e-9 * s_g - 7.125e-12 * s_g2
    return a_c, b_c, c_c, d_c


def bpe_sw(t_k: float, s: float) -> float:
    """Seawater Boiling Point Elevation ``BPE(T_K, s)`` [K] (Sharqawy Eq. 36).

    Internal variables use Celsius ``T_C = t_k - 273.15`` and mass fraction ``s``.
    """
    t_c = t_k - T_REF_K
    a, b = _bpe_coeffs_c(t_c)
    return a * s * s + b * s


def cp_sw(t_k: float, s: float) -> float:
    """Seawater isobaric specific heat ``c_p,sw(T_K, s)`` [J/(kg*K)] (Sharqawy Eq. 9).

    Internal correlation takes Kelvin ``T_K`` and salinity ``S = 1000*s`` [g/kg].
    """
    a_c, b_c, c_c, d_c = _cp_sw_coeffs(s)
    return 1000.0 * (((d_c * t_k + c_c) * t_k + b_c) * t_k + a_c)


def h_sw(t_k: float, s: float) -> float:
    """Thermodynamically consistent seawater specific enthalpy ``h_sw(T_K, s)`` [J/kg].

    Exact analytical quartic integral of ``cp_sw(tau, s)`` from ``T_REF_K = 273.15 K``
    to ``t_k``, factored by ``(t_k - T_REF_K)`` to avoid cancellation near ``T_REF_K``.
    """
    a_c, b_c, c_c, d_c = _cp_sw_coeffs(s)
    t0 = T_REF_K
    t1 = t_k
    dt = t1 - t0
    t_sum = t1 + t0
    return 1000.0 * dt * (
        a_c
        + 0.5 * b_c * t_sum
        + (c_c / 3.0) * (t1 * t1 + t1 * t0 + t0 * t0)
        + 0.25 * d_c * t_sum * (t1 * t1 + t0 * t0)
    )


def h_f_w(t_k: float) -> float:
    """Pure liquid water specific enthalpy ``h_{f,w}(T_K) = h_sw(T_K, 0.0)`` [J/kg]."""
    return h_sw(t_k, 0.0)


_TEMP_INV_LO_K: float = 250.0
_TEMP_INV_HI_K: float = 455.0
_S_INV_MIN_KG_KG: float = -1.0e-6
_S_INV_MAX_KG_KG: float = 0.16


def temperature_from_enthalpy_sw(
    h_j_kg: float,
    s: float,
    t_guess_k: float = 298.15,
    *,
    tol_k: float = 5.0e-13,
) -> float:
    """Invert ``h_sw(T_K, s) = h_j_kg`` for ``T_K`` [K] via safeguarded Newton-bisection.

    Uses the exact analytical derivative ``dh_sw/dT_K == cp_sw(T_K, s)``, dynamic
    sign-change bracketing, and a roundoff-aware stopping threshold
    ``max(tol_k, 8 * ulp(max(|T_K|, 273.15)))`` so 2-ULP IEEE-754 polynomial
    roundoff never causes limit-cycle non-convergence while preserving
    ``< 1e-12 K`` accuracy across the full Tribikos domain.
    """
    if not (
        math.isfinite(h_j_kg)
        and math.isfinite(s)
        and math.isfinite(t_guess_k)
        and math.isfinite(tol_k)
    ):
        raise ValueError(
            f"Non-finite inputs to temperature_from_enthalpy_sw: "
            f"h={h_j_kg}, s={s}, t_guess_k={t_guess_k}, tol_k={tol_k}"
        )
    if s < _S_INV_MIN_KG_KG or s > _S_INV_MAX_KG_KG:
        raise ValueError(
            f"Salinity s={s} outside safe inversion range "
            f"[{_S_INV_MIN_KG_KG}, {_S_INV_MAX_KG_KG}]"
        )
    s_eval = max(0.0, s)

    t_k = min(max(t_guess_k, _TEMP_INV_LO_K), _TEMP_INV_HI_K)
    t_lo: float | None = None
    t_hi: float | None = None
    prev_abs_step = math.inf

    for _ in range(32):
        res = h_sw(t_k, s_eval) - h_j_kg
        if res == 0.0:
            return t_k
        if res < 0.0:
            if t_lo is None or t_k > t_lo:
                t_lo = t_k
        else:
            if t_hi is None or t_k < t_hi:
                t_hi = t_k

        eff_tol = max(tol_k, 8.0 * math.ulp(max(abs(t_k), T_REF_K)))
        if t_lo is not None and t_hi is not None and (t_hi - t_lo) <= eff_tol:
            return 0.5 * (t_lo + t_hi)

        cp = cp_sw(t_k, s_eval)
        if cp <= 0.0 or not math.isfinite(cp):
            raise ValueError(f"Non-positive or non-finite cp_sw={cp} at T_K={t_k}, s={s_eval}")

        step = res / cp
        abs_step = abs(step)
        if abs_step <= eff_tol:
            return t_k - step

        t_cand = t_k - step
        use_bisect = False
        if t_lo is not None and t_hi is not None:
            if not (t_lo < t_cand < t_hi) or abs_step >= 0.9 * prev_abs_step:
                use_bisect = True

        if use_bisect and t_lo is not None and t_hi is not None:
            t_next = 0.5 * (t_lo + t_hi)
            if t_next == t_lo or t_next == t_hi:
                return t_next
            t_k = t_next
            prev_abs_step = abs(t_hi - t_lo)
        else:
            if t_cand < _TEMP_INV_LO_K or t_cand > _TEMP_INV_HI_K:
                break
            t_k = t_cand
            prev_abs_step = abs_step

    # Guaranteed fallback bracket on [_TEMP_INV_LO_K, _TEMP_INV_HI_K]
    res_lo = h_sw(_TEMP_INV_LO_K, s_eval) - h_j_kg
    res_hi = h_sw(_TEMP_INV_HI_K, s_eval) - h_j_kg
    if res_lo > 0.0 or res_hi < 0.0:
        raise ValueError(
            f"Enthalpy h={h_j_kg} J/kg (s={s_eval}) outside safe polynomial bounds "
            f"[{_TEMP_INV_LO_K}, {_TEMP_INV_HI_K}] K"
        )

    lo = _TEMP_INV_LO_K
    hi = _TEMP_INV_HI_K
    t_k = 0.5 * (lo + hi)
    for _ in range(64):
        res = h_sw(t_k, s_eval) - h_j_kg
        if res == 0.0:
            return t_k
        if res < 0.0:
            lo = t_k
        else:
            hi = t_k
        eff_tol = max(tol_k, 8.0 * math.ulp(max(abs(t_k), T_REF_K)))
        if (hi - lo) <= eff_tol:
            return 0.5 * (lo + hi)
        cp = cp_sw(t_k, s_eval)
        t_cand = t_k - res / cp if (cp > 0.0 and math.isfinite(cp)) else 0.5 * (lo + hi)
        if lo < t_cand < hi:
            t_k = t_cand
        else:
            t_next = 0.5 * (lo + hi)
            if t_next == lo or t_next == hi:
                return t_next
            t_k = t_next

    return 0.5 * (lo + hi)


def rho_sw(t_k: float, s: float) -> float:
    """Seawater density ``rho_sw(T_K, s)`` [kg/m^3] (Sharqawy Eq. 8)."""
    t_c = t_k - T_REF_K
    t_c2 = t_c * t_c
    t_c3 = t_c2 * t_c
    t_c4 = t_c2 * t_c2
    rho_w = (
        999.9
        + 2.034e-2 * t_c
        - 6.162e-3 * t_c2
        + 2.261e-5 * t_c3
        - 4.657e-8 * t_c4
    )
    delta_rho_s = s * (
        802.0
        - 2.001 * t_c
        + 1.677e-2 * t_c2
        - 3.060e-5 * t_c3
        - 1.613e-5 * s * t_c2
    )
    return rho_w + delta_rho_s


def h_fg_w(t_k: float) -> float:
    """Pure-water latent heat of vaporization ``h_{fg,w}(T_K)`` [J/kg] (Sharqawy Eq. 54)."""
    t_c = t_k - T_REF_K
    t_c2 = t_c * t_c
    t_c3 = t_c2 * t_c
    t_c4 = t_c2 * t_c2
    return (
        2.501e6
        - 2.369e3 * t_c
        + 2.678e-1 * t_c2
        - 8.103e-3 * t_c3
        - 2.079e-5 * t_c4
    )


def h_vapor(t_brine_k: float, t_v_k: float) -> float:
    """Specific enthalpy of slightly superheated pure water vapor [J/kg].

    ``h_v(T_brine, T_v) = h_{f,w}(T_v) + h_{fg,w}(T_v) + c_{p,v} * (T_brine - T_v)``.
    """
    return h_f_w(t_v_k) + h_fg_w(t_v_k) + CP_VAPOR_J_PER_KG_K * (t_brine_k - t_v_k)


def p_sat_w(t_v_k: float) -> float:
    """Pure-water saturation pressure ``P_{sat,w}(T_v)`` [Pa] via locked 8-term Horner fit.

    Evaluated on ``[275.15, 410.15] K`` using ``LN_PSAT_HORNER_COEFFS`` shared
    verbatim with ``src/mojo/tribikos_kernels.mojo`` (verified max rtol ``4.91e-7``
    vs ``IAPWS97``).
    """
    if not math.isfinite(t_v_k) or t_v_k < PSAT_T_MIN_K or t_v_k > PSAT_T_MAX_K:
        raise ValueError(
            f"t_v_k={t_v_k} outside verified saturation domain "
            f"[{PSAT_T_MIN_K}, {PSAT_T_MAX_K}] K"
        )
    u = (2.0 * t_v_k - _PSAT_T_SUM_K) / _PSAT_T_SPAN_K
    ln_p = 0.0
    for coeff in reversed(LN_PSAT_HORNER_COEFFS):
        ln_p = ln_p * u + coeff
    return math.exp(ln_p)


def iapws_h_fg_w_si(t_k: float) -> float:
    """IAPWS-IF97 pure-water latent heat ``h_{fg,w}(T_K)`` converted to ``J/kg``."""
    h_g = float(IAPWS97(T=t_k, x=1).h)
    h_f = float(IAPWS97(T=t_k, x=0).h)
    return 1000.0 * (h_g - h_f)


def iapws_p_sat_w_si(t_v_k: float) -> float:
    """IAPWS-IF97 pure-water saturation pressure ``P_{sat,w}(T_v)`` converted to ``Pa``."""
    return 1.0e6 * float(_PSat_T(t_v_k))


def w_min_separation_j_kg(
    t_sea_k: float,
    s_sea: float,
    recovery_ratio: float,
) -> float:
    """Reversible isothermal minimum separation work benchmark ``w_{min,sep}`` [J/kg].

    Closed-form integral of the Sharqawy Eq. (36) BPE Clausius–Clapeyron relation
    over recovery ``r in [0, R_w]`` (``PHYSICS_SPEC.md`` §4.4). Returns ``0.0``
    for pure-water feed (``s_sea == 0.0``).
    """
    if not (
        math.isfinite(t_sea_k) and math.isfinite(s_sea) and math.isfinite(recovery_ratio)
    ):
        raise ValueError("Inputs to w_min_separation_j_kg must be finite")
    if t_sea_k <= 0.0:
        raise ValueError(f"t_sea_k must be > 0 K, got {t_sea_k}")
    if s_sea < 0.0:
        raise ValueError(f"s_sea must be >= 0, got {s_sea}")
    if not (0.0 < recovery_ratio < 1.0):
        raise ValueError(f"recovery_ratio must be in (0, 1), got {recovery_ratio}")
    if s_sea == 0.0:
        return 0.0

    t_c = t_sea_k - T_REF_K
    a, b = _bpe_coeffs_c(t_c)
    term_a = a * s_sea * s_sea / (1.0 - recovery_ratio)
    term_b = b * s_sea * (-math.log1p(-recovery_ratio) / recovery_ratio)
    return (h_fg_w(t_sea_k) / t_sea_k) * (term_a + term_b)


def stored_thermal_exergy_j(
    mass_kg: float,
    t_start_k: float,
    t_end_k: float,
    t_sea_k: float,
    s: float,
) -> float:
    """Exact analytical stored thermal exergy ``M * int c_p(T, s) * (1 - T_sea/T) dT`` [J].

    Evaluated analytically from Sharqawy Eq. (9) polynomial coefficients for
    ``TV-LIM-3D`` and Second-Law storage diagnostics.
    """
    if not all(
        math.isfinite(v) for v in (mass_kg, t_start_k, t_end_k, t_sea_k, s)
    ):
        raise ValueError("Inputs to stored_thermal_exergy_j must be finite")
    if mass_kg < 0.0:
        raise ValueError(f"mass_kg must be >= 0, got {mass_kg}")
    if t_start_k <= 0.0 or t_end_k <= 0.0 or t_sea_k <= 0.0:
        raise ValueError("Temperatures must be strictly positive in Kelvin")

    a_c, b_c, c_c, d_c = _cp_sw_coeffs(s)
    dt = t_end_k - t_start_k
    t_sum = t_end_k + t_start_k

    delta_h_j_kg = h_sw(t_end_k, s) - h_sw(t_start_k, s)
    delta_s_j_kg_k = 1000.0 * (
        a_c * math.log1p(dt / t_start_k)
        + b_c * dt
        + 0.5 * c_c * dt * t_sum
        + (d_c / 3.0) * dt * (t_end_k * t_end_k + t_end_k * t_start_k + t_start_k * t_start_k)
    )
    return mass_kg * (delta_h_j_kg - t_sea_k * delta_s_j_kg_k)


__all__ = [
    "bpe_sw",
    "cp_sw",
    "h_sw",
    "h_f_w",
    "temperature_from_enthalpy_sw",
    "rho_sw",
    "h_fg_w",
    "h_vapor",
    "p_sat_w",
    "iapws_h_fg_w_si",
    "iapws_p_sat_w_si",
    "w_min_separation_j_kg",
    "stored_thermal_exergy_j",
]
