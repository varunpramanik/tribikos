"""Retrograde mineral scaling boundaries (``CaCO3`` & ``CaSO4``) in base SI units.

Implements ``PHYSICS_SPEC.md`` §3:
- Independent alkaline scale advisory (``T_K > 353.15 K`` / ``80.0 °C``).
- Level-1 Standiford–Badger inspired ``CaSO4`` hemihydrate (Stage 1 volumetric
  carbon-seeded boiler) and equilibrium gypsum dihydrate (Stages 2..N metallic
  evaporator walls) precipitation curves with exact crossover at
  ``CF_CROSSOVER_EXACT = exp(5 - 2*sqrt(5)) = 1.695307338425``.
- Dual-surface margin evaluation and ``SAFE`` / ``WARNING`` /
  ``CRITICAL_GYPSUM_SCALE`` status classification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from tribikos.schemas import S_STD_KG_PER_KG, T_REF_K, ScalingStatus

CF_CROSSOVER_EXACT: float = math.exp(5.0 - 2.0 * math.sqrt(5.0))
T_CRIT_ALKALINE_K: float = 353.15
SCALING_SAFE_MARGIN_K: float = 3.0
CF_LOG_MIN: float = 0.5


def concentration_factor(s: float) -> float:
    """Return dimensionless seawater concentration factor ``CF = s / 0.035``."""
    return s / S_STD_KG_PER_KG


def t_crit_hemihydrate_c(cf: float) -> float:
    """Kinetic ``CaSO4·1/2H2O`` hemihydrate limit ``T_{C,hemi}(CF)`` [°C].

    Governs short-residence-time Volumetric Carbon-Seeded Stage 1.
    ``CF`` is clamped to ``>= 0.5`` inside the logarithm per ``PHYSICS_SPEC.md`` §3.
    """
    ln_cf = math.log(max(cf, CF_LOG_MIN))
    return 122.0 - 38.0 * ln_cf - 6.0 * ln_cf * ln_cf


def t_crit_gypsum_c(cf: float) -> float:
    """Equilibrium ``CaSO4·2H2O`` gypsum dihydrate limit ``T_{C,gypsum}(CF)`` [°C].

    ``CF`` is clamped to ``>= 0.5`` inside the logarithm per ``PHYSICS_SPEC.md`` §3.
    """
    ln_cf = math.log(max(cf, CF_LOG_MIN))
    return 152.0 - 98.0 * ln_cf


def t_crit_caso4_metallic_c(cf: float) -> float:
    """Composite metallic-wall ``CaSO4`` critical temperature [°C] (Stages 2..N)."""
    return min(t_crit_hemihydrate_c(cf), t_crit_gypsum_c(cf))


def t_crit_hemihydrate_k(cf: float) -> float:
    """Kinetic ``CaSO4·1/2H2O`` hemihydrate limit [K] (Stage 1 volumetric)."""
    return t_crit_hemihydrate_c(cf) + T_REF_K


def t_crit_gypsum_k(cf: float) -> float:
    """Equilibrium ``CaSO4·2H2O`` gypsum dihydrate limit [K]."""
    return t_crit_gypsum_c(cf) + T_REF_K


def t_crit_caso4_metallic_k(cf: float) -> float:
    """Composite metallic-wall ``CaSO4`` critical temperature [K] (Stages 2..N)."""
    return t_crit_caso4_metallic_c(cf) + T_REF_K


def classify_scaling_margin(margin_k: float) -> ScalingStatus:
    """Classify a ``CaSO4`` scaling temperature margin ``margin_k`` [K].

    - ``SAFE`` if ``margin_k > 3.0 K``
    - ``WARNING`` if ``0.0 K <= margin_k <= 3.0 K``
    - ``CRITICAL_GYPSUM_SCALE`` if ``margin_k < 0.0 K``
    """
    if margin_k > SCALING_SAFE_MARGIN_K:
        return ScalingStatus.SAFE
    if margin_k >= 0.0:
        return ScalingStatus.WARNING
    return ScalingStatus.CRITICAL_GYPSUM_SCALE


@dataclass(frozen=True, slots=True)
class StageScalingResult:
    """Per-stage dual-surface scaling evaluation result (base SI)."""

    cf: float
    t_crit_k: float
    margin_k: float
    status: ScalingStatus
    alkaline_scale_advisory: bool


def evaluate_stage_scaling(
    t_k: float,
    s: float,
    *,
    is_volumetric_stage1: bool,
) -> StageScalingResult:
    """Evaluate ``CaSO4`` margin/status and independent alkaline advisory for one stage."""
    cf = concentration_factor(s)
    t_crit_k = t_crit_hemihydrate_k(cf) if is_volumetric_stage1 else t_crit_caso4_metallic_k(cf)
    margin_k = t_crit_k - t_k
    status = classify_scaling_margin(margin_k)
    alkaline_scale_advisory = t_k > T_CRIT_ALKALINE_K
    return StageScalingResult(
        cf=cf,
        t_crit_k=t_crit_k,
        margin_k=margin_k,
        status=status,
        alkaline_scale_advisory=alkaline_scale_advisory,
    )


__all__ = [
    "CF_CROSSOVER_EXACT",
    "T_CRIT_ALKALINE_K",
    "SCALING_SAFE_MARGIN_K",
    "CF_LOG_MIN",
    "concentration_factor",
    "t_crit_hemihydrate_c",
    "t_crit_gypsum_c",
    "t_crit_caso4_metallic_c",
    "t_crit_hemihydrate_k",
    "t_crit_gypsum_k",
    "t_crit_caso4_metallic_k",
    "classify_scaling_margin",
    "StageScalingResult",
    "evaluate_stage_scaling",
]
