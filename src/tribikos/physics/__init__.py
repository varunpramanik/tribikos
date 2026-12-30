"""Python reference multi-physics solver package (Milestone 2 ownership).

This subpackage owns the ground-truth pure-Python/SciPy/IAPWS-IF97 reference
oracle implementing ``PHYSICS_SPEC.md`` in base SI units:

- Seawater thermophysical correlations (Sharqawy, Lienhard & Zubair 2010) and
  retrograde ``CaCO3`` / ``CaSO4`` scaling envelopes.
- Module A: diurnal solar geometry, spar wave-pitch dynamics (with drop-in
  ``rom_hydrodynamics.json`` support), and non-imaging etendue optical capture.
- Module B: conservative extensive-state Stage-1 volumetric boiler ODE.
- Module C: ``N``-stage opaque MED cascade (filmwise vs. hydrophobic dropwise)
  and submerged wave-assisted hull condenser.
- Reference saturation-pressure polynomial coefficients shared verbatim with
  ``src/mojo/tribikos_kernels.mojo`` in Milestone 2.5.
"""

from __future__ import annotations

from tribikos.physics.scaling import (
    CF_CROSSOVER_EXACT,
    CF_LOG_MIN,
    SCALING_SAFE_MARGIN_K,
    T_CRIT_ALKALINE_K,
    StageScalingResult,
    classify_scaling_margin,
    concentration_factor,
    evaluate_stage_scaling,
    t_crit_caso4_metallic_c,
    t_crit_caso4_metallic_k,
    t_crit_gypsum_c,
    t_crit_gypsum_k,
    t_crit_hemihydrate_c,
    t_crit_hemihydrate_k,
)
from tribikos.physics.seawater import (
    bpe_sw,
    cp_sw,
    h_f_w,
    h_fg_w,
    h_sw,
    h_vapor,
    iapws_h_fg_w_si,
    iapws_p_sat_w_si,
    p_sat_w,
    rho_sw,
    stored_thermal_exergy_j,
    temperature_from_enthalpy_sw,
    w_min_separation_j_kg,
)

__all__ = [
    # Seawater correlations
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
    # Scaling envelopes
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
