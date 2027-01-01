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

from tribikos.physics.boiler import (
    receiver_heat_loss_w,
    solve_diurnal_med_python,
)
from tribikos.physics.cascade import (
    S_BRINE_MAX_KG_KG,
    S_BRINE_MIN_KG_KG,
    T_BRINE_MAX_K,
    T_BRINE_MIN_K,
    CascadeSolution,
    PrescribedStage1SteadyResult,
    effective_hull_u_w_m2_k,
    solve_med_cascade,
    solve_prescribed_stage1_steady,
)
from tribikos.physics.feasibility import (
    BALLAST_DENSITY_PRESETS,
    M4_REFERENCE_Z_G_M,
    REFERENCE_SPAR_HULL,
    RHO_CUNI_90_10_KG_M3,
    RHO_PIR_INSULATION_KG_M3,
    RHO_PMMA_KG_M3,
    RHO_QUARTZ_KG_M3,
    RHO_STEEL_316L_KG_M3,
    RHO_SYNTACTIC_FOAM_KG_M3,
    STAGE_HEIGHT_PRESETS,
    AreaComparison,
    BallastMaterial,
    CheckVerdict,
    ComponentMassEntry,
    FeasibilityVerdict,
    HullHydrostatics,
    M4HydrostaticFixture,
    MassBudgetSummary,
    PackagingAssumptions,
    PhysicalFeasibilityReport,
    ScaleSectionBlock,
    ScaleSectionGeometry,
    SparHullGeometry,
    StabilitySummary,
    StageSealMode,
    UncertainRange,
    UncertainScalar,
    UncertaintySensitivityEntry,
    compute_hull_hydrostatics,
    compute_uncertainty_sensitivity,
    evaluate_m4_hydrostatic_fixture,
    evaluate_physical_feasibility,
)
from tribikos.physics.optics import (
    DiurnalForcing,
    absorbed_solar_power_w,
    acceptance_half_angle_rad,
    beam_capture_analytical,
    beam_capture_midpoint_rays,
    generate_diurnal_forcing,
    interpolate_forcing_linear,
    load_hydrodynamic_rom,
    max_pitch_amplitude_rad,
    spar_pitch_rao,
    wave_averaged_capture,
)
from tribikos.physics.presets import (
    PRESET_CONFIGS,
    PRESET_LABELS,
    get_preset,
    sweep_tradespace_2d_python,
)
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
    # Module A: Optics
    "acceptance_half_angle_rad",
    "spar_pitch_rao",
    "max_pitch_amplitude_rad",
    "load_hydrodynamic_rom",
    "beam_capture_analytical",
    "beam_capture_midpoint_rays",
    "wave_averaged_capture",
    "DiurnalForcing",
    "generate_diurnal_forcing",
    "interpolate_forcing_linear",
    "absorbed_solar_power_w",
    # Module C: Cascade
    "T_BRINE_MIN_K",
    "T_BRINE_MAX_K",
    "S_BRINE_MIN_KG_KG",
    "S_BRINE_MAX_KG_KG",
    "effective_hull_u_w_m2_k",
    "CascadeSolution",
    "solve_med_cascade",
    "PrescribedStage1SteadyResult",
    "solve_prescribed_stage1_steady",
    # Module B: Boiler ODE
    "receiver_heat_loss_w",
    "solve_diurnal_med_python",
    # Presets & 2D sweep
    "PRESET_LABELS",
    "PRESET_CONFIGS",
    "get_preset",
    "sweep_tradespace_2d_python",
    # Milestone 5: Physical packaging, mass budget & hydrostatics
    "RHO_STEEL_316L_KG_M3",
    "RHO_CUNI_90_10_KG_M3",
    "RHO_QUARTZ_KG_M3",
    "RHO_PMMA_KG_M3",
    "RHO_PIR_INSULATION_KG_M3",
    "RHO_SYNTACTIC_FOAM_KG_M3",
    "M4_REFERENCE_Z_G_M",
    "FeasibilityVerdict",
    "StageSealMode",
    "BallastMaterial",
    "UncertainRange",
    "UncertainScalar",
    "BALLAST_DENSITY_PRESETS",
    "STAGE_HEIGHT_PRESETS",
    "SparHullGeometry",
    "REFERENCE_SPAR_HULL",
    "HullHydrostatics",
    "compute_hull_hydrostatics",
    "M4HydrostaticFixture",
    "evaluate_m4_hydrostatic_fixture",
    "PackagingAssumptions",
    "ComponentMassEntry",
    "ScaleSectionBlock",
    "ScaleSectionGeometry",
    "CheckVerdict",
    "AreaComparison",
    "MassBudgetSummary",
    "StabilitySummary",
    "PhysicalFeasibilityReport",
    "UncertaintySensitivityEntry",
    "evaluate_physical_feasibility",
    "compute_uncertainty_sensitivity",
]
