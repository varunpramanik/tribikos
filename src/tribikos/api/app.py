"""FastAPI HTTP service bridging the Tribikos Parametric Workbench to Mojo & Python.

Enforces Kaby Lake hardware guardrails (``PHYSICAL_CORES_DEFAULT = 2``,
process-wide ``_SIMULATE_SEMAPHORE = threading.Semaphore(1)`` and
``_SWEEP_SEMAPHORE = threading.Semaphore(1)``, threadpool dispatch via
``starlette.concurrency.run_in_threadpool``), single-boundary base-SI ->
display unit conversion (``RHO_DISTILLATE_REF_KG_M3 = 998.2336``), and identical
Tab 1 / Tab 2 / Tab 3 telemetry across ``mojo`` and ``python`` engines.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from tribikos import PHYSICAL_CORES_DEFAULT, __author__, __version__
from tribikos.api.schemas_api import (
    ActiveROMSummary,
    CenterRayAlignmentRegime,
    CustomForcingInput,
    DiurnalTelemetry,
    EnergyExergyBreakdown,
    EngineName,
    FiniteFloat,
    HealthResponse,
    OpticsWaveTelemetry,
    PresetItem,
    PresetsResponse,
    ROMStatusResponse,
    SimulateRequest,
    SimulateResponse,
    SimulationKPIs,
    SolverStatusLabel,
    StageCascadeWaterfall,
    StageWaterfallItem,
    SweepRequest,
    SweepResponse,
)
from tribikos.kernels import (
    is_mojo_available,
    solve_diurnal_med_mojo,
    sweep_tradespace_2d_mojo,
)
from tribikos.physics.boiler import solve_diurnal_med_python
from tribikos.physics.cascade import effective_hull_u_w_m2_k, solve_med_cascade
from tribikos.physics.feasibility import (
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
    SealHydraulicsAdvisory,
    SealVerificationStatus,
    SparHullGeometry,
    StabilitySummary,
    StageSealMode,
    UncertainScalar,
    UncertaintySensitivityEntry,
    compute_uncertainty_sensitivity,
    evaluate_physical_feasibility,
)
from tribikos.physics.optics import (
    DiurnalForcing,
    acceptance_half_angle_rad,
    generate_diurnal_forcing,
    max_pitch_amplitude_rad,
    wave_averaged_capture,
)
from tribikos.physics.presets import (
    PRESET_CONFIGS,
    PRESET_LABELS,
    sweep_tradespace_2d_python,
)
from tribikos.physics.scaling import (
    T_CRIT_ALKALINE_K,
    classify_scaling_margin,
    concentration_factor,
    evaluate_stage_scaling,
    t_crit_hemihydrate_c,
)
from tribikos.physics.seawater import h_sw, w_min_separation_j_kg
from tribikos.schemas import (
    FFI_ABI_VERSION,
    RHO_DISTILLATE_REF_KG_M3,
    T_REF_K,
    DiurnalResult,
    HydrodynamicROM,
    OpticalTrackingMode,
    SimulationConfig,
    SolverStatusCode,
    SweepPlaneIdx,
)

_F8_LE = np.dtype("<f8")

# Process-wide semaphores capping concurrent compute execution on 2-core Kaby Lake:
# at most 1 active /api/simulate solve and at most 1 active 2-worker /api/sweep call.
_SIMULATE_SEMAPHORE = threading.Semaphore(1)
_SWEEP_SEMAPHORE = threading.Semaphore(1)

# Precomputed 16-point Gauss-Legendre nodes & weights mapped to u in [0, 1]
_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_GL16_U: NDArray[np.float64] = np.ascontiguousarray(0.5 * (_GL16_X + 1.0), dtype=_F8_LE)
_GL16_WT: NDArray[np.float64] = np.ascontiguousarray(0.5 * _GL16_W, dtype=_F8_LE)

_MAX_FINE_EXERGY_KNOTS: int = 12_000

_PRESET_ORDER: tuple[str, ...] = (
    "san_diego_clear_summer",
    "coastal_marine_layer",
    "rough_swell_hs_3m",
    "over_focused_tilt_miss",
)

_PRESET_DESCRIPTIONS: dict[str, str] = {
    "san_diego_clear_summer": (
        "Clear summer solstice (950 W/m² DNI), 5x dropwise 6-stage spar in calm 0.8 m swell."
    ),
    "coastal_marine_layer": (
        "Overcast diffuse-dominant marine layer (380 W/m² DHI), 3x filmwise 4-stage baseline."
    ),
    "rough_swell_hs_3m": (
        "Energetic 3.0 m swell (Tp = 12.5 s) where 5x dome holds optical lock with wave cooling."
    ),
    "over_focused_tilt_miss": (
        "Over-focused 15x narrow cone (±3.82°) under resonant 3.0 m swell causing severe spill."
    ),
}

_CORS_ORIGINS: list[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]

_REFERENCE_HEAT_FLUX_W_M2: float = 10000.0


# ---------------------------------------------------------------------------
# Milestone 5 — Physical Packaging, Mass Budget & Stability API Schemas
# ---------------------------------------------------------------------------
UncertaintyMode = Literal["interval_box", "fixed_nominal"]
UnknownPackagingInput = Literal[
    "stage_module_height_m",
    "ballast_density_kg_m3",
    "dome_areal_mass_kg_m2",
    "insulation_thickness_m",
]


class FeasibilityOptions(BaseModel):
    """Packaging, seal, ballast, and uncertainty-mode options for M5 screening."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uncertainty_mode: UncertaintyMode = "interval_box"
    stage_seal_mode: StageSealMode = StageSealMode.FLOAT_ORIFICE
    ballast_material: BallastMaterial = BallastMaterial.CAST_IRON
    ballast_z_offset_m: FiniteFloat = Field(default=0.0, ge=0.0, le=3.5)
    retained_product_mass_kg: FiniteFloat = Field(default=0.0, ge=0.0, le=2500.0)
    free_surface_baffle_count: int = Field(default=1, ge=1, le=8)
    unknown_inputs: list[UnknownPackagingInput] = Field(default_factory=list)


class FeasibilityRequest(BaseModel):
    """Request body for standalone ``POST /api/feasibility`` screening."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config: SimulationConfig = Field(default_factory=SimulationConfig)
    options: FeasibilityOptions = Field(default_factory=FeasibilityOptions)
    stage_vapor_temps_k: list[FiniteFloat] | None = None


class UncertainScalarModel(BaseModel):
    """JSON-safe envelope ``[low, nominal, high]`` in base SI units."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    low: FiniteFloat
    nominal: FiniteFloat
    high: FiniteFloat
    unit: str


class CheckVerdictModel(BaseModel):
    """Separate structured verdict for fit, mass balance, or initial stability."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    verdict: FeasibilityVerdict
    margin: UncertainScalarModel | None
    limiting_component: str
    reason: str


class SparHullGeometryModel(BaseModel):
    """Canonical stepped-spar hull geometry dimensions in base SI meters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    collar_radius_m: FiniteFloat
    collar_draft_m: FiniteFloat
    spar_radius_m: FiniteFloat
    spar_bottom_depth_m: FiniteFloat
    plate_radius_m: FiniteFloat
    plate_bottom_depth_m: FiniteFloat
    freeboard_height_m: FiniteFloat
    collar_diameter_m: FiniteFloat
    spar_diameter_m: FiniteFloat
    plate_diameter_m: FiniteFloat
    spar_length_m: FiniteFloat
    plate_thickness_m: FiniteFloat
    collar_total_height_m: FiniteFloat


class HullHydrostaticsModel(BaseModel):
    """Displaced volume, supported mass, and waterplane hydrostatics at ``z = 0``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rho_sw_kg_m3: FiniteFloat
    v_collar_m3: FiniteFloat
    v_spar_m3: FiniteFloat
    v_plate_m3: FiniteFloat
    v_disp_m3: FiniteFloat
    m_disp_kg: FiniteFloat
    z_b_m: FiniteFloat
    i_wp_m4: FiniteFloat
    bm_m: FiniteFloat
    z_m_m: FiniteFloat


class M4HydrostaticFixtureModel(BaseModel):
    """Standalone ideal-cylinder M4 hydrostatic fixture (kept separate from M5 ``z_G``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hydrostatics: HullHydrostaticsModel
    assumed_z_g_m: FiniteFloat
    gm_uncorrected_m: FiniteFloat
    note: str


class AreaComparisonModel(BaseModel):
    """Optical aperture, flat receiver window, heat-transfer, and usable hull areas."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    aperture_area_m2: FiniteFloat
    aperture_diameter_m: FiniteFloat
    collar_outer_diameter_m: FiniteFloat
    radial_overhang_m: FiniteFloat
    overhang_area_m2: FiniteFloat
    receiver_area_m2: FiniteFloat
    receiver_window_diameter_m: FiniteFloat
    receiver_window_thickness_m: FiniteFloat
    spar_gross_diameter_m: FiniteFloat
    spar_gross_area_m2: FiniteFloat
    spar_usable_diameter_m: FiniteFloat
    spar_usable_area_m2: FiniteFloat
    collar_usable_diameter_m: FiniteFloat
    collar_usable_area_m2: FiniteFloat
    spar_receiver_gross_margin_m: FiniteFloat
    spar_receiver_usable_margin_m: FiniteFloat
    spar_receiver_fits: bool
    collar_receiver_radial_margin_m: FiniteFloat
    collar_receiver_axial_margin_m: FiniteFloat
    a_wall_m2: FiniteFloat
    a_wall_excess_m2: FiniteFloat
    folded_hx_extra_height_per_stage_m: FiniteFloat


class ComponentMassEntryModel(BaseModel):
    """Single weighed buoy component with vertical span and centroid (base SI)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    category: Literal["dry", "operating_liquid", "ballast"]
    mass_kg: FiniteFloat
    z_bottom_m: FiniteFloat
    z_top_m: FiniteFloat
    z_cm_m: FiniteFloat
    origin: str


class MassBudgetSummaryModel(BaseModel):
    """Separated dry, operating-liquid, and solid ballast mass budget at ``z = 0``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    displaced_mass_kg: FiniteFloat
    dry_mass_kg: UncertainScalarModel | None
    operating_liquid_mass_kg: UncertainScalarModel | None
    unballasted_operating_mass_kg: UncertainScalarModel | None
    required_ballast_mass_kg: UncertainScalarModel | None
    required_ballast_volume_m3: UncertainScalarModel | None
    available_ballast_volume_m3: UncertainScalarModel | None
    ballast_height_m: UncertainScalarModel | None
    ballast_z_cm_m: UncertainScalarModel | None
    ballast_density_kg_m3: UncertainScalarModel | None
    components_nominal: list[ComponentMassEntryModel]


class StabilitySummaryModel(BaseModel):
    """Balanced-draft initial hydrostatic stability metrics (withheld when unbalanced)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    balanced_draft_nominal: bool
    z_b_m: FiniteFloat
    z_m_m: FiniteFloat
    bm_m: FiniteFloat
    i_wp_m4: FiniteFloat
    z_g_m: UncertainScalarModel | None
    gm_uncorrected_m: UncertainScalarModel | None
    gm_free_surface_correction_m: UncertainScalarModel | None
    gm_effective_m: UncertainScalarModel | None
    provisional_note: str


class ScaleSectionBlockModel(BaseModel):
    """Axisymmetric cross-section block in true base-SI coordinates (meters)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    category: str
    z_bottom_m: FiniteFloat
    z_top_m: FiniteFloat
    r_inner_m: FiniteFloat
    r_outer_m: FiniteFloat


class ScaleSectionGeometryModel(BaseModel):
    """To-scale cross-section geometry payload for workbench rendering (base SI)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hull: SparHullGeometryModel
    waterline_z_m: FiniteFloat
    z_b_m: FiniteFloat
    z_g_m: FiniteFloat | None
    z_m_m: FiniteFloat
    aperture_radius_m: FiniteFloat
    receiver_window_radius_m: FiniteFloat
    collar_usable_radius_m: FiniteFloat
    spar_usable_radius_m: FiniteFloat
    blocks: list[ScaleSectionBlockModel]


class SealHydraulicsAdvisoryModel(BaseModel):
    """Inter-stage seal hydraulic head & U-leg routing advisory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seal_mode: StageSealMode
    verification_status: SealVerificationStatus
    pressure_and_routing_verified: bool
    max_single_module_static_head_m: FiniteFloat
    max_single_module_static_head_kpa: FiniteFloat
    snapshot_max_delta_p_kpa: FiniteFloat | None
    snapshot_required_static_head_m: FiniteFloat | None
    snapshot_head_shortfall_flag: bool
    note: str


class UncertaintySensitivityModel(BaseModel):
    """One-at-a-time sensitivity of spare height and GM_eff to an uncertain assumption."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    parameter: str
    unit: str
    input_low: FiniteFloat
    input_nominal: FiniteFloat
    input_high: FiniteFloat
    spare_height_swing_m: FiniteFloat
    spare_height_low_m: FiniteFloat
    spare_height_high_m: FiniteFloat
    gm_eff_swing_m: FiniteFloat | None
    verdict: FeasibilityVerdict


class PhysicalFeasibilityResponse(BaseModel):
    """Complete JSON-safe Milestone 5 physical packaging & stability response (base SI)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    solve_time_ms: FiniteFloat
    uncertainty_mode: UncertaintyMode
    options_applied: FeasibilityOptions
    overall_verdict: FeasibilityVerdict
    first_failing_constraint: str | None
    first_failing_margin: UncertainScalarModel | None
    first_failing_reason: str
    fit_check: CheckVerdictModel
    mass_balance_check: CheckVerdictModel
    stability_check: CheckVerdictModel
    spar_spare_height_m: UncertainScalarModel | None
    spar_pre_ballast_height_m: UncertainScalarModel | None
    hull: SparHullGeometryModel
    hydrostatics: HullHydrostaticsModel
    m4_fixture: M4HydrostaticFixtureModel
    areas: AreaComparisonModel
    mass_budget: MassBudgetSummaryModel
    stability: StabilitySummaryModel
    section_geometry: ScaleSectionGeometryModel
    seal_advisory: SealHydraulicsAdvisoryModel
    m4_rao_reference_only: bool
    m4_rao_reference_reason: str
    missing_inputs: list[str]
    corner_count: int
    top_uncertainties: list[UncertaintySensitivityModel]


class SimulateRequestWithFeasibility(SimulateRequest):
    """Extended ``POST /api/simulate`` request adding optional M5 feasibility options."""

    feasibility_options: FeasibilityOptions = Field(default_factory=FeasibilityOptions)


class SimulateResponseWithFeasibility(SimulateResponse):
    """Extended ``POST /api/simulate`` response attaching M5 physical feasibility."""

    physical_feasibility: PhysicalFeasibilityResponse


class SweepRequestWithFeasibility(SweepRequest):
    """Extended ``POST /api/sweep`` request adding optional M5 feasibility options."""

    feasibility_options: FeasibilityOptions = Field(default_factory=FeasibilityOptions)


class SweepResponseWithFeasibility(SweepResponse):
    """Extended ``POST /api/sweep`` response attaching per-cell M5 physical feasibility."""

    physical_feasibility_verdict: list[list[FeasibilityVerdict]]
    physical_spare_height_nominal_m: list[list[FiniteFloat | None]]


def _build_packaging_assumptions(options: FeasibilityOptions) -> PackagingAssumptions:
    """Construct ``PackagingAssumptions`` from API ``FeasibilityOptions``."""
    if options.uncertainty_mode == "fixed_nominal":
        assumptions = PackagingAssumptions.deterministic_nominal(
            stage_seal_mode=options.stage_seal_mode,
            ballast_material=options.ballast_material,
            ballast_z_offset_m=options.ballast_z_offset_m,
            retained_product_mass_kg=options.retained_product_mass_kg,
            free_surface_baffle_count=options.free_surface_baffle_count,
        )
    else:
        assumptions = PackagingAssumptions(
            stage_seal_mode=options.stage_seal_mode,
            ballast_material=options.ballast_material,
            ballast_z_offset_m=options.ballast_z_offset_m,
            retained_product_mass_kg=options.retained_product_mass_kg,
            free_surface_baffle_count=options.free_surface_baffle_count,
        )
    if options.unknown_inputs:
        overrides: dict[str, Any] = {field_name: None for field_name in options.unknown_inputs}
        assumptions = dataclasses.replace(assumptions, **overrides)
    return assumptions


def _to_uncertain_scalar_model(val: UncertainScalar | None) -> UncertainScalarModel | None:
    if val is None:
        return None
    return UncertainScalarModel(
        low=val.low,
        nominal=val.nominal,
        high=val.high,
        unit=val.unit,
    )


def _to_uncertain_scalar_required(val: UncertainScalar) -> UncertainScalarModel:
    return UncertainScalarModel(
        low=val.low,
        nominal=val.nominal,
        high=val.high,
        unit=val.unit,
    )


def _to_check_verdict_model(chk: CheckVerdict) -> CheckVerdictModel:
    return CheckVerdictModel(
        name=chk.name,
        verdict=chk.verdict,
        margin=_to_uncertain_scalar_model(chk.margin),
        limiting_component=chk.limiting_component,
        reason=chk.reason,
    )


def _to_hull_model(hull: SparHullGeometry) -> SparHullGeometryModel:
    return SparHullGeometryModel(
        collar_radius_m=hull.collar_radius_m,
        collar_draft_m=hull.collar_draft_m,
        spar_radius_m=hull.spar_radius_m,
        spar_bottom_depth_m=hull.spar_bottom_depth_m,
        plate_radius_m=hull.plate_radius_m,
        plate_bottom_depth_m=hull.plate_bottom_depth_m,
        freeboard_height_m=hull.freeboard_height_m,
        collar_diameter_m=hull.collar_diameter_m,
        spar_diameter_m=hull.spar_diameter_m,
        plate_diameter_m=hull.plate_diameter_m,
        spar_length_m=hull.spar_length_m,
        plate_thickness_m=hull.plate_thickness_m,
        collar_total_height_m=hull.collar_total_height_m,
    )


def _to_hydrostatics_model(hydro: HullHydrostatics) -> HullHydrostaticsModel:
    return HullHydrostaticsModel(
        rho_sw_kg_m3=hydro.rho_sw_kg_m3,
        v_collar_m3=hydro.v_collar_m3,
        v_spar_m3=hydro.v_spar_m3,
        v_plate_m3=hydro.v_plate_m3,
        v_disp_m3=hydro.v_disp_m3,
        m_disp_kg=hydro.m_disp_kg,
        z_b_m=hydro.z_b_m,
        i_wp_m4=hydro.i_wp_m4,
        bm_m=hydro.bm_m,
        z_m_m=hydro.z_m_m,
    )


def _to_m4_fixture_model(fix: M4HydrostaticFixture) -> M4HydrostaticFixtureModel:
    return M4HydrostaticFixtureModel(
        hydrostatics=_to_hydrostatics_model(fix.hydrostatics),
        assumed_z_g_m=fix.assumed_z_g_m,
        gm_uncorrected_m=fix.gm_uncorrected_m,
        note=fix.note,
    )


def _to_area_model(areas: AreaComparison) -> AreaComparisonModel:
    return AreaComparisonModel(
        aperture_area_m2=areas.aperture_area_m2,
        aperture_diameter_m=areas.aperture_diameter_m,
        collar_outer_diameter_m=areas.collar_outer_diameter_m,
        radial_overhang_m=areas.radial_overhang_m,
        overhang_area_m2=areas.overhang_area_m2,
        receiver_area_m2=areas.receiver_area_m2,
        receiver_window_diameter_m=areas.receiver_window_diameter_m,
        receiver_window_thickness_m=areas.receiver_window_thickness_m,
        spar_gross_diameter_m=areas.spar_gross_diameter_m,
        spar_gross_area_m2=areas.spar_gross_area_m2,
        spar_usable_diameter_m=areas.spar_usable_diameter_m,
        spar_usable_area_m2=areas.spar_usable_area_m2,
        collar_usable_diameter_m=areas.collar_usable_diameter_m,
        collar_usable_area_m2=areas.collar_usable_area_m2,
        spar_receiver_gross_margin_m=areas.spar_receiver_gross_margin_m,
        spar_receiver_usable_margin_m=areas.spar_receiver_usable_margin_m,
        spar_receiver_fits=areas.spar_receiver_fits,
        collar_receiver_radial_margin_m=areas.collar_receiver_radial_margin_m,
        collar_receiver_axial_margin_m=areas.collar_receiver_axial_margin_m,
        a_wall_m2=areas.a_wall_m2,
        a_wall_excess_m2=areas.a_wall_excess_m2,
        folded_hx_extra_height_per_stage_m=areas.folded_hx_extra_height_per_stage_m,
    )


def _to_component_model(entry: ComponentMassEntry) -> ComponentMassEntryModel:
    return ComponentMassEntryModel(
        name=entry.name,
        category=entry.category,
        mass_kg=entry.mass_kg,
        z_bottom_m=entry.z_bottom_m,
        z_top_m=entry.z_top_m,
        z_cm_m=entry.z_cm_m,
        origin=entry.origin,
    )


def _to_mass_budget_model(
    mb: MassBudgetSummary,
    *,
    withhold_missing: bool = False,
) -> MassBudgetSummaryModel:
    if withhold_missing:
        return MassBudgetSummaryModel(
            displaced_mass_kg=mb.displaced_mass_kg,
            dry_mass_kg=None,
            operating_liquid_mass_kg=None,
            unballasted_operating_mass_kg=None,
            required_ballast_mass_kg=None,
            required_ballast_volume_m3=None,
            available_ballast_volume_m3=None,
            ballast_height_m=None,
            ballast_z_cm_m=None,
            ballast_density_kg_m3=None,
            components_nominal=[],
        )
    return MassBudgetSummaryModel(
        displaced_mass_kg=mb.displaced_mass_kg,
        dry_mass_kg=_to_uncertain_scalar_required(mb.dry_mass_kg),
        operating_liquid_mass_kg=_to_uncertain_scalar_required(mb.operating_liquid_mass_kg),
        unballasted_operating_mass_kg=_to_uncertain_scalar_required(
            mb.unballasted_operating_mass_kg
        ),
        required_ballast_mass_kg=_to_uncertain_scalar_required(mb.required_ballast_mass_kg),
        required_ballast_volume_m3=_to_uncertain_scalar_required(
            mb.required_ballast_volume_m3
        ),
        available_ballast_volume_m3=_to_uncertain_scalar_required(
            mb.available_ballast_volume_m3
        ),
        ballast_height_m=_to_uncertain_scalar_required(mb.ballast_height_m),
        ballast_z_cm_m=_to_uncertain_scalar_model(mb.ballast_z_cm_m),
        ballast_density_kg_m3=_to_uncertain_scalar_required(mb.ballast_density_kg_m3),
        components_nominal=[_to_component_model(c) for c in mb.components_nominal],
    )


def _to_stability_model(st: StabilitySummary) -> StabilitySummaryModel:
    return StabilitySummaryModel(
        balanced_draft_nominal=st.balanced_draft_nominal,
        z_b_m=st.z_b_m,
        z_m_m=st.z_m_m,
        bm_m=st.bm_m,
        i_wp_m4=st.i_wp_m4,
        z_g_m=_to_uncertain_scalar_model(st.z_g_m),
        gm_uncorrected_m=_to_uncertain_scalar_model(st.gm_uncorrected_m),
        gm_free_surface_correction_m=_to_uncertain_scalar_model(
            st.gm_free_surface_correction_m
        ),
        gm_effective_m=_to_uncertain_scalar_model(st.gm_effective_m),
        provisional_note=st.provisional_note,
    )


def _to_section_block_model(blk: ScaleSectionBlock) -> ScaleSectionBlockModel:
    return ScaleSectionBlockModel(
        label=blk.label,
        category=blk.category,
        z_bottom_m=blk.z_bottom_m,
        z_top_m=blk.z_top_m,
        r_inner_m=blk.r_inner_m,
        r_outer_m=blk.r_outer_m,
    )


def _to_section_geometry_model(geom: ScaleSectionGeometry) -> ScaleSectionGeometryModel:
    return ScaleSectionGeometryModel(
        hull=_to_hull_model(geom.hull),
        waterline_z_m=geom.waterline_z_m,
        z_b_m=geom.z_b_m,
        z_g_m=geom.z_g_m,
        z_m_m=geom.z_m_m,
        aperture_radius_m=geom.aperture_radius_m,
        receiver_window_radius_m=geom.receiver_window_radius_m,
        collar_usable_radius_m=geom.collar_usable_radius_m,
        spar_usable_radius_m=geom.spar_usable_radius_m,
        blocks=[_to_section_block_model(b) for b in geom.blocks],
    )


def _to_seal_advisory_model(
    advisory: SealHydraulicsAdvisory,
) -> SealHydraulicsAdvisoryModel:
    return SealHydraulicsAdvisoryModel(
        seal_mode=advisory.seal_mode,
        verification_status=advisory.verification_status,
        pressure_and_routing_verified=advisory.pressure_and_routing_verified,
        max_single_module_static_head_m=advisory.max_single_module_static_head_m,
        max_single_module_static_head_kpa=advisory.max_single_module_static_head_kpa,
        snapshot_max_delta_p_kpa=advisory.snapshot_max_delta_p_kpa,
        snapshot_required_static_head_m=advisory.snapshot_required_static_head_m,
        snapshot_head_shortfall_flag=advisory.snapshot_head_shortfall_flag,
        note=advisory.note,
    )


def _to_sensitivity_model(
    entry: UncertaintySensitivityEntry,
) -> UncertaintySensitivityModel:
    return UncertaintySensitivityModel(
        parameter=entry.parameter,
        unit=entry.unit,
        input_low=entry.input_low,
        input_nominal=entry.input_nominal,
        input_high=entry.input_high,
        spare_height_swing_m=entry.spare_height_swing_m,
        spare_height_low_m=entry.spare_height_low_m,
        spare_height_high_m=entry.spare_height_high_m,
        gm_eff_swing_m=entry.gm_eff_swing_m,
        verdict=entry.verdict,
    )


def _serialize_feasibility_report(
    report: PhysicalFeasibilityReport,
    *,
    solve_time_ms: float,
    options: FeasibilityOptions,
    top_uncertainties: list[UncertaintySensitivityModel],
) -> PhysicalFeasibilityResponse:
    has_missing = bool(report.missing_inputs)
    return PhysicalFeasibilityResponse(
        solve_time_ms=solve_time_ms,
        uncertainty_mode=options.uncertainty_mode,
        options_applied=options,
        overall_verdict=report.overall_verdict,
        first_failing_constraint=report.first_failing_constraint,
        first_failing_margin=_to_uncertain_scalar_model(report.first_failing_margin),
        first_failing_reason=report.first_failing_reason,
        fit_check=_to_check_verdict_model(report.fit_check),
        mass_balance_check=_to_check_verdict_model(report.mass_balance_check),
        stability_check=_to_check_verdict_model(report.stability_check),
        spar_spare_height_m=(
            None
            if has_missing
            else _to_uncertain_scalar_required(report.spar_spare_height_m)
        ),
        spar_pre_ballast_height_m=(
            None
            if has_missing
            else _to_uncertain_scalar_required(report.spar_pre_ballast_height_m)
        ),
        hull=_to_hull_model(report.hull),
        hydrostatics=_to_hydrostatics_model(report.hydrostatics),
        m4_fixture=_to_m4_fixture_model(report.m4_fixture),
        areas=_to_area_model(report.areas),
        mass_budget=_to_mass_budget_model(
            report.mass_budget, withhold_missing=has_missing
        ),
        stability=_to_stability_model(report.stability),
        section_geometry=_to_section_geometry_model(report.section_geometry),
        seal_advisory=_to_seal_advisory_model(report.seal_advisory),
        m4_rao_reference_only=report.m4_rao_reference_only,
        m4_rao_reference_reason=report.m4_rao_reference_reason,
        missing_inputs=list(report.missing_inputs),
        corner_count=report.corner_count,
        top_uncertainties=top_uncertainties,
    )


def _evaluate_feasibility_response(
    config: SimulationConfig,
    options: FeasibilityOptions,
    *,
    stage_vapor_temps_k: list[float] | None = None,
) -> PhysicalFeasibilityResponse:
    """Evaluate Milestone 5 physical feasibility and top-5 sensitivity ranking."""
    t0 = time.perf_counter()
    assumptions = _build_packaging_assumptions(options)
    report = evaluate_physical_feasibility(
        config,
        assumptions=assumptions,
        stage_vapor_temps_k=stage_vapor_temps_k,
    )
    if options.uncertainty_mode == "interval_box" and not report.missing_inputs:
        sens = compute_uncertainty_sensitivity(config, assumptions=assumptions)[:5]
        top_unc = [_to_sensitivity_model(entry) for entry in sens]
    else:
        top_unc = []
    solve_time_ms = (time.perf_counter() - t0) * 1000.0
    return _serialize_feasibility_report(
        report,
        solve_time_ms=solve_time_ms,
        options=options,
        top_uncertainties=top_unc,
    )


class _ROMStore:
    """Thread-safe container for the optional server-side active ``HydrodynamicROM``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rom: HydrodynamicROM | None = None
        self._revision: int = 0

    def get(self) -> HydrodynamicROM | None:
        with self._lock:
            return self._rom

    def get_with_revision(self) -> tuple[HydrodynamicROM | None, int]:
        with self._lock:
            return self._rom, self._revision

    def set(self, rom: HydrodynamicROM) -> tuple[HydrodynamicROM, int]:
        with self._lock:
            self._revision += 1
            self._rom = rom
            return rom, self._revision

    def clear(self) -> None:
        with self._lock:
            self._rom = None


def _rom_sha256_short(rom: HydrodynamicROM) -> str:
    """Return 16-hex-char SHA-256 digest over canonical JSON of ``HydrodynamicROM``."""
    canonical = json.dumps(
        rom.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _summarize_rom(
    rom: HydrodynamicROM | None,
    *,
    revision: int = 0,
) -> ActiveROMSummary | None:
    """Return a compact metadata & content-digest summary for ``rom``, or ``None``."""
    if rom is None:
        return None
    return ActiveROMSummary(
        revision=revision,
        sha256_short=_rom_sha256_short(rom),
        format_version=rom.format_version,
        description=rom.description,
        t_n_pitch_s=rom.t_n_pitch_s,
        damping_zeta=rom.damping_zeta,
        period_min_s=float(rom.period_grid_s[0]),
        period_max_s=float(rom.period_grid_s[-1]),
        num_points=len(rom.period_grid_s),
    )


def _resolve_engine(requested: EngineName | None) -> EngineName:
    """Resolve effective compute engine, raising HTTP 503 if Mojo is requested but missing."""
    mojo_ready = is_mojo_available()
    if requested is None:
        return "mojo" if mojo_ready else "python"
    if requested == "mojo" and not mojo_ready:
        raise HTTPException(
            status_code=503,
            detail=(
                "Mojo AVX2 shared library (src/tribikos/tribikos_kernels.so) is not available. "
                "Build it via `make build-mojo` or select engine='python'."
            ),
        )
    return requested


def _build_forcing(
    config: SimulationConfig,
    dt_s: float,
    duration_s: float,
    custom_forcing: CustomForcingInput | None,
) -> DiurnalForcing:
    """Build or validate the base-SI ``DiurnalForcing`` arrays."""
    if custom_forcing is not None:
        return DiurnalForcing(
            time_s=np.ascontiguousarray(custom_forcing.time_s, dtype=_F8_LE),
            dni_w_m2=np.ascontiguousarray(custom_forcing.dni_w_m2, dtype=_F8_LE),
            dhi_w_m2=np.ascontiguousarray(custom_forcing.dhi_w_m2, dtype=_F8_LE),
            solar_zenith_rad=np.ascontiguousarray(
                custom_forcing.solar_zenith_rad, dtype=_F8_LE
            ),
        )
    return generate_diurnal_forcing(config, dt_s=dt_s, duration_s=duration_s)


def _resolve_wave_scalars(
    config: SimulationConfig,
    rom: HydrodynamicROM | None,
) -> tuple[float, float]:
    """Compute effective hull HTC and spar pitch amplitude and validate via FFI packer."""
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
    # Unified pre-solve validation (catches theta_max_rad > 0.785 rad cleanly as ValueError)
    config.to_params_f64(u_hull_eff=u_hull_eff, theta_max_rad=theta_max_rad)
    return u_hull_eff, theta_max_rad


def _status_label(code: SolverStatusCode) -> SolverStatusLabel:
    if code is SolverStatusCode.OK:
        return "OK"
    if code is SolverStatusCode.DORMANT_OR_BPE_CHOKED:
        return "DORMANT_OR_BPE_CHOKED"
    return "INFEASIBLE_OR_NONCONVERGED"


def _kg_to_liters(mass_kg: float) -> float:
    return (mass_kg / RHO_DISTILLATE_REF_KG_M3) * 1000.0


def _characteristic_thermal_tau_s(
    config: SimulationConfig,
    u_hull_eff: float,
) -> float:
    """Estimate Stage-1 thermal relaxation time constant ``tau_char`` [s]."""
    ua_loss = (
        config.u_win_w_m2_k * (config.aperture_area_m2 / config.concentration_ratio)
        + config.ua_shell_w_k
    )
    ua_max = max(
        config.u_wall_w_m2_k * config.a_wall_m2,
        u_hull_eff * config.a_hull_m2,
        ua_loss,
        1.0,
    )
    return (config.holdup_mass_1_kg * 3800.0) / ua_max


def _integrate_incident_aperture_energy_j(
    forcing: DiurnalForcing,
    aperture_area_m2: float,
    end_step_idx: int,
) -> float:
    """Integrate incident aperture solar energy [J] over ``[time_s[0], time_s[end_step_idx]]``.

    Matches the solver's piecewise-linear forcing interpolation to machine
    precision via breakpoint-split 16-point Gauss-Legendre quadrature (splitting
    interior roots of ``dni(u) = 0``, ``dhi(u) = 0``, and ``cos(zen(u)) = 0``).
    """
    if end_step_idx <= 0:
        return 0.0

    t = forcing.time_s[: end_step_idx + 1]
    dni = forcing.dni_w_m2[: end_step_idx + 1]
    dhi = forcing.dhi_w_m2[: end_step_idx + 1]
    zen = forcing.solar_zenith_rad[: end_step_idx + 1]

    dt = np.diff(t)
    dni0 = dni[:-1]
    dni1 = dni[1:]
    dhi0 = dhi[:-1]
    dhi1 = dhi[1:]
    zen0 = zen[:-1]
    zen1 = zen[1:]

    z_lo = np.minimum(zen0, zen1)
    z_hi = np.maximum(zen0, zen1)
    # Interior zeros of cos(z) occur at z = (m + 0.5) * pi with z_lo < z < z_hi
    m_lo = np.floor(z_lo / math.pi - 0.5) + 1.0
    m_hi = np.ceil(z_hi / math.pi - 0.5) - 1.0

    has_break = (
        (dni0 * dni1 < 0.0)
        | (dhi0 * dhi1 < 0.0)
        | (m_lo <= m_hi)
    )

    total_flux_time = 0.0

    smooth_mask = ~has_break
    if bool(np.any(smooth_mask)):
        dt_s = dt[smooth_mask]
        dni_a = dni0[smooth_mask, None]
        d_dni = (dni1[smooth_mask] - dni0[smooth_mask])[:, None]
        dhi_a = dhi0[smooth_mask, None]
        d_dhi = (dhi1[smooth_mask] - dhi0[smooth_mask])[:, None]
        zen_a = zen0[smooth_mask, None]
        d_zen = (zen1[smooth_mask] - zen0[smooth_mask])[:, None]

        dni_q = dni_a + d_dni * _GL16_U[None, :]
        dhi_q = dhi_a + d_dhi * _GL16_U[None, :]
        zen_q = zen_a + d_zen * _GL16_U[None, :]
        integrand = np.maximum(0.0, dni_q) * np.maximum(0.0, np.cos(zen_q)) + np.maximum(
            0.0, dhi_q
        )
        total_flux_time += float(np.sum(dt_s * (integrand @ _GL16_WT)))

    break_indices = np.flatnonzero(has_break)
    for k_np in break_indices:
        k = int(k_np)
        dt_k = float(dt[k])
        a_dni = float(dni0[k])
        b_dni = float(dni1[k])
        a_dhi = float(dhi0[k])
        b_dhi = float(dhi1[k])
        a_zen = float(zen0[k])
        b_zen = float(zen1[k])

        pts: list[float] = [0.0, 1.0]
        if a_dni * b_dni < 0.0:
            u_r = -a_dni / (b_dni - a_dni)
            if 0.0 < u_r < 1.0:
                pts.append(u_r)
        if a_dhi * b_dhi < 0.0:
            u_r = -a_dhi / (b_dhi - a_dhi)
            if 0.0 < u_r < 1.0:
                pts.append(u_r)
        d_zen_k = b_zen - a_zen
        if d_zen_k != 0.0 and m_lo[k] <= m_hi[k]:
            for m_int in range(int(m_lo[k]), int(m_hi[k]) + 1):
                u_c = ((m_int + 0.5) * math.pi - a_zen) / d_zen_k
                if 0.0 < u_c < 1.0:
                    pts.append(u_c)

        pts.sort()
        seg_sum = 0.0
        for idx_p in range(len(pts) - 1):
            u_a = pts[idx_p]
            u_b = pts[idx_p + 1]
            du = u_b - u_a
            if du <= 1.0e-15:
                continue
            u_nodes = u_a + du * _GL16_U
            dni_q = a_dni + (b_dni - a_dni) * u_nodes
            dhi_q = a_dhi + (b_dhi - a_dhi) * u_nodes
            zen_q = a_zen + d_zen_k * u_nodes
            vals = np.maximum(0.0, dni_q) * np.maximum(0.0, np.cos(zen_q)) + np.maximum(
                0.0, dhi_q
            )
            seg_sum += du * float(vals @ _GL16_WT)
        total_flux_time += dt_k * seg_sum

    return aperture_area_m2 * total_flux_time


def _subdivide_forcing_linear(
    forcing: DiurnalForcing,
    n_subs: NDArray[np.intp],
) -> DiurnalForcing:
    """Subdivide each forcing segment ``k`` into ``n_subs[k]`` exact linear subsegments."""
    total_segs = int(np.sum(n_subs))
    t_out = np.empty(total_segs + 1, dtype=_F8_LE)
    dni_out = np.empty(total_segs + 1, dtype=_F8_LE)
    dhi_out = np.empty(total_segs + 1, dtype=_F8_LE)
    zen_out = np.empty(total_segs + 1, dtype=_F8_LE)

    pos = 0
    for k in range(int(n_subs.shape[0])):
        ns = int(n_subs[k])
        u = np.arange(ns, dtype=_F8_LE) / float(ns)
        t_out[pos : pos + ns] = forcing.time_s[k] + u * (
            forcing.time_s[k + 1] - forcing.time_s[k]
        )
        dni_out[pos : pos + ns] = forcing.dni_w_m2[k] + u * (
            forcing.dni_w_m2[k + 1] - forcing.dni_w_m2[k]
        )
        dhi_out[pos : pos + ns] = forcing.dhi_w_m2[k] + u * (
            forcing.dhi_w_m2[k + 1] - forcing.dhi_w_m2[k]
        )
        zen_out[pos : pos + ns] = forcing.solar_zenith_rad[k] + u * (
            forcing.solar_zenith_rad[k + 1] - forcing.solar_zenith_rad[k]
        )
        pos += ns

    t_out[-1] = forcing.time_s[-1]
    dni_out[-1] = forcing.dni_w_m2[-1]
    dhi_out[-1] = forcing.dhi_w_m2[-1]
    zen_out[-1] = forcing.solar_zenith_rad[-1]

    return DiurnalForcing(
        time_s=t_out,
        dni_w_m2=dni_out,
        dhi_w_m2=dhi_out,
        solar_zenith_rad=zen_out,
    )


def _compute_mojo_exergy_loss_1_j(
    *,
    config: SimulationConfig,
    forcing: DiurnalForcing,
    result: DiurnalResult,
    u_hull_eff: float,
    rom: HydrodynamicROM | None,
    has_custom_forcing: bool,
    run_completed: bool,
) -> tuple[bool, float | None]:
    """Compute trajectory-accurate Stage-1 receiver loss exergy ``Xi_loss_1`` [J] for Mojo.

    Returns ``(available, value_j)``. On coarse output grids where ``max_dt``
    exceeds the Stage-1 thermal time scale, subdivides piecewise-linearly and
    re-samples via Mojo when ``total_fine_knots <= 12,000``; otherwise flags
    ``(False, None)`` rather than emitting a biased coarse trapezoid estimate.
    """
    if not run_completed:
        return False, None
    if result.summary.q_loss_1_total_j == 0.0:
        return True, 0.0

    tau_char = _characteristic_thermal_tau_s(config, u_hull_eff)
    dts = np.diff(forcing.time_s)
    max_dt = float(np.max(dts))
    target_dt = min(10.0, max(0.5, 0.10 * tau_char))

    needs_refinement = (has_custom_forcing and max_dt > target_dt) or (
        max_dt > min(60.0, 0.20 * tau_char)
    )
    if not needs_refinement:
        carnot = np.maximum(0.0, 1.0 - config.t_sea_k / result.t_k_1)
        return True, float(np.trapezoid(result.q_loss_1_w * carnot, forcing.time_s))

    n_subs = np.maximum(1, np.ceil(dts / target_dt).astype(np.intp))
    total_fine_knots = int(np.sum(n_subs)) + 1
    if total_fine_knots > _MAX_FINE_EXERGY_KNOTS:
        return False, None

    fine_forcing = _subdivide_forcing_linear(forcing, n_subs)
    fine_res = solve_diurnal_med_mojo(config, forcing=fine_forcing, rom=rom)
    if fine_res.summary.solver_status_code is SolverStatusCode.INFEASIBLE_OR_NONCONVERGED:
        return False, None

    carnot_fine = np.maximum(0.0, 1.0 - config.t_sea_k / fine_res.t_k_1)
    return True, float(np.trapezoid(fine_res.q_loss_1_w * carnot_fine, fine_forcing.time_s))


def _mask_after_failure(
    values: list[float],
    first_failed_step_index: int | None,
) -> list[float | None]:
    """Mask simulated series entries at ``k >= first_failed_step_index`` to ``None``."""
    if first_failed_step_index is None:
        return list(values)
    return [v if k < first_failed_step_index else None for k, v in enumerate(values)]


def _build_simulate_response(
    *,
    engine: EngineName,
    solve_time_ms: float,
    config: SimulationConfig,
    forcing: DiurnalForcing,
    result: DiurnalResult,
    u_hull_eff: float,
    theta_max_rad: float,
    rom: HydrodynamicROM | None,
    rom_revision: int,
    mojo_exergy_loss_1: tuple[bool, float | None] | None = None,
) -> SimulateResponse:
    """Assemble identical Tab 1 / Tab 2 / Tab 3 & Zone 3 response across Mojo and Python."""
    summary = result.summary
    stage_profiles = result.stage_profiles

    # --- Modeled horizon & explicit grid-sample boundary metadata ---
    horizon_duration_s = float(forcing.time_s[-1] - forcing.time_s[0])
    is_standard_24h = bool(abs(horizon_duration_s - 86400.0) <= 1.0e-3)
    day_scale = 86400.0 / horizon_duration_s

    step_status_int = [int(round(float(x))) for x in result.step_status_code]
    run_completed = bool(
        summary.solver_status_code is not SolverStatusCode.INFEASIBLE_OR_NONCONVERGED
    )
    if run_completed:
        last_valid_step_index: int | None = len(step_status_int) - 1
        last_t = float(forcing.time_s[last_valid_step_index])
        last_valid_time_s: float | None = last_t
        last_valid_time_hours: float | None = last_t / 3600.0
        first_failed_step_index: int | None = None
        first_failed_time_s: float | None = None
        first_failed_time_hours: float | None = None
        completed_duration_s: float | None = horizon_duration_s
    else:
        k_fail = next((k for k, st in enumerate(step_status_int) if st == -1), 0)
        first_failed_step_index = k_fail
        first_failed_time_s = float(forcing.time_s[k_fail])
        first_failed_time_hours = first_failed_time_s / 3600.0
        last_valid_step_index = (k_fail - 1) if k_fail > 0 else None
        if last_valid_step_index is not None:
            last_t = float(forcing.time_s[last_valid_step_index])
            last_valid_time_s = last_t
            last_valid_time_hours = last_t / 3600.0
        else:
            last_valid_time_s = None
            last_valid_time_hours = None
        completed_duration_s = None

    # --- Zone 1: KPIs (withhold all cumulative totals/rates/residuals on status == -1) ---
    run_wide_margin = summary.min_scaling_margin_k
    if last_valid_step_index is not None:
        sampled_margin: float | None = float(
            np.min(result.min_scaling_margin_k[: last_valid_step_index + 1])
        )
    else:
        sampled_margin = None
    scaling_status = classify_scaling_margin(run_wide_margin)
    limiting_stage_index = min(
        stage_profiles,
        key=lambda p: (p.min_scaling_margin_k, p.stage_index),
    ).stage_index
    alkaline_advisory = bool(
        summary.t_k_1_peak > T_CRIT_ALKALINE_K
        or any(p.t_k_peak > T_CRIT_ALKALINE_K for p in stage_profiles)
    )
    near_scaling_threshold = bool(
        run_completed
        and (abs(run_wide_margin) <= 0.15 or abs(run_wide_margin - 3.0) <= 0.15)
    )

    if run_completed:
        m_d_kg_val = summary.m_distillate_total_kg
        yield_l_val = _kg_to_liters(m_d_kg_val)
        spec_l_m2_val = yield_l_val / config.aperture_area_m2
        kpis = SimulationKPIs(
            is_partial=False,
            audit_passed=bool(
                summary.residual_water_mass < 1.0e-6
                and summary.residual_salt_mass < 1.0e-6
                and summary.residual_energy < 1.0e-5
            ),
            m_distillate_total_kg=m_d_kg_val,
            gor=summary.gor,
            t_k_1_peak=summary.t_k_1_peak,
            s_max_kg_kg=summary.s_max_kg_kg,
            q_solar_total_j=summary.q_solar_total_j,
            q_loss_1_total_j=summary.q_loss_1_total_j,
            q_hull_total_j=summary.q_hull_total_j,
            exergy_thermal_in_total_j=summary.exergy_thermal_in_total_j,
            residual_water_mass=summary.residual_water_mass,
            residual_salt_mass=summary.residual_salt_mass,
            residual_energy=summary.residual_energy,
            solver_status_code=int(summary.solver_status_code),
            solver_status_label=_status_label(summary.solver_status_code),
            ffi_abi_version_echo=summary.ffi_abi_version_echo,
            yield_liters=yield_l_val,
            specific_yield_l_m2=spec_l_m2_val,
            yield_liters_day=yield_l_val * day_scale,
            specific_yield_l_m2_day=spec_l_m2_val * day_scale,
            specific_thermal_energy_kwh_m3=(
                (summary.q_solar_total_j / 3.6e6) / (m_d_kg_val / RHO_DISTILLATE_REF_KG_M3)
                if m_d_kg_val > 1.0e-9
                else None
            ),
            t_1_peak_c=summary.t_k_1_peak - T_REF_K,
            s_max_g_kg=summary.s_max_kg_kg * 1000.0,
            scaling_status=scaling_status,
            run_wide_min_scaling_margin_k=run_wide_margin,
            sampled_min_scaling_margin_k=sampled_margin,
            limiting_stage_index=limiting_stage_index,
            alkaline_scale_advisory=alkaline_advisory,
            near_scaling_threshold=near_scaling_threshold,
        )
    else:
        kpis = SimulationKPIs(
            is_partial=True,
            audit_passed=None,
            m_distillate_total_kg=None,
            gor=None,
            t_k_1_peak=summary.t_k_1_peak,
            s_max_kg_kg=summary.s_max_kg_kg,
            q_solar_total_j=None,
            q_loss_1_total_j=None,
            q_hull_total_j=None,
            exergy_thermal_in_total_j=None,
            residual_water_mass=None,
            residual_salt_mass=None,
            residual_energy=None,
            solver_status_code=int(summary.solver_status_code),
            solver_status_label=_status_label(summary.solver_status_code),
            ffi_abi_version_echo=summary.ffi_abi_version_echo,
            yield_liters=None,
            specific_yield_l_m2=None,
            yield_liters_day=None,
            specific_yield_l_m2_day=None,
            specific_thermal_energy_kwh_m3=None,
            t_1_peak_c=summary.t_k_1_peak - T_REF_K,
            s_max_g_kg=summary.s_max_kg_kg * 1000.0,
            scaling_status=scaling_status,
            run_wide_min_scaling_margin_k=run_wide_margin,
            sampled_min_scaling_margin_k=sampled_margin,
            limiting_stage_index=limiting_stage_index,
            alkaline_scale_advisory=alkaline_advisory,
            near_scaling_threshold=False,
        )

    # --- Tab 1: Diurnal Dynamics (mask post-failure simulated channels to None) ---
    t_crit_hemi_series = [
        t_crit_hemihydrate_c(concentration_factor(float(s_val)))
        for s_val in result.s_1_kg_kg
    ]
    distillate_rate_l_hr = (
        (result.m_dot_distillate_total_kg_s / RHO_DISTILLATE_REF_KG_M3) * 1000.0 * 3600.0
    )
    diurnal = DiurnalTelemetry(
        time_s=forcing.time_s.tolist(),
        time_hours=(forcing.time_s / 3600.0).tolist(),
        dni_w_m2=forcing.dni_w_m2.tolist(),
        dhi_w_m2=forcing.dhi_w_m2.tolist(),
        solar_zenith_deg=np.degrees(forcing.solar_zenith_rad).tolist(),
        t_1_c=_mask_after_failure((result.t_k_1 - T_REF_K).tolist(), first_failed_step_index),
        t_crit_stage1_hemi_c=_mask_after_failure(t_crit_hemi_series, first_failed_step_index),
        t_crit_alkaline_c=T_CRIT_ALKALINE_K - T_REF_K,
        s_1_g_kg=_mask_after_failure(
            (result.s_1_kg_kg * 1000.0).tolist(), first_failed_step_index
        ),
        distillate_rate_l_hr=_mask_after_failure(
            distillate_rate_l_hr.tolist(), first_failed_step_index
        ),
        q_solar_w=_mask_after_failure(result.q_solar_w.tolist(), first_failed_step_index),
        q_loss_1_w=_mask_after_failure(result.q_loss_1_w.tolist(), first_failed_step_index),
        q_hull_w=_mask_after_failure(result.q_hull_w.tolist(), first_failed_step_index),
        sampled_min_scaling_margin_k_series=_mask_after_failure(
            result.min_scaling_margin_k.tolist(), first_failed_step_index
        ),
        step_status_code=step_status_int,
    )

    # --- Tab 2: Peak-Production Snapshot Stage Cascade Waterfall ---
    # Populate ALL snapshot temperatures/BPE/salinity/fluxes directly from peak_cas
    # at a single valid saved sample k_peak, withholding per-stage totals on status == -1.
    if not run_completed and last_valid_step_index is None:
        stage_waterfall = StageCascadeWaterfall(
            is_partial=True,
            k_peak=None,
            t_peak_s=None,
            t_peak_hours=None,
            a_wall_m2=config.a_wall_m2,
            a_hull_m2=config.a_hull_m2,
            u_wall_w_m2_k=config.u_wall_w_m2_k,
            u_hull_eff_w_m2_k=u_hull_eff,
            q_hull_peak_w=None,
            reference_heat_flux_w_m2=_REFERENCE_HEAT_FLUX_W_M2,
            stages=[],
        )
    else:
        valid_end = (
            len(step_status_int)
            if run_completed
            else (last_valid_step_index + 1 if last_valid_step_index is not None else 1)
        )
        m_dot_valid = result.m_dot_distillate_total_kg_s[:valid_end]
        if float(np.max(m_dot_valid)) > 0.0:
            k_peak = int(np.argmax(m_dot_valid))
        else:
            k_peak = int(np.argmax(result.t_k_1[:valid_end]))
        t_peak_s = float(forcing.time_s[k_peak])
        t_peak_hours = t_peak_s / 3600.0

        # Single <0.05 ms cascade snapshot evaluation at t_peak_s
        peak_cas = solve_med_cascade(
            t_k_1=float(result.t_k_1[k_peak]),
            s_1=float(result.s_1_kg_kg[k_peak]),
            n_stages=config.n_stages,
            u_wall_w_m2_k=config.u_wall_w_m2_k,
            a_wall_m2=config.a_wall_m2,
            u_hull_w_m2_k=u_hull_eff,
            a_hull_m2=config.a_hull_m2,
            t_sea_k=config.t_sea_k,
            s_sea=config.s_sea_kg_kg,
            recovery_ratio=config.recovery_ratio,
        )

        n_stages = config.n_stages
        waterfall_items: list[StageWaterfallItem] = []
        for idx, profile in enumerate(stage_profiles):
            is_last = idx == n_stages - 1
            t_k_snap = float(peak_cas.t_k_stages[idx])
            t_v_snap = float(peak_cas.t_v_stages[idx])
            bpe_snap = float(peak_cas.bpe_stages_k[idx])
            s_snap = float(peak_cas.s_stages_kg_kg[idx])

            q_wall_in = 0.0 if idx == 0 else float(peak_cas.q_wall_stages_w[idx])
            q_cond_out = (
                float(peak_cas.q_hull_w)
                if is_last
                else float(peak_cas.q_wall_stages_w[idx + 1])
            )
            prescribed_area = config.a_hull_m2 if is_last else config.a_wall_m2
            peak_wall_flux = (q_wall_in / config.a_wall_m2) if idx > 0 else 0.0
            peak_cond_out_flux = q_cond_out / prescribed_area
            equiv_area_10kw = q_cond_out / _REFERENCE_HEAT_FLUX_W_M2

            snap_scaling = evaluate_stage_scaling(
                t_k_snap,
                s_snap,
                is_volumetric_stage1=(idx == 0),
            )
            if run_completed:
                stage_md_kg: float | None = profile.m_distillate_kg
                stage_yield_l_val = _kg_to_liters(profile.m_distillate_kg)
                stage_yield_l: float | None = stage_yield_l_val
                stage_yield_l_day: float | None = stage_yield_l_val * day_scale
            else:
                stage_md_kg = None
                stage_yield_l = None
                stage_yield_l_day = None

            waterfall_items.append(
                StageWaterfallItem(
                    stage_index=profile.stage_index,
                    t_k_peak=t_k_snap,
                    t_c_peak=t_k_snap - T_REF_K,
                    t_v_k_peak=t_v_snap,
                    t_v_c_peak=t_v_snap - T_REF_K,
                    bpe_peak_k=bpe_snap,
                    salinity_peak_kg_kg=s_snap,
                    salinity_peak_g_kg=s_snap * 1000.0,
                    t_crit_peak_c=snap_scaling.t_crit_k - T_REF_K,
                    run_wide_min_scaling_margin_k=profile.min_scaling_margin_k,
                    stage_scaling_status=classify_scaling_margin(
                        profile.min_scaling_margin_k
                    ),
                    alkaline_scale_advisory=bool(t_k_snap > T_CRIT_ALKALINE_K),
                    m_distillate_kg=stage_md_kg,
                    yield_liters=stage_yield_l,
                    yield_liters_day=stage_yield_l_day,
                    q_wall_in_peak_w=q_wall_in,
                    q_condense_out_peak_w=q_cond_out,
                    prescribed_area_m2=prescribed_area,
                    condenser_surface="hull_condenser" if is_last else "interstage_wall",
                    peak_wall_heat_flux_w_m2=peak_wall_flux,
                    peak_condense_out_heat_flux_w_m2=peak_cond_out_flux,
                    equiv_area_at_10kw_m2=equiv_area_10kw,
                )
            )

        stage_waterfall = StageCascadeWaterfall(
            is_partial=not run_completed,
            k_peak=k_peak,
            t_peak_s=t_peak_s,
            t_peak_hours=t_peak_hours,
            a_wall_m2=config.a_wall_m2,
            a_hull_m2=config.a_hull_m2,
            u_wall_w_m2_k=config.u_wall_w_m2_k,
            u_hull_eff_w_m2_k=u_hull_eff,
            q_hull_peak_w=float(peak_cas.q_hull_w),
            reference_heat_flux_w_m2=_REFERENCE_HEAT_FLUX_W_M2,
            stages=waterfall_items,
        )

    # --- Tab 3: Closed First-Law Split & Scoped Second-Law Diagnostics ---
    w_min_sep = w_min_separation_j_kg(
        config.t_sea_k, config.s_sea_kg_kg, config.recovery_ratio
    )
    if not run_completed:
        # Withhold all partial integrals & derived balances identically across Mojo & Python
        energy_exergy = EnergyExergyBreakdown(
            is_partial=True,
            energy_balance_closed=False,
            exergy_loss_1_available=False,
            e_ap_inc_j=None,
            e_loss_opt_j=None,
            q_solar_total_j=None,
            q_loss_1_total_j=None,
            q_hull_total_j=None,
            delta_h_streams_net_j=None,
            delta_h_1_j=None,
            exergy_thermal_in_j=None,
            exergy_loss_1_j=None,
            w_min_sep_j_kg=w_min_sep,
            w_rev_bench_j=None,
            exergy_unalloc_j=None,
        )
    elif result.diagnostics is not None:
        diag = result.diagnostics
        energy_exergy = EnergyExergyBreakdown(
            is_partial=False,
            energy_balance_closed=True,
            exergy_loss_1_available=True,
            e_ap_inc_j=diag.e_ap_inc_j,
            e_loss_opt_j=diag.e_loss_opt_j,
            q_solar_total_j=summary.q_solar_total_j,
            q_loss_1_total_j=summary.q_loss_1_total_j,
            q_hull_total_j=summary.q_hull_total_j,
            delta_h_streams_net_j=diag.delta_h_streams_net_j,
            delta_h_1_j=diag.delta_h_1_j,
            exergy_thermal_in_j=diag.exergy_thermal_in_j,
            exergy_loss_1_j=diag.exergy_loss_1_j,
            w_min_sep_j_kg=w_min_sep,
            w_rev_bench_j=diag.w_rev_bench_j,
            exergy_unalloc_j=diag.exergy_unalloc_j,
        )
    else:
        end_idx = len(step_status_int) - 1
        e_ap_inc_j = _integrate_incident_aperture_energy_j(
            forcing, config.aperture_area_m2, end_idx
        )
        e_loss_opt_j = e_ap_inc_j - summary.q_solar_total_j

        h_start = h_sw(float(result.t_k_1[0]), float(result.s_1_kg_kg[0]))
        h_end = h_sw(float(result.t_k_1[end_idx]), float(result.s_1_kg_kg[end_idx]))
        delta_h_1_j = config.holdup_mass_1_kg * (h_end - h_start)
        delta_h_streams_net_j = (
            summary.q_solar_total_j
            - summary.q_loss_1_total_j
            - summary.q_hull_total_j
            - delta_h_1_j
        )

        exergy_thermal_in_j = summary.exergy_thermal_in_total_j
        w_rev_bench_j = summary.m_distillate_total_kg * w_min_sep
        if mojo_exergy_loss_1 is not None:
            xi_loss_avail, xi_loss_val = mojo_exergy_loss_1
        else:
            xi_loss_avail, xi_loss_val = False, None

        if xi_loss_avail and xi_loss_val is not None:
            xi_unalloc_val: float | None = (
                exergy_thermal_in_j - xi_loss_val - w_rev_bench_j
            )
        else:
            xi_unalloc_val = None

        energy_exergy = EnergyExergyBreakdown(
            is_partial=False,
            energy_balance_closed=True,
            exergy_loss_1_available=xi_loss_avail,
            e_ap_inc_j=e_ap_inc_j,
            e_loss_opt_j=e_loss_opt_j,
            q_solar_total_j=summary.q_solar_total_j,
            q_loss_1_total_j=summary.q_loss_1_total_j,
            q_hull_total_j=summary.q_hull_total_j,
            delta_h_streams_net_j=delta_h_streams_net_j,
            delta_h_1_j=delta_h_1_j,
            exergy_thermal_in_j=exergy_thermal_in_j,
            exergy_loss_1_j=xi_loss_val,
            w_min_sep_j_kg=w_min_sep,
            w_rev_bench_j=w_rev_bench_j,
            exergy_unalloc_j=xi_unalloc_val,
        )

    # --- Zone 3: Optics & Wave Telemetry (explicit noon / min-zenith reference) ---
    theta_accept_rad = acceptance_half_angle_rad(config.concentration_ratio)
    k_opt_ref = int(np.argmin(forcing.solar_zenith_rad))
    ref_time_s = float(forcing.time_s[k_opt_ref])
    ref_time_hours = ref_time_s / 3600.0
    reference_label = (
        "Solar Noon"
        if (is_standard_24h and abs(ref_time_hours - 12.0) <= 0.25)
        else f"Min-Zenith Ref ({ref_time_hours:.2f} h)"
    )
    ref_zenith_rad = max(0.0, float(forcing.solar_zenith_rad[k_opt_ref]))
    pointing_bias_rad = (
        0.0
        if config.optical_tracking_mode is OpticalTrackingMode.DIURNAL_TRACKING
        else ref_zenith_rad
    )
    pointing_error_min_rad = max(0.0, pointing_bias_rad - theta_max_rad)
    pointing_error_max_rad = pointing_bias_rad + theta_max_rad

    if pointing_error_max_rad <= theta_accept_rad + 1.0e-12:
        alignment_regime: CenterRayAlignmentRegime = "ALWAYS_INSIDE_CONE"
    elif pointing_error_min_rad <= theta_accept_rad + 1.0e-12:
        alignment_regime = "SOMETIMES_INSIDE_CONE"
    else:
        alignment_regime = "OUTSIDE_CONE_THROUGHOUT"

    wave_capture_noon = wave_averaged_capture(
        concentration_ratio=config.concentration_ratio,
        theta_max_rad=theta_max_rad,
        theta_bias_rad=pointing_bias_rad,
        sigma_beam_rad=config.sigma_beam_rad,
    )
    optics_wave = OpticsWaveTelemetry(
        u_hull_eff_w_m2_k=u_hull_eff,
        theta_accept_rad=theta_accept_rad,
        theta_accept_deg=math.degrees(theta_accept_rad),
        theta_max_rad=theta_max_rad,
        theta_max_deg=math.degrees(theta_max_rad),
        reference_time_s=ref_time_s,
        reference_time_hours=ref_time_hours,
        reference_label=reference_label,
        reference_solar_zenith_rad=ref_zenith_rad,
        reference_solar_zenith_deg=math.degrees(ref_zenith_rad),
        pointing_bias_rad=pointing_bias_rad,
        pointing_bias_deg=math.degrees(pointing_bias_rad),
        pointing_error_min_rad=pointing_error_min_rad,
        pointing_error_min_deg=math.degrees(pointing_error_min_rad),
        pointing_error_max_rad=pointing_error_max_rad,
        pointing_error_max_deg=math.degrees(pointing_error_max_rad),
        center_ray_alignment_regime=alignment_regime,
        wave_averaged_capture_noon=wave_capture_noon,
        focal_spill_warning=bool(alignment_regime != "ALWAYS_INSIDE_CONE"),
        active_rom_summary=_summarize_rom(rom, revision=rom_revision),
    )

    return SimulateResponse(
        engine=engine,
        solve_time_ms=solve_time_ms,
        horizon_duration_s=horizon_duration_s,
        completed_duration_s=completed_duration_s,
        is_standard_24h=is_standard_24h,
        run_completed=run_completed,
        last_valid_step_index=last_valid_step_index,
        last_valid_time_s=last_valid_time_s,
        last_valid_time_hours=last_valid_time_hours,
        first_failed_step_index=first_failed_step_index,
        first_failed_time_s=first_failed_time_s,
        first_failed_time_hours=first_failed_time_hours,
        config=config,
        kpis=kpis,
        diurnal=diurnal,
        stage_waterfall=stage_waterfall,
        energy_exergy=energy_exergy,
        optics_wave=optics_wave,
    )


def _run_simulate_sync(
    req: SimulateRequestWithFeasibility,
    engine: EngineName,
    effective_rom: HydrodynamicROM | None,
    rom_revision: int,
) -> SimulateResponseWithFeasibility:
    """Synchronous compute body executed in the Starlette threadpool under single-flight cap."""
    u_hull_eff, theta_max_rad = _resolve_wave_scalars(req.config, effective_rom)
    forcing = _build_forcing(req.config, req.dt_s, req.duration_s, req.forcing)

    with _SIMULATE_SEMAPHORE:
        t0 = time.perf_counter()
        if engine == "mojo":
            result = solve_diurnal_med_mojo(req.config, forcing=forcing, rom=effective_rom)
            run_completed = bool(
                result.summary.solver_status_code
                is not SolverStatusCode.INFEASIBLE_OR_NONCONVERGED
            )
            mojo_xi_loss: tuple[bool, float | None] | None = _compute_mojo_exergy_loss_1_j(
                config=req.config,
                forcing=forcing,
                result=result,
                u_hull_eff=u_hull_eff,
                rom=effective_rom,
                has_custom_forcing=req.forcing is not None,
                run_completed=run_completed,
            )
        else:
            # Strictly adaptive RK45 (never rk4_substep) for alert-boundary fidelity
            result = solve_diurnal_med_python(
                req.config,
                forcing=forcing,
                rom=effective_rom,
                integrator="rk45",
            )
            mojo_xi_loss = None
        solve_time_ms = (time.perf_counter() - t0) * 1000.0

    base_resp = _build_simulate_response(
        engine=engine,
        solve_time_ms=solve_time_ms,
        config=req.config,
        forcing=forcing,
        result=result,
        u_hull_eff=u_hull_eff,
        theta_max_rad=theta_max_rad,
        rom=effective_rom,
        rom_revision=rom_revision,
        mojo_exergy_loss_1=mojo_xi_loss,
    )
    waterfall = base_resp.stage_waterfall
    snapshot_vapor_temps: list[float] | None = (
        [st.t_v_k_peak for st in waterfall.stages]
        if (
            base_resp.run_completed
            and not waterfall.is_partial
            and base_resp.kpis.solver_status_code == int(SolverStatusCode.OK)
            and len(waterfall.stages) == req.config.n_stages
            and req.config.n_stages >= 2
        )
        else None
    )
    physical_feasibility = _evaluate_feasibility_response(
        req.config,
        req.feasibility_options,
        stage_vapor_temps_k=snapshot_vapor_temps,
    )
    return SimulateResponseWithFeasibility(
        **base_resp.model_dump(),
        physical_feasibility=physical_feasibility,
    )


def _run_sweep_sync(
    req: SweepRequestWithFeasibility,
    engine: EngineName,
    effective_rom: HydrodynamicROM | None,
    rom_revision: int,
) -> SweepResponseWithFeasibility:
    """Synchronous 2D tradespace sweep guarded by the process-wide ``_SWEEP_SEMAPHORE``."""
    _resolve_wave_scalars(req.config, effective_rom)
    forcing = _build_forcing(req.config, req.dt_s, req.duration_s, req.forcing)
    horizon_duration_s = float(forcing.time_s[-1] - forcing.time_s[0])
    is_standard_24h = bool(abs(horizon_duration_s - 86400.0) <= 1.0e-3)
    day_scale = 86400.0 / horizon_duration_s

    workers_used = (
        max(1, min(req.num_workers, PHYSICAL_CORES_DEFAULT))
        if engine == "mojo"
        else 1
    )

    with _SWEEP_SEMAPHORE:
        t0 = time.perf_counter()
        if engine == "mojo":
            grid = sweep_tradespace_2d_mojo(
                req.config,
                req.stages,
                req.concentrations,
                forcing=forcing,
                rom=effective_rom,
                num_workers=workers_used,
            )
        else:
            # Strictly adaptive RK45 (never rk4_substep) for alert-boundary fidelity
            grid = sweep_tradespace_2d_python(
                req.config,
                req.stages,
                req.concentrations,
                forcing=forcing,
                rom=effective_rom,
                integrator="rk45",
            )
        solve_time_ms = (time.perf_counter() - t0) * 1000.0

    m_dist_plane = grid[int(SweepPlaneIdx.M_DISTILLATE_KG)]
    gor_plane = grid[int(SweepPlaneIdx.GOR)]
    t_k_1_peak_plane = grid[int(SweepPlaneIdx.T_K_1_PEAK)]
    margin_plane = grid[int(SweepPlaneIdx.MIN_SCALING_MARGIN_K)]
    status_plane = grid[int(SweepPlaneIdx.CELL_STATUS_CODE)]

    n_rows, n_cols = m_dist_plane.shape
    a_ap = req.config.aperture_area_m2
    infeasible_code = int(SolverStatusCode.INFEASIBLE_OR_NONCONVERGED)
    infeasible_cell_count = 0

    m_dist_out: list[list[float | None]] = []
    gor_out: list[list[float | None]] = []
    t_k_out: list[list[float | None]] = []
    margin_out: list[list[float | None]] = []
    status_out: list[list[int]] = []
    yield_l_out: list[list[float | None]] = []
    spec_l_m2_out: list[list[float | None]] = []
    yield_l_day_out: list[list[float | None]] = []
    spec_l_m2_day_out: list[list[float | None]] = []
    t_c_out: list[list[float | None]] = []
    phys_verdict_out: list[list[FeasibilityVerdict]] = []
    phys_spare_out: list[list[float | None]] = []

    assumptions = _build_packaging_assumptions(req.feasibility_options)

    for i in range(n_rows):
        row_m: list[float | None] = []
        row_gor: list[float | None] = []
        row_tk: list[float | None] = []
        row_margin: list[float | None] = []
        row_st: list[int] = []
        row_yl: list[float | None] = []
        row_syl: list[float | None] = []
        row_yld: list[float | None] = []
        row_syld: list[float | None] = []
        row_tc: list[float | None] = []
        row_pv: list[FeasibilityVerdict] = []
        row_ps: list[float | None] = []
        st_n = req.stages[i]

        for j in range(n_cols):
            st_ij = int(round(float(status_plane[i, j])))
            row_st.append(st_ij)
            if st_ij == infeasible_code:
                infeasible_cell_count += 1
                row_m.append(None)
                row_gor.append(None)
                row_tk.append(None)
                row_margin.append(None)
                row_yl.append(None)
                row_syl.append(None)
                row_yld.append(None)
                row_syld.append(None)
                row_tc.append(None)
            else:
                m_kg = float(m_dist_plane[i, j])
                y_l = _kg_to_liters(m_kg)
                sy_l = y_l / a_ap
                tk_val = float(t_k_1_peak_plane[i, j])
                row_m.append(m_kg)
                row_gor.append(float(gor_plane[i, j]))
                row_tk.append(tk_val)
                row_margin.append(float(margin_plane[i, j]))
                row_yl.append(y_l)
                row_syl.append(sy_l)
                row_yld.append(y_l * day_scale)
                row_syld.append(sy_l * day_scale)
                row_tc.append(tk_val - T_REF_K)

            cell_cfg = req.config.model_copy(
                update={
                    "n_stages": st_n,
                    "concentration_ratio": float(req.concentrations[j]),
                }
            )
            cell_rep = evaluate_physical_feasibility(cell_cfg, assumptions=assumptions)
            row_pv.append(cell_rep.overall_verdict)
            row_ps.append(
                None
                if cell_rep.missing_inputs
                else float(cell_rep.spar_spare_height_m.nominal)
            )

        m_dist_out.append(row_m)
        gor_out.append(row_gor)
        t_k_out.append(row_tk)
        margin_out.append(row_margin)
        status_out.append(row_st)
        yield_l_out.append(row_yl)
        spec_l_m2_out.append(row_syl)
        yield_l_day_out.append(row_yld)
        spec_l_m2_day_out.append(row_syld)
        t_c_out.append(row_tc)
        phys_verdict_out.append(row_pv)
        phys_spare_out.append(row_ps)

    return SweepResponseWithFeasibility(
        engine=engine,
        solve_time_ms=solve_time_ms,
        num_workers_used=workers_used,
        grid_cells=len(req.stages) * len(req.concentrations),
        horizon_duration_s=horizon_duration_s,
        is_standard_24h=is_standard_24h,
        infeasible_cell_count=infeasible_cell_count,
        stages=list(req.stages),
        concentrations=[float(c) for c in req.concentrations],
        aperture_area_m2=a_ap,
        m_distillate_kg=m_dist_out,
        gor=gor_out,
        t_k_1_peak=t_k_out,
        min_scaling_margin_k=margin_out,
        cell_status_code=status_out,
        yield_liters=yield_l_out,
        specific_yield_l_m2=spec_l_m2_out,
        yield_liters_day=yield_l_day_out,
        specific_yield_l_m2_day=spec_l_m2_day_out,
        t_1_peak_c=t_c_out,
        active_rom_summary=_summarize_rom(effective_rom, revision=rom_revision),
        physical_feasibility_verdict=phys_verdict_out,
        physical_spare_height_nominal_m=phys_spare_out,
    )


def _default_web_dist_dir() -> Path:
    """Return the built frontend SPA directory ``<repo>/web/dist``."""
    return Path(__file__).resolve().parents[3] / "web" / "dist"


def create_app(*, web_dist_dir: Path | None = None) -> FastAPI:
    """Construct and configure the Tribikos FastAPI application."""
    application = FastAPI(
        title="Tribikos — Solar-Concentrating MED Buoy Workbench API",
        version=__version__,
        description=(
            "Multi-physics & Mojo 1.3+ AVX2 simulation API for a solar-concentrating "
            "MED desalination buoy. Copyright 2026 Varun Pramanik (Apache-2.0)."
        ),
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=_CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    rom_store = _ROMStore()
    simulate_async_sem = asyncio.Semaphore(1)
    application.state.rom_store = rom_store
    application.state.simulate_async_sem = simulate_async_sem

    @application.get("/api/health", response_model=HealthResponse)
    async def get_health() -> HealthResponse:
        mojo_ready = is_mojo_available()
        active_rom, rom_rev = rom_store.get_with_revision()
        return HealthResponse(
            status="ok",
            mojo_available=mojo_ready,
            default_engine="mojo" if mojo_ready else "python",
            physical_cores_default=PHYSICAL_CORES_DEFAULT,
            ffi_abi_version=FFI_ABI_VERSION,
            version=__version__,
            author=__author__,
            active_rom=_summarize_rom(active_rom, revision=rom_rev),
        )

    @application.get("/api/presets", response_model=PresetsResponse)
    async def get_presets() -> PresetsResponse:
        items = [
            PresetItem(
                id=preset_id,
                label=PRESET_LABELS[preset_id],
                description=_PRESET_DESCRIPTIONS[preset_id],
                config=PRESET_CONFIGS[preset_id],
            )
            for preset_id in _PRESET_ORDER
        ]
        return PresetsResponse(presets=items)

    @application.get("/api/rom", response_model=ROMStatusResponse)
    async def get_rom() -> ROMStatusResponse:
        active, rom_rev = rom_store.get_with_revision()
        return ROMStatusResponse(
            active=active is not None,
            summary=_summarize_rom(active, revision=rom_rev),
            rom=active,
        )

    @application.post("/api/rom", response_model=ROMStatusResponse)
    async def post_rom(rom: HydrodynamicROM) -> ROMStatusResponse:
        stored, rom_rev = rom_store.set(rom)
        return ROMStatusResponse(
            active=True,
            summary=_summarize_rom(stored, revision=rom_rev),
            rom=stored,
        )

    @application.delete("/api/rom", response_model=ROMStatusResponse)
    async def delete_rom() -> ROMStatusResponse:
        rom_store.clear()
        return ROMStatusResponse(active=False, summary=None, rom=None)

    @application.post("/api/feasibility", response_model=PhysicalFeasibilityResponse)
    async def post_feasibility(req: FeasibilityRequest) -> PhysicalFeasibilityResponse:
        # Runs directly in threadpool without locking _SIMULATE_SEMAPHORE or _SWEEP_SEMAPHORE
        # so packaging/ballast edits never block or mutate an active 24-hr thermal solve.
        try:
            return await run_in_threadpool(
                _evaluate_feasibility_response,
                req.config,
                req.options,
                stage_vapor_temps_k=req.stage_vapor_temps_k,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.post("/api/simulate", response_model=SimulateResponseWithFeasibility)
    async def post_simulate(
        raw_request: Request,
        req: SimulateRequestWithFeasibility,
    ) -> SimulateResponseWithFeasibility:
        engine = _resolve_engine(req.engine)
        if req.rom is not None:
            effective_rom: HydrodynamicROM | None = req.rom
            rom_revision = 0
        else:
            effective_rom, rom_revision = rom_store.get_with_revision()

        async with simulate_async_sem:
            if await raw_request.is_disconnected():
                raise HTTPException(
                    status_code=499,
                    detail="Client disconnected before solve started",
                )
            try:
                return await run_in_threadpool(
                    _run_simulate_sync, req, engine, effective_rom, rom_revision
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.post("/api/sweep", response_model=SweepResponseWithFeasibility)
    async def post_sweep(req: SweepRequestWithFeasibility) -> SweepResponseWithFeasibility:
        engine = _resolve_engine(req.engine)
        if req.rom is not None:
            effective_rom: HydrodynamicROM | None = req.rom
            rom_revision = 0
        else:
            effective_rom, rom_revision = rom_store.get_with_revision()

        try:
            return await run_in_threadpool(
                _run_sweep_sync, req, engine, effective_rom, rom_revision
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Automatically serve built Vite SPA when web/dist/index.html is present
    # (mounted last so /api/* routes always take strict precedence).
    dist_dir = web_dist_dir if web_dist_dir is not None else _default_web_dist_dir()
    if (dist_dir / "index.html").is_file():
        application.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="spa")

    return application


app: FastAPI = create_app()


__all__ = [
    "_SIMULATE_SEMAPHORE",
    "_SWEEP_SEMAPHORE",
    "UncertaintyMode",
    "UnknownPackagingInput",
    "FeasibilityOptions",
    "FeasibilityRequest",
    "UncertainScalarModel",
    "CheckVerdictModel",
    "SparHullGeometryModel",
    "HullHydrostaticsModel",
    "M4HydrostaticFixtureModel",
    "AreaComparisonModel",
    "ComponentMassEntryModel",
    "MassBudgetSummaryModel",
    "StabilitySummaryModel",
    "ScaleSectionBlockModel",
    "ScaleSectionGeometryModel",
    "SealHydraulicsAdvisoryModel",
    "UncertaintySensitivityModel",
    "PhysicalFeasibilityResponse",
    "SimulateRequestWithFeasibility",
    "SimulateResponseWithFeasibility",
    "SweepRequestWithFeasibility",
    "SweepResponseWithFeasibility",
    "create_app",
    "app",
]
