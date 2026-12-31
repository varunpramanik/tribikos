"""Pydantic v2 HTTP request and response schemas for the Tribikos FastAPI service.

Enforces strict finiteness (zero ``NaN`` / ``Infinity`` across all payloads),
preserves exact base-SI fields, and performs the single-boundary SI -> display
unit conversion (``kg -> L`` via ``RHO_DISTILLATE_REF_KG_M3 = 998.2336``)
exclusively at this API serialization boundary.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tribikos import PHYSICAL_CORES_DEFAULT
from tribikos.physics.presets import get_preset
from tribikos.schemas import (
    MAX_STAGES,
    RHO_DISTILLATE_REF_KG_M3,
    HydrodynamicROM,
    ScalingStatus,
    SimulationConfig,
)

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
EngineName = Literal["mojo", "python"]
SolverStatusLabel = Literal[
    "INFEASIBLE_OR_NONCONVERGED",
    "OK",
    "DORMANT_OR_BPE_CHOKED",
]
CenterRayAlignmentRegime = Literal[
    "ALWAYS_INSIDE_CONE",
    "SOMETIMES_INSIDE_CONE",
    "OUTSIDE_CONE_THROUGHOUT",
]

MAX_SWEEP_CELLS: int = 400


class ActiveROMSummary(BaseModel):
    """Metadata summary of the active drop-in hydrodynamic pitch-RAO table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    revision: int = Field(..., ge=0)
    sha256_short: str = Field(..., min_length=16, max_length=16)
    format_version: int
    description: str
    t_n_pitch_s: FiniteFloat
    damping_zeta: FiniteFloat
    period_min_s: FiniteFloat
    period_max_s: FiniteFloat
    num_points: int


class ROMStatusResponse(BaseModel):
    """Response payload for ``GET/POST/DELETE /api/rom``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    active: bool
    summary: ActiveROMSummary | None = None
    rom: HydrodynamicROM | None = None


class HealthResponse(BaseModel):
    """Response payload for ``GET /api/health``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["ok"] = "ok"
    mojo_available: bool
    default_engine: EngineName
    physical_cores_default: int
    ffi_abi_version: int
    version: str
    author: str
    active_rom: ActiveROMSummary | None = None


class PresetItem(BaseModel):
    """Single frozen scenario preset entry returned by ``GET /api/presets``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    label: str
    description: str
    config: SimulationConfig


class PresetsResponse(BaseModel):
    """Response payload for ``GET /api/presets``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    presets: list[PresetItem]


class CustomForcingInput(BaseModel):
    """Optional caller-supplied discrete base-SI solar forcing grid."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    time_s: list[FiniteFloat] = Field(..., min_length=2)
    dni_w_m2: list[FiniteFloat] = Field(..., min_length=2)
    dhi_w_m2: list[FiniteFloat] = Field(..., min_length=2)
    solar_zenith_rad: list[FiniteFloat] = Field(..., min_length=2)

    @model_validator(mode="after")
    def _validate_equal_lengths(self) -> CustomForcingInput:
        n = len(self.time_s)
        if not (
            len(self.dni_w_m2) == n
            and len(self.dhi_w_m2) == n
            and len(self.solar_zenith_rad) == n
        ):
            raise ValueError(
                "Custom forcing arrays (time_s, dni_w_m2, dhi_w_m2, solar_zenith_rad) "
                "must all have identical lengths"
            )
        return self


class SimulateRequest(BaseModel):
    """Request body for ``POST /api/simulate``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config: SimulationConfig = Field(
        default_factory=lambda: get_preset("san_diego_clear_summer")
    )
    engine: EngineName | None = None
    dt_s: FiniteFloat = Field(default=60.0, gt=0.0, le=3600.0)
    duration_s: FiniteFloat = Field(default=86400.0, gt=0.0, le=604800.0)
    rom: HydrodynamicROM | None = None
    forcing: CustomForcingInput | None = None


class SimulationKPIs(BaseModel):
    """Zone 1 KPI summary combining base-SI ground truth and display units.

    When ``is_partial`` is ``True`` (``solver_status_code == -1``), all
    cumulative totals, rates, ratios, and conservation residuals are withheld
    as ``None`` while pre-halt trajectory extrema and status flags remain.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Completion & conservation verdict
    is_partial: bool
    audit_passed: bool | None

    # Base-SI cumulative totals & residuals (withheld as None on status == -1)
    m_distillate_total_kg: FiniteFloat | None
    gor: FiniteFloat | None
    t_k_1_peak: FiniteFloat
    s_max_kg_kg: FiniteFloat
    q_solar_total_j: FiniteFloat | None
    q_loss_1_total_j: FiniteFloat | None
    q_hull_total_j: FiniteFloat | None
    exergy_thermal_in_total_j: FiniteFloat | None
    residual_water_mass: FiniteFloat | None
    residual_salt_mass: FiniteFloat | None
    residual_energy: FiniteFloat | None
    solver_status_code: int
    solver_status_label: SolverStatusLabel
    ffi_abi_version_echo: int

    # Single-boundary display-unit conversions (RHO_DISTILLATE_REF_KG_M3 = 998.2336)
    yield_liters: FiniteFloat | None
    specific_yield_l_m2: FiniteFloat | None
    yield_liters_day: FiniteFloat | None
    specific_yield_l_m2_day: FiniteFloat | None
    specific_thermal_energy_kwh_m3: FiniteFloat | None
    t_1_peak_c: FiniteFloat
    s_max_g_kg: FiniteFloat

    # Astra run-wide scaling safety diagnostics
    scaling_status: ScalingStatus
    run_wide_min_scaling_margin_k: FiniteFloat
    sampled_min_scaling_margin_k: FiniteFloat | None
    limiting_stage_index: int = Field(..., ge=1, le=MAX_STAGES)
    alkaline_scale_advisory: bool
    near_scaling_threshold: bool


class DiurnalTelemetry(BaseModel):
    """Tab 1 — Diurnal dynamics time-series payload.

    Simulated channels mask post-failure indices (``k >= first_failed_step_index``)
    to ``None`` when ``run_completed`` is ``False``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    time_s: list[FiniteFloat]
    time_hours: list[FiniteFloat]
    dni_w_m2: list[FiniteFloat]
    dhi_w_m2: list[FiniteFloat]
    solar_zenith_deg: list[FiniteFloat]
    t_1_c: list[FiniteFloat | None]
    t_crit_stage1_hemi_c: list[FiniteFloat | None]
    t_crit_alkaline_c: FiniteFloat
    s_1_g_kg: list[FiniteFloat | None]
    distillate_rate_l_hr: list[FiniteFloat | None]
    q_solar_w: list[FiniteFloat | None]
    q_loss_1_w: list[FiniteFloat | None]
    q_hull_w: list[FiniteFloat | None]
    sampled_min_scaling_margin_k_series: list[FiniteFloat | None]
    step_status_code: list[int]


class StageWaterfallItem(BaseModel):
    """Single stage row in the Tab 2 peak-production cascade waterfall."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage_index: int = Field(..., ge=1, le=MAX_STAGES)
    t_k_peak: FiniteFloat
    t_c_peak: FiniteFloat
    t_v_k_peak: FiniteFloat
    t_v_c_peak: FiniteFloat
    bpe_peak_k: FiniteFloat
    salinity_peak_kg_kg: FiniteFloat
    salinity_peak_g_kg: FiniteFloat
    t_crit_peak_c: FiniteFloat
    run_wide_min_scaling_margin_k: FiniteFloat
    stage_scaling_status: ScalingStatus
    alkaline_scale_advisory: bool
    m_distillate_kg: FiniteFloat | None
    yield_liters: FiniteFloat | None
    yield_liters_day: FiniteFloat | None
    q_wall_in_peak_w: FiniteFloat
    q_condense_out_peak_w: FiniteFloat
    prescribed_area_m2: FiniteFloat
    condenser_surface: Literal["interstage_wall", "hull_condenser"]
    peak_wall_heat_flux_w_m2: FiniteFloat
    peak_condense_out_heat_flux_w_m2: FiniteFloat
    equiv_area_at_10kw_m2: FiniteFloat


class StageCascadeWaterfall(BaseModel):
    """Tab 2 — Peak-Production Snapshot (t = t_{k_peak}) stage cascade telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_partial: bool
    k_peak: int | None = Field(default=None, ge=0)
    t_peak_s: FiniteFloat | None
    t_peak_hours: FiniteFloat | None
    a_wall_m2: FiniteFloat
    a_hull_m2: FiniteFloat
    u_wall_w_m2_k: FiniteFloat
    u_hull_eff_w_m2_k: FiniteFloat
    q_hull_peak_w: FiniteFloat | None
    reference_heat_flux_w_m2: FiniteFloat = 10000.0
    stages: list[StageWaterfallItem]


class EnergyExergyBreakdown(BaseModel):
    """Tab 3 — Closed First-Law energy split & scoped Second-Law diagnostics.

    All cumulative energy/exergy integrals are withheld as ``None`` when
    ``is_partial`` is ``True`` (``solver_status_code == -1``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_partial: bool
    energy_balance_closed: bool
    exergy_loss_1_available: bool
    e_ap_inc_j: FiniteFloat | None
    e_loss_opt_j: FiniteFloat | None
    q_solar_total_j: FiniteFloat | None
    q_loss_1_total_j: FiniteFloat | None
    q_hull_total_j: FiniteFloat | None
    delta_h_streams_net_j: FiniteFloat | None
    delta_h_1_j: FiniteFloat | None
    exergy_thermal_in_j: FiniteFloat | None
    exergy_loss_1_j: FiniteFloat | None
    w_min_sep_j_kg: FiniteFloat
    w_rev_bench_j: FiniteFloat | None
    exergy_unalloc_j: FiniteFloat | None


class OpticsWaveTelemetry(BaseModel):
    """Zone 3 — Live buoy optical acceptance cone & wave-pitch diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    u_hull_eff_w_m2_k: FiniteFloat
    theta_accept_rad: FiniteFloat
    theta_accept_deg: FiniteFloat
    theta_max_rad: FiniteFloat
    theta_max_deg: FiniteFloat
    reference_time_s: FiniteFloat
    reference_time_hours: FiniteFloat
    reference_label: str
    reference_solar_zenith_rad: FiniteFloat
    reference_solar_zenith_deg: FiniteFloat
    pointing_bias_rad: FiniteFloat
    pointing_bias_deg: FiniteFloat
    pointing_error_min_rad: FiniteFloat
    pointing_error_min_deg: FiniteFloat
    pointing_error_max_rad: FiniteFloat
    pointing_error_max_deg: FiniteFloat
    center_ray_alignment_regime: CenterRayAlignmentRegime
    wave_averaged_capture_noon: FiniteFloat
    focal_spill_warning: bool
    active_rom_summary: ActiveROMSummary | None = None


class SimulateResponse(BaseModel):
    """Complete response payload for ``POST /api/simulate``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    engine: EngineName
    solve_time_ms: FiniteFloat
    rho_distillate_ref_kg_m3: FiniteFloat = RHO_DISTILLATE_REF_KG_M3
    horizon_duration_s: FiniteFloat
    completed_duration_s: FiniteFloat | None
    is_standard_24h: bool
    run_completed: bool
    last_valid_step_index: int | None
    last_valid_time_s: FiniteFloat | None
    last_valid_time_hours: FiniteFloat | None
    first_failed_step_index: int | None
    first_failed_time_s: FiniteFloat | None
    first_failed_time_hours: FiniteFloat | None
    config: SimulationConfig
    kpis: SimulationKPIs
    diurnal: DiurnalTelemetry
    stage_waterfall: StageCascadeWaterfall
    energy_exergy: EnergyExergyBreakdown
    optics_wave: OpticsWaveTelemetry


class SweepRequest(BaseModel):
    """Request body for ``POST /api/sweep``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config: SimulationConfig = Field(
        default_factory=lambda: get_preset("san_diego_clear_summer")
    )
    stages: list[int] = Field(
        default_factory=lambda: list(range(1, MAX_STAGES + 1)),
        min_length=1,
        max_length=MAX_STAGES,
    )
    concentrations: list[FiniteFloat] = Field(
        default_factory=lambda: [float(c) for c in range(1, 16)],
        min_length=1,
        max_length=60,
    )
    engine: EngineName | None = None
    dt_s: FiniteFloat = Field(default=60.0, gt=0.0, le=3600.0)
    duration_s: FiniteFloat = Field(default=86400.0, gt=0.0, le=604800.0)
    num_workers: int = Field(default=PHYSICAL_CORES_DEFAULT, ge=1, le=MAX_STAGES)
    rom: HydrodynamicROM | None = None
    forcing: CustomForcingInput | None = None

    @field_validator("stages")
    @classmethod
    def _validate_stages(cls, values: list[int]) -> list[int]:
        for s in values:
            if not (1 <= s <= MAX_STAGES):
                raise ValueError(f"Stage count {s} outside valid range 1..{MAX_STAGES}")
        return values

    @field_validator("concentrations")
    @classmethod
    def _validate_concentrations(cls, values: list[float]) -> list[float]:
        for c in values:
            if not (1.0 <= c <= 15.0):
                raise ValueError(f"Concentration ratio {c} outside valid range [1.0, 15.0]")
        return values

    @model_validator(mode="after")
    def _validate_grid_budget(self) -> SweepRequest:
        n_cells = len(self.stages) * len(self.concentrations)
        if n_cells > MAX_SWEEP_CELLS:
            raise ValueError(
                f"Sweep grid has {n_cells} cells, exceeding maximum {MAX_SWEEP_CELLS}"
            )
        return self


class SweepResponse(BaseModel):
    """Response payload for ``POST /api/sweep`` with base-SI and display planes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    engine: EngineName
    solve_time_ms: FiniteFloat
    num_workers_used: int = Field(..., ge=1, le=PHYSICAL_CORES_DEFAULT)
    grid_cells: int = Field(..., ge=1)
    horizon_duration_s: FiniteFloat
    is_standard_24h: bool
    infeasible_cell_count: int = Field(..., ge=0)
    stages: list[int]
    concentrations: list[FiniteFloat]
    aperture_area_m2: FiniteFloat
    rho_distillate_ref_kg_m3: FiniteFloat = RHO_DISTILLATE_REF_KG_M3

    # Base-SI planes [len(stages)][len(concentrations)] (None where cell_status_code == -1)
    m_distillate_kg: list[list[FiniteFloat | None]]
    gor: list[list[FiniteFloat | None]]
    t_k_1_peak: list[list[FiniteFloat | None]]
    min_scaling_margin_k: list[list[FiniteFloat | None]]
    cell_status_code: list[list[int]]

    # Single-boundary display planes [len(stages)][len(concentrations)]
    yield_liters: list[list[FiniteFloat | None]]
    specific_yield_l_m2: list[list[FiniteFloat | None]]
    yield_liters_day: list[list[FiniteFloat | None]]
    specific_yield_l_m2_day: list[list[FiniteFloat | None]]
    t_1_peak_c: list[list[FiniteFloat | None]]

    active_rom_summary: ActiveROMSummary | None = None


__all__ = [
    "FiniteFloat",
    "EngineName",
    "SolverStatusLabel",
    "CenterRayAlignmentRegime",
    "MAX_SWEEP_CELLS",
    "ActiveROMSummary",
    "ROMStatusResponse",
    "HealthResponse",
    "PresetItem",
    "PresetsResponse",
    "CustomForcingInput",
    "SimulateRequest",
    "SimulationKPIs",
    "DiurnalTelemetry",
    "StageWaterfallItem",
    "StageCascadeWaterfall",
    "EnergyExergyBreakdown",
    "OpticsWaveTelemetry",
    "SimulateResponse",
    "SweepRequest",
    "SweepResponse",
]
