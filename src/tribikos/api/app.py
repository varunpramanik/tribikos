"""FastAPI HTTP service bridging the Tribikos Parametric Workbench to Mojo & Python.

Enforces Kaby Lake hardware guardrails (``PHYSICAL_CORES_DEFAULT = 2``,
process-wide ``_SWEEP_SEMAPHORE = threading.Semaphore(1)``, threadpool dispatch
via ``starlette.concurrency.run_in_threadpool``), single-boundary base-SI ->
display unit conversion (``RHO_DISTILLATE_REF_KG_M3 = 998.2336``), and identical
Tab 1 / Tab 2 / Tab 3 telemetry across ``mojo`` and ``python`` engines.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from tribikos import PHYSICAL_CORES_DEFAULT, __author__, __version__
from tribikos.api.schemas_api import (
    ActiveROMSummary,
    CustomForcingInput,
    DiurnalTelemetry,
    EnergyExergyBreakdown,
    EngineName,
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

# Process-wide semaphore capping concurrent multi-threaded sweep execution so
# active native compute threads NEVER exceed PHYSICAL_CORES_DEFAULT = 2.
_SWEEP_SEMAPHORE = threading.Semaphore(1)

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


class _ROMStore:
    """Thread-safe container for the optional server-side active ``HydrodynamicROM``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rom: HydrodynamicROM | None = None

    def get(self) -> HydrodynamicROM | None:
        with self._lock:
            return self._rom

    def set(self, rom: HydrodynamicROM) -> HydrodynamicROM:
        with self._lock:
            self._rom = rom
            return rom

    def clear(self) -> None:
        with self._lock:
            self._rom = None


def _summarize_rom(rom: HydrodynamicROM | None) -> ActiveROMSummary | None:
    """Return a compact metadata summary for ``rom``, or ``None`` if analytical default."""
    if rom is None:
        return None
    return ActiveROMSummary(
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
) -> SimulateResponse:
    """Assemble identical Tab 1 / Tab 2 / Tab 3 & Zone 3 response across Mojo and Python."""
    summary = result.summary
    stage_profiles = result.stage_profiles

    # --- Zone 1: KPIs (single-boundary SI -> display conversion) ---
    m_d_kg = summary.m_distillate_total_kg
    yield_l_day = _kg_to_liters(m_d_kg)
    spec_yield_l_m2_day = yield_l_day / config.aperture_area_m2
    if m_d_kg > 1.0e-9:
        spec_thermal_kwh_m3: float | None = (summary.q_solar_total_j / 3.6e6) / (
            m_d_kg / RHO_DISTILLATE_REF_KG_M3
        )
    else:
        spec_thermal_kwh_m3 = None

    run_wide_margin = summary.min_scaling_margin_k
    sampled_margin = float(np.min(result.min_scaling_margin_k))
    scaling_status = classify_scaling_margin(run_wide_margin)
    limiting_stage_index = min(
        stage_profiles,
        key=lambda p: (p.min_scaling_margin_k, p.stage_index),
    ).stage_index
    alkaline_advisory = bool(
        summary.t_k_1_peak > T_CRIT_ALKALINE_K
        or any(p.t_k_peak > T_CRIT_ALKALINE_K for p in stage_profiles)
    )
    borderline_refined = bool(
        summary.solver_status_code is not SolverStatusCode.INFEASIBLE_OR_NONCONVERGED
        and (abs(run_wide_margin) <= 0.15 or abs(run_wide_margin - 3.0) <= 0.15)
    )

    kpis = SimulationKPIs(
        m_distillate_total_kg=m_d_kg,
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
        yield_liters_day=yield_l_day,
        specific_yield_l_m2_day=spec_yield_l_m2_day,
        specific_thermal_energy_kwh_m3=spec_thermal_kwh_m3,
        t_1_peak_c=summary.t_k_1_peak - T_REF_K,
        s_max_g_kg=summary.s_max_kg_kg * 1000.0,
        scaling_status=scaling_status,
        run_wide_min_scaling_margin_k=run_wide_margin,
        sampled_min_scaling_margin_k=sampled_margin,
        limiting_stage_index=limiting_stage_index,
        alkaline_scale_advisory=alkaline_advisory,
        borderline_refined=borderline_refined,
    )

    # --- Tab 1: 24-Hr Diurnal Dynamics ---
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
        t_1_c=(result.t_k_1 - T_REF_K).tolist(),
        t_crit_stage1_hemi_c=t_crit_hemi_series,
        t_crit_alkaline_c=T_CRIT_ALKALINE_K - T_REF_K,
        s_1_g_kg=(result.s_1_kg_kg * 1000.0).tolist(),
        distillate_rate_l_hr=distillate_rate_l_hr.tolist(),
        q_solar_w=result.q_solar_w.tolist(),
        q_loss_1_w=result.q_loss_1_w.tolist(),
        q_hull_w=result.q_hull_w.tolist(),
        sampled_min_scaling_margin_k_series=result.min_scaling_margin_k.tolist(),
        step_status_code=[int(round(float(x))) for x in result.step_status_code],
    )

    # --- Tab 2: Peak-Production Snapshot Stage Cascade Waterfall ---
    if float(np.max(result.m_dot_distillate_total_kg_s)) > 0.0:
        k_peak = int(np.argmax(result.m_dot_distillate_total_kg_s))
    else:
        k_peak = int(np.argmax(result.t_k_1))
    t_peak_s = float(forcing.time_s[k_peak])
    t_peak_hours = t_peak_s / 3600.0

    # Single <0.05 ms cascade snapshot evaluation for exact peak wall/hull thermal fluxes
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
            profile.t_k_peak,
            profile.salinity_peak_kg_kg,
            is_volumetric_stage1=(idx == 0),
        )
        waterfall_items.append(
            StageWaterfallItem(
                stage_index=profile.stage_index,
                t_k_peak=profile.t_k_peak,
                t_c_peak=profile.t_k_peak - T_REF_K,
                t_v_k_peak=profile.t_v_peak,
                t_v_c_peak=profile.t_v_peak - T_REF_K,
                bpe_peak_k=profile.bpe_peak_k,
                salinity_peak_kg_kg=profile.salinity_peak_kg_kg,
                salinity_peak_g_kg=profile.salinity_peak_kg_kg * 1000.0,
                t_crit_peak_c=snap_scaling.t_crit_k - T_REF_K,
                run_wide_min_scaling_margin_k=profile.min_scaling_margin_k,
                stage_scaling_status=classify_scaling_margin(profile.min_scaling_margin_k),
                alkaline_scale_advisory=bool(profile.t_k_peak > T_CRIT_ALKALINE_K),
                m_distillate_kg=profile.m_distillate_kg,
                yield_liters_day=_kg_to_liters(profile.m_distillate_kg),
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
    if result.diagnostics is not None:
        diag = result.diagnostics
        energy_exergy = EnergyExergyBreakdown(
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
        cos_inc = np.maximum(0.0, np.cos(forcing.solar_zenith_rad))
        p_ap_inc = config.aperture_area_m2 * (
            np.maximum(0.0, forcing.dni_w_m2) * cos_inc + np.maximum(0.0, forcing.dhi_w_m2)
        )
        e_ap_inc_j = float(np.trapezoid(p_ap_inc, forcing.time_s))
        e_loss_opt_j = e_ap_inc_j - summary.q_solar_total_j

        h_start = h_sw(float(result.t_k_1[0]), float(result.s_1_kg_kg[0]))
        h_end = h_sw(float(result.t_k_1[-1]), float(result.s_1_kg_kg[-1]))
        delta_h_1_j = config.holdup_mass_1_kg * (h_end - h_start)
        delta_h_streams_net_j = (
            summary.q_solar_total_j
            - summary.q_loss_1_total_j
            - summary.q_hull_total_j
            - delta_h_1_j
        )

        carnot = np.maximum(0.0, 1.0 - config.t_sea_k / result.t_k_1)
        exergy_loss_1_j = float(np.trapezoid(result.q_loss_1_w * carnot, forcing.time_s))
        exergy_thermal_in_j = summary.exergy_thermal_in_total_j
        w_rev_bench_j = m_d_kg * w_min_sep
        exergy_unalloc_j = exergy_thermal_in_j - exergy_loss_1_j - w_rev_bench_j

        energy_exergy = EnergyExergyBreakdown(
            e_ap_inc_j=e_ap_inc_j,
            e_loss_opt_j=e_loss_opt_j,
            q_solar_total_j=summary.q_solar_total_j,
            q_loss_1_total_j=summary.q_loss_1_total_j,
            q_hull_total_j=summary.q_hull_total_j,
            delta_h_streams_net_j=delta_h_streams_net_j,
            delta_h_1_j=delta_h_1_j,
            exergy_thermal_in_j=exergy_thermal_in_j,
            exergy_loss_1_j=exergy_loss_1_j,
            w_min_sep_j_kg=w_min_sep,
            w_rev_bench_j=w_rev_bench_j,
            exergy_unalloc_j=exergy_unalloc_j,
        )

    # --- Zone 3: Optics & Wave Telemetry ---
    theta_accept_rad = acceptance_half_angle_rad(config.concentration_ratio)
    noon_zenith_rad = float(np.min(forcing.solar_zenith_rad))
    theta_bias_noon = (
        0.0
        if config.optical_tracking_mode is OpticalTrackingMode.DIURNAL_TRACKING
        else noon_zenith_rad
    )
    wave_capture_noon = wave_averaged_capture(
        concentration_ratio=config.concentration_ratio,
        theta_max_rad=theta_max_rad,
        theta_bias_rad=theta_bias_noon,
        sigma_beam_rad=config.sigma_beam_rad,
    )
    optics_wave = OpticsWaveTelemetry(
        u_hull_eff_w_m2_k=u_hull_eff,
        theta_accept_rad=theta_accept_rad,
        theta_accept_deg=math.degrees(theta_accept_rad),
        theta_max_rad=theta_max_rad,
        theta_max_deg=math.degrees(theta_max_rad),
        wave_averaged_capture_noon=wave_capture_noon,
        focal_spill_warning=bool(theta_max_rad > theta_accept_rad),
        active_rom_summary=_summarize_rom(rom),
    )

    return SimulateResponse(
        engine=engine,
        solve_time_ms=solve_time_ms,
        config=config,
        kpis=kpis,
        diurnal=diurnal,
        stage_waterfall=stage_waterfall,
        energy_exergy=energy_exergy,
        optics_wave=optics_wave,
    )


def _run_simulate_sync(
    req: SimulateRequest,
    engine: EngineName,
    effective_rom: HydrodynamicROM | None,
) -> SimulateResponse:
    """Synchronous compute body executed in the Starlette threadpool."""
    u_hull_eff, theta_max_rad = _resolve_wave_scalars(req.config, effective_rom)
    forcing = _build_forcing(req.config, req.dt_s, req.duration_s, req.forcing)

    t0 = time.perf_counter()
    if engine == "mojo":
        result = solve_diurnal_med_mojo(req.config, forcing=forcing, rom=effective_rom)
    else:
        # Strictly adaptive RK45 (never rk4_substep) for alert-boundary fidelity
        result = solve_diurnal_med_python(
            req.config,
            forcing=forcing,
            rom=effective_rom,
            integrator="rk45",
        )
    solve_time_ms = (time.perf_counter() - t0) * 1000.0

    return _build_simulate_response(
        engine=engine,
        solve_time_ms=solve_time_ms,
        config=req.config,
        forcing=forcing,
        result=result,
        u_hull_eff=u_hull_eff,
        theta_max_rad=theta_max_rad,
        rom=effective_rom,
    )


def _run_sweep_sync(
    req: SweepRequest,
    engine: EngineName,
    effective_rom: HydrodynamicROM | None,
) -> SweepResponse:
    """Synchronous 2D tradespace sweep guarded by the process-wide ``_SWEEP_SEMAPHORE``."""
    _resolve_wave_scalars(req.config, effective_rom)
    forcing = _build_forcing(req.config, req.dt_s, req.duration_s, req.forcing)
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

    yield_l_day_plane = (m_dist_plane / RHO_DISTILLATE_REF_KG_M3) * 1000.0
    spec_yield_plane = yield_l_day_plane / req.config.aperture_area_m2
    t_1_peak_c_plane = t_k_1_peak_plane - T_REF_K
    status_int_grid = [
        [int(round(float(val))) for val in row]
        for row in status_plane.tolist()
    ]

    return SweepResponse(
        engine=engine,
        solve_time_ms=solve_time_ms,
        num_workers_used=workers_used,
        grid_cells=len(req.stages) * len(req.concentrations),
        stages=list(req.stages),
        concentrations=[float(c) for c in req.concentrations],
        aperture_area_m2=req.config.aperture_area_m2,
        m_distillate_kg=m_dist_plane.tolist(),
        gor=gor_plane.tolist(),
        t_k_1_peak=t_k_1_peak_plane.tolist(),
        min_scaling_margin_k=margin_plane.tolist(),
        cell_status_code=status_int_grid,
        yield_liters_day=yield_l_day_plane.tolist(),
        specific_yield_l_m2_day=spec_yield_plane.tolist(),
        t_1_peak_c=t_1_peak_c_plane.tolist(),
        active_rom_summary=_summarize_rom(effective_rom),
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
    application.state.rom_store = rom_store

    @application.get("/api/health", response_model=HealthResponse)
    async def get_health() -> HealthResponse:
        mojo_ready = is_mojo_available()
        return HealthResponse(
            status="ok",
            mojo_available=mojo_ready,
            default_engine="mojo" if mojo_ready else "python",
            physical_cores_default=PHYSICAL_CORES_DEFAULT,
            ffi_abi_version=FFI_ABI_VERSION,
            version=__version__,
            author=__author__,
            active_rom=_summarize_rom(rom_store.get()),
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
        active = rom_store.get()
        return ROMStatusResponse(
            active=active is not None,
            summary=_summarize_rom(active),
            rom=active,
        )

    @application.post("/api/rom", response_model=ROMStatusResponse)
    async def post_rom(rom: HydrodynamicROM) -> ROMStatusResponse:
        stored = rom_store.set(rom)
        return ROMStatusResponse(
            active=True,
            summary=_summarize_rom(stored),
            rom=stored,
        )

    @application.delete("/api/rom", response_model=ROMStatusResponse)
    async def delete_rom() -> ROMStatusResponse:
        rom_store.clear()
        return ROMStatusResponse(active=False, summary=None, rom=None)

    @application.post("/api/simulate", response_model=SimulateResponse)
    async def post_simulate(req: SimulateRequest) -> SimulateResponse:
        engine = _resolve_engine(req.engine)
        effective_rom = req.rom if req.rom is not None else rom_store.get()
        try:
            return await run_in_threadpool(_run_simulate_sync, req, engine, effective_rom)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.post("/api/sweep", response_model=SweepResponse)
    async def post_sweep(req: SweepRequest) -> SweepResponse:
        engine = _resolve_engine(req.engine)
        effective_rom = req.rom if req.rom is not None else rom_store.get()
        try:
            return await run_in_threadpool(_run_sweep_sync, req, engine, effective_rom)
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
    "_SWEEP_SEMAPHORE",
    "create_app",
    "app",
]
