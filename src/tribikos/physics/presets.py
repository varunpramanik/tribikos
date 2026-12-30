"""Frozen 4-preset scenario definitions and Python 2D tradespace sweep runner.

Matches ``PHYSICS_SPEC.md`` §5.3 and ``docs/ARCHITECTURE.md`` §4.3
``SweepPlaneIdx`` layout.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from tribikos.physics.boiler import solve_diurnal_med_python
from tribikos.physics.cascade import effective_hull_u_w_m2_k
from tribikos.physics.optics import (
    DiurnalForcing,
    generate_diurnal_forcing,
    max_pitch_amplitude_rad,
)
from tribikos.schemas import (
    SWEEP_PLANE_COUNT,
    U_WALL_DROPWISE_W_M2_K,
    U_WALL_FILMWISE_W_M2_K,
    HydrodynamicROM,
    OpticalTrackingMode,
    SimulationConfig,
    SweepPlaneIdx,
)

_F8_LE = np.dtype("<f8")

PRESET_LABELS: dict[str, str] = {
    "san_diego_clear_summer": "San Diego Clear Summer",
    "coastal_marine_layer": "Coastal Marine Layer",
    "rough_swell_hs_3m": "Rough Swell (Hs = 3 m)",
    "over_focused_tilt_miss": "Over-Focused Tilt Miss",
}

PRESET_CONFIGS: dict[str, SimulationConfig] = {
    "san_diego_clear_summer": SimulationConfig(
        peak_dni_w_m2=950.0,
        peak_dhi_w_m2=110.0,
        concentration_ratio=5.0,
        n_stages=6,
        u_wall_w_m2_k=U_WALL_DROPWISE_W_M2_K,
        hs_m=0.8,
        tp_s=10.0,
        damping_zeta=0.35,
        tau_spray=0.95,
        t_sea_k=293.15,
        t_amb_k=293.15,
        optical_tracking_mode=OpticalTrackingMode.DIURNAL_TRACKING,
    ),
    "coastal_marine_layer": SimulationConfig(
        peak_dni_w_m2=180.0,
        peak_dhi_w_m2=380.0,
        concentration_ratio=3.0,
        n_stages=4,
        u_wall_w_m2_k=U_WALL_FILMWISE_W_M2_K,
        hs_m=1.2,
        tp_s=9.0,
        damping_zeta=0.35,
        tau_spray=0.85,
        t_sea_k=290.15,
        t_amb_k=290.15,
        optical_tracking_mode=OpticalTrackingMode.DIURNAL_TRACKING,
    ),
    "rough_swell_hs_3m": SimulationConfig(
        peak_dni_w_m2=850.0,
        peak_dhi_w_m2=140.0,
        concentration_ratio=5.0,
        n_stages=6,
        u_wall_w_m2_k=U_WALL_DROPWISE_W_M2_K,
        hs_m=3.0,
        tp_s=12.5,
        damping_zeta=0.20,
        tau_spray=0.80,
        t_sea_k=291.15,
        t_amb_k=291.15,
        optical_tracking_mode=OpticalTrackingMode.DIURNAL_TRACKING,
    ),
    "over_focused_tilt_miss": SimulationConfig(
        peak_dni_w_m2=950.0,
        peak_dhi_w_m2=110.0,
        concentration_ratio=15.0,
        n_stages=8,
        u_wall_w_m2_k=U_WALL_DROPWISE_W_M2_K,
        hs_m=3.0,
        tp_s=13.0,
        damping_zeta=0.10,
        tau_spray=0.90,
        t_sea_k=293.15,
        t_amb_k=293.15,
        optical_tracking_mode=OpticalTrackingMode.DIURNAL_TRACKING,
    ),
}


def get_preset(name: str) -> SimulationConfig:
    """Return the frozen ``SimulationConfig`` for preset key ``name``."""
    if name not in PRESET_CONFIGS:
        valid = ", ".join(sorted(PRESET_CONFIGS))
        raise KeyError(f"Unknown preset {name!r}; expected one of: {valid}")
    return PRESET_CONFIGS[name]


def sweep_tradespace_2d_python(
    base_config: SimulationConfig,
    stages: Sequence[int],
    concentrations: Sequence[float],
    forcing: DiurnalForcing | None = None,
    *,
    dt_s: float = 60.0,
    duration_s: float = 86400.0,
    rom: HydrodynamicROM | None = None,
    integrator: Literal["rk45", "rk4_substep"] = "rk45",
) -> NDArray[np.float64]:
    """Evaluate a 2D ``(N_stages x C)`` tradespace grid in pure Python (base SI).

    Returns a C-contiguous ``<f8`` array of shape
    ``(5, len(stages), len(concentrations))`` indexed by ``SweepPlaneIdx``.
    """
    n_s = len(stages)
    n_c = len(concentrations)
    if n_s < 1 or n_c < 1:
        raise ValueError("stages and concentrations must each contain at least 1 element")

    # Validate every (N_stages, C) cell and derived FFI parameters up front
    base_dict = base_config.model_dump()
    cell_configs: list[list[SimulationConfig]] = []
    for n_stage in stages:
        row: list[SimulationConfig] = []
        for conc in concentrations:
            cell_cfg = SimulationConfig.model_validate(
                {**base_dict, "n_stages": n_stage, "concentration_ratio": conc}
            )
            u_hull_eff = (
                cell_cfg.u_hull_override_w_m2_k
                if cell_cfg.u_hull_override_w_m2_k is not None
                else effective_hull_u_w_m2_k(
                    cell_cfg.hs_m,
                    cell_cfg.tp_s,
                    u_hull_0=cell_cfg.u_hull_0_w_m2_k,
                    k_wave=cell_cfg.k_wave_hull,
                )
            )
            theta_max_rad = (
                cell_cfg.theta_max_override_rad
                if cell_cfg.theta_max_override_rad is not None
                else max_pitch_amplitude_rad(
                    cell_cfg.hs_m,
                    cell_cfg.tp_s,
                    cell_cfg.damping_zeta,
                    t_n_pitch_s=cell_cfg.t_n_pitch_s,
                    rom=rom,
                )
            )
            cell_cfg.to_params_f64(u_hull_eff=u_hull_eff, theta_max_rad=theta_max_rad)
            row.append(cell_cfg)
        cell_configs.append(row)

    shared_forcing = (
        forcing
        if forcing is not None
        else generate_diurnal_forcing(base_config, dt_s=dt_s, duration_s=duration_s)
    )
    grid = np.empty((SWEEP_PLANE_COUNT, n_s, n_c), dtype=_F8_LE)

    for i in range(n_s):
        for j in range(n_c):
            res = solve_diurnal_med_python(
                cell_configs[i][j],
                forcing=shared_forcing,
                rom=rom,
                integrator=integrator,
            )
            s = res.summary
            grid[int(SweepPlaneIdx.M_DISTILLATE_KG), i, j] = s.m_distillate_total_kg
            grid[int(SweepPlaneIdx.GOR), i, j] = s.gor
            grid[int(SweepPlaneIdx.T_K_1_PEAK), i, j] = s.t_k_1_peak
            grid[int(SweepPlaneIdx.MIN_SCALING_MARGIN_K), i, j] = s.min_scaling_margin_k
            grid[int(SweepPlaneIdx.CELL_STATUS_CODE), i, j] = float(int(s.solver_status_code))

    return grid


__all__ = [
    "PRESET_LABELS",
    "PRESET_CONFIGS",
    "get_preset",
    "sweep_tradespace_2d_python",
]
