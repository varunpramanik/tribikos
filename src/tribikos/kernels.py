"""Typed Python loader and pure-SI FFI bridge for Mojo 1.3+ AVX2 kernels.

Wraps the compiled CPython shared library ``src/tribikos/tribikos_kernels.so``
(exporting ``PyInit_tribikos_kernels`` under ``FFI_ABI_VERSION = 1``) while
keeping all public inputs and outputs strictly in base SI units.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tribikos import PHYSICAL_CORES_DEFAULT
from tribikos.physics.cascade import effective_hull_u_w_m2_k
from tribikos.physics.optics import (
    DiurnalForcing,
    generate_diurnal_forcing,
    max_pitch_amplitude_rad,
)
from tribikos.schemas import (
    SWEEP_PLANE_COUNT,
    DiurnalResult,
    HydrodynamicROM,
    SimulationConfig,
    telemetry_buffer_len,
    unpack_telemetry_buffer,
)

_F8_LE = np.dtype("<f8")
_CACHED_MODULE: Any | None = None


def mojo_extension_path() -> Path:
    """Return the expected filesystem path to ``src/tribikos/tribikos_kernels.so``."""
    return Path(__file__).resolve().parent / "tribikos_kernels.so"


def load_mojo_kernels() -> Any:
    """Load and cache the compiled ``tribikos.tribikos_kernels`` Mojo extension module."""
    global _CACHED_MODULE
    if _CACHED_MODULE is not None:
        return _CACHED_MODULE

    so_path = mojo_extension_path()
    if not so_path.is_file():
        raise RuntimeError(
            f"Compiled Mojo extension not found at {so_path}. "
            "Build it first via `make build-mojo`."
        )

    module = importlib.import_module("tribikos.tribikos_kernels")
    _CACHED_MODULE = module
    return module


def is_mojo_available() -> bool:
    """Return ``True`` iff the compiled Mojo ``tribikos_kernels.so`` loads cleanly."""
    if not mojo_extension_path().is_file():
        return False
    try:
        load_mojo_kernels()
    except (ImportError, OSError, RuntimeError):
        return False
    return True


def _resolve_wave_scalars(
    config: SimulationConfig,
    rom: HydrodynamicROM | None,
) -> tuple[float, float]:
    """Resolve effective hull HTC ``U_hull`` [W/(m^2*K)] and pitch amplitude ``Theta_max`` [rad]."""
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
    return u_hull_eff, theta_max_rad


def integrate_wave_optics_mojo(
    off_axis_rad: NDArray[np.float64] | Sequence[float],
    conc_ratio: float,
    sigma_beam_rad: float = 0.020,
    out_eta_f64: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Evaluate 256-ray AVX2 clipped midpoint beam capture efficiency via Mojo FFI."""
    mod = load_mojo_kernels()
    in_arr = (
        off_axis_rad
        if isinstance(off_axis_rad, np.ndarray)
        else np.ascontiguousarray(off_axis_rad, dtype=_F8_LE)
    )
    out_arr = (
        out_eta_f64
        if out_eta_f64 is not None
        else np.empty(in_arr.shape[0] if in_arr.ndim == 1 else 0, dtype=_F8_LE)
    )
    mod.integrate_wave_optics_mojo(in_arr, conc_ratio, sigma_beam_rad, out_arr)
    return out_arr


def solve_diurnal_med_mojo(
    config: SimulationConfig,
    forcing: DiurnalForcing | None = None,
    *,
    dt_s: float = 60.0,
    duration_s: float = 86400.0,
    rom: HydrodynamicROM | None = None,
) -> DiurnalResult:
    """Solve a 24-hour MED buoy diurnal simulation via the Mojo AVX2 kernel (base SI)."""
    mod = load_mojo_kernels()
    u_hull_eff, theta_max_rad = _resolve_wave_scalars(config, rom)
    params_f64 = config.to_params_f64(u_hull_eff=u_hull_eff, theta_max_rad=theta_max_rad)

    diurnal_forcing = (
        forcing
        if forcing is not None
        else generate_diurnal_forcing(config, dt_s=dt_s, duration_s=duration_s)
    )
    num_steps = diurnal_forcing.num_steps
    out_buf = np.empty(telemetry_buffer_len(num_steps), dtype=_F8_LE)

    mod.solve_diurnal_med_mojo(
        params_f64,
        diurnal_forcing.time_s,
        diurnal_forcing.dni_w_m2,
        diurnal_forcing.dhi_w_m2,
        diurnal_forcing.solar_zenith_rad,
        out_buf,
    )

    unpacked = unpack_telemetry_buffer(out_buf, num_steps, n_stages=config.n_stages)
    return replace(
        unpacked,
        time_s=np.array(diurnal_forcing.time_s, dtype=_F8_LE, copy=True),
    )


def sweep_tradespace_2d_mojo(
    base_config: SimulationConfig,
    stages: Sequence[int] | NDArray[np.float64],
    concentrations: Sequence[float] | NDArray[np.float64],
    forcing: DiurnalForcing | None = None,
    *,
    dt_s: float = 60.0,
    duration_s: float = 86400.0,
    rom: HydrodynamicROM | None = None,
    num_workers: int = PHYSICAL_CORES_DEFAULT,
) -> NDArray[np.float64]:
    """Evaluate a 2D ``(N_stages x C)`` tradespace grid via 2-worker Mojo POSIX threads.

    Returns a C-contiguous ``<f8`` array of shape
    ``(5, len(stages), len(concentrations))`` indexed by ``SweepPlaneIdx``.
    """
    mod = load_mojo_kernels()
    stages_arr = (
        stages
        if isinstance(stages, np.ndarray) and stages.dtype == _F8_LE and stages.flags.c_contiguous
        else np.ascontiguousarray(stages, dtype=_F8_LE)
    )
    conc_arr = (
        concentrations
        if isinstance(concentrations, np.ndarray)
        and concentrations.dtype == _F8_LE
        and concentrations.flags.c_contiguous
        else np.ascontiguousarray(concentrations, dtype=_F8_LE)
    )
    if stages_arr.ndim != 1 or conc_arr.ndim != 1 or stages_arr.size < 1 or conc_arr.size < 1:
        raise ValueError("stages and concentrations must be 1-D with at least 1 element each")

    u_hull_eff, theta_max_rad = _resolve_wave_scalars(base_config, rom)
    params_f64 = base_config.to_params_f64(
        u_hull_eff=u_hull_eff, theta_max_rad=theta_max_rad
    )

    shared_forcing = (
        forcing
        if forcing is not None
        else generate_diurnal_forcing(base_config, dt_s=dt_s, duration_s=duration_s)
    )
    forcing_f64 = shared_forcing.to_flat_forcing_f64()

    n_s = int(stages_arr.shape[0])
    n_c = int(conc_arr.shape[0])
    out_flat = np.empty(SWEEP_PLANE_COUNT * n_s * n_c, dtype=_F8_LE)

    mod.sweep_tradespace_2d_mojo(
        params_f64,
        stages_arr,
        conc_arr,
        forcing_f64,
        out_flat,
        num_workers,
    )
    return out_flat.reshape((SWEEP_PLANE_COUNT, n_s, n_c))


__all__ = [
    "mojo_extension_path",
    "is_mojo_available",
    "load_mojo_kernels",
    "integrate_wave_optics_mojo",
    "solve_diurnal_med_mojo",
    "sweep_tradespace_2d_mojo",
]
