"""Module A — Solar geometry, wave-pitch dynamics & 2D meridional etendue optics.

Implements ``PHYSICS_SPEC.md`` §4.1 strictly in base SI units (``rad``, ``m``,
``s``, ``W/m^2``, ``W``):

- Conservative 2D meridional acceptance half-angle ``theta_accept(C) = arcsin(1/C)``.
- Analytical spar-buoy wave-pitch RAO transfer function plus drop-in
  ``rom_hydrodynamics.json`` loader.
- Analytical ``erf`` Gaussian ray-bundle capture efficiency, 256-ray clipped
  uniform midpoint reference quadrature, and 256-point wave-phase homogenization.
- Deterministic diurnal solar trajectory generator and piecewise-linear forcing
  interpolator (shared across Python ``RK45``/``RK4`` and Mojo FFI).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.special import erf  # type: ignore[import-untyped]

from tribikos.schemas import (
    G_M_PER_S2,
    WAVE_PHASE_QUADRATURE_POINTS,
    HydrodynamicROM,
    OpticalTrackingMode,
    SimulationConfig,
)

_F8_LE = np.dtype("<f8")
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_SIN_WAVE_PHASES_256: NDArray[np.float64] = np.sin(
    -0.5 * math.pi
    + (np.arange(WAVE_PHASE_QUADRATURE_POINTS, dtype=_F8_LE) + 0.5)
    * (math.pi / WAVE_PHASE_QUADRATURE_POINTS)
)


def acceptance_half_angle_rad(concentration_ratio: float) -> float:
    """Return 2D meridional etendue acceptance half-angle ``arcsin(1/C)`` [rad]."""
    if not math.isfinite(concentration_ratio) or concentration_ratio < 1.0:
        raise ValueError(
            f"concentration_ratio must be finite and >= 1.0, got {concentration_ratio}"
        )
    return math.asin(1.0 / concentration_ratio)


def spar_pitch_rao(
    tp_s: float,
    damping_zeta: float,
    t_n_pitch_s: float = 14.0,
) -> float:
    """Return dimensionless damped harmonic spar pitch RAO at peak period ``tp_s`` [s]."""
    if not (math.isfinite(tp_s) and math.isfinite(damping_zeta) and math.isfinite(t_n_pitch_s)):
        raise ValueError("Inputs to spar_pitch_rao must be finite")
    if tp_s <= 0.0 or t_n_pitch_s <= 0.0:
        raise ValueError(f"Wave and natural periods must be > 0, got tp={tp_s}, tn={t_n_pitch_s}")
    if damping_zeta <= 0.0:
        raise ValueError(f"damping_zeta must be > 0, got {damping_zeta}")

    ratio = t_n_pitch_s / tp_s
    denom = math.hypot(1.0 - ratio * ratio, 2.0 * damping_zeta * ratio)
    return 1.0 / denom


def max_pitch_amplitude_rad(
    hs_m: float,
    tp_s: float,
    damping_zeta: float,
    t_n_pitch_s: float = 14.0,
    rom: HydrodynamicROM | None = None,
) -> float:
    """Return spar wave-pitch amplitude ``Theta_max`` [rad] for sea state ``(Hs, Tp)``.

    Returns ``0.0`` when ``hs_m <= 0.0``. Uses ``rom.interpolate_rao(tp_s)``
    when a ``HydrodynamicROM`` table is supplied.
    """
    if not math.isfinite(hs_m) or hs_m < 0.0:
        raise ValueError(f"hs_m must be finite and >= 0, got {hs_m}")
    if hs_m == 0.0:
        return 0.0
    if not math.isfinite(tp_s) or tp_s <= 0.0:
        raise ValueError(f"tp_s must be finite and > 0, got {tp_s}")

    wavelength_m = (G_M_PER_S2 * tp_s * tp_s) / (2.0 * math.pi)
    theta_wave = math.atan((math.pi * hs_m) / wavelength_m)
    rao = (
        rom.interpolate_rao(tp_s)
        if rom is not None
        else spar_pitch_rao(tp_s, damping_zeta, t_n_pitch_s)
    )
    return theta_wave * rao


def load_hydrodynamic_rom(path: Path | str) -> HydrodynamicROM:
    """Load and validate a ``rom_hydrodynamics.json`` file into ``HydrodynamicROM``."""
    raw = Path(path).read_text(encoding="utf-8")
    return HydrodynamicROM.model_validate_json(raw)


def beam_capture_analytical(
    off_axis_rad: float,
    concentration_ratio: float,
    sigma_beam_rad: float = 0.020,
) -> float:
    """Analytical Gaussian ray-bundle capture efficiency ``eta_capture`` [0, 1]."""
    if not (math.isfinite(off_axis_rad) and math.isfinite(sigma_beam_rad)):
        raise ValueError("Inputs to beam_capture_analytical must be finite")
    if sigma_beam_rad <= 0.0:
        raise ValueError(f"sigma_beam_rad must be > 0, got {sigma_beam_rad}")

    theta_accept = acceptance_half_angle_rad(concentration_ratio)
    abs_err = abs(off_axis_rad)
    scale = _INV_SQRT2 / sigma_beam_rad
    return 0.5 * (
        math.erf((theta_accept - abs_err) * scale)
        + math.erf((theta_accept + abs_err) * scale)
    )


def beam_capture_midpoint_rays(
    off_axis_rad: float,
    concentration_ratio: float,
    sigma_beam_rad: float = 0.020,
    num_rays: int = 256,
) -> float:
    """Clipped uniform midpoint ray-bundle quadrature ``eta_quad`` matching Mojo SIMD.

    Integrates the unit normal PDF over
    ``[z_lo, z_hi] = [max(-8, (-theta_accept - |theta_err|)/sigma),
                      min(+8, (+theta_accept - |theta_err|)/sigma)]``.
    Returns ``0.0`` when ``z_hi <= z_lo``.
    """
    if not (math.isfinite(off_axis_rad) and math.isfinite(sigma_beam_rad)):
        raise ValueError("Inputs to beam_capture_midpoint_rays must be finite")
    if sigma_beam_rad <= 0.0:
        raise ValueError(f"sigma_beam_rad must be > 0, got {sigma_beam_rad}")
    if num_rays < 1:
        raise ValueError(f"num_rays must be >= 1, got {num_rays}")

    theta_accept = acceptance_half_angle_rad(concentration_ratio)
    abs_err = abs(off_axis_rad)
    z_lo = max(-8.0, (-theta_accept - abs_err) / sigma_beam_rad)
    z_hi = min(8.0, (theta_accept - abs_err) / sigma_beam_rad)
    if z_hi <= z_lo:
        return 0.0

    dz = (z_hi - z_lo) / float(num_rays)
    acc = 0.0
    for m in range(num_rays):
        z_m = z_lo + (m + 0.5) * dz
        acc += math.exp(-0.5 * z_m * z_m)
    return (dz * _INV_SQRT_2PI) * acc


def wave_averaged_capture(
    concentration_ratio: float,
    theta_max_rad: float,
    theta_bias_rad: float = 0.0,
    sigma_beam_rad: float = 0.020,
    num_phases: int = WAVE_PHASE_QUADRATURE_POINTS,
) -> float:
    """Wave-cycle homogenized capture efficiency ``eta_bar`` over ``N_phi`` uniform phases.

    Evaluates ``phi_k = -pi/2 + (k + 0.5) * pi / num_phases`` for
    ``k = 0 .. num_phases - 1`` (default ``256``).
    """
    if not (
        math.isfinite(theta_max_rad)
        and math.isfinite(theta_bias_rad)
        and math.isfinite(sigma_beam_rad)
    ):
        raise ValueError("Inputs to wave_averaged_capture must be finite")
    if theta_max_rad < 0.0:
        raise ValueError(f"theta_max_rad must be >= 0, got {theta_max_rad}")
    if sigma_beam_rad <= 0.0:
        raise ValueError(f"sigma_beam_rad must be > 0, got {sigma_beam_rad}")
    if num_phases < 1:
        raise ValueError(f"num_phases must be >= 1, got {num_phases}")

    if theta_max_rad == 0.0:
        return beam_capture_analytical(theta_bias_rad, concentration_ratio, sigma_beam_rad)

    theta_accept = acceptance_half_angle_rad(concentration_ratio)
    scale = _INV_SQRT2 / sigma_beam_rad

    if num_phases == WAVE_PHASE_QUADRATURE_POINTS:
        sin_phases = _SIN_WAVE_PHASES_256
    else:
        sin_phases = np.sin(
            -0.5 * math.pi
            + (np.arange(num_phases, dtype=_F8_LE) + 0.5) * (math.pi / float(num_phases))
        )

    abs_err = np.abs(theta_bias_rad + theta_max_rad * sin_phases)
    eta_vals = 0.5 * (
        erf((theta_accept - abs_err) * scale) + erf((theta_accept + abs_err) * scale)
    )
    return float(np.mean(eta_vals))


@dataclass(frozen=True, slots=True)
class DiurnalForcing:
    """Discrete diurnal solar forcing arrays in pure base SI (1-D ``<f8`` C-contiguous)."""

    time_s: NDArray[np.float64]
    dni_w_m2: NDArray[np.float64]
    dhi_w_m2: NDArray[np.float64]
    solar_zenith_rad: NDArray[np.float64]
    _dt_uniform: float | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        arrays = (self.time_s, self.dni_w_m2, self.dhi_w_m2, self.solar_zenith_rad)
        names = ("time_s", "dni_w_m2", "dhi_w_m2", "solar_zenith_rad")
        n_pts = self.time_s.shape[0] if self.time_s.ndim == 1 else -1
        if n_pts < 2:
            raise ValueError(f"time_s must be 1-D with length >= 2, got shape {self.time_s.shape}")

        for name, arr in zip(names, arrays, strict=True):
            if not isinstance(arr, np.ndarray):
                raise TypeError(f"{name} must be a numpy.ndarray")
            if arr.ndim != 1 or arr.shape != (n_pts,):
                raise ValueError(f"{name} must have shape ({n_pts},), got {arr.shape}")
            if arr.dtype != _F8_LE:
                raise ValueError(f"{name} must have dtype '<f8', got {arr.dtype!r}")
            if not arr.flags.c_contiguous:
                raise ValueError(f"{name} must be C-contiguous")
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"{name} contains non-finite values")

        diffs = np.diff(self.time_s)
        if not bool(np.all(diffs > 0.0)):
            raise ValueError("time_s must be strictly monotonically increasing")

        dt0 = float(diffs[0])
        is_uniform = bool(np.allclose(diffs, dt0, rtol=1.0e-12, atol=1.0e-12))
        object.__setattr__(self, "_dt_uniform", dt0 if is_uniform else None)

    @property
    def num_steps(self) -> int:
        """Number of discrete forcing points ``K``."""
        return int(self.time_s.shape[0])

    def to_flat_forcing_f64(self) -> NDArray[np.float64]:
        """Pack forcing into flat ``4*K`` FFI layout ``[time_s | dni | dhi | zenith]``."""
        return np.ascontiguousarray(
            np.concatenate(
                (self.time_s, self.dni_w_m2, self.dhi_w_m2, self.solar_zenith_rad)
            ),
            dtype=_F8_LE,
        )


def generate_diurnal_forcing(
    config: SimulationConfig,
    dt_s: float = 60.0,
    duration_s: float = 86400.0,
) -> DiurnalForcing:
    """Generate deterministic diurnal solar trajectory and DNI/DHI profiles (base SI)."""
    if not (math.isfinite(dt_s) and math.isfinite(duration_s)):
        raise ValueError("dt_s and duration_s must be finite")
    if dt_s <= 0.0 or duration_s <= 0.0:
        raise ValueError(f"dt_s and duration_s must be > 0, got dt_s={dt_s}, dur={duration_s}")

    n_intervals = round(duration_s / dt_s)
    if n_intervals >= 1 and abs(n_intervals * dt_s - duration_s) <= 1.0e-9 * max(duration_s, 1.0):
        time_s = np.linspace(0.0, duration_s, n_intervals + 1, dtype=_F8_LE)
    else:
        pts = np.arange(0.0, duration_s, dt_s, dtype=_F8_LE)
        time_s = np.ascontiguousarray(np.append(pts, np.float64(duration_s)), dtype=_F8_LE)

    lat_rad = math.radians(config.latitude_deg)
    delta = 0.40927971 * math.sin(2.0 * math.pi * (284.0 + float(config.day_of_year)) / 365.0)
    omega = (2.0 * math.pi / 86400.0) * (time_s - 43200.0)

    sin_alpha = math.sin(lat_rad) * math.sin(delta) + (
        math.cos(lat_rad) * math.cos(delta) * np.cos(omega)
    )
    sin_alpha_clamped = np.clip(sin_alpha, -1.0, 1.0)
    solar_zenith_rad = np.ascontiguousarray(
        0.5 * math.pi - np.arcsin(sin_alpha_clamped), dtype=_F8_LE
    )

    cos_inc = np.maximum(0.0, sin_alpha)
    dni_w_m2 = np.ascontiguousarray(
        np.where(sin_alpha > 0.0, config.peak_dni_w_m2 * np.power(cos_inc, 0.35), 0.0),
        dtype=_F8_LE,
    )
    dhi_w_m2 = np.ascontiguousarray(config.peak_dhi_w_m2 * cos_inc, dtype=_F8_LE)

    return DiurnalForcing(
        time_s=time_s,
        dni_w_m2=dni_w_m2,
        dhi_w_m2=dhi_w_m2,
        solar_zenith_rad=solar_zenith_rad,
    )


def interpolate_forcing_linear(
    t_s: float,
    forcing: DiurnalForcing,
) -> tuple[float, float, float]:
    """Piecewise-linearly interpolate ``(dni_w_m2, dhi_w_m2, solar_zenith_rad)`` at ``t_s``.

    Uses an ``O(1)`` index formula on uniform grids and ``np.searchsorted`` on
    non-uniform strictly-increasing grids, clamping at ``[time_s[0], time_s[-1]]``.
    """
    time_s = forcing.time_s
    last = time_s.shape[0] - 1
    t0 = float(time_s[0])
    t_end = float(time_s[last])

    if t_s <= t0:
        return (
            float(forcing.dni_w_m2[0]),
            float(forcing.dhi_w_m2[0]),
            float(forcing.solar_zenith_rad[0]),
        )
    if t_s >= t_end:
        return (
            float(forcing.dni_w_m2[last]),
            float(forcing.dhi_w_m2[last]),
            float(forcing.solar_zenith_rad[last]),
        )

    dt_u = forcing._dt_uniform
    if dt_u is not None:
        idx = int((t_s - t0) / dt_u)
        if idx < 0:
            idx = 0
        elif idx >= last:
            idx = last - 1
        while idx < last - 1 and float(time_s[idx + 1]) < t_s:
            idx += 1
        while idx > 0 and float(time_s[idx]) > t_s:
            idx -= 1
    else:
        idx = int(np.searchsorted(time_s, t_s, side="right")) - 1
        if idx < 0:
            idx = 0
        elif idx >= last:
            idx = last - 1

    t_lo = float(time_s[idx])
    t_hi = float(time_s[idx + 1])
    w = (t_s - t_lo) / (t_hi - t_lo)

    dni_lo = float(forcing.dni_w_m2[idx])
    dhi_lo = float(forcing.dhi_w_m2[idx])
    zen_lo = float(forcing.solar_zenith_rad[idx])

    dni = dni_lo + w * (float(forcing.dni_w_m2[idx + 1]) - dni_lo)
    dhi = dhi_lo + w * (float(forcing.dhi_w_m2[idx + 1]) - dhi_lo)
    zen = zen_lo + w * (float(forcing.solar_zenith_rad[idx + 1]) - zen_lo)
    return dni, dhi, zen


def absorbed_solar_power_w(
    dni_w_m2: float,
    dhi_w_m2: float,
    solar_zenith_rad: float,
    *,
    aperture_area_m2: float,
    concentration_ratio: float,
    tau_clean: float,
    tau_spray: float,
    alpha_vol: float,
    theta_max_rad: float,
    sigma_beam_rad: float,
    optical_tracking_mode: OpticalTrackingMode,
    cached_diurnal_eta_bar: float | None = None,
) -> float:
    """Return net absorbed solar thermal power ``Q_dot_solar`` [W] in Stage 1.

    Uses ``cos(theta_inc) = max(0.0, cos(theta_z))`` and reuses
    ``cached_diurnal_eta_bar`` in ``DIURNAL_TRACKING`` mode so wave-phase
    homogenization is evaluated once per concentration.
    """
    cos_inc = max(0.0, math.cos(solar_zenith_rad))
    direct_flux = 0.0
    if dni_w_m2 > 0.0 and cos_inc > 0.0:
        if optical_tracking_mode is OpticalTrackingMode.DIURNAL_TRACKING:
            eta_bar = (
                cached_diurnal_eta_bar
                if cached_diurnal_eta_bar is not None
                else wave_averaged_capture(
                    concentration_ratio=concentration_ratio,
                    theta_max_rad=theta_max_rad,
                    theta_bias_rad=0.0,
                    sigma_beam_rad=sigma_beam_rad,
                )
            )
        else:
            eta_bar = wave_averaged_capture(
                concentration_ratio=concentration_ratio,
                theta_max_rad=theta_max_rad,
                theta_bias_rad=solar_zenith_rad,
                sigma_beam_rad=sigma_beam_rad,
            )
        direct_flux = dni_w_m2 * cos_inc * eta_bar

    diffuse_flux = max(0.0, dhi_w_m2) / concentration_ratio
    return (
        aperture_area_m2
        * tau_clean
        * tau_spray
        * alpha_vol
        * (direct_flux + diffuse_flux)
    )


__all__ = [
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
]
