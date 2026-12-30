"""Milestone 2 ground-truth multi-physics Verification & Validation (V&V) suite.

Validates the pure-Python reference oracle (``src/tribikos/physics/``) against:
- ``PHYSICS_SPEC.md`` §5 exact 8-decimal test vectors:
  - Suite 1: ``TV-SW-1A..1E``, ``CaSO4`` crossover & ordering, ``h_sw`` exactness,
    ``IAPWS97`` parity, and reversible separation work ``w_min_sep``.
  - Suite 2: ``TV-OPT-2A..2E``, ``C = 14.3455`` wave-averaging check, horizon
    clamping, and drop-in ``HydrodynamicROM`` (``rom_hydrodynamics.json``).
  - Suite 3: ``TV-LIM-3A``, ``TV-LIM-3B`` (+ near-choke sensitivity & domain
    guards), and ``TV-LIM-3D`` (idle warming stored thermal exergy).
- ``TODOS.md`` M2 regressions:
  - Suite 4: Fast boiler response (``1 kg``, ``1000 W``, ``UA_hull = 2500 W/K``)
    stability & internal substep refinement convergence.
  - Suite 5: ``TV-PAR-3C`` 24-hr conservation, per-step active monotonicity &
    stage conservation, step-halving (``60 s`` vs ``30 s``), ``rk45`` vs
    ``rk4_substep`` parity, First-Law split, and FFI ABI v1 ``8*K + 86`` round-trip.
  - Suite 6: Both optical tracking outcomes (San Diego tracking win + high-pitch
    fixed-zenith reversal), calm-water concentrator thermal-loss benefit, and
    compact 2D tradespace sweep contract.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.integrate import quad  # type: ignore[import-untyped]

from tribikos.physics import (
    CF_CROSSOVER_EXACT,
    PRESET_CONFIGS,
    CascadeSolution,
    DiurnalForcing,
    absorbed_solar_power_w,
    acceptance_half_angle_rad,
    beam_capture_analytical,
    beam_capture_midpoint_rays,
    bpe_sw,
    cp_sw,
    evaluate_stage_scaling,
    generate_diurnal_forcing,
    get_preset,
    h_f_w,
    h_fg_w,
    h_sw,
    h_vapor,
    iapws_h_fg_w_si,
    iapws_p_sat_w_si,
    load_hydrodynamic_rom,
    max_pitch_amplitude_rad,
    p_sat_w,
    rho_sw,
    solve_diurnal_med_python,
    solve_med_cascade,
    solve_prescribed_stage1_steady,
    stored_thermal_exergy_j,
    sweep_tradespace_2d_python,
    t_crit_gypsum_c,
    t_crit_hemihydrate_c,
    temperature_from_enthalpy_sw,
    w_min_separation_j_kg,
    wave_averaged_capture,
)
from tribikos.schemas import (
    MAX_STAGES,
    STAGE_PROFILE_FIELD_COUNT,
    SUMMARY_VECTOR_LEN,
    T_REF_K,
    TELEMETRY_CHANNEL_COUNT,
    DiurnalResult,
    HydrodynamicROM,
    OpticalTrackingMode,
    ScalingStatus,
    SimulationConfig,
    SolverStatusCode,
    SweepPlaneIdx,
    pack_telemetry_buffer,
    telemetry_buffer_len,
    unpack_telemetry_buffer,
)

_F8_LE = np.dtype("<f8")


def _assert_telemetry_abi_roundtrip(res: DiurnalResult, n_stages: int) -> None:
    """Assert FFI ABI v1 ``8*K + 86`` pack/unpack round-trip and unused-stage zero-padding."""
    buf = pack_telemetry_buffer(res)
    assert buf.shape == (telemetry_buffer_len(res.num_steps),)
    assert buf.dtype == _F8_LE
    assert bool(np.all(np.isfinite(buf)))

    stage_block_start = TELEMETRY_CHANNEL_COUNT * res.num_steps + SUMMARY_VECTOR_LEN
    stage_block = buf[stage_block_start:].reshape((STAGE_PROFILE_FIELD_COUNT, MAX_STAGES))
    if n_stages < MAX_STAGES:
        assert bool(np.all(stage_block[:, n_stages:] == 0.0))

    unpacked = unpack_telemetry_buffer(buf, res.num_steps, n_stages=n_stages)
    assert unpacked.summary == res.summary
    assert unpacked.stage_profiles == res.stage_profiles
    assert np.array_equal(unpacked.t_k_1, res.t_k_1)
    assert np.array_equal(unpacked.step_status_code, res.step_status_code)


# ===========================================================================
# Module-Scoped Fixtures (Avoid Re-Running Expensive 24-Hr Presets)
# ===========================================================================
@pytest.fixture(scope="module")
def preset_results_60s() -> dict[str, DiurnalResult]:
    """Run all 4 frozen presets once with adaptive RK45 at ``dt = 60.0 s``."""
    return {
        name: solve_diurnal_med_python(cfg, dt_s=60.0, integrator="rk45")
        for name, cfg in PRESET_CONFIGS.items()
    }


@pytest.fixture(scope="module")
def preset_results_30s() -> dict[str, DiurnalResult]:
    """Run all 4 frozen presets once with adaptive RK45 at ``dt = 30.0 s``."""
    return {
        name: solve_diurnal_med_python(cfg, dt_s=30.0, integrator="rk45")
        for name, cfg in PRESET_CONFIGS.items()
    }


# ===========================================================================
# Suite 1: Seawater Correlations, Enthalpy Exactness, IAPWS & Scaling
# ===========================================================================
@pytest.mark.parametrize(
    (
        "test_id",
        "is_volumetric_stage1",
        "t_k",
        "s",
        "exp_bpe",
        "exp_cp",
        "exp_rho",
        "exp_hfg",
        "exp_t_crit_c",
        "exp_margin_k",
        "exp_status",
        "exp_alkaline_advisory",
    ),
    [
        (
            "TV-SW-1A",
            True,
            298.15,
            0.0350,
            0.30932948,
            4000.77207415,
            1023.56156187,
            2441807.64453125,
            122.00000000,
            97.00000000,
            ScalingStatus.SAFE,
            False,
        ),
        (
            "TV-SW-1B",
            False,
            333.15,
            0.0525,
            0.63095248,
            3934.24847348,
            1021.84162875,
            2357804.39360000,
            105.60591417,
            45.60591417,
            ScalingStatus.SAFE,
            False,
        ),
        (
            "TV-SW-1C",
            False,
            373.15,
            0.0700,
            1.13923040,
            3882.52910420,
            1009.99620963,
            2256596.00000000,
            84.07157631,
            -15.92842369,
            ScalingStatus.CRITICAL_GYPSUM_SCALE,
            True,
        ),
        (
            "TV-SW-1D",
            True,
            383.15,
            0.0490,
            0.80073946,
            3988.74446541,
            987.31216929,
            2229821.42310000,
            108.53477361,
            -1.46522639,
            ScalingStatus.CRITICAL_GYPSUM_SCALE,
            True,
        ),
        (
            "TV-SW-1E-vol",
            True,
            361.15,
            0.0700,
            1.05919918,
            3873.20520147,
            1018.03088914,
            2287833.10893056,
            92.77768906,
            4.77768906,
            ScalingStatus.SAFE,
            True,
        ),
        (
            "TV-SW-1E-met",
            False,
            361.15,
            0.0700,
            1.05919918,
            3873.20520147,
            1018.03088914,
            2287833.10893056,
            84.07157631,
            -3.92842369,
            ScalingStatus.CRITICAL_GYPSUM_SCALE,
            True,
        ),
    ],
)
def test_suite1_seawater_and_dual_surface_scaling_vectors(
    test_id: str,
    is_volumetric_stage1: bool,
    t_k: float,
    s: float,
    exp_bpe: float,
    exp_cp: float,
    exp_rho: float,
    exp_hfg: float,
    exp_t_crit_c: float,
    exp_margin_k: float,
    exp_status: ScalingStatus,
    exp_alkaline_advisory: bool,
) -> None:
    """Assert ``TV-SW-1A..1E`` (Table 5.1) within ``rtol = 1e-5`` + alkaline advisory."""
    assert bpe_sw(t_k, s) == pytest.approx(exp_bpe, rel=1.0e-5), test_id
    assert cp_sw(t_k, s) == pytest.approx(exp_cp, rel=1.0e-5), test_id
    assert rho_sw(t_k, s) == pytest.approx(exp_rho, rel=1.0e-5), test_id
    assert h_fg_w(t_k) == pytest.approx(exp_hfg, rel=1.0e-5), test_id

    sc = evaluate_stage_scaling(t_k, s, is_volumetric_stage1=is_volumetric_stage1)
    assert (sc.t_crit_k - T_REF_K) == pytest.approx(exp_t_crit_c, rel=1.0e-5), test_id
    assert sc.margin_k == pytest.approx(exp_margin_k, rel=1.0e-5), test_id
    assert sc.status is exp_status, test_id
    assert sc.alkaline_scale_advisory is exp_alkaline_advisory, test_id


def test_suite1_tv_sw_1d_knife_edge_and_caso4_crossover() -> None:
    """Verify ``TV-SW-1D`` recovery at ``105 °C`` and exact ``CaSO4`` branch crossover."""
    sc_105 = evaluate_stage_scaling(378.15, 0.0490, is_volumetric_stage1=True)
    assert sc_105.margin_k == pytest.approx(3.53477361, abs=1.0e-6)
    assert sc_105.status is ScalingStatus.SAFE
    assert sc_105.alkaline_scale_advisory is True

    # Exact crossover root exp(5 - 2*sqrt(5)) = 1.695307338425
    assert CF_CROSSOVER_EXACT == pytest.approx(1.695307338425, abs=1.0e-11)
    t_hemi_cross = t_crit_hemihydrate_c(CF_CROSSOVER_EXACT)
    t_gyp_cross = t_crit_gypsum_c(CF_CROSSOVER_EXACT)
    assert abs(t_hemi_cross - t_gyp_cross) < 1.0e-10
    assert t_hemi_cross == pytest.approx(100.26932359, abs=1.0e-6)

    # Branch ordering left (CF=1.60) and right (CF=1.80) of crossover
    assert t_crit_hemihydrate_c(1.60) == pytest.approx(102.81444162, abs=1.0e-6)
    assert t_crit_gypsum_c(1.60) == pytest.approx(105.93964433, abs=1.0e-6)
    assert t_crit_hemihydrate_c(1.60) < t_crit_gypsum_c(1.60)

    assert t_crit_gypsum_c(1.80) == pytest.approx(94.39690684, abs=1.0e-6)
    assert t_crit_hemihydrate_c(1.80) == pytest.approx(97.59114775, abs=1.0e-6)
    assert t_crit_gypsum_c(1.80) < t_crit_hemihydrate_c(1.80)


def test_suite1_enthalpy_exact_integral_and_newton_inversion() -> None:
    """Verify analytical ``h_sw`` matches ``quad(cp_sw)`` and safeguarded Newton < 1e-12 K."""
    for t_k in (278.15, 298.15, 333.15, 373.15, 408.15):
        assert h_f_w(t_k) == h_sw(t_k, 0.0)
        for s in (0.0, 0.035, 0.070, 0.120):
            h_exact = h_sw(t_k, s)
            h_quad, _ = quad(
                lambda tau, s_val=s: cp_sw(float(tau), s_val),
                T_REF_K,
                t_k,
                epsabs=1.0e-10,
            )
            assert abs(h_exact - float(h_quad)) < 1.0e-7
            t_rec = temperature_from_enthalpy_sw(h_exact, s, t_guess_k=310.0)
            assert abs(t_rec - t_k) < 1.0e-12


def test_suite1_enthalpy_inversion_2ulp_limit_cycle_and_20k_simpson() -> None:
    """Verify 2-ULP Astra reproducers and 20,000 independent Simpson-rule inversions."""
    # Exact Astra 2-ULP limit-cycle reproducers (including strict tol_k=1e-13 caller)
    for tol in (5.0e-13, 1.0e-13):
        t1 = temperature_from_enthalpy_sw(390250.0, 0.04, t_guess_k=293.15, tol_k=tol)
        assert t1 == pytest.approx(371.0237960817683, abs=1.0e-12)
        assert abs(h_sw(t1, 0.04) - 390250.0) / cp_sw(t1, 0.04) < 1.0e-12

        t2 = temperature_from_enthalpy_sw(
            313988.5408970131,
            0.06344898694405954,
            t_guess_k=354.24259720418763,
            tol_k=tol,
        )
        assert t2 == pytest.approx(354.2412467699362, abs=1.0e-12)
        assert abs(h_sw(t2, 0.06344898694405954) - 313988.5408970131) / cp_sw(
            t2, 0.06344898694405954
        ) < 1.0e-12

    # 20,000 random valid (T, s, arbitrary_guess) with independent Simpson-rule target h
    rng = random.Random(20261230)
    max_abs_err = 0.0
    for _ in range(20_000):
        t_c = rng.uniform(5.0, 135.0)
        t_true = T_REF_K + t_c
        s = rng.uniform(0.0, 0.120)
        t_guess = rng.uniform(278.15, 408.15)
        # Simpson's rule is exact for cubic cp_sw, but produces independent IEEE-754 rounding
        h_simpson = (
            t_c
            * (cp_sw(T_REF_K, s) + 4.0 * cp_sw(T_REF_K + 0.5 * t_c, s) + cp_sw(t_true, s))
            / 6.0
        )
        t_est = temperature_from_enthalpy_sw(h_simpson, s, t_guess_k=t_guess)
        err = abs(t_est - t_true)
        if err > max_abs_err:
            max_abs_err = err

    assert max_abs_err < 1.0e-12


def test_suite1_iapws_si_parity_and_cold_vapor_corner() -> None:
    """Verify Eq. (54) ``h_fg_w`` and 8-term Horner ``p_sat_w`` against ``IAPWS97``."""
    max_hfg_rtol = 0.0
    for t_k in np.linspace(283.15, 403.15, 61):
        ref = iapws_h_fg_w_si(float(t_k))
        rtol = abs(h_fg_w(float(t_k)) - ref) / ref
        max_hfg_rtol = max(max_hfg_rtol, rtol)
    assert max_hfg_rtol < 1.5e-4

    # Cold high-salinity vapor corner (278.15 K, s = 0.120 -> T_v = 277.052097 K)
    t_v_cold = 278.15 - bpe_sw(278.15, 0.120)
    assert t_v_cold == pytest.approx(277.052097, abs=1.0e-5)

    t_v_grid = list(np.linspace(275.15, 410.15, 201)) + [t_v_cold]
    max_psat_rtol = 0.0
    for t_v in t_v_grid:
        ref_p = iapws_p_sat_w_si(float(t_v))
        rtol = abs(p_sat_w(float(t_v)) - ref_p) / ref_p
        max_psat_rtol = max(max_psat_rtol, rtol)
    assert max_psat_rtol < 1.0e-6


def test_suite1_w_min_separation_checkpoints_and_quadrature() -> None:
    """Verify closed-form ``w_min_separation_j_kg`` against checkpoints and ``quad``."""
    assert w_min_separation_j_kg(298.15, 0.0, 0.50) == 0.0

    for t_sea, s_sea, r_w, expected in (
        (293.15, 0.035, 0.45, 3423.441174),
        (298.15, 0.035, 0.50, 3664.199506),
    ):
        val = w_min_separation_j_kg(t_sea, s_sea, r_w)
        assert val == pytest.approx(expected, rel=1.0e-6)
        # Direct Clausius-Clapeyron numerical integral cross-check
        num_int, _ = quad(
            lambda r, t_s=t_sea, s_s=s_sea: bpe_sw(t_s, s_s / (1.0 - float(r))),
            0.0,
            r_w,
            epsrel=1.0e-12,
        )
        ref_quad = (h_fg_w(t_sea) / t_sea) * (float(num_int) / r_w)
        assert val == pytest.approx(ref_quad, rel=1.0e-10)


# ===========================================================================
# Suite 2: Etendue Optics, 256-Ray Midpoint, Wave Homogenization & ROM
# ===========================================================================
@pytest.mark.parametrize(
    ("test_id", "conc", "off_axis_rad", "exp_an", "exp_quad"),
    [
        ("TV-OPT-2A", 3.0, 0.08726646, 1.00000000, 1.00000000),
        ("TV-OPT-2B", 6.0, acceptance_half_angle_rad(6.0), 0.50000000, 0.50000000),
        (
            "TV-OPT-2C",
            15.0,
            acceptance_half_angle_rad(15.0) + math.sqrt(2.0) * 0.020,
            0.07864960,
            0.07864388,
        ),
        ("TV-OPT-2D", 15.0, math.radians(8.0), 0.00013343, 0.00013341),
    ],
)
def test_suite2_etendue_and_256_ray_midpoint_vectors(
    test_id: str,
    conc: float,
    off_axis_rad: float,
    exp_an: float,
    exp_quad: float,
) -> None:
    """Assert ``TV-OPT-2A..2D`` analytical ``erf`` and 256-ray midpoint quadrature."""
    an = beam_capture_analytical(off_axis_rad, conc, sigma_beam_rad=0.020)
    qd = beam_capture_midpoint_rays(off_axis_rad, conc, sigma_beam_rad=0.020, num_rays=256)
    assert abs(an - exp_an) < 1.0e-4, test_id
    assert abs(qd - exp_quad) < 1.0e-4, test_id
    assert abs(qd - an) < 1.0e-5, test_id


@pytest.mark.parametrize(
    ("test_id", "conc", "theta_max", "bias", "sigma", "exp_ref"),
    [
        ("TV-OPT-2E-1", 15.0, 0.51302880, 0.0, 0.020, 0.08308828),
        ("TV-OPT-2E-2", 15.0, 0.51302880, 0.35, 0.020, 0.11636878),
        ("TV-OPT-2E-3", 15.0, 0.78500000, 0.35, 0.005, 0.06060889),
        ("TODOS-C14.3455", 14.3455, 0.78500000, 0.0, 0.005, 0.05665385),
    ],
)
def test_suite2_wave_phase_homogenization_convergence(
    test_id: str,
    conc: float,
    theta_max: float,
    bias: float,
    sigma: float,
    exp_ref: float,
) -> None:
    """Verify ``TV-OPT-2E`` and ``C = 14.3455`` ``N_phi = 256`` vs ``4096`` (``atol=1e-4``)."""
    eta_256 = wave_averaged_capture(conc, theta_max, bias, sigma, num_phases=256)
    eta_4096 = wave_averaged_capture(conc, theta_max, bias, sigma, num_phases=4096)
    assert abs(eta_4096 - exp_ref) < 1.0e-6, test_id
    assert abs(eta_256 - eta_4096) < 1.0e-4, test_id
    assert abs(eta_256 - exp_ref) < 1.0e-4, test_id


def test_suite2_horizon_clamping_and_hydrodynamic_rom_dropin(tmp_path: Path) -> None:
    """Verify below-horizon zeroing and drop-in ``rom_hydrodynamics.json`` validation."""
    cfg = get_preset("san_diego_clear_summer")
    forcing = generate_diurnal_forcing(cfg, dt_s=300.0)
    night_mask = np.cos(forcing.solar_zenith_rad) <= 0.0
    assert bool(np.any(night_mask))
    assert bool(np.all(forcing.dni_w_m2[night_mask] == 0.0))
    assert bool(np.all(forcing.dhi_w_m2[night_mask] == 0.0))

    # Even with non-zero synthetic DNI, zenith > pi/2 gives zero direct absorbed power
    q_below_horizon = absorbed_solar_power_w(
        dni_w_m2=900.0,
        dhi_w_m2=0.0,
        solar_zenith_rad=math.radians(105.0),
        aperture_area_m2=2.0,
        concentration_ratio=5.0,
        tau_clean=0.92,
        tau_spray=0.95,
        alpha_vol=0.96,
        theta_max_rad=0.05,
        sigma_beam_rad=0.020,
        optical_tracking_mode=OpticalTrackingMode.DIURNAL_TRACKING,
    )
    assert q_below_horizon == 0.0

    # Drop-in rom_hydrodynamics.json round-trip
    rom_payload = {
        "format_version": 1,
        "description": "Synthetic BEM test RAO",
        "t_n_pitch_s": 14.0,
        "damping_zeta": 0.25,
        "period_grid_s": [4.0, 8.0, 12.0, 16.0],
        "rao_pitch": [0.10, 0.50, 1.50, 1.20],
    }
    rom_path = tmp_path / "rom_hydrodynamics.json"
    rom_path.write_text(json.dumps(rom_payload), encoding="utf-8")
    rom = load_hydrodynamic_rom(rom_path)
    assert rom.interpolate_rao(10.0) == pytest.approx(1.0, abs=1.0e-12)

    theta_rom = max_pitch_amplitude_rad(2.0, 10.0, 0.25, rom=rom)
    # Deep-water wave slope at Hs=2.0, Tp=10.0 multiplied by RAO=1.0
    theta_wave = math.atan((math.pi * 2.0) / (9.80665 * 100.0 / (2.0 * math.pi)))
    assert theta_rom == pytest.approx(theta_wave * 1.0, rel=1.0e-12)
    assert max_pitch_amplitude_rad(0.0, 10.0, 0.25, rom=rom) == 0.0

    # Non-monotonic period grid rejected cleanly
    with pytest.raises(ValidationError, match="monotonically increasing"):
        HydrodynamicROM(
            t_n_pitch_s=14.0,
            damping_zeta=0.25,
            period_grid_s=(6.0, 10.0, 10.0),
            rao_pitch=(0.2, 0.8, 1.0),
        )


# ===========================================================================
# Suite 3: Latent Ceiling, BPE Choking, Domain Guards & Idle Warming
# ===========================================================================
def test_suite3_tv_lim_3a_single_stage_latent_ceiling() -> None:
    """Assert ``TV-LIM-3A`` prescribed-temperature Stage-1 steady balance & N=1 cascade parity."""
    res = solve_prescribed_stage1_steady(
        q_net_w=1000.0,
        t_k_1=373.15,
        t_feed_k=298.15,
        s_feed=0.035,
        recovery_ratio=0.50,
    )
    md_kg_hr_m2 = res.m_dot_d1_kg_s * 3600.0
    assert md_kg_hr_m2 < 1.59532
    assert md_kg_hr_m2 == pytest.approx(1.25824941, rel=1.0e-5)
    assert res.s_1_kg_kg == pytest.approx(0.070, abs=1.0e-12)
    assert res.t_v_1_k == pytest.approx(372.01076960, abs=1.0e-6)
    assert res.q_hull_w == pytest.approx(790.511761, rel=1.0e-6)
    assert res.ua_hull_required_w_k == pytest.approx(10.702728, rel=1.0e-6)
    assert res.energy_balance_residual < 1.0e-10

    # Cross-check solve_med_cascade(N=1) at the exact required (UA)_hull
    cas = solve_med_cascade(
        t_k_1=373.15,
        s_1=res.s_1_kg_kg,
        n_stages=1,
        u_wall_w_m2_k=5200.0,
        a_wall_m2=1.0,
        u_hull_w_m2_k=res.ua_hull_required_w_k,
        a_hull_m2=1.0,
        t_sea_k=298.15,
        s_sea=0.035,
        recovery_ratio=0.50,
    )
    assert cas.status is SolverStatusCode.OK
    assert cas.m_dot_distillate_total_kg_s == pytest.approx(res.m_dot_d1_kg_s, rel=1.0e-10)
    assert cas.q_hull_w == pytest.approx(res.q_hull_w, rel=1.0e-10)


def test_suite3_tv_lim_3b_bpe_choking_and_near_choke_sensitivity() -> None:
    """Assert ``TV-LIM-3B`` (``N=3, 9, 12``, sub-threshold shutdown) & ``±0.018 K`` sensitivity."""

    def _solve_3b(n_stages: int, t_k_1: float = 297.15) -> CascadeSolution:
        return solve_med_cascade(
            t_k_1=t_k_1,
            s_1=0.035,
            n_stages=n_stages,
            u_wall_w_m2_k=5200.0,
            a_wall_m2=1.0,
            u_hull_w_m2_k=3000.0,
            a_hull_m2=2.0,
            t_sea_k=293.15,
            s_sea=0.035,
            recovery_ratio=0.50,
        )

    c3 = _solve_3b(3)
    assert c3.status is SolverStatusCode.OK
    assert sum(c3.bpe_stages_k) == pytest.approx(1.230283, rel=1.0e-4)
    assert c3.m_dot_distillate_total_kg_s == pytest.approx(0.00615733, rel=1.0e-4)
    assert list(c3.t_k_stages) == pytest.approx([297.15, 295.886520, 294.530527], rel=1.0e-4)
    assert c3.s_stages_kg_kg[-1] == pytest.approx(0.058438, rel=1.0e-4)

    c9 = _solve_3b(9)
    assert c9.status is SolverStatusCode.OK
    assert sum(c9.bpe_stages_k) == pytest.approx(3.854983, rel=1.0e-4)
    assert c9.m_dot_distillate_total_kg_s == pytest.approx(0.00031264, rel=1.0e-4)
    assert c9.m_dot_distillate_total_kg_s < 0.06 * c3.m_dot_distillate_total_kg_s

    c12 = _solve_3b(12)
    assert c12.status is SolverStatusCode.DORMANT_OR_BPE_CHOKED
    assert c12.m_dot_distillate_total_kg_s == 0.0

    # Near-choke perturbation around N=9 (±0.018 K, Sharqawy Eq. 36 uncertainty)
    c9_lo = _solve_3b(9, t_k_1=297.15 - 0.018)
    c9_hi = _solve_3b(9, t_k_1=297.15 + 0.018)
    assert c9_lo.status is SolverStatusCode.OK
    assert c9_hi.status is SolverStatusCode.OK
    assert (
        0.0
        < c9_lo.m_dot_distillate_total_kg_s
        < c9.m_dot_distillate_total_kg_s
        < c9_hi.m_dot_distillate_total_kg_s
    )

    # Sub-threshold shutdown for all N in 1..12
    for n_stages in range(1, MAX_STAGES + 1):
        c_sub = _solve_3b(n_stages, t_k_1=293.35)
        assert c_sub.status is SolverStatusCode.DORMANT_OR_BPE_CHOKED
        assert c_sub.m_dot_distillate_total_kg_s == 0.0


def test_suite3_out_of_domain_guards_return_infeasible() -> None:
    """Verify out-of-domain inputs return ``INFEASIBLE_OR_NONCONVERGED (-1)`` cleanly."""
    for t_k_1, s_1 in (
        (277.0, 0.035),
        (409.0, 0.035),
        (330.0, -0.001),
        (330.0, 0.125),
    ):
        cas = solve_med_cascade(
            t_k_1=t_k_1,
            s_1=s_1,
            n_stages=4,
            u_wall_w_m2_k=5200.0,
            a_wall_m2=0.020,
            u_hull_w_m2_k=2500.0,
            a_hull_m2=0.050,
            t_sea_k=293.15,
            s_sea=0.035,
            recovery_ratio=0.45,
        )
        assert cas.status is SolverStatusCode.INFEASIBLE_OR_NONCONVERGED

    # Extreme overheating, high-salinity (> 0.120), and sub-278.15 K cooling
    # must return whole-run status -1 with at least one step_status_code == -1.0
    # across BOTH rk45 and rk4_substep integrators.
    cfg_overheat = SimulationConfig(
        aperture_area_m2=25.0,
        concentration_ratio=15.0,
        n_stages=1,
        holdup_mass_1_kg=1.0,
        u_win_w_m2_k=0.0,
        ua_shell_w_k=0.0,
        u_hull_override_w_m2_k=500.0,
        a_hull_m2=0.010,
        tau_clean=1.0,
        tau_spray=1.0,
        alpha_vol=1.0,
        t_sea_k=310.0,
        hs_m=0.0,
    )
    f_hot = DiurnalForcing(
        time_s=np.linspace(0.0, 120.0, 13, dtype=_F8_LE),
        dni_w_m2=np.full(13, 1000.0, dtype=_F8_LE),
        dhi_w_m2=np.zeros(13, dtype=_F8_LE),
        solar_zenith_rad=np.zeros(13, dtype=_F8_LE),
    )

    cfg_high_salt = SimulationConfig(
        aperture_area_m2=5.0,
        concentration_ratio=5.0,
        n_stages=6,
        holdup_mass_1_kg=1.0,
        recovery_ratio=0.65,
        s_sea_kg_kg=0.060,
        t_sea_k=305.0,
        hs_m=0.0,
    )
    f_salt = DiurnalForcing(
        time_s=np.linspace(0.0, 3600.0, 31, dtype=_F8_LE),
        dni_w_m2=np.full(31, 1000.0, dtype=_F8_LE),
        dhi_w_m2=np.zeros(31, dtype=_F8_LE),
        solar_zenith_rad=np.zeros(31, dtype=_F8_LE),
    )

    cfg_subcool = SimulationConfig(
        aperture_area_m2=25.0,
        concentration_ratio=1.0,
        n_stages=1,
        holdup_mass_1_kg=1.0,
        u_win_w_m2_k=50.0,
        ua_shell_w_k=50.0,
        tau_clean=1.0,
        tau_spray=1.0,
        alpha_vol=1.0,
        t_sea_k=279.0,
        t_amb_k=273.15,
        hs_m=0.0,
    )
    f_dark_short = DiurnalForcing(
        time_s=np.array([0.0, 120.0], dtype=_F8_LE),
        dni_w_m2=np.zeros(2, dtype=_F8_LE),
        dhi_w_m2=np.zeros(2, dtype=_F8_LE),
        solar_zenith_rad=np.zeros(2, dtype=_F8_LE),
    )

    for cfg_case, forcing_case in (
        (cfg_overheat, f_hot),
        (cfg_high_salt, f_salt),
        (cfg_subcool, f_dark_short),
    ):
        for integ in ("rk45", "rk4_substep"):
            res = solve_diurnal_med_python(cfg_case, forcing=forcing_case, integrator=integ)
            assert res.summary.solver_status_code is SolverStatusCode.INFEASIBLE_OR_NONCONVERGED
            assert bool(np.any(res.step_status_code == -1.0))


def test_non_uniform_forcing_narrow_pulse_exact_capture() -> None:
    """Verify segment-by-segment RK45 & RK4 capture a narrow 5000 J pulse without skipping."""
    cfg = SimulationConfig(
        aperture_area_m2=1.0,
        concentration_ratio=1.0,
        n_stages=1,
        holdup_mass_1_kg=12.0,
        u_win_w_m2_k=0.0,
        ua_shell_w_k=0.0,
        tau_clean=1.0,
        tau_spray=1.0,
        alpha_vol=1.0,
        t_sea_k=293.15,
        s_sea_kg_kg=0.035,
        hs_m=0.0,
    )
    forcing = DiurnalForcing(
        time_s=np.array([0.0, 3600.0, 3605.0, 3610.0, 7200.0], dtype=_F8_LE),
        dni_w_m2=np.array([0.0, 0.0, 1000.0, 0.0, 0.0], dtype=_F8_LE),
        dhi_w_m2=np.zeros(5, dtype=_F8_LE),
        solar_zenith_rad=np.zeros(5, dtype=_F8_LE),
    )

    for integ in ("rk45", "rk4_substep"):
        res = solve_diurnal_med_python(cfg, forcing=forcing, integrator=integ)
        assert res.summary.q_solar_total_j == pytest.approx(5000.0, rel=1.0e-10)
        assert res.diagnostics is not None
        assert res.diagnostics.delta_h_1_j == pytest.approx(5000.0, rel=1.0e-10)
        assert res.summary.residual_energy < 1.0e-12


def test_coarse_grid_mid_interval_domain_excursion_vs_borderline_valid() -> None:
    """Verify accepted-trajectory checking distinguishes borderline-valid vs >408.15 K peak."""
    cfg = SimulationConfig(
        aperture_area_m2=25.0,
        concentration_ratio=3.0,
        n_stages=1,
        holdup_mass_1_kg=1.0,
        u_win_w_m2_k=10.0,
        ua_shell_w_k=50.0,
        u_hull_override_w_m2_k=500.0,
        a_hull_m2=0.010,
        tau_clean=1.0,
        tau_spray=1.0,
        alpha_vol=1.0,
        t_sea_k=310.0,
        t_amb_k=280.0,
        s_sea_kg_kg=0.035,
        hs_m=0.0,
    )

    for dni0, expected_status in (
        (1425.0, SolverStatusCode.OK),
        (1428.0, SolverStatusCode.OK),
        (1429.2, SolverStatusCode.INFEASIBLE_OR_NONCONVERGED),
    ):
        forcing = DiurnalForcing(
            time_s=np.array([0.0, 60.0], dtype=_F8_LE),
            dni_w_m2=np.array([dni0, 0.0], dtype=_F8_LE),
            dhi_w_m2=np.zeros(2, dtype=_F8_LE),
            solar_zenith_rad=np.zeros(2, dtype=_F8_LE),
        )
        for integ in ("rk45", "rk4_substep"):
            res = solve_diurnal_med_python(cfg, forcing=forcing, integrator=integ)
            assert res.summary.solver_status_code is expected_status
            if expected_status is SolverStatusCode.INFEASIBLE_OR_NONCONVERGED:
                assert float(res.step_status_code[-1]) == -1.0
            else:
                assert not bool(np.any(res.step_status_code == -1.0))


def test_dark_zero_irradiance_diurnal_run() -> None:
    """Verify completely dark 24-hr run stays dormant with zero yield and clean ABI round-trip."""
    cfg = get_preset("san_diego_clear_summer").model_copy(
        update={"peak_dni_w_m2": 0.0, "peak_dhi_w_m2": 0.0}
    )
    for integ in ("rk45", "rk4_substep"):
        res = solve_diurnal_med_python(cfg, dt_s=300.0, integrator=integ)
        assert res.summary.solver_status_code is SolverStatusCode.DORMANT_OR_BPE_CHOKED
        assert res.summary.m_distillate_total_kg == 0.0
        assert res.summary.gor == 0.0
        assert res.diagnostics is not None
        assert res.diagnostics.k_peak == 0
        assert all(math.isfinite(p.min_scaling_margin_k) for p in res.stage_profiles)
        _assert_telemetry_abi_roundtrip(res, cfg.n_stages)


def test_suite3_tv_lim_3d_idle_subthreshold_warming_and_stored_exergy() -> None:
    """Assert ``TV-LIM-3D`` idle warming stores exact First-Law enthalpy and thermal exergy."""
    q_target_j = 12.0 * (h_sw(293.35, 0.035) - h_sw(293.15, 0.035))
    assert q_target_j == pytest.approx(9597.481087, rel=1.0e-6)
    b_exact_j = stored_thermal_exergy_j(12.0, 293.15, 293.35, 293.15, 0.035)
    assert b_exact_j == pytest.approx(3.272437, rel=1.0e-6)

    duration_s = 3600.0
    p_const_w = q_target_j / duration_s
    cfg = SimulationConfig(
        aperture_area_m2=1.0,
        concentration_ratio=1.0,
        n_stages=1,
        holdup_mass_1_kg=12.0,
        u_win_w_m2_k=0.0,
        ua_shell_w_k=0.0,
        tau_clean=1.0,
        tau_spray=1.0,
        alpha_vol=1.0,
        t_sea_k=293.15,
        s_sea_kg_kg=0.035,
        hs_m=0.0,
    )
    t_grid = np.linspace(0.0, duration_s, 61, dtype=_F8_LE)
    forcing = DiurnalForcing(
        time_s=t_grid,
        dni_w_m2=np.full(61, p_const_w, dtype=_F8_LE),
        dhi_w_m2=np.zeros(61, dtype=_F8_LE),
        solar_zenith_rad=np.zeros(61, dtype=_F8_LE),
    )
    res = solve_diurnal_med_python(cfg, forcing=forcing, integrator="rk45")

    assert res.summary.m_distillate_total_kg == 0.0
    assert res.summary.solver_status_code is SolverStatusCode.DORMANT_OR_BPE_CHOKED
    assert res.summary.residual_water_mass == 0.0
    assert res.summary.residual_salt_mass == 0.0
    assert res.summary.residual_energy < 1.0e-10
    assert res.t_k_1[-1] == pytest.approx(293.35, abs=1.0e-7)
    assert res.summary.q_solar_total_j == pytest.approx(9597.481087, rel=1.0e-6)
    assert res.summary.exergy_thermal_in_total_j == pytest.approx(3.272437, rel=1.0e-4)

    assert res.diagnostics is not None
    assert res.diagnostics.delta_h_1_j == pytest.approx(9597.481087, rel=1.0e-6)
    assert res.diagnostics.exergy_unalloc_j == pytest.approx(3.272437, rel=1.0e-4)


# ===========================================================================
# Suite 4: Fast Boiler Response Substepping Regression (TODOS.md M2 Item)
# ===========================================================================
def test_suite4_fast_boiler_response_stability_and_substep_refinement() -> None:
    """Verify stiff ``1 kg / 1000 W / UA_hull=2500 W/K`` boiler at ``10 s`` without clipping."""
    cfg = SimulationConfig(
        aperture_area_m2=1.0,
        concentration_ratio=1.0,
        n_stages=1,
        holdup_mass_1_kg=1.0,
        recovery_ratio=0.45,
        u_win_w_m2_k=0.0,
        ua_shell_w_k=0.0,
        u_hull_override_w_m2_k=2500.0,
        a_hull_m2=1.0,
        tau_clean=1.0,
        tau_spray=1.0,
        alpha_vol=1.0,
        t_sea_k=293.15,
        s_sea_kg_kg=0.035,
        hs_m=0.0,
    )
    # Fixed 2-point forcing grid [0, 10] s: internal step refinement independent of forcing grid
    forcing = DiurnalForcing(
        time_s=np.array([0.0, 10.0], dtype=_F8_LE),
        dni_w_m2=np.full(2, 1000.0, dtype=_F8_LE),
        dhi_w_m2=np.zeros(2, dtype=_F8_LE),
        solar_zenith_rad=np.zeros(2, dtype=_F8_LE),
    )

    ref = solve_diurnal_med_python(
        cfg, forcing=forcing, integrator="rk4_substep", max_substep_s=0.02
    )
    res_rk45 = solve_diurnal_med_python(cfg, forcing=forcing, integrator="rk45")
    res_rk4 = solve_diurnal_med_python(cfg, forcing=forcing, integrator="rk4_substep")

    t_ref = float(ref.t_k_1[-1])
    assert t_ref == pytest.approx(293.847256, abs=1.0e-5)
    assert res_rk45.t_k_1[-1] > 293.15
    assert res_rk4.t_k_1[-1] > 293.15
    assert abs(float(res_rk45.t_k_1[-1]) - t_ref) < 1.0e-5
    assert abs(float(res_rk4.t_k_1[-1]) - t_ref) < 1.0e-5

    # Internal substep refinement convergence on the fixed forcing grid
    r_coarse = solve_diurnal_med_python(
        cfg, forcing=forcing, integrator="rk4_substep", max_substep_s=0.5
    )
    r_mid = solve_diurnal_med_python(
        cfg, forcing=forcing, integrator="rk4_substep", max_substep_s=0.1
    )
    err_coarse = abs(float(r_coarse.t_k_1[-1]) - t_ref)
    err_mid = abs(float(r_mid.t_k_1[-1]) - t_ref)
    assert err_mid <= err_coarse + 1.0e-12
    assert err_mid < 1.0e-6


# ===========================================================================
# Suite 5: TV-PAR-3C 24-Hr Conservation, Monotonicity, Step-Halving & ABI
# ===========================================================================
@pytest.mark.parametrize("preset_name", tuple(PRESET_CONFIGS))
def test_suite5_preset_conservation_monotonicity_and_step_halving(
    preset_name: str,
    preset_results_60s: dict[str, DiurnalResult],
    preset_results_30s: dict[str, DiurnalResult],
) -> None:
    """Assert 24-hr conservation, per-step active monotonicity, First-Law split & step-halving."""
    cfg = PRESET_CONFIGS[preset_name]
    r60 = preset_results_60s[preset_name]
    r30 = preset_results_30s[preset_name]
    s = r60.summary

    assert s.solver_status_code is SolverStatusCode.OK
    assert s.m_distillate_total_kg > 0.0
    assert s.residual_water_mass < 1.0e-6
    assert s.residual_salt_mass < 1.0e-6
    assert s.residual_energy < 1.0e-5

    # Step-halving convergence (dt=60s vs dt=30s) < 1e-4
    rel_step = (
        abs(r60.summary.m_distillate_total_kg - r30.summary.m_distillate_total_kg)
        / r30.summary.m_distillate_total_kg
    )
    assert rel_step < 1.0e-4

    # First-Law energy split closure
    assert r60.diagnostics is not None
    diag = r60.diagnostics
    assert diag.e_ap_inc_j == pytest.approx(diag.e_loss_opt_j + s.q_solar_total_j, rel=1.0e-12)
    q_split_sum = (
        s.q_loss_1_total_j + s.q_hull_total_j + diag.delta_h_streams_net_j + diag.delta_h_1_j
    )
    assert q_split_sum == pytest.approx(s.q_solar_total_j, rel=1.0e-5)

    # San Diego Stage-1 salt storage check
    if preset_name == "san_diego_clear_summer":
        delta_m_salt_1 = cfg.holdup_mass_1_kg * (float(r60.s_1_kg_kg[-1]) - cfg.s_sea_kg_kg)
        assert delta_m_salt_1 > 0.0
        assert delta_m_salt_1 == pytest.approx(0.02807, rel=2.0e-2)

    # FFI ABI v1 8*K + 86 buffer pack/unpack round-trip + unused stage zero-padding
    _assert_telemetry_abi_roundtrip(r60, cfg.n_stages)
    assert diag.k_peak == int(np.argmax(r60.m_dot_distillate_total_kg_s))

    # Per-step active-stage monotonicity & mass/salt/energy conservation (< 1e-6)
    u_hull_eff = (
        cfg.u_hull_0_w_m2_k + cfg.k_wave_hull * math.pow(math.pi * cfg.hs_m / cfg.tp_s, 0.8)
        if cfg.hs_m > 0.0
        else cfg.u_hull_0_w_m2_k
    )
    active_indices = np.flatnonzero(r60.step_status_code == 0.0)
    assert active_indices.size > 0

    for k in active_indices:
        cas = solve_med_cascade(
            t_k_1=float(r60.t_k_1[k]),
            s_1=float(r60.s_1_kg_kg[k]),
            n_stages=cfg.n_stages,
            u_wall_w_m2_k=cfg.u_wall_w_m2_k,
            a_wall_m2=cfg.a_wall_m2,
            u_hull_w_m2_k=u_hull_eff,
            a_hull_m2=cfg.a_hull_m2,
            t_sea_k=cfg.t_sea_k,
            s_sea=cfg.s_sea_kg_kg,
            recovery_ratio=cfg.recovery_ratio,
            compute_scaling=False,
        )
        assert cas.status is SolverStatusCode.OK
        # Strict temperature monotonicity T_1 > T_2 > ... > T_N > T_sea
        for i in range(1, cfg.n_stages):
            assert cas.t_k_stages[i - 1] > cas.t_k_stages[i]
            assert cas.t_v_stages[i - 1] > cas.t_k_stages[i]
        assert cas.t_k_stages[-1] > cfg.t_sea_k
        assert cas.t_v_stages[-1] > cfg.t_sea_k

        # Per-stage mass, salt, and enthalpy balances for Stages 2..N
        for i in range(1, cfg.n_stages):
            mb_prev = cas.m_dot_brine_stages_kg_s[i - 1]
            mb_curr = cas.m_dot_brine_stages_kg_s[i]
            md_curr = cas.m_dot_distillate_stages_kg_s[i]
            assert abs(mb_prev - (md_curr + mb_curr)) / mb_prev < 1.0e-6

            salt_prev = mb_prev * cas.s_stages_kg_kg[i - 1]
            salt_curr = mb_curr * cas.s_stages_kg_kg[i]
            assert abs(salt_prev - salt_curr) / max(salt_prev, 1.0e-12) < 1.0e-6

            e_stage_in = (
                mb_prev * h_sw(cas.t_k_stages[i - 1], cas.s_stages_kg_kg[i - 1])
                + cas.q_wall_stages_w[i]
            )
            e_stage_out = md_curr * h_vapor(cas.t_k_stages[i], cas.t_v_stages[i]) + mb_curr * h_sw(
                cas.t_k_stages[i], cas.s_stages_kg_kg[i]
            )
            assert abs(e_stage_in - e_stage_out) / max(abs(e_stage_in), 1.0) < 1.0e-6


@pytest.mark.parametrize("preset_name", ("san_diego_clear_summer", "coastal_marine_layer"))
def test_suite5_rk45_vs_rk4_substep_parity_and_telemetry_abi_roundtrip(
    preset_name: str,
    preset_results_60s: dict[str, DiurnalResult],
) -> None:
    """Assert ``rk45`` vs ``rk4_substep`` parity (``< 1e-5``) and ``8*K + 86`` ABI round-trip."""
    cfg = PRESET_CONFIGS[preset_name]
    r_rk45 = preset_results_60s[preset_name]
    r_rk4 = solve_diurnal_med_python(cfg, dt_s=60.0, integrator="rk4_substep")

    rel_md = (
        abs(r_rk45.summary.m_distillate_total_kg - r_rk4.summary.m_distillate_total_kg)
        / r_rk45.summary.m_distillate_total_kg
    )
    assert rel_md < 1.0e-5
    assert r_rk4.summary.residual_energy < 1.0e-5

    # FFI ABI v1 8*K + 86 buffer pack/unpack round-trip + unused stage zero-padding
    _assert_telemetry_abi_roundtrip(r_rk45, cfg.n_stages)
    assert r_rk45.diagnostics is not None
    assert r_rk45.diagnostics.k_peak == int(np.argmax(r_rk45.m_dot_distillate_total_kg_s))


# ===========================================================================
# Suite 6: Both Optical Tracking Outcomes, Concentrator Trade-Off & 2D Sweep
# ===========================================================================
def test_suite6_optical_tracking_outcomes_both_directions(
    preset_results_60s: dict[str, DiurnalResult],
) -> None:
    """Verify tracking wins in San Diego and fixed-zenith wins in high-pitch resonance."""
    # 1. San Diego Clear Summer: idealized diurnal tracking strongly outperforms fixed zenith
    sd_tracked = preset_results_60s["san_diego_clear_summer"]
    sd_fixed_cfg = get_preset("san_diego_clear_summer").model_copy(
        update={"optical_tracking_mode": OpticalTrackingMode.FIXED_ZENITH}
    )
    sd_fixed = solve_diurnal_med_python(sd_fixed_cfg, dt_s=60.0)
    assert sd_tracked.summary.q_solar_total_j > 6.0 * sd_fixed.summary.q_solar_total_j
    assert sd_tracked.summary.m_distillate_total_kg > 6.0 * sd_fixed.summary.m_distillate_total_kg
    assert sd_tracked.summary.m_distillate_total_kg == pytest.approx(64.81, rel=1.0e-2)
    assert sd_fixed.summary.m_distillate_total_kg == pytest.approx(9.82, rel=1.0e-2)

    # 2. High-pitch stress test (Over-Focused Tilt Miss with Hs=7.5m, Tp=14s, zeta=0.05)
    hp_tracked_cfg = get_preset("over_focused_tilt_miss").model_copy(
        update={"hs_m": 7.5, "tp_s": 14.0, "damping_zeta": 0.05}
    )
    hp_fixed_cfg = hp_tracked_cfg.model_copy(
        update={"optical_tracking_mode": OpticalTrackingMode.FIXED_ZENITH}
    )
    hp_tracked = solve_diurnal_med_python(hp_tracked_cfg, dt_s=60.0)
    hp_fixed = solve_diurnal_med_python(hp_fixed_cfg, dt_s=60.0)
    assert hp_fixed.summary.m_distillate_total_kg > hp_tracked.summary.m_distillate_total_kg
    assert hp_fixed.summary.m_distillate_total_kg == pytest.approx(6.59, rel=2.0e-2)
    assert hp_tracked.summary.m_distillate_total_kg == pytest.approx(6.06, rel=2.0e-2)


def test_suite6_calm_water_concentration_thermal_loss_benefit() -> None:
    """Verify higher C shrinks A_abs = A_ap/C, cutting receiver loss and raising yield."""
    base_calm = get_preset("san_diego_clear_summer").model_copy(
        update={
            "hs_m": 0.0,
            "peak_dhi_w_m2": 0.0,
            "optical_tracking_mode": OpticalTrackingMode.DIURNAL_TRACKING,
        }
    )
    res_1x = solve_diurnal_med_python(
        base_calm.model_copy(update={"concentration_ratio": 1.0}), dt_s=60.0
    )
    res_6x = solve_diurnal_med_python(
        base_calm.model_copy(update={"concentration_ratio": 6.0}), dt_s=60.0
    )
    assert res_6x.summary.q_loss_1_total_j < res_1x.summary.q_loss_1_total_j
    assert res_6x.summary.m_distillate_total_kg > res_1x.summary.m_distillate_total_kg


def test_suite6_compact_2d_tradespace_sweep() -> None:
    """Verify ``sweep_tradespace_2d_python`` matches ``SweepPlaneIdx`` base-SI layout."""
    base_cfg = get_preset("coastal_marine_layer")
    grid = sweep_tradespace_2d_python(
        base_cfg,
        stages=[1, 6, 12],
        concentrations=[1.0, 5.0],
        dt_s=120.0,
    )
    assert grid.shape == (5, 3, 2)
    assert grid.dtype == _F8_LE
    assert bool(np.all(np.isfinite(grid)))

    md_plane = grid[int(SweepPlaneIdx.M_DISTILLATE_KG)]
    gor_plane = grid[int(SweepPlaneIdx.GOR)]
    status_plane = grid[int(SweepPlaneIdx.CELL_STATUS_CODE)]

    assert bool(np.all(md_plane >= 0.0))
    assert bool(np.all(gor_plane >= 0.0))
    assert set(np.unique(status_plane)).issubset({-1.0, 0.0, 1.0})
    # Multi-effect stage stacking increases yield from N=1 to N=6 at C=1.0
    assert md_plane[1, 0] > md_plane[0, 0]


# ===========================================================================
# Suite 7: Global Cascade Convergence, Trajectory Extrema & Pre-Solve Guards
# ===========================================================================
@pytest.mark.parametrize(
    (
        "label",
        "n_stages",
        "t_k_1",
        "s_1",
        "recovery_ratio",
        "u_hull",
        "exp_kg_hr",
    ),
    [
        ("N6_50C_Rw10_hull125", 6, 323.15, 0.035, 0.10, 2500.0, 4.596925),
        ("N12_80C_Rw45_hull125", 12, 353.15, 0.035, 0.45, 2500.0, 8.750833),
        ("N6_50C_Rw10_hull25", 6, 323.15, 0.035, 0.10, 500.0, 2.298357),
        (
            "SanDiego_N12_1005",
            12,
            346.343060,
            0.035473765,
            0.45,
            2500.0 + 1200.0 * math.pow(math.pi * 0.8 / 10.0, 0.8),
            7.766160,
        ),
    ],
)
def test_suite7_cascade_cold_flat_warm_global_convergence(
    label: str,
    n_stages: int,
    t_k_1: float,
    s_1: float,
    recovery_ratio: float,
    u_hull: float,
    exp_kg_hr: float,
) -> None:
    """Verify cold, flat, and warm starts converge identically (< 1e-11) on hard regimes."""
    c_cold = solve_med_cascade(
        t_k_1=t_k_1,
        s_1=s_1,
        n_stages=n_stages,
        u_wall_w_m2_k=5200.0,
        a_wall_m2=0.020,
        u_hull_w_m2_k=u_hull,
        a_hull_m2=0.050,
        t_sea_k=293.15,
        s_sea=0.035,
        recovery_ratio=recovery_ratio,
        warm_start=None,
    )
    c_flat = solve_med_cascade(
        t_k_1=t_k_1,
        s_1=s_1,
        n_stages=n_stages,
        u_wall_w_m2_k=5200.0,
        a_wall_m2=0.020,
        u_hull_w_m2_k=u_hull,
        a_hull_m2=0.050,
        t_sea_k=293.15,
        s_sea=0.035,
        recovery_ratio=recovery_ratio,
        warm_start=([t_k_1] * n_stages, [s_1] * n_stages),
    )
    c_warm = solve_med_cascade(
        t_k_1=t_k_1,
        s_1=s_1,
        n_stages=n_stages,
        u_wall_w_m2_k=5200.0,
        a_wall_m2=0.020,
        u_hull_w_m2_k=u_hull,
        a_hull_m2=0.050,
        t_sea_k=293.15,
        s_sea=0.035,
        recovery_ratio=recovery_ratio,
        warm_start=(list(c_cold.t_k_stages), list(c_cold.s_stages_kg_kg)),
    )

    assert c_cold.status is SolverStatusCode.OK, label
    assert c_flat.status is SolverStatusCode.OK, label
    assert c_warm.status is SolverStatusCode.OK, label
    assert abs(c_cold.m_dot_distillate_total_kg_s - c_flat.m_dot_distillate_total_kg_s) < 1.0e-11
    assert abs(c_cold.m_dot_distillate_total_kg_s - c_warm.m_dot_distillate_total_kg_s) < 1.0e-11
    assert c_cold.m_dot_distillate_total_kg_s * 3600.0 == pytest.approx(exp_kg_hr, rel=1.0e-5)

    # Explicit wall & hull heat-transfer equation closure (< 1e-6)
    ua_wall = 5200.0 * 0.020
    ua_hull = u_hull * 0.050
    for i in range(1, n_stages):
        q_cond_i = ua_wall * (c_cold.t_v_stages[i - 1] - c_cold.t_k_stages[i])
        assert (
            abs(c_cold.q_wall_stages_w[i] - q_cond_i) / max(c_cold.q_wall_stages_w[i], 1.0)
            < 1.0e-6
        ), label
    q_hull_cond = ua_hull * (c_cold.t_v_stages[-1] - 293.15)
    assert abs(c_cold.q_hull_w - q_hull_cond) / max(c_cold.q_hull_w, 1.0) < 1.0e-6, label


def test_suite7_flash_infeasible_low_recovery_returns_infeasible() -> None:
    """Verify flash-infeasible low-R_w corners return -1 and 100 random corners close < 1e-7."""
    # Known flash-infeasible low-recovery high-N corners (must NOT return fake OK)
    c_sd12_low = solve_med_cascade(
        t_k_1=335.0,
        s_1=0.035,
        n_stages=12,
        u_wall_w_m2_k=5200.0,
        a_wall_m2=0.020,
        u_hull_w_m2_k=2500.0 + 1200.0 * math.pow(math.pi * 0.8 / 10.0, 0.8),
        a_hull_m2=0.050,
        t_sea_k=293.15,
        s_sea=0.035,
        recovery_ratio=0.10,
    )
    assert c_sd12_low.status is SolverStatusCode.INFEASIBLE_OR_NONCONVERGED

    c_trial68 = solve_med_cascade(
        t_k_1=362.99,
        s_1=0.035,
        n_stages=12,
        u_wall_w_m2_k=192.2,
        a_wall_m2=1.0,
        u_hull_w_m2_k=808.9,
        a_hull_m2=1.0,
        t_sea_k=293.15,
        s_sea=0.035,
        recovery_ratio=0.105,
    )
    assert c_trial68.status is SolverStatusCode.INFEASIBLE_OR_NONCONVERGED

    # 100 deterministic seeded random corners: every OK return MUST close all equations < 1e-7
    rng = random.Random(2026)
    ok_count = 0
    for _ in range(100):
        n_s = rng.randint(2, MAX_STAGES)
        t_sea = rng.uniform(280.0, 305.0)
        t_1 = rng.uniform(t_sea + 1.0, 405.0)
        s_1 = rng.uniform(0.010, 0.060)
        r_w = rng.uniform(0.10, 0.65)
        ua_wall = rng.uniform(20.0, 500.0)
        ua_hull = rng.uniform(20.0, 1000.0)

        sol = solve_med_cascade(
            t_k_1=t_1,
            s_1=s_1,
            n_stages=n_s,
            u_wall_w_m2_k=ua_wall,
            a_wall_m2=1.0,
            u_hull_w_m2_k=ua_hull,
            a_hull_m2=1.0,
            t_sea_k=t_sea,
            s_sea=s_1,
            recovery_ratio=r_w,
        )
        if sol.status is not SolverStatusCode.OK:
            continue

        ok_count += 1
        assert sol.m_dot_feed_kg_s > 0.0
        assert (
            abs(sol.m_dot_distillate_total_kg_s / sol.m_dot_feed_kg_s - r_w) < 1.0e-7
        )
        for i in range(1, n_s):
            q_wall_cond = ua_wall * (sol.t_v_stages[i - 1] - sol.t_k_stages[i])
            assert abs(sol.q_wall_stages_w[i] - q_wall_cond) / max(q_wall_cond, 1.0) < 1.0e-7
            mb_prev = sol.m_dot_brine_stages_kg_s[i - 1]
            mb_curr = sol.m_dot_brine_stages_kg_s[i]
            md_curr = sol.m_dot_distillate_stages_kg_s[i]
            assert abs(mb_prev - (md_curr + mb_curr)) / mb_prev < 1.0e-7
            salt_prev = mb_prev * sol.s_stages_kg_kg[i - 1]
            salt_curr = mb_curr * sol.s_stages_kg_kg[i]
            assert abs(salt_prev - salt_curr) / max(salt_prev, 1.0e-12) < 1.0e-7
            e_in = (
                mb_prev * h_sw(sol.t_k_stages[i - 1], sol.s_stages_kg_kg[i - 1])
                + sol.q_wall_stages_w[i]
            )
            e_out = md_curr * h_vapor(sol.t_k_stages[i], sol.t_v_stages[i]) + mb_curr * h_sw(
                sol.t_k_stages[i], sol.s_stages_kg_kg[i]
            )
            assert abs(e_in - e_out) / max(abs(e_in), 1.0) < 1.0e-7

        q_hull_cond = ua_hull * (sol.t_v_stages[-1] - t_sea)
        assert abs(sol.q_hull_w - q_hull_cond) / max(q_hull_cond, 1.0) < 1.0e-7

    assert ok_count >= 50


def test_suite7_small_recovery_10min_and_san_diego_n12_diurnal() -> None:
    """Verify 10-min low-recovery run and San Diego N=12 run finish with zero faulted steps."""
    cfg_10m = SimulationConfig(
        aperture_area_m2=2.0,
        concentration_ratio=5.0,
        n_stages=6,
        u_wall_w_m2_k=5200.0,
        a_wall_m2=0.020,
        u_hull_override_w_m2_k=2500.0,
        a_hull_m2=0.050,
        t_sea_k=293.15,
        s_sea_kg_kg=0.035,
        recovery_ratio=0.10,
        holdup_mass_1_kg=1.0,
        hs_m=0.0,
    )
    f_10m = DiurnalForcing(
        time_s=np.linspace(0.0, 600.0, 11, dtype=_F8_LE),
        dni_w_m2=np.full(11, 1000.0, dtype=_F8_LE),
        dhi_w_m2=np.zeros(11, dtype=_F8_LE),
        solar_zenith_rad=np.zeros(11, dtype=_F8_LE),
    )
    r_10m = solve_diurnal_med_python(cfg_10m, forcing=f_10m, integrator="rk45")
    assert r_10m.summary.solver_status_code is SolverStatusCode.OK
    assert not bool(np.any(r_10m.step_status_code == -1.0))
    assert r_10m.summary.m_distillate_total_kg == pytest.approx(0.676571, rel=1.0e-4)
    assert r_10m.summary.residual_energy < 1.0e-5

    cfg_sd12 = get_preset("san_diego_clear_summer").model_copy(update={"n_stages": 12})
    r_sd12 = solve_diurnal_med_python(cfg_sd12, dt_s=60.0, integrator="rk45")
    assert r_sd12.summary.solver_status_code is SolverStatusCode.OK
    assert not bool(np.any(r_sd12.step_status_code == -1.0))
    assert r_sd12.summary.m_distillate_total_kg == pytest.approx(78.453179, rel=1.0e-4)
    assert r_sd12.summary.residual_energy < 1.0e-5
    _assert_telemetry_abi_roundtrip(r_sd12, 12)


def test_suite7_coarse_vs_fine_accepted_trajectory_extrema_and_activity() -> None:
    """Verify coarse dt=60s matches fine dt=0.25s on mid-interval peaks, margins & activity."""
    cfg_hot = SimulationConfig(
        aperture_area_m2=25.0,
        concentration_ratio=3.0,
        n_stages=1,
        holdup_mass_1_kg=1.0,
        u_win_w_m2_k=10.0,
        ua_shell_w_k=50.0,
        u_hull_override_w_m2_k=500.0,
        a_hull_m2=0.010,
        tau_clean=1.0,
        tau_spray=1.0,
        alpha_vol=1.0,
        t_sea_k=310.0,
        t_amb_k=280.0,
        s_sea_kg_kg=0.035,
        hs_m=0.0,
    )

    integrators: tuple[Literal["rk45", "rk4_substep"], ...] = ("rk45", "rk4_substep")
    for dt in (60.0, 0.25):
        n_pts = round(60.0 / dt) + 1
        t_grid = np.linspace(0.0, 60.0, n_pts, dtype=_F8_LE)
        forcing_hot = DiurnalForcing(
            time_s=t_grid,
            dni_w_m2=1428.0 * (1.0 - t_grid / 60.0),
            dhi_w_m2=np.zeros(n_pts, dtype=_F8_LE),
            solar_zenith_rad=np.zeros(n_pts, dtype=_F8_LE),
        )
        for integ in integrators:
            res = solve_diurnal_med_python(cfg_hot, forcing=forcing_hot, integrator=integ)
            assert res.summary.solver_status_code is SolverStatusCode.OK
            assert res.summary.t_k_1_peak == pytest.approx(408.098, abs=0.01)
            assert res.summary.min_scaling_margin_k == pytest.approx(-13.124, abs=0.02)
            assert res.summary.m_distillate_total_kg == pytest.approx(0.01009326, rel=2.0e-4)

    # Dormant-endpoints mid-interval active pulse: endpoints status=1, whole-run status=0 (OK)
    # Astra exact fixture: n_stages=1, M_1=1, u_win=50, C=1, ua_shell=50, t_amb=290, dni=1000
    cfg_short_astra = SimulationConfig(
        n_stages=1,
        holdup_mass_1_kg=1.0,
        u_win_w_m2_k=50.0,
        concentration_ratio=1.0,
        ua_shell_w_k=50.0,
        t_amb_k=290.0,
        hs_m=0.0,
    )
    for dt in (60.0, 0.25):
        n_pts = round(60.0 / dt) + 1
        t_grid = np.linspace(0.0, 60.0, n_pts, dtype=_F8_LE)
        forcing_short = DiurnalForcing(
            time_s=t_grid,
            dni_w_m2=1000.0 * (1.0 - t_grid / 60.0),
            dhi_w_m2=np.zeros(n_pts, dtype=_F8_LE),
            solar_zenith_rad=np.zeros(n_pts, dtype=_F8_LE),
        )
        for integ in integrators:
            res = solve_diurnal_med_python(
                cfg_short_astra, forcing=forcing_short, integrator=integ
            )
            assert float(res.step_status_code[0]) == 1.0
            assert float(res.step_status_code[-1]) == 1.0
            assert res.summary.solver_status_code is SolverStatusCode.OK
            assert res.summary.m_distillate_total_kg == pytest.approx(0.003786, rel=2.0e-3)


def test_suite7_unified_presolve_parameter_validation() -> None:
    """Verify solve_diurnal_med_python & sweep_tradespace_2d_python enforce FFI bounds up front."""
    bad_wave = get_preset("over_focused_tilt_miss").model_copy(
        update={"hs_m": 8.0, "tp_s": 14.0, "damping_zeta": 0.05}
    )
    with pytest.raises(ValueError, match="THETA_MAX_RAD"):
        solve_diurnal_med_python(bad_wave)

    with pytest.raises(ValueError, match="THETA_MAX_RAD"):
        sweep_tradespace_2d_python(bad_wave, stages=[6], concentrations=[5.0])

    base_cfg = get_preset("coastal_marine_layer")
    with pytest.raises(ValidationError):
        sweep_tradespace_2d_python(base_cfg, stages=[4], concentrations=[16.0])

    with pytest.raises(ValidationError):
        sweep_tradespace_2d_python(base_cfg, stages=[13], concentrations=[3.0])


def test_suite7_san_diego_single_stage_15m2_full_day_no_2ulp_abort() -> None:
    """Verify San Diego N=1 A_ap=15 m^2 completes 24 h without 2-ULP Newton abort."""
    cfg_15 = get_preset("san_diego_clear_summer").model_copy(
        update={"n_stages": 1, "aperture_area_m2": 15.0}
    )
    integrators: tuple[Literal["rk45", "rk4_substep"], ...] = ("rk45", "rk4_substep")
    for integ in integrators:
        res = solve_diurnal_med_python(cfg_15, dt_s=60.0, integrator=integ)
        s = res.summary
        assert s.solver_status_code is SolverStatusCode.OK
        assert not bool(np.any(res.step_status_code == -1.0))
        assert s.m_distillate_total_kg == pytest.approx(112.41837204, rel=1.0e-5)
        assert s.t_k_1_peak == pytest.approx(354.687185, abs=5.0e-3)
        assert s.residual_water_mass < 1.0e-6
        assert s.residual_salt_mass < 1.0e-6
        assert s.residual_energy < 1.0e-5
