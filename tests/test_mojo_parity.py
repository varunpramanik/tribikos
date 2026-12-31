"""Milestone 2.5 Mojo 1.3.0 AVX2 SIMD parity, determinism, entry-guard & benchmark tests."""

from __future__ import annotations

import math
import random
import subprocess
import time
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from tribikos.kernels import (
    integrate_wave_optics_mojo,
    is_mojo_available,
    load_mojo_kernels,
    mojo_extension_path,
    solve_diurnal_med_mojo,
    sweep_tradespace_2d_mojo,
)
from tribikos.physics.boiler import solve_diurnal_med_python
from tribikos.physics.cascade import effective_hull_u_w_m2_k
from tribikos.physics.optics import (
    DiurnalForcing,
    beam_capture_analytical,
    beam_capture_midpoint_rays,
    generate_diurnal_forcing,
    max_pitch_amplitude_rad,
)
from tribikos.physics.presets import PRESET_CONFIGS, get_preset, sweep_tradespace_2d_python
from tribikos.physics.seawater import h_sw, stored_thermal_exergy_j
from tribikos.schemas import (
    FFI_ABI_VERSION,
    MAX_STAGES,
    STAGE_PROFILE_FIELD_COUNT,
    SUMMARY_VECTOR_LEN,
    SWEEP_PLANE_COUNT,
    TELEMETRY_CHANNEL_COUNT,
    DiurnalResult,
    OpticalTrackingMode,
    ParamIdx,
    SimulationConfig,
    SolverStatusCode,
    SweepPlaneIdx,
    telemetry_buffer_len,
)

_F8_LE = np.dtype("<f8")
_SENTINEL = -777.0


def _pack_config_params(config: SimulationConfig) -> NDArray[np.float64]:
    u_hull = (
        config.u_hull_override_w_m2_k
        if config.u_hull_override_w_m2_k is not None
        else effective_hull_u_w_m2_k(
            config.hs_m,
            config.tp_s,
            u_hull_0=config.u_hull_0_w_m2_k,
            k_wave=config.k_wave_hull,
        )
    )
    theta_max = (
        config.theta_max_override_rad
        if config.theta_max_override_rad is not None
        else max_pitch_amplitude_rad(
            config.hs_m,
            config.tp_s,
            config.damping_zeta,
            t_n_pitch_s=config.t_n_pitch_s,
        )
    )
    return config.to_params_f64(u_hull_eff=u_hull, theta_max_rad=theta_max)


def _assert_diurnal_parity(
    r_py: DiurnalResult,
    r_mj: DiurnalResult,
    *,
    n_stages: int,
    rtol: float = 1.0e-5,
    margin_atol: float = 1.0e-4,
) -> None:
    """Assert pure-SI Python <-> Mojo parity on summary, stage profiles & conservation."""
    sp = r_py.summary
    sm = r_mj.summary

    assert sm.ffi_abi_version_echo == FFI_ABI_VERSION
    assert sm.solver_status_code is sp.solver_status_code
    assert sm.residual_water_mass < 1.0e-6
    assert sm.residual_salt_mass < 1.0e-6
    assert sm.residual_energy < 1.0e-5

    assert sm.m_distillate_total_kg == pytest.approx(sp.m_distillate_total_kg, rel=rtol, abs=1e-9)
    assert sm.gor == pytest.approx(sp.gor, rel=rtol, abs=1e-9)
    assert sm.t_k_1_peak == pytest.approx(sp.t_k_1_peak, rel=rtol, abs=1e-5)
    assert sm.s_max_kg_kg == pytest.approx(sp.s_max_kg_kg, rel=rtol, abs=1e-9)
    assert abs(sm.min_scaling_margin_k - sp.min_scaling_margin_k) < margin_atol
    assert sm.q_solar_total_j == pytest.approx(sp.q_solar_total_j, rel=rtol, abs=1e-6)
    assert sm.q_hull_total_j == pytest.approx(sp.q_hull_total_j, rel=rtol, abs=1e-6)
    assert sm.q_loss_1_total_j == pytest.approx(sp.q_loss_1_total_j, rel=rtol, abs=1e-6)
    assert sm.exergy_thermal_in_total_j == pytest.approx(
        sp.exergy_thermal_in_total_j, rel=rtol, abs=1e-6
    )

    assert len(r_mj.stage_profiles) == n_stages
    assert len(r_py.stage_profiles) == n_stages
    for p_py, p_mj in zip(r_py.stage_profiles, r_mj.stage_profiles, strict=True):
        assert p_mj.stage_index == p_py.stage_index
        assert p_mj.t_k_peak == pytest.approx(p_py.t_k_peak, rel=rtol, abs=1e-5)
        assert p_mj.t_v_peak == pytest.approx(p_py.t_v_peak, rel=rtol, abs=1e-5)
        assert p_mj.bpe_peak_k == pytest.approx(p_py.bpe_peak_k, rel=rtol, abs=1e-6)
        assert p_mj.salinity_peak_kg_kg == pytest.approx(
            p_py.salinity_peak_kg_kg, rel=rtol, abs=1e-8
        )
        assert abs(p_mj.min_scaling_margin_k - p_py.min_scaling_margin_k) < margin_atol
        assert p_mj.m_distillate_kg == pytest.approx(p_py.m_distillate_kg, rel=rtol, abs=1e-8)


# ===========================================================================
# 1. Binary Presence, Import & Kaby Lake AVX2 Codegen Audit (0 zmm, >0 ymm)
# ===========================================================================
def test_mojo_binary_and_avx2_codegen_no_zmm() -> None:
    """Verify tribikos_kernels.so exists, loads, emits AVX2 ymm, and has 0 AVX-512 zmm."""
    so_path = mojo_extension_path()
    assert so_path.is_file(), f"Missing compiled Mojo shared library at {so_path}"
    assert is_mojo_available() is True

    mod = load_mojo_kernels()
    for fn_name in (
        "solve_diurnal_med_mojo",
        "sweep_tradespace_2d_mojo",
        "integrate_wave_optics_mojo",
    ):
        assert hasattr(mod, fn_name)

    proc = subprocess.run(
        ["objdump", "-d", str(so_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    disasm = proc.stdout
    zmm_count = sum(1 for line in disasm.splitlines() if "%zmm" in line)
    ymm_count = sum(1 for line in disasm.splitlines() if "%ymm" in line)
    assert zmm_count == 0, f"AVX-512 zmm instructions detected on Kaby Lake target: {zmm_count}"
    assert ymm_count > 0, "Expected 256-bit AVX2 ymm vector instructions in tribikos_kernels.so"


# ===========================================================================
# 2. Wave-Optics Kernel (TV-OPT-2A..2E, Extreme Tail, K=0, C=14.3455)
# ===========================================================================
@pytest.mark.parametrize(
    ("test_id", "conc", "off_axis_rad", "expected_analytical"),
    [
        ("TV-OPT-2A", 3.0, 0.08726646, 1.00000000),
        ("TV-OPT-2B", 6.0, 0.16744808, 0.50000000),
        ("TV-OPT-2C", 15.0, 0.09500042, 0.07864960),
        ("TV-OPT-2D", 15.0, 0.13962634, 0.00013343),
    ],
)
def test_wave_optics_mojo_tv_opt_2a_to_2d(
    test_id: str,
    conc: float,
    off_axis_rad: float,
    expected_analytical: float,
) -> None:
    """Assert integrate_wave_optics_mojo matches analytical (<1e-4) & midpoint (<1e-6)."""
    angles = np.array([off_axis_rad, -off_axis_rad], dtype=_F8_LE)
    eta = integrate_wave_optics_mojo(angles, conc, 0.020)
    ref_analytical = beam_capture_analytical(off_axis_rad, conc, 0.020)
    ref_midpoint = beam_capture_midpoint_rays(off_axis_rad, conc, 0.020, num_rays=256)

    assert eta.shape == (2,)
    assert eta.dtype == _F8_LE
    assert abs(float(eta[0]) - expected_analytical) < 1.0e-4, test_id
    assert abs(float(eta[0]) - ref_analytical) < 1.0e-4, test_id
    assert abs(float(eta[0]) - ref_midpoint) < 1.0e-6, test_id
    assert float(eta[1]) == pytest.approx(float(eta[0]), abs=1.0e-14), test_id


def test_wave_optics_mojo_extreme_tail_zero_len_and_batch_vectors() -> None:
    """Verify extreme-tail zeroing, K=0 empty input, prime batches, and C=14.3455."""
    # Empty K = 0 batch
    empty_in = np.empty(0, dtype=_F8_LE)
    empty_out = integrate_wave_optics_mojo(empty_in, 5.0, 0.020)
    assert empty_out.shape == (0,)

    # Extreme tail where z_hi <= z_lo -> exact 0.0
    far_angles = np.array([0.80, 1.20, -1.50], dtype=_F8_LE)
    far_eta = integrate_wave_optics_mojo(far_angles, 15.0, 0.005)
    assert np.all(far_eta == 0.0)

    # Prime-length (13) and full-day (1441) multi-angle batch at C=14.3455, sigma=0.005
    for length in (13, 1441):
        angles = np.linspace(-0.25, 0.25, length, dtype=_F8_LE)
        eta = integrate_wave_optics_mojo(angles, 14.3455, 0.005)
        for k in range(0, length, max(1, length // 25)):
            ref_m = beam_capture_midpoint_rays(float(angles[k]), 14.3455, 0.005, num_rays=256)
            ref_a = beam_capture_analytical(float(angles[k]), 14.3455, 0.005)
            assert abs(float(eta[k]) - ref_m) < 1.0e-6
            assert abs(float(eta[k]) - ref_a) < 1.0e-4


@pytest.mark.parametrize(
    ("label", "conc", "theta_max", "bias_rad", "sigma_beam", "mode"),
    [
        ("TV-OPT-2E-1", 15.0, 0.51302880, 0.0, 0.020, OpticalTrackingMode.DIURNAL_TRACKING),
        ("TV-OPT-2E-2", 15.0, 0.51302880, 0.3500, 0.020, OpticalTrackingMode.FIXED_ZENITH),
        ("TV-OPT-2E-3", 15.0, 0.78500000, 0.3500, 0.005, OpticalTrackingMode.FIXED_ZENITH),
        ("C14.3455_narrow", 14.3455, 0.78500000, 0.0, 0.005, OpticalTrackingMode.DIURNAL_TRACKING),
    ],
)
def test_wave_phase_homogenization_mojo_vs_python_tv_opt_2e(
    label: str,
    conc: float,
    theta_max: float,
    bias_rad: float,
    sigma_beam: float,
    mode: OpticalTrackingMode,
) -> None:
    """Verify Mojo 256-pt AVX2 wave homogenization matches Python on TV-OPT-2E & C=14.3455."""
    cfg = SimulationConfig(
        aperture_area_m2=1.0,
        concentration_ratio=conc,
        n_stages=1,
        tau_clean=1.0,
        tau_spray=1.0,
        alpha_vol=1.0,
        sigma_beam_rad=sigma_beam,
        theta_max_override_rad=theta_max,
        optical_tracking_mode=mode,
        hs_m=0.0,
    )
    forcing = DiurnalForcing(
        time_s=np.array([0.0, 60.0], dtype=_F8_LE),
        dni_w_m2=np.array([1000.0, 1000.0], dtype=_F8_LE),
        dhi_w_m2=np.zeros(2, dtype=_F8_LE),
        solar_zenith_rad=np.array([bias_rad, bias_rad], dtype=_F8_LE),
    )
    r_py = solve_diurnal_med_python(cfg, forcing=forcing)
    r_mj = solve_diurnal_med_mojo(cfg, forcing=forcing)
    assert float(r_mj.q_solar_w[0]) == pytest.approx(float(r_py.q_solar_w[0]), rel=1.0e-12), label
    assert r_mj.summary.q_solar_total_j == pytest.approx(
        r_py.summary.q_solar_total_j, rel=1.0e-10
    ), label


# ===========================================================================
# 3. Diurnal Python <-> Mojo Parity (TV-PAR-3C, All 4 Presets + Edge Cases)
# ===========================================================================
@pytest.mark.parametrize("preset_name", tuple(PRESET_CONFIGS))
def test_diurnal_parity_all_four_frozen_presets(preset_name: str) -> None:
    """Assert Python <-> Mojo < 1e-5 parity, conservation & zero-padding on all 4 presets."""
    cfg = PRESET_CONFIGS[preset_name]
    forcing = generate_diurnal_forcing(cfg, dt_s=60.0)

    r_py = solve_diurnal_med_python(cfg, forcing=forcing)
    r_mj = solve_diurnal_med_mojo(cfg, forcing=forcing)
    _assert_diurnal_parity(r_py, r_mj, n_stages=cfg.n_stages)

    # Also verify raw FFI buffer unused stage slots [N..11] are strictly 0.0
    mod = load_mojo_kernels()
    params = _pack_config_params(cfg)
    raw_buf = np.full(telemetry_buffer_len(forcing.num_steps), _SENTINEL, dtype=_F8_LE)
    ret_status = mod.solve_diurnal_med_mojo(
        params,
        forcing.time_s,
        forcing.dni_w_m2,
        forcing.dhi_w_m2,
        forcing.solar_zenith_rad,
        raw_buf,
    )
    assert ret_status == int(r_py.summary.solver_status_code)
    base_stg = TELEMETRY_CHANNEL_COUNT * forcing.num_steps + SUMMARY_VECTOR_LEN
    stg_block = raw_buf[base_stg:].reshape((STAGE_PROFILE_FIELD_COUNT, MAX_STAGES))
    if cfg.n_stages < MAX_STAGES:
        assert bool(np.all(stg_block[:, cfg.n_stages :] == 0.0))


def test_diurnal_parity_san_diego_fixed_zenith_n12_and_large_n1() -> None:
    """Verify Mojo parity on San Diego FIXED_ZENITH, N=12, and N=1 A_ap=15 & 20 m^2."""
    cases = [
        (
            "san_diego_fixed_zenith",
            get_preset("san_diego_clear_summer").model_copy(
                update={"optical_tracking_mode": OpticalTrackingMode.FIXED_ZENITH}
            ),
            9.82,
            2.0e-2,
        ),
        (
            "san_diego_n12",
            get_preset("san_diego_clear_summer").model_copy(update={"n_stages": 12}),
            78.453179,
            1.0e-4,
        ),
        (
            "san_diego_n1_15m2",
            get_preset("san_diego_clear_summer").model_copy(
                update={"n_stages": 1, "aperture_area_m2": 15.0}
            ),
            112.418372,
            1.0e-5,
        ),
        (
            "san_diego_n1_20m2",
            get_preset("san_diego_clear_summer").model_copy(
                update={"n_stages": 1, "aperture_area_m2": 20.0}
            ),
            142.159999,
            1.0e-5,
        ),
    ]

    for label, cfg, expected_md, ref_rel in cases:
        forcing = generate_diurnal_forcing(cfg, dt_s=60.0)
        r_py = solve_diurnal_med_python(cfg, forcing=forcing)
        r_mj = solve_diurnal_med_mojo(cfg, forcing=forcing)
        _assert_diurnal_parity(r_py, r_mj, n_stages=cfg.n_stages)
        assert r_mj.summary.m_distillate_total_kg == pytest.approx(expected_md, rel=ref_rel), label
        assert not bool(np.any(r_mj.step_status_code == -1.0)), label


# ===========================================================================
# 4. Independent Refined-Reference & Astra M2.5 Regressions
# ===========================================================================
def test_mojo_fast_1kg_boiler_response_coarse_2pt_forcing() -> None:
    """Verify native Mojo matches refined 293.847256 K (<5e-5 K) on coarse [0, 10] s forcing."""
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
    forcing = DiurnalForcing(
        time_s=np.array([0.0, 10.0], dtype=_F8_LE),
        dni_w_m2=np.full(2, 1000.0, dtype=_F8_LE),
        dhi_w_m2=np.zeros(2, dtype=_F8_LE),
        solar_zenith_rad=np.zeros(2, dtype=_F8_LE),
    )

    r_ref = solve_diurnal_med_python(
        cfg, forcing=forcing, integrator="rk4_substep", max_substep_s=0.02
    )
    r_mj = solve_diurnal_med_mojo(cfg, forcing=forcing)

    t_ref = float(r_ref.t_k_1[-1])
    t_mj = float(r_mj.t_k_1[-1])
    assert t_ref == pytest.approx(293.847256, abs=1.0e-5)
    assert t_mj > 293.15
    assert abs(t_mj - t_ref) < 5.0e-5
    assert abs(t_mj - 293.847256) < 5.0e-5


def test_mojo_high_pitch_tracking_reversal() -> None:
    """Verify native Mojo reproduces FIXED_ZENITH beating DIURNAL_TRACKING at Hs=7.5m, Tp=14s."""
    cfg_tracked = get_preset("over_focused_tilt_miss").model_copy(
        update={"hs_m": 7.5, "tp_s": 14.0, "damping_zeta": 0.05}
    )
    cfg_fixed = cfg_tracked.model_copy(
        update={"optical_tracking_mode": OpticalTrackingMode.FIXED_ZENITH}
    )
    forcing = generate_diurnal_forcing(cfg_tracked, dt_s=60.0)

    r_tr_py = solve_diurnal_med_python(cfg_tracked, forcing=forcing)
    r_fx_py = solve_diurnal_med_python(cfg_fixed, forcing=forcing)
    r_tr_mj = solve_diurnal_med_mojo(cfg_tracked, forcing=forcing)
    r_fx_mj = solve_diurnal_med_mojo(cfg_fixed, forcing=forcing)

    _assert_diurnal_parity(r_tr_py, r_tr_mj, n_stages=cfg_tracked.n_stages)
    _assert_diurnal_parity(r_fx_py, r_fx_mj, n_stages=cfg_fixed.n_stages)

    assert r_fx_mj.summary.m_distillate_total_kg > r_tr_mj.summary.m_distillate_total_kg
    assert r_fx_mj.summary.m_distillate_total_kg == pytest.approx(6.592, rel=1.0e-2)
    assert r_tr_mj.summary.m_distillate_total_kg == pytest.approx(6.055, rel=1.0e-2)


def test_mojo_astra_zero_margin_scaling_boundary_single_and_sweep() -> None:
    """Verify all 4 Astra scaling-boundary ramps across Python/Mojo detail, 0.025s grid & sweeps."""

    def _alert_label(margin_k: float) -> str:
        if margin_k < 0.0:
            return "critical"
        if margin_k <= 3.0:
            return "warning"
        return "safe"

    # Independent DOP853 direct-(T, s) references verified to < 6e-8 K step-cap stability
    astra_cases: tuple[tuple[int, float, float, float, float, str, int], ...] = (
        (1, 0.055, 1170.0, 60.0, -0.008135482, "critical", 0),
        (1, 0.055, 1169.9, 60.0, -0.001395994, "critical", 0),
        (1, 0.055, 1053.6, 73.0, +2.992635719, "warning", 0),
        (2, 0.050, 1005.0, 75.0, -0.038742611, "critical", 1),
    )

    base_cfg = SimulationConfig(
        aperture_area_m2=25.0,
        concentration_ratio=3.0,
        n_stages=1,
        holdup_mass_1_kg=1.0,
        u_win_w_m2_k=10.0,
        ua_shell_w_k=50.0,
        u_hull_override_w_m2_k=500.0,
        a_hull_m2=0.1,
        u_wall_w_m2_k=5200.0,
        a_wall_m2=0.02,
        tau_clean=1.0,
        tau_spray=1.0,
        alpha_vol=1.0,
        t_sea_k=310.0,
        t_amb_k=280.0,
        s_sea_kg_kg=0.055,
        hs_m=0.0,
        recovery_ratio=0.45,
    )

    for n_s, s_sea, q_dni, dur_s, dop853_ref, expected_cat, critical_stage_idx in astra_cases:
        cfg = base_cfg.model_copy(update={"n_stages": n_s, "s_sea_kg_kg": s_sea})
        f_coarse = DiurnalForcing(
            time_s=np.array([0.0, dur_s], dtype=_F8_LE),
            dni_w_m2=np.array([q_dni, 0.0], dtype=_F8_LE),
            dhi_w_m2=np.zeros(2, dtype=_F8_LE),
            solar_zenith_rad=np.zeros(2, dtype=_F8_LE),
        )
        n_fine = int(dur_s * 40.0) + 1
        t_fine = np.linspace(0.0, dur_s, n_fine, dtype=_F8_LE)
        f_fine = DiurnalForcing(
            time_s=t_fine,
            dni_w_m2=(q_dni * (1.0 - t_fine / dur_s)).astype(_F8_LE),
            dhi_w_m2=np.zeros(n_fine, dtype=_F8_LE),
            solar_zenith_rad=np.zeros(n_fine, dtype=_F8_LE),
        )

        r_py = solve_diurnal_med_python(cfg, forcing=f_coarse)
        r_mj = solve_diurnal_med_mojo(cfg, forcing=f_coarse)
        r_fine = solve_diurnal_med_mojo(cfg, forcing=f_fine)
        g_py = sweep_tradespace_2d_python(cfg, [n_s], [3.0], forcing=f_coarse)
        g_1w = sweep_tradespace_2d_mojo(cfg, [1, 2], [3.0], forcing=f_coarse, num_workers=1)
        g_2w = sweep_tradespace_2d_mojo(cfg, [1, 2], [3.0], forcing=f_coarse, num_workers=2)

        assert r_py.summary.solver_status_code is SolverStatusCode.OK
        assert r_mj.summary.solver_status_code is SolverStatusCode.OK
        assert r_fine.summary.solver_status_code is SolverStatusCode.OK
        assert float(g_py[int(SweepPlaneIdx.CELL_STATUS_CODE), 0, 0]) == 0.0
        assert float(g_1w[int(SweepPlaneIdx.CELL_STATUS_CODE), n_s - 1, 0]) == 0.0
        assert np.allclose(g_1w, g_2w, rtol=0.0, atol=1.0e-12)

        margins = {
            "python_detail": r_py.summary.min_scaling_margin_k,
            "python_sweep": float(g_py[int(SweepPlaneIdx.MIN_SCALING_MARGIN_K), 0, 0]),
            "mojo_detail": r_mj.summary.min_scaling_margin_k,
            "mojo_0.025s_grid": r_fine.summary.min_scaling_margin_k,
            "mojo_sweep_1w": float(g_1w[int(SweepPlaneIdx.MIN_SCALING_MARGIN_K), n_s - 1, 0]),
            "mojo_sweep_2w": float(g_2w[int(SweepPlaneIdx.MIN_SCALING_MARGIN_K), n_s - 1, 0]),
        }
        for path_name, margin_val in margins.items():
            assert _alert_label(margin_val) == expected_cat, (
                f"Case (N={n_s}, DNI={q_dni}) path={path_name} margin={margin_val:+.9f} K"
            )
            delta_k = abs(margin_val - dop853_ref)
            assert delta_k < 1.0e-5, (
                f"Case (N={n_s}, DNI={q_dni}) path={path_name} delta={delta_k:.3e} K"
            )

        # Verify stage-profile consistency (especially downstream Stage 2 on N=2, DNI=1005 W/m^2)
        assert r_py.stage_profiles[critical_stage_idx].min_scaling_margin_k == pytest.approx(
            r_py.summary.min_scaling_margin_k, abs=1.0e-12
        )
        assert r_mj.stage_profiles[critical_stage_idx].min_scaling_margin_k == pytest.approx(
            r_mj.summary.min_scaling_margin_k, abs=1.0e-12
        )
        assert r_mj.stage_profiles[critical_stage_idx].min_scaling_margin_k == pytest.approx(
            dop853_ref, abs=1.0e-5
        )

    # Astra's 2-stage 1,400 W/m^2 high-salinity pulse
    cfg_2s = base_cfg.model_copy(update={"n_stages": 2, "s_sea_kg_kg": 0.055})
    forcing_1400 = DiurnalForcing(
        time_s=np.array([0.0, 60.0], dtype=_F8_LE),
        dni_w_m2=np.array([1400.0, 0.0], dtype=_F8_LE),
        dhi_w_m2=np.zeros(2, dtype=_F8_LE),
        solar_zenith_rad=np.zeros(2, dtype=_F8_LE),
    )
    r_2s_py = solve_diurnal_med_python(cfg_2s, forcing=forcing_1400)
    r_2s_mj = solve_diurnal_med_mojo(cfg_2s, forcing=forcing_1400)
    assert r_2s_mj.summary.solver_status_code is SolverStatusCode.OK
    assert r_2s_mj.summary.min_scaling_margin_k < 0.0
    assert r_2s_mj.summary.residual_energy < 1.0e-5
    _assert_diurnal_parity(r_2s_py, r_2s_mj, n_stages=2)


def test_mojo_coarse_domain_excursion_dormant_pulse_and_tv_lim_3d() -> None:
    """Verify Mojo matches Python on domain faults, mid-interval pulse activity & TV-LIM-3D."""
    # 1. Borderline valid vs >408.15 K fault on coarse [0, 60] s grid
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
    for dni0, expected in (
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
        res = solve_diurnal_med_mojo(cfg_hot, forcing=forcing)
        assert res.summary.solver_status_code is expected

    # 2. TV-LIM-3D idle sub-threshold warming & stored thermal exergy
    q_target_j = 12.0 * (h_sw(293.35, 0.035) - h_sw(293.15, 0.035))
    b_exact_j = stored_thermal_exergy_j(12.0, 293.15, 293.35, 293.15, 0.035)
    cfg_3d = SimulationConfig(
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
    t_grid = np.linspace(0.0, 3600.0, 61, dtype=_F8_LE)
    f_3d = DiurnalForcing(
        time_s=t_grid,
        dni_w_m2=np.full(61, q_target_j / 3600.0, dtype=_F8_LE),
        dhi_w_m2=np.zeros(61, dtype=_F8_LE),
        solar_zenith_rad=np.zeros(61, dtype=_F8_LE),
    )
    r_3d = solve_diurnal_med_mojo(cfg_3d, forcing=f_3d)
    assert r_3d.summary.m_distillate_total_kg == 0.0
    assert r_3d.summary.solver_status_code is SolverStatusCode.DORMANT_OR_BPE_CHOKED
    assert r_3d.summary.residual_energy < 1.0e-10
    assert r_3d.summary.exergy_thermal_in_total_j == pytest.approx(b_exact_j, rel=1.0e-4)


# ===========================================================================
# 5. 2-Worker POSIX pthread Determinism & Python Sweep Parity
# ===========================================================================
def test_sweep_pthread_determinism_odd_3x5_and_python_parity() -> None:
    """Assert 1-worker vs 2-worker <= 1e-12 determinism and <1e-5 parity vs Python on 3x5."""
    base_cfg = get_preset("coastal_marine_layer")
    stages = [1, 6, 12]
    concs = [1.0, 3.0, 5.0, 10.0, 15.0]
    forcing = generate_diurnal_forcing(base_cfg, dt_s=120.0)

    g_py = sweep_tradespace_2d_python(base_cfg, stages, concs, forcing=forcing)
    g_mj_1 = sweep_tradespace_2d_mojo(base_cfg, stages, concs, forcing=forcing, num_workers=1)
    g_mj_2 = sweep_tradespace_2d_mojo(base_cfg, stages, concs, forcing=forcing, num_workers=2)

    assert g_mj_1.shape == (SWEEP_PLANE_COUNT, 3, 5)
    assert g_mj_2.shape == (SWEEP_PLANE_COUNT, 3, 5)
    assert float(np.max(np.abs(g_mj_1 - g_mj_2))) <= 1.0e-12

    # Compare every plane against Python oracle
    for plane in (
        SweepPlaneIdx.M_DISTILLATE_KG,
        SweepPlaneIdx.GOR,
        SweepPlaneIdx.T_K_1_PEAK,
    ):
        np.testing.assert_allclose(
            g_mj_2[int(plane)],
            g_py[int(plane)],
            rtol=1.0e-5,
            atol=1.0e-6,
        )
    np.testing.assert_allclose(
        g_mj_2[int(SweepPlaneIdx.MIN_SCALING_MARGIN_K)],
        g_py[int(SweepPlaneIdx.MIN_SCALING_MARGIN_K)],
        rtol=1.0e-5,
        atol=1.0e-4,
    )
    np.testing.assert_array_equal(
        g_mj_2[int(SweepPlaneIdx.CELL_STATUS_CODE)],
        g_py[int(SweepPlaneIdx.CELL_STATUS_CODE)],
    )

    # Also test single-row 1 x 5 column-split worker path
    g_row_1 = sweep_tradespace_2d_mojo(base_cfg, [6], concs, forcing=forcing, num_workers=1)
    g_row_2 = sweep_tradespace_2d_mojo(base_cfg, [6], concs, forcing=forcing, num_workers=2)
    assert float(np.max(np.abs(g_row_1 - g_row_2))) <= 1.0e-12


def test_sweep_pthread_determinism_full_12x15_grid() -> None:
    """Assert 1-worker vs 2-worker <= 1e-12 determinism on the full 12x15 (180-cell) grid."""
    cfg_sd = get_preset("san_diego_clear_summer")
    stages = list(range(1, 13))
    concs = np.linspace(1.0, 15.0, 15).tolist()
    forcing = generate_diurnal_forcing(cfg_sd, dt_s=60.0)

    g1 = sweep_tradespace_2d_mojo(cfg_sd, stages, concs, forcing=forcing, num_workers=1)
    g2 = sweep_tradespace_2d_mojo(cfg_sd, stages, concs, forcing=forcing, num_workers=2)

    assert g1.shape == (SWEEP_PLANE_COUNT, 12, 15)
    assert bool(np.all(np.isfinite(g1)))
    assert bool(np.all(np.isfinite(g2)))
    assert float(np.max(np.abs(g1 - g2))) <= 1.0e-12
    assert bool(np.all(g2[int(SweepPlaneIdx.M_DISTILLATE_KG)] >= 0.0))


# ===========================================================================
# 6. Pre-Write Entry Guards & Zero-Partial-Write Safety
# ===========================================================================
def test_entry_guards_wave_optics_zero_partial_writes() -> None:
    """Verify integrate_wave_optics_mojo rejects invalid inputs before writing any byte."""
    mod = load_mojo_kernels()
    valid_in = np.linspace(0.0, 0.2, 16, dtype=_F8_LE)

    def _fresh_out(n: int = 16) -> NDArray[np.float64]:
        return np.full(n, _SENTINEL, dtype=_F8_LE)

    # Read-only output buffer
    ro_out = _fresh_out()
    ro_out.flags.writeable = False
    with pytest.raises(ValueError):
        mod.integrate_wave_optics_mojo(valid_in, 5.0, 0.020, ro_out)
    assert bool(np.all(ro_out == _SENTINEL))

    # Overlapping slices a[:-1] vs a[1:] of a 1,442-float array (ARCHITECTURE.md §4.2)
    shared = np.full(1442, 0.05, dtype=_F8_LE)
    snapshot = shared.copy()
    with pytest.raises(ValueError):
        mod.integrate_wave_optics_mojo(shared[:-1], 5.0, 0.020, shared[1:])
    assert np.array_equal(shared, snapshot)

    # Length mismatch
    out_wrong = _fresh_out(15)
    with pytest.raises(ValueError):
        mod.integrate_wave_optics_mojo(valid_in, 5.0, 0.020, out_wrong)
    assert bool(np.all(out_wrong == _SENTINEL))

    # Non-finite input (NaN / Inf)
    for bad_val in (float("nan"), float("inf")):
        bad_in = valid_in.copy()
        bad_in[7] = bad_val
        out = _fresh_out()
        with pytest.raises(ValueError):
            mod.integrate_wave_optics_mojo(bad_in, 5.0, 0.020, out)
        assert bool(np.all(out == _SENTINEL))

    # Out-of-range conc_ratio and sigma_beam_rad
    for bad_c, bad_s in (
        (0.99, 0.020),
        (16.0, 0.020),
        (float("nan"), 0.020),
        (5.0, 0.004),
        (5.0, 0.26),
        (5.0, float("inf")),
    ):
        out = _fresh_out()
        with pytest.raises(ValueError):
            mod.integrate_wave_optics_mojo(valid_in, bad_c, bad_s, out)
        assert bool(np.all(out == _SENTINEL))

    # Python bool & NumPy np.bool_ rejection -> TypeError with zero partial write (M1)
    for bad_c_t, bad_s_t in (
        (True, 0.020),
        (False, 0.020),
        (np.bool_(True), 0.020),
        (5.0, False),
        (5.0, np.bool_(True)),
    ):
        out = _fresh_out()
        with pytest.raises(TypeError):
            mod.integrate_wave_optics_mojo(valid_in, bad_c_t, bad_s_t, out)
        assert bool(np.all(out == _SENTINEL))

    # Non-contiguous slice, wrong dtype (float32, big-endian >f8), 2-D, and non-ndarray
    out = _fresh_out(8)
    with pytest.raises(ValueError):
        mod.integrate_wave_optics_mojo(valid_in[::2], 5.0, 0.020, out)
    assert bool(np.all(out == _SENTINEL))

    out = _fresh_out(16)
    with pytest.raises(ValueError):
        mod.integrate_wave_optics_mojo(valid_in.astype(np.float32), 5.0, 0.020, out)
    assert bool(np.all(out == _SENTINEL))

    with pytest.raises(ValueError):
        mod.integrate_wave_optics_mojo(valid_in.astype(">f8"), 5.0, 0.020, out)
    assert bool(np.all(out == _SENTINEL))

    with pytest.raises(ValueError):
        mod.integrate_wave_optics_mojo(valid_in.reshape(4, 4), 5.0, 0.020, out)
    assert bool(np.all(out == _SENTINEL))

    with pytest.raises(TypeError):
        mod.integrate_wave_optics_mojo([0.0, 0.1], 5.0, 0.020, out)
    assert bool(np.all(out == _SENTINEL))


def test_entry_guards_diurnal_and_sweep_zero_partial_writes() -> None:
    """Verify solve_diurnal_med_mojo and sweep_tradespace_2d_mojo guard before writing."""
    mod = load_mojo_kernels()
    cfg = get_preset("san_diego_clear_summer")
    params = _pack_config_params(cfg)
    forcing = generate_diurnal_forcing(cfg, dt_s=3600.0)
    k_len = forcing.num_steps
    tel_len = telemetry_buffer_len(k_len)

    def _call_diurnal(
        p: Any = None,
        t: Any = None,
        dni: Any = None,
        dhi: Any = None,
        zen: Any = None,
        out: Any = None,
    ) -> NDArray[np.float64]:
        out_arr = np.full(tel_len, _SENTINEL, dtype=_F8_LE) if out is None else out
        mod.solve_diurnal_med_mojo(
            params if p is None else p,
            forcing.time_s if t is None else t,
            forcing.dni_w_m2 if dni is None else dni,
            forcing.dhi_w_m2 if dhi is None else dhi,
            forcing.solar_zenith_rad if zen is None else zen,
            out_arr,
        )
        return out_arr

    # Read-only telemetry output
    ro_tel = np.full(tel_len, _SENTINEL, dtype=_F8_LE)
    ro_tel.flags.writeable = False
    with pytest.raises(ValueError):
        _call_diurnal(out=ro_tel)
    assert bool(np.all(ro_tel == _SENTINEL))

    # Overlapping input & output slices
    arena = np.full(tel_len + k_len, _SENTINEL, dtype=_F8_LE)
    arena[:k_len] = forcing.time_s
    arena_snap = arena.copy()
    with pytest.raises(ValueError):
        _call_diurnal(t=arena[:k_len], out=arena[k_len - 1 : k_len - 1 + tel_len])
    assert np.array_equal(arena, arena_snap)

    # Wrong lengths
    out = np.full(tel_len, _SENTINEL, dtype=_F8_LE)
    with pytest.raises(ValueError):
        _call_diurnal(p=params[:19], out=out)
    assert bool(np.all(out == _SENTINEL))

    with pytest.raises(ValueError):
        _call_diurnal(dni=forcing.dni_w_m2[:-1], out=out)
    assert bool(np.all(out == _SENTINEL))

    short_out = np.full(tel_len - 1, _SENTINEL, dtype=_F8_LE)
    with pytest.raises(ValueError):
        _call_diurnal(out=short_out)
    assert bool(np.all(short_out == _SENTINEL))

    # Non-monotonic time_s (duplicate and decreasing)
    for bad_t in (
        np.array([0.0, 10.0, 10.0, 30.0], dtype=_F8_LE),
        np.array([0.0, 20.0, 10.0, 30.0], dtype=_F8_LE),
    ):
        out4 = np.full(telemetry_buffer_len(4), _SENTINEL, dtype=_F8_LE)
        z4 = np.zeros(4, dtype=_F8_LE)
        with pytest.raises(ValueError):
            mod.solve_diurnal_med_mojo(params, bad_t, z4, z4, z4, out4)
        assert bool(np.all(out4 == _SENTINEL))

    # Parameter domain & integer-encoding guards
    bad_param_mutations: list[tuple[ParamIdx, float]] = [
        (ParamIdx.N_STAGES, 2.5),
        (ParamIdx.N_STAGES, 0.0),
        (ParamIdx.N_STAGES, 13.0),
        (ParamIdx.OPTICAL_TRACKING_MODE, 0.5),
        (ParamIdx.OPTICAL_TRACKING_MODE, 2.0),
        (ParamIdx.CONCENTRATION_RATIO, 16.0),
        (ParamIdx.THETA_MAX_RAD, 0.82),
        (ParamIdx.TAU_CLEAN, 0.0),
        (ParamIdx.ALPHA_VOL, 0.0),
        (ParamIdx.SIGMA_BEAM_RAD, 0.004),
        (ParamIdx.T_SEA_K, float("nan")),
    ]
    for p_idx, bad_v in bad_param_mutations:
        bad_p = params.copy()
        bad_p[int(p_idx)] = bad_v
        out = np.full(tel_len, _SENTINEL, dtype=_F8_LE)
        with pytest.raises(ValueError):
            _call_diurnal(p=bad_p, out=out)
        assert bool(np.all(out == _SENTINEL))

    # Non-finite forcing
    bad_dni = forcing.dni_w_m2.copy()
    bad_dni[2] = float("inf")
    out = np.full(tel_len, _SENTINEL, dtype=_F8_LE)
    with pytest.raises(ValueError):
        _call_diurnal(dni=bad_dni, out=out)
    assert bool(np.all(out == _SENTINEL))

    # Sweep entry guards (zero partial writes)
    stages = np.array([1.0, 6.0], dtype=_F8_LE)
    concs = np.array([3.0, 5.0], dtype=_F8_LE)
    flat_f = forcing.to_flat_forcing_f64()
    grid_len = SWEEP_PLANE_COUNT * 4

    # Read-only grid
    ro_grid = np.full(grid_len, _SENTINEL, dtype=_F8_LE)
    ro_grid.flags.writeable = False
    with pytest.raises(ValueError):
        mod.sweep_tradespace_2d_mojo(params, stages, concs, flat_f, ro_grid, 1)
    assert bool(np.all(ro_grid == _SENTINEL))

    # Overlapping forcing & output grid
    sw_arena = np.full(flat_f.size + grid_len, _SENTINEL, dtype=_F8_LE)
    sw_arena[: flat_f.size] = flat_f
    sw_snap = sw_arena.copy()
    with pytest.raises(ValueError):
        mod.sweep_tradespace_2d_mojo(
            params,
            stages,
            concs,
            sw_arena[: flat_f.size],
            sw_arena[flat_f.size - 2 : flat_f.size - 2 + grid_len],
            1,
        )
    assert np.array_equal(sw_arena, sw_snap)

    # Bad forcing length (not divisible by 4), bad stages/conc values, bad num_workers
    for bad_args in (
        (params, stages, concs, flat_f[:-1], 1),
        (params, np.array([2.5], dtype=_F8_LE), concs, flat_f, 1),
        (params, np.array([13.0], dtype=_F8_LE), concs, flat_f, 1),
        (params, stages, np.array([16.0], dtype=_F8_LE), flat_f, 1),
        (params, stages, np.array([float("nan")], dtype=_F8_LE), flat_f, 1),
        (params, stages, concs, flat_f, 0),
        (params, stages, concs, flat_f, -1),
        (params, stages, concs, flat_f, -(10**30)),
        (params, stages, concs, flat_f, 1.5),
    ):
        p_a, s_a, c_a, f_a, w_a = bad_args
        out_g = np.full(SWEEP_PLANE_COUNT * s_a.size * c_a.size, _SENTINEL, dtype=_F8_LE)
        with pytest.raises(ValueError):
            mod.sweep_tradespace_2d_mojo(p_a, s_a, c_a, f_a, out_g, w_a)
        assert bool(np.all(out_g == _SENTINEL))

    # Python bool & NumPy np.bool_ num_workers -> TypeError with zero partial write (M1)
    for bad_bool in (True, False, np.bool_(True), np.bool_(False)):
        out_g = np.full(grid_len, _SENTINEL, dtype=_F8_LE)
        with pytest.raises(TypeError):
            mod.sweep_tradespace_2d_mojo(params, stages, concs, flat_f, out_g, bad_bool)
        assert bool(np.all(out_g == _SENTINEL))

    # Huge positive integer num_workers = 10**30 clamps cleanly to 2 workers (M2)
    out_2w = np.empty(grid_len, dtype=_F8_LE)
    out_huge = np.empty(grid_len, dtype=_F8_LE)
    n_eval_2w = mod.sweep_tradespace_2d_mojo(params, stages, concs, flat_f, out_2w, 2)
    n_eval_huge = mod.sweep_tradespace_2d_mojo(params, stages, concs, flat_f, out_huge, 10**30)
    assert n_eval_2w == 4
    assert n_eval_huge == 4
    assert np.allclose(out_2w, out_huge, rtol=0.0, atol=1.0e-12)

    # Non-contiguous & wrong-dtype sweep grid
    strided = np.full(grid_len * 2, _SENTINEL, dtype=_F8_LE)
    with pytest.raises(ValueError):
        mod.sweep_tradespace_2d_mojo(params, stages, concs, flat_f, strided[::2], 1)
    assert bool(np.all(strided == _SENTINEL))

    out_f32 = np.full(grid_len, _SENTINEL, dtype=np.float32)
    with pytest.raises(ValueError):
        mod.sweep_tradespace_2d_mojo(params, stages, concs, flat_f, out_f32, 1)
    assert bool(np.all(out_f32 == np.float32(_SENTINEL)))


# ===========================================================================
# 7. Kaby Lake Wall-Clock Speedup Benchmark
# ===========================================================================
def test_kaby_lake_wall_clock_speedup_and_2worker_180cell_sweep() -> None:
    """Assert >10x native diurnal speedup and <3.0s exact knot-to-knot 180-cell 2-worker sweep."""
    cfg_sd = get_preset("san_diego_clear_summer")
    forcing = generate_diurnal_forcing(cfg_sd, dt_s=60.0)

    # Single diurnal solve: Python vs Mojo median
    t0 = time.perf_counter()
    r_py = solve_diurnal_med_python(cfg_sd, forcing=forcing)
    t_py_s = time.perf_counter() - t0

    # Warmup native kernel
    _ = solve_diurnal_med_mojo(cfg_sd, forcing=forcing)
    mojo_times: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        r_mj = solve_diurnal_med_mojo(cfg_sd, forcing=forcing)
        mojo_times.append(time.perf_counter() - t0)
    t_mj_s = float(np.median(mojo_times))
    speedup = t_py_s / t_mj_s

    assert r_mj.summary.m_distillate_total_kg == pytest.approx(
        r_py.summary.m_distillate_total_kg, rel=1.0e-5
    )
    assert speedup > 10.0, f"Expected >10x native speedup, got {speedup:.2f}x"

    # Full 12x15 (180-cell) 2D sweep: 1-worker vs 2-worker
    stages = list(range(1, 13))
    concs = np.linspace(1.0, 15.0, 15).tolist()

    t0 = time.perf_counter()
    g1 = sweep_tradespace_2d_mojo(cfg_sd, stages, concs, forcing=forcing, num_workers=1)
    t_1w_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    g2 = sweep_tradespace_2d_mojo(cfg_sd, stages, concs, forcing=forcing, num_workers=2)
    t_2w_s = time.perf_counter() - t0

    assert float(np.max(np.abs(g1 - g2))) <= 1.0e-12
    assert t_2w_s < t_1w_s, f"Expected 2-worker ({t_2w_s:.3f}s) < 1-worker ({t_1w_s:.3f}s)"
    assert t_2w_s < 3.0, f"Expected fast 180-cell 2-core sweep (<3.0s), got {t_2w_s:.3f}s"


# ===========================================================================
# 8. Critic Adversarial Regressions (B1 High-UA Cascade, B2 FIXED_ZENITH & Zenith Pulse)
# ===========================================================================
def test_critic_b1_high_ua_boiling_onset_and_30_random_multistage_parity() -> None:
    """Verify B1 fix: zero false -1 cascade faults on high-UA onset & 30 random N=2..12 runs."""
    # High-UA boiling-onset repro (UA_wall=200k W/K, UA_hull=480k W/K)
    cfg_hi_ua = SimulationConfig(
        u_wall_w_m2_k=10000.0,
        a_wall_m2=20.0,
        u_hull_override_w_m2_k=12000.0,
        a_hull_m2=40.0,
        n_stages=2,
        s_sea_kg_kg=0.055,
        recovery_ratio=0.55,
        hs_m=0.0,
    )
    f_hi_ua = DiurnalForcing(
        time_s=np.linspace(0.0, 1200.0, 21, dtype=_F8_LE),
        dni_w_m2=np.full(21, 50.0, dtype=_F8_LE),
        dhi_w_m2=np.zeros(21, dtype=_F8_LE),
        solar_zenith_rad=np.zeros(21, dtype=_F8_LE),
    )
    r_py_rk45 = solve_diurnal_med_python(cfg_hi_ua, forcing=f_hi_ua)
    r_py_rk4 = solve_diurnal_med_python(cfg_hi_ua, forcing=f_hi_ua, integrator="rk4_substep")
    r_mj = solve_diurnal_med_mojo(cfg_hi_ua, forcing=f_hi_ua)
    assert r_py_rk45.summary.solver_status_code is SolverStatusCode.OK
    assert r_mj.summary.solver_status_code is SolverStatusCode.OK
    assert not bool(np.any(r_py_rk45.step_status_code == -1.0))
    assert not bool(np.any(r_mj.step_status_code == -1.0))
    assert r_mj.summary.m_distillate_total_kg == pytest.approx(
        r_py_rk45.summary.m_distillate_total_kg, rel=1.0e-5
    )
    assert r_mj.summary.m_distillate_total_kg == pytest.approx(
        r_py_rk4.summary.m_distillate_total_kg, rel=1.0e-5
    )
    assert r_mj.summary.residual_energy < 1.0e-5

    # 30 seeded randomized valid ParamIdx multi-stage (N=2..12) configurations
    rng = random.Random(2026)
    for idx in range(30):
        n_s = rng.randint(2, MAX_STAGES)
        t_sea = rng.uniform(280.0, 305.0)
        cfg = SimulationConfig(
            aperture_area_m2=rng.uniform(0.5, 10.0),
            concentration_ratio=rng.uniform(1.0, 12.0),
            n_stages=n_s,
            u_wall_w_m2_k=rng.uniform(1000.0, 8000.0),
            a_wall_m2=rng.uniform(0.01, 2.0),
            u_hull_override_w_m2_k=rng.uniform(1000.0, 10000.0),
            a_hull_m2=rng.uniform(0.02, 4.0),
            t_sea_k=t_sea,
            t_amb_k=t_sea,
            s_sea_kg_kg=rng.uniform(0.01, 0.055),
            recovery_ratio=rng.uniform(0.20, 0.60),
            holdup_mass_1_kg=rng.uniform(5.0, 80.0),
            hs_m=0.0,
        )
        forcing = DiurnalForcing(
            time_s=np.linspace(0.0, 1800.0, 16, dtype=_F8_LE),
            dni_w_m2=np.full(16, rng.uniform(200.0, 950.0), dtype=_F8_LE),
            dhi_w_m2=np.zeros(16, dtype=_F8_LE),
            solar_zenith_rad=np.zeros(16, dtype=_F8_LE),
        )
        r_p = solve_diurnal_med_python(cfg, forcing=forcing)
        r_m = solve_diurnal_med_mojo(cfg, forcing=forcing)
        assert r_m.summary.solver_status_code is r_p.summary.solver_status_code, f"case #{idx}"
        if r_p.summary.solver_status_code is SolverStatusCode.OK:
            assert r_m.summary.m_distillate_total_kg == pytest.approx(
                r_p.summary.m_distillate_total_kg, rel=1.0e-5, abs=1.0e-8
            ), f"case #{idx}"
            assert r_m.summary.residual_energy < 1.0e-5, f"case #{idx}"


def test_critic_b2_fixed_zenith_sweep_parity_and_narrow_zenith_pulse() -> None:
    """Verify B2 fix: FIXED_ZENITH sweep <1e-5 parity & single-knot zenith pulse capture."""
    # 1. FIXED_ZENITH 2D sweep parity on San Diego Clear Summer
    cfg_fz = get_preset("san_diego_clear_summer").model_copy(
        update={"optical_tracking_mode": OpticalTrackingMode.FIXED_ZENITH}
    )
    forcing_fz = generate_diurnal_forcing(cfg_fz, dt_s=60.0)
    stages = [1, 6, 12]
    concs = [2.0, 5.0, 10.0]

    g_py = sweep_tradespace_2d_python(cfg_fz, stages, concs, forcing=forcing_fz)
    g_mj_1 = sweep_tradespace_2d_mojo(cfg_fz, stages, concs, forcing=forcing_fz, num_workers=1)
    g_mj_2 = sweep_tradespace_2d_mojo(cfg_fz, stages, concs, forcing=forcing_fz, num_workers=2)

    assert float(np.max(np.abs(g_mj_1 - g_mj_2))) <= 1.0e-12
    for plane in (
        SweepPlaneIdx.M_DISTILLATE_KG,
        SweepPlaneIdx.GOR,
        SweepPlaneIdx.T_K_1_PEAK,
    ):
        np.testing.assert_allclose(
            g_mj_2[int(plane)], g_py[int(plane)], rtol=1.0e-5, atol=1.0e-6
        )
    np.testing.assert_allclose(
        g_mj_2[int(SweepPlaneIdx.MIN_SCALING_MARGIN_K)],
        g_py[int(SweepPlaneIdx.MIN_SCALING_MARGIN_K)],
        rtol=1.0e-5,
        atol=1.0e-4,
    )
    np.testing.assert_array_equal(
        g_mj_2[int(SweepPlaneIdx.CELL_STATUS_CODE)],
        g_py[int(SweepPlaneIdx.CELL_STATUS_CODE)],
    )

    # 2. Narrow single-knot solar_zenith_rad pulse (constant DNI=1000, zenith=pi/2 except 0 at 120s)
    cfg_z = SimulationConfig(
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
        optical_tracking_mode=OpticalTrackingMode.FIXED_ZENITH,
    )
    forcing_z = DiurnalForcing(
        time_s=np.array([0.0, 60.0, 120.0, 180.0, 240.0], dtype=_F8_LE),
        dni_w_m2=np.full(5, 1000.0, dtype=_F8_LE),
        dhi_w_m2=np.zeros(5, dtype=_F8_LE),
        solar_zenith_rad=np.array(
            [0.5 * math.pi, 0.5 * math.pi, 0.0, 0.5 * math.pi, 0.5 * math.pi],
            dtype=_F8_LE,
        ),
    )
    rz_py = solve_diurnal_med_python(cfg_z, forcing=forcing_z)
    rz_mj = solve_diurnal_med_mojo(cfg_z, forcing=forcing_z)
    gz_mj = sweep_tradespace_2d_mojo(cfg_z, [1], [1.0], forcing=forcing_z, num_workers=1)

    t_peak_py = rz_py.summary.t_k_1_peak
    t_peak_mj = rz_mj.summary.t_k_1_peak
    t_peak_sw = float(gz_mj[int(SweepPlaneIdx.T_K_1_PEAK), 0, 0])
    assert t_peak_py > 294.0
    assert t_peak_mj == pytest.approx(t_peak_py, abs=1.0e-5)
    assert t_peak_sw == pytest.approx(t_peak_py, abs=1.0e-5)
