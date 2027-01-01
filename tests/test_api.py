"""Milestone 3 FastAPI backend, concurrency, unit-boundary, and CLI test suite."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import tribikos.api.app as api_app_module
from tribikos import PHYSICAL_CORES_DEFAULT, __author__, __version__
from tribikos.api.app import create_app
from tribikos.cli import main as cli_main
from tribikos.physics.presets import PRESET_CONFIGS, PRESET_LABELS
from tribikos.physics.seawater import h_sw, stored_thermal_exergy_j
from tribikos.schemas import (
    FFI_ABI_VERSION,
    RHO_DISTILLATE_REF_KG_M3,
    T_REF_K,
    OpticalTrackingMode,
    SolverStatusCode,
)


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    """Provide an isolated FastAPI TestClient per test (fresh ROM store & lifespan)."""
    with TestClient(create_app()) as test_client:
        yield test_client


def _assert_no_nan_or_inf_text(raw_text: str) -> None:
    assert "NaN" not in raw_text
    assert "Infinity" not in raw_text
    assert "-Infinity" not in raw_text


# ===========================================================================
# 1. Health, Presets, CORS & Static SPA Mount
# ===========================================================================
def test_health_and_presets(client: TestClient) -> None:
    """Verify /api/health metadata and all 4 frozen /api/presets entries."""
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    _assert_no_nan_or_inf_text(health_resp.text)
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["mojo_available"] is True
    assert health["default_engine"] == "mojo"
    assert health["physical_cores_default"] == PHYSICAL_CORES_DEFAULT == 2
    assert health["ffi_abi_version"] == FFI_ABI_VERSION == 1
    assert health["version"] == __version__
    assert health["author"] == __author__
    assert health["active_rom"] is None

    presets_resp = client.get("/api/presets")
    assert presets_resp.status_code == 200
    _assert_no_nan_or_inf_text(presets_resp.text)
    presets = presets_resp.json()["presets"]
    assert len(presets) == 4

    ids = [p["id"] for p in presets]
    assert ids == [
        "san_diego_clear_summer",
        "coastal_marine_layer",
        "rough_swell_hs_3m",
        "over_focused_tilt_miss",
    ]
    for item in presets:
        pid = item["id"]
        assert item["label"] == PRESET_LABELS[pid]
        assert len(item["description"]) > 10
        assert item["config"] == PRESET_CONFIGS[pid].model_dump(mode="json")


def test_mojo_unavailable_returns_clean_503(monkeypatch: pytest.MonkeyPatch) -> None:
    """Requesting engine='mojo' when tribikos_kernels.so is absent must return HTTP 503."""
    monkeypatch.setattr(api_app_module, "is_mojo_available", lambda: False)
    with TestClient(create_app()) as test_client:
        health = test_client.get("/api/health").json()
        assert health["mojo_available"] is False
        assert health["default_engine"] == "python"

        resp = test_client.post("/api/simulate", json={"engine": "mojo"})
        assert resp.status_code == 503
        assert "make build-mojo" in resp.json()["detail"]


def test_static_spa_mount_does_not_shadow_api_routes(tmp_path: Path) -> None:
    """Built web/dist SPA serves at '/' while /api/* routes retain strict precedence."""
    (tmp_path / "index.html").write_text("<html><body>Tribikos SPA</body></html>", encoding="utf-8")
    with TestClient(create_app(web_dist_dir=tmp_path)) as spa_client:
        root_resp = spa_client.get("/")
        assert root_resp.status_code == 200
        assert "Tribikos SPA" in root_resp.text

        health_resp = spa_client.get("/api/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"


# ===========================================================================
# 2. /api/simulate Parity Across Mojo & Python + Tab 1 / Tab 2 / Tab 3 & Units
# ===========================================================================
@pytest.mark.parametrize("preset_id", ["san_diego_clear_summer", "over_focused_tilt_miss"])
def test_simulate_mojo_vs_python_parity_and_tabs(
    client: TestClient,
    preset_id: str,
) -> None:
    """Verify <1e-5 parity across KPIs, Tab 1, Tab 2, Tab 3 and single-boundary units."""
    cfg_dict = PRESET_CONFIGS[preset_id].model_dump(mode="json")

    resp_mj = client.post("/api/simulate", json={"config": cfg_dict, "engine": "mojo"})
    resp_py = client.post("/api/simulate", json={"config": cfg_dict, "engine": "python"})

    assert resp_mj.status_code == 200
    assert resp_py.status_code == 200
    _assert_no_nan_or_inf_text(resp_mj.text)
    _assert_no_nan_or_inf_text(resp_py.text)

    mj = resp_mj.json()
    py = resp_py.json()

    assert mj["engine"] == "mojo"
    assert py["engine"] == "python"
    assert mj["solve_time_ms"] > 0.0
    assert py["solve_time_ms"] > 0.0
    assert mj["rho_distillate_ref_kg_m3"] == RHO_DISTILLATE_REF_KG_M3
    assert mj["run_completed"] is True
    assert mj["is_standard_24h"] is True
    assert mj["horizon_duration_s"] == pytest.approx(86400.0)
    assert mj["completed_duration_s"] == pytest.approx(86400.0)
    assert mj["first_failed_step_index"] is None
    assert mj["first_failed_time_s"] is None
    assert mj["first_failed_time_hours"] is None
    assert mj["last_valid_step_index"] == 1440
    assert mj["last_valid_time_s"] == pytest.approx(86400.0)
    assert mj["last_valid_time_hours"] == pytest.approx(24.0)

    # --- Zone 1 KPIs & Single-Boundary kg -> L Conversion ---
    km, kp = mj["kpis"], py["kpis"]
    assert km["is_partial"] is False
    assert km["audit_passed"] is True
    assert kp["audit_passed"] is True
    assert km["residual_water_mass"] < 1.0e-6
    assert km["residual_salt_mass"] < 1.0e-6
    assert km["residual_energy"] < 1.0e-5
    assert kp["residual_energy"] < 1.0e-5
    assert km["solver_status_code"] == int(SolverStatusCode.OK)
    assert kp["solver_status_code"] == int(SolverStatusCode.OK)
    assert km["solver_status_label"] == "OK"
    assert km["scaling_status"] == kp["scaling_status"]
    assert km["limiting_stage_index"] == kp["limiting_stage_index"]
    assert km["alkaline_scale_advisory"] == kp["alkaline_scale_advisory"]

    for field in (
        "m_distillate_total_kg",
        "gor",
        "t_k_1_peak",
        "s_max_kg_kg",
        "q_solar_total_j",
        "q_loss_1_total_j",
        "q_hull_total_j",
        "exergy_thermal_in_total_j",
        "yield_liters",
        "specific_yield_l_m2",
        "yield_liters_day",
        "specific_yield_l_m2_day",
        "specific_thermal_energy_kwh_m3",
        "t_1_peak_c",
        "s_max_g_kg",
        "run_wide_min_scaling_margin_k",
        "sampled_min_scaling_margin_k",
    ):
        assert km[field] == pytest.approx(kp[field], rel=1.0e-5, abs=1.0e-6), field

    # Exact single-boundary unit conversions (RHO_DISTILLATE_REF_KG_M3 = 998.2336)
    expected_l_day = (km["m_distillate_total_kg"] / RHO_DISTILLATE_REF_KG_M3) * 1000.0
    assert km["yield_liters"] == pytest.approx(expected_l_day, rel=1.0e-12)
    assert km["yield_liters_day"] == pytest.approx(expected_l_day, rel=1.0e-12)
    assert km["specific_yield_l_m2_day"] == pytest.approx(
        expected_l_day / cfg_dict["aperture_area_m2"], rel=1.0e-12
    )
    expected_ste = (km["q_solar_total_j"] / 3.6e6) / (
        km["m_distillate_total_kg"] / RHO_DISTILLATE_REF_KG_M3
    )
    assert km["specific_thermal_energy_kwh_m3"] == pytest.approx(expected_ste, rel=1.0e-12)
    assert km["t_1_peak_c"] == pytest.approx(km["t_k_1_peak"] - T_REF_K, abs=1.0e-12)
    assert km["s_max_g_kg"] == pytest.approx(km["s_max_kg_kg"] * 1000.0, abs=1.0e-12)

    # --- Tab 1 Diurnal Series ---
    dm, dp = mj["diurnal"], py["diurnal"]
    assert dm["t_crit_alkaline_c"] == 80.0
    assert len(dm["time_s"]) == 1441
    for series_key in (
        "time_s",
        "time_hours",
        "dni_w_m2",
        "dhi_w_m2",
        "solar_zenith_deg",
        "t_1_c",
        "t_crit_stage1_hemi_c",
        "s_1_g_kg",
        "distillate_rate_l_hr",
        "q_solar_w",
        "q_loss_1_w",
        "q_hull_w",
        "sampled_min_scaling_margin_k_series",
    ):
        np.testing.assert_allclose(
            dm[series_key], dp[series_key], rtol=1.0e-5, atol=1.0e-4, err_msg=series_key
        )
    assert dm["step_status_code"] == dp["step_status_code"]

    # --- Tab 2 Stage Cascade Waterfall ---
    wm, wp = mj["stage_waterfall"], py["stage_waterfall"]
    assert wm["is_partial"] is False
    assert wm["k_peak"] == wp["k_peak"]
    assert wm["t_peak_s"] == pytest.approx(wp["t_peak_s"], abs=1.0e-9)
    assert len(wm["stages"]) == cfg_dict["n_stages"]

    for sm, sp in zip(wm["stages"], wp["stages"], strict=True):
        assert sm["stage_index"] == sp["stage_index"]
        assert sm["stage_scaling_status"] == sp["stage_scaling_status"]
        for fld in (
            "t_k_peak",
            "t_c_peak",
            "t_v_k_peak",
            "t_v_c_peak",
            "bpe_peak_k",
            "salinity_peak_kg_kg",
            "salinity_peak_g_kg",
            "t_crit_peak_c",
            "run_wide_min_scaling_margin_k",
            "m_distillate_kg",
            "yield_liters",
            "yield_liters_day",
            "q_wall_in_peak_w",
            "q_condense_out_peak_w",
            "peak_wall_heat_flux_w_m2",
            "peak_condense_out_heat_flux_w_m2",
            "equiv_area_at_10kw_m2",
        ):
            assert sm[fld] == pytest.approx(sp[fld], rel=1.0e-5, abs=1.0e-5), (
                f"stage {sm['stage_index']} {fld}"
            )
        if sm["stage_index"] == 1:
            assert sm["q_wall_in_peak_w"] == 0.0
            assert sm["peak_wall_heat_flux_w_m2"] == 0.0
        else:
            assert sm["q_wall_in_peak_w"] > 0.0
            assert sm["peak_wall_heat_flux_w_m2"] == pytest.approx(
                sm["q_wall_in_peak_w"] / cfg_dict["a_wall_m2"], rel=1.0e-12
            )
        assert sm["equiv_area_at_10kw_m2"] == pytest.approx(
            sm["q_condense_out_peak_w"] / 10000.0, rel=1.0e-12
        )

    # --- Tab 3 First-Law Split & Scoped Second-Law Diagnostics (Independent Parity) ---
    em, ep = mj["energy_exergy"], py["energy_exergy"]
    assert em["is_partial"] is False
    assert em["energy_balance_closed"] is True
    assert em["exergy_loss_1_available"] is True
    assert ep["exergy_loss_1_available"] is True

    # Non-tautological check: solver First-Law residual < 1e-5 AND independent
    # Python-vs-Mojo parity on every energy & exergy term including delta_h_streams_net_j.
    for fld in (
        "e_ap_inc_j",
        "e_loss_opt_j",
        "q_solar_total_j",
        "q_loss_1_total_j",
        "q_hull_total_j",
        "delta_h_streams_net_j",
        "delta_h_1_j",
        "exergy_thermal_in_j",
        "exergy_loss_1_j",
        "w_min_sep_j_kg",
        "w_rev_bench_j",
        "exergy_unalloc_j",
    ):
        assert em[fld] == pytest.approx(ep[fld], rel=1.0e-5, abs=1.0), fld

    # --- Zone 3 Optics & Wave Telemetry ---
    om = mj["optics_wave"]
    assert om["reference_label"] == "Solar Noon"
    if preset_id == "over_focused_tilt_miss":
        assert om["center_ray_alignment_regime"] == "SOMETIMES_INSIDE_CONE"
        assert om["focal_spill_warning"] is True
        assert om["theta_max_rad"] > om["theta_accept_rad"]
    else:
        assert om["center_ray_alignment_regime"] == "ALWAYS_INSIDE_CONE"
        assert om["focal_spill_warning"] is False
        assert om["theta_max_rad"] < om["theta_accept_rad"]


def test_simulate_tv_lim_3d_signed_second_law_diagnostics(client: TestClient) -> None:
    """Verify TV-LIM-3D idle warming preserves exact stored thermal exergy across engines."""
    q_target_j = 12.0 * (h_sw(293.35, 0.035) - h_sw(293.15, 0.035))
    b_exact_j = stored_thermal_exergy_j(12.0, 293.15, 293.35, 293.15, 0.035)
    t_grid = np.linspace(0.0, 3600.0, 61).tolist()

    payload: dict[str, Any] = {
        "config": {
            "aperture_area_m2": 1.0,
            "concentration_ratio": 1.0,
            "n_stages": 1,
            "holdup_mass_1_kg": 12.0,
            "u_win_w_m2_k": 0.0,
            "ua_shell_w_k": 0.0,
            "tau_clean": 1.0,
            "tau_spray": 1.0,
            "alpha_vol": 1.0,
            "t_sea_k": 293.15,
            "t_amb_k": 293.15,
            "s_sea_kg_kg": 0.035,
            "hs_m": 0.0,
        },
        "forcing": {
            "time_s": t_grid,
            "dni_w_m2": [q_target_j / 3600.0] * 61,
            "dhi_w_m2": [0.0] * 61,
            "solar_zenith_rad": [0.0] * 61,
        },
    }

    for engine in ("mojo", "python"):
        resp = client.post("/api/simulate", json={**payload, "engine": engine})
        assert resp.status_code == 200
        data = resp.json()
        assert data["run_completed"] is True
        assert data["kpis"]["m_distillate_total_kg"] == 0.0
        assert data["kpis"]["specific_thermal_energy_kwh_m3"] is None
        assert data["kpis"]["solver_status_code"] == int(
            SolverStatusCode.DORMANT_OR_BPE_CHOKED
        )
        assert data["kpis"]["solver_status_label"] == "DORMANT_OR_BPE_CHOKED"

        ee = data["energy_exergy"]
        assert ee["exergy_loss_1_available"] is True
        assert ee["exergy_loss_1_j"] == 0.0
        assert ee["delta_h_1_j"] == pytest.approx(q_target_j, rel=1.0e-6)
        assert ee["exergy_thermal_in_j"] == pytest.approx(b_exact_j, rel=1.0e-4)
        assert ee["w_rev_bench_j"] == 0.0
        assert ee["exergy_unalloc_j"] == pytest.approx(b_exact_j, rel=1.0e-4)


# ===========================================================================
# 3. Astra Run-Wide Scaling Margin, Limiting Stage & Near-Threshold Flag
# ===========================================================================
@pytest.mark.parametrize("engine", ["mojo", "python"])
def test_simulate_astra_2stage_borderline_ramp_limiting_stage(
    client: TestClient,
    engine: str,
) -> None:
    """2-stage 1,005 W/m^2 75 s ramp must report Stage 2 CRITICAL & near_scaling_threshold."""
    payload = {
        "engine": engine,
        "config": {
            "aperture_area_m2": 25.0,
            "concentration_ratio": 3.0,
            "n_stages": 2,
            "holdup_mass_1_kg": 1.0,
            "u_win_w_m2_k": 10.0,
            "ua_shell_w_k": 50.0,
            "u_hull_override_w_m2_k": 500.0,
            "a_hull_m2": 0.1,
            "u_wall_w_m2_k": 5200.0,
            "a_wall_m2": 0.02,
            "tau_clean": 1.0,
            "tau_spray": 1.0,
            "alpha_vol": 1.0,
            "t_sea_k": 310.0,
            "t_amb_k": 280.0,
            "s_sea_kg_kg": 0.050,
            "hs_m": 0.0,
            "recovery_ratio": 0.45,
        },
        "forcing": {
            "time_s": [0.0, 75.0],
            "dni_w_m2": [1005.0, 0.0],
            "dhi_w_m2": [0.0, 0.0],
            "solar_zenith_rad": [0.0, 0.0],
        },
    }

    resp = client.post("/api/simulate", json=payload)
    assert resp.status_code == 200
    _assert_no_nan_or_inf_text(resp.text)
    data = resp.json()
    kpis = data["kpis"]

    assert kpis["solver_status_code"] == int(SolverStatusCode.OK)
    assert kpis["limiting_stage_index"] == 2
    assert kpis["scaling_status"] == "CRITICAL_GYPSUM_SCALE"
    assert kpis["near_scaling_threshold"] is True
    assert kpis["run_wide_min_scaling_margin_k"] == pytest.approx(-0.038742611, abs=1.0e-5)
    assert kpis["sampled_min_scaling_margin_k"] > 0.0

    stage2 = data["stage_waterfall"]["stages"][1]
    assert stage2["stage_index"] == 2
    assert stage2["stage_scaling_status"] == "CRITICAL_GYPSUM_SCALE"
    assert stage2["run_wide_min_scaling_margin_k"] == pytest.approx(
        kpis["run_wide_min_scaling_margin_k"], abs=1.0e-12
    )


# ===========================================================================
# 4. Astra Blocker #1 & PR #4 Re-Review — Failed Runs (status=-1) Withholding
# ===========================================================================
_WITHHELD_KPI_FIELDS: tuple[str, ...] = (
    "audit_passed",
    "m_distillate_total_kg",
    "gor",
    "q_solar_total_j",
    "q_loss_1_total_j",
    "q_hull_total_j",
    "exergy_thermal_in_total_j",
    "residual_water_mass",
    "residual_salt_mass",
    "residual_energy",
    "yield_liters",
    "specific_yield_l_m2",
    "yield_liters_day",
    "specific_yield_l_m2_day",
    "specific_thermal_energy_kwh_m3",
)

_WITHHELD_ENERGY_EXERGY_FIELDS: tuple[str, ...] = (
    "e_ap_inc_j",
    "e_loss_opt_j",
    "q_solar_total_j",
    "q_loss_1_total_j",
    "q_hull_total_j",
    "delta_h_streams_net_j",
    "delta_h_1_j",
    "exergy_thermal_in_j",
    "exergy_loss_1_j",
    "w_rev_bench_j",
    "exergy_unalloc_j",
)

_MASKED_DIURNAL_CHANNELS: tuple[str, ...] = (
    "t_1_c",
    "t_crit_stage1_hemi_c",
    "s_1_g_kg",
    "distillate_rate_l_hr",
    "q_solar_w",
    "q_loss_1_w",
    "q_hull_w",
    "sampled_min_scaling_margin_k_series",
)


def test_failed_12m2_run_mixed_sweep_and_completed_8m2_scaling_run(
    client: TestClient,
) -> None:
    """Verify failed 12 m^2 San Diego withholding, 2x2 sweep masking & 8 m^2 completed run."""
    sd_base = PRESET_CONFIGS["san_diego_clear_summer"].model_dump(mode="json")

    # 1. Failed 12.00 m^2 San Diego run (Mojo & Python): withhold all partial totals
    cfg_12 = {**sd_base, "aperture_area_m2": 12.0}
    resp_mj = client.post("/api/simulate", json={"config": cfg_12, "engine": "mojo"})
    resp_py = client.post("/api/simulate", json={"config": cfg_12, "engine": "python"})
    assert resp_mj.status_code == 200
    assert resp_py.status_code == 200
    _assert_no_nan_or_inf_text(resp_mj.text)
    _assert_no_nan_or_inf_text(resp_py.text)

    for label, d in (("mojo", resp_mj.json()), ("python", resp_py.json())):
        assert d["run_completed"] is False, label
        assert d["completed_duration_s"] is None, label
        assert d["last_valid_step_index"] == 600, label
        assert d["last_valid_time_s"] == pytest.approx(600.0 * 60.0)
        assert d["last_valid_time_hours"] == pytest.approx(10.0)
        assert d["first_failed_step_index"] == 601, label
        assert d["first_failed_time_s"] == pytest.approx(601.0 * 60.0)
        assert d["first_failed_time_hours"] == pytest.approx(10.0 + 1.0 / 60.0, abs=1.0e-4)

        kpis = d["kpis"]
        assert kpis["solver_status_code"] == int(SolverStatusCode.INFEASIBLE_OR_NONCONVERGED)
        assert kpis["solver_status_label"] == "INFEASIBLE_OR_NONCONVERGED"
        assert kpis["is_partial"] is True
        assert kpis["near_scaling_threshold"] is False
        for fld in _WITHHELD_KPI_FIELDS:
            assert kpis[fld] is None, f"{label} kpis[{fld}] must be None"

        wf = d["stage_waterfall"]
        assert wf["is_partial"] is True
        assert wf["k_peak"] <= d["last_valid_step_index"]
        for st in wf["stages"]:
            assert st["m_distillate_kg"] is None
            assert st["yield_liters"] is None
            assert st["yield_liters_day"] is None

        ee = d["energy_exergy"]
        assert ee["is_partial"] is True
        assert ee["energy_balance_closed"] is False
        assert ee["exergy_loss_1_available"] is False
        for fld in _WITHHELD_ENERGY_EXERGY_FIELDS:
            assert ee[fld] is None, f"{label} energy_exergy[{fld}] must be None"

    # 2. Mixed 2x2 sweep N=[2, 6], C=[1, 5] at 12.00 m^2: only (6, 5) fails -> None masked
    sw_resp = client.post(
        "/api/sweep",
        json={
            "config": cfg_12,
            "stages": [2, 6],
            "concentrations": [1.0, 5.0],
            "engine": "mojo",
        },
    )
    assert sw_resp.status_code == 200
    _assert_no_nan_or_inf_text(sw_resp.text)
    sw = sw_resp.json()
    assert sw["infeasible_cell_count"] == 1
    assert sw["cell_status_code"][1][1] == int(SolverStatusCode.INFEASIBLE_OR_NONCONVERGED)
    for plane in (
        "m_distillate_kg",
        "gor",
        "t_k_1_peak",
        "min_scaling_margin_k",
        "yield_liters",
        "specific_yield_l_m2",
        "yield_liters_day",
        "specific_yield_l_m2_day",
        "t_1_peak_c",
    ):
        assert sw[plane][1][1] is None, f"failed cell (6,5) {plane} must be None"

    for r_idx, c_idx in ((0, 0), (0, 1), (1, 0)):
        assert sw["cell_status_code"][r_idx][c_idx] in (0, 1)
        assert sw["yield_liters_day"][r_idx][c_idx] is not None
        assert sw["yield_liters_day"][r_idx][c_idx] > 0.0
        assert sw["min_scaling_margin_k"][r_idx][c_idx] is not None

    # 3. Completed negative-margin run at 8.00 m^2 San Diego (~ -3.44 K)
    cfg_8 = {**sd_base, "aperture_area_m2": 8.0}
    resp_8 = client.post("/api/simulate", json={"config": cfg_8, "engine": "mojo"})
    assert resp_8.status_code == 200
    d8 = resp_8.json()
    assert d8["run_completed"] is True
    assert d8["completed_duration_s"] == pytest.approx(86400.0)
    assert d8["kpis"]["solver_status_code"] == int(SolverStatusCode.OK)
    assert d8["kpis"]["run_wide_min_scaling_margin_k"] == pytest.approx(-3.44, abs=0.05)
    assert d8["kpis"]["scaling_status"] == "CRITICAL_GYPSUM_SCALE"
    assert d8["kpis"]["yield_liters_day"] is not None
    assert d8["kpis"]["yield_liters_day"] > 0.0
    assert d8["kpis"]["audit_passed"] is True


@pytest.mark.parametrize("engine", ["mojo", "python"])
def test_failed_runs_withhold_partial_totals_and_match_prefix_samples(
    client: TestClient,
    engine: str,
) -> None:
    """Astra PR #4 re-review: failed runs withhold partial integrals & match saved prefixes."""
    sd_base = PRESET_CONFIGS["san_diego_clear_summer"].model_dump(mode="json")

    # 1. All 4 failed diurnal / coarse runs from Astra's audit table
    astra_failed_cases: tuple[tuple[float, float, float], ...] = (
        (12.0, 5.0, 60.0),
        (12.0, 8.0, 60.0),
        (25.0, 5.0, 60.0),
        (20.0, 5.0, 3600.0),
    )
    for a_ap, conc, dt_s in astra_failed_cases:
        cfg = {**sd_base, "aperture_area_m2": a_ap, "concentration_ratio": conc}
        resp_fail = client.post(
            "/api/simulate",
            json={"config": cfg, "engine": engine, "dt_s": dt_s},
        )
        assert resp_fail.status_code == 200
        _assert_no_nan_or_inf_text(resp_fail.text)
        failed = resp_fail.json()

        assert failed["run_completed"] is False
        assert failed["completed_duration_s"] is None
        last_idx = failed["last_valid_step_index"]
        fail_idx = failed["first_failed_step_index"]
        assert last_idx is not None
        assert fail_idx == last_idx + 1
        assert failed["last_valid_time_s"] < failed["first_failed_time_s"]
        assert failed["last_valid_time_hours"] == pytest.approx(
            failed["last_valid_time_s"] / 3600.0
        )

        # Withheld KPIs, energy/exergy, and per-stage totals
        for fld in _WITHHELD_KPI_FIELDS:
            assert failed["kpis"][fld] is None, f"{engine} ({a_ap},{conc},{dt_s}) kpis.{fld}"
        for fld in _WITHHELD_ENERGY_EXERGY_FIELDS:
            assert failed["energy_exergy"][fld] is None, (
                f"{engine} ({a_ap},{conc},{dt_s}) energy_exergy.{fld}"
            )
        for st in failed["stage_waterfall"]["stages"]:
            assert st["m_distillate_kg"] is None
            assert st["yield_liters"] is None
            assert st["yield_liters_day"] is None

        # Independent prefix simulation stopping strictly at last_valid_time_s
        resp_prefix = client.post(
            "/api/simulate",
            json={
                "config": cfg,
                "engine": engine,
                "dt_s": dt_s,
                "duration_s": failed["last_valid_time_s"],
            },
        )
        assert resp_prefix.status_code == 200
        prefix = resp_prefix.json()
        assert prefix["run_completed"] is True
        assert prefix["completed_duration_s"] == pytest.approx(failed["last_valid_time_s"])

        # Forcing channels match on 0..last_idx
        for ch in ("time_s", "time_hours", "dni_w_m2", "dhi_w_m2", "solar_zenith_deg"):
            np.testing.assert_allclose(
                failed["diurnal"][ch][: last_idx + 1],
                prefix["diurnal"][ch],
                rtol=1.0e-12,
                atol=1.0e-12,
                err_msg=f"{engine} {ch}",
            )

        # Simulated channels match on 0..last_idx and are all None on fail_idx..end
        for ch in _MASKED_DIURNAL_CHANNELS:
            valid_slice = failed["diurnal"][ch][: last_idx + 1]
            masked_slice = failed["diurnal"][ch][fail_idx:]
            assert all(v is not None for v in valid_slice), f"{engine} {ch} valid slice"
            assert all(v is None for v in masked_slice), f"{engine} {ch} post-fail slice"
            np.testing.assert_allclose(
                valid_slice,
                prefix["diurnal"][ch],
                rtol=1.0e-9,
                atol=1.0e-9,
                err_msg=f"{engine} ({a_ap},{conc},{dt_s}) {ch}",
            )

        # Sampled min margin matches prefix strictly over saved valid samples
        assert failed["kpis"]["sampled_min_scaling_margin_k"] == pytest.approx(
            prefix["kpis"]["sampled_min_scaling_margin_k"], rel=1.0e-9, abs=1.0e-9
        )

        # Stage waterfall snapshot temperatures & fluxes at k_peak match prefix exactly
        fwf, pwf = failed["stage_waterfall"], prefix["stage_waterfall"]
        assert fwf["k_peak"] == pwf["k_peak"]
        assert fwf["t_peak_s"] == pytest.approx(pwf["t_peak_s"], abs=1.0e-9)
        assert fwf["q_hull_peak_w"] == pytest.approx(pwf["q_hull_peak_w"], rel=1.0e-9, abs=1.0e-9)
        for fs, ps in zip(fwf["stages"], pwf["stages"], strict=True):
            for fld in (
                "t_k_peak",
                "t_c_peak",
                "t_v_k_peak",
                "bpe_peak_k",
                "salinity_peak_kg_kg",
                "t_crit_peak_c",
                "q_wall_in_peak_w",
                "q_condense_out_peak_w",
                "peak_wall_heat_flux_w_m2",
                "peak_condense_out_heat_flux_w_m2",
                "equiv_area_at_10kw_m2",
            ):
                assert fs[fld] == pytest.approx(ps[fld], rel=1.0e-9, abs=1.0e-9), fld

    # 2. Astra 2-sample first-interval failure: 12 m^2, time_s=[0, 3600], dni=[950, 950]
    cfg_12 = {**sd_base, "aperture_area_m2": 12.0}
    resp_first = client.post(
        "/api/simulate",
        json={
            "config": cfg_12,
            "engine": engine,
            "forcing": {
                "time_s": [0.0, 3600.0],
                "dni_w_m2": [950.0, 950.0],
                "dhi_w_m2": [0.0, 0.0],
                "solar_zenith_rad": [0.0, 0.0],
            },
        },
    )
    assert resp_first.status_code == 200
    _assert_no_nan_or_inf_text(resp_first.text)
    d1 = resp_first.json()

    assert d1["run_completed"] is False
    assert d1["completed_duration_s"] is None
    assert d1["last_valid_step_index"] == 0
    assert d1["last_valid_time_s"] == pytest.approx(0.0)
    assert d1["last_valid_time_hours"] == pytest.approx(0.0)
    assert d1["first_failed_step_index"] == 1
    assert d1["first_failed_time_s"] == pytest.approx(3600.0)
    assert d1["first_failed_time_hours"] == pytest.approx(1.0)

    assert d1["kpis"]["yield_liters"] is None
    assert d1["energy_exergy"]["e_ap_inc_j"] is None
    assert d1["energy_exergy"]["q_solar_total_j"] is None
    assert d1["energy_exergy"]["e_loss_opt_j"] is None

    # Diurnal simulated channels: valid initial sample at k=0, masked None at k=1
    assert d1["diurnal"]["t_1_c"][0] == pytest.approx(20.0, abs=1.0e-9)
    assert d1["diurnal"]["t_1_c"][1] is None
    for ch in _MASKED_DIURNAL_CHANNELS:
        assert d1["diurnal"][ch][0] is not None
        assert d1["diurnal"][ch][1] is None

    # Tab 2 snapshot strictly reflects k_peak == 0 (20 C, zero flux; no contamination from k=1)
    wf1 = d1["stage_waterfall"]
    assert wf1["k_peak"] == 0
    assert wf1["t_peak_s"] == pytest.approx(0.0)
    assert wf1["q_hull_peak_w"] == pytest.approx(0.0, abs=1.0e-12)
    assert wf1["stages"][0]["t_c_peak"] == pytest.approx(20.0, abs=1.0e-9)
    assert all(st["m_distillate_kg"] is None for st in wf1["stages"])


# ===========================================================================
# 5. Astra Blocker #2A — 3-State Optical Pointing Alignment Regime
# ===========================================================================
def test_optical_pointing_alignment_regimes_fixed_zenith_and_tracking(
    client: TestClient,
) -> None:
    """Verify OUTSIDE_CONE_THROUGHOUT, ALWAYS_INSIDE_CONE, and SOMETIMES_INSIDE_CONE."""
    sd_base = PRESET_CONFIGS["san_diego_clear_summer"].model_dump(mode="json")

    # San Diego -> Fixed Zenith -> 15x: noon zenith ~9.266 deg, pitch ~0.673 deg, accept ~3.823 deg
    cfg_fz15 = {
        **sd_base,
        "concentration_ratio": 15.0,
        "optical_tracking_mode": int(OpticalTrackingMode.FIXED_ZENITH),
    }
    opt_fz = client.post(
        "/api/simulate", json={"config": cfg_fz15, "engine": "mojo"}
    ).json()["optics_wave"]
    assert opt_fz["reference_label"] == "Solar Noon"
    assert opt_fz["center_ray_alignment_regime"] == "OUTSIDE_CONE_THROUGHOUT"
    assert opt_fz["focal_spill_warning"] is True
    assert opt_fz["pointing_error_min_deg"] > opt_fz["theta_accept_deg"]
    assert opt_fz["pointing_error_min_deg"] == pytest.approx(8.593, abs=0.02)
    assert opt_fz["theta_accept_deg"] == pytest.approx(3.823, abs=0.01)

    # San Diego -> Diurnal Tracking -> 15x: bias=0, pitch ~0.673 deg < accept ~3.823 deg
    cfg_tr15 = {
        **sd_base,
        "concentration_ratio": 15.0,
        "optical_tracking_mode": int(OpticalTrackingMode.DIURNAL_TRACKING),
    }
    opt_tr = client.post(
        "/api/simulate", json={"config": cfg_tr15, "engine": "mojo"}
    ).json()["optics_wave"]
    assert opt_tr["center_ray_alignment_regime"] == "ALWAYS_INSIDE_CONE"
    assert opt_tr["focal_spill_warning"] is False
    assert opt_tr["wave_averaged_capture_noon"] > 0.99

    # Over-Focused Tilt Miss -> Diurnal Tracking: min=0 <= accept < max -> SOMETIMES_INSIDE_CONE
    cfg_oftm = PRESET_CONFIGS["over_focused_tilt_miss"].model_dump(mode="json")
    opt_oftm = client.post(
        "/api/simulate", json={"config": cfg_oftm, "engine": "mojo"}
    ).json()["optics_wave"]
    assert opt_oftm["center_ray_alignment_regime"] == "SOMETIMES_INSIDE_CONE"
    assert opt_oftm["focal_spill_warning"] is True
    assert opt_oftm["pointing_error_min_deg"] == pytest.approx(0.0, abs=1.0e-12)
    assert opt_oftm["pointing_error_max_deg"] > opt_oftm["theta_accept_deg"]


# ===========================================================================
# 6. Astra Blocker #3 — Exact Piecewise-Linear E_ap_inc & Mojo Xi_loss_1
# ===========================================================================
def test_exact_linear_forcing_incident_energy_and_exergy_loss_accuracy(
    client: TestClient,
) -> None:
    """Verify 16-pt GL incident energy, Mojo trajectory Xi_loss_1, and ultra-coarse flag."""
    sd_base = PRESET_CONFIGS["san_diego_clear_summer"].model_dump(mode="json")
    e_ap_exact = 2.0 * 950.0 * 3600.0 * (2.0 / math.pi - 4.0 / (math.pi * math.pi))

    # 1. Synthetic linear ramp: 2-point (steps=1) AND 60-subinterval (steps=60)
    for steps in (1, 60):
        u = np.linspace(0.0, 1.0, steps + 1)
        forcing_dict = {
            "time_s": (3600.0 * u).tolist(),
            "dni_w_m2": (950.0 * (1.0 - u)).tolist(),
            "dhi_w_m2": [0.0] * (steps + 1),
            "solar_zenith_rad": (0.5 * math.pi * (1.0 - u)).tolist(),
        }
        r_mj = client.post(
            "/api/simulate",
            json={"config": sd_base, "forcing": forcing_dict, "engine": "mojo"},
        ).json()
        r_py = client.post(
            "/api/simulate",
            json={"config": sd_base, "forcing": forcing_dict, "engine": "python"},
        ).json()

        em, ep = r_mj["energy_exergy"], r_py["energy_exergy"]
        assert em["e_ap_inc_j"] == pytest.approx(e_ap_exact, rel=1.0e-6)
        assert ep["e_ap_inc_j"] == pytest.approx(e_ap_exact, rel=1.0e-6)
        assert em["e_loss_opt_j"] > 0.0
        assert em["e_loss_opt_j"] == pytest.approx(ep["e_loss_opt_j"], rel=1.0e-4)
        assert em["exergy_loss_1_available"] is True
        assert em["exergy_loss_1_j"] == pytest.approx(ep["exergy_loss_1_j"], rel=2.0e-3)
        assert em["exergy_unalloc_j"] == pytest.approx(ep["exergy_unalloc_j"], rel=2.0e-3)

    # 2. 2-sample fixed-Sun heating transient (n_stages=1): Mojo Xi_loss_1 matches Python
    cfg_1s = {**sd_base, "n_stages": 1}
    forcing_fixed = {
        "time_s": [0.0, 3600.0],
        "dni_w_m2": [950.0, 950.0],
        "dhi_w_m2": [0.0, 0.0],
        "solar_zenith_rad": [0.0, 0.0],
    }
    f_mj = client.post(
        "/api/simulate",
        json={"config": cfg_1s, "forcing": forcing_fixed, "engine": "mojo"},
    ).json()["energy_exergy"]
    f_py = client.post(
        "/api/simulate",
        json={"config": cfg_1s, "forcing": forcing_fixed, "engine": "python"},
    ).json()["energy_exergy"]
    assert f_mj["exergy_loss_1_available"] is True
    assert f_mj["exergy_loss_1_j"] == pytest.approx(f_py["exergy_loss_1_j"], rel=2.0e-3)
    assert f_mj["exergy_unalloc_j"] == pytest.approx(f_py["exergy_unalloc_j"], rel=2.0e-3)

    # 3. Unsupported ultra-coarse 7-day fast-holdup case -> exergy_loss_1_available=False
    cfg_fast = {
        **sd_base,
        "n_stages": 1,
        "holdup_mass_1_kg": 1.0,
        "u_hull_override_w_m2_k": 10000.0,
        "a_hull_m2": 20.0,
    }
    forcing_7d = {
        "time_s": [0.0, 604800.0],
        "dni_w_m2": [300.0, 300.0],
        "dhi_w_m2": [0.0, 0.0],
        "solar_zenith_rad": [0.0, 0.0],
    }
    resp_7d = client.post(
        "/api/simulate",
        json={"config": cfg_fast, "forcing": forcing_7d, "engine": "mojo"},
    )
    assert resp_7d.status_code == 200
    _assert_no_nan_or_inf_text(resp_7d.text)
    ee_7d = resp_7d.json()["energy_exergy"]
    assert ee_7d["exergy_loss_1_available"] is False
    assert ee_7d["exergy_loss_1_j"] is None
    assert ee_7d["exergy_unalloc_j"] is None


# ===========================================================================
# 7. Astra Smaller Fix #2 — Actual Horizon Duration Yield Normalization
# ===========================================================================
def test_actual_duration_yield_normalization_24h_vs_48h(client: TestClient) -> None:
    """48 h run reports ~2x interval yield_liters while yield_liters_day stays ~64.9 L/day."""
    sd_base = PRESET_CONFIGS["san_diego_clear_summer"].model_dump(mode="json")

    r24 = client.post(
        "/api/simulate",
        json={"config": sd_base, "engine": "mojo", "duration_s": 86400.0},
    ).json()
    r48 = client.post(
        "/api/simulate",
        json={"config": sd_base, "engine": "mojo", "duration_s": 172800.0},
    ).json()

    assert r24["is_standard_24h"] is True
    assert r48["is_standard_24h"] is False
    assert r48["horizon_duration_s"] == pytest.approx(172800.0)

    # 48 h interval liters is ~2x 24 h liters; normalized daily rate matches ~24 h rate
    assert r48["kpis"]["yield_liters"] == pytest.approx(
        2.0 * r24["kpis"]["yield_liters"], rel=2.0e-3
    )
    assert r48["kpis"]["yield_liters_day"] == pytest.approx(
        r24["kpis"]["yield_liters_day"], rel=2.0e-3
    )
    assert r48["kpis"]["specific_yield_l_m2_day"] == pytest.approx(
        r24["kpis"]["specific_yield_l_m2_day"], rel=2.0e-3
    )
    assert r48["stage_waterfall"]["stages"][0]["yield_liters_day"] == pytest.approx(
        0.5 * r48["stage_waterfall"]["stages"][0]["yield_liters"], rel=1.0e-12
    )

    # Same normalization on /api/sweep
    sw48 = client.post(
        "/api/sweep",
        json={
            "config": sd_base,
            "stages": [6],
            "concentrations": [5.0],
            "engine": "mojo",
            "dt_s": 120.0,
            "duration_s": 172800.0,
        },
    ).json()
    assert sw48["is_standard_24h"] is False
    assert sw48["horizon_duration_s"] == pytest.approx(172800.0)
    assert sw48["yield_liters_day"][0][0] == pytest.approx(
        0.5 * sw48["yield_liters"][0][0], rel=1.0e-12
    )
    assert sw48["yield_liters_day"][0][0] == pytest.approx(
        r24["kpis"]["yield_liters_day"], rel=3.0e-3
    )


# ===========================================================================
# 8. /api/sweep Shape, SI -> L/m^2/day Conversion & Concurrent Semaphore Safety
# ===========================================================================
def test_sweep_grid_conversion_and_concurrent_burst_safety(client: TestClient) -> None:
    """Verify 3x4 sweep shape, unit conversion, num_workers=2 & 3-way concurrent burst."""
    cfg_dict = PRESET_CONFIGS["coastal_marine_layer"].model_dump(mode="json")
    req_body = {
        "config": cfg_dict,
        "stages": [2, 5, 8],
        "concentrations": [2.0, 4.0, 8.0, 12.0],
        "engine": "mojo",
        "dt_s": 120.0,
        "num_workers": 2,
    }

    resp = client.post("/api/sweep", json=req_body)
    assert resp.status_code == 200
    _assert_no_nan_or_inf_text(resp.text)
    sw = resp.json()

    assert sw["engine"] == "mojo"
    assert sw["solve_time_ms"] > 0.0
    assert sw["num_workers_used"] == 2
    assert sw["grid_cells"] == 12
    assert sw["infeasible_cell_count"] == 0
    assert sw["is_standard_24h"] is True
    assert sw["stages"] == [2, 5, 8]
    assert sw["concentrations"] == [2.0, 4.0, 8.0, 12.0]

    m_grid = np.array(sw["m_distillate_kg"])
    l_grid = np.array(sw["yield_liters_day"])
    sy_grid = np.array(sw["specific_yield_l_m2_day"])
    tk_grid = np.array(sw["t_k_1_peak"])
    tc_grid = np.array(sw["t_1_peak_c"])

    assert m_grid.shape == (3, 4)
    np.testing.assert_allclose(
        l_grid, (m_grid / RHO_DISTILLATE_REF_KG_M3) * 1000.0, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        sy_grid, l_grid / cfg_dict["aperture_area_m2"], rtol=1.0e-12
    )
    np.testing.assert_allclose(tc_grid, tk_grid - T_REF_K, atol=1.0e-12)

    resp_clamped = client.post("/api/sweep", json={**req_body, "num_workers": 8})
    assert resp_clamped.status_code == 200
    assert resp_clamped.json()["num_workers_used"] == PHYSICAL_CORES_DEFAULT

    def _post_burst() -> dict[str, Any]:
        r = client.post("/api/sweep", json=req_body)
        assert r.status_code == 200
        return dict(r.json())

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(_post_burst) for _ in range(3)]
        results = [f.result() for f in futures]

    for res in results:
        assert res["num_workers_used"] == 2
        np.testing.assert_allclose(res["m_distillate_kg"], sw["m_distillate_kg"], atol=1.0e-12)


# ===========================================================================
# 9. /api/rom Lifecycle, Revision & Content Digest Uniqueness
# ===========================================================================
def test_rom_upload_revision_digest_and_delete(client: TestClient) -> None:
    """Verify ROM revision + sha256_short distinguish identical-metadata tables & impact yield."""
    cfg_dict = PRESET_CONFIGS["rough_swell_hs_3m"].model_dump(mode="json")

    base_sim = client.post("/api/simulate", json={"config": cfg_dict, "engine": "mojo"})
    assert base_sim.status_code == 200
    base_theta = base_sim.json()["optics_wave"]["theta_max_rad"]
    assert base_sim.json()["optics_wave"]["active_rom_summary"] is None

    common_meta = {
        "format_version": 1,
        "description": "Identical metadata test RAO",
        "t_n_pitch_s": 14.0,
        "damping_zeta": 0.25,
        "period_grid_s": [4.0, 8.0, 12.5, 16.0],
    }
    rom_stiff = {**common_meta, "rao_pitch": [0.25, 0.25, 0.25, 0.25]}
    rom_soft = {**common_meta, "rao_pitch": [8.0, 8.0, 8.0, 8.0]}

    post_1 = client.post("/api/rom", json=rom_stiff)
    assert post_1.status_code == 200
    sum_1 = post_1.json()["summary"]
    assert sum_1["revision"] == 1
    assert len(sum_1["sha256_short"]) == 16

    sim_1 = client.post("/api/simulate", json={"config": cfg_dict, "engine": "mojo"}).json()
    assert sim_1["optics_wave"]["active_rom_summary"] == sum_1
    assert sim_1["optics_wave"]["theta_max_rad"] < 0.5 * base_theta
    assert sim_1["kpis"]["yield_liters_day"] == pytest.approx(52.65, abs=0.5)

    post_2 = client.post("/api/rom", json=rom_soft)
    assert post_2.status_code == 200
    sum_2 = post_2.json()["summary"]
    assert sum_2["revision"] == 2
    assert sum_2["sha256_short"] != sum_1["sha256_short"]
    assert sum_2 != sum_1

    sim_2 = client.post("/api/simulate", json={"config": cfg_dict, "engine": "mojo"}).json()
    assert sim_2["optics_wave"]["active_rom_summary"] == sum_2
    assert sim_2["kpis"]["yield_liters_day"] == pytest.approx(27.66, abs=0.5)

    # Invalid ROM (non-monotonic period_grid_s) -> HTTP 422
    bad_rom = {**rom_stiff, "period_grid_s": [4.0, 12.0, 8.0, 16.0]}
    assert client.post("/api/rom", json=bad_rom).status_code == 422

    # DELETE resets back to analytical RAO
    del_resp = client.delete("/api/rom")
    assert del_resp.status_code == 200
    assert del_resp.json()["active"] is False
    assert del_resp.json()["summary"] is None

    reset_sim = client.post("/api/simulate", json={"config": cfg_dict, "engine": "mojo"})
    assert reset_sim.status_code == 200
    assert reset_sim.json()["optics_wave"]["theta_max_rad"] == pytest.approx(
        base_theta, rel=1.0e-12
    )
    assert reset_sim.json()["optics_wave"]["active_rom_summary"] is None


# ===========================================================================
# 10. Concurrent /api/simulate Single-Flight Serialization
# ===========================================================================
def test_concurrent_simulate_serializes_single_flight(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 3 concurrent /api/simulate requests serialize with max_active == 1."""
    orig_solve = api_app_module.solve_diurnal_med_mojo
    lock = threading.Lock()
    active = 0
    max_active = 0

    def _tracked_solve(*args: Any, **kwargs: Any) -> Any:
        nonlocal active, max_active
        with lock:
            active += 1
            if active > max_active:
                max_active = active
        try:
            time.sleep(0.03)
            return orig_solve(*args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(api_app_module, "solve_diurnal_med_mojo", _tracked_solve)
    cfg_dict = PRESET_CONFIGS["coastal_marine_layer"].model_dump(mode="json")

    def _call() -> int:
        r = client.post(
            "/api/simulate", json={"config": cfg_dict, "engine": "mojo", "dt_s": 120.0}
        )
        return int(r.status_code)

    with ThreadPoolExecutor(max_workers=3) as pool:
        codes = [f.result() for f in [pool.submit(_call) for _ in range(3)]]

    assert codes == [200, 200, 200]
    assert max_active == 1


# ===========================================================================
# 11. Graceful HTTP 422 on Domain Overflow (theta_max_rad > 0.785 rad)
# ===========================================================================
def test_theta_max_overflow_returns_graceful_422(client: TestClient) -> None:
    """hs_m=8.0, tp_s=14.0, damping_zeta=0.05 exceeds 0.785 rad -> HTTP 422, zero 500."""
    cfg_dict = PRESET_CONFIGS["san_diego_clear_summer"].model_dump(mode="json")
    cfg_dict.update({"hs_m": 8.0, "tp_s": 14.0, "damping_zeta": 0.05})

    for endpoint, body in (
        ("/api/simulate", {"config": cfg_dict, "engine": "mojo"}),
        (
            "/api/sweep",
            {
                "config": cfg_dict,
                "stages": [2],
                "concentrations": [5.0],
                "engine": "mojo",
                "dt_s": 120.0,
            },
        ),
    ):
        resp = client.post(endpoint, json=body)
        assert resp.status_code == 422, f"{endpoint} returned {resp.status_code}"
        detail = resp.json()["detail"]
        assert isinstance(detail, str)
        assert "THETA_MAX_RAD" in detail


# ===========================================================================
# 12. CLI Entry Point Tests (`--status`, `--help`, `serve --workers=1`)
# ===========================================================================
def test_cli_status_help_and_serve_single_worker(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify tribikos --status, --help, and serve invoking uvicorn with workers=1."""
    assert cli_main(["--status"]) == 0
    out_status = capsys.readouterr().out
    assert "tribikos" in out_status
    assert f"physical_cores_default={PHYSICAL_CORES_DEFAULT}" in out_status

    with pytest.raises(SystemExit) as exc_help:
        cli_main(["--help"])
    assert exc_help.value.code == 0
    out_help = capsys.readouterr().out
    assert "serve" in out_help

    recorded: dict[str, Any] = {}

    def _fake_uvicorn_run(app_str: str, **kwargs: Any) -> None:
        recorded["app_str"] = app_str
        recorded.update(kwargs)

    monkeypatch.setattr("tribikos.cli.uvicorn.run", _fake_uvicorn_run)
    assert cli_main(["serve", "--host", "127.0.0.1", "--port", "8012"]) == 0
    assert recorded["app_str"] == "tribikos.api.app:app"
    assert recorded["host"] == "127.0.0.1"
    assert recorded["port"] == 8012
    assert recorded["workers"] == 1
    assert recorded["reload"] is False


# ===========================================================================
# 13. Milestone 5 — Physical Feasibility (/api/feasibility, /simulate, /sweep)
# ===========================================================================
def test_feasibility_endpoint_verdicts_uncertainty_and_missing_inputs(
    client: TestClient,
) -> None:
    """Verify POST /api/feasibility across nominal, interval box, seal/ballast & GM fail."""
    sd_cfg = PRESET_CONFIGS["san_diego_clear_summer"].model_dump(mode="json")

    # 1. San Diego Clear Summer — fixed_nominal -> PASS
    resp_nom = client.post(
        "/api/feasibility",
        json={
            "config": sd_cfg,
            "options": {"uncertainty_mode": "fixed_nominal"},
        },
    )
    assert resp_nom.status_code == 200
    _assert_no_nan_or_inf_text(resp_nom.text)
    d_nom = resp_nom.json()
    assert d_nom["solve_time_ms"] > 0.0
    assert d_nom["uncertainty_mode"] == "fixed_nominal"
    assert d_nom["overall_verdict"] == "PASS"
    assert d_nom["fit_check"]["verdict"] == "PASS"
    assert d_nom["mass_balance_check"]["verdict"] == "PASS"
    assert d_nom["stability_check"]["verdict"] == "PASS"
    assert d_nom["areas"]["spar_receiver_fits"] is False
    assert d_nom["areas"]["collar_receiver_radial_margin_m"] > 0.0
    assert d_nom["m4_rao_reference_only"] is True
    assert d_nom["top_uncertainties"] == []
    assert len(d_nom["mass_budget"]["components_nominal"]) > 0
    assert len(d_nom["section_geometry"]["blocks"]) > 0

    # 2. San Diego Clear Summer — interval_box -> UNDETERMINED, stage_module_height_m #1
    resp_box = client.post(
        "/api/feasibility",
        json={
            "config": sd_cfg,
            "options": {"uncertainty_mode": "interval_box"},
        },
    )
    assert resp_box.status_code == 200
    _assert_no_nan_or_inf_text(resp_box.text)
    d_box = resp_box.json()
    assert d_box["overall_verdict"] == "UNDETERMINED"
    assert d_box["corner_count"] == 16384
    assert d_box["areas"]["spar_receiver_fits"] is False
    assert d_box["areas"]["collar_receiver_radial_margin_m"] == pytest.approx(0.282, abs=0.01)
    assert d_box["m4_rao_reference_only"] is True
    assert len(d_box["top_uncertainties"]) == 5
    assert d_box["top_uncertainties"][0]["parameter"] == "stage_module_height_m"

    # 3. Gravity loop seal (interval_box) & concrete ballast (fixed_nominal) on N=6
    # -> FAIL & GM withheld (NOT_APPLICABLE); concrete interval_box -> UNDETERMINED & gm=None
    for opt_override in (
        {"stage_seal_mode": "gravity_loop_seal"},
        {"ballast_material": "concrete", "uncertainty_mode": "fixed_nominal"},
    ):
        resp_fail = client.post(
            "/api/feasibility",
            json={"config": sd_cfg, "options": opt_override},
        )
        assert resp_fail.status_code == 200
        _assert_no_nan_or_inf_text(resp_fail.text)
        df = resp_fail.json()
        assert df["overall_verdict"] == "FAIL", opt_override
        assert df["stability_check"]["verdict"] == "NOT_APPLICABLE", opt_override
        assert df["stability"]["gm_effective_m"] is None, opt_override

    resp_conc_box = client.post(
        "/api/feasibility",
        json={"config": sd_cfg, "options": {"ballast_material": "concrete"}},
    )
    assert resp_conc_box.status_code == 200
    d_cb = resp_conc_box.json()
    assert d_cb["overall_verdict"] == "UNDETERMINED"
    assert d_cb["stability"]["balanced_draft_nominal"] is False
    assert d_cb["stability"]["gm_effective_m"] is None

    # 4. N=1 with high ballast_z_offset_m=2.15 (fixed_nominal) -> Fit/Mass PASS, Stability FAIL
    cfg_n1 = {**sd_cfg, "n_stages": 1}
    resp_gm = client.post(
        "/api/feasibility",
        json={
            "config": cfg_n1,
            "options": {
                "uncertainty_mode": "fixed_nominal",
                "ballast_z_offset_m": 2.15,
            },
        },
    )
    assert resp_gm.status_code == 200
    _assert_no_nan_or_inf_text(resp_gm.text)
    d_gm = resp_gm.json()
    assert d_gm["fit_check"]["verdict"] == "PASS"
    assert d_gm["mass_balance_check"]["verdict"] == "PASS"
    assert d_gm["stability_check"]["verdict"] == "FAIL"
    assert d_gm["overall_verdict"] == "FAIL"
    assert d_gm["stability"]["gm_uncorrected_m"] is not None
    assert d_gm["stability"]["gm_uncorrected_m"]["nominal"] < 0.0

    # 5. Missing decisive input -> UNDETERMINED with missing_inputs & withheld None scalars
    resp_unk = client.post(
        "/api/feasibility",
        json={
            "config": sd_cfg,
            "options": {
                "uncertainty_mode": "interval_box",
                "unknown_inputs": ["stage_module_height_m"],
            },
        },
    )
    assert resp_unk.status_code == 200
    _assert_no_nan_or_inf_text(resp_unk.text)
    d_unk = resp_unk.json()
    assert d_unk["overall_verdict"] == "UNDETERMINED"
    assert "stage_module_height_m" in d_unk["missing_inputs"]
    assert d_unk["top_uncertainties"] == []
    assert d_unk["spar_spare_height_m"] is None
    assert d_unk["spar_pre_ballast_height_m"] is None
    mb_unk = d_unk["mass_budget"]
    assert mb_unk["displaced_mass_kg"] > 2000.0
    for fld in (
        "dry_mass_kg",
        "operating_liquid_mass_kg",
        "unballasted_operating_mass_kg",
        "required_ballast_mass_kg",
        "required_ballast_volume_m3",
        "available_ballast_volume_m3",
        "ballast_height_m",
        "ballast_z_cm_m",
        "ballast_density_kg_m3",
    ):
        assert mb_unk[fld] is None, f"mass_budget.{fld} must be withheld as None"

    # 6. Rejected-spar ghost label distinguishes gross spar (>0.68 m) vs usable bore (0.52-0.68 m)
    ghost_gross = [
        b["label"]
        for b in d_nom["section_geometry"]["blocks"]
        if b["category"] == "rejected_ghost"
    ]
    assert len(ghost_gross) == 1 and "gross spar" in ghost_gross[0]

    resp_usable_ghost = client.post(
        "/api/feasibility",
        json={
            "config": {**sd_cfg, "concentration_ratio": 7.0},
            "options": {"uncertainty_mode": "fixed_nominal"},
        },
    )
    assert resp_usable_ghost.status_code == 200
    ghost_usable = [
        b["label"]
        for b in resp_usable_ghost.json()["section_geometry"]["blocks"]
        if b["category"] == "rejected_ghost"
    ]
    assert len(ghost_usable) == 1 and "usable spar bore" in ghost_usable[0]


def test_simulate_attaches_physical_feasibility_without_altering_thermal_parity(
    client: TestClient,
) -> None:
    """POST /api/simulate attaches physical_feasibility with unchanged Mojo/Python thermal KPIs."""
    sd_cfg = PRESET_CONFIGS["san_diego_clear_summer"].model_dump(mode="json")

    r_mj = client.post(
        "/api/simulate",
        json={
            "config": sd_cfg,
            "engine": "mojo",
            "dt_s": 300.0,
            "feasibility_options": {"uncertainty_mode": "fixed_nominal"},
        },
    )
    r_py = client.post(
        "/api/simulate",
        json={
            "config": sd_cfg,
            "engine": "python",
            "dt_s": 300.0,
            "feasibility_options": {"uncertainty_mode": "fixed_nominal"},
        },
    )
    assert r_mj.status_code == 200
    assert r_py.status_code == 200
    _assert_no_nan_or_inf_text(r_mj.text)
    _assert_no_nan_or_inf_text(r_py.text)

    dm, dp = r_mj.json(), r_py.json()
    assert dm["kpis"]["yield_liters_day"] == pytest.approx(
        dp["kpis"]["yield_liters_day"], rel=1.0e-5
    )
    assert dm["physical_feasibility"]["overall_verdict"] == "PASS"
    assert dp["physical_feasibility"]["overall_verdict"] == "PASS"
    assert dm["physical_feasibility"]["spar_spare_height_m"] == (
        dp["physical_feasibility"]["spar_spare_height_m"]
    )

    # Even on a thermally failed 12 m^2 run, physical_feasibility is still evaluated cleanly
    r_fail = client.post(
        "/api/simulate",
        json={
            "config": {**sd_cfg, "aperture_area_m2": 12.0},
            "engine": "mojo",
            "dt_s": 300.0,
        },
    )
    assert r_fail.status_code == 200
    df = r_fail.json()
    assert df["run_completed"] is False
    assert df["kpis"]["yield_liters_day"] is None
    assert df["physical_feasibility"]["overall_verdict"] == "FAIL"


def test_sweep_attaches_physical_feasibility_verdict_and_spare_height_matrices(
    client: TestClient,
) -> None:
    """POST /api/sweep returns (3x2) physical feasibility grids separating thermal & physical."""
    sd_cfg = PRESET_CONFIGS["san_diego_clear_summer"].model_dump(mode="json")
    resp = client.post(
        "/api/sweep",
        json={
            "config": sd_cfg,
            "stages": [1, 6, 12],
            "concentrations": [1.0, 5.0],
            "engine": "mojo",
            "dt_s": 120.0,
            "feasibility_options": {"uncertainty_mode": "fixed_nominal"},
        },
    )
    assert resp.status_code == 200
    _assert_no_nan_or_inf_text(resp.text)
    sw = resp.json()

    verdicts = sw["physical_feasibility_verdict"]
    spares = sw["physical_spare_height_nominal_m"]
    yields = sw["yield_liters_day"]

    assert len(verdicts) == 3 and all(len(row) == 2 for row in verdicts)
    assert len(spares) == 3 and all(len(row) == 2 for row in spares)

    # C = 1.0 (col 0): D_win = 1.596 m > usable collar 1.278 m -> FAIL even with positive yield
    for row_idx in range(3):
        assert yields[row_idx][0] is not None and yields[row_idx][0] > 0.0
        assert verdicts[row_idx][0] == "FAIL"

    # N = 12 (row 2): exceeds spar length -> FAIL even at C = 5.0 where thermal yield > 0
    assert yields[2][1] is not None and yields[2][1] > 0.0
    assert verdicts[2][1] == "FAIL"
    assert spares[2][1] < 0.0

    # N = 1 and N = 6 at C = 5.0 (fixed_nominal): PASS with positive spare height
    assert verdicts[0][1] == "PASS" and spares[0][1] > 0.0
    assert verdicts[1][1] == "PASS" and spares[1][1] > 0.0

    # With unknown_inputs set, every cell verdict is UNDETERMINED and spare height is None
    resp_unk_sw = client.post(
        "/api/sweep",
        json={
            "config": sd_cfg,
            "stages": [1, 6],
            "concentrations": [5.0],
            "engine": "mojo",
            "dt_s": 120.0,
            "feasibility_options": {
                "uncertainty_mode": "interval_box",
                "unknown_inputs": ["stage_module_height_m"],
            },
        },
    )
    assert resp_unk_sw.status_code == 200
    _assert_no_nan_or_inf_text(resp_unk_sw.text)
    sw_unk = resp_unk_sw.json()
    assert sw_unk["physical_feasibility_verdict"] == [["UNDETERMINED"], ["UNDETERMINED"]]
    assert sw_unk["physical_spare_height_nominal_m"] == [[None], [None]]


def test_feasibility_astra_counterexample_and_seal_advisory_wiring(
    client: TestClient,
) -> None:
    """Verify Astra M5 counterexample & simultaneous peak-snapshot seal_advisory wiring."""
    sd_cfg = PRESET_CONFIGS["san_diego_clear_summer"].model_dump(mode="json")

    # 1. Astra counterexample: N=10, A_ap=2.68, C=2.0, ballast_z_offset_m=0.40
    # Must return UNDETERMINED (including stability_check) across all 3 endpoints!
    cfg_counter = {
        **sd_cfg,
        "n_stages": 10,
        "aperture_area_m2": 2.68,
        "concentration_ratio": 2.0,
    }
    opts_counter = {
        "uncertainty_mode": "interval_box",
        "ballast_z_offset_m": 0.40,
    }

    r_feas = client.post(
        "/api/feasibility",
        json={"config": cfg_counter, "options": opts_counter},
    )
    assert r_feas.status_code == 200
    _assert_no_nan_or_inf_text(r_feas.text)
    d_feas = r_feas.json()
    assert d_feas["overall_verdict"] == "UNDETERMINED"
    assert d_feas["stability_check"]["verdict"] == "UNDETERMINED"

    r_sim = client.post(
        "/api/simulate",
        json={
            "config": cfg_counter,
            "engine": "mojo",
            "dt_s": 300.0,
            "feasibility_options": opts_counter,
        },
    )
    assert r_sim.status_code == 200
    d_sim = r_sim.json()
    assert d_sim["physical_feasibility"]["overall_verdict"] == "UNDETERMINED"
    assert d_sim["physical_feasibility"]["stability_check"]["verdict"] == "UNDETERMINED"

    r_sw = client.post(
        "/api/sweep",
        json={
            "config": cfg_counter,
            "stages": [10],
            "concentrations": [2.0],
            "engine": "mojo",
            "dt_s": 300.0,
            "feasibility_options": opts_counter,
        },
    )
    assert r_sw.status_code == 200
    assert r_sw.json()["physical_feasibility_verdict"] == [["UNDETERMINED"]]

    # 2. Gravity loop seal advisory on N=3, A_ap=4.0, C=5.0:
    # Standalone /api/feasibility (no vapor temps) vs /api/simulate (simultaneous peak snapshot)
    cfg_loop = {
        **sd_cfg,
        "n_stages": 3,
        "aperture_area_m2": 4.0,
        "concentration_ratio": 5.0,
    }
    opts_loop = {
        "uncertainty_mode": "fixed_nominal",
        "stage_seal_mode": "gravity_loop_seal",
    }

    r_loop_solo = client.post(
        "/api/feasibility",
        json={"config": cfg_loop, "options": opts_loop},
    )
    assert r_loop_solo.status_code == 200
    d_solo = r_loop_solo.json()
    assert d_solo["overall_verdict"] == "PASS"
    adv_solo = d_solo["seal_advisory"]
    assert adv_solo["seal_mode"] == "gravity_loop_seal"
    assert adv_solo["pressure_and_routing_verified"] is False
    assert adv_solo["snapshot_max_delta_p_kpa"] is None
    assert adv_solo["snapshot_required_static_head_m"] is None
    assert adv_solo["snapshot_head_shortfall_flag"] is False

    r_loop_sim = client.post(
        "/api/simulate",
        json={
            "config": cfg_loop,
            "engine": "mojo",
            "dt_s": 120.0,
            "feasibility_options": opts_loop,
        },
    )
    assert r_loop_sim.status_code == 200
    d_lsim = r_loop_sim.json()
    pf_sim = d_lsim["physical_feasibility"]
    assert pf_sim["overall_verdict"] == "PASS"
    adv_sim = pf_sim["seal_advisory"]
    assert adv_sim["pressure_and_routing_verified"] is False
    assert adv_sim["snapshot_head_shortfall_flag"] is True
    assert adv_sim["snapshot_max_delta_p_kpa"] is not None
    assert adv_sim["snapshot_required_static_head_m"] is not None
    assert adv_sim["snapshot_required_static_head_m"] > 1.80

    # Passing the same snapshot vapor temps directly into POST /api/feasibility reproduces it
    snap_tv = [st["t_v_k_peak"] for st in d_lsim["stage_waterfall"]["stages"]]
    r_loop_direct = client.post(
        "/api/feasibility",
        json={
            "config": cfg_loop,
            "options": opts_loop,
            "stage_vapor_temps_k": snap_tv,
        },
    )
    assert r_loop_direct.status_code == 200
    adv_dir = r_loop_direct.json()["seal_advisory"]
    assert adv_dir["snapshot_head_shortfall_flag"] is True
    assert adv_dir["snapshot_required_static_head_m"] == pytest.approx(
        adv_sim["snapshot_required_static_head_m"], rel=1.0e-12
    )
    assert adv_dir["verification_status"] == "PASSIVE_LOOP_UNVERIFIED"
    assert adv_dir["pressure_and_routing_verified"] is False

    # Follow-Up 2: 1-stage NOT_APPLICABLE & N=6 float-orifice ASSUMED_MECHANICAL_TRAP_UNVERIFIED
    r_n1 = client.post("/api/feasibility", json={"config": {**sd_cfg, "n_stages": 1}})
    assert r_n1.status_code == 200
    adv_n1 = r_n1.json()["seal_advisory"]
    assert adv_n1["verification_status"] == "NOT_APPLICABLE"
    assert adv_n1["pressure_and_routing_verified"] is False

    r_n6_fo = client.post("/api/feasibility", json={"config": sd_cfg})
    assert r_n6_fo.status_code == 200
    adv_fo = r_n6_fo.json()["seal_advisory"]
    assert adv_fo["verification_status"] == "ASSUMED_MECHANICAL_TRAP_UNVERIFIED"
    assert adv_fo["pressure_and_routing_verified"] is False

    # Follow-Up 3: Out-of-domain middle stage or incomplete vector must withhold snapshot
    for bad_temps in ([350.0, 200.0, 330.0], [350.0, 330.0]):
        r_bad = client.post(
            "/api/feasibility",
            json={
                "config": cfg_loop,
                "options": opts_loop,
                "stage_vapor_temps_k": bad_temps,
            },
        )
        assert r_bad.status_code == 200
        adv_bad = r_bad.json()["seal_advisory"]
        assert adv_bad["snapshot_max_delta_p_kpa"] is None
        assert adv_bad["snapshot_required_static_head_m"] is None
        assert adv_bad["snapshot_head_shortfall_flag"] is False

    r_valid_3 = client.post(
        "/api/feasibility",
        json={
            "config": cfg_loop,
            "options": opts_loop,
            "stage_vapor_temps_k": [346.19, 329.40, 310.00],
        },
    )
    assert r_valid_3.status_code == 200
    adv_v3 = r_valid_3.json()["seal_advisory"]
    assert adv_v3["snapshot_max_delta_p_kpa"] is not None
    assert adv_v3["snapshot_max_delta_p_kpa"] > 15.0
    assert adv_v3["snapshot_head_shortfall_flag"] is True
