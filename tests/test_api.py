"""Milestone 3 FastAPI backend, concurrency, unit-boundary, and CLI test suite."""

from __future__ import annotations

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
    SolverStatusCode,
)


@pytest.fixture()
def client() -> TestClient:
    """Provide an isolated FastAPI TestClient per test (fresh ROM store)."""
    return TestClient(create_app())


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
    test_client = TestClient(create_app())

    health = test_client.get("/api/health").json()
    assert health["mojo_available"] is False
    assert health["default_engine"] == "python"

    resp = test_client.post("/api/simulate", json={"engine": "mojo"})
    assert resp.status_code == 503
    assert "make build-mojo" in resp.json()["detail"]


def test_static_spa_mount_does_not_shadow_api_routes(tmp_path: Path) -> None:
    """Built web/dist SPA serves at '/' while /api/* routes retain strict precedence."""
    (tmp_path / "index.html").write_text("<html><body>Tribikos SPA</body></html>", encoding="utf-8")
    spa_client = TestClient(create_app(web_dist_dir=tmp_path))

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

    # --- Zone 1 KPIs & Single-Boundary kg -> L Conversion ---
    km, kp = mj["kpis"], py["kpis"]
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
        # Verify exact derived flux & 10 kW/m^2 equivalent area formulas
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

    # --- Tab 3 Closed First-Law Split & Scoped Second-Law Diagnostics ---
    em, ep = mj["energy_exergy"], py["energy_exergy"]
    for label, e in (("mojo", em), ("python", ep)):
        closure = abs(
            e["q_solar_total_j"]
            - (
                e["q_loss_1_total_j"]
                + e["q_hull_total_j"]
                + e["delta_h_streams_net_j"]
                + e["delta_h_1_j"]
            )
        ) / max(e["q_solar_total_j"], 1.0)
        assert closure < 1.0e-5, f"{label} First-Law closure residual={closure}"
        assert e["exergy_unalloc_j"] == pytest.approx(
            e["exergy_thermal_in_j"] - e["exergy_loss_1_j"] - e["w_rev_bench_j"],
            rel=1.0e-12,
            abs=1.0e-9,
        )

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
    if preset_id == "over_focused_tilt_miss":
        assert om["focal_spill_warning"] is True
        assert om["theta_max_rad"] > om["theta_accept_rad"]
    else:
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
        assert data["kpis"]["m_distillate_total_kg"] == 0.0
        assert data["kpis"]["specific_thermal_energy_kwh_m3"] is None
        assert data["kpis"]["solver_status_code"] == int(
            SolverStatusCode.DORMANT_OR_BPE_CHOKED
        )
        assert data["kpis"]["solver_status_label"] == "DORMANT_OR_BPE_CHOKED"

        ee = data["energy_exergy"]
        assert ee["delta_h_1_j"] == pytest.approx(q_target_j, rel=1.0e-6)
        assert ee["exergy_thermal_in_j"] == pytest.approx(b_exact_j, rel=1.0e-4)
        assert ee["w_rev_bench_j"] == 0.0
        assert ee["exergy_unalloc_j"] == pytest.approx(b_exact_j, rel=1.0e-4)


# ===========================================================================
# 3. Astra Run-Wide Scaling Margin, Limiting Stage & Borderline Refinement
# ===========================================================================
@pytest.mark.parametrize("engine", ["mojo", "python"])
def test_simulate_astra_2stage_borderline_ramp_limiting_stage(
    client: TestClient,
    engine: str,
) -> None:
    """2-stage 1,005 W/m^2 75 s ramp must report Stage 2 CRITICAL & borderline_refined."""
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
    assert kpis["borderline_refined"] is True
    assert kpis["run_wide_min_scaling_margin_k"] == pytest.approx(-0.038742611, abs=1.0e-5)
    # Sampled trace on coarse [0, 75] s knots misses the mid-interval gypsum trough,
    # proving scaling_status uses run_wide_min_scaling_margin_k and never sampled_min!
    assert kpis["sampled_min_scaling_margin_k"] > 0.0

    stage2 = data["stage_waterfall"]["stages"][1]
    assert stage2["stage_index"] == 2
    assert stage2["stage_scaling_status"] == "CRITICAL_GYPSUM_SCALE"
    assert stage2["run_wide_min_scaling_margin_k"] == pytest.approx(
        kpis["run_wide_min_scaling_margin_k"], abs=1.0e-12
    )


# ===========================================================================
# 4. /api/sweep Shape, SI -> L/m^2/day Conversion & Concurrent Semaphore Safety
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

    # Requesting > PHYSICAL_CORES_DEFAULT workers must clamp cleanly to 2
    resp_clamped = client.post("/api/sweep", json={**req_body, "num_workers": 8})
    assert resp_clamped.status_code == 200
    assert resp_clamped.json()["num_workers_used"] == PHYSICAL_CORES_DEFAULT

    # Concurrent 3-request burst through process-wide _SWEEP_SEMAPHORE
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
# 5. /api/rom Lifecycle (POST, Simulation Impact, Invalid 422, DELETE)
# ===========================================================================
def test_rom_upload_simulation_impact_validation_and_delete(client: TestClient) -> None:
    """Verify custom HydrodynamicROM changes Theta_max, rejects invalid ROMs & resets."""
    cfg_dict = PRESET_CONFIGS["rough_swell_hs_3m"].model_dump(mode="json")

    # Baseline with analytical RAO
    base_sim = client.post("/api/simulate", json={"config": cfg_dict, "engine": "mojo"})
    assert base_sim.status_code == 200
    base_theta = base_sim.json()["optics_wave"]["theta_max_rad"]
    assert base_sim.json()["optics_wave"]["active_rom_summary"] is None

    # Upload custom stiffened spar ROM with sharply reduced pitch RAO
    custom_rom = {
        "format_version": 1,
        "description": "Capytaine stiffened spar test RAO",
        "t_n_pitch_s": 14.0,
        "damping_zeta": 0.25,
        "period_grid_s": [4.0, 8.0, 12.5, 16.0],
        "rao_pitch": [0.15, 0.20, 0.25, 0.20],
    }
    post_resp = client.post("/api/rom", json=custom_rom)
    assert post_resp.status_code == 200
    rom_state = post_resp.json()
    assert rom_state["active"] is True
    assert rom_state["summary"]["description"] == "Capytaine stiffened spar test RAO"
    assert rom_state["summary"]["num_points"] == 4

    assert client.get("/api/rom").json()["active"] is True
    assert client.get("/api/health").json()["active_rom"]["num_points"] == 4

    # Simulation now automatically uses server-side ROM -> Theta_max drops sharply
    rom_sim = client.post("/api/simulate", json={"config": cfg_dict, "engine": "mojo"})
    assert rom_sim.status_code == 200
    rom_theta = rom_sim.json()["optics_wave"]["theta_max_rad"]
    assert rom_theta < 0.5 * base_theta
    assert (
        rom_sim.json()["optics_wave"]["active_rom_summary"]["description"]
        == "Capytaine stiffened spar test RAO"
    )

    # Invalid ROM (non-monotonic period_grid_s) -> HTTP 422
    bad_rom = {**custom_rom, "period_grid_s": [4.0, 12.0, 8.0, 16.0]}
    bad_resp = client.post("/api/rom", json=bad_rom)
    assert bad_resp.status_code == 422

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
# 6. Graceful HTTP 422 on Domain Overflow (theta_max_rad > 0.785 rad)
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
# 7. CLI Entry Point Tests (`--status`, `--help`, `serve --workers=1`)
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
