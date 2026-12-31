"""Milestone 4 verification suite: Colab Level-2 ROM, notebook outputs & irregular-sea optics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tribikos.api.app import create_app
from tribikos.physics.optics import (
    acceptance_half_angle_rad,
    beam_capture_analytical,
    load_hydrodynamic_rom,
    wave_averaged_capture,
)
from tribikos.physics.presets import PRESET_CONFIGS

REPO_ROOT = Path(__file__).resolve().parents[1]
ROM_PATH = REPO_ROOT / "notebooks" / "rom_hydrodynamics.json"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_level2_surrogate.ipynb"
WAVE_PITCH_DOC_PATH = REPO_ROOT / "docs" / "wave_pitch_comparison.md"


def test_checked_in_rom_hydrodynamics_schema_and_physics() -> None:
    """Validate notebooks/rom_hydrodynamics.json against HydrodynamicROM & physical asymptotes."""
    assert ROM_PATH.is_file(), f"Missing Level-2 ROM artifact: {ROM_PATH}"
    rom = load_hydrodynamic_rom(ROM_PATH)

    assert rom.format_version == 1
    assert len(rom.description) <= 120
    assert "|xi_5|/k" in rom.description
    assert (
        "analytical 3D, non-BEM" in rom.description
        or "Capytaine 3D linear BEM" in rom.description
    )
    assert rom.t_n_pitch_s == pytest.approx(14.0, rel=1.0e-2)
    assert 0.05 <= rom.damping_zeta <= 0.80
    assert len(rom.period_grid_s) == 45
    assert len(rom.rao_pitch) == 45
    assert rom.period_grid_s[0] == pytest.approx(3.0, abs=1.0e-9)
    assert rom.period_grid_s[-1] == pytest.approx(25.0, abs=1.0e-9)
    assert all(
        b > a for a, b in zip(rom.period_grid_s[:-1], rom.period_grid_s[1:], strict=True)
    )

    # Short-wave 3D depth attenuation and resonant peak near T_n ~ 14.0-14.5 s
    assert rom.rao_pitch[0] < 0.5
    peak_idx = int(np.argmax(rom.rao_pitch))
    assert rom.rao_pitch[peak_idx] > 1.5
    assert 13.5 <= rom.period_grid_s[peak_idx] <= 15.5

    # Smooth interpolation at Rough Swell peak period Tp = 12.5 s
    rao_12_5 = rom.interpolate_rao(12.5)
    assert math.isfinite(rao_12_5)
    assert 1.5 < rao_12_5 < 2.5


def test_rom_hydrodynamics_api_and_mojo_python_roundtrip() -> None:
    """Verify drop-in upload of notebooks/rom_hydrodynamics.json across API, Mojo & Python."""
    rom_json: dict[str, Any] = json.loads(ROM_PATH.read_text(encoding="utf-8"))
    cfg_dict = PRESET_CONFIGS["rough_swell_hs_3m"].model_dump(mode="json")

    with TestClient(create_app()) as client:
        # Baseline analytical RAO before upload
        base_resp = client.post(
            "/api/simulate",
            json={"config": cfg_dict, "engine": "mojo", "dt_s": 300.0},
        )
        assert base_resp.status_code == 200
        base_theta = base_resp.json()["optics_wave"]["theta_max_rad"]
        assert base_resp.json()["optics_wave"]["active_rom_summary"] is None

        # Upload checked-in Level-2 ROM
        post_resp = client.post("/api/rom", json=rom_json)
        assert post_resp.status_code == 200
        rom_state = post_resp.json()
        assert rom_state["active"] is True
        summary = rom_state["summary"]
        assert summary["revision"] == 1
        assert len(summary["sha256_short"]) == 16
        assert summary["num_points"] == 45

        # Simulate with uploaded ROM on BOTH Mojo and Python (dt_s=300s keeps test <3s)
        sim_mj_resp = client.post(
            "/api/simulate",
            json={"config": cfg_dict, "engine": "mojo", "dt_s": 300.0},
        )
        sim_py_resp = client.post(
            "/api/simulate",
            json={"config": cfg_dict, "engine": "python", "dt_s": 300.0},
        )
        assert sim_mj_resp.status_code == 200
        assert sim_py_resp.status_code == 200
        sim_mj = sim_mj_resp.json()
        sim_py = sim_py_resp.json()

        expected_sha = summary["sha256_short"]
        assert sim_mj["optics_wave"]["active_rom_summary"]["sha256_short"] == expected_sha
        assert sim_py["optics_wave"]["active_rom_summary"]["sha256_short"] == expected_sha
        assert sim_mj["optics_wave"]["theta_max_rad"] != pytest.approx(base_theta, rel=1.0e-3)
        assert sim_mj["optics_wave"]["theta_max_rad"] == pytest.approx(
            sim_py["optics_wave"]["theta_max_rad"], rel=1.0e-12
        )

        # Verify <1e-5 Mojo vs Python parity with Level-2 ROM active
        for key in ("m_distillate_total_kg", "gor", "t_k_1_peak", "yield_liters_day"):
            assert sim_mj["kpis"][key] == pytest.approx(sim_py["kpis"][key], rel=1.0e-5)

        # Verify 2D sweep with uploaded ROM active
        sweep_resp = client.post(
            "/api/sweep",
            json={
                "config": cfg_dict,
                "stages": [4, 6],
                "concentrations": [3.0, 5.0],
                "engine": "mojo",
                "dt_s": 300.0,
            },
        )
        assert sweep_resp.status_code == 200
        sw = sweep_resp.json()
        assert sw["active_rom_summary"]["sha256_short"] == summary["sha256_short"]
        assert sw["infeasible_cell_count"] == 0
        for row in sw["yield_liters_day"]:
            assert all(val is not None and val > 0.0 for val in row)

        # DELETE /api/rom restores analytical RAO baseline
        del_resp = client.delete("/api/rom")
        assert del_resp.status_code == 200
        assert del_resp.json()["active"] is False

        reset_resp = client.post(
            "/api/simulate",
            json={"config": cfg_dict, "engine": "mojo", "dt_s": 300.0},
        )
        assert reset_resp.status_code == 200
        assert reset_resp.json()["optics_wave"]["active_rom_summary"] is None
        assert reset_resp.json()["optics_wave"]["theta_max_rad"] == pytest.approx(
            base_theta, rel=1.0e-12
        )


def test_colab_notebook_structure_executed_outputs_and_sobol_capytaine_coverage() -> None:
    """Verify notebooks/colab_level2_surrogate.ipynb is clean, executed & covers M4 scope."""
    assert NOTEBOOK_PATH.is_file(), f"Missing Colab notebook: {NOTEBOOK_PATH}"
    assert not (REPO_ROOT / "notebooks" / ".gitkeep").exists()

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4

    cells = nb["cells"]
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 6

    exec_counts: list[int] = []
    all_source_chunks: list[str] = []
    all_output_chunks: list[str] = []

    for cell in cells:
        all_source_chunks.append("".join(cell.get("source", [])))
        if cell.get("cell_type") == "code":
            ec = cell.get("execution_count")
            assert isinstance(ec, int) and ec >= 1, "Every code cell must be executed"
            exec_counts.append(ec)
            for out in cell.get("outputs", []):
                assert out.get("output_type") != "error", f"Notebook error output: {out}"
                if "text" in out:
                    all_output_chunks.append("".join(out["text"]))

    assert exec_counts == list(range(1, len(code_cells) + 1))

    full_source = "\n".join(all_source_chunks)
    full_output = "\n".join(all_output_chunks)
    combined = full_source + "\n" + full_output

    # Required Capytaine 3D BEM & wave-slope normalization coverage
    for token in (
        "capytaine",
        "BEMSolver",
        "RadiationProblem",
        "DiffractionProblem",
        "wave-slope",
        "rom_hydrodynamics.json",
    ):
        assert token in combined, f"Missing expected M4 notebook token: {token}"

    # Required 5,120-point (>= 5,000) scrambled Sobol GSA + Jansen/Saltelli + surrogate R^2
    assert "qmc.Sobol" in full_source
    assert "compute_sobol_jansen_saltelli" in full_source
    assert "FORCE_FULL_5120_PYTHON" in full_source
    assert "ProcessPoolExecutor" in full_source
    assert "files.download" in full_source
    assert "Load rom_hydrodynamics.json" in combined
    assert "5,120" in combined
    assert "OK=5120" in full_output
    assert "Test R^2" in full_output
    assert "Cubic RBF" in full_output


def test_wave_pitch_irregular_gaussian_sea_eliminates_fixed_zenith_reversal_and_docs() -> None:
    """Verify docs/wave_pitch_comparison.md and the irregular Gaussian-sea convolution theorem."""
    assert WAVE_PITCH_DOC_PATH.is_file(), f"Missing wave-pitch doc: {WAVE_PITCH_DOC_PATH}"
    doc_text = WAVE_PITCH_DOC_PATH.read_text(encoding="utf-8")
    for token in (
        "Wave-Pitch Explainer",
        "Over-Focused Tilt Miss",
        "arcsin",
        "256",
        "JONSWAP",
        "Gaussian",
    ):
        assert token in doc_text, f"Missing expected wave-pitch doc token: {token}"

    # Numerical proof at the teaching reversal parameters:
    # Delta = 4.0 deg (C_eq = 1 / sin(4 deg)), Theta_max = 30 deg, theta_sun = 30 deg
    c_eq = 1.0 / math.sin(math.radians(4.0))
    theta_max_rad = math.radians(30.0)
    theta_sun_rad = math.radians(30.0)
    sigma_beam_rad = 0.020
    assert math.degrees(acceptance_half_angle_rad(c_eq)) == pytest.approx(4.0, abs=1.0e-12)

    # 1. Monochromatic sinusoidal wave (256-phase): Fixed Zenith > Tracking
    sine_tracking = wave_averaged_capture(c_eq, theta_max_rad, 0.0, sigma_beam_rad)
    sine_fixed = wave_averaged_capture(c_eq, theta_max_rad, theta_sun_rad, sigma_beam_rad)
    assert sine_fixed > 0.16
    assert sine_tracking < 0.09
    assert sine_fixed > sine_tracking

    # 2. Equal-RMS zero-mean Gaussian irregular sea (sigma_theta = Theta_max / sqrt(2))
    # Evaluated independently via 4,096-point dense uniform midpoint quadrature over
    # [-8*sigma_theta, +8*sigma_theta] (avoiding Gauss-Hermite step-cutoff aliasing)
    sigma_theta = theta_max_rad / math.sqrt(2.0)
    n_pts = 4096
    lo_th = -8.0 * sigma_theta
    hi_th = 8.0 * sigma_theta
    d_th = (hi_th - lo_th) / float(n_pts)
    th_mid = lo_th + (np.arange(n_pts, dtype=np.float64) + 0.5) * d_th
    pdf_w = (
        np.exp(-0.5 * (th_mid / sigma_theta) ** 2)
        / (math.sqrt(2.0 * math.pi) * sigma_theta)
        * d_th
    )

    gauss_tracking = float(
        sum(
            float(w) * beam_capture_analytical(float(th), c_eq, sigma_beam_rad)
            for th, w in zip(th_mid, pdf_w, strict=True)
        )
    )
    gauss_fixed = float(
        sum(
            float(w)
            * beam_capture_analytical(float(th) + theta_sun_rad, c_eq, sigma_beam_rad)
            for th, w in zip(th_mid, pdf_w, strict=True)
        )
    )

    # Also cross-check against the exact analytical erf convolution identity
    th_acc = acceptance_half_angle_rad(c_eq)
    sigma_eff = math.hypot(sigma_beam_rad, sigma_theta)
    exact_tracking = math.erf(th_acc / (math.sqrt(2.0) * sigma_eff))
    exact_fixed = 0.5 * (
        math.erf((th_acc - theta_sun_rad) / (math.sqrt(2.0) * sigma_eff))
        + math.erf((th_acc + theta_sun_rad) / (math.sqrt(2.0) * sigma_eff))
    )
    assert gauss_tracking == pytest.approx(exact_tracking, abs=1.0e-10)
    assert gauss_fixed == pytest.approx(exact_fixed, abs=1.0e-10)
    assert gauss_tracking == pytest.approx(0.1493, abs=2.0e-3)
    assert gauss_fixed == pytest.approx(0.0558, abs=2.0e-3)
    assert gauss_tracking > 2.5 * gauss_fixed
