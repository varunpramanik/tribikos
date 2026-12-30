"""Milestone 1 architectural scaffold and contract verification tests."""

from __future__ import annotations

import importlib
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest
from iapws.iapws97 import _PSat_T

import tribikos
from tribikos.cli import main as cli_main
from tribikos.schemas import (
    FFI_ABI_VERSION,
    LN_PSAT_HORNER_COEFFS,
    MAX_STAGES,
    PARAM_VECTOR_LEN,
    PSAT_T_MAX_K,
    PSAT_T_MIN_K,
    STAGE_PROFILE_FIELD_COUNT,
    STAGE_PROFILE_VECTOR_LEN,
    SUMMARY_VECTOR_LEN,
    SWEEP_PLANE_COUNT,
    TELEMETRY_CHANNEL_COUNT,
    OpticalTrackingMode,
    ParamIdx,
    SolverStatusCode,
    StageProfileFieldIdx,
    SummaryIdx,
    SweepPlaneIdx,
    TelemetryChannelIdx,
    telemetry_buffer_len,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_package_metadata_and_hardware_defaults() -> None:
    """Verify package version, authorship, and Kaby Lake physical core default."""
    assert tribikos.__version__ == "0.1.0"
    assert tribikos.__author__ == "Varun Pramanik"
    assert tribikos.PHYSICAL_CORES_DEFAULT == 2


def test_pyproject_scripts_namespace_guardrail() -> None:
    """Ensure pyproject.toml registers strictly ``tribikos`` and never ``trib``."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    scripts = data["project"]["scripts"]
    assert scripts == {"tribikos": "tribikos.cli:main"}
    assert "trib" not in scripts


def test_core_scientific_and_api_imports() -> None:
    """Confirm required scientific and API stack packages import cleanly."""
    for module_name in ("numpy", "scipy", "iapws", "pydantic", "fastapi"):
        mod = importlib.import_module(module_name)
        assert mod is not None


def test_readme_closing_footnote_verbatim() -> None:
    """Verify README.md ends verbatim with the required Mary the Jewess footnote."""
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8").rstrip("\r\n")
    assert readme_text.endswith("*In honor of Mary the Jewess*")


def test_license_and_notice_copyright_attribution() -> None:
    """Ensure LICENSE and NOTICE carry Varun Pramanik's 2026 copyright without placeholders."""
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    notice_text = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")

    assert "Copyright 2026 Varun Pramanik" in license_text
    assert "Copyright 2026 Varun Pramanik" in notice_text
    assert "[yyyy]" not in license_text
    assert "[name of copyright owner]" not in license_text


def test_ffi_abi_schema_indices_contiguous() -> None:
    """Verify zero-ellipsis FFI ABI version and contiguous index layouts."""
    assert FFI_ABI_VERSION == 1
    assert MAX_STAGES == 12
    assert PARAM_VECTOR_LEN == 20
    assert TELEMETRY_CHANNEL_COUNT == 8
    assert SUMMARY_VECTOR_LEN == 14
    assert STAGE_PROFILE_FIELD_COUNT == 6
    assert STAGE_PROFILE_VECTOR_LEN == 72
    assert SWEEP_PLANE_COUNT == 5

    assert [int(i) for i in ParamIdx] == list(range(PARAM_VECTOR_LEN))
    assert [int(i) for i in TelemetryChannelIdx] == list(range(TELEMETRY_CHANNEL_COUNT))
    assert [int(i) for i in SummaryIdx] == list(range(SUMMARY_VECTOR_LEN))
    assert [int(i) for i in StageProfileFieldIdx] == list(range(STAGE_PROFILE_FIELD_COUNT))
    assert [int(i) for i in SweepPlaneIdx] == list(range(SWEEP_PLANE_COUNT))
    assert telemetry_buffer_len(1441) == 8 * 1441 + 86

    with pytest.raises(ValueError, match="num_steps"):
        telemetry_buffer_len(1)

    assert int(OpticalTrackingMode.DIURNAL_TRACKING) == 0
    assert int(OpticalTrackingMode.FIXED_ZENITH) == 1
    assert int(SolverStatusCode.INFEASIBLE_OR_NONCONVERGED) == -1
    assert int(SolverStatusCode.OK) == 0
    assert int(SolverStatusCode.DORMANT_OR_BPE_CHOKED) == 1


def test_ln_psat_horner_coeffs_against_iapws() -> None:
    """Verify 8-term Horner ln(P_sat) matches IAPWS97 (< 1e-6) on [275.15, 410.15] K."""
    assert len(LN_PSAT_HORNER_COEFFS) == 8
    assert PSAT_T_MIN_K == 275.15
    assert PSAT_T_MAX_K == 410.15

    t_grid = np.linspace(PSAT_T_MIN_K, PSAT_T_MAX_K, 2001)
    max_rel_err = 0.0
    t_sum = PSAT_T_MIN_K + PSAT_T_MAX_K
    t_span = PSAT_T_MAX_K - PSAT_T_MIN_K

    for t_v in t_grid:
        u = (2.0 * float(t_v) - t_sum) / t_span
        ln_p = 0.0
        for coeff in reversed(LN_PSAT_HORNER_COEFFS):
            ln_p = ln_p * u + coeff
        p_approx_pa = math.exp(ln_p)
        p_exact_pa = 1.0e6 * float(_PSat_T(float(t_v)))
        rel_err = abs(p_approx_pa - p_exact_pa) / p_exact_pa
        if rel_err > max_rel_err:
            max_rel_err = rel_err

    assert max_rel_err < 1.0e-6


def test_agents_and_todos_governance_docs_present() -> None:
    """Verify root AGENTS.md and TODOS.md governance/tracking docs exist with key sections."""
    agents_text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    todos_text = (REPO_ROOT / "TODOS.md").read_text(encoding="utf-8")

    assert "FFI_ABI_VERSION = 1" in agents_text
    assert "--target-cpu skylake" in agents_text
    assert "NEVER register a `trib` CLI alias" in agents_text
    assert "TD-01" in todos_text
    assert "DD-01" in todos_text


def test_cli_status_stub() -> None:
    """Verify CLI status sub-option runs cleanly without error."""
    assert cli_main(["--status"]) == 0
