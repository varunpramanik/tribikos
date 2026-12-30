"""Milestone 1 architectural scaffold and contract verification tests."""

from __future__ import annotations

import importlib
import tomllib
from pathlib import Path

import tribikos
from tribikos.cli import main as cli_main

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


def test_cli_status_stub() -> None:
    """Verify CLI status sub-option runs cleanly without error."""
    assert cli_main(["--status"]) == 0
