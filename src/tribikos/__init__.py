"""Tribikos — Solar-Concentrating MED Buoy Simulation & Parametric Workbench."""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Varun Pramanik"

# Target hardware physical-core default for Kaby Lake i5-7360U (2C/4T, AVX2 + FMA).
PHYSICAL_CORES_DEFAULT: int = 2

__all__ = [
    "__version__",
    "__author__",
    "PHYSICAL_CORES_DEFAULT",
]
