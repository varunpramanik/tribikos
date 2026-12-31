"""FastAPI HTTP & telemetry service layer for the Tribikos Parametric Workbench.

Exposes the local REST API bridging the React/Vite Parametric Engineering
Workbench (``web/``) to the Python reference oracle (``tribikos.physics``) and
the compiled Mojo AVX2 shared library (``tribikos_kernels.so``).
"""

from __future__ import annotations

from tribikos.api.app import create_app
from tribikos.api.schemas_api import (
    ActiveROMSummary,
    CustomForcingInput,
    DiurnalTelemetry,
    EnergyExergyBreakdown,
    HealthResponse,
    OpticsWaveTelemetry,
    PresetItem,
    PresetsResponse,
    ROMStatusResponse,
    SimulateRequest,
    SimulateResponse,
    SimulationKPIs,
    StageCascadeWaterfall,
    StageWaterfallItem,
    SweepRequest,
    SweepResponse,
)

__all__ = [
    "create_app",
    "ActiveROMSummary",
    "CustomForcingInput",
    "DiurnalTelemetry",
    "EnergyExergyBreakdown",
    "HealthResponse",
    "OpticsWaveTelemetry",
    "PresetItem",
    "PresetsResponse",
    "ROMStatusResponse",
    "SimulateRequest",
    "SimulateResponse",
    "SimulationKPIs",
    "StageCascadeWaterfall",
    "StageWaterfallItem",
    "SweepRequest",
    "SweepResponse",
]
