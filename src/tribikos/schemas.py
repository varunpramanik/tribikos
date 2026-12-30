"""Base-SI boundary schema contracts for Tribikos.

Per ``PHYSICS_SPEC.md`` §1, all public solver interfaces, state vectors, and
Python ↔ Mojo FFI buffers operate strictly in **base SI units**:

- Absolute temperature: ``K`` (valid domain ``[278.15, 408.15] K``)
- Pressure: ``Pa`` (valid domain ``[800, 320_000] Pa``)
- Mass: ``kg``
- Energy / enthalpy: ``J`` (specific enthalpy in ``J/kg``, reference ``h_sw(273.15 K, s) = 0``)
- Mass flow rate: ``kg/s``
- Salinity (mass fraction): ``kg_salt/kg_sw`` (valid domain ``[0.0, 0.120] kg/kg``)

Unit conversions to ``°C`` or ``g/kg`` are strictly restricted to local variables
inside empirical correlation bodies or to the frontend UI display layer.

Pydantic v2 request/response models and bounded simulation parameter schemas
will be populated here in Milestones 2 and 3.
"""

from __future__ import annotations

T_REF_K: float = 273.15
S_STD_KG_PER_KG: float = 0.035
G_M_PER_S2: float = 9.80665
SIGMA_SB_W_PER_M2_K4: float = 5.670374419e-8
CP_VAPOR_J_PER_KG_K: float = 1884.0

__all__ = [
    "T_REF_K",
    "S_STD_KG_PER_KG",
    "G_M_PER_S2",
    "SIGMA_SB_W_PER_M2_K4",
    "CP_VAPOR_J_PER_KG_K",
]
