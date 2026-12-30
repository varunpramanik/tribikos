"""Python reference multi-physics solver package (Milestone 2 ownership).

This subpackage owns the ground-truth pure-Python/SciPy/IAPWS-IF97 reference
oracle implementing ``PHYSICS_SPEC.md`` in base SI units:

- Seawater thermophysical correlations (Sharqawy, Lienhard & Zubair 2010) and
  retrograde ``CaCO3`` / ``CaSO4`` scaling envelopes.
- Module A: diurnal solar geometry, spar wave-pitch dynamics (with drop-in
  ``rom_hydrodynamics.json`` support), and non-imaging etendue optical capture.
- Module B: conservative extensive-state Stage-1 volumetric boiler ODE.
- Module C: ``N``-stage opaque MED cascade (filmwise vs. hydrophobic dropwise)
  and submerged wave-assisted hull condenser.
- Reference saturation-pressure polynomial coefficients shared verbatim with
  ``src/mojo/tribikos_kernels.mojo`` in Milestone 2.5.
"""

from __future__ import annotations
