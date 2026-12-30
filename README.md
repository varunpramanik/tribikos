# Tribikos

**Solar-Concentrating MED Buoy Simulation & Parametric Workbench**

Tribikos is an open-source, physically grounded 1D dynamic multi-physics simulation engine and interactive browser-based Parametric Engineering Workbench built by **Varun Pramanik**. Named after the three-armed beaten-copper distillation apparatus attributed to Mary the Jewess in ancient Alexandria, it models an autonomous offshore **Spar-Buoy Desalinator**.

## Physics Overview

- **Low-Concentration Non-Imaging Optics:** 3x–10x inward-grooved Fresnel / Compound Parabolic Concentrator (CPC) dome resilient to moderate wave tilt, modeled with 2D/3D etendue acceptance limits, diffuse irradiance capture, and spray fouling losses.
- **Carbon-Seeded Volumetric Boiler (Stage 1):** Focused sunlight passes through a quartz window directly into carbon-seeded flowing seawater to reduce solid-wall mineral crusting, tracked via conservative extensive enthalpy and salt mass balances with Sharqawy, Lienhard & Zubair (2010) seawater properties and retrograde $\text{CaCO}_3$ / $\text{CaSO}_4$ scaling guardrails.
- **$N$-Stage Opaque MED Cascade:** Variable-pressure multi-effect distillation cascade ($N \in [1, 12]$) recycling latent heat across opaque titanium / copper-nickel walls with boiling point elevation ($\text{BPE}$) penalties and filmwise vs. hydrophobic dropwise condensation regimes.
- **Submerged Hydrophobic Hull Condenser:** Final-stage latent heat rejected directly into cool ambient seawater through wave-assisted external fins.

## Architecture & Naming

- **Hybrid Simulation Engine:** A pure-Python/SciPy/IAPWS-IF97 reference oracle paired with a compiled **Mojo 1.3+ AVX2 SIMD** kernel (`tribikos_kernels.so`) communicating across a zero-copy NumPy FFI boundary (`--target-cpu skylake`, 4-wide `Float64` AVX2 lanes, worker pools capped to physical cores).
- **Parametric Engineering Workbench:** FastAPI backend serving a dark-mode React 18 + TypeScript + Vite + Tailwind CSS + Plotly.js interface with an interactive SVG spar-buoy cross-section, live engine switcher (`Mojo AVX2 (.so)` vs. `Python SciPy`), scenario presets, and real-time physical constraint telemetry.
- **Package & CLI Naming:** The Python package, compiled Mojo shared library (`tribikos_kernels.so`), and future CLI entry point are strictly named **`tribikos`**. No shortened `trib` CLI alias is registered.

## Documentation & Specifications

- [BRIEF.md](BRIEF.md) — Project vision, architecture, hardware guardrails, milestone workflow, and workbench specification.
- [PHYSICS_SPEC.md](PHYSICS_SPEC.md) — Authoritative SI-unit equations, Sharqawy seawater correlations, scaling envelopes, and numerical V&V test vectors.

## Author & License

Authored and maintained by **Varun Pramanik**.

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full terms and attribution notices.

---
*In honor of Mary the Jewess*
