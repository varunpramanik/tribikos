# Tribikos

**Tribikos** is an open-source multi-physics simulation and engineering workbench for a hypothetical offshore solar desalination buoy.

I'm building it for two reasons:

1. **Testing a speculative hardware idea against real numbers:** In some ways, this project is an exercise in hard science fiction bound to actual physics. It grew out of a chain of first-principles questions around coastal water scarcity, thermodynamic floors in desalination, and simple wilderness solar stills. Rather than hand-waving a clever concept, I wanted a model strict enough to show where the physics cooperates—and where it breaks. A convincing proof of why this buoy *wouldn't* work at sea still counts as a win.
2. **Learning the craft of scientific simulation, verification, optimization, and visual design:** Movies love simulations someone spins up in five seconds with a slick interface, whereas real engineering models are tough to configure, easy to silently corrupt, and notorious for clunky UIs. I'm using Tribikos as a personal lab to study optics, seawater thermodynamics, conservation-law testing, SIMD acceleration in Mojo, and how to design interfaces ("explorable explanations") that make complex physical trade-offs intuitive.

## The Machine

A basic floating solar still—essentially a clear dome over seawater—runs into a physical contradiction: the same transparent sheet has to let sunlight *in* while rejecting latent condensation heat *out*. Under open sun, the cover heats up, condensed droplets scatter incoming light, and daily output stalls around a few liters per square meter.

Tribikos explores what happens if you decouple optical capture from condensation inside a weighted offshore **spar buoy**:

- **Concentrating optics + volumetric heating:** Above the waterline, an inward-grooved Fresnel or Compound Parabolic Concentrator (CPC) dome targets a wide-angle 3x–10x sweet spot (simulated across 1x–15x to test over-focusing limits), directing sunlight through a quartz window straight into flowing seawater seeded with dark carbon particles. Heating the fluid volumetrically keeps concentrated energy off a solid metal boiler plate where mineral scale tends to bake on.
- **Multi-effect distillation (MED) across opaque metal walls:** Evaporating water takes roughly 628 kWh of thermal energy per cubic meter. Instead of losing that latent heat after one pass, the buoy stacks up to 12 variable-pressure stages separated by opaque titanium or copper-nickel walls. Steam condensing on one side boils lower-pressure seawater on the other, recycling the same solar energy until Boiling Point Elevation (BPE) eats up the remaining temperature margin.
- **Submerged ocean heat sink:** Below the waterline, a finned metal hull rejects the final stage's latent heat directly into cool ambient seawater—allowing thermally conductive metals and hydrophobic dropwise condensation surfaces that a transparent solar cover couldn't use.

## A Sample Trade-Off: Sun Tracking vs. Wave Pitch

Tighter solar concentration raises top-stage temperature, which unlocks more distillation stages—up to a catch. By conservation of etendue, higher concentration narrows the optical acceptance cone. On a pitching buoy, a tight beam doesn't stay pointed where you want it.

Comparing two lens mounts across the same idealized clear day at **15x concentration** shows how quickly wave motion flips an intuitive design choice on its head:

| Simulated Buoy Pitch | Diurnal Sun Tracking | Fixed Zenith Lens |
| :--- | ---: | ---: |
| **±5°** (moderate swell) | **48.73 kg/day** | 0.55 kg/day |
| **±44°** (extreme pitch stress test) | 6.04 kg/day | **6.57 kg/day** |

In moderate pitch (±5°), tracking the Sun across the sky dominates. Under an extreme ±44° swing, the tracker's yield drops by nearly 43 kg/day, and the fixed upright lens edges ahead by about half a kilogram—catching brief windows near the turnaround points of the buoy's swing where harmonic motion slows down.

That kind of non-obvious coupling is the main reason to build the simulator: **does the next unit of engineering budget belong in active tracking, wider-angle low-concentration optics, or better hydrodynamic pitch damping?**

<details>
<summary>Reproduce this comparison, launch the workbench, or run the V&amp;V suite locally</summary>

With [`uv`](https://docs.astral.sh/uv/) (which manages Python and `mojo` 1.3+) and `Node.js` / `npm` (`20+`) installed, run this from a clean repository checkout to reproduce the pitch comparison (try changing `(5, 44)` to `(5, 20, 30, 44)` to inspect where the crossover happens):

```bash
uv run --frozen python - <<'PY'
from math import radians

from tribikos.physics import get_preset, solve_diurnal_med_python
from tribikos.schemas import OpticalTrackingMode as Mode

buoy = get_preset("over_focused_tilt_miss")
for pitch in (5, 44):
    for mode in (Mode.DIURNAL_TRACKING, Mode.FIXED_ZENITH):
        case = buoy.model_copy(update={
            "theta_max_override_rad": radians(pitch),
            "optical_tracking_mode": mode,
        })
        day = solve_diurnal_med_python(case).summary
        print(f"±{pitch}°  {mode.name}  {day.m_distillate_total_kg:.2f} kg")
PY
```

To install dependencies, compile the native Mojo AVX2 kernel, build the frontend bundle, and launch the local workbench at `http://127.0.0.1:8000`:

```bash
uv sync --frozen
make build-mojo
npm --prefix web ci
make build-web
uv run --frozen tribikos serve
```

After running `make build-mojo`, execute the full thermodynamic conservation, compiled Mojo parity, and FastAPI test suite:

```bash
uv run --frozen pytest
```

</details>

## What's Grounded vs. What's Simplified

To keep the model useful without pretending it's a finished naval digital twin, Tribikos separates empirical correlations from explicit simplifying assumptions:

- **Empirical seawater & scaling physics:** Seawater density, specific heat, analytical enthalpy integrals, pure-water saturation (`IAPWS-IF97`), and Boiling Point Elevation follow published correlations from Sharqawy, Lienhard & Zubair (2010), paired with retrograde solubility envelopes for alkaline scale (CaCO₃) and gypsum (CaSO₄). Governing SI equations and numerical test vectors live in [`PHYSICS_SPEC.md`](PHYSICS_SPEC.md).
- **Conservation & ceiling invariants:** Automated tests enforce water mass, salt mass, and First-Law thermal energy balances across 24-hour diurnal runs, verify that single-stage output stays below the theoretical latent-heat ceiling, and test BPE choking when too many stages are stacked onto a narrow temperature span.
- **Known simplifications & open questions:** Wave pitch defaults to a 1D damped harmonic transfer function (with drop-in 3D potential-flow RAO support via [`rom_hydrodynamics.json`](notebooks/rom_hydrodynamics.json) and irregular-sea comparisons in [`docs/wave_pitch_comparison.md`](docs/wave_pitch_comparison.md)); stepped stage vacuum pressures are assumed maintainable without deducting vacuum-pumping power; and scaling flags mark thermodynamic precipitation thresholds rather than time-dependent surface fouling rates.

## Architecture & Current Status

- **Python & SciPy Reference Oracle ([`src/tribikos/physics/`](src/tribikos/physics/)):** Pure-Python 1D dynamic solver, `IAPWS-IF97` steam properties, and strict Pydantic schemas serving as the readable ground-truth baseline.
- **Mojo 1.3+ AVX2 Performance Kernel ([`src/mojo/tribikos_kernels.mojo`](src/mojo/tribikos_kernels.mojo)):** Native SIMD-vectorized solver (`tribikos_kernels.so`, 4-wide `Float64` AVX2 lanes) communicating over a zero-copy NumPy FFI boundary so multi-hundred-point 2D trade-space sweeps run quickly on modest Linux laptop hardware. Cross-language parity and timings are recorded in [`docs/benchmarks/m2_5_mojo_avx2_benchmarks.md`](docs/benchmarks/m2_5_mojo_avx2_benchmarks.md).
- **Parametric Engineering Workbench ([`src/tribikos/api/`](src/tribikos/api/), [`web/`](web/)):** FastAPI + React/TypeScript + Plotly.js dark-mode browser interface pairing bounded engineering inputs, a live `Mojo AVX2 (.so)` vs. `Python SciPy` engine switcher, an interactive chined CPC-Fresnel buoy cross-section alongside an explorable 1:1 to-scale mechanical packaging & hydrostatic stability (`GM`) view, 3-tab diurnal/cascade/exergy telemetry with 2D $N \times C$ trade-space contour maps overlaid with physical packaging boundaries, and an interactive wave-pitch alignment explainer.
- **Physical Packaging, Mass Distribution & Hydrostatic Feasibility ([`src/tribikos/physics/feasibility.py`](src/tribikos/physics/feasibility.py), [`PHYSICS_SPEC.md`](PHYSICS_SPEC.md) §6):** Base-SI geometric fit, separated dry/liquid/ballast waterline balance, and free-surface-corrected initial metacentric height ($GM_{\text{eff}}$) screening on the M4 stepped-spar reference hull—combining $2^{14} = 16{,}384$ sampled corner witnesses with certified continuous-box interval bounds across explicit design-input ranges (shell thicknesses, component masses, and assumed float-orifice vs. passive gravity-loop seal envelopes—both hydraulically unverified) to show where thermally productive configurations pass, fail, or remain undetermined.
- **Level-2 Hydrodynamics & Global Sensitivity Notebook ([`notebooks/colab_level2_surrogate.ipynb`](notebooks/colab_level2_surrogate.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/varunpramanik/tribikos/blob/main/notebooks/colab_level2_surrogate.ipynb), [`notebooks/rom_hydrodynamics.json`](notebooks/rom_hydrodynamics.json)):** Self-contained Google Colab workflow featuring a **57-point (`2.0–30.0 s`) `Capytaine 3.1.0` 3D linear BEM** wave-slope-normalized pitch RAO export (`rom_hydrodynamics.json`), a 5,120-evaluation scrambled Sobol global sensitivity analysis, and Level-2 Cubic RBF / Degree-3 Ridge response-surface surrogates validated on an independent 512-point scrambled Sobol holdout.

**Project docs:** [`BRIEF.md`](BRIEF.md) · [`PHYSICS_SPEC.md`](PHYSICS_SPEC.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/benchmarks/m2_5_mojo_avx2_benchmarks.md`](docs/benchmarks/m2_5_mojo_avx2_benchmarks.md) · [`docs/wave_pitch_comparison.md`](docs/wave_pitch_comparison.md) · [`notebooks/colab_level2_surrogate.ipynb`](notebooks/colab_level2_surrogate.ipynb) · [`tests/`](tests/) · [`TODOS.md`](TODOS.md)

## Why "Tribikos"

Zosimos of Panopolis documented the *tribikos* (τριβικός)—a beaten-copper distillation apparatus feeding three condensing tubes into separate receivers, attributed to Mary the Jewess in ancient Alexandria. It felt like an earned namesake for a machine built around multi-stage condensation across opaque metal walls.

Created and maintained by **Varun Pramanik**. Licensed under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE) for attribution details.

---
*In honor of Mary the Jewess*
