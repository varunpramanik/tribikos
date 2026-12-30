# Tribikos — Living Milestone Backlog, Tech Debt & Deferred Decisions (`TODOS.md`)

> **Update Protocol:** Check off `[x]` items with commit SHA or PR reference as soon as verified. Whenever a shortcut, platform workaround, or fidelity deferral is introduced, log a numbered `TD-XX` (Tech Debt) or `DD-XX` (Deferred Decision) entry here immediately instead of burying assumptions in code. Review and synchronize this file at every milestone checkpoint and before merging any PR.

---

## 1. Milestone Execution Tracker

### Milestone 0 — Repository Bootstrap & Hardware Probe (`main` @ `3913409`)
- [x] Verify Kaby Lake host hardware (`i5-7360U`, `P = 2`, `AVX2`+`FMA`, `0` `AVX-512`, `7.6 GiB` RAM, `GLIBC 2.43`, `gcc 15.2.0`)
- [x] Verify PyPI & GitHub `tribikos` namespace hygiene (strictly no `trib` CLI alias)
- [x] Initialize public repo `varunpramanik/tribikos` with `Apache-2.0` `LICENSE`, `NOTICE`, `BRIEF.md`, `PHYSICS_SPEC.md`, and `README.md` (verbatim closing footnote `*In honor of Mary the Jewess*`)

### Milestone 1 — System Architecture, Mojo 1.3+ FFI Contract & Build Scaffold (`milestone/m1-architecture`, Draft PR #1)
- [x] Verify `uv 0.12.4`, `Python 3.14.4`, `Mojo 1.3.0 (421b1046)`, `NumPy 2.6.0`, `SciPy 1.18.1`, `iapws 1.5.5`, `FastAPI 0.170.4`, `Pydantic 2.14.4` (`92cbb5f`)
- [x] Vendor `modular/skills` locally in gitignored `.agents/skills/modular-skills/` and run empirical Mojo 1.3.0 shared-lib + zero-copy NumPy FFI + `objdump` AVX2 (`0` `zmm`) smoke test (`92cbb5f`)
- [x] Create `pyproject.toml`, `uv.lock`, serialized Kaby Lake `Makefile`, `src/tribikos/` skeleton, `docs/ARCHITECTURE.md`, and `tests/test_scaffold.py` (`92cbb5f`)
- [x] Fill `LICENSE` copyright (`Copyright 2026 Varun Pramanik`), resolve all Astra 6.3 audit findings (exact `CaSO4` crossover `1.695307338425`, 8-decimal `TV-SW-1A..1E`, Sharqawy Eq. 54, frozen 8-term `LN_PSAT_HORNER_COEFFS` `< 1e-6`, pure-SI `FFI_ABI_VERSION = 1` index enums, 4-zone UI contract) (`35306be`)
- [x] Resolve all 7 fresh-context Physics & Mojo FFI Critic findings and tune canonical 4-preset compact spar-buoy geometry (`A_wall = 0.020 m²`, `A_hull = 0.050 m²`, `M_1 = 12.0 kg`); receive unconditional Critic **PASS** (`ab0d87f`)
- [x] Add root `AGENTS.md` and `TODOS.md` governance & tracking docs on `milestone/m1-architecture` (`5987ea2`)
- [x] Restore `BRIEF.md` lines 162–177 and align FFI ABI v1 per-stage/exergy telemetry (`8*K + 86`), `PHYSICS_SPEC.md` §4.4, 3-tab Right Telemetry Deck, and M4 Colab notebook contract (`ed97775`)
- [x] Resolve Astra re-review items: scope Second-Law diagnostics (`TV-LIM-3D`), upgrade wave-phase homogenization to `N_phi = 256` (`TV-OPT-2E`, `sigma_beam in [0.005, 0.25]`), lock piecewise-linear forcing interpolation + `mode = 0` vs `mode = 1` San Diego contrast, reconcile `BRIEF.md` §§6.B.2/7/9, and add M2–M3 hardening guards + exact FFI enum index pin tests
- [x] **Gate:** Receive Varun's Milestone 1 sign-off, mark PR #1 ready, squash-merge into `main`, and sync trunk (merged via PR #1 @ `815354d`)

### Milestone 2 — Pure-Python Multi-Physics Reference Oracle (`milestone/m2-python-oracle`, Draft PR #2)
- [x] Populate Pydantic v2 bounded SI request/response models & `params_f64` pack/unpack helpers in `src/tribikos/schemas.py` (`f71dbc5`, `635ba70`)
- [x] Implement `src/tribikos/physics/seawater.py` (Sharqawy 2010 Eqs. 8, 9, 36, 54, exact integral `h_sw`, `h_v`, `iapws` SI-adapted cross-checks, Horner `P_sat_w` using `LN_PSAT_HORNER_COEFFS`) (`f71dbc5`)
- [x] Implement `src/tribikos/physics/scaling.py` (alkaline `80 °C` advisory, Standiford–Badger hemihydrate & gypsum dual-surface margins, `SAFE` / `WARNING` / `CRITICAL_GYPSUM_SCALE`) (`f71dbc5`)
- [x] Implement `src/tribikos/physics/optics.py` (solar trajectory, `diurnal_tracking` / `fixed_zenith`, wave-pitch RAO + drop-in `rom_hydrodynamics.json` loader, analytical `erf` + 256-pt wave homogenization evaluated once per $C$ in `mode = 0` + 256-pt clipped midpoint reference) (`635ba70`)
- [x] Implement `src/tribikos/physics/cascade.py` (bracketed 1-D shooting/marching $N$-stage opaque MED cascade with filmwise/dropwise regimes, wave-assisted hull condenser, out-of-domain `-1` return guards for $T \notin [278.15, 408.15]\text{ K}$ or $s \notin [0, 0.120]$, explicit status codes `0 / 1 / -1`) (`635ba70`, `180c394`)
- [x] Implement `src/tribikos/physics/boiler.py` (conservative extensive `[M_salt_1, H_1]` diurnal ODE via segment-by-segment `scipy.integrate.RK45` `rtol=1e-7, atol=1e-9` + fixed-step RK4 with internal substeps $\Delta t_{\text{sub}} \le 10\text{ s}$ and piecewise-linear forcing interpolation, $A_{\text{abs}} = A_{\text{ap}}/C$ window loss, proportional total-recovery feed law, whole-run status precedence `-1 > 0 > 1`) (`635ba70`, `180c394`)
- [x] Implement `src/tribikos/physics/presets.py` (frozen 4-preset definitions matching `PHYSICS_SPEC.md` §5.3) (`635ba70`)
- [x] Implement `tests/test_physics_vv.py` covering `TV-SW-1A..1E` (including independent `alkaline_scale_advisory`), crossover & ordering, `TV-OPT-2A..2E`, `TV-LIM-3A`, `TV-LIM-3B`, `TV-LIM-3D` (idle warming stored exergy), `TV-PAR-3C` (per-step active-stage conservation/monotonicity, 24-hr mass `< 1e-6` / salt `< 1e-6` / energy `< 1e-5`, $\Delta t = 60\text{ s}$ vs $30\text{ s}$ `< 1e-4`, and San Diego `mode = 0` vs `mode = 1` contrast) (`a120a0f`, `180c394`)
- [x] **M2 regression — fast boiler response** (PR #1 review at `d1c0de1`). Start one effect with 1 kg of brine, boiler/feed/sea at 293.15 K, initial and feed salt fraction 0.035, recovery 0.45, absorbed power 1,000 W, zero receiver losses and hull UA 2,500 W/K. At 10 s, compare against a refined solution (≈293.847256 K). A single 10 s RK4 step gives ≈291.352412 K, below the sea despite heating. Treat 10 s as a ceiling. Verify convergence by refining internal steps independently of the forcing grid. Use shorter steps or adaptive error control instead of clipping the state. (`635ba70`, `a120a0f`)
- [x] **M2 optics — test both tracking outcomes.** Rename mode 0 “Idealized diurnal tracking” in `PHYSICS_SPEC.md` §5.3 and preset labels. It removes slow pointing error but still pitches. Retain the San Diego result favoring tracking. Repeat *Over-Focused Tilt Miss* with only Hs = 7.5 m, Tp = 14 s and damping ratio 0.05 changed. Check whether fixed zenith wins (≈6.59 vs ≈6.06 kg/day tracked). Treat this as a model stress test. Use `TV-OPT-2E-1` and `TV-OPT-2E-2` to isolate the effect of pointing bias over one cycle. (`f71dbc5`, `635ba70`, `a120a0f`)
- [x] **M2 wave averaging.** Check C = 14.3455, pitch amplitude 0.785 rad, bias 0, beam σ = 0.005 rad against a high-resolution or independent integral (≈0.05665385 capture). The 256-phase result differs by ≈1.17 × 10⁻⁵, within the existing 10⁻⁴ absolute tolerance. Label reported maxima as sample-specific and the σ floor as a modeling choice. Solar disk radius and Gaussian standard deviation are different quantities. (`f71dbc5`, `635ba70`, `a120a0f`)
- [x] Clear `TD-06` while updating the M2 specifications and tests (`f71dbc5`).
- [x] Run fresh-context **Physics & Mojo FFI Critic** audit (resolved all 3 `boiler.py` edge-case blockers in `180c394`; received unconditional Critic **PASS**, `46/46` `pytest`, `ruff`, `mypy src tests` clean) and post V&V summary table on Draft PR #2
- [ ] **Gate:** Receive Astra / Varun review sign-off and squash-merge PR #2 into `main`

### Milestone 2.5 — Mojo 1.3.0 AVX2 SIMD Shared-Library Kernels (`milestone/m2.5-mojo-simd`)
- [ ] Implement `src/mojo/tribikos_kernels.mojo` conforming to `FFI_ABI_VERSION = 1` (`solve_diurnal_med_mojo`, `sweep_tradespace_2d_mojo`, `integrate_wave_optics_mojo`) using unified `def`, `from_numpy_array[DType.float64]`, `SIMD[DType.float64, 4]`, `std.algorithm.vectorize`, and shared `LN_PSAT_HORNER_COEFFS`
- [ ] Implement lightweight 2-worker POSIX `pthread_create` / `pthread_join` sweep dispatcher via `std.ffi.external_call` capped at `PHYSICAL_CORES = 2` with owner handle lifetime pinning and guaranteed `pthread_join` cleanup on partial thread-spawn failure
- [ ] Build `src/tribikos/tribikos_kernels.so` via `make build-mojo` (`--target-cpu skylake`) and verify `0` AVX-512 `zmm` instructions via `objdump -d`
- [ ] Implement `tests/test_mojo_parity.py`: Python ↔ Mojo `rtol < 1e-5` across all 4 presets, `TV-OPT-2A..2E` `atol < 1e-4`, `num_workers=1` vs `num_workers=2` numerical equality on odd/prime (`3 × 5`) and full (`12 × 15`) grids, invalid-buffer entry-guard tests (including overlapping-slice byte-range aliasing `a[:-1]` vs `a[1:]` on 1,442 floats, non-finite inputs, non-monotonic `time_s`, and no-partial-write verification), and Kaby Lake wall-clock speedup benchmarks
- [ ] Run the M2 fast-response and high-pitch cases through the native solver too. Compare with the refined reference and check the direction of the tracking effect. Agreement between engines alone can conceal a shared discretization error.
- [ ] Run fresh-context **Physics & Mojo FFI Critic** audit, post parity/benchmark table + Artifact, and squash-merge PR #3

### Milestone 3 — FastAPI Backend & 4-Zone Parametric Engineering Workbench (`milestone/m3-workbench-ui`)
- [ ] Implement `src/tribikos/api/` FastAPI server (engine switcher `mojo` vs `python`, measured `solve_time_ms`, scenario presets, 2D tradespace sweep guarded by process-wide `threading.Semaphore(1)`, single-boundary `kg -> L` display conversion via `RHO_DISTILLATE_REF_KG_M3 = 998.2336`, `rom_hydrodynamics.json` upload/load)
- [ ] Wire `tribikos` CLI (`src/tribikos/cli.py`) and `Makefile` `dev` target (`NODE_OPTIONS="--max-old-space-size=2048"`)
- [ ] Scaffold & build `web/` (React 18 + TypeScript + Vite + Tailwind CSS + Plotly.js) implementing all 4 zones specified in `docs/ARCHITECTURE.md` §5 & `BRIEF.md` §8: Top Header/KPI Bar, Left Bounded Control Rail, Center Interactive Buoy Schematic (SVG, explicitly labeled *Peak-Production Snapshot*), and Right Telemetry Deck (3 tabs: *24-Hr Diurnal Dynamics*, *Stage Cascade Waterfall* with peak stage heat flux / equivalent required wall area, *Exergy Losses & Live 2D Trade-Space Explorer* showing First-Law breakdown + scoped Second-Law diagnostics & signed unallocated remainder)
- [ ] **Include interactive explainers in the workbench’s output visualization suite.** Let users open a focused widget from a surprising result, vary one assumption and see why the result changes. Keep the current run intact. Show the assumptions, units and a contrasting case where the effect weakens or reverses.
  - [ ] **First widget — When can a fixed mount catch more sunlight?** Animate two buoys with identical sinusoidal pitch. One lens points at the Sun at rest, the other is upright at rest. Show the Sun, moving acceptance cones, angular speed and synchronized alignment timelines. Support pause, replay, scrubbing and slow motion. Make it easy to see the slow turnaround versus the fast center crossing.
  - [ ] **Verify the teaching example.** With a 14 s wave, Sun 30° from vertical and a hard ±4° acceptance window, switching from ±30° to ±5° pitch reverses the winner. At ±30°, tracking aligns for 1.19 s and fixed for 2.33 s. At ±5°, tracking aligns for 8.26 s and fixed for 0 s. Check these durations independently of animation frame rate. Label them as time in alignment. For simulated beam capture use the solver’s Gaussian optics and distinguish both quantities from daily freshwater yield.
  - [ ] Demonstrate both settings during M3 browser verification. Record future widget candidates as specific questions when simulations reveal new behavior. Examples include why extra effects can stall production and how GOR can rise while daily yield falls.
- [ ] Add `tests/test_api.py` (`httpx` + FastAPI `TestClient`) and run serialized frontend `tsc` / `vite build`
- [ ] **Visual Demo & Browser Verification Gate:** Verify zero browser console/API errors and capture browser screenshot artifacts across two presets comparing Python vs. Mojo `solve_time_ms` and rendering the 2D `N × C` contour heatmap
- [ ] Run fresh-context **Workbench UX & Resilience Critic** audit, post V&V summary + Artifact, and squash-merge PR #4

### Milestone 4 — Google Colab Level-2 Hydrodynamics & Final Documentation (`milestone/m4-colab-rom`)
- [ ] Author self-contained `notebooks/colab_level2_surrogate.ipynb` ready for Google Colab running a **5,000-point Sobol global sensitivity analysis** and **`Capytaine` 3D linear wave RAO precomputation** exporting `rom_hydrodynamics.json`
- [ ] Validate `rom_hydrodynamics.json` schema compatibility and drop-in round-trip locally against `optics.py` and the Workbench API
- [ ] Document how to reproduce the wave-pitch comparison in the workbench, including the assumptions behind the simplified animation and the limits of applying a sinusoidal result to irregular seas.
- [ ] Perform final `README.md` documentation polish (strictly preserving `---\n*In honor of Mary the Jewess*` as the final two lines)
- [ ] Run dual fresh-context Critics (**Physics & Mojo FFI** + **Workbench UX & Resilience**), post final V&V report + Artifact, and squash-merge PR #5

---

## 2. Tracked Technical Debt (`TD-XX`)

| ID | Area | Description & Impact | Mitigation / Exit Criterion |
| :--- | :--- | :--- | :--- |
| **`TD-01`** | Mojo Parallelism | Standalone `mojo 1.3.0` moved `parallelize` out of `std.algorithm` into the heavy `max` accelerator package (`max.algorithm`). M2.5 implements a custom 2-worker POSIX `pthread` dispatcher via `std.ffi.external_call`. | Linux/macOS POSIX portable and zero extra install weight on 7.6 GiB RAM; revisit if Modular restores a lightweight CPU thread pool in `std`. |
| **`TD-02`** | Mojo FFI Arity | `PythonModuleBuilder.def_function` caps exported functions at 6 `PythonObject` arguments, requiring positional packing in `params_f64[20]` and `forcing_f64[4*K]`. | Mitigated by frozen `FFI_ABI_VERSION = 1` `IntEnum` maps (`src/tribikos/schemas.py`) and strict entry-length validation; keep Python & Mojo indices tested in lockstep. |
| **`TD-03`** | Compiler Portability | `mojo 1.3.0` rejects `--target-cpu native` (`unknown target CPU 'native'`); `Makefile` defaults to `MOJO_TARGET_CPU ?= skylake` for Kaby Lake AVX2 safety. | Users on non-x86 (e.g., Apple Silicon `arm64`) must override `MOJO_TARGET_CPU` or omit `--target-cpu` (host default); consider auto-detecting `uname -m` in M2.5 `Makefile`. |
| **`TD-04`** | Local Git Credential Config | Workstation `.git/config` uses an absolute repo-local path to the Antigravity GitHub plugin launcher (`gh auth git-credential`) plus `core.askPass = /bin/false` to prevent `ksshaskpass` hangs. | Strictly repo-local (never committed, never `--global`); harmless to external contributors cloning the repo. |
| **`TD-05`** | ~~Spec Truncation in `BRIEF.md`~~ *(RESOLVED)* | ~~`BRIEF.md` §8 previously ended mid-bullet at line 162.~~ | **RESOLVED (M1):** Varun restored `BRIEF.md` lines 162–177 verbatim; `docs/ARCHITECTURE.md` §5, `PHYSICS_SPEC.md` §4.4, `schemas.py` (`8*K + 86`), and M3/M4 checklists are fully aligned. |
| **`TD-06`** | ~~Specification consistency (M2)~~ *(RESOLVED)* | ~~`BRIEF.md` §4 still mentions `native` and `parallelize`. §7.2 mixes power and stored energy. Test inventories in `AGENTS.md` §1 and `docs/ARCHITECTURE.md` §1 omit newer cases.~~ | **RESOLVED (M2):** Aligned `BRIEF.md` §§4.2/4.3/7.2 with `--target-cpu skylake`, capped 2-worker POSIX `pthread` pool, and integrated 24-hr energy + $\Delta H_1$ (alongside instantaneous power + $dH_1/dt$); added `TV-OPT-2E` and `TV-LIM-3D` to `AGENTS.md` §1 and `docs/ARCHITECTURE.md` §1. |
| **`TD-07`** | Pure-Python `RK45` Test Runtime (Non-Blocking) | Segment-by-segment `scipy.integrate.RK45` instantiation (capped at `10.0 s` per forcing knot without persistent stepper reuse / FSAL carry-over across intervals) causes the 46-test pure-Python V&V suite to take `~4.5–4.8 min` on the 2-core Kaby Lake laptop. | Non-blocking; no impact on Milestone 2.5 native Mojo AVX2 kernel speed. Optional future optimization: reuse FSAL slope / relax per-interval `RK45` re-instantiation overhead while preserving forcing-knot alignment and mid-interval domain checks. |

---

## 3. Deferred Physics & Engineering Decisions (`DD-XX`)

| ID | Domain | Level-1 Choice (Current Scope) | Deferred Higher-Fidelity Upgrade |
| :--- | :--- | :--- | :--- |
| **`DD-01`** | Non-Imaging Optics | Conservative 2D meridional pitch-plane etendue limit $\theta_{\text{accept}}(C) = \arcsin(1/C)$ with 256-ray clipped midpoint Gaussian dispersion. | Full 3D Monte-Carlo ray-traced multi-facet Fresnel/CPC dome with coupled roll/pitch/azimuth incidence and refraction losses. |
| **`DD-02`** | Mineral Scaling Kinetics | Empirical Standiford–Badger seawater hemihydrate (Stage 1) and gypsum (Stages 2..N) solubility envelopes. | Calibrated carbon-nanoparticle slurry nucleation induction-time kinetics, wall shear scouring, and transient fouling conductance decay $U(t)$. |
| **`DD-03`** | MED Thermal Recovery | Quasi-steady Stages $2 \dots N$ with unpreheated seawater feed to Stage 1 ($T_{K,\text{feed}} = T_{K,\text{sea}}$). | Level-2 regenerative feed preheaters (recovering distillate/brine sensible heat) and multi-stage dynamic liquid/metal thermal holdup ODEs. |
| **`DD-04`** | Vacuum & Non-Condensables | Ideal pure-water saturation vacuum pressure $P_{\text{sat},w}(T_v)$ with constant condensation regime $U_{\text{wall}}$. | Non-condensable gas (NCG) accumulation blanketing on hydrophobic walls plus vacuum-pump / steam-ejector parasitic energy budget. |
| **`DD-05`** | Offshore Hydrodynamics | Stationary 24-hr sea-state RAO ($\Theta_{\max}$) with 256-point wave-phase optical homogenization (plus M4 `Capytaine` BEM drop-in RAO). | Time-domain irregular JONSWAP wave-group synthesis with coupled 6-DOF heave–pitch–internal-sloshing dynamics and mooring tension effects. |
| **`DD-06`** | Wave-aware pointing (exploratory) | Keep the two current modes. A rocking lens dwells near each turning point, so a deliberate offset might improve capture in some sea states. | Sweep the mean pointing offset at fixed aperture, weather and wave motion. Compare against tracking and fixed zenith using cycle-average capture, daily absorbed heat and yield. Check whether the advantage survives irregular waves and actuation costs before proposing a controller. |
| **`DD-07`** | Optical validation | The acceptance law and pitch response are model assumptions. | Measure transmitted power versus incidence angle for a small collector, normalized to incident power at the aperture. Compare the measured curve with the assumed one, then replay the same rocking motion through both curves to test the predicted reversal. |
