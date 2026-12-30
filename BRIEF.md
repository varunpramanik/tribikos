# Project Brief: Tribikos — Solar-Concentrating MED Buoy Simulation & Parametric Workbench

## 1. Mission & Product Vision
Build **Tribikos**, an open-source, physically grounded 1D dynamic multi-physics simulation engine (hybrid **Python + Mojo 1.3+ SIMD**) and interactive browser-based **Parametric Engineering Workbench** ("Explorable Explanation") running locally on Kubuntu Linux.

Named after the three-armed beaten-copper distillation apparatus attributed to Mary the Jewess in ancient Alexandria, **Tribikos** models an autonomous offshore **Spar-Buoy Desalinator** combining:
1. **Low-concentration non-imaging optics** (3x–10x inward-grooved Fresnel / Compound Parabolic Concentrator dome) resilient to moderate wave tilt.
2. **Volumetric seawater absorption** (focused sunlight entering through a quartz window into carbon-seeded flowing seawater in Stage 1 to reduce solid-wall mineral crusting).
3. **Multi-Effect Distillation (MED) opaque cascade** ($N$ variable-pressure stages recycling latent heat of condensation across opaque metal walls).
4. **Submerged opaque metal hull condenser** rejecting final-stage latent heat directly into cool ambient seawater with hydrophobic dropwise condensation enhancement.

The interface must operate like a responsive, high-contrast engineering instrument—replacing opaque script configs or multi-tab spreadsheets with direct manipulation, clear causal telemetry, and explicit physical constraint alerts.

---

## 2. Multi-Agent Orchestration Protocol (Carbon High + Neon & Helium Subagents)

### A. Role Hierarchy
- **Main Thread — Carbon High (Lead Architect, Validator & User Liaison):**
  - Owns system architecture, `/plan` and `/artifact` milestone publications, mathematical/thermodynamic sign-off, PR merge authorization, and all direct conversation with Varun.
  - **Context Hygiene Rule:** Carbon High must NOT spend main-thread tokens writing boilerplate React markup, scaffolding configs, repetitive test fixtures, or running raw shell trial-and-error loops. Delegate execution and focused audits to **Neon** and **Helium** subagents.
- **Subagents — Neon & Helium (Coding, Grunt Work & Focused Adversarial Reviews):**
  - Route tasks deliberately between **Neon** and **Helium** according to task complexity and speed:
    1. **Structured Module Coding:** Dispatch scoped implementation packets (Sharqawy seawater correlations, Mojo SIMD/FFI kernels, FastAPI endpoints, SVG/Plotly React modules, Colab notebook cells) with explicit file ownership so two subagents never edit the same file concurrently.
    2. **Grunt Work, Environment & Git Tooling Ops:** Dispatch fast environment probes (`lscpu`, `uv`, `npm`, `gh` status, namespace queries), project scaffolding, lint/typecheck passes (`ruff`, `mypy`, `tsc`), formatting, and draft PR branch preparation.
    3. **Fresh-Context Focused Reviews (Mandatory Pre-Merge Critics):** Before Carbon merges any milestone PR, spawn a fresh-context review subagent (given ONLY the `git diff`, test logs, and relevant section of `BRIEF.md`) to perform an adversarial audit:
       - *Physics & Mojo FFI Critic:* Audits unit consistency (SI internally: $\text{K}$, $\text{Pa}$, $\text{kg}$, $\text{J}$), energy/mass conservation edge cases, Mojo 1.x memory ownership, and zero-copy buffer lifetimes.
       - *Workbench UX & Resilience Critic:* Audits UI state responsiveness, NaN/divergence handling, unit labels, and React render performance.

### B. Subagent Task-Packet Contract
Every subagent prompt dispatched by Carbon must specify:
1. **Allowed write paths** (strictly bounded file list).
2. **Input/output schema or equation contract**.
3. **Verification command** the subagent must pass locally before returning control to Carbon.

---

## 3. Public GitHub Repository, Namespace Hygiene, Licensing & Milestone PR "Auto-Save" Workflow

### A. Live Namespace Verification & CLI Alias Guardrail (Milestone 0)
- Before locking in package metadata in `pyproject.toml` or `package.json`, have a subagent run live registry and repository collision checks:
  - `pip index versions tribikos` (falling back to `python3 -m pip index versions tribikos` or querying `https://pypi.org/pypi/tribikos/json` via `curl` if system `pip` is absent outside `uv`).
  - `gh search repos tribikos`
  - Record the results in the Milestone 1 Plan Artifact to confirm no conflicting simulation, visualization, or desalination packages have claimed the namespace.
- **CLI Entry-Point Guardrail:** Keep the Python package name `tribikos`, the compiled Mojo shared library `tribikos_kernels.so`, and any `pyproject.toml` `[project.scripts]` entry point strictly named **`tribikos`**. Do **NOT** register a shortened `trib` CLI alias, avoiding `$PATH` collisions with an unrelated developer release-workflow plugin (`trib`).

### B. Repository Bootstrap, Attribution (`Apache-2.0` + `NOTICE`) & README Footnote
- Verify GitHub authentication via `gh auth status` using the connected GitHub account.
- Initialize git (`main` branch) and create a **public** repository:
  ```bash
  gh repo create tribikos --public --source=. --remote=origin --description "Interactive multi-physics & Mojo SIMD simulation workbench for a solar-concentrating MED desalination buoy"
  ```
- **Open-Source Licensing & Attribution:** License under **Apache License 2.0**:
  - Commit the standard `LICENSE` text (`Apache-2.0`).
  - Commit a root `NOTICE` file containing:
    ```text
    Tribikos — Solar-Concentrating MED Buoy Simulation & Parametric Workbench
    Copyright 2026 Varun Pramanik

    This product includes open-source multi-physics simulation software and
    interactive visual analytics originally designed and developed by Varun Pramanik.
    ```
  - Include clear authorship credit for **Varun Pramanik** in `pyproject.toml`, `package.json`, and `README.md`.
- **Mandatory `README.md` Closing Footnote:** Place a footnote at the very bottom of `README.md` (as the final line of the file in Milestone 0, and preserved at the very bottom through Milestone 4's final documentation update) reading verbatim:
  ```markdown
  ---
  *In honor of Mary the Jewess*
  ```

### C. Sequential Milestone PR "Auto-Save" Loop
Every milestone (`M1` through `M4`) must be auto-saved to GitHub through a clean, auditable Pull Request lifecycle:
1. **Sync & Branch off `main`:** Always start from an up-to-date trunk (`git checkout main && git pull --ff-only`) and create a sequential branch (`milestone/m1-architecture`, `milestone/m2-python-oracle`, `milestone/m2.5-mojo-simd`, `milestone/m3-workbench-ui`, `milestone/m4-colab-rom`). **Do NOT chain dependent stacked PR branches** (avoids GitHub CLI branch-deletion auto-close bugs).
2. **Immediate Draft PR & Incremental Checkpoints:** After the first scaffold commit on a milestone branch, push and open a draft PR (`gh pr create --draft --base main --title "..." --body "..."`). Push atomic checkpoint commits as subagent packets complete so progress is continuously backed up remotely.
3. **Review + V&V Gate:** Run the full `pytest` / lint / build verification suite and the fresh-context Neon/Helium review pass. Append a concise **Verification Summary Table** (test results, conservation residuals, benchmark timings) as a PR comment (`gh pr comment`) AND emit an Antigravity Artifact.
4. **Auto-Merge & Clean Up:** Once checks pass, mark ready and merge via:
   ```bash
   gh pr ready
   gh pr merge --squash --delete-branch
   git checkout main && git pull --ff-only
   ```
   *(Never pass `--disable-auto` to `gh pr merge`.)*
5. **Human Interaction Cadence:** Pause for Varun's interactive sign-off at **Milestone 1 (`/plan` + Architecture PR)** and whenever a physical invariant or hardware blocker arises; otherwise automatically advance and merge validated milestones while reporting crisp progress updates on the main Carbon thread.

---

## 4. Target Hardware Guardrails: 2017 Intel MacBook Pro (Kubuntu Linux)

This machine uses a 7th-Gen Intel **Kaby Lake** `x86_64` processor (2 physical cores / 4 threads on 13-inch models, or 4 physical cores / 8 threads on 15-inch models) supporting **256-bit `AVX2` and `FMA`** (`x86-64-v3`), typically paired with **8 GB or 16 GB LPDDR3 RAM** in a thin thermal envelope.

Enforce these mandatory Step 0 checks and runtime guardrails:
1. **Step 0 Hardware Probe:** Run `uname -m`, `lscpu`, `grep -m1 flags /proc/cpuinfo`, `free -h`, `ldd --version`, and `cc --version`. Confirm:
   - `glibc >= 2.34` and presence of a working C linker (`gcc` or `clang`, required by Mojo).
   - Presence of `x86-64-v3` flags (`avx`, `avx2`, `fma`, `bmi1`, `bmi2`).
   - Exact physical core count ($P \in \{2, 4\}$) and total RAM ($8\text{ GiB}$ vs. $16\text{ GiB}$).
2. **SIMD & Compiler Targeting:**
   - Compile Mojo shared libraries with `--target-cpu skylake` (as enforced by `make build-mojo`, since Mojo 1.3.0 rejects `--target-cpu native`), targeting **4-wide `Float64` (256-bit AVX2)** SIMD vectors. **Do not emit or assume 512-bit `AVX-512` instructions.**
3. **Thermal & Memory Throttling Protection:**
   - **Serialize Heavy Compiles:** Do not run `mojo build`, `npm run build` (`vite`/`tsc`), and parallel `pytest` workers simultaneously. Execute heavy compilation steps sequentially so RAM stays comfortably below swap thresholds on 8–16 GB systems.
   - **Cap Thread Pools to Physical Cores:** Cap the Mojo sweep worker pool (a 2-worker POSIX `pthread` pool, since standalone Mojo 1.3.0 moved `parallelize` to `max`) to physical core count $P$ (2 on the target Kaby Lake host) rather than oversubscribing hyperthreads during sustained sweeps, keeping chassis temperatures stable and latency predictable.
   - **Bound Node Memory:** Set `NODE_OPTIONS="--max-old-space-size=2048"` in frontend build/dev scripts.

---

## 5. Stack & Coupled Multi-Physics Sub-Models (Level-1 Fidelity)

### A. Software Stack
- **Environment Management:** `uv` (`pyproject.toml`, Python 3.11+, package `tribikos`) + top-level `Makefile` (`make setup`, `make build-mojo`, `make test`, `make dev`).
- **Python Reference & API Layer:** `numpy`, `scipy` (`solve_ivp`, `root`), `iapws` (IAPWS-IF97 steam properties), `pydantic` (strict physical bounds & SI units), `fastapi` + `uvicorn`, `pytest`.
- **Mojo Performance Layer:** `mojo` (`1.3+` via `uv pip install mojo`), compiled to `tribikos_kernels.so` (with `mojo.importer` supported for dev reloads).
- **Frontend Workbench:** React 18+ + TypeScript + Vite + Tailwind CSS + Plotly.js (for 2D contour heatmaps & waterfalls) + interactive SVG spar-buoy schematic.

### B. Module A — Diurnal Solar & Wave-Tilt Optical Coupling
- 24-hour solar trajectory parameterized by latitude, day of year, peak Direct Normal Irradiance (DNI), and Diffuse Horizontal Irradiance (DHI, to simulate coastal marine-layer overcast conditions).
- Spar-buoy angular pitch dynamics $\theta(t)$ driven by Significant Wave Height $H_s$, Peak Period $T_p$, and spar heave/pitch damping factor via a damped harmonic transfer function—structured with a clean JSON interface so `rom_hydrodynamics.json` (exported from Google Colab `Capytaine` runs) can drop in directly.
- Non-imaging optical capture: accept DNI within acceptance half-angle $\theta_{\text{accept}}$ constrained by 2D/3D conservation of etendue for concentration ratio $C \in [1\text{x}, 15\text{x}]$, add a $1/C$ fraction of diffuse DHI, and apply optical window reflectance plus a configurable salt-spray transmittance loss factor.

### C. Module B — Carbon-Seeded Volumetric Boiler (Stage 1) & Scaling Guardrails
- Dynamic ODE thermal node tracking Stage 1 fluid temperature $T_1(t)$, brine salinity $S_1(t)$, thermal mass inertia, chamber insulation losses, and continuous brine blowdown (Recovery Ratio $R_w$).
- Implement `seawater_props` using **Sharqawy, Lienhard & Zubair (2010)** correlations for seawater density, specific heat, and **Boiling Point Elevation ($\text{BPE}$)** across $T \in [10^\circ\text{C}, 130^\circ\text{C}]$ and $S \in [0, 120\text{ g/kg}]$.
- Track retrograde mineral solubility boundaries in real time: flag **Alkaline Scale ($\text{CaCO}_3$)** risk above $80^\circ\text{C}$ and compute the concentration-dependent **Gypsum ($\text{CaSO}_4$)** precipitation threshold (~$100^\circ\text{C}-120^\circ\text{C}$ depending on concentration factor).

### D. Module C — $N$-Stage Opaque MED Cascade & Submerged Hull Condenser
- Couple $N \in [1, 12]$ variable-pressure distillation stages stepping down from $T_1$ to ambient ocean temperature $T_{\text{sea}}$.
- Deduct $\text{BPE}_i$ at every stage $i$ from the available inter-stage saturation temperature drop $\Delta T_{\text{eff}, i}$.
- Provide a **Condensation Regime Toggle** on the opaque titanium / copper-nickel stage walls: *Filmwise* vs. *Hydrophobic Dropwise* condensation (scaling overall heat-transfer coefficients $U$ across realistic marine heat-exchanger ranges, e.g., $1,800 - 6,000\text{ W/m}^2\text{K}$).
- Model the **Submerged Hull Condenser** rejecting Stage-$N$ latent heat into cool seawater via external fins with wave-velocity-assisted forced convection.
- Compute primary KPIs: Daily Freshwater Yield ($\text{L/day}$ and $\text{L/m}^2\text{/day}$), **Gain Output Ratio (GOR)**, Specific Thermal Energy ($\text{kWh}_{\text{th}}/\text{m}^3$), Peak $T_1$, Required Wall Area per stage, and Scaling Margin.

---

## 6. Hybrid Python + Mojo 1.3+ Performance Architecture

### A. Mojo Skill Bootstrap (Before Writing Any `.mojo` Code)
- Install Modular's official agent skills (`npx skills add modular/skills` or vendor `https://github.com/modular/skills` locally) and consult `/mojo-syntax` and `/mojo-python-interop`.
- Enforce post-1.0 Mojo syntax: unified `def` functions with static type annotations (do NOT use deprecated pre-1.0 `fn`), unified `Pointer`, `^` ownership transfer, `SIMD[DType.float64, 4]` for 256-bit AVX2 lanes, and `RegisterPassable` state structs.

### B. Bulk Zero-Copy FFI Boundary
- Build `src/mojo/tribikos_kernels.mojo` exposed via `std.python.bindings.PythonModuleBuilder` and `@export def PyInit_tribikos_kernels()`.
- **FFI Rule:** Do not invoke Mojo per-timestep inside a Python loop. Pass full diurnal input arrays or sweep grids across the boundary once per request, borrowing NumPy buffers via `std.python.numpy.from_numpy_array`, and execute the entire integration/cascade loop in native Mojo registers:
  1. `solve_diurnal_med_mojo(...)`: Native RK4/RK45 diurnal integrator + $N$-stage MED cascade + inline Sharqawy correlations.
  2. `sweep_tradespace_2d_mojo(...)`: AVX2-vectorized and physical-core parallelized (via a 2-worker POSIX `pthread` pool capped to physical cores, since Mojo 1.3.0 moved stdlib `parallelize` to `max`) 2D grid solver evaluating 180–400 full diurnal operating points (e.g., Stage Count $N \in [1..12]$ × Concentration Ratio $C \in [1..15]$) in a single call for live UI contour rendering.
  3. `integrate_wave_optics_mojo(...)`: SIMD ray-bundle angular acceptance integrator across a pitching faceted concentrator dome.

---

## 7. Non-Negotiable Verification, Validation (V&V) & Parity Suite (`pytest`)

All milestone merges from M2 onward require passing `pytest` suites (M2 enforces Python V&V in `tests/test_physics_vv.py`; M2.5 onward adds Python ↔ Mojo parity in `tests/test_mojo_parity.py`) covering:
1. **Mass & Salt Conservation:** $\dot{m}_{\text{feed}} = \dot{m}_{\text{distillate}} + \dot{m}_{\text{brine}}$ and $\dot{m}_{\text{feed}} s_{\text{feed}} - \dot{m}_{\text{brine},N} s_N = \frac{d(M_1 s_1)}{dt}$ (reducing to $\dot{m}_{\text{feed}} s_{\text{feed}} = \dot{m}_{\text{brine}} s_{\text{brine}}$ at steady state and across quasi-steady stages $2 \dots N$) within relative tolerance $10^{-6}$ both per active stage evaluation and integrated over 24 hours.
2. **First-Law Energy Balance:** Over a 24-hour integration window, integrated absorbed solar energy plus incoming feed seawater enthalpy ($\int_0^T [\dot{Q}_{\text{solar}} + \dot{m}_{\text{feed}} h_{\text{feed}}]\,dt$) equals integrated sensible brine enthalpy outflow + liquid distillate enthalpy outflow + receiver thermal losses + submerged hull heat rejection + stored Stage-1 internal enthalpy change $\Delta H_1$ within $10^{-5}$ (and instantaneously, $\dot{Q}_{\text{solar}} + \dot{m}_{\text{feed}} h_{\text{feed}}$ equals the instantaneous outflow and thermal loss rates plus $dH_1/dt$).
3. **Latent-Heat Ceiling Sanity Check:** For $N = 1$ stage under steady $1,000\text{ W/m}^2$ input, distillate rate stays strictly below the theoretical single-stage thermodynamic limit ($\approx 1.59\text{ kg/hr/m}^2$ from $25^\circ\text{C}$ feed).
4. **Second-Law Monotonicity & BPE Choking:** Confirm strict temperature ordering $T_1 > T_2 > \dots > T_N > T_{\text{sea}}$ during active distillation steps (dormant initial/night states allow $T_1 \ge T_{\text{sea}}$ with zero vapor flow), and verify that over-stacking stages (e.g., $N = 12$) under low concentration / low $T_1$ causes cumulative $\sum \text{BPE}_i$ to consume available $\Delta T$ and stall marginal gain.
5. **Python ↔ Mojo Scientific Parity:** Assert `tribikos_kernels.so` agrees with the Python/SciPy reference oracle within relative tolerance $10^{-5}$ across preset test cases, recording wall-clock speedup on the Kaby Lake CPU.

---

## 8. Interactive Parametric Workbench Specification ("Explorable Explanation")

Build a clean, dark-mode, single-viewport engineering workbench titled **Tribikos**:
- **Top Header Bar:** **Tribikos** wordmark, **Live Engine Switcher (`Mojo AVX2 (.so)` | `Python SciPy`)** displaying measured backend `solve_time_ms`, scenario preset pills (*San Diego Clear Summer*, *Coastal Marine Layer*, *Rough Swell $H_s = 3\text{ m}$*, *Over-Focused Tilt Miss*), and KPI strip (Daily Liters, $\text{L/m}^2\text{/day}$, GOR, Scaling Status).
- **Left Control Rail (Bounded Engineering Inputs):** Grouped sliders with physical units and hover explanations for Aperture Area ($\text{m}^2$), Concentration Ratio ($1\text{x}-15\text{x}$), MED Stage Count ($1-12$), Wall Condensation Mode (*Dropwise* vs. *Filmwise*), Wave Height $H_s$ & Spar Pitch Damping, Recovery Ratio, Spray Fouling Factor, and Sea Temperature.
- **Center Interactive Buoy Schematic:** Live SVG cross-section showing waterline, dynamic wave pitch angle vs. optical acceptance cone, color-mapped stage temperatures ($T_1 \dots T_N$), submerged cooling fins, and unmistakable badge warnings when gypsum scaling thresholds are crossed or wave pitch spills the focal beam.
- **Right Telemetry Deck (3 Tabs):**
  - *Tab 1 — 24-Hr Diurnal Dynamics:* DNI/DHI solar curve, $T_1(t)$ trajectory against scaling thresholds, and hourly distillate flow.
  - *Tab 2 — Stage Cascade Waterfall:* Per-stage saturation temp $T_i$, parasitic $\text{BPE}_i$ penalty, and stage-by-stage water output.
  - *Tab 3 — Exergy Losses & Live 2D Trade-Space Explorer:* Energy loss breakdown plus a live **2D Contour Heatmap** (powered by `sweep_tradespace_2d_mojo`) plotting Daily Yield across Stage Count $N$ vs. Concentration $C$ with the gypsum-scaling boundary curve overlaid.

---

## 9. Sequential Milestone Execution Schedule

- **Milestone 0 (Hardware Probe, Namespace Check & Public Repo Init on `main`):** Inspect Kaby Lake CPU/RAM/glibc, run live `pip index versions tribikos` (or PyPI JSON fallback) and `gh search repos tribikos` checks, verify `gh auth`, and create the public `tribikos` repo with `Apache-2.0` `LICENSE`, `NOTICE` (`Varun Pramanik`), `.gitignore`, `BRIEF.md`, and an initial `README.md` ending at the very bottom with the footnote `In honor of Mary the Jewess`.
- **Milestone 1 (Architecture & Equations Plan — PAUSE FOR USER APPROVAL):** Open `milestone/m1-architecture` Draft PR. Have subagents verify `uv` + `mojo` installation and Modular skills bootstrap. Publish an Antigravity Plan Artifact containing directory layout (enforcing `tribikos` naming with no `trib` CLI alias), exact governing equations with SI units, hardware & namespace probe results, and a Mermaid architecture/subagent flow diagram. Wait for Varun's approval before merging PR #1.
- **Milestone 2 (Python Reference Physics & V&V Oracle — Auto-Save PR):** Branch `milestone/m2-python-oracle`. Delegate Sharqawy correlations, MED solver, and V&V `pytest` suite to subagents; run fresh-context Physics Critic review; verify all conservation invariants; post verification artifact & squash-merge PR #2.
- **Milestone 2.5 (Mojo 1.3+ AVX2 Kernel & Parity Gate — Auto-Save PR):** Branch `milestone/m2.5-mojo-simd`. Build `tribikos_kernels.so` (via `make build-mojo` using `--target-cpu skylake`, as Mojo 1.3.0 rejects `native`), run parity & Kaby Lake benchmark tests against the Python oracle, run FFI Critic review, emit benchmark artifact, and squash-merge PR #3.
- **Milestone 3 (FastAPI + React Parametric Workbench — Auto-Save PR + Visual Demo):** Branch `milestone/m3-workbench-ui`. Build API + React UI (keeping builds serialized for RAM/thermals), run UX Critic review, verify zero console/API errors, capture browser screenshot artifacts across two presets (showing Python vs. Mojo solve times and the 2D heatmap), and squash-merge PR #4.
- **Milestone 4 (Google Colab Level-2 Hydrodynamics & Final Docs — Auto-Save PR):** Branch `milestone/m4-colab-rom`. Create a self-contained `notebooks/colab_level2_surrogate.ipynb` ready for Google Colab that runs a 5,000-point Sobol global sensitivity analysis and `Capytaine` 3D linear wave RAO precomputation exporting `rom_hydrodynamics.json`, validate schema compatibility locally, write comprehensive `README.md` quickstart/architecture docs while keeping `*In honor of Mary the Jewess*` as the final footnote line at the very bottom of `README.md`, and squash-merge PR #5.
