# Tribikos System Architecture & Mojo 1.3+ FFI Contract

This document is the in-repo architectural blueprint for **Tribikos** (*Solar-Concentrating MED Buoy Simulation & Parametric Workbench*, authored by **Varun Pramanik**, Apache-2.0). It locks the repository layout, Kaby Lake hardware guardrails, SI-unit physics module boundaries against [PHYSICS_SPEC.md](../PHYSICS_SPEC.md), the empirically verified **Mojo 1.3.0** pure-SI zero-copy NumPy FFI contract (`FFI_ABI_VERSION = 1`), the milestone V&V and subagent audit schedule, and the 4-zone Interactive Parametric Workbench UI specification.

---

## 1. Repository Layout, Milestone Ownership & Subagent Audit Protocol

```text
Tribikos/
├── AGENTS.md                     # Agent/subagent operational guide & verified toolchain rules
├── BRIEF.md                      # Mission, orchestration protocol, project overview
├── PHYSICS_SPEC.md               # Ground-truth SI equations & numerical test vectors
├── TODOS.md                      # Living milestone backlog, tech debt & deferred decisions
├── LICENSE / NOTICE / README.md  # Apache-2.0 licensing, attribution, closing footnote
├── Makefile                      # Serialized Kaby Lake build/lint/test orchestration
├── pyproject.toml / uv.lock      # uv-managed Python 3.11+ & Mojo 1.3+ package config
├── docs/
│   ├── ARCHITECTURE.md           # This architectural specification (M1)
│   └── benchmarks/               # Hardware benchmark & parity reports (M2.5+)
│       └── m2_5_mojo_avx2_benchmarks.md
├── src/
│   ├── tribikos/
│   │   ├── __init__.py           # Package version, authorship, PHYSICAL_CORES_DEFAULT=2
│   │   ├── cli.py                # `tribikos` CLI entry point (strictly no `trib` alias)
│   │   ├── schemas.py            # Base-SI constants, Psat Horner coeffs & FFI ABI indices
│   │   ├── kernels.py            # Typed Python loader & base-SI FFI bridge to Mojo .so (M2.5)
│   │   ├── physics/              # Python/SciPy/IAPWS-IF97 reference oracle (M2)
│   │   └── api/                  # FastAPI telemetry, presets & sweep routes (M3)
│   └── mojo/
│       └── tribikos_kernels.mojo # Mojo 1.3+ AVX2 SIMD shared-lib kernels (M2.5)
├── tests/
│   ├── test_scaffold.py          # M1 toolchain, naming, license, ABI & Psat checks
│   ├── test_physics_vv.py        # M2 conservation, scaling & vector V&V suite
│   └── test_mojo_parity.py       # M2.5 Python ↔ Mojo <= 1e-5 parity & thread determinism
├── web/                          # React 18 + TS + Vite + Tailwind + Plotly workbench (M3)
└── notebooks/
    └── colab_level2_surrogate.ipynb  # Colab 5,000-pt Sobol GSA & Capytaine 3D RAO (M4)
```

### Namespace Hygiene Guardrail
- Python distribution, import package, and `[project.scripts]` CLI command are strictly named **`tribikos`**.
- Compiled native extension is **`src/tribikos/tribikos_kernels.so`** (exporting `PyInit_tribikos_kernels`).
- No shortened `trib` CLI alias is ever registered.

### Milestone V&V Schedule & Multi-Agent File-Ownership Protocol
- **V&V Test Delivery Schedule:**
  - **Milestone 1 (`milestone/m1-architecture`):** `tests/test_scaffold.py` (toolchain, `LICENSE`/`NOTICE` copyright, `tribikos`-only script check, `FFI_ABI_VERSION` index contiguity, `LN_PSAT_HORNER_COEFFS` vs `iapws` `< 1e-6` pressure accuracy).
  - **Milestone 2 (`milestone/m2-python-oracle`):** `tests/test_physics_vv.py` (Sharqawy `TV-SW-1A..1E`, crossover & ordering, `TV-OPT-2A..2E`, `TV-LIM-3A`, `TV-LIM-3B`, `TV-LIM-3D`, and `TV-PAR-3C` 24-hr conservation + step-halving convergence).
  - **Milestone 2.5 (`milestone/m2.5-mojo-simd`):** `tests/test_mojo_parity.py` (Python ↔ Mojo `rtol < 1e-5`, `num_workers=1` vs `num_workers=2` determinism on odd/prime `3 × 5` and full `12 × 15` grids, invalid-buffer guardrails, and AVX2 wall-clock speedup).
- **Subagent File-Ownership & Serialization Rule:** Never assign overlapping write paths to concurrent subagents. Helium lint/format/typecheck runs are strictly read-only (`ruff check`, `mypy`) or scheduled sequentially *after* Neon completes and hands off file ownership.
- **Mandatory Fresh-Context Critic Scope per Milestone:**
  - **M1, M2, M2.5:** Independent *Physics & Mojo FFI Critic* auditing `git diff main...HEAD`, conservation bounds, unit consistency, and FFI buffer lifetimes.
  - **M3:** Independent *Workbench UX & Resilience Critic* auditing React state responsiveness, NaN/divergence resilience, SI→display unit labels, and FastAPI concurrency limits.
  - **M4:** Both *Physics & Mojo FFI Critic* (Colab Capytaine ROM schema & physics fidelity) and *Workbench UX & Resilience Critic* (end-to-end documentation & workbench validation).

---

## 2. Target Hardware & Thermal/Memory Guardrails

Confirmed on the development host (2017 Intel MacBook Pro running Kubuntu Linux):

| Hardware Parameter | Measured Value | Architectural Enforcement |
| :--- | :--- | :--- |
| CPU Microarchitecture | `Intel(R) Core(TM) i5-7360U @ 2.30GHz` (Kaby Lake) | `x86-64-v3`: **256-bit `AVX2` + `FMA`**, **NO `AVX-512`** |
| Physical Cores / Threads | `P = 2` physical cores / `4` hardware threads | Cap parallel sweep workers to `PHYSICAL_CORES = 2` (`tribikos.PHYSICAL_CORES_DEFAULT`) |
| SIMD Lane Width (`Float64`) | `simd_width_of[DType.float64]() == 4` | Vectorize inner loops over `SIMD[DType.float64, 4]` (`ymm` registers only; `0` `zmm`) |
| RAM / Swap | `7.6 GiB` RAM (~`2.2 GiB` available) + `15 GiB` swap | `.NOTPARALLEL:` in `Makefile`; serialize `uv sync`, `mojo build`, `pytest`, and Vite builds |
| Frontend Build Heap | Node.js v24 | `NODE_OPTIONS="--max-old-space-size=2048"` exported by `Makefile` |
| API Compute Concurrency | FastAPI local server | Process-wide `threading.Semaphore(1)` around multi-threaded Mojo sweeps (max `2` active threads host-wide) |

---

## 3. Physics-to-Module Mapping (`PHYSICS_SPEC.md`)

All public solver interfaces, state vectors, and Python ↔ Mojo FFI buffers operate strictly in **base SI units** (`K`, `Pa`, `kg`, `J`, `kg/s`, `kg_salt/kg_sw`). Conversions to `°C`, `g/kg`, or display liters (`L`, `L/(m^2·day)` via `RHO_DISTILLATE_REF_KG_M3 = 998.2336 kg/m^3`) occur exclusively inside empirical correlation internals or at the API/UI display boundary.

| Sub-Model (`PHYSICS_SPEC.md`) | Python Oracle (`src/tribikos/physics/`, M2) | Mojo Kernel (`src/mojo/tribikos_kernels.mojo`, M2.5) | Verification Gate (`pytest`) |
| :--- | :--- | :--- | :--- |
| §2 Seawater Properties (Sharqawy 2010: $\text{BPE}$, $c_{p,\text{sw}}$, exact integral $h_{\text{sw}}$, $\rho_{\text{sw}}$, Eq. 54 $h_{fg,w}$) | `seawater.py` (`iapws` SI-adapted cross-checks + shared 8-term `LN_PSAT_HORNER_COEFFS` on `[275.15, 410.15] K`) | Inline `@inline(.always)` `Float64` / `SIMD[.float64, 4]` functions sharing exact `LN_PSAT_HORNER_COEFFS` | `TV-SW-1A`–`1E` (`rtol=1e-5`); `iapws` $h_{fg,w}$ `< 1.5e-4`; $P_{\text{sat}}$ `< 1e-6` |
| §3 Retrograde Scaling ($\text{CaCO}_3$ @ $80^\circ\text{C}$, Standiford–Badger $\text{CaSO}_4$ hemihydrate & gypsum) | `scaling.py` (dual-surface Stage-1 volumetric vs metallic stages 2..N) | Inline scalar margin evaluator per stage | `TV-SW-1A`–`1E`, exact crossover $CF_{\text{cross}} = \exp(5-2\sqrt{5})$ (`< 1e-10 K`) & ordering |
| §4.1 Module A — Solar Geometry, Wave-Pitch RAO & 2D Meridional Etendue Optics | `optics.py` (analytical `erf`, 256-pt wave-phase homogenization evaluated once per $C$ in `diurnal_tracking`, `fixed_zenith`, drop-in `rom_hydrodynamics.json`) | `integrate_wave_optics_mojo` ($M = 256$ clipped midpoint quadrature on `[z_lo, z_hi]` across 4-wide AVX2 lanes) | `TV-OPT-2A`–`2E` (`atol=1e-4`; verified `<= 8.02e-6`) |
| §4.2 Module B — Conservative Extensive Boiler ODE (`[M_salt_1, H_1]`) | `boiler.py` (`scipy.integrate.solve_ivp`, `RK45`, `rtol=1e-7, atol=1e-9`, $A_{\text{abs}}=A_{\text{ap}}/C$ window loss, total-recovery feed law) | Native RK4/RK45 diurnal loop inside `solve_diurnal_med_mojo` | `TV-LIM-3A`, 24-hr mass/salt `< 1e-6`, First-Law energy `< 1e-5`, $\Delta t$ halving `< 1e-4` |
| §4.3 Module C — $N$-Stage Opaque MED Cascade & Submerged Hull Condenser | `cascade.py` (filmwise `2200` / dropwise `5200 W/(m^2·K)`, wave-assisted hull condenser, explicit status codes `0 / 1 / -1`) | Register-resident cascade solver inside `solve_diurnal_med_mojo` & `sweep_tradespace_2d_mojo` | `TV-LIM-3B` ($N=3, 9, 12$ + sub-threshold shutdown), `TV-PAR-3C` (`< 1e-5`) |

---

## 4. Empirically Verified Mojo 1.3.0 Toolchain & Pure-SI Zero-Copy FFI Contract

Verified locally against **`Mojo 1.3.0 (421b1046)`**, **`Python 3.14.4`**, and **`NumPy 2.6.0`** via a compiled shared-library smoke test (`--emit shared-lib --target-cpu skylake`) and `objdump -d` disassembly audit:

### 4.1 Verified Mojo 1.3.0 Language, Compiler & Parallelism Findings
- **Functions & Closures:** Unified `def` only (`fn` is removed / hard parse error). New variables require `var`. Immutable borrows default to `imm` (`read` is removed). Closures use capture lists without `unified` or `@parameter`, e.g. `def body[width: Int](i: Int) {imm x_ptr, imm y_ptr}:`.
- **Structs & Traits:** `@fieldwise_init` with `TrivialRegisterPassable`, `RegisterPassable`, `Copyable`, `Movable`.
- **Stdlib Imports (`std.` prefix mandatory):** `std.algorithm.vectorize`, `std.math.{erf, exp, log, sin, cos, sqrt, asin, atan}`, `std.sys.{num_physical_cores, simd_width_of}`, `std.os.abort`, `std.ffi.external_call`, `std.python.{Python, PythonObject}`, `std.python.bindings.PythonModuleBuilder`, `std.python.numpy.from_numpy_array`.
- **Pointer Model:** `UnsafePointer` is removed from `std.memory`. Use prelude `Pointer` / `MutPointer` / `ImmPointer` and `Span[Float64, origin]` (`.unsafe_ptr()`, `.unsafe_load[width=4](off)`, `.unsafe_store[width=4](off, v)`).
- **Compiler Target Flag:** `mojo build --target-cpu native` fails on Mojo 1.3.0 (`unknown target CPU 'native'`). Both `--target-cpu skylake` and omitting `--target-cpu` (host default) compile cleanly and emit **256-bit AVX2 `ymm` instructions with `0` `zmm` (AVX-512) instructions**. `Makefile` pins `--target-cpu skylake` for deterministic Kaby Lake codegen.
- **Architectural Exception — 2-Worker POSIX `pthread` Dispatcher & FastAPI Concurrency Budget:**
  - In Mojo 1.0–1.3, `parallelize` moved out of standalone `mojo`'s `std.algorithm` into the separate `max` accelerator package (`max.algorithm`).
  - Rather than adding the multi-gigabyte `max` GPU/AI package to a `7.6 GiB` CPU-only Kaby Lake laptop, Milestone 2.5 pairs `std.algorithm.vectorize[4]` (AVX2) with a compact 2-worker POSIX `pthread_create` / `pthread_join` dispatcher via `std.ffi.external_call`, capped at `PHYSICAL_CORES = 2`, operating on disjoint contiguous grid cell ranges of `out_grid_f64`.
  - **Mandatory M2.5 Concurrency Verification:** `tests/test_mojo_parity.py` MUST assert bit-consistent / `atol=1e-12` numerical equality between `num_workers=1` and `num_workers=2` on odd/prime grids (e.g., `3 × 5`) and the full `12 × 15` tradespace grid, verifying zero data races or tail-cell corruption.
  - **FastAPI Server Concurrency Cap (M3):** The FastAPI sweep endpoint wraps `sweep_tradespace_2d_mojo` in a process-wide `threading.Semaphore(1)` so concurrent browser slider bursts queue cleanly and never oversubscribe more than `2` active physical-core worker threads on Kaby Lake.

### 4.2 Extension Module Export & Mandatory Buffer Preconditions
- `PyInit_tribikos_kernels` is the sole `@export` symbol (`abi(.c)`, no `raises`; catch errors and `abort(...)`).
- `PythonModuleBuilder.def_function[fn]("name")` enforces a **maximum arity of 6 `PythonObject` arguments**.
- `from_numpy_array[DType.float64](arr)` returns an origin-tracked zero-copy `Span[Float64, origin]` (`arr.ctypes.data` unchanged) and validates `float64` dtype, C-contiguity, and `ndim == 1`.
  - For mutable output arrays passed to `def_function` (`imm PythonObject`), bind `var out_mut = out_arr` locally before calling `from_numpy_array[DType.float64](out_mut)` and pin `_ = in_arr; _ = out_mut` past raw pointer access and after all `pthread_join` calls complete.
- **Mandatory Caller & Kernel Buffer Preconditions (ALL Validated Before Any Output Write):**
  1. **Dtype & Endianness:** Native little-endian IEEE-754 `np.dtype('<f8')` (`float64`), C-contiguous, `ndim == 1`.
  2. **Writability & Full Byte-Range Non-Aliasing:** Output buffers MUST be writable (`out.flags.writeable == True`) and have strictly non-overlapping byte ranges against every input buffer: `out_ptr + out_bytes <= in_ptr or in_ptr + in_bytes <= out_ptr` (Milestone 2.5 MUST include an overlapping-slice rejection test passing `a[:-1]` vs `a[1:]` on a 1,442-float array).
  3. **Finiteness & Strict Monotonicity of Time Grid:** Every element of `params_f64`, `forcing_f64` / forcing arrays, `stages_f64`, `conc_f64`, and `off_axis_rad` MUST satisfy `isfinite(x)`; `time_s` MUST be strictly increasing (`time_s[k + 1] > time_s[k]` for all `0 <= k < K - 1`).
  4. **Exact Length & Scalar Entry Guards (Checked Before Any Output Write):**
     - `solve_diurnal_med_mojo`: `len(params_f64) == 20`; all 4 forcing arrays share equal length `K >= 2`; `len(out_telemetry_f64) == telemetry_buffer_len(K) == 8 * K + 86` (`8 * K + 14 + 72`).
     - `sweep_tradespace_2d_mojo`: `len(params_f64) == 20`; `len(forcing_f64) % 4 == 0` and `len(forcing_f64) >= 8` (yielding `K = len(forcing_f64) // 4 >= 2`); `len(stages_f64) >= 1`; `len(conc_f64) >= 1`; `len(out_grid_f64) == 5 * len(stages_f64) * len(conc_f64)`.
     - `integrate_wave_optics_mojo`: `len(out_eta_f64) == len(off_axis_rad)`; `conc_ratio` in `[1.0, 15.0]`; `sigma_beam_rad` in `[0.005, 0.25]`.
  5. **Integer-Encoded Parameter Validation:** Every `N_stages` entry (in `params_f64[ParamIdx.N_STAGES]` and `stages_f64[:]`) MUST satisfy `|N - round(N)| < 1e-9` and `1 <= round(N) <= 12`; `params_f64[ParamIdx.OPTICAL_TRACKING_MODE]` MUST satisfy `|m - round(m)| < 1e-9` and `round(m) in {0, 1}`, raising a Python `ValueError` otherwise.
  6. **Lifetime Pinning & Partial Worker Failure Cleanup:** All owning `PythonObject` NumPy handles stay alive in Mojo stack scope until `pthread_join` completes on every worker thread. If `pthread_create` fails for any worker, the dispatcher MUST call `pthread_join` on all already-started workers before raising back to Python so no detached thread ever reads freed NumPy memory.

```mojo
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.python.numpy import from_numpy_array

@export
def PyInit_tribikos_kernels() abi(.c) -> PythonObject:
    try:
        var m = PythonModuleBuilder("tribikos_kernels")
        m.def_function[solve_diurnal_med_mojo]("solve_diurnal_med_mojo")
        m.def_function[sweep_tradespace_2d_mojo]("sweep_tradespace_2d_mojo")
        m.def_function[integrate_wave_optics_mojo]("integrate_wave_optics_mojo")
        return m.finalize()
    except e:
        abort(String("failed to initialize tribikos_kernels: ", e))
```

### 4.3 Pure-SI Bulk FFI Signatures & Zero-Ellipsis Index Tables (`FFI_ABI_VERSION = 1`)

All index constants below are frozen in `src/tribikos/schemas.py` (`IntEnum`s) and mirrored verbatim in `src/mojo/tribikos_kernels.mojo`. **No non-SI units (`L`, `L/m^2/day`, `°C`, `g/kg`) cross the FFI boundary.**

#### A. Packed Parameter Vector `params_f64` (`ParamIdx`, Length `20`)

| Index | `ParamIdx` Name | SI Unit | Valid Domain / Notes |
| :---: | :--- | :--- | :--- |
| `0` | `APERTURE_AREA_M2` | $\text{m}^2$ | $[0.25, 25.0]$ |
| `1` | `CONCENTRATION_RATIO` | dimensionless | $[1.0, 15.0]$ |
| `2` | `N_STAGES` | integer-valued `float64` | $N \in \{1..12\}$, $|N - \operatorname{round}(N)| < 10^{-9}$ |
| `3` | `U_WALL_W_M2_K` | $\text{W/(m}^2\cdot\text{K)}$ | $[500.0, 10000.0]$ (`2200` filmwise / `5200` dropwise) |
| `4` | `A_WALL_M2` | $\text{m}^2$ | $[0.005, 20.0]$ per stage (default compact spar: `0.020`) |
| `5` | `U_HULL_W_M2_K` | $\text{W/(m}^2\cdot\text{K)}$ | $[500.0, 12000.0]$ (wave-assisted effective $U_{\text{hull}}$) |
| `6` | `A_HULL_M2` | $\text{m}^2$ | $[0.010, 40.0]$ (default compact spar: `0.050`) |
| `7` | `T_SEA_K` | $\text{K}$ | $[278.15, 313.15]$ |
| `8` | `S_SEA_KG_KG` | $\text{kg}_{\text{salt}}/\text{kg}_{\text{sw}}$ | $[0.0, 0.060]$ (default `0.035`) |
| `9` | `T_AMB_K` | $\text{K}$ | $[273.15, 323.15]$ |
| `10` | `RECOVERY_RATIO` | dimensionless | $[0.10, 0.65]$ |
| `11` | `HOLDUP_MASS_1_KG` | $\text{kg}$ | $[1.0, 500.0]$ |
| `12` | `U_WIN_W_M2_K` | $\text{W/(m}^2\cdot\text{K)}$ | $[0.0, 50.0]$ (default `6.0`; `0.0` in `TV-LIM-3A`) |
| `13` | `UA_SHELL_W_K` | $\text{W/K}$ | $[0.0, 50.0]$ (default `0.80`; `0.0` in `TV-LIM-3A`) |
| `14` | `TAU_CLEAN` | dimensionless | $(0.0, 1.0]$ (default `0.92`) |
| `15` | `TAU_SPRAY` | dimensionless | $[0.50, 1.0]$ |
| `16` | `ALPHA_VOL` | dimensionless | $(0.0, 1.0]$ (default `0.96`) |
| `17` | `SIGMA_BEAM_RAD` | $\text{rad}$ | $[0.005, 0.25]$ (default `0.020`; floor reflects solar disk half-angle $\approx 0.00465\text{ rad}$) |
| `18` | `THETA_MAX_RAD` | $\text{rad}$ | $[0.0, 0.785]$ (constant wave-pitch amplitude $\Theta_{\max}$ across stationary 24-hr sea-state window) |
| `19` | `OPTICAL_TRACKING_MODE` | integer-valued `float64` | `0` = `DIURNAL_TRACKING`, `1` = `FIXED_ZENITH` (`|m - round(m)| < 1e-9`) |

#### B. Kernel Entry Points (Each $\le 6$ `PythonObject` Arguments)

1. **`solve_diurnal_med_mojo(params_f64, time_s, dni_w_m2, dhi_w_m2, solar_zenith_rad, out_telemetry_f64) -> PythonObject`** *(6 args)*
   - Forcing inputs (`length K >= 2`, base SI): `time_s` (`s`), `dni_w_m2` (`W/m^2`), `dhi_w_m2` (`W/m^2`), `solar_zenith_rad` (`rad`, used for both $\cos\theta_{\text{inc}} = \max(0, \cos\theta_z)$ and `fixed_zenith` pointing bias $\theta_{\text{bias}}$; wave-cycle homogenization uses `params_f64[18] = THETA_MAX_RAD`).
   - Output `out_telemetry_f64` (flat length `telemetry_buffer_len(K) == 8 * K + 86 = 8 * K + 14 + 72`):
     - **Time-Series Channels** `out_telemetry_f64[ch * K : (ch + 1) * K]` for `ch` in `TelemetryChannelIdx` (`0..7`), reporting instantaneous pointwise values at the sampled output grid `time_s[k]` (with latched `-1.0` in `STEP_STATUS_CODE` once an interval faults):
       - `0: T_K_1` (`K`), `1: S_1_KG_KG` (`kg/kg`), `2: M_DOT_DISTILLATE_TOTAL_KG_S` (`kg/s`), `3: Q_SOLAR_W` (`W`), `4: Q_LOSS_1_W` (`W`), `5: Q_HULL_W` (`W`), `6: MIN_SCALING_MARGIN_K` (`K`), `7: STEP_STATUS_CODE` (`-1 / 0 / 1`).
     - **Scalar Summary, Exergy & Residual Vector** `out_telemetry_f64[8 * K + s]` for `s` in `SummaryIdx` (`0..13`, length `14`):
       - `0: M_DISTILLATE_TOTAL_KG` (`kg`), `1: GOR`, `2: T_K_1_PEAK` (`K`), `3: S_MAX_KG_KG` (`kg/kg`), `4: MIN_SCALING_MARGIN_K` (`K`), `5: Q_SOLAR_TOTAL_J` (`J`), `6: Q_HULL_TOTAL_J` (`J`), `7: Q_LOSS_1_TOTAL_J` (`J`), `8: EXERGY_THERMAL_IN_TOTAL_J` (`J`), `9: RESIDUAL_WATER_MASS`, `10: RESIDUAL_SALT_MASS`, `11: RESIDUAL_ENERGY`, `12: SOLVER_STATUS_CODE`, `13: FFI_ABI_VERSION_ECHO` (`1.0`).
       - **Accepted-Trajectory Extrema Contract:** `T_K_1_PEAK`, `S_MAX_KG_KG`, `MIN_SCALING_MARGIN_K`, and `STAGE_MIN_SCALING_MARGIN_K` MUST be tracked across the continuous accepted ODE trajectory (all sampled grid points, accepted internal substeps, and dense/Hermite interior evaluation points including refined local extrema, strictly excluding rejected RK trial stages) so mid-interval peaks and scaling excursions are never masked by coarse output grids.
     - **Per-Stage Snapshot & Yield Block** `out_telemetry_f64[8 * K + 14 + field * 12 + stage_idx]` for `field` in `StageProfileFieldIdx` (`0..5`) and `stage_idx` in `0..11` (`MAX_STAGES = 12`, flat length `72`):
       - `0: STAGE_T_K_PEAK` (`K`), `1: STAGE_T_V_PEAK` (`K`), `2: STAGE_BPE_PEAK_K` (`K`), `3: STAGE_SALINITY_PEAK_KG_KG` (`kg/kg`), `4: STAGE_MIN_SCALING_MARGIN_K` (`K`), `5: STAGE_M_DISTILLATE_KG` (`kg`).
       - **Deterministic Snapshot Rule ($k_{\text{peak}}$):** $k_{\text{peak}} = \arg\max_{0 \le k < K} \dot{m}_{d,\text{total}}(t_k)$ (smallest index on ties; if $\max_k \dot{m}_{d,\text{total}}(t_k) == 0$, use $\arg\max_k T_{K,1}(t_k)$ with $T_{K,2\dots N} = T_{K,\text{sea}}, s_{2\dots N} = s_{\text{sea}}$). `STAGE_T_K_PEAK`, `STAGE_T_V_PEAK`, `STAGE_BPE_PEAK_K`, and `STAGE_SALINITY_PEAK_KG_KG` reflect the sampled snapshot at $t_{k_{\text{peak}}}$; `STAGE_MIN_SCALING_MARGIN_K` tracks $\min \Delta T_{\text{margin},i}$ over the continuous accepted trajectory (all accepted steps for Stage 1; active accepted steps for Stages $2 \dots N$; evaluated at $t_{k_{\text{peak}}}$ for Stages $2 \dots N$ if never active). Unused stage slots `stage_idx in [N, 11]` MUST be strictly zero-padded (`0.0`).
   - **Whole-Run Status Aggregation Precedence:** Accepted-trajectory and sampled status codes reduce to `SummaryIdx.SOLVER_STATUS_CODE` and the returned Python `int` as: **`-1`** (`INFEASIBLE_OR_NONCONVERGED`) if *any* accepted trajectory point or sampled step faults (`-1`); else **`0`** (`OK`) if *at least one* accepted trajectory point is active (`0`) or `M_DISTILLATE_TOTAL_KG > 0.0`; else **`1`** (`DORMANT_OR_BPE_CHOKED`) if the entire accepted trajectory remains dormant/choked (`1`) with zero yield.

2. **`sweep_tradespace_2d_mojo(params_f64, stages_f64, conc_f64, forcing_f64, out_grid_f64, num_workers) -> PythonObject`** *(6 args)*
   - Evaluates all `n_stages * n_conc` operating points (180–400 full diurnal runs) in one FFI call across `clamp(num_workers, 1, num_physical_cores())` POSIX worker threads.
   - Each sweep cell `(i, j)` (`0 <= i < n_stages`, `0 <= j < n_conc`) copies `params_f64` with `params[ParamIdx.N_STAGES] = stages_f64[i]` and `params[ParamIdx.CONCENTRATION_RATIO] = conc_f64[j]`, runs the diurnal solver, applies the same whole-run status precedence to `CELL_STATUS_CODE`, and writes each metric plane at flat C-order offset `((plane * n_stages) + i) * n_conc + j`.
   - `forcing_f64`: flat concatenated forcing buffer `[time_s | dni_w_m2 | dhi_w_m2 | solar_zenith_rad]` of length `4 * K` (`len(forcing_f64) % 4 == 0`, `len(forcing_f64) >= 8`).
   - `out_grid_f64`: flat buffer of length `5 * n_stages * n_conc`, reshaped by Python after return to `(5, n_stages, n_conc)` along `SweepPlaneIdx`:
     - `0: M_DISTILLATE_KG` (`kg`), `1: GOR`, `2: T_K_1_PEAK` (`K`), `3: MIN_SCALING_MARGIN_K` (`K`), `4: CELL_STATUS_CODE` (`-1 / 0 / 1`).
   - Returns Python `int` count of evaluated grid cells (`n_stages * n_conc`).

3. **`integrate_wave_optics_mojo(off_axis_rad, conc_ratio, sigma_beam_rad, out_eta_f64) -> PythonObject`** *(4 args)*
   - `off_axis_rad`: length-$K$ instantaneous off-axis error array $|\theta_{\text{err}}|$ (`rad`).
   - `conc_ratio`: Python `float` concentration ratio $C \in [1.0, 15.0]$.
   - `sigma_beam_rad`: Python `float` Gaussian dispersion $\sigma_{\text{beam}}$ (`rad`, default `0.020`).
   - `out_eta_f64`: length-$K$ output buffer populated in-place via $M = 256$ clipped uniform midpoint rays vectorized over `SIMD[DType.float64, 4]`.
   - Returns Python `int` length $K$.

---

## 5. Interactive Parametric Workbench 4-Zone UI Contract (Milestone 3)

The browser-based workbench (`web/`, React 18 + TypeScript + Vite + Tailwind CSS + Plotly.js) renders a dark-mode, single-viewport engineering instrument titled **Tribikos** organized into four responsive zones:

1. **Zone 1 — Top Header & Telemetry Bar:**
   - **Tribikos** wordmark and Apache-2.0 attribution badge.
   - **Live Engine Switcher (`Mojo AVX2 (.so)` | `Python SciPy`)** showing measured backend `solve_time_ms` and speedup factor on the active Kaby Lake host.
   - **Scenario Preset Pills:** *San Diego Clear Summer*, *Coastal Marine Layer*, *Rough Swell ($H_s = 3\text{ m}$)*, and *Over-Focused Tilt Miss* (loading the exact frozen parameters from `PHYSICS_SPEC.md` §5.3).
   - **Primary KPI Strip:** Daily Freshwater Yield (`L/day` and `L/m²/day`, converted once from SI `kg` via `RHO_DISTILLATE_REF_KG_M3 = 998.2336 kg/m³`), **Gain Output Ratio (GOR)**, Specific Thermal Energy ($\text{kWh}_{\text{th}}/\text{m}^3$), Peak $T_1$ (`°C`), and live **Scaling Status Badge** (`SAFE` / `WARNING` / `CRITICAL_GYPSUM_SCALE`) plus `DORMANT_OR_BPE_CHOKED` / `INFEASIBLE` fault banners.

2. **Zone 2 — Left Control Rail (Bounded Engineering Inputs):**
   - Grouped sliders and toggles with physical units, hard domain bounds matching `ParamIdx`, and concise hover explanations:
     - **Optics & Geometry:** Aperture Area $A_{\text{ap}}$ ($\text{m}^2$), Concentration Ratio $C$ (`1x–15x`), Optical Tracking Mode (*Diurnal Tracking* vs *Fixed Zenith*), Spray Fouling Factor $\tau_{\text{spray}}$.
     - **MED Cascade:** Stage Count $N$ (`1–12`), Wall Condensation Regime (*Hydrophobic Dropwise* vs *Filmwise*), Recovery Ratio $R_w$.
     - **Metocean & Hydrodynamics:** Significant Wave Height $H_s$ ($\text{m}$), Peak Period $T_p$ ($\text{s}$), Spar Pitch Damping $\zeta$, Ambient Sea Temperature $T_{\text{sea}}$ (`°C`), plus optional drop-in `rom_hydrodynamics.json` indicator.

3. **Zone 3 — Center Interactive Buoy Schematic:**
   - Live SVG cross-section synchronized directly to simulation telemetry, showing the **waterline**, **dynamic wave pitch angle vs. optical acceptance cone**, **color-mapped Peak-Production Snapshot ($t = t_{k_{\text{peak}}}$) stage temperatures ($T_1 \dots T_N$)**, **submerged cooling fins**, and unmistakable **badge warnings** when gypsum scaling thresholds (or independent alkaline $80^\circ\text{C}$ advisories) are crossed or wave pitch spills the focal beam.

4. **Zone 4 — Right Telemetry Deck (3 Tabs):**
   - ***Tab 1 — 24-Hr Diurnal Dynamics:*** DNI/DHI solar curve, $T_1(t)$ trajectory against hemihydrate/alkaline scaling thresholds, hourly distillate flow, and a collapsible First-Law conservation residual readout ($\varepsilon_{\text{mass}}, \varepsilon_{\text{salt}}, \varepsilon_{\text{energy}}$).
   - ***Tab 2 — Stage Cascade Waterfall:*** Explicitly labeled **Peak-Production Snapshot ($t = t_{k_{\text{peak}}}$)** per-stage saturation temperature $T_{v,i}$ & brine temperature $T_{K,i}$, parasitic $\text{BPE}_i$ penalty bars, per-stage scaling margin cues, stage-by-stage 24-hr water output $M_{d,i}$ (from `StageProfileFieldIdx`), plus derived peak stage heat flux $\dot{Q}_{\text{wall},i}/A_{\text{wall}}$ alongside prescribed $A_{\text{wall}}$ (and equivalent required wall area at nominal reference flux).
   - ***Tab 3 — Exergy Losses & Live 2D Trade-Space Explorer:*** Closed First-Law energy breakdown ($E_{\text{loss,opt}}, Q_{\text{loss},1}, Q_{\text{hull}}, \Delta H_{\text{streams,net}}, \Delta H_1$) paired with explicitly scoped Second-Law reference diagnostics ($\Xi_{\text{in}}$, $\Xi_{\text{loss},1}$, reversible separation benchmark $W_{\text{rev,bench}} = M_{d,\text{total}} w_{\min,\text{sep}}$, and signed unallocated remainder $\Xi_{\text{unalloc}}$ — never misrepresented as pure exergy destruction, per `PHYSICS_SPEC.md` §4.4), plus a live **2D Contour Heatmap** (powered by single-call `sweep_tradespace_2d_mojo`) plotting Daily Yield (`L/m²/day`) across Stage Count $N$ vs. Concentration $C$ with the gypsum-scaling boundary curve overlaid and interactive crosshair click-to-select.
