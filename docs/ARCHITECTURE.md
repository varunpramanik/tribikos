# Tribikos System Architecture & Mojo 1.3+ FFI Contract

This document is the in-repo architectural blueprint for **Tribikos** (*Solar-Concentrating MED Buoy Simulation & Parametric Workbench*, authored by **Varun Pramanik**, Apache-2.0). It locks the repository layout, Kaby Lake hardware guardrails, SI-unit physics module boundaries against [PHYSICS_SPEC.md](../PHYSICS_SPEC.md), and the empirically verified **Mojo 1.3.0** bulk zero-copy NumPy FFI contract.

---

## 1. Repository Layout & Milestone Ownership

```text
Tribikos/
├── BRIEF.md                      # Mission, orchestration protocol, workbench spec
├── PHYSICS_SPEC.md               # Ground-truth SI equations & numerical test vectors
├── LICENSE / NOTICE / README.md  # Apache-2.0 licensing, attribution, closing footnote
├── Makefile                      # Serialized Kaby Lake build/lint/test orchestration
├── pyproject.toml / uv.lock      # uv-managed Python 3.11+ & Mojo 1.3+ package config
├── docs/
│   └── ARCHITECTURE.md           # This architectural specification (M1)
├── src/
│   ├── tribikos/
│   │   ├── __init__.py           # Package version, authorship, PHYSICAL_CORES_DEFAULT=2
│   │   ├── cli.py                # `tribikos` CLI entry point (strictly no `trib` alias)
│   │   ├── schemas.py            # Base-SI physical constants & Pydantic v2 contracts (M1–M3)
│   │   ├── physics/              # Python/SciPy/IAPWS-IF97 reference oracle (M2)
│   │   └── api/                  # FastAPI telemetry, presets & sweep routes (M3)
│   └── mojo/
│       └── tribikos_kernels.mojo # Mojo 1.3+ AVX2 SIMD shared-lib kernels (M2.5)
├── tests/
│   ├── test_scaffold.py          # M1 toolchain, naming & metadata checks
│   ├── test_physics_vv.py        # M2 conservation, scaling & vector V&V suite (planned)
│   └── test_mojo_parity.py       # M2.5 Python ↔ Mojo <= 1e-5 parity & speedup (planned)
├── web/                          # React 18 + TS + Vite + Tailwind + Plotly workbench (M3)
└── notebooks/                    # Google Colab Capytaine ROM & validation notebook (M4)
```

### Namespace Hygiene Guardrail
- Python distribution, import package, and `[project.scripts]` CLI command are strictly named **`tribikos`**.
- Compiled native extension is **`src/tribikos/tribikos_kernels.so`** (exporting `PyInit_tribikos_kernels`).
- No shortened `trib` CLI alias is ever registered.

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

---

## 3. Physics-to-Module Mapping (`PHYSICS_SPEC.md`)

All public solver interfaces, state vectors, and Python ↔ Mojo FFI buffers operate strictly in **base SI units** (`K`, `Pa`, `kg`, `J`, `kg/s`, `kg_salt/kg_sw`). Conversions to `°C` or `g/kg` occur exclusively inside empirical correlation internals or the React display layer.

| Sub-Model (`PHYSICS_SPEC.md`) | Python Oracle (`src/tribikos/physics/`, M2) | Mojo Kernel (`src/mojo/tribikos_kernels.mojo`, M2.5) | Verification Gate (`pytest`) |
| :--- | :--- | :--- | :--- |
| §2 Seawater Properties (Sharqawy 2010: $\text{BPE}$, $c_{p,\text{sw}}$, exact integral $h_{\text{sw}}$, $\rho_{\text{sw}}$, $h_{fg,w}$) | `seawater.py` (`iapws` cross-check + 8-term Horner/Chebyshev $\ln P_{\text{sat},w}(T_K)$ fit) | Inline `@inline(.always)` `Float64` / `SIMD[.float64, 4]` functions sharing exact $\ln P_{\text{sat},w}$ coefficients | `TV-SW-1A`–`1D` (`rtol=1e-5`); `iapws` $h_{fg,w}$ within `1.5e-4`; $P_{\text{sat}}$ within `1e-6` |
| §3 Retrograde Scaling ($\text{CaCO}_3$ @ $80^\circ\text{C}$, Standiford–Badger $\text{CaSO}_4$ hemihydrate & gypsum) | `scaling.py` | Inline scalar margin evaluator per stage | `TV-SW-1A`–`1D`, phase crossover at $CF \approx 1.703$ within `0.05 K` |
| §4.1 Module A — Solar Geometry, Wave-Pitch RAO & Non-Imaging Optics | `optics.py` (analytical `erf` oracle + drop-in `rom_hydrodynamics.json` loader) | `integrate_wave_optics_mojo` ($M = 256$ weighted ray bundle across 4-wide AVX2 lanes) | `TV-OPT-2A`–`2D` (`atol=1e-4` against analytical `erf`) |
| §4.2 Module B — Stage-1 Volumetric Boiler Conservative ODE ($s_1, H_1$) | `boiler.py` (`scipy.integrate.solve_ivp`, `RK45`, `rtol=1e-7, atol=1e-9`, 2-step Newton $H_1 \to T_{K,1}$) | Native RK4/RK45 diurnal loop inside `solve_diurnal_med_mojo` | `TV-LIM-3A`, 24-hr mass/salt residual `< 1e-6`, First-Law energy `< 1e-5` |
| §4.3 Module C — $N$-Stage Opaque MED Cascade & Submerged Hull Condenser | `cascade.py` (filmwise $2200$ / dropwise $5200\text{ W/(m}^2\cdot\text{K)}$ + wave-assisted hull condenser) | Register-resident cascade solver inside `solve_diurnal_med_mojo` & `sweep_tradespace_2d_mojo` | `TV-LIM-3B` (BPE choking at $N=12$ vs $N=3$), `TV-PAR-3C` (Python ↔ Mojo `< 1e-5`) |

---

## 4. Empirically Verified Mojo 1.3.0 Toolchain & Zero-Copy FFI Contract

Verified locally against **`Mojo 1.3.0 (421b1046)`**, **`Python 3.14.4`**, and **`NumPy 2.6.0`** via a compiled shared-library smoke test (`--emit shared-lib --target-cpu skylake`) and `objdump -d` disassembly audit:

### 4.1 Verified Mojo 1.3.0 Language & Stdlib Rules
- **Functions & Closures:** Unified `def` only (`fn` is a hard parse error). New variables require `var`. Immutable borrows default to `imm` (`read` is removed). Local closures use capture lists without `unified` or `@parameter`, e.g. `def body[width: Int](i: Int) {imm x_ptr, imm y_ptr}:`.
- **Structs & Traits:** `@fieldwise_init` with `TrivialRegisterPassable`, `RegisterPassable`, `Copyable`, `Movable`.
- **Stdlib Imports:** All imports use the `std.` prefix:
  - `from std.algorithm import vectorize`
  - `from std.math import erf, exp, log, sin, cos, sqrt, asin, atan`
  - `from std.sys import num_physical_cores, simd_width_of`
  - `from std.os import abort`
  - `from std.ffi import external_call`
  - `from std.python import Python, PythonObject`
  - `from std.python.bindings import PythonModuleBuilder`
  - `from std.python.numpy import from_numpy_array`
- **Pointer Model:** `UnsafePointer` is removed from `std.memory`. Use prelude `Pointer` / `MutPointer` / `ImmPointer` and `Span[Float64, origin]` (with `.unsafe_ptr()`, `.unsafe_load[width=4](off)`, `.unsafe_store[width=4](off, v)`).
- **Compiler Target Flag:** `mojo build --target-cpu native` fails on Mojo 1.3.0 (`unknown target CPU 'native'`). Both `--target-cpu skylake` and omitting `--target-cpu` (defaults to host CPU) compile cleanly and emit **256-bit AVX2 `ymm` instructions with 0 `zmm` (AVX-512) instructions**. `Makefile` pins `--target-cpu skylake` for deterministic Kaby Lake codegen.
- **Multi-Core Parallelism Finding:** In Mojo 1.0–1.3, `parallelize` moved out of standalone `mojo`'s `std.algorithm` into the separate `max` accelerator package (`max.algorithm`). To keep the Kaby Lake environment lightweight without pulling in `max`, Milestone 2.5 combines `std.algorithm.vectorize[4]` (AVX2) with a minimal 2-worker POSIX `pthread_create` / `pthread_join` dispatcher via `std.ffi.external_call` capped at `PHYSICAL_CORES = 2` over disjoint row ranges of the flattened 2D sweep buffer.

### 4.2 Extension Module Export & Zero-Copy NumPy Borrowing Idiom
- `PyInit_tribikos_kernels` is the sole `@export` symbol and must declare `abi(.c)` without `raises` (catch exceptions and `abort(...)`).
- `PythonModuleBuilder.def_function[fn]("name")` supports **at most 6 `PythonObject` arguments**. All bulk kernel entry points therefore pack scalar simulation parameters into a compact 1-D C-contiguous `float64` vector (`params_f64`) rather than passing dozens of individual scalars.
- `from_numpy_array[DType.float64](arr)` returns an origin-tracked zero-copy `Span[Float64, origin]` directly referencing the NumPy backing memory (`arr.ctypes.data` unchanged) and **automatically validates** `dtype == float64`, C-contiguity, and `ndim == 1`.
  - For mutable output buffers passed into `def_function` (`imm PythonObject`), bind a local mutable alias (`var out_mut = out_arr`) before calling `from_numpy_array[DType.float64](out_mut)` and keep `_ = out_mut` alive past raw pointer operations.
  - For 2D sweep grids, Python passes zero-copy `.ravel()` 1-D C-contiguous views and reshapes the mutated arrays back to `(n_stages, n_conc)`.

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

### 4.3 Bulk Zero-Copy Kernel FFI Signatures (Milestone 2.5 Contract)

All array arguments below are **1-D C-contiguous `np.ndarray` (`dtype=np.float64`)** pre-allocated by Python so the Mojo kernel performs zero heap allocations across the FFI boundary and executes entire diurnal integrations or tradespace sweeps in a single call.

1. **`solve_diurnal_med_mojo(params_f64, time_s, dni_w_m2, dhi_w_m2, tilt_rad, out_telemetry_f64) -> PythonObject`** *(6 args)*
   - `params_f64`: packed 1-D SI parameter vector (`[A_ap, C, N_stages, U_wall, A_wall, U_hull, A_hull, T_sea_K, s_sea, R_w, M_1, U_ins_A_abs, tau_clean, tau_spray, alpha_vol, sigma_beam_rad, ...]`).
   - `time_s`, `dni_w_m2`, `dhi_w_m2`, `tilt_rad`: length-$K$ diurnal forcing arrays in base SI (`s`, `W/m^2`, `W/m^2`, `rad`).
   - `out_telemetry_f64`: pre-allocated flattened output buffer storing per-step state/flux telemetry (`T_1_K`, `s_1`, `m_dot_d_total`, `Q_solar`, `Q_hull`, `min_scaling_margin_K`, ...) plus summary KPIs (Daily Liters, GOR, Peak $T_{K,1}$, integrated mass/salt/energy conservation residuals).
   - Returns: Python `int` status code (`0` = converged; non-zero encodes physical/numerical warning flags).

2. **`sweep_tradespace_2d_mojo(params_f64, stages_f64, conc_f64, forcing_f64, out_grid_f64, num_workers) -> PythonObject`** *(6 args)*
   - Evaluates an `len(stages_f64) × len(conc_f64)` operating-point grid (180–400 full 24-hr diurnal simulations) in a single call.
   - `forcing_f64`: concatenated 1-D C-contiguous forcing buffer (`[time_s | dni_w_m2 | dhi_w_m2 | tilt_rad]`, length $4K$).
   - `out_grid_f64`: flattened output buffer (`n_metrics × n_stages × n_conc`) populated in-place with Daily Yield (`L/m^2/day`), GOR, Peak $T_{K,1}$, and Minimum Scaling Margin (`K`).
   - `num_workers`: Python `int` worker cap (default `2`, clamped to `[1, num_physical_cores()]`).
   - Returns: Python `int` count of evaluated operating points.

3. **`integrate_wave_optics_mojo(tilt_rad, conc_ratio, sigma_beam_rad, out_eta_f64) -> PythonObject`** *(4 args)*
   - `tilt_rad`: length-$K$ instantaneous spar pitch array (`rad`).
   - `conc_ratio`: Python `float` concentration ratio $C \in [1.0, 15.0]$.
   - `sigma_beam_rad`: Python `float` Gaussian ray-bundle dispersion $\sigma_{\text{beam}}$ (`rad`, default `0.020`).
   - `out_eta_f64`: length-$K$ output buffer populated in-place via $M = 256$ weighted rays vectorized across `SIMD[DType.float64, 4]` AVX2 lanes.
   - Returns: Python `int` length $K$.
