# Tribikos Milestone 2.5 — Mojo 1.3.0 AVX2 SIMD Kernel Benchmarks & Parity Report

> **Project:** Tribikos (*Solar-Concentrating MED Buoy Simulation & Parametric Workbench*)
> **Author & License:** Copyright 2026 Varun Pramanik — Apache License 2.0 (`LICENSE`, `NOTICE`)
> **Reference Pull Request:** [PR #3 — Milestone 2.5: Mojo 1.3.0 AVX2 SIMD Shared-Library Kernels](https://github.com/varunpramanik/tribikos/pull/3) (branch `milestone/m2.5-mojo-simd`, base `main` @ `df6cc0b`)
> **Governing Contracts:** [`PHYSICS_SPEC.md`](../../PHYSICS_SPEC.md), [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) (`FFI_ABI_VERSION = 1`), [`src/tribikos/schemas.py`](../../src/tribikos/schemas.py)

---

## 1. Executive Summary

Milestone 2.5 replaces the pure-Python/SciPy Milestone 2 reference oracle in the hot simulation loop with a compiled **Mojo 1.3.0** native shared library (`src/tribikos/tribikos_kernels.so`, `355.6 KiB`), exposing three pure-SI zero-copy NumPy C-extension entry points (`solve_diurnal_med_mojo`, `sweep_tradespace_2d_mojo`, `integrate_wave_optics_mojo`) under `FFI_ABI_VERSION = 1`.

On the target **2-core Kaby Lake mobile CPU (`Intel Core i5-7360U @ 2.30 GHz`, `AVX2`+`FMA`, `0` `AVX-512`, `7.6 GiB` RAM)**, post-fix verification demonstrates:

- **134.7× – 245.6×** single-run 24-hour diurnal speedup in `DIURNAL_TRACKING` mode (`11.2 ms` for `N = 1`, `103.9 ms` for `N = 6` San Diego Clear Summer, `203.6 ms` for `N = 12`) and **33.6×** in `FIXED_ZENITH` mode (`346.4 ms`, where 256-phase wave homogenization varies with solar zenith at every ODE stage).
- **`2.163 s`** (median of 3 warm runs) for a full **`12 × 15` (180-cell)** exact knot-to-knot 2D tradespace sweep across `2` POSIX `pthread` workers (**`1.82×`** 2-core scaling efficiency, `91.0%` of ideal linear scaling on 2 physical cores; **`~1,200×–1,360×`** faster than equivalent single-threaded Python `RK45` sweeps).
- **Exact bit-identical thread determinism:** `max |grid(1 worker) - grid(2 workers)| == 0.0` across all 5 `SweepPlaneIdx` planes (`900` floating-point outputs).
- **Sub-nanoscale numerical parity & machine-precision conservation:** `rel_err` of `4.4 × 10⁻¹¹` to `3.9 × 10⁻¹⁰` vs. the Python/SciPy `RK45` oracle on 24-hour distillate yield (`<< 10⁻⁵` requirement), `0.0` to `6.8 × 10⁻¹³ K` on minimum scaling margins, and `4.3 × 10⁻¹⁶` to `9.7 × 10⁻¹⁵` First-Law energy, water-mass, and salt-mass conservation residuals.
- **Zero-margin scaling-threshold fidelity across all paths:** All 4 independent `DOP853` borderline ramp probes (`0.0 K` `CRITICAL`/`WARNING` and `3.0 K` `WARNING`/`SAFE`, including downstream Stage-2 scaling) agree to `< 6 × 10⁻⁸ K` across Python detail, Python sweep, Mojo detail, Mojo `0.025 s` subdivided forcing, and Mojo `1`-/`2`-worker sweeps, with **`0 / 180`** alert-category mismatches on the full San Diego tradespace grid.
- **Verified AVX2-only codegen:** `objdump -d src/tribikos/tribikos_kernels.so` confirms **`2,803` `%ymm` (256-bit AVX2)** register instructions and **`0` `%zmm` (AVX-512)** instructions.

---

## 2. Target Hardware & Software Stack

All measurements were collected sequentially on an idle workstation (no concurrent builds, test runners, or background compute) using `time.perf_counter()` with pre-warmed native kernels.

| Parameter | Measured Value |
| :--- | :--- |
| **Host Machine** | 2017 Intel MacBook Pro running Kubuntu Linux (`x86_64`) |
| **CPU Microarchitecture** | `Intel(R) Core(TM) i5-7360U CPU @ 2.30 GHz` (Kaby Lake, `x86-64-v3`) |
| **Physical Cores / Threads** | `P = 2` physical cores / `4` hardware threads (`PHYSICAL_CORES_DEFAULT = 2`) |
| **Vector ISA** | 256-bit `AVX2` + `FMA` (`simd_width_of[DType.float64]() == 4`); **zero `AVX-512`** |
| **Memory & OS Runtime** | `7.6 GiB` RAM + `15 GiB` swap, `GLIBC 2.43`, `gcc 15.2.0` |
| **Mojo Compiler** | `Mojo 1.3.0 (421b1046)` — `mojo build --emit shared-lib --target-cpu skylake` |
| **Python / Scientific Stack** | `Python 3.14.4`, `NumPy 2.6.0`, `SciPy 1.18.1`, `iapws 1.5.5`, `Pydantic 2.14.4` |
| **Compiled Artifact** | `src/tribikos/tribikos_kernels.so` — `364,112 bytes` (`355.6 KiB`) |
| **Disassembly Verification** | `2,803` `%ymm` instructions, **`0` `%zmm`** instructions (`objdump -d`) |

> **Note on Mobile CPU Variance:** Because the `i5-7360U` is a 15 W dual-core mobile processor with dynamic turbo boost and thermal throttling, absolute wall-clock timings on back-to-back runs fluctuate by roughly `±5–12%` depending on package temperature and concurrent desktop activity (e.g., `2.16 s` idle vs. `2.42 s` immediately after a heavy Python test run). Relative speedups and numerical outputs remain invariant.

---

## 3. Single-Run 24-Hour Diurnal Benchmarks (`K = 1,441`, `dt = 60 s`)

Each scenario uses precomputed 24-hour diurnal forcing (`1,441` knots) so timings isolate pure solver execution (Python `solve_diurnal_med_python` with `RK45` vs. median of 5 warm native `solve_diurnal_med_mojo` calls).

| Scenario | $N$ | $C$ | Mode | Yield [kg/d] | Python `RK45` [s] | Mojo AVX2 [ms] | Speedup | Yield `rel_err` | Margin `abs_err` [K] | Energy Residual |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `san_diego_clear_summer` | 6 | 5.0 | `0` (Track) | `64.808241` | `14.500` | `103.855` | **`139.6×`** | `1.22e-10` | `0.00e+00` | `6.75e-16` |
| `coastal_marine_layer` | 4 | 3.0 | `0` (Track) | `14.096235` | `9.157` | `67.966` | **`134.7×`** | `4.40e-11` | `5.68e-14` | `3.02e-15` |
| `rough_swell_hs_3m` | 6 | 5.0 | `0` (Track) | `52.554368` | `13.553` | `99.449` | **`136.3×`** | `3.89e-10` | `0.00e+00` | `3.52e-15` |
| `over_focused_tilt_miss` | 8 | 15.0 | `0` (Track) | `31.192494` | `17.346` | `120.957` | **`143.4×`** | `4.68e-11` | `5.68e-14` | `4.34e-16` |
| `san_diego_fixed_zenith` | 6 | 5.0 | `1` (Fixed) | `9.820592` | `11.650` | `346.403` | **`33.6×`** | `2.54e-10` | `3.98e-13` | `1.15e-15` |
| `san_diego_n12` | 12 | 5.0 | `0` (Track) | `78.453179` | `33.895` | `203.569` | **`166.5×`** | `1.25e-10` | `1.14e-13` | `4.89e-15` |
| `san_diego_n1_15m2` ($15\text{ m}^2$) | 1 | 5.0 | `0` (Track) | `112.418372` | `2.752` | `11.205` | **`245.6×`** | `1.17e-10` | `6.82e-13` | `2.05e-15` |
| `san_diego_n1_20m2` ($20\text{ m}^2$) | 1 | 5.0 | `0` (Track) | `142.159999` | `3.410` | `14.113` | **`241.6×`** | `1.36e-10` | `3.98e-13` | `5.21e-15` |

*Notes:*
- All 8 cases finish with `SOLVER_STATUS_CODE = 0` (`OK`), water-mass residuals `≤ 9.0 × 10⁻¹⁵`, salt-mass residuals `≤ 9.7 × 10⁻¹⁵`, and peak-temperature `abs_err ≤ 2.1 × 10⁻⁵ K`.
- In `FIXED_ZENITH` (`mode = 1`), the 256-phase wave-averaged beam capture depends on the time-varying solar zenith angle $\theta_z(t)$ rather than being precomputed once per $C$. The Python oracle evaluates `scipy.special.erf` in C over a 256-element NumPy array, whereas Mojo computes 256-phase `erf` in 4-wide AVX2 SIMD with an exact `(theta_z, eta_bar)` scalar cache across Dormand–Prince stages sharing identical $\theta_z$, still achieving a **`33.6×`** end-to-end speedup.

---

## 4. Vectorized Wave-Optics & 2-Core 2D Tradespace Sweep Benchmarks

### 4.1 `integrate_wave_optics_mojo` Microbenchmark
Evaluating `10,000` off-axis incidence angles × `256` clipped uniform midpoint rays (`2.56 × 10⁶` ray evaluations per call, `C = 6.0`, `σ_beam = 0.020 rad`) via 4-wide AVX2 `std.algorithm.vectorize[4]`:
- **Median runtime (7 warm runs):** **`8.017 ms`**
- **Sustained throughput:** **`319.3 M rays/s`** (single thread on Kaby Lake `i5-7360U`)

### 4.2 Full `12 × 15` (180-Cell) 2D Tradespace Sweep (`san_diego_clear_summer`, `N = 1..12`, `C = 1..15`)

Every cell executes an exact knot-to-knot 24-hour adaptive Dormand–Prince `RK45` integration (`1,441` knots, no lossy multi-knot coalescing), full multi-stage `1..N` accepted-step trough tracking, and automatic `±0.15 K` borderline scaling refinement (`max_substep_s = 0.25 s`, `rtol = 1e-9`, `atol = 1e-11`) around `0.0 K` and `3.0 K`.

| Configuration | Median Wall-Clock [s] | Individual Warm Runs [s] | Notes |
| :--- | :---: | :--- | :--- |
| Mojo `num_workers = 1` (precomputed forcing) | **`3.9369`** | `3.9369`, `3.9472`, `3.9264` | Single-threaded native baseline (`21.9 ms/cell` avg) |
| Mojo `num_workers = 2` (precomputed forcing) | **`2.1630`** | `2.1751`, `2.1578`, `2.1630` | **`1.82×`** 2-core scaling (`91.0%` parallel efficiency) |
| Mojo `num_workers = 2` (end-to-end w/ forcing) | **`2.1555`** | `2.1557`, `2.1555`, `2.1520` | Includes Python solar-ephemeris forcing generation (`< 2 ms`) |
| Python `RK45` (projected from `N = 6` @ `14.5 s/cell`) | `~2,610` (`~43.5 min`) | — | **`~1,207×`** speedup (up to `~1,360×` weighted across `N = 1..12`) |

**Sweep Fidelity & Thread-Determinism Audit (`180` cells × `5` planes = `900` values):**
- `max |grid(1w) - grid(2w)|`: **`0.0`** (bit-identical across all 5 planes)
- `sweep_tradespace_2d_mojo` vs. 180 individual `solve_diurnal_med_mojo` calls:
  - Max relative error on `M_DISTILLATE_KG`: **`4.74 × 10⁻⁸`**
  - Max relative error on `GOR`: **`4.82 × 10⁻⁸`**
  - Max relative error on `T_K_1_PEAK`: **`3.94 × 10⁻⁸`**
  - Max absolute error on `MIN_SCALING_MARGIN_K`: **`4.76 × 10⁻¹⁰ K`**
  - `CELL_STATUS_CODE` mismatches: **`0 / 180`**
  - Scaling alert-category mismatches (`critical` / `warning` / `safe`): **`0 / 180`**

---

## 5. Independent Scaling-Threshold Boundary Verification

Following Astra's M2.5 audit, four short linear-ramp stress cases (`A_ap = 25 m²`, `C = 3`, `M_1 = 1 kg`, `U_win = 10`, `UA_shell = 50`, `U_hull = 500`, `A_hull = 0.1`, `U_wall = 5200`, `A_wall = 0.02`, `T_sea = 310 K`, `T_amb = 280 K`, `R_w = 0.45`) probe off-midpoint dense-output dips near `0.0 K` (`critical`/`warning`) and `3.0 K` (`warning`/`safe`), plus a 2-stage case where downstream **Stage 2** breaches gypsum scaling after Stage 1 has already begun cooling. Every path is compared against an independent direct-`(T, s)` SciPy `DOP853` (`rtol = 1e-11`, `atol = 1e-13`, `max_step = 0.05 s`) solver containing zero production code:

| Case `(N, s_sea, DNI, dur)` | Independent `DOP853` Ref | Python Detail | Mojo Detail | Mojo `0.025 s` Grid | Mojo Sweep (`1w` / `2w`) | Category |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `(1, 0.055, 1170.0, 60 s)` | `-0.008135482 K` | `-0.008135422 K` | `-0.008135422 K` | `-0.008135422 K` | `-0.008135422 K` | `critical` (Stage 1) |
| `(1, 0.055, 1169.9, 60 s)` | `-0.001395994 K` | `-0.001395994 K` | `-0.001395994 K` | `-0.001395994 K` | `-0.001395994 K` | `critical` (Stage 1) |
| `(1, 0.055, 1053.6, 73 s)` | `+2.992635719 K` | `+2.992635719 K` | `+2.992635719 K` | `+2.992635719 K` | `+2.992635719 K` | `warning` (Stage 1) |
| `(2, 0.050, 1005.0, 75 s)` | `-0.038742611 K` | `-0.038742611 K` | `-0.038742611 K` | `-0.038742611 K` | `-0.038742611 K` | `critical` (Stage 2) |

All 4 cases match the independent `DOP853` solution within **`6 × 10⁻⁸ K`** across every code path.

---

## 6. Architectural Explanation: Why Mojo Achieves ~135×–245× Single-Run & >1,200× Sweep Speedups at ~10⁻¹⁰ Parity

1. **Zero-Allocation Stack-Resident ODE & MED Cascade Inner Loop:**
   A single 24-hour diurnal solve performs tens of thousands of Dormand–Prince `RK45` right-hand-side evaluations, each inverting `h_sw(T_K, s)` via safeguarded Newton–bisection and solving the $N$-stage MED cascade (`1..12` effects) via conductance-weighted fixed-point iteration with bracketed 1-D shooting fallback. In Python, each step incurs CPython bytecode dispatch, temporary NumPy array allocation, `scipy.integrate.RK45` per-knot stepper instantiation, and Pydantic/dataclass wrapping. In Mojo, the entire integrator state (`28` `Float64`s) and cascade workspace (`Array[Float64, 12]` structs) live strictly on the stack and in CPU registers with **zero heap allocations** inside the integration loop.

2. **256-Bit AVX2 `SIMD[DType.float64, 4]` Vectorization Without AVX-512 Downclocking:**
   Compiling with `--target-cpu skylake` targets Kaby Lake's exact 256-bit `AVX2` + `FMA` datapath (`2,803` `%ymm` instructions, `0` `%zmm`). Four-wide `SIMD[DType.float64, 4]` lanes accelerate:
   - The `M = 256` clipped midpoint ray quadrature in `integrate_wave_optics_mojo` (`std.algorithm.vectorize[4]`),
   - The `N_phi = 256` wave-phase optical homogenization (`erf` across 4 phases per iteration), and
   - The padded `28`-element (`7 × 4` AVX2 lanes) Dormand–Prince 5(4) FSAL stage updates.

3. **Zero-Copy Pure-SI `FFI_ABI_VERSION = 1` Borrowing & Lightweight POSIX `pthread` Pool:**
   NumPy `<f8` buffers are borrowed zero-copy via `std.python.numpy.from_numpy_array[DType.float64]` after pre-write entry validation (writability, full byte-range non-aliasing, finiteness, strict monotonicity, and integer/domain guards; verified `0` CPython refcount delta across `50,000` failing calls). For 2D sweeps, `sweep_tradespace_2d_mojo` partitions the `N × C` grid across `min(num_workers, num_physical_cores(), 2)` raw POSIX threads via `std.ffi.external_call["pthread_create" / "pthread_join"]` operating solely on raw `ImmPointer[Float64]` / `MutPointer[Float64]` (never touching `PythonObject` or the GIL inside worker threads, and avoiding the multi-GB `max` runtime on `7.6 GiB` RAM).

4. **Selective Multi-Stage Trough Search & `±0.15 K` Borderline Refinement:**
   Exact knot-to-knot stepping prevents missed irradiance or zenith pulses, while the 9-point octile + 24-iteration golden-section accepted-step trough search triggers only when a stage's margin exhibits positive curvature or approaches its run-wide minimum (`≤ traj_min + 1.0 K` or `≤ 4.0 K`). Likewise, the tighter `max_substep_s = 0.25 s`, `rtol = 1e-9`, `atol = 1e-11` re-solve runs only on cells landing within `±0.15 K` of the `0.0 K` or `3.0 K` scaling category boundaries — delivering `10⁻⁸ K` boundary precision without taxing non-borderline cells.

---

## 7. Reproduction Commands

All commands run strictly sequentially (serialized per Kaby Lake `7.6 GiB` RAM / `P = 2` guardrails):

```bash
# 1. Build the AVX2 shared library (auto-selects --target-cpu skylake on x86_64)
make build-mojo

# 2. Verify AVX2-only codegen (expect zmm=0, ymm>0)
objdump -d src/tribikos/tribikos_kernels.so | grep -c '%zmm' || true
objdump -d src/tribikos/tribikos_kernels.so | grep -c '%ymm'

# 3. Run scaffold + M2.5 Mojo parity, entry-guard, determinism & speedup test suite
uv run --offline --no-sync pytest -v tests/test_scaffold.py tests/test_mojo_parity.py

# 4. Run static analysis (ruff + strict mypy)
uv run --offline --no-sync ruff check src tests
uv run --offline --no-sync mypy src tests
```
