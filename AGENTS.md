# Tribikos — Agent & Subagent Operational Guide (`AGENTS.md`)

This operational playbook governs every AI agent and subagent working in **Tribikos** (*Solar-Concentrating MED Buoy Simulation & Parametric Workbench*, authored by **Varun Pramanik**, **Apache-2.0**). It distills `BRIEF.md` alongside empirically verified Kaby Lake hardware, **Mojo 1.3.0**, physics, FFI ABI v1, and GitHub workflow findings.

---

## 1. Document Authority Chain

When specifications appear to conflict, follow this strict precedence order:
1. **`PHYSICS_SPEC.md`** — Authoritative base-SI equations, Sharqawy correlations, scaling boundaries, 8-term Chebyshev `ln(P_sat)` coefficients, and exact 8-decimal V&V test vectors (`TV-SW-1A..1E`, `TV-OPT-2A..2E`, `TV-LIM-3A/3B/3D`, `TV-PAR-3C`).
2. **`docs/ARCHITECTURE.md` & `src/tribikos/schemas.py`** — Frozen `FFI_ABI_VERSION = 1` zero-copy index tables (`ParamIdx`, `TelemetryChannelIdx`, `SummaryIdx`, `StageProfileFieldIdx`, `SweepPlaneIdx`), concurrency rules, and the 4-zone Interactive Workbench UI contract.
3. **`BRIEF.md`** — Product vision, multi-agent orchestration hierarchy, licensing/attribution rules, and milestone PR lifecycle.
4. **`TODOS.md`** — Living tracker for completed/pending milestone work, tracked tech debt (`TD-XX`), and deferred physics/engineering decisions (`DD-XX`).

Attribution & Licensing: **Copyright 2026 Varun Pramanik**, **Apache License 2.0** (`LICENSE` + `NOTICE`).

---

## 2. Hard Namespace & Repository Hygiene Invariants

- **Strict `tribikos` Naming:** The Python distribution, import package, compiled Mojo shared library (`src/tribikos/tribikos_kernels.so`), and `[project.scripts]` CLI entry point MUST be named strictly **`tribikos`**. **NEVER register a `trib` CLI alias** (avoids `$PATH` collisions with an unrelated release plugin).
- **Mandatory `README.md` Closing Footnote:** The final two lines of `README.md` MUST remain verbatim through every milestone:
  ```markdown
  ---
  *In honor of Mary the Jewess*
  ```
- **Untracked / Gitignored Local Paths:** Keep `.agents/`, `.venv/`, `*.so`, `*.mojopkg`, `.mojo_cache/`, `node_modules/`, `web/dist/`, and `.directory` gitignored and never tracked in git.

---

## 3. Multi-Agent Orchestration Protocol

- **Carbon High (Main Thread — Lead Architect, Validator & User Liaison):**
  - Owns system architecture, thermodynamic/mathematical sign-off, Antigravity Artifact publication, `TODOS.md` stewardship, PR merge authorization, and all direct communication with Varun.
  - Must NOT spend main-thread context on raw shell trial-and-error loops, boilerplate React/config scaffolding, or repetitive test fixtures.
- **Neon Subagents (Scoped Implementation & Mathematical/FFI Reviews):**
  - Own disjoint implementation packets (`src/tribikos/physics/`, `src/mojo/`, `src/tribikos/api/`, `web/`, `notebooks/`) and mathematical/FFI audits.
- **Helium Subagents (Fast Ops, Scaffolding & Read-Only/Sequential Checks):**
  - Own fast environment probes, Git/CLI ops, scaffolding, and read-only (`ruff check`, `mypy`, `tsc`) or strictly sequential post-handoff formatting passes (never concurrent edits on files owned by Neon).
- **Task-Packet Contract:** Every subagent dispatch MUST specify:
  1. Strictly bounded, disjoint **Allowed Write Paths** (two subagents never edit the same file concurrently).
  2. Explicit **Schema / Equation Contract**.
  3. **Sequential Local Verification Commands** that must pass before returning control.
- **Mandatory Fresh-Context Critics (Pre-Merge Gate):**
  - Spawned with ONLY `git diff main...HEAD`, verification logs, and governing specs before merging any milestone PR:
    - **M1, M2, M2.5:** *Physics & Mojo FFI Critic*
    - **M3:** *Workbench UX & Resilience Critic*
    - **M4:** Both *Physics & Mojo FFI Critic* and *Workbench UX & Resilience Critic*

---

## 4. Target Hardware & Memory Guardrails (Empirically Verified)

- **Host Machine:** 2017 Intel MacBook Pro running Kubuntu Linux — `Intel(R) Core(TM) i5-7360U CPU @ 2.30GHz` (Kaby Lake, `P = 2` physical cores / `4` hardware threads, `x86-64-v3`: **256-bit `AVX2` + `FMA`**, **ZERO `AVX-512`**), `7.6 GiB` total RAM (~`2.2 GiB` available, `15 GiB` swap), `GLIBC 2.43`, `gcc 15.2.0`.
- **Strict Serialization:** Never run `uv sync`, `mojo build`, `pytest`, or `npm`/`vite` builds concurrently. Never pass `-j` to `make` (`.NOTPARALLEL:` is enforced in `Makefile`) and never run `pytest -n auto`.
- **Thread & Heap Caps:**
  - Cap Mojo sweep workers to `PHYSICAL_CORES = 2` (`tribikos.PHYSICAL_CORES_DEFAULT`).
  - Wrap multi-threaded FastAPI native sweep routes in a process-wide `threading.Semaphore(1)` so concurrent UI bursts never exceed `2` active compute threads.
  - Export `NODE_OPTIONS="--max-old-space-size=2048"` for all frontend dev/build commands.

---

## 5. Empirically Verified Mojo 1.3.0 (`421b1046`) & Pure-SI FFI ABI v1 Rules

Before writing or modifying any `.mojo` file, read `.agents/skills/modular-skills/mojo-syntax/SKILL.md`, `references/idiomatic-mojo.md`, and `mojo-python-interop/SKILL.md`.

- **Compiler Flag (`--target-cpu skylake`):**
  - `mojo build --target-cpu native` **FAILS** on Mojo 1.3.0 (`unknown target CPU 'native'`).
  - Compile with `--emit shared-lib --target-cpu skylake` (empirically verified via `objdump -d` to emit 256-bit AVX2 `ymm` instructions and **0 `zmm` AVX-512 instructions**).
- **Post-1.0 Mojo Syntax:**
  - Unified `def` ONLY (`fn` is a hard parse error). Always declare new locals with `var`.
  - Conventions: `imm` (default; `read` is removed), `mut`, `out`, `var`, `deinit`. Closures use `{imm x, ...}` without `unified`, `@parameter`, or `capturing`.
  - All explicit stdlib imports use the `std.` prefix (`std.algorithm.vectorize`, `std.math`, `std.sys`, `std.os`, `std.ffi`, `std.python.*`).
  - `std.memory.UnsafePointer` is **removed**; use prelude `Pointer` / `MutPointer` / `ImmPointer` and `Span[Float64, origin]` (`.unsafe_ptr()`, `.unsafe_load[width=4]`, `.unsafe_store[width=4]`).
  - Use `@fieldwise_init` + `TrivialRegisterPassable` / `RegisterPassable` / `Copyable` / `Movable` and `SIMD[DType.float64, 4]`.
- **2-Core Parallelism Without `max`:**
  - `parallelize` moved out of standalone `mojo`'s `std.algorithm` into the heavy `max` package (`max.algorithm`). Do **NOT** add `max` to `pyproject.toml`.
  - Combine `std.algorithm.vectorize[4]` with a lightweight 2-worker POSIX `pthread_create` / `pthread_join` dispatcher via `std.ffi.external_call` over disjoint contiguous row ranges of `out_grid_f64`.
- **Pure-SI FFI ABI v1 Contract (`src/tribikos/schemas.py` ↔ `docs/ARCHITECTURE.md` §4.3):**
  - Single `@export def PyInit_tribikos_kernels() abi(.c) -> PythonObject:` (must NOT `raises`; catch and `abort(...)`).
  - `PythonModuleBuilder.def_function` supports **at most 6 `PythonObject` arguments** — pack scalar configs into `params_f64` (`ParamIdx`, length `20`) and flattened forcing into `forcing_f64` (`4 * K`).
  - Borrow 1-D C-contiguous little-endian `np.dtype('<f8')` buffers zero-copy via `std.python.numpy.from_numpy_array[DType.float64]`. For mutable outputs, bind `var out_mut = out_arr` locally and pin `_ = in_arr; _ = out_mut` past all pointer usage and `pthread_join` calls.
  - **100% Pure Base SI across FFI:** `K`, `Pa`, `kg`, `J`, `kg/s`, `kg_salt/kg_sw`. Never return `Liters`, `L/m²/day`, `°C`, or `g/kg` from Mojo; convert `kg -> L` strictly once at the API/UI display layer using `RHO_DISTILLATE_REF_KG_M3 = 998.2336`.
  - Enforce all entry guards **before any output write**: writability, full byte-range non-aliasing (`out_ptr + out_bytes <= in_ptr or in_ptr + in_bytes <= out_ptr`), `isfinite` inputs, strictly increasing `time_s`, exact lengths (`8*K + 86` via `telemetry_buffer_len(K)`, `5*n_stages*n_conc`), integer checks (`|N - round(N)| < 1e-9` for `N in 1..12`; `|m - round(m)| < 1e-9` for tracking mode in `{0, 1}`), and guaranteed `pthread_join` cleanup on partial thread-spawn failure.

---

## 6. Non-Negotiable Physics & Numerical Guardrails

- **Sharqawy (2010) Mixed Internal Units:** Eqs. (8), (36), and (54) take Celsius `T_C` and mass fraction `s [kg/kg]`; Eq. (9) `cp_sw` takes Kelvin `T_K` and `S = 1000*s [g/kg]`. Keep all conversions local inside correlation bodies.
- **Thermodynamic Consistency:**
  - Liquid seawater enthalpy `h_sw(T_K, s)` is the exact analytical quartic integral of `cp_sw` from `273.15 K`.
  - Pure vapor enthalpy is `h_v(T_K, T_v) = h_f_w(T_v) + h_fg_w(T_v) + c_p_v * BPE` (NEVER multiply distillate mass by `(1 - s) * h_fg_w`).
  - Share the exact 8-term `LN_PSAT_HORNER_COEFFS` on `[275.15, 410.15] K` (`max rtol = 4.91e-7 < 1e-6` vs `1e6 * _PSat_T`) verbatim between Python and Mojo.
- **Conservative Dynamics & Cascade Robustness:**
  - Integrate extensive Stage-1 state `[M_salt_1, H_1]` with proportional total-recovery feed `m_dot_f = m_dot_d_total / R_w` (`R_w in [0.10, 0.65]`) and geometry-coupled receiver loss `A_abs(C) = A_ap / C` (`U_win = 6.0`, `UA_shell = 0.80`).
  - Solve the $N$-stage MED cascade with a **bracketed 1-D shooting/marching solver** (not unbracketed `scipy.optimize.root(hybr)`, which chatters near dawn/dusk threshold transitions).
  - Apply **256-point wave-phase homogenization** (`N_phi = 256`, evaluated once per $C$ in `diurnal_tracking`, $\sigma_{\text{beam}} \in [0.005, 0.25]\text{ rad}$, max error `8.02e-6 << 1e-4`), piecewise-linear forcing interpolation on internal ODE substeps ($\Delta t_{\text{sub}} \le 10\text{ s}$ or adaptive RK45), $M = 256$ clipped uniform midpoint ray quadrature (`[z_lo, z_hi]`) in `integrate_wave_optics_mojo`, and whole-run status precedence **`-1 > 0 > 1`**.

---

## 7. Git, Antigravity GitHub Plugin & `TODOS.md` Lifecycle

- **Sequential PR Auto-Save Loop:** Always branch directly off an up-to-date `main` (`milestone/m1-architecture`, `milestone/m2-python-oracle`, `milestone/m2.5-mojo-simd`, `milestone/m3-workbench-ui`, `milestone/m4-colab-rom` — never stack dependent PR branches). Open a Draft PR immediately, push atomic checkpoints, post a Critic + V&V summary comment + Antigravity Artifact, then `gh pr ready` and `gh pr merge --squash --delete-branch` (never pass `--disable-auto`).
- **Desktop GitHub Plugin CLI:** Always invoke `gh` via `/home/varunpramanik/.gemini/config/plugins/github/skills/github/scripts/gh` in its own shell command (never chained with plain `git`). Repo-local `.git/config` uses `core.askPass = /bin/false` + the `gh auth git-credential` helper so `ksshaskpass` never blocks; run network `git push` with `BypassSandbox: true`.
- **`TODOS.md` Discipline:** Update `TODOS.md` at every milestone checkpoint and before every PR merge to reflect completed tasks, newly surfaced tech debt (`TD-XX`), and deferred decisions (`DD-XX`).
- **`README.md` Milestone Sync Discipline:** At every milestone checkpoint and before every PR review/merge, check whether `README.md` (architecture/status bullets, quickstart commands, and doc links) needs updating to reflect the current state of the project while preserving Varun's prose voice and the verbatim closing footnote.
