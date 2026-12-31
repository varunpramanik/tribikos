# Reproducing the Wave-Pitch Comparison & Limits of Sinusoidal Pitch in Irregular Seas

This guide explains how to reproduce Tribikos's **Idealized Diurnal Tracking vs. Fixed Zenith** wave-pitch reversal in both the browser workbench and the CLI, distinguishes the three physical quantities involved so they are never conflated, and documents why the sinusoidal turnaround reversal weakens or disappears in realistic irregular ocean seas.

---

## 1. Reproducing the Comparison in the Workbench & CLI

### 1.1 Interactive Wave-Pitch Explainer (Focused Single-Cycle Mechanism)

1. Launch the local workbench (`uv run --frozen tribikos serve`) and open `http://127.0.0.1:8000`.
2. Click **`Wave-Pitch Explainer`** in the top header bar (or **`Interactive Explainer: When can a fixed mount catch more sunlight?`** at the bottom of the Center Buoy Schematic). This opens an isolated interactive modal without mutating your active simulation run.
3. Verify the default teaching parameters: wave period $T_p = 14.0\text{ s}$, fixed Sun zenith $\theta_{\text{sun}} = 30.0^\circ$, hard acceptance cone half-angle $\pm\Delta = \pm 4.0^\circ$ ($C_{\text{eq}} = 1/\sin(4^\circ) \approx 14.34\times$), and beam dispersion $\sigma_{\text{beam}} = 0.020\text{ rad}$.
4. Toggle between the two built-in pitch presets (or drag the pitch amplitude slider) and use **Pause / Replay / Scrub / Slow Motion (`0.25×`, `0.5×`)** to watch the angular velocity readout and synchronized alignment timelines:
   - **High-Pitch Reversal ($\Theta_{\max} = \pm 30.0^\circ$):**
     - **Fixed Zenith (upright at rest):** **`2.33 s`** time in alignment per `14.0 s` wave (`16.44%` 256-phase Gaussian beam capture).
     - **Idealized Tracking (Sun-pointed at rest):** **`1.19 s`** time in alignment per `14.0 s` wave (`8.52%` 256-phase Gaussian beam capture).
     - *Why:* Harmonic motion $\theta(t) = \Theta_{\max}\sin(2\pi t / T_p)$ decelerates to zero angular speed ($0^\circ/\text{s}$) right at the $\pm 30^\circ$ turnaround peaks where Fixed Zenith meets the Sun, whereas Idealized Tracking crosses the Sun at $\theta = 0^\circ$ at peak angular speed $2\pi\Theta_{\max}/T_p = 13.5^\circ/\text{s}$.
   - **Moderate-Pitch Normal ($\Theta_{\max} = \pm 5.0^\circ$):**
     - **Idealized Tracking:** **`8.26 s`** time in alignment (`62.83%` 256-phase Gaussian capture).
     - **Fixed Zenith:** **`0.00 s`** time in alignment (`0.00%` Gaussian capture) because a $\pm 5^\circ$ swing never reaches the $30^\circ \pm 4^\circ$ window.
5. **Inspecting Your Active Buoy Run:** Click **`Load Current Buoy Angles`** inside the explainer to import full-precision $(\Theta_{\max}, T_p, \pm\theta_{\text{accept}}, \sigma_{\text{beam}})$ directly from the currently loaded simulation across the entire concentration range $C \in [1\times, 15\times]$ (from a $\pm 90^\circ$ circular-sector hemisphere at $1\times$ down to $\pm 3.82^\circ$ at $15\times$) and wave periods $T_p \in [2, 30]\text{ s}$. Sun zenith $\theta_{\text{sun}}$ remains an explicit independent assumption so you can sweep morning, noon, and afternoon angles independently of the buoy's instantaneous sea state.

---

### 1.2 Full 24-Hour Diurnal MED Workbench (UI)

To see the same trade-off inside the coupled 24-hour multi-stage thermal/salinity/BPE solver:

1. Select the frozen preset **`Over-Focused Tilt Miss`** ($N = 8$ stages, $C = 15.0\times$, $\theta_{\text{accept}} = 3.82^\circ$, hydrophobic dropwise walls). Ensure **`Level-2 Pitch RAO ROM`** at the bottom of the Left Control Rail reads **`Analytical RAO`** (click **`Reset`** if a custom `rom_hydrodynamics.json` was uploaded, because a custom RAO lookup table overrides the $\zeta$ damping slider).
2. **Moderate Swell (Normal Regime — Tracking Dominates):**
   - Set $H_s = 1.1\text{ m}$, $T_p = 10.0\text{ s}$, $\zeta = 0.35$ ($\Theta_{\max} = 0.92^\circ < 3.82^\circ$).
   - **`Idealized Diurnal`** (Idealized Diurnal Tracking): **`71.68 L/day`** (`71.55 kg/day`).
   - **`Fixed Zenith`**: **`0.14 L/day`** (`0.14 kg/day`).
3. **Extreme Resonant Swell Stress Test (Reversal Regime — Fixed Zenith Edges Ahead):**
   - Set $H_s = 7.5\text{ m}$, $T_p = 14.0\text{ s}$, $\zeta = 0.05$ ($\Theta_{\max} = 44.04^\circ \approx 0.769\text{ rad}$).
   - **`Fixed Zenith`**: **`6.60 L/day`** (`6.59 kg/day`).
   - **`Idealized Diurnal`** (Idealized Diurnal Tracking): **`6.07 L/day`** (`6.06 kg/day`).
   - *Domain Guardrail Note:* Pushing $H_s \ge 7.7\text{ m}$ at $T_p = 14.0\text{ s}, \zeta = 0.05$ drives $\Theta_{\max}$ above the frozen FFI validity ceiling `THETA_MAX_RAD = 0.785 rad` ($\approx 44.98^\circ$) and cleanly returns HTTP `422 Unprocessable Entity` rather than extrapolating small-angle hydrodynamics.

### 1.3 Direct CLI Script (`README.md` Comparison)

Using `theta_max_override_rad` directly on `Over-Focused Tilt Miss` isolates pure pitch amplitude from RAO resonance:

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

Expected output:
- `±5°`: Idealized Diurnal Tracking **`48.73 kg/day`** vs. Fixed Zenith **`0.55 kg/day`**.
- `±44°`: Idealized Diurnal Tracking **`6.04 kg/day`** vs. Fixed Zenith **`6.57 kg/day`**.

---

## 2. Three Distinct Physical Quantities (Never Conflated)

The explainer widget and the 24-hour simulator report three distinct quantities. Treat them as separate layers of the physics rather than interchangeable proxies:

| Quantity | Units | Exact Mathematical Definition | What It Includes / Excludes |
| :--- | :---: | :--- | :--- |
| **1. Hard-Cone Time in Alignment** ($t_{\text{align}}$) | `s / wave` | Analytical `arcsin` dwell time per period $T_p$ where $\|\theta_{\text{err}}(t)\| \le \Delta$ (exact, independent of animation frame rate) | Pure geometric step-function window at a single fixed $\theta_{\text{sun}}$; excludes solar disk dispersion, diffuse sky light, and thermodynamics. |
| **2. 256-Phase Gaussian Beam Capture** ($\bar{\eta}_{\text{capture}}$) | `%` (`0–100`) | 256-point uniform midpoint wave-phase average of `erf` Gaussian ray-bundle capture ($\sigma_{\text{beam}} = 0.020\text{ rad}$) | Adds finite solar disk & facet angular dispersion at a single $\theta_{\text{sun}}$; still excludes $\cos\theta_z(t)$ projection, diffuse $1/C$ flux, and MED thermodynamics. |
| **3. 24-Hr Coupled MED Freshwater Yield** ($M_d$ / $V_d$) | `kg/day` or `L/day` | Time-integrated Stage $1 \dots N$ distillate mass over 24 hours (`L/day = 1000 * kg / 998.2336`) | Full diurnal trajectory $\theta_z(t)$, horizontal aperture $\cos\theta_z(t)$, diffuse sky $1/C$ floor, Stage-1 thermal holdup $M_1 c_p$, receiver losses $A_{\text{ap}}/C$, and multi-stage $\sum\text{BPE}_i$ choking. |

---

## 3. Assumptions Behind the Simplified Animation & Limits in Irregular Ocean Seas

The turnaround reversal in Section 1 is a **real mathematical property of a monochromatic sinusoidal wave** — and a deliberately provocative model stress test — **not** a claim that fixed upright concentrators generally outperform Sun trackers in rough ocean weather. Applying a sinusoidal result directly to real irregular seas breaks down for four distinct physical reasons:

### 3.1 Bimodal Arcsine PDF vs. Unimodal Gaussian Irregular-Sea PDF (Unimodal Convolution Proof)

1. **Monochromatic Regular Wave (Arcsine Density):**
   A single-frequency sinusoid $\theta(t) = \Theta_{\max}\sin(\omega t)$ spends disproportionately more time near its turning points $\pm\Theta_{\max}$, producing the U-shaped bimodal **arcsine probability density** on $(-\Theta_{\max}, +\Theta_{\max})$:
   $$p_{\sin}(\theta) = \frac{1}{\pi\sqrt{\Theta_{\max}^2 - \theta^2}}$$
   Because $p_{\sin}(\theta)$ diverges at $\theta = \pm\Theta_{\max}$, setting $\theta_{\text{sun}} \approx \Theta_{\max}$ parks the Fixed-Zenith acceptance window right on top of the $+\Theta_{\max}$ probability singularity while Idealized Tracking sits on the density minimum at $\theta = 0$.

2. **Broadband Irregular Ocean Sea (Gaussian Density — Reversal Disappears):**
   In a real linear irregular sea described by a **JONSWAP ($\gamma = 3.3$)** or **Pierson–Moskowitz** wave energy spectrum $S_\eta(\omega)$, wave components at many frequencies superimpose with random phases. By the Central Limit Theorem, instantaneous buoy pitch is a zero-mean **Gaussian random process** $\theta(t) \sim \mathcal{N}(0, \sigma_\theta^2)$ whose variance is $\sigma_\theta^2 = \int_0^\infty |\hat{\xi}_5(\omega)|^2 S_\eta(\omega)\,d\omega$.

   For an equal-RMS irregular sea ($\sigma_\theta = \Theta_{\max}/\sqrt{2}$), convolving the Gaussian pitch PDF with the Gaussian solar ray bundle ($\sigma_{\text{beam}}$) yields the exact closed-form expectation:
   $$\bar{\eta}_{\text{Gaussian}}(\sigma_\theta, \theta_{\text{bias}}, C) = \frac{1}{2}\left[\operatorname{erf}\!\left(\frac{\theta_{\text{accept}}(C) - |\theta_{\text{bias}}|}{\sqrt{2(\sigma_{\text{beam}}^2 + \sigma_\theta^2)}}\right) + \operatorname{erf}\!\left(\frac{\theta_{\text{accept}}(C) + |\theta_{\text{bias}}|}{\sqrt{2(\sigma_{\text{beam}}^2 + \sigma_\theta^2)}}\right)\right]$$
   Because both the Gaussian pitch density and the symmetric optical acceptance kernel $\eta_{\text{capture}}(|\theta_{\text{err}}|)$ are symmetric and unimodal about $0$, their convolution is **strictly unimodal and uniquely maximized at $\theta_{\text{bias}} = 0$ (Idealized Tracking)** for every $\sigma_\theta > 0$ and every $C \ge 1$.

3. **Exact Numerical Contrast at the Teaching Reversal Point ($\Theta_{\max} = 30^\circ$, $\sigma_\theta = 21.21^\circ$, $\theta_{\text{sun}} = 30^\circ$, $\Delta = 4^\circ$, $C_{\text{eq}} = 14.34\times$):**

| Sea-State Pitch Distribution | Idealized Tracking ($\theta_{\text{bias}} = 0^\circ$) | Fixed Zenith ($\theta_{\text{bias}} = 30^\circ$) | Winner |
| :--- | :---: | :---: | :--- |
| **Monochromatic Sine** (256-phase, $\sigma_{\text{beam}} = 0.020\text{ rad}$) | `8.52%` | **`16.44%`** | **Fixed Zenith** (arcsine turnaround dwell) |
| **Equal-RMS Irregular Gaussian** (hard cone, $\sigma_{\text{beam}} = 0$) | **`14.96%`** | `5.57%` | **Idealized Tracking** (reversal disappears) |
| **Equal-RMS Irregular Gaussian** (solver optics, $\sigma_{\text{beam}} = 0.020\text{ rad}$) | **`14.93%`** | `5.58%` | **Idealized Tracking** (reversal disappears) |

See [`notebooks/colab_level2_surrogate.ipynb`](../notebooks/colab_level2_surrogate.ipynb) (§5) for the full JONSWAP ($\gamma = 3.3$) spectral pitch integration across all four Tribikos sea-state presets. Note the two distinct comparisons in §5: §5B holds RMS *pitch* fixed ($\sigma_\theta = \Theta_{\max}/\sqrt{2}$) to isolate pitch PDF shape, whereas §5C holds the preset parameter $H_s$ fixed—where Tribikos's regular-wave slope treats $H_s$ as peak-to-trough height ($A_w = H_s/2 \implies \sigma_\eta = H_s/(2\sqrt{2}) \approx 0.354\,H_s$) while JONSWAP defines $H_s = 4\sigma_\eta$ ($\sigma_\eta = 0.250\,H_s$). Adding an equal-elevation-RMS regular control ($H_{\text{eq}} = H_s/\sqrt{2}$) in §5C separates this normalization difference from broadband spectral spreading near the `14.0 s` pitch resonance.

### 3.2 Additional Real-Ocean Caveats Beyond 1D Sinusoidal Pitch

1. **2-Axis Pitch + Roll Conical Error:** A real buoy pitches and rolls simultaneously in directional seas. When $(\theta_{\text{pitch}}, \theta_{\text{roll}})$ are independent zero-mean Gaussians with equal variances ($\sigma_{\text{pitch}}^2 = \sigma_{\text{roll}}^2$), the radial off-axis angle $\theta_{\text{3D}} = \sqrt{\theta_{\text{pitch}}^2 + \theta_{\text{roll}}^2}$ follows a **Rayleigh distribution** (with zero probability density at $\theta_{\text{3D}} = 0^\circ$), tightening effective acceptance compared to a 1D pitch-plane slice.
2. **Mooring Yaw & Wave-Group Envelopes:** Irregular seas arrive in wave groups (beat envelopes over 30–120 s). Multi-wave lull intervals interact with Stage-1 thermal inertia ($\tau_{\text{th}} \sim 300\text{ s}$) differently from stationary wave-cycle averaging, and unrestrained yaw rotates the azimuth of a 2D linear Fresnel groove unless ballasted or rotationally symmetric.
3. **Breaking-Wave Salt Spray & Tracker Reliability:** Severe sea states ($H_s \ge 3\text{ m}$) dramatically increase salt-spray dome fouling ($\tau_{\text{spray}}$) and impose harsh mechanical loads on any active gimbal or ballast-trim tracking mechanism. The engineering design question remains open (`DD-06`, `DD-07` in [`TODOS.md`](../TODOS.md)): wider-angle low-concentration optics ($3\times\text{–}6\times$) and deeper heave-plate hydrodynamic damping often buy far more robust ocean yield than fragile high-concentration trackers.
