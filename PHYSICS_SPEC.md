# Tribikos — Ground-Truth Physics & Numerical Verification Specification (`PHYSICS_SPEC.md`)

This document is the authoritative mathematical contract for **Tribikos**. Both the Python reference oracle (`src/tribikos/physics/`) and the Mojo 1.3+ AVX2 kernel (`src/mojo/tribikos_kernels.mojo`), as well as the fresh-context **Physics & Mojo FFI Critic** subagent, must validate against these equations, unit conventions, and numerical test vectors.

---

## 1. Internal SI Unit Convention & Constants

All public solver interfaces, state vectors, and FFI buffers operate strictly in **base SI units**. Conversions to $^{\circ}\text{C}$, $\text{g/kg}$, or liters ($\text{L}$, $\text{L/m}^2\text{/day}$) occur exclusively as local variables inside empirical correlation bodies or at the API/UI display serialization boundary.

| Quantity | Symbol | Internal SI Unit | Valid Tribikos Domain |
| :--- | :--- | :--- | :--- |
| Absolute Temperature | $T_K$ | $\text{K}$ ($T_C = T_K - 273.15$) | $[278.15,\; 408.15]\text{ K}$ ($5^\circ\text{C}\text{ to }135^\circ\text{C}$) |
| Vapor Saturation Temperature | $T_v$ | $\text{K}$ ($T_v = T_K - \text{BPE}$) | $[275.15,\; 410.15]\text{ K}$ ($2^\circ\text{C}\text{ to }137^\circ\text{C}$) |
| Salinity (Mass Fraction) | $s$ | $\text{kg}_{\text{salt}}/\text{kg}_{\text{sw}}$ ($S_{\text{g/kg}} = 1000\,s$) | $[0.0,\; 0.120]\text{ kg/kg}$ ($0\text{ to }120\text{ g/kg}$) |
| Concentration Factor | $CF$ | dimensionless ($s / s_{\text{std}}$) | $[0.5,\; 3.43]$ where $s_{\text{std}} = 0.035\text{ kg/kg}$ |
| Pressure | $P$ | $\text{Pa}$ | $[700,\; 335,000]\text{ Pa}$ |
| Mass Flow Rate | $\dot{m}$ | $\text{kg/s}$ | $\ge 0$ |
| Specific Enthalpy | $h$ | $\text{J/kg}$ | Reference $h_{\text{sw}}(273.15\text{ K}, s) = 0$ |
| Specific Heat Capacity | $c_p$ | $\text{J/(kg}\cdot\text{K)}$ | $[3,550,\; 4,280]\text{ J/(kg}\cdot\text{K)}$ *(min $3599.39$ at $278.15\text{ K}, s=0.120$; max $4275.67$ at $408.15\text{ K}, s=0.0$)* |

**Locked Physical & Display-Boundary Constants** (mirrored in `src/tribikos/schemas.py`):
- $T_{\text{ref}} = 273.15\text{ K}$
- $s_{\text{std}} = 0.035\text{ kg/kg}$ (Standard reference seawater, $35.0\text{ g/kg}$)
- $g = 9.80665\text{ m/s}^2$
- $\sigma_{\text{SB}} = 5.670374419 \times 10^{-8}\text{ W/(m}^2\cdot\text{K}^4\text{)}$
- $c_{p,v} = 1884.0\text{ J/(kg}\cdot\text{K)}$ (Water vapor isobaric heat capacity for small BPE superheat term)
- $h_{fg,\text{ref}} = h_{fg,w}(373.15\text{ K}) = 2,256,596.0\text{ J/kg}$ (Standard GOR normalization latent enthalpy)
- $\rho_{\text{dist,ref}} = 998.2336\text{ kg/m}^3$ (Locked pure-distillate reference density at $20^\circ\text{C}$, used **solely** at the API/UI display boundary to convert base-SI freshwater mass $M_d\;[\text{kg}]$ into liters $V_d = 1000\,M_d / \rho_{\text{dist,ref}}\;[\text{L}]$; for comparison, Sharqawy Eq. (8) gives $\rho_{\text{sw}}(293.15\text{ K}, 0.0) = 998.0154\text{ kg/m}^3$, differing by $0.022\%$).

---

## 2. Seawater & Pure-Water Thermophysical Correlations

Primary reference: **Sharqawy, M. H., Lienhard V, J. H., & Zubair, S. M. (2010)**, *"Thermophysical properties of seawater: a review of existing correlations and data,"* Desalination and Water Treatment, 16, 354–380 (incorporating the 2011 MIT unit-errata sheet).

### 2.1 Boiling Point Elevation ($\text{BPE}$) — Sharqawy Eq. (36)
> **CRITICAL UNIT GUARDRAIL:** Use mass fraction $s \in [0, 0.12]\text{ kg/kg}$ and Celsius temperature $T_C = T_K - 273.15 \in [0, 200]^\circ\text{C}$. Passing $S$ in $\text{g/kg}$ inflates $\text{BPE}$ by $\sim 10^5$ and crashes stage root-finding.

$$\text{BPE}(T_K, s) = A(T_C)\,s^2 + B(T_C)\,s \quad [\text{K}]$$

where:
$$A(T_C) = -4.584 \times 10^{-4}\,T_C^2 + 2.823 \times 10^{-1}\,T_C + 17.95$$
$$B(T_C) = 1.536 \times 10^{-4}\,T_C^2 + 5.267 \times 10^{-2}\,T_C + 6.56$$

In any MED stage $i$ with boiling brine at temperature $T_{K,i}$ and salinity $s_i$, the equilibrium pure-water saturation temperature corresponding to stage pressure $P_i$ is:
$$T_{v,i} = T_{K,i} - \text{BPE}(T_{K,i}, s_i)$$
At the cold high-salinity domain corner ($T_K = 278.15\text{ K}, s = 0.120\text{ kg/kg}$), $\text{BPE} = 1.097903\text{ K} \implies T_v = 277.052097\text{ K}$, which motivates the $[275.15, 410.15]\text{ K}$ saturation-pressure fit domain in §2.5. The evolved steam leaves the liquid interface slightly superheated at $T_{K,i}$ and condenses on the next stage's opaque wall at saturation temperature $T_{v,i}$.

### 2.2 Seawater Isobaric Specific Heat ($c_{p,\text{sw}}$) — Sharqawy Eq. (9) / Jamieson et al. (1969)
> **CRITICAL UNIT GUARDRAIL:** Unlike Eq. (36), this correlation requires **Kelvin** $T_K \in [273.15, 453.15]\text{ K}$ and salinity in **grams per kilogram** $S = 1000\,s \in [0, 180]\text{ g/kg}$.

$$c_{p,\text{sw}}(T_K, s) = 1000 \left( A_c + B_c\,T_K + C_c\,T_K^2 + D_c\,T_K^3 \right) \quad [\text{J/(kg}\cdot\text{K)}]$$

where:
$$A_c(S) = 5.328 - 9.76 \times 10^{-2}\,S + 4.04 \times 10^{-4}\,S^2$$
$$B_c(S) = -6.913 \times 10^{-3} + 7.351 \times 10^{-4}\,S - 3.15 \times 10^{-6}\,S^2$$
$$C_c(S) = 9.6 \times 10^{-6} - 1.927 \times 10^{-6}\,S + 8.23 \times 10^{-9}\,S^2$$
$$D_c(S) = 2.5 \times 10^{-9} + 1.666 \times 10^{-9}\,S - 7.125 \times 10^{-12}\,S^2$$

### 2.3 Exact Thermodynamically Consistent Specific Enthalpy ($h_{\text{sw}}$)
To guarantee that dynamic ODE internal energy changes and steady control-volume enthalpy fluxes close the First-Law energy balance to machine precision, define liquid seawater specific enthalpy as the **exact analytical integral** of $c_{p,\text{sw}}(\tau, s)$ from $T_{\text{ref}} = 273.15\text{ K}$ to $T_K$:

$$h_{\text{sw}}(T_K, s) = 1000 \left[ A_c(S)(T_K - T_{\text{ref}}) + \frac{B_c(S)}{2}(T_K^2 - T_{\text{ref}}^2) + \frac{C_c(S)}{3}(T_K^3 - T_{\text{ref}}^3) + \frac{D_c(S)}{4}(T_K^4 - T_{\text{ref}}^4) \right] \quad [\text{J/kg}]$$

*(Note: Pure liquid distillate enthalpy uses the exact same function at zero salinity: $h_{f,w}(T_K) = h_{\text{sw}}(T_K, 0.0)$.)*

### 2.4 Seawater Density ($\rho_{\text{sw}}$) — Sharqawy Eq. (8)
Uses $T_C = T_K - 273.15 \in [0, 180]^\circ\text{C}$ and mass fraction $s \in [0, 0.16]\text{ kg/kg}$:

$$\rho_w(T_C) = 999.9 + 2.034 \times 10^{-2}\,T_C - 6.162 \times 10^{-3}\,T_C^2 + 2.261 \times 10^{-5}\,T_C^3 - 4.657 \times 10^{-8}\,T_C^4$$
$$\Delta\rho_s(T_C, s) = s \left( 802.0 - 2.001\,T_C + 1.677 \times 10^{-2}\,T_C^2 - 3.060 \times 10^{-5}\,T_C^3 - 1.613 \times 10^{-5}\,s\,T_C^2 \right)$$
$$\rho_{\text{sw}}(T_K, s) = \rho_w(T_C) + \Delta\rho_s(T_C, s) \quad [\text{kg/m}^3]$$

### 2.5 Pure-Water Latent Heat ($h_{fg,w}$) — Sharqawy Eq. (54) & Locked `iapws` Parity
Uses $T_C = T_K - 273.15 \in [0, 200]^\circ\text{C}$ (Sharqawy et al. 2010, **Eq. (54)**):

$$h_{fg,w}(T_K) = 2.501 \times 10^6 - 2.369 \times 10^3\,T_C + 2.678 \times 10^{-1}\,T_C^2 - 8.103 \times 10^{-3}\,T_C^3 - 2.079 \times 10^{-5}\,T_C^4 \quad [\text{J/kg}]$$

> **FIRST-LAW VAPORIZATION GUARDRAIL:** Do **NOT** multiply $\dot{m}_{\text{distillate}}$ by Sharqawy Eq. (37) $(1 - s) h_{fg,w}$. Because $\dot{m}_{\text{distillate}}$ measures kilograms of **pure evaporated $\text{H}_2\text{O}$ vapor** (not kilograms of raw seawater), the specific enthalpy of vapor leaving brine at $T_{K,i}$ with saturation temperature $T_{v,i} = T_{K,i} - \text{BPE}_i$ is:
> $$h_{v}(T_{K,i}, T_{v,i}) = h_{f,w}(T_{v,i}) + h_{fg,w}(T_{v,i}) + c_{p,v}\,\text{BPE}_i \quad [\text{J/kg}]$$

**`iapws.IAPWS97` Unit Adapters & Locked 8-Term $\ln P_{\text{sat},w}(T_v)$ Polynomial:**
- `iapws` returns specific enthalpy in $\text{kJ/kg}$ and pressure in $\text{MPa}$. All cross-checks MUST apply explicit SI adapters:
  - $h_{fg,\text{IAPWS}}(T_K) = 1000.0 \cdot \big(\texttt{IAPWS97(T=T\_K, x=1).h} - \texttt{IAPWS97(T=T\_K, x=0).h}\big)\;[\text{J/kg}]$. Across $[283.15, 403.15]\text{ K}$, Eq. (54) agrees within max relative error $5.60 \times 10^{-5} < 1.5 \times 10^{-4}$.
  - $P_{\text{sat,IAPWS}}(T_v) = 10^6 \cdot \texttt{iapws.iapws97.\_PSat\_T(T\_v)}\;[\text{Pa}]$.
- **Frozen 8-Term (Degree-7) Chebyshev→Horner $\ln P_{\text{sat},w}(T_v)$ Polynomial on $[275.15, 410.15]\text{ K}$:**
  With normalized variable $u = \frac{2\,T_v - (275.15 + 410.15)}{410.15 - 275.15} = \frac{2\,T_v - 685.30}{135.0} \in [-1, 1]$:
  $$P_{\text{sat},w}(T_v) = \exp\!\left(\sum_{k=0}^{7} c_k\,u^k\right) \quad [\text{Pa}]$$
  The exact `Float64` coefficients below (frozen identically in `src/tribikos/schemas.py` as `LN_PSAT_HORNER_COEFFS` and in `src/mojo/tribikos_kernels.mojo`) achieve a verified **exponentiated pressure** max relative error of **$4.906 \times 10^{-7} < 10^{-6}$** across $20,001$ uniform points on $[275.15, 410.15]\text{ K}$:

| Term | Exact `Float64` Coefficient (`LN_PSAT_HORNER_COEFFS`) |
| :---: | :--- |
| $c_0$ | `1.03265330816270158e+01` |
| $c_1$ | `2.92914769223448390e+00` |
| $c_2$ | `-6.61506004622161803e-01` |
| $c_3$ | `1.41430981071319017e-01` |
| $c_4$ | `-2.75661347071012412e-02` |
| $c_5$ | `5.49181551968302983e-03` |
| $c_6$ | `-1.43953289721565603e-03` |
| $c_7$ | `3.52555317306269044e-04` |

---

## 3. Retrograde Mineral Scaling Boundaries ($\text{CaCO}_3$ & $\text{CaSO}_4$)

Let Concentration Factor be $CF = s / 0.035$ (clamped to $CF \ge 0.5$ in log evaluations).
*Model Scope & Provenance Note:* The logarithmic $\text{CaSO}_4$ equations below are **Level-1 parametric heuristic fits inspired by Standiford–Badger seawater solubility trends**, serving as baseline parametric design envelopes rather than calibrated site-specific carbon-slurry nucleation kinetics.

1. **Alkaline Scale Advisory ($\text{CaCO}_3 / \text{Mg(OH)}_2$):**
   Tracked as an **independent boolean advisory** (`alkaline_scale_advisory: bool`), distinct from the $\text{CaSO}_4$ margin status enum below, flagged whenever untreated seawater exceeds:
   $$T_{\text{crit,alk}} = 353.15\text{ K} \quad (80.0^\circ\text{C})$$
   *(For example, `TV-SW-1E` at $88.0^\circ\text{C}, CF = 2.00$ passes the Stage-1 volumetric $\text{CaSO}_4$ margin check as `SAFE` while simultaneously raising `alkaline_scale_advisory = True`.)*

2. **Calcium Sulfate ($\text{CaSO}_4$) Retrograde Phase Envelope:**
   Model the two controlling precipitation branches (Level-1 parametric heuristic fits inspired by **Standiford–Badger seawater $\text{CaSO}_4$ solubility trends** over $CF \in [0.8, 3.5]$):
   - **Kinetic Hemihydrate Branch ($\text{CaSO}_4 \cdot \frac{1}{2}\text{H}_2\text{O}$ — governs short-residence-time Volumetric Carbon-Seeded Stage 1):**
     $$T_{C,\text{hemi}}(CF) = 122.0 - 38.0\,\ln(CF) - 6.0\,[\ln(CF)]^2 \quad [^{\circ}\text{C}]$$
   - **Equilibrium Gypsum Dihydrate Branch ($\text{CaSO}_4 \cdot 2\text{H}_2\text{O}$ — governs solid opaque metal evaporator walls in Stages $2 \dots N$):**
     $$T_{C,\text{gypsum}}(CF) = 152.0 - 98.0\,\ln(CF) \quad [^{\circ}\text{C}]$$
   - **Composite Metallic-Wall Critical Limit:**
     $$T_{C,\text{crit,CaSO4}}(CF) = \min\Big(T_{C,\text{hemi}}(CF),\; T_{C,\text{gypsum}}(CF)\Big)$$
     Solving $T_{C,\text{hemi}}(CF) = T_{C,\text{gypsum}}(CF)$ yields $(\ln CF)^2 - 10\ln CF + 5 = 0$, whose exact physical crossover root is:
     $$CF_{\text{cross}} = \exp(5 - 2\sqrt{5}) = 1.695307338425, \qquad T_{C,\text{cross}} = 100.26932359^\circ\text{C}$$
     For $CF < CF_{\text{cross}}$, $T_{C,\text{hemi}} < T_{C,\text{gypsum}}$; for $CF > CF_{\text{cross}}$, $T_{C,\text{gypsum}} < T_{C,\text{hemi}}$.

3. **Scaling Margin Metric:**
   - For Stage 1 (Volumetric): $\Delta T_{\text{margin},1} = \big(T_{C,\text{hemi}}(CF_1) + 273.15\big) - T_{K,1}$
   - For Metallic Stages $i \in \{2 \dots N\}$: $\Delta T_{\text{margin},i} = \big(T_{C,\text{crit,CaSO4}}(CF_i) + 273.15\big) - T_{K,i}$
   - System status: `SAFE` if $\min_i \Delta T_{\text{margin},i} > 3.0\text{ K}$; `WARNING` if $\in [0.0, 3.0]\text{ K}$; `CRITICAL_GYPSUM_SCALE` if $< 0.0\text{ K}$.

---

## 4. Coupled Multi-Physics Sub-Model Equations

### 4.1 Module A — Solar Geometry, Wave-Pitch Dynamics & Etendue Optical Capture
- **Conservative 2D Meridional Etendue Limit:** For concentration ratio $C \in [1.0, 15.0]$, the acceptance half-angle in the pitch plane is modeled by the conservative 2D meridional (linear Fresnel groove) bound:
  $$\theta_{\text{accept}}(C) = \arcsin\left(\frac{1}{C}\right)$$
  *(Note: An ideal 3D rotationally symmetric concentrator obeys $\arcsin(1/\sqrt{C})$; Tribikos locks the stricter 2D pitch-plane bound $\arcsin(1/C)$ so wave-tilt vulnerability is never underestimated.)*
- **Deterministic Diurnal Solar Trajectory:** Given latitude $\phi_{\text{lat}}\;[\text{rad}]$, day of year $d_{\text{year}} \in [1, 365]$, and local solar time $t \in [0, 86400]\text{ s}$:
  $$\delta = 0.40927971\,\sin\!\left(\frac{2\pi(284 + d_{\text{year}})}{365}\right), \qquad \omega(t) = \frac{2\pi}{86400}(t - 43200)$$
  $$\sin\alpha_{\text{sun}}(t) = \sin\phi_{\text{lat}}\sin\delta + \cos\phi_{\text{lat}}\cos\delta\cos\omega(t), \qquad \theta_z(t) = \frac{\pi}{2} - \arcsin\!\big(\operatorname{clamp}(\sin\alpha_{\text{sun}}(t), -1, 1)\big)$$
  The horizontal aperture projection factor is strictly clamped at the horizon so nighttime/below-horizon rays contribute zero flux:
  $$\cos\theta_{\text{inc}}(t) = \max\big(0.0,\; \sin\alpha_{\text{sun}}(t)\big)$$
  Diurnal irradiance profiles scale peak forcing smoothly across daylight hours ($\sin\alpha_{\text{sun}}(t) > 0$):
  $$\text{DNI}(t) = \text{DNI}_{\text{peak}} \cdot \max(0.0, \sin\alpha_{\text{sun}}(t))^{0.35} \cdot \mathbb{I}[\sin\alpha_{\text{sun}}(t) > 0], \qquad \text{DHI}(t) = \text{DHI}_{\text{peak}} \cdot \cos\theta_{\text{inc}}(t)$$
- **Optical Tracking Mode (`optical_tracking_mode`):**
  - `0` (`"diurnal_tracking"`, *Idealized diurnal tracking* — default active/ballast-trimmed faceted dome): optical axis tracks slow solar zenith $\theta_z(t)$ while still pitching with waves and projecting the collector aperture horizontally via $\cos\theta_{\text{inc}}(t)$, so slow pointing bias is $\theta_{\text{bias}}(t) = 0$ and instantaneous off-axis error is purely wave pitch $\theta_{\text{err}}(t) = \theta_{\text{tilt}}(t)$.
  - `1` (`"fixed_zenith"`, stationary vertical optical axis): optical axis remains fixed along vertical zenith, so slow pointing bias is $\theta_{\text{bias}}(t) = \theta_z(t)$ and off-axis error is $\theta_{\text{err}}(t) = \theta_z(t) + \theta_{\text{tilt}}(t)$.
- **Spar Wave-Pitch Transfer Function (Default Analytical ROM):**
  Given Significant Wave Height $H_s$ ($\text{m}$), Peak Period $T_p$ ($\text{s}$), deep-water wavelength $\lambda = \frac{g T_p^2}{2\pi}$, maximum surface wave slope $\theta_{\text{wave}} = \arctan\left(\frac{\pi H_s}{\lambda}\right)$, natural spar pitch period $T_{n,\text{pitch}}$ (default $14.0\text{ s}$), and dimensionless spar damping ratio $\zeta \in [0.05, 0.80]$:
  $$\text{RAO}_{\text{pitch}}(T_p, \zeta) = \frac{1}{\sqrt{\left[1 - (T_{n,\text{pitch}} / T_p)^2\right]^2 + \left[2\,\zeta\,(T_{n,\text{pitch}} / T_p)\right]^2}}, \qquad \Theta_{\max} = \theta_{\text{wave}} \cdot \text{RAO}_{\text{pitch}}$$
  *(Or reads directly from `rom_hydrodynamics.json` when loaded.)*
- **Instantaneous Beam Angular Capture Efficiency ($\eta_{\text{capture}}$):**
  Model finite solar disk + facet dispersion as a Gaussian ray bundle of angular standard deviation $\sigma_{\text{beam}} \in [0.005, 0.25]\text{ rad}$ (default `0.020 rad` / `1.146°`; the lower bound `0.005 rad` is a modeling domain choice—note that the solar disk angular radius $\approx 0.00465\text{ rad}$ and the Gaussian beam standard deviation $\sigma_{\text{beam}}$ are distinct physical quantities).
  - *Analytical closed form (Python V&V oracle):*
    $$\eta_{\text{capture}}(\theta_{\text{err}}, C) = \frac{1}{2}\left[\operatorname{erf}\left(\frac{\theta_{\text{accept}}(C) - |\theta_{\text{err}}|}{\sqrt{2}\,\sigma_{\text{beam}}}\right) + \operatorname{erf}\left(\frac{\theta_{\text{accept}}(C) + |\theta_{\text{err}}|}{\sqrt{2}\,\sigma_{\text{beam}}}\right)\right]$$
  - *Mojo SIMD Clipped Midpoint Ray Quadrature (`integrate_wave_optics_mojo`):* Integrate the unit normal PDF directly over the clipped acceptance window $[z_{\text{lo}}, z_{\text{hi}}] = \big[\max(-8.0,\; (-\theta_{\text{accept}} - |\theta_{\text{err}}|)/\sigma_{\text{beam}}),\; \min(8.0,\; (\theta_{\text{accept}} - |\theta_{\text{err}}|)/\sigma_{\text{beam}})\big]$ using $M = 256$ uniform midpoint rays vectorized across 4-wide `SIMD[DType.float64, 4]` AVX2 lanes (returning `0.0` when $z_{\text{hi}} \le z_{\text{lo}}$):
    $$\eta_{\text{quad}}(\theta_{\text{err}}, C) = \frac{\Delta z}{\sqrt{2\pi}} \sum_{m=0}^{255} \exp\!\left(-\frac{1}{2} z_m^2\right), \quad \Delta z = \frac{z_{\text{hi}} - z_{\text{lo}}}{256}, \quad z_m = z_{\text{lo}} + (m + 0.5)\Delta z$$
    *(Verified sample-specific max absolute error $5.72 \times 10^{-6} \ll 10^{-4}$ across `TV-OPT-2A..2D` without the step-cutoff oscillation of Gauss-Hermite quadrature.)*
- **Wave-Cycle Homogenization (Eliminating Diurnal Sampling Aliasing):**
  Because ocean wave periods $T_p \in [4, 16]\text{ s}$ are two orders of magnitude faster than Stage-1 thermal inertia ($\tau_{\text{th}} \sim 10^3\text{ s}$) and would alias if sampled pointwise at $\Delta t = 60\text{ s}$ (e.g., $60\text{ s} / 10\text{ s} = 6$ exact cycles), diurnal runs evaluate the **256-point uniform midpoint wave-phase-averaged capture efficiency** ($N_\varphi = 256$, `WAVE_PHASE_QUADRATURE_POINTS`):
  $$\bar{\eta}_{\text{capture}}(\Theta_{\max}, \theta_{\text{bias}}, C) = \frac{1}{256}\sum_{k=0}^{255} \eta_{\text{capture}}\!\left(\theta_{\text{bias}} + \Theta_{\max}\sin\!\left(-\frac{\pi}{2} + \frac{(k + 0.5)\pi}{256}\right),\; C\right)$$
  *(On a 2,305-point sample of worst-case corners and dense off-axis stress points spanning $C \in [1.0, 15.0]$, $\Theta_{\max} \in [0.0, 0.785]\text{ rad}$, $\theta_{\text{bias}} \in [0.0, \pi/2]$, and $\sigma_{\text{beam}} \in [0.005, 0.25]\text{ rad}$, the sample-specific max absolute error vs. a 4,096-point reference is **$8.02 \times 10^{-6} \ll 10^{-4}$**, whereas 16 points incurred `5.16e-2` error on that sample; other narrow-beam corners such as $C = 14.3455, \Theta_{\max} = 0.785\text{ rad}, \theta_{\text{bias}} = 0, \sigma_{\text{beam}} = 0.005\text{ rad}$ differ by $\approx 1.17 \times 10^{-5}$, still well within the $10^{-4}$ tolerance. Across a 24-hour stationary sea-state window $(H_s, T_p, \zeta)$, $\Theta_{\max}$ is constant via `ParamIdx.THETA_MAX_RAD`; in `DIURNAL_TRACKING` mode [`mode = 0`, $\theta_{\text{bias}} = 0$], $\bar{\eta}_{\text{capture}}(\Theta_{\max}, 0, C)$ is constant over the entire day and evaluated **once per concentration** prior to time stepping.)*
  Meanwhile `integrate_wave_optics_mojo` evaluates instantaneous $\eta_{\text{capture}}(\theta_{\text{err}}, C)$ across arbitrary tilt time series for optical diagnostics and wave-tilt sensitivity plots.
- **Net Absorbed Thermal Power in Stage 1 ($\dot{Q}_{\text{solar}}$):**
  $$\dot{Q}_{\text{solar}}(t) = A_{\text{ap}} \cdot \tau_{\text{clean}} \cdot \tau_{\text{spray}} \cdot \alpha_{\text{vol}} \left[ \text{DNI}(t) \cos\theta_{\text{inc}}(t) \, \bar{\eta}_{\text{capture}}\big(\Theta_{\max}, \theta_{\text{bias}}(t), C\big) + \frac{\text{DHI}(t)}{C} \right]$$
  *(Defaults: quartz/dome clean transmittance $\tau_{\text{clean}} = 0.92$, volumetric carbon-seeded absorptance $\alpha_{\text{vol}} = 0.96$, spray fouling factor $\tau_{\text{spray}} \in [0.50, 1.00]$.)*

### 4.2 Module B — Conservative Stage-1 Dynamic Volumetric Boiler ODE
Integrate the **extensive conserved state vector** $\mathbf{y}(t) = \big[M_{\text{salt},1}(t),\; H_1(t)\big]^T$ for the Stage-1 control volume of constant liquid holdup mass $M_1\;[\text{kg}]$, where $M_{\text{salt},1} = M_1 s_1\;[\text{kg}_{\text{salt}}]$ and instantaneous salinity is $s_1 = M_{\text{salt},1} / M_1$:

1. **Extensive Salt Mass Balance:**
   $$\frac{dM_{\text{salt},1}}{dt} = \dot{m}_{f}\,s_{\text{sea}} - \dot{m}_{b,1}\,s_1$$
2. **Extensive Total Enthalpy Balance:**
   $$\frac{dH_1}{dt} = \dot{Q}_{\text{solar}}(t) - \dot{Q}_{\text{loss},1}(T_{K,1}, C) + \dot{m}_f\,h_{\text{sw}}(T_{K,\text{feed}}, s_{\text{sea}}) - \dot{m}_{d,1}\,h_v(T_{K,1}, T_{v,1}) - \dot{m}_{b,1}\,h_{\text{sw}}(T_{K,1}, s_1)$$
   where $T_{K,1}$ is recovered at every sub-step from $H_1 = M_1\,h_{\text{sw}}(T_{K,1}, s_1)$ via safeguarded Newton-bisection ($\partial h_{\text{sw}}/\partial T_K \equiv c_{p,\text{sw}}$) with a roundoff-aware stopping threshold $\max\big(5.0 \times 10^{-13}\text{ K},\; 8\,\operatorname{ulp}(\max(|T_K|, 273.15))\big)$ (achieving $< 10^{-12}\text{ K}$ accuracy in 2–4 iterations without 2-ULP IEEE-754 limit cycles), and $T_{K,\text{feed}} = T_{K,\text{sea}}$ unless a preheater model is enabled.
3. **Geometry-Coupled Receiver Heat Loss ($\dot{Q}_{\text{loss},1}$):**
   Higher optical concentration $C$ shrinks the hot quartz receiver aperture area $A_{\text{abs}}(C) = A_{\text{ap}} / C$, creating the true physical trade-off between reduced thermal loss and narrower angular wave-tilt acceptance:
   $$\dot{Q}_{\text{loss},1}(T_{K,1}, C) = \left(U_{\text{win}}\,\frac{A_{\text{ap}}}{C} + (UA)_{\text{shell}}\right)\max\big(0.0,\; T_{K,1} - T_{K,\text{amb}}\big)$$
   *(Locked defaults: receiver window loss coefficient $U_{\text{win}} = 6.0\text{ W/(m}^2\cdot\text{K)}$, insulated boiler shell conductance $(UA)_{\text{shell}} = 0.80\text{ W/K}$, ambient air temperature $T_{K,\text{amb}} = T_{K,\text{sea}}$; both loss terms set to `0.0` in `TV-LIM-3A`.)*
4. **Proportional Total-Recovery Feed Law:**
   Given target overall recovery ratio $R_w \in [0.10, 0.65]$ and total cascade vapor generation $\dot{m}_{d,\text{total}} = \sum_{i=1}^{N} \dot{m}_{d,i}$:
   $$\dot{m}_f = \frac{\dot{m}_{d,\text{total}}}{R_w}, \qquad \dot{m}_{b,1} = \dot{m}_f - \dot{m}_{d,1}, \qquad \dot{m}_{b,i} = \dot{m}_{b,i-1} - \dot{m}_{d,i}\quad (i = 2 \dots N)$$
   - During dormant or BPE-choked periods ($\dot{m}_{d,\text{total}} = 0$), $\dot{m}_f = 0$ and $\dot{m}_{b,1\dots N} = 0$, conserving Stage-1 holdup $M_1$ with zero artificial clipping loss while solar input warms Stage 1 sensibly.
   - During active boiling ($\dot{m}_{d,\text{total}} > 0$), $\dot{m}_{b,N} = \dot{m}_f - \dot{m}_{d,\text{total}} = \dot{m}_{d,\text{total}}(1 - R_w)/R_w > 0$, guaranteeing $\dot{m}_{b,i} \ge \dot{m}_{b,N} > 0$ for every stage $i = 1 \dots N$.

### 4.3 Module C — $N$-Stage Forward-Feed Opaque MED Cascade, Feasibility & Whole-System Conservation
At each quasi-steady cascade evaluation given Stage-1 state $(T_{K,1}, s_1)$:
- **Activation & Feasibility Contract (No Arbitrary Deadband):**
  - If $T_{K,1} \le T_{K,\text{sea}} + \text{BPE}(T_{K,1}, s_1)$ (i.e., $T_{v,1} \le T_{K,\text{sea}}$) or no strictly monotonic positive-flux solution ($T_{v,i-1} > T_{K,i}$ for $i = 2 \dots N$, $T_{v,N} > T_{K,\text{sea}}$, $\dot{m}_{d,i} > 0$) exists due to cumulative $\sum \text{BPE}_i$ choking, return $\dot{m}_{d,1\dots N} = 0$, $\dot{m}_f = \dot{m}_{b,1\dots N} = 0$, $\dot{Q}_{\text{hull}} = 0$, and status code **`1` (`DORMANT_OR_BPE_CHOKED`)**.
  - If any stage temperature or salinity exits the valid correlation domain ($T_{K,i} \notin [278.15, 408.15]\text{ K}$ or $s_i \notin [0.0, 0.120]\text{ kg/kg}$) or nonlinear root-finding fails to converge on an otherwise feasible thermal span, return status code **`-1` (`INFEASIBLE_OR_NONCONVERGED`)** and propagate a hard numerical fault alert to the caller/UI.
  - **Time-Integration Stability & Per-Step Verification Guardrails:** To preserve numerical stability across high-power / small-holdup operating corners (e.g., large $A_{\text{ap}}$ with $M_1 = 1.0\text{ kg}$), fixed-step diurnal integrators MUST advance using internal substeps of $\Delta t_{\text{sub}} \le 10.0\text{ s}$ (or adaptive RK45 error control matching `rtol=1e-7, atol=1e-9`). Milestone 2 V&V tests MUST verify per-step active-stage mass/salt conservation ($< 10^{-6}$) and strict temperature monotonicity ($T_{K,1} > T_{K,2} > \dots > T_{K,N} > T_{K,\text{sea}}$) on every active step in addition to integrated 24-hour residuals.
  - **Whole-Run Status Aggregation Precedence & Continuous Accepted-Trajectory Extrema (24-Hour Diurnal Integration):** Time-series channels (`TelemetryChannelIdx[0..7]`) report instantaneous pointwise values at the sampled output grid `time_s[k]` (with latched `-1.0` in `STEP_STATUS_CODE` once an interval faults). Run-wide summary extrema (`T_K_1_PEAK`, `S_MAX_KG_KG`, `MIN_SCALING_MARGIN_K`, `STAGE_MIN_SCALING_MARGIN_K`) and whole-run activity (`SOLVER_STATUS_CODE`, the integer return value of `solve_diurnal_med_mojo`, and `SweepPlaneIdx.CELL_STATUS_CODE`) are tracked across the **continuous accepted ODE trajectory** (all output samples `time_s[k]`, all accepted internal substeps, and dense/Hermite interior evaluation points including refined local extrema, strictly excluding unaccepted/rejected RK trial stages) using strict precedence:
    1. **`-1` (`INFEASIBLE_OR_NONCONVERGED`)** if **any** accepted trajectory point or output sample faults (`-1`);
    2. else **`0` (`OK`)** if **at least one** accepted trajectory point is active (`0`) or integrated freshwater yield satisfies $M_{d,\text{total}} > 0$;
    3. else **`1` (`DORMANT_OR_BPE_CHOKED`)** if the entire accepted trajectory remains dormant/choked (`1`) with zero yield.
- **Coupled Inter-Stage Equations ($i = 2 \dots N$):**
  Each opaque metal wall has area $A_{\text{wall}}$ and condensation-mode heat-transfer coefficient $U_{\text{wall}} = 2,200\text{ W/(m}^2\cdot\text{K)}$ (*Filmwise*) or $5,200\text{ W/(m}^2\cdot\text{K)}$ (*Hydrophobic Dropwise*):
  1. **Condensing Heat Flux from Stage $i-1$ Vapor:**
     $$\dot{Q}_{\text{wall},i} = \dot{m}_{d,i-1} \Big[ h_v(T_{K,i-1}, T_{v,i-1}) - h_{f,w}(T_{v,i-1}) \Big] = U_{\text{wall}}\,A_{\text{wall}}\,\big(T_{v,i-1} - T_{K,i}\big)$$
     Effective driving force: $\Delta T_{\text{eff},i} = (T_{K,i-1} - T_{K,i}) - \text{BPE}_{i-1} > 0$.
  2. **Stage $i$ Combined Boiling + Brine-Flash Enthalpy & Salt Balance:**
     $$\dot{m}_{b,i-1}\,h_{\text{sw}}(T_{K,i-1}, s_{i-1}) + \dot{Q}_{\text{wall},i} = \dot{m}_{d,i}\,h_v(T_{K,i}, T_{v,i}) + \dot{m}_{b,i}\,h_{\text{sw}}(T_{K,i}, s_i)$$
     $$\dot{m}_{b,i} = \dot{m}_{b,i-1} - \dot{m}_{d,i}, \qquad s_i = s_{i-1} \frac{\dot{m}_{b,i-1}}{\dot{m}_{b,i}}$$
- **Submerged Opaque Hull Condenser (Final Boundary Condition):**
  Stage-$N$ vapor condenses at $T_{v,N} = T_{K,N} - \text{BPE}_N$ against submerged seawater-cooled fins of area $A_{\text{hull}}$ and wave-assisted conductance $U_{\text{hull}}(H_s, T_p) = U_{\text{hull},0} + k_{\text{wave}} \left(\frac{\pi H_s}{T_p}\right)^{0.8}$ (defaults $U_{\text{hull},0} = 2,500\text{ W/(m}^2\cdot\text{K)}$, $k_{\text{wave}} = 1,200\text{ W/(m}^2\cdot\text{K}\cdot(\text{m/s})^{0.8})$):
  $$\dot{Q}_{\text{hull}} = \dot{m}_{d,N} \Big[ h_v(T_{K,N}, T_{v,N}) - h_{f,w}(T_{v,N}) \Big] = U_{\text{hull}}\,A_{\text{hull}}\,\big(T_{v,N} - T_{K,\text{sea}}\big)$$
- **Gain Output Ratio (GOR):**
  $$\text{GOR} = \frac{\left(\sum_{i=1}^{N} M_{d,i}\right) \cdot h_{fg,\text{ref}}}{\max\!\left(\int_{0}^{T} \dot{Q}_{\text{solar}}(t)\,dt,\; 1.0\right)}, \qquad h_{fg,\text{ref}} = 2,256,596.0\text{ J/kg}$$
- **Exact Whole-System 24-Hour Conservation Residuals ($T = 86400\text{ s}$):**
  Let $M_f = \int_0^T \dot{m}_f\,dt$, $M_d = \int_0^T \sum_{i=1}^N \dot{m}_{d,i}\,dt$, $M_{b,N} = \int_0^T \dot{m}_{b,N}\,dt$, $\Delta M_{\text{salt},1} = M_{\text{salt},1}(T) - M_{\text{salt},1}(0)$, and $\Delta H_1 = H_1(T) - H_1(0)$. Define:
  1. **Water Mass Residual ($< 10^{-6}$):**
     $$\varepsilon_{\text{mass}} = \frac{\big|M_f - (M_d + M_{b,N})\big|}{\max(M_f,\; M_1,\; 1.0)}$$
  2. **Salt Mass Residual ($< 10^{-6}$):**
     $$\varepsilon_{\text{salt}} = \frac{\left|\int_0^T \dot{m}_f s_{\text{sea}}\,dt - \int_0^T \dot{m}_{b,N} s_N\,dt - \Delta M_{\text{salt},1}\right|}{\max\!\left(\int_0^T \dot{m}_f s_{\text{sea}}\,dt,\; M_1 s_{\text{sea}},\; 10^{-3}\right)}$$
  3. **Whole-System First-Law Energy Residual ($< 10^{-5}$):**
     $$E_{\text{in}} = \int_0^T \Big[\dot{Q}_{\text{solar}} + \dot{m}_f h_{\text{sw}}(T_{K,\text{feed}}, s_{\text{sea}})\Big]\,dt$$
     $$E_{\text{out}} = \int_0^T \left[\sum_{i=1}^{N}\dot{m}_{d,i} h_{f,w}(T_{v,i}) + \dot{m}_{b,N} h_{\text{sw}}(T_{K,N}, s_N) + \dot{Q}_{\text{loss},1} + \dot{Q}_{\text{hull}}\right]\,dt$$
     $$\varepsilon_{\text{energy}} = \frac{\big|E_{\text{in}} - E_{\text{out}} - \Delta H_1\big|}{\max\!\left(\int_0^T \dot{Q}_{\text{solar}}\,dt,\; E_{\text{in}},\; 1.0\right)}$$
  *(Note: Internal condensing fluxes $\dot{Q}_{\text{wall},i}$ cancel identically when summing Stage $1 \dots N$ control volumes, and the positive `max(...)` denominators prevent division by zero on zero-yield or overcast runs.)*

### 4.4 Energy & Exergy Loss Accounting and Per-Stage Snapshot Contract (Tabs 2 & 3)
To power the Stage Cascade Waterfall (Tab 2) and Exergy Losses breakdown (Tab 3) identically across Python and Mojo without redundant post-hoc re-solves:

1. **Deterministic Peak-Production Stage Snapshot ($k_{\text{peak}}$):**
   - Define the snapshot step index:
     $$k_{\text{peak}} = \begin{cases} \arg\max_{0 \le k < K} \dot{m}_{d,\text{total}}(t_k) & \text{if } \max_{k} \dot{m}_{d,\text{total}}(t_k) > 0 \\ \arg\max_{0 \le k < K} T_{K,1}(t_k) & \text{otherwise (dormant/choked run)} \end{cases}$$
     breaking ties by selecting the smallest index $k$.
   - For each active stage $i \in \{1 \dots N\}$, report sampled peak-production snapshot values at $t_{k_{\text{peak}}}$: $T_{K,i}(t_{k_{\text{peak}}})$, $T_{v,i}(t_{k_{\text{peak}}}) = T_{K,i} - \text{BPE}_i$, $\text{BPE}_i(t_{k_{\text{peak}}})$, $s_i(t_{k_{\text{peak}}})$, plus the 24-hour integrated stage distillate yield $M_{d,i} = \int_0^{T_{\text{day}}} \dot{m}_{d,i}(t)\,dt\;[\text{kg}]$ and the minimum stage scaling margin $\Delta T_{\text{margin},i,\min}$ tracked across the continuous accepted trajectory (all accepted steps/interior points for Stage 1; active accepted steps/interior points for Stages $2 \dots N$; if Stages $2 \dots N$ never activate during a dormant run, set $T_{K,2\dots N} = T_{K,\text{sea}}$, $s_{2\dots N} = s_{\text{sea}}$ and evaluate $\Delta T_{\text{margin},i}$ at $t_{k_{\text{peak}}}$). Unused stage slots $i > N$ in native FFI arrays (`stage_idx in [N, 11]`) MUST be strictly zero-padded (`0.0`).
2. **Closed First-Law Solar & Thermal Energy Split ($T_{\text{day}} = 86400\text{ s}$):**
   - Raw incident solar energy on the aperture:
     $$E_{\text{ap,inc}} = A_{\text{ap}} \int_0^{T_{\text{day}}} \Big[\text{DNI}(t)\cos\theta_{\text{inc}}(t) + \text{DHI}(t)\Big]\,dt \quad [\text{J}]$$
   - Optical transmittance, diffuse rejection, fouling, and wave-tilt spill loss:
     $$E_{\text{loss,opt}} = E_{\text{ap,inc}} - Q_{\text{solar,total}} \quad [\text{J}]$$
   - Exact closed thermal allocation of absorbed solar energy $Q_{\text{solar,total}}$:
     $$Q_{\text{solar,total}} = Q_{\text{loss},1,\text{total}} + Q_{\text{hull,total}} + \Delta H_{\text{streams,net}} + \Delta H_1$$
     where $Q_{\text{loss},1,\text{total}} = \int_0^{T_{\text{day}}} \dot{Q}_{\text{loss},1}\,dt$ (`Q_LOSS_1_TOTAL_J`), $Q_{\text{hull,total}} = \int_0^{T_{\text{day}}} \dot{Q}_{\text{hull}}\,dt$ (`Q_HULL_TOTAL_J`), and $\Delta H_{\text{streams,net}} = \int_0^{T_{\text{day}}}\big[\sum_{i=1}^N \dot{m}_{d,i} h_{f,w}(T_{v,i}) + \dot{m}_{b,N} h_{\text{sw}}(T_{K,N}, s_N) - \dot{m}_f h_{\text{sw}}(T_{K,\text{feed}}, s_{\text{sea}})\big]\,dt$.
3. **Second-Law Reference Diagnostics (Dead State $T_0 = T_{K,\text{sea}}, s_0 = s_{\text{sea}}$):**
   Because this Level-1 model tracks Stage-1 extensive enthalpy and salt holdup without resolving full chemical-potential exergy of transient internal storage or exiting liquid streams, Second-Law telemetry reports **exact, explicitly scoped reference diagnostics** rather than claiming an unclosed exergy-destruction closure:
   - Thermal exergy delivered to Stage 1 (`EXERGY_THERMAL_IN_TOTAL_J`):
     $$\Xi_{\text{in}} = \int_0^{T_{\text{day}}} \dot{Q}_{\text{solar}}(t)\,\max\!\left(0.0,\; 1.0 - \frac{T_{K,\text{sea}}}{T_{K,1}(t)}\right)dt \quad [\text{J}]$$
   - Stage-1 receiver heat-loss exergy:
     $$\Xi_{\text{loss},1} = \int_0^{T_{\text{day}}} \dot{Q}_{\text{loss},1}(t)\,\max\!\left(0.0,\; 1.0 - \frac{T_{K,\text{sea}}}{T_{K,1}(t)}\right)dt \quad [\text{J}]$$
   - Steady-recovery reversible isothermal minimum separation benchmark $W_{\text{rev,bench}} = M_{d,\text{total}}\,w_{\min,\text{sep}}(T_{K,\text{sea}}, s_{\text{sea}}, R_w)$, where $w_{\min,\text{sep}}$ is integrated analytically from the Sharqawy $\text{BPE}$ Clausius–Clapeyron relation $\frac{h_{fg,w}(T_{K,\text{sea}})}{T_{K,\text{sea}}}\,\frac{1}{R_w}\int_0^{R_w}\text{BPE}\!\left(T_{K,\text{sea}}, \frac{s_{\text{sea}}}{1 - r}\right)dr$:
     $$w_{\min,\text{sep}}(T_{K,\text{sea}}, s_{\text{sea}}, R_w) = \frac{h_{fg,w}(T_{K,\text{sea}})}{T_{K,\text{sea}}}\left[\frac{A(T_{C,\text{sea}})\,s_{\text{sea}}^2}{1 - R_w} + B(T_{C,\text{sea}})\,s_{\text{sea}}\,\frac{-\ln(1 - R_w)}{R_w}\right] \quad [\text{J/kg}]$$
     *(Reference checkpoints: $3,423.44\text{ J/kg}$ [$0.9493\text{ kWh/m}^3$] at $20.0^\circ\text{C}, s_{\text{sea}}=0.035, R_w=0.45$; $3,664.20\text{ J/kg}$ [$1.0160\text{ kWh/m}^3$] at $25.0^\circ\text{C}, s_{\text{sea}}=0.035, R_w=0.50$.)*
   - **Signed Unallocated Second-Law Remainder (NOT pure exergy destruction, NO `max(0, ...)` clamp):**
     $$\Xi_{\text{unalloc}} = \Xi_{\text{in}} - \Xi_{\text{loss},1} - W_{\text{rev,bench}} \quad [\text{J}]$$
     $\Xi_{\text{unalloc}}$ explicitly lumps internal cascade/condenser irreversibility, warm distillate and brine exit stream exergy, and transient Stage-1 stored thermal + chemical exergy change $\Delta B_1$ (verified by `TV-LIM-3D`, where idle sub-threshold warming stores $\Xi_{\text{in}} = B_{\text{stored}} = 3.27244\text{ J}$ with zero destruction).

---

## 5. Ground-Truth Numerical Test Vectors (Mandatory `pytest` Assertions)

The **Physics & Mojo FFI Critic** must verify that `tests/test_physics_vv.py` (Milestone 2) and `tests/test_mojo_parity.py` (Milestone 2.5) assert these exact values within the stated tolerances.

### 5.1 Vector Suite 1: Seawater Correlations & Dual-Surface Scaling Thresholds (`rtol = 1e-5`)

| Test ID | Surface Tested | $T_C$ ($^\circ\text{C}$) | $T_K$ ($\text{K}$) | $s$ ($\text{kg/kg}$) | $CF$ | $\text{BPE}$ ($\text{K}$) | $c_{p,\text{sw}}$ ($\text{J/kg}\cdot\text{K}$) | $\rho_{\text{sw}}$ ($\text{kg/m}^3$) | $h_{fg,w}$ ($\text{J/kg}$) | $T_{C,\text{crit}}$ ($^\circ\text{C}$) | Scaling Margin ($\text{K}$) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TV-SW-1A`** | Volumetric (Stage 1) | `25.0` | `298.15` | `0.0350` | `1.00` | `0.30932948` | `4000.77207415` | `1023.56156187` | `2441807.64453125` | `122.00000000` (Hemi) | `+97.00000000` | `SAFE` |
| **`TV-SW-1B`** | Metallic Wall (2..N) | `60.0` | `333.15` | `0.0525` | `1.50` | `0.63095248` | `3934.24847348` | `1021.84162875` | `2357804.39360000` | `105.60591417` (Hemi) | `+45.60591417` | `SAFE` |
| **`TV-SW-1C`** | Metallic Wall (2..N) | `100.0` | `373.15` | `0.0700` | `2.00` | `1.13923040` | `3882.52910420` | `1009.99620963` | `2256596.00000000` | `84.07157631` (Gypsum) | `-15.92842369` | `CRITICAL_GYPSUM_SCALE` |
| **`TV-SW-1D`** | Volumetric (Stage 1) | `110.0` | `383.15` | `0.0490` | `1.40` | `0.80073946` | `3988.74446541` | `987.31216929` | `2229821.42310000` | `108.53477361` (Hemi) | `-1.46522639` | `CRITICAL_GYPSUM_SCALE` |
| **`TV-SW-1E`** | Volumetric (Stage 1) | `88.0` | `361.15` | `0.0700` | `2.00` | `1.05919918` | `3873.20520147` | `1018.03088914` | `2287833.10893056` | `92.77768906` (Hemi) | `+4.77768906` | `SAFE` |
| **`TV-SW-1E`** | Metallic Wall (2..N) | `88.0` | `361.15` | `0.0700` | `2.00` | `1.05919918` | `3873.20520147` | `1018.03088914` | `2287833.10893056` | `84.07157631` (Gypsum) | `-3.92842369` | `CRITICAL_GYPSUM_SCALE` |

**Mandatory Phase-Crossover & Ordering Assertions:**
- Exact crossover root: $CF_{\text{cross}} = \exp(5 - 2\sqrt{5}) = 1.695307338425$ at $T_{C,\text{cross}} = 100.26932359^\circ\text{C}$. Assert $|T_{C,\text{hemi}}(CF_{\text{cross}}) - T_{C,\text{gypsum}}(CF_{\text{cross}})| < 10^{-10}\text{ K}$.
- Left of crossover ($CF = 1.60$): assert $T_{C,\text{hemi}}(1.60) = 102.81444162^\circ\text{C} < T_{C,\text{gypsum}}(1.60) = 105.93964433^\circ\text{C}$.
- Right of crossover ($CF = 1.80$): assert $T_{C,\text{gypsum}}(1.80) = 94.39690684^\circ\text{C} < T_{C,\text{hemi}}(1.80) = 97.59114775^\circ\text{C}$.
- `TV-SW-1D` knife-edge check: lowering $T_{K,1}$ from $383.15\text{ K}$ ($110.0^\circ\text{C}$) to $378.15\text{ K}$ ($105.0^\circ\text{C}$) at $CF = 1.40$ restores a $+3.53477361\text{ K}$ `SAFE` volumetric margin.

### 5.2 Vector Suite 2: 2D Meridional Etendue & Clipped Midpoint Ray Capture (`atol = 1e-4`, $\sigma_{\text{beam}} = 0.020\text{ rad}$)

| Test ID | Concentration $C$ | $\theta_{\text{accept}}$ ($\text{rad}$ / $\text{deg}$) | Off-Axis $\|\theta_{\text{err}}\|$ ($\text{rad}$ / $\text{deg}$) | Analytical $\eta_{\text{capture}}$ | 256-Ray Clipped Midpoint $\eta_{\text{quad}}$ | Physical Regime |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`TV-OPT-2A`** | `3.0` | `0.33983691` (`19.471°`) | `0.08726646` (`5.000°`) | `1.00000000` | `1.00000000` | Wide-angle 3x dome holds full lock in moderate swell |
| **`TV-OPT-2B`** | `6.0` | `0.16744808` (`9.594°`) | `0.16744808` (`9.594°`) | `0.50000000` | `0.50000000` | Exact half-power cliff ($|\theta_{\text{err}}| \equiv \theta_{\text{accept}}$) |
| **`TV-OPT-2C`** | `15.0` | `0.06671615` (`3.823°`) | `0.09500042` (`5.443°`) | `0.07864960` | `0.07864388` | $1\text{-}\sigma\sqrt{2}$ outside 15x cone ($\frac{1}{2}\operatorname{erfc}(1.0)$) |
| **`TV-OPT-2D`** | `15.0` | `0.06671615` (`3.823°`) | `0.13962634` (`8.000°`) | `0.00013343` | `0.00013341` | Severe over-focused focal spill in rough swell |

**`TV-OPT-2E` (High-Amplitude & Narrow-Beam Wave-Phase Quadrature Convergence, `atol = 1e-4` vs. 4,096-point reference; reported grid maxima in §4.1 are sample-specific and the $\sigma_{\text{beam}} \ge 0.005\text{ rad}$ floor is a modeling domain choice distinct from solar disk angular radius):**

| Test ID | Tracking Mode | $C$ | $\Theta_{\max}$ ($\text{rad}$) | $\theta_{\text{bias}}$ ($\text{rad}$) | $\sigma_{\text{beam}}$ ($\text{rad}$) | Converged $\bar{\eta}_{\text{capture}}$ (`N=4096`) | Physical Regime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`TV-OPT-2E-1`** | `diurnal_tracking` | `15.0` | `0.51302880` | `0.0000` | `0.020` | `0.08308828` | Resonant swell ($H_s=5\text{ m}, T_p=14\text{ s}, \zeta=0.05$) |
| **`TV-OPT-2E-2`** | `fixed_zenith` | `15.0` | `0.51302880` | `0.3500` | `0.020` | `0.11636878` | Off-axis zenith bias swept by resonant swell |
| **`TV-OPT-2E-3`** | `fixed_zenith` | `15.0` | `0.78500000` | `0.3500` | `0.005` | `0.06060889` | Worst-case narrow-beam / max-tilt domain corner |

### 5.3 Vector Suite 3: Thermodynamic Conservation, BPE Choking & Diurnal Parity

1. **`TV-LIM-3A` (Single-Stage Latent Ceiling — Prescribed-Temperature Stage-1 Control Volume):**
   - *Scope Note:* Evaluates the steady-state Stage-1 control-volume mass/salt/energy balance at prescribed $T_{K,1} = 373.15\text{ K}$ ($s_1 = s_{\text{feed}} / (1 - R_w) = 0.070\text{ kg/kg}$). Closing an end-to-end single-stage hull rejection to a $25.0^\circ\text{C}$ ($298.15\text{ K}$) sea requires $\dot{Q}_{\text{hull}} = 790.511761\text{ W}$ (i.e., $(UA)_{\text{hull}} = 10.702728\text{ W/K}$).
   - Inputs: $N = 1$, steady absorbed thermal power $\dot{Q}_{\text{net}} = 1000.0\text{ W}$ ($A_{\text{ap}} = 1.0\text{ m}^2$, losses disabled: $U_{\text{win}} = 0.0, (UA)_{\text{shell}} = 0.0$), feed at $T_{\text{feed}} = 298.15\text{ K}$ ($25.0^\circ\text{C}$), $s_{\text{feed}} = 0.035\text{ kg/kg}$, Recovery Ratio $R_w = \dot{m}_{d,1}/\dot{m}_f = 0.50$ ($s_1 = 0.070\text{ kg/kg}$).
   - Hard upper bound (regeneratively preheated $100^\circ\text{C}$ latent limit): $\dot{m}_{d,1} < \frac{1000.0}{2,256,596} \times 3600 = \mathbf{1.59532\text{ kg/hr/m}^2}$.
   - Exact unpreheated steady balance at $T_{K,1} = 373.15\text{ K}$ ($100.0^\circ\text{C}$, $T_{v,1} = 372.01076960\text{ K}$): $\dot{m}_{d,1} = \mathbf{1.25824941\text{ kg/hr/m}^2} \in [1.255,\; 1.270]\text{ kg/hr/m}^2$ and control-volume residual $|\dot{Q}_{\text{net}} + \dot{m}_f h_{\text{sw}}(T_{\text{feed}}, s_f) - \dot{m}_{d,1} h_v - \dot{m}_{b,1} h_{\text{sw}}(T_{K,1}, s_1)| / \dot{Q}_{\text{net}} < 10^{-10}$.

2. **`TV-LIM-3B` (BPE Cascade Choking & Sub-Threshold Shutdown Fixture):**
   - *Scope Note:* `TV-LIM-3B` evaluates the standalone Module C quasi-steady cascade solver at frozen instantaneous Stage-1 state $(T_{K,1} = 297.15\text{ K}, s_1 = 0.035\text{ kg/kg})$ (unlike `TV-LIM-3A`, which solves the steady-state Stage-1 salt balance $s_1 = s_{\text{feed}} / (1 - R_w) = 0.070\text{ kg/kg}$).
   - Frozen Cascade Geometry & State: $T_{K,\text{sea}} = 293.15\text{ K}$ ($20.0^\circ\text{C}$), $T_{K,1} = 297.15\text{ K}$ ($24.0^\circ\text{C}$, $\Delta T_{\text{total}} = 4.0\text{ K}$), Stage-1 brine $s_1 = 0.035\text{ kg/kg}$, $R_w = 0.50$, $A_{\text{wall}} = 1.0\text{ m}^2$, $U_{\text{wall}} = 5200.0\text{ W/(m}^2\cdot\text{K)}$, $A_{\text{hull}} = 2.0\text{ m}^2$, $U_{\text{hull}} = 3000.0\text{ W/(m}^2\cdot\text{K)}$.
   - Assert exact coupled solutions (`rtol = 1e-4`):
     - **$N = 3$ (Active):** `status = 0`, $\sum_{i=1}^3 \text{BPE}_i = 1.230283\text{ K} < 4.0\text{ K}$, $\dot{m}_{d,\text{total}} = 0.00615733\text{ kg/s}$ (`22.166392 kg/hr`), monotonic $T_K = [297.150000,\; 295.886520,\; 294.530527]\text{ K}$, terminal $s_3 = 0.058438\text{ kg/kg}$.
     - **$N = 9$ (Near-Choke Collapse):** `status = 0`, $\sum_{i=1}^9 \text{BPE}_i = 3.854983\text{ K} < 4.0\text{ K}$, $\dot{m}_{d,\text{total}} = 0.00031264\text{ kg/s}$ (`1.125495 kg/hr`, $>94\%$ yield collapse vs $N=3$).
     - **$N = 12$ (Thermodynamically Choked):** cumulative $\sum_{i=1}^{12} \text{BPE}_i > 4.0\text{ K}$ ($\approx 5.17\text{ K}$ along the concentrating brine path), so no monotonic positive-flux solution exists; assert $\dot{m}_{d,\text{total}} = 0.0\text{ kg/s}$ and `status = 1` (`DORMANT_OR_BPE_CHOKED`).
   - **Sub-Threshold Shutdown Check:** At $T_{K,1} = 293.35\text{ K}$ ($20.2^\circ\text{C}$), $s_1 = 0.035\text{ kg/kg}$, $T_{K,\text{sea}} = 293.15\text{ K}$: $\text{BPE}(293.35, 0.035) = 0.29777645\text{ K} \implies T_{v,1} = 293.05222355\text{ K} < T_{K,\text{sea}}$. Assert $\dot{m}_{d,1\dots N} = 0.0\text{ kg/s}$ and `status = 1` (`DORMANT_OR_BPE_CHOKED`) for all $N \in [1, 12]$.

3. **`TV-PAR-3C` (24-Hr Dynamic Diurnal Conservation, Step Convergence, Tracking Contrast & Mojo AVX2 Parity):**
   - **Frozen Diurnal Grid, Forcing Interpolation & Initial Conditions:** $t \in [0, 86400]\text{ s}$, $\Delta t = 60.0\text{ s}$ ($K = 1441$ samples); $T_{K,1}(0) = T_{K,\text{sea}}$, $s_1(0) = s_{\text{sea}} = 0.035\text{ kg/kg}$, $M_{\text{salt},1}(0) = M_1 s_{\text{sea}}$, $H_1(0) = M_1 h_{\text{sw}}(T_{K,\text{sea}}, s_{\text{sea}})$. All internal ODE substeps ($t + c_s \Delta t$ in both Python `solve_ivp` and Mojo RK4/RK45) MUST evaluate `(dni_w_m2, dhi_w_m2, solar_zenith_rad)` via **piecewise-linear interpolation on the discrete length-$K$ forcing arrays (`time_s`)**, guaranteeing identical forcing across FFI.
   - **Shared Compact Spar-Buoy Geometry Defaults (unless overridden by preset):** $A_{\text{ap}} = 2.0\text{ m}^2$, $A_{\text{wall}} = 0.020\text{ m}^2$ ($\sim 16\text{ cm}$ internal opaque stage bulkhead), $A_{\text{hull}} = 0.050\text{ m}^2$, $M_1 = 12.0\text{ kg}$, $R_w = 0.45$, $\tau_{\text{clean}} = 0.92$, $\alpha_{\text{vol}} = 0.96$, $\sigma_{\text{beam}} = 0.020\text{ rad}$, $T_{n,\text{pitch}} = 14.0\text{ s}$, $U_{\text{win}} = 6.0\text{ W/(m}^2\cdot\text{K)}$, $(UA)_{\text{shell}} = 0.80\text{ W/K}$, $U_{\text{hull},0} = 2500.0\text{ W/(m}^2\cdot\text{K)}$, $k_{\text{wave}} = 1200.0\text{ W/(m}^2\cdot\text{K}\cdot(\text{m/s})^{0.8})$, `optical_tracking_mode = 0` (`diurnal_tracking` — *Idealized diurnal tracking*), latitude $\phi_{\text{lat}} = 32.7157^\circ$ ($0.570997\text{ rad}$), $d_{\text{year}} = 172$ (summer solstice).
   - **Frozen 4-Preset Parameter Table (`mode = 0`, Idealized diurnal tracking):**

| Preset Name | $\text{DNI}_{\text{peak}}$ ($\text{W/m}^2$) | $\text{DHI}_{\text{peak}}$ ($\text{W/m}^2$) | $C$ | $N$ | $U_{\text{wall}}$ ($\text{W/m}^2\text{K}$) | $H_s$ ($\text{m}$) | $T_p$ ($\text{s}$) | $\zeta$ | $\tau_{\text{spray}}$ | $T_{K,\text{sea}}$ ($\text{K}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *San Diego Clear Summer* | `950.0` | `110.0` | `5.0` | `6` | `5200.0` (Dropwise) | `0.8` | `10.0` | `0.35` | `0.95` | `293.15` |
| *Coastal Marine Layer* | `180.0` | `380.0` | `3.0` | `4` | `2200.0` (Filmwise) | `1.2` | `9.0` | `0.35` | `0.85` | `290.15` |
| *Rough Swell ($H_s = 3\text{ m}$)* | `850.0` | `140.0` | `5.0` | `6` | `5200.0` (Dropwise) | `3.0` | `12.5` | `0.20` | `0.80` | `291.15` |
| *Over-Focused Tilt Miss* | `950.0` | `110.0` | `15.0` | `8` | `5200.0` (Dropwise) | `3.0` | `13.0` | `0.10` | `0.90` | `293.15` |

   *(Informational reference targets at frozen defaults: San Diego Clear Summer `~64.8 kg`, `~46.12 MJ` absorbed solar, $T_{1,\text{peak}} \approx 68.0^\circ\text{C}$, $\text{GOR} \approx 3.17$; Coastal Marine Layer `~14.1 kg`, $39.4^\circ\text{C}$; Rough Swell `~52.6 kg`, $57.2^\circ\text{C}$ [maintains `5x` lock with $\Theta_{\max}=4.30^\circ < 11.54^\circ$]; Over-Focused Tilt Miss `~31.2 kg`, $46.2^\circ\text{C}$ [$\Theta_{\max}=7.63^\circ > 3.82^\circ$, $\bar{\eta}=0.340$].)*
   - **Mandatory Optical Tracking Mode Contrast (`mode = 0` vs `mode = 1`):** Evaluating *San Diego Clear Summer* under stationary vertical `FIXED_ZENITH` (`optical_tracking_mode = 1`) MUST produce a sharply reduced absorbed solar energy (`~6.77 MJ/day` vs `~46.12 MJ/day`) and daily yield (`~9.82 kg/day` vs `~64.81 kg/day`), confirming solar-zenith off-axis truncation outside $\theta_{\text{accept}}(5\text{x}) = 11.54^\circ$.
   - **Mandatory Assertions Across All Four Presets:**
     - Per-step active-stage mass/salt conservation ($< 10^{-6}$) and strict temperature monotonicity ($T_{K,1} > \dots > T_{K,N} > T_{K,\text{sea}}$).
     - Integrated 24-hour water mass residual $\varepsilon_{\text{mass}} < 10^{-6}$, salt mass residual $\varepsilon_{\text{salt}} < 10^{-6}$, and whole-system First-Law thermal energy residual $\varepsilon_{\text{energy}} < 10^{-5}$.
     - **Step-Halving Convergence:** Integrating with $\Delta t = 60.0\text{ s}$ ($K = 1441$) vs $\Delta t = 30.0\text{ s}$ ($K = 2881$) agrees within relative tolerance $10^{-4}$ on total freshwater mass $M_{d,\text{total}}\;[\text{kg}]$.
     - **Python ↔ Mojo AVX2 Parity (Milestone 2.5):** Relative discrepancy between Python (`scipy.integrate.solve_ivp`, `RK45`, `rtol=1e-7, atol=1e-9`) and Mojo (`solve_diurnal_med_mojo` in `tribikos_kernels.so`) $< 10^{-5}$ on pure-SI `M_distillate_total_kg`, `GOR`, and `T_K_1_peak`.

4. **`TV-LIM-3D` (Idle Sub-Threshold Warming & Stored Thermal Exergy Counterexample):**
   - Inputs: $T_{K,\text{sea}} = T_{K,1}(0) = 293.15\text{ K}$, $s_1(0) = s_{\text{sea}} = 0.035\text{ kg/kg}$, $M_1 = 12.0\text{ kg}$, $U_{\text{win}} = 0.0$, $(UA)_{\text{shell}} = 0.0$, and slow steady solar heat input totaling $Q_{\text{solar,total}} = 9,597.481087\text{ J}$ warming Stage 1 from $293.15\text{ K}$ to $293.35\text{ K}$ (strictly below the boiling threshold $293.15 + \text{BPE}(293.35, 0.035) = 293.447776\text{ K}$).
   - Mandatory Assertions:
     - Zero distillation and dormant status: $M_{d,\text{total}} = 0.0\text{ kg}$, `SOLVER_STATUS_CODE == 1` (`DORMANT_OR_BPE_CHOKED`), $\varepsilon_{\text{mass}} = 0$, $\varepsilon_{\text{salt}} = 0$, $\varepsilon_{\text{energy}} < 10^{-10}$.
     - Exact First-Law storage: $\Delta H_1 = Q_{\text{solar,total}} = \mathbf{9,597.481087\text{ J}}$ (`rtol = 1e-6`).
     - Exact Second-Law stored thermal exergy: $\Xi_{\text{in}} = B_{\text{stored}} = M_1 \int_{293.15}^{293.35} c_{p,\text{sw}}(T, 0.035)(1 - 293.15/T)\,dT = \mathbf{3.272437\text{ J}}$ (`rtol = 1e-4`), proving `EXERGY_THERMAL_IN_TOTAL_J` equals stored thermal exergy rather than claimed exergy destruction.

---

## 6. Physical Packaging, Mass Distribution & Hydrostatic Stability (`Milestone 5`)

Milestone 5 screens whether a collector and $N$-stage MED distillation stack physically fit inside the buoy hull, balance flotation at the intended design waterline ($z = 0$) without invisible ballast, and maintain a positive initial metacentric height ($GM_{\text{eff}} > 0$) near upright. **None of the M1–M4 thermal/optical equations or the frozen `FFI_ABI_VERSION = 1` Mojo ABI are modified.** All equations, parameters, and margins are strictly in **base SI** ($\text{m}, \text{m}^2, \text{m}^3, \text{m}^4, \text{kg}, \text{kg/m}^3$).

### 6.1 Canonical Stepped-Spar Hull & Coordinate System (`REFERENCE_SPAR_HULL`)

Vertical coordinates measure elevation $z$ with the calm design waterline at **$z = 0.000\text{ m}$** and **positive upward ($+z$)**. The canonical submerged hull matches `SPAR_GEOM` in `notebooks/colab_level2_surrogate.ipynb` verbatim, with above-water freeboard specified separately (zero displaced volume at $z = 0$):

| Hull Section | Radius $R$ ($\text{m}$) | Diameter $D$ ($\text{m}$) | Elevation Span $z$ ($\text{m}$) | Axial Length ($\text{m}$) | Displaced at $z = 0$? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Freeboard Coaming** | `0.720` | `1.440` | `[0.000, +0.300]` | `0.300` | No (above waterline) |
| **Upper Buoyancy Collar** | `0.720` | `1.440` | `[-0.450, 0.000]` | `0.450` | Yes ($V_c = 0.732871\text{ m}^3$) |
| **Submerged Spar Trunk** | `0.340` | `0.680` | `[-3.800, -0.450]` | `3.350` | Yes ($V_s = 1.216613\text{ m}^3$) |
| **Watertight Damping Plate** | `0.780` | `1.560` | `[-3.880, -3.800]` | `0.080` | Yes ($V_p = 0.152908\text{ m}^3$) |

### 6.2 Waterline Hydrostatics & Standalone M4 Cylinder Fixture

Given seawater density $\rho_{\text{sw}}(T_{K,\text{sea}}, s_{\text{sea}})$ from Sharqawy Eq. (8) (§2.3):

$$V_{\text{disp}} = \pi R_c^2 d_c + \pi R_s^2 (d_s - d_c) + \pi R_p^2 (d_p - d_s), \qquad M_{\text{disp}} = \rho_{\text{sw}} V_{\text{disp}}$$

$$z_B = \frac{V_c (-d_c / 2) + V_s \big(-(d_c + d_s) / 2\big) + V_p \big(-(d_s + d_p) / 2\big)}{V_{\text{disp}}}$$

$$I_{wp} = \frac{\pi}{4} R_c^4, \qquad BM = \frac{I_{wp}}{V_{\text{disp}}}, \qquad z_M = z_B + BM$$

- **Standalone M4 Ideal-Cylinder Fixture (`evaluate_m4_hydrostatic_fixture`):** At $T_{K,\text{sea}} = 293.15\text{ K}, s_{\text{sea}} = 0.035\text{ kg/kg}$ ($\rho_{\text{sw}} = 1024.910933\text{ kg/m}^3$), the canonical hull yields $V_{\text{disp}} = 2.102392\text{ m}^3$, $M_{\text{disp}} = 2154.7640\text{ kg}$, $z_B = -1.587413\text{ m}$, $I_{wp} = 0.211067\text{ m}^4$, $BM = 0.100394\text{ m}$, and $z_M = -1.487020\text{ m}$. Using the M4 **assumed** $z_G = -1.600\text{ m}$ reproduces uncorrected $GM_{\text{M4}} = z_M - (-1.600) = +0.112980\text{ m}$. This fixture is kept **strictly separate** from the component-summed $z_G$ derived in §6.5.

### 6.3 Material Constants & Explicit Uncertainty Intervals

No unknown assumption is tuned to force a design to pass. Every material density carries a handbook/manufacturer basis, while assumed shell thicknesses, stiffener factors, component masses, module/bay heights, and inter-stage seal arrangements (`PackagingAssumptions`) are treated explicitly as **unverified design-input intervals `[low, nominal, high]`** until measured or structurally/hydraulically justified:

- **Locked Material Densities:** `316L` stainless steel hull $\rho = 7980\text{ kg/m}^3$; `90-10 CuNi` heat-transfer walls & trays $\rho = 8940\text{ kg/m}^3$; fused-silica quartz window $\rho = 2203\text{ kg/m}^3$; UV-PMMA Fresnel dome $\rho = 1190\text{ kg/m}^3$; closed-cell marine PIR insulation $\rho = 48\text{ kg/m}^3$ ($k \approx 0.024\text{ W/(m}\cdot\text{K)}$); damping-plate syntactic foam core $\rho = 120\text{ kg/m}^3$.
- **Uncertain Packaging & Structural Ranges (`PackagingAssumptions`):**

| Parameter | `[low, nominal, high]` | Unit | Engineering Basis |
| :--- | :---: | :---: | :--- |
| `collar_shell_thickness_m` | `[0.005, 0.006, 0.008]` | $\text{m}$ | ASME VIII-1 external vacuum + wave-slap `316L` shell |
| `spar_shell_thickness_m` | `[0.004, 0.005, 0.0065]` | $\text{m}$ | ASME VIII-1 external vacuum + `3.8 m` hydrostatic head `316L` shell |
| `stiffener_mass_factor` | `[1.15, 1.25, 1.35]` | $-$ | Ring stiffeners, weldments, and bolted vacuum flanges |
| `insulation_thickness_m` | `[0.025, 0.030, 0.040]` | $\text{m}$ | Closed-cell marine PIR jacket matching $(UA)_{\text{shell}} \approx 0.80\text{ W/K}$ |
| `radial_service_clearance_m` | `[0.035, 0.045, 0.055]` | $\text{m}$ | Annular pipe, distillate downcomer, and vacuum/NCG chase |
| `stage_module_height_m` (`float_orifice`) | `[0.25, 0.33, 0.42]` | $\text{m}$ | Compact mechanical float-orifice inter-stage trap + demister + vapor plenum |
| `stage_module_height_m` (`gravity_loop_seal`) | `[0.55, 0.62, 0.70]` | $\text{m}$ | Assumed geometric stage envelope for passive gravity loop seal (`~5.5–7.0 kPa` max single-module static head; inter-stage $\Delta P$ capacity & external U-leg routing unverified in M5) |
| `stage1_headspace_m` | `[0.16, 0.20, 0.24]` | $\text{m}$ | Stage-1 boiling splash disengagement + stainless wire-mesh demister |
| `downstream_stage_holdup_kg` | `[1.0, 1.8, 2.8]` | $\text{kg}$ | Downstream boiling brine tray + seal liquid inventory per stage |
| `dome_areal_mass_kg_m2` | `[14.0, 20.0, 28.0]` | $\text{kg/m}^2$ | Ribbed UV-PMMA Fresnel dome + bezel per curved surface area ($1.35\,A_{\text{ap}}$) |
| `outrigger_areal_mass_kg_m2` | `[12.0, 18.0, 26.0]` | $\text{kg/m}^2$ | Cantilevered `316L` support ring over $\max(0, A_{\text{ap}} - \pi R_c^2)$ at $z = +h_{\text{fb}}$ |
| `aux_equipment_mass_kg` | `[28.0, 40.0, 55.0]` | $\text{kg}$ | Vacuum/NCG pump, feed/distillate micro-pumps, valves, sensors & buffer battery |
| `aux_bay_height_m` | `[0.22, 0.28, 0.35]` | $\text{m}$ | Upper spar auxiliary bay immediately below collar step |
| `condenser_base_height_m` | `[0.24, 0.30, 0.36]` | $\text{m}$ | Submerged hull condenser shell/fin minimum height ($\ge A_{\text{hull}}/(\pi D_{s,\text{inner}})$) |
| `ballast_density_kg_m3` (`cast_iron`, default) | `[6200, 6800, 7200]` | $\text{kg/m}^3$ | Fitted cast-iron ballast pigs (`steel_shot`: `[4300, 4600, 4900]`; `concrete`: `[2300, 2400, 2500]`; `lead`: `[10800, 11100, 11340]`) |

### 6.4 Area Distinctions, Receiver Placement & Axial Stack Fit

1. **Optical Aperture vs. Collar Outer Diameter:** $D_{\text{ap}} = 2\sqrt{A_{\text{ap}}/\pi}$ (`1.595769 m` at `2.0 m²` vs collar `1.440 m`, giving `+0.077885 m` radial overhang). Overhang alone does not reject the concept; it adds outrigger structural mass above $z = 0$.
2. **Flat Transverse Receiver (`A_abs = A_ap / C`) — Spar Rejection vs. Collar Evaluation:**
   - Window diameter $D_{\text{win}} = 2\sqrt{A_{\text{abs}}/\pi}$ and clamped vacuum quartz thickness $t_{\text{win}} = \max(0.010,\; 0.081 R_{\text{win}})$ (Roark clamped circular plate, $105\text{ kPa}$ vacuum, $12\text{ MPa}$ allowable fused-silica bending stress).
   - Usable internal bores deduct shell thickness, insulation, and service chase: $D_{s,\text{usable}} = 2(R_s - t_{\text{shell},s} - t_{\text{ins}} - c_{\text{service}})$ (`0.520 m` nominal) and $D_{c,\text{usable}} = 2(R_c - t_{\text{shell},c} - t_{\text{ins}} - c_{\text{service}})$ (`1.278 m` nominal).
   - At $A_{\text{ap}} = 2.0\text{ m}^2, C = 5\times$, $A_{\text{abs}} = 0.400\text{ m}^2$ ($D_{\text{win}} = 0.713650\text{ m}$) exceeds even the spar's gross outer diameter (`0.680 m`, gross area `0.363168 m²`). Spar receiver placement is **explicitly rejected** (one-sided radial margins $\frac{1}{2}(D_{\text{spar}} - D_{\text{win}}) = -0.0168\text{ m}$ gross and $\frac{1}{2}(D_{s,\text{usable}} - D_{\text{win}}) = -0.0968\text{ m}$ usable), and collar placement is evaluated independently on one-sided radial margin $\frac{1}{2}(D_{c,\text{usable}} - D_{\text{win}})$ (`+0.2822 m` nominal) and axial margin $(d_c + h_{\text{fb}}) - (h_{\text{bezel}} + t_{\text{win}} + h_{\text{seal}} + h_{\text{head},1} + h_{\text{pan},1} + t_{\text{ins}} + t_{\text{shell},c})$, where the `0.050 m` window flange height splits into `0.020 m` upper bezel above the quartz window (`z_win_top = h_fb - 0.020`) and `0.030 m` lower vacuum seal between the window bottom and Stage-1 vapor headspace so `collar_rx_axial_margin == 0` closes with exact block contact. Stage-1 actual unclamped fluid depth $h_{\text{fluid},1} = (M_1 / \rho_{\text{sw}}) / A_{\text{pool},1}$ (`29.3 mm` at `12 kg` over `0.400 m²`) sets the liquid span and centroid, separately from the minimum `35 mm` dry receiver pan reservation $h_{\text{pan},1} = \max(0.035, h_{\text{fluid},1})$. Likewise, downstream stages `2..N` use unclamped tray liquid depth $h_{\text{fluid,stage}} = (m_{\text{tray}} / \rho_{\text{sw}}) / A_{s,\text{usable}}$ (`~8.3 mm` at `1.8 kg` over `0.212 m²`) inside an `80 mm` dry structural splash-lip rim.
3. **Heat-Transfer Wall Area ($A_{\text{wall}}$) vs. Physical Spar Cross-Section ($A_{s,\text{usable}}$):** Effective wall area $A_{\text{wall}}$ is tracked separately from $A_{s,\text{usable}} = \frac{\pi}{4} D_{s,\text{usable}}^2$. When $A_{\text{wall}} > A_{s,\text{usable}}$, pleated/finned cassettes add axial height $\Delta h_{\text{hx}} = (A_{\text{wall}} - A_{s,\text{usable}}) / (\beta_{\text{fin}} A_{s,\text{usable}})$ ($\beta_{\text{fin}} = 50.0\text{ m}^2/\text{m}^3$) and corresponding `90-10 CuNi` fin mass rather than falsely rejecting the layout.
4. **Spar Axial Stack, Onboard Distillate Bladder & Ballast Cavity:** When `retained_product_mass_kg > 0`, onboard freshwater is stored inside a pressed-full flexible elastomeric potable-water bladder immediately below the submerged condenser occupying physical volume $V_{\text{storage}} = M_{\text{ret}} / \rho_{d,\text{ref}}$ ($\rho_{d,\text{ref}} = 998.2336\text{ kg/m}^3$) and axial height $h_{\text{storage}} = V_{\text{storage}} / A_{s,\text{inner}}$ (with zero air–water free-surface sloshing). Total spar stack height is $h_{\text{stack}} = h_{\text{aux}} + (N - 1)(h_{\text{stage}} + \Delta h_{\text{hx}}) + h_{\text{cond}} + h_{\text{storage}} + h_{\text{bot}}$ ($h_{\text{bot}} = 0.040\text{ m}$), pre-ballast space is $h_{\text{pre}} = L_{\text{spar}} - h_{\text{stack}}$, and spare height after required solid ballast ($h_{\text{ballast}} = V_{\text{ballast,req}} / A_{s,\text{inner}}$) plus optional vertical shelf offset $\Delta z_{\text{ballast}} \ge 0$ is $h_{\text{spare}} = h_{\text{pre}} - (h_{\text{ballast}} + \Delta z_{\text{ballast}})$.

### 6.5 Mass Separation, Balanced-Draft Gate, Free-Surface Stability & Verdict Logic

- **Strict Mass Separation:** Dry structural/equipment mass $M_{\text{dry}}$ (with collar wall and bottom step-ring PIR insulation weighted at their separate vertical centroids), operating liquid inventory $M_{\text{liq}}$ (including exact Stage-1 holdup $M_1 = 12.0\text{ kg}$ default + $(N-1)$ downstream brine trays + optional pressed-full onboard distillate bladder, `0 kg` for continuous export), and solid ballast $M_{\text{ballast}} = M_{\text{disp}} - (M_{\text{dry}} + M_{\text{liq}})$ are itemized separately.
- **No Invisible Ballast & Watertight Containment Gate:** If $M_{\text{ballast}} < -\text{tol}_{\text{draft}}$ (`0.5 kg`), the design is **overweight** at $z = 0$. If $h_{\text{pre}} - \Delta z_{\text{ballast}} < 0$ or $M_{\text{ballast}} / \rho_{\text{ballast}} > \max(0, h_{\text{pre}} - \Delta z_{\text{ballast}}) A_{s,\text{inner}}$, **ballast cavity volume fails**. Balanced-draft $z_G$ and $GM$ are **strictly withheld (`None`)** whenever the nominal design fails EITHER flotation/ballast balance OR watertight hull containment (`fit_margin < 0`).
- **Component-Summed $z_G$ & Free-Surface-Corrected Initial Stability:** At a balanced, contained draft ($\left|\sum m_i - M_{\text{disp}}\right| \le \text{tol}_{\text{draft}}$ and `fit_margin >= 0`):

$$z_G = \frac{\sum_i m_i z_i}{\sum_i m_i}, \qquad GM_{\text{uncorr}} = z_B + \frac{I_{wp}}{V_{\text{disp}}} - z_G$$

$$\Delta GM_{\text{FSC}} = \frac{\rho_{\text{sw}} \left( \frac{\pi}{4} R_{\text{pool},1}^4 + (N - 1) \frac{\pi}{4} (D_{s,\text{usable}}/2)^4 \right)}{M_{\text{disp}} N_{\text{baffles}}^2}, \qquad GM_{\text{eff}} = GM_{\text{uncorr}} - \Delta GM_{\text{FSC}}$$

  Positive $GM_{\text{eff}} > 0$ indicates an initial restoring tendency near upright only; large-angle righting, freeboard immersion, and storm survival remain deferred per `DD-09`. Shifting a fixed internal mass $m$ upward by $\Delta z$ at constant displacement satisfies the exact identity $\Delta GM_{\text{uncorr}} = -m \Delta z / M_{\text{disp}}$.
- **Sampled Corner Witnesses vs. Certified Continuous-Box Interval Bounds:** Every evaluation computes BOTH (a) **sampled witnesses** (`nominal` plus all $2^k$ vertices of the active independent `UncertainRange` parameters, $2^{14} = 16{,}384$ when all 14 parameters have `low < high`), which populate the reported realizable metric envelopes `[low, nominal, high]`, AND (b) **certified natural interval bounds** $[\text{cert\_lo}_j, \text{cert\_hi}_j]$ over the continuous hyper-rectangle $B = \prod_m [u_{m,\text{lo}}, u_{m,\text{hi}}]$ on each individual elementary constraint ($c_{\text{collar,radial}}, c_{\text{collar,axial}}, c_{\text{spar,spare}}, c_{\text{overweight}}, c_{\text{avail,bay}}, c_{\text{ballast,cap}}, c_{GM,\text{eff}}$). Any missing decisive input (`None`) returns `UNDETERMINED`. Otherwise:
  - Categorical **`FAIL`** requires at least one *individual* constraint of that check to have certified upper bound $\text{cert\_hi}_j < 0$ across all $x \in B$ (preventing false `FAIL` when opposing constraints reject opposite corners while an interior feasible point exists).
  - Categorical **`PASS`** requires all sampled realizations to pass AND every constraint of that check to have certified lower bound $\text{cert\_lo}_j \ge 0$ (`> 0` for $GM_{\text{eff}}$).
  - **`NOT_APPLICABLE`** on `Initial Hydrostatic Stability` is returned only when `Geometric Fit` or `Flotation & Ballast Balance` is certified `FAIL`; when zero valid contained, balanced samples exist yet certified bounds do not exclude an interior loading, `Initial Hydrostatic Stability` returns **`UNDETERMINED`** with `GM` withheld (`None`).
- **Inter-Stage Seal Hydraulics Advisory (`SealHydraulicsAdvisory`):** Reports `verification_status` (`NOT_APPLICABLE` for $N = 1$, `ASSUMED_MECHANICAL_TRAP_UNVERIFIED` for $N \ge 2$ `FLOAT_ORIFICE`, and `PASSIVE_LOOP_UNVERIFIED` for $N \ge 2$ `GRAVITY_LOOP_SEAL`) with `pressure_and_routing_verified = False` across all M5 cases so assumed mechanical traps are never labeled verified. For `GRAVITY_LOOP_SEAL` ($N \ge 2$), qualifies `0.55–0.70 m` as an assumed geometric stage envelope (`~5.5–7.0 kPa` max single-module static head) whose inter-stage vapor $\Delta P$ capacity and external U-leg routing are unverified in M5. Snapshot $\max \Delta P$ and required static brine head via `p_sat_w` are computed **only** when a complete length-$N$ stage vapor temperature vector with every element finite in $[275.15, 410.15]\text{ K}$ is supplied (incomplete or out-of-domain snapshots are withheld rather than pairing non-adjacent stages), flagging simultaneous shortfalls without claiming all-day adequacy from a single snapshot.
- **Reference-RAO Flag (`DD-09`):** `m4_rao_reference_only = True` whenever ANY M4 dynamic premise differs: non-`PASS` overall verdict or failed containment/balance, non-reference hull, seawater state differing from `(293.15 K, 0.035 kg/kg)`, `t_n_pitch_s != 14.0 s`, $|z_{G,\text{nom}} - (-1.600\text{ m})| > 0.02\text{ m}$, internal free-surface stiffness reduction $\Delta GM_{\text{FSC}} > 10^{-4}\text{ m}$, or component pitch inertia $|I_{55,\text{est}} - I_{55,\text{M4}}| / I_{55,\text{M4}} > 5\%$ where $I_{55,\text{M4}} = 8{,}020.37\text{ kg}\cdot\text{m}^2$ is derived directly from the M4 coupled surge-pitch strip/plate inertia model (`compute_m4_reference_dry_i55_kg_m2`).
