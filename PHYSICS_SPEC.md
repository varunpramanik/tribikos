# Tribikos — Ground-Truth Physics & Numerical Verification Specification (`PHYSICS_SPEC.md`)

This document is the authoritative mathematical contract for **Tribikos**. Both the Python reference oracle (`src/tribikos/physics/`) and the Mojo 1.3+ AVX2 kernel (`src/mojo/tribikos_kernels.mojo`), as well as the fresh-context **Physics & Mojo FFI Critic** subagent, must validate against these equations, unit conventions, and numerical test vectors.

---

## 1. Internal SI Unit Convention & Constants

All public solver interfaces, state vectors, and FFI buffers operate strictly in **base SI units**. Conversions to $^{\circ}\text{C}$ or $\text{g/kg}$ occur only as local variables inside empirical correlation bodies or at the UI display layer.

| Quantity | Symbol | Internal SI Unit | Valid Tribikos Domain |
| :--- | :--- | :--- | :--- |
| Absolute Temperature | $T_K$ | $\text{K}$ ($T_C = T_K - 273.15$) | $[278.15,\; 408.15]\text{ K}$ ($5^\circ\text{C}\text{ to }135^\circ\text{C}$) |
| Salinity (Mass Fraction) | $s$ | $\text{kg}_{\text{salt}}/\text{kg}_{\text{sw}}$ ($S_{\text{g/kg}} = 1000\,s$) | $[0.0,\; 0.120]\text{ kg/kg}$ ($0\text{ to }120\text{ g/kg}$) |
| Concentration Factor | $CF$ | dimensionless ($s / s_{\text{std}}$) | $[0.5,\; 3.43]$ where $s_{\text{std}} = 0.035\text{ kg/kg}$ |
| Pressure | $P$ | $\text{Pa}$ | $[800,\; 320,000]\text{ Pa}$ |
| Mass Flow Rate | $\dot{m}$ | $\text{kg/s}$ | $\ge 0$ |
| Specific Enthalpy | $h$ | $\text{J/kg}$ | Reference $h_{\text{sw}}(273.15\text{ K}, s) = 0$ |
| Specific Heat Capacity | $c_p$ | $\text{J/(kg}\cdot\text{K)}$ | $[3,700,\; 4,220]\text{ J/(kg}\cdot\text{K)}$ |

**Locked Physical Constants:**
- $T_{\text{ref}} = 273.15\text{ K}$
- $s_{\text{std}} = 0.035\text{ kg/kg}$ (Standard reference seawater, $35.0\text{ g/kg}$)
- $g = 9.80665\text{ m/s}^2$
- $\sigma_{\text{SB}} = 5.670374419 \times 10^{-8}\text{ W/(m}^2\cdot\text{K}^4\text{)}$
- $c_{p,v} = 1884.0\text{ J/(kg}\cdot\text{K)}$ (Water vapor isobaric heat capacity for small BPE superheat term)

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
The evolved steam leaves the liquid interface slightly superheated at $T_{K,i}$ and condenses on the next stage's opaque wall at saturation temperature $T_{v,i}$.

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

### 2.5 Pure-Water Latent Heat ($h_{fg,w}$) & Vapor Enthalpy — Sharqawy Eq. (5) + `iapws` Parity Rule
Uses $T_C = T_K - 273.15 \in [0, 200]^\circ\text{C}$:

$$h_{fg,w}(T_K) = 2.501 \times 10^6 - 2.369 \times 10^3\,T_C + 2.678 \times 10^{-1}\,T_C^2 - 8.103 \times 10^{-3}\,T_C^3 - 2.079 \times 10^{-5}\,T_C^4 \quad [\text{J/kg}]$$

> **FIRST-LAW VAPORIZATION GUARDRAIL:** Do **NOT** multiply $\dot{m}_{\text{distillate}}$ by Sharqawy Eq. (37) $(1 - s) h_{fg,w}$. Because $\dot{m}_{\text{distillate}}$ measures kilograms of **pure evaporated $\text{H}_2\text{O}$ vapor** (not kilograms of raw seawater), the specific enthalpy of vapor leaving brine at $T_{K,i}$ with saturation temperature $T_{v,i} = T_{K,i} - \text{BPE}_i$ is:
> $$h_{v}(T_{K,i}, T_{v,i}) = h_{f,w}(T_{v,i}) + h_{fg,w}(T_{v,i}) + c_{p,v}\,\text{BPE}_i \quad [\text{J/kg}]$$

**Saturation Pressure Synchronization (`iapws` ↔ Mojo):**
- In Milestone 2 `pytest`, assert `h_fg_w(T_K)` agrees with `iapws.IAPWS97(T=T_K, x=1).h - iapws.IAPWS97(T=T_K, x=0).h` within relative tolerance $1.5 \times 10^{-4}$ across $[283.15, 403.15]\text{ K}$.
- Fit an 8-term Horner/Chebyshev polynomial for $\ln P_{\text{sat},w}(T_K)$ directly against `iapws.IAPWS97` across $[278.15, 408.15]\text{ K}$ (max relative error $< 10^{-6}$) and share those exact `Float64` coefficients between Python and `tribikos_kernels.mojo` so stage vacuum pressure reporting achieves $< 10^{-6}$ cross-language parity without calling Python inside Mojo loops.

---

## 3. Retrograde Mineral Scaling Boundaries ($\text{CaCO}_3$ & $\text{CaSO}_4$)

Let Concentration Factor be $CF = s / 0.035$ (clamped to $CF \ge 0.5$ in log evaluations).

1. **Alkaline Scale Advisory ($\text{CaCO}_3 / \text{Mg(OH)}_2$):**
   Flag an advisory state whenever untreated seawater on metallic surfaces exceeds:
   $$T_{\text{crit,alk}} = 353.15\text{ K} \quad (80.0^\circ\text{C})$$

2. **Calcium Sulfate ($\text{CaSO}_4$) Retrograde Phase Envelope:**
   Model the two controlling precipitation branches fitted to the **Standiford–Badger seawater $\text{CaSO}_4$ solubility envelope** ($CF \in [0.8, 3.5]$):
   - **Kinetic Hemihydrate Branch ($\text{CaSO}_4 \cdot \frac{1}{2}\text{H}_2\text{O}$ — governs short-residence-time Volumetric Carbon-Seeded Stage 1):**
     $$T_{C,\text{hemi}}(CF) = 122.0 - 38.0\,\ln(CF) - 6.0\,[\ln(CF)]^2 \quad [^{\circ}\text{C}]$$
   - **Equilibrium Gypsum Dihydrate Branch ($\text{CaSO}_4 \cdot 2\text{H}_2\text{O}$ — governs solid opaque metal evaporator walls in Stages $2 \dots N$):**
     $$T_{C,\text{gypsum}}(CF) = 152.0 - 98.0\,\ln(CF) \quad [^{\circ}\text{C}]$$
   - **Composite Metallic-Wall Critical Limit** (note the two branches naturally intersect at the $\sim 100.0^\circ\text{C}, CF \approx 1.70$ phase transition):
     $$T_{C,\text{crit,CaSO4}}(CF) = \min\Big(T_{C,\text{hemi}}(CF),\; T_{C,\text{gypsum}}(CF)\Big)$$

3. **Scaling Margin Metric:**
   - For Stage 1 (Volumetric): $\Delta T_{\text{margin},1} = \big(T_{C,\text{hemi}}(CF_1) + 273.15\big) - T_{K,1}$
   - For Metallic Stages $i \in \{2 \dots N\}$: $\Delta T_{\text{margin},i} = \big(T_{C,\text{crit,CaSO4}}(CF_i) + 273.15\big) - T_{K,i}$
   - System status: `SAFE` if $\min_i \Delta T_{\text{margin},i} > 3.0\text{ K}$; `WARNING` if $\in [0.0, 3.0]\text{ K}$; `CRITICAL_GYPSUM_SCALE` if $< 0.0\text{ K}$.

---

## 4. Coupled Multi-Physics Sub-Model Equations

### 4.1 Module A — Wave-Pitch Dynamics & Etendue Optical Capture
- **Radial Fresnel Groove Etendue Limit:** For concentration ratio $C \in [1.0, 15.0]$, the acceptance half-angle in radians is:
  $$\theta_{\text{accept}}(C) = \arcsin\left(\frac{1}{C}\right)$$
- **Spar Wave-Pitch Transfer Function (Default Analytical ROM):**
  Given Significant Wave Height $H_s$ ($\text{m}$), Peak Period $T_p$ ($\text{s}$), deep-water wavelength $\lambda = \frac{g T_p^2}{2\pi}$, maximum surface wave slope $\theta_{\text{wave}} = \arctan\left(\frac{\pi H_s}{\lambda}\right)$, natural spar pitch period $T_{n,\text{pitch}}$ (default $14.0\text{ s}$), and dimensionless spar damping ratio $\zeta \in [0.05, 0.80]$:
  $$\text{RAO}_{\text{pitch}}(T_p, \zeta) = \frac{1}{\sqrt{\left[1 - (T_{n,\text{pitch}} / T_p)^2\right]^2 + \left[2\,\zeta\,(T_{n,\text{pitch}} / T_p)\right]^2}}$$
  Instantaneous pitch excursion $\theta_{\text{tilt}}(t)$ oscillates with amplitude $\Theta_{\max} = \theta_{\text{wave}} \cdot \text{RAO}_{\text{pitch}}$ (or reads directly from `rom_hydrodynamics.json` when loaded).
- **Beam Angular Capture Efficiency ($\eta_{\text{capture}}$):**
  Model finite solar disk + facet dispersion as a Gaussian ray bundle of angular standard deviation $\sigma_{\text{beam}} = 0.020\text{ rad}$ ($1.146^\circ$).
  - *Analytical closed form (for V&V oracle):*
    $$\eta_{\text{capture}}(\theta_{\text{tilt}}, C) = \frac{1}{2}\left[\operatorname{erf}\left(\frac{\theta_{\text{accept}}(C) - |\theta_{\text{tilt}}|}{\sqrt{2}\,\sigma_{\text{beam}}}\right) + \operatorname{erf}\left(\frac{\theta_{\text{accept}}(C) + |\theta_{\text{tilt}}|}{\sqrt{2}\,\sigma_{\text{beam}}}\right)\right]$$
  - *Mojo SIMD Ray-Bundle Integrator (`integrate_wave_optics_mojo`):* Evaluate $M = 256$ Gauss-Hermite or mid-point weighted rays across 4-wide `SIMD[DType.float64, 4]` AVX2 lanes; assert agreement with the analytical $\operatorname{erf}$ form within $10^{-4}$.
- **Net Absorbed Thermal Power in Stage 1 ($\dot{Q}_{\text{solar}}$):**
  $$\dot{Q}_{\text{solar}}(t) = A_{\text{ap}} \cdot \tau_{\text{clean}} \cdot \tau_{\text{spray}} \cdot \alpha_{\text{vol}} \left[ \text{DNI}(t) \cos\theta_{\text{inc}}(t) \, \eta_{\text{capture}}\big(\theta_{\text{tilt}}(t), C\big) + \frac{\text{DHI}(t)}{C} \right]$$
  *(Defaults: quartz/dome clean transmittance $\tau_{\text{clean}} = 0.92$, volumetric carbon-seeded absorptance $\alpha_{\text{vol}} = 0.96$, spray fouling factor $\tau_{\text{spray}} \in [0.50, 1.00]$.)*

### 4.2 Module B — Conservative Stage-1 Dynamic Volumetric Boiler ODE
To avoid non-conservative drift when salinity $s_1(t)$ varies over the day, integrate **extensive conserved state variables** for the Stage-1 control volume of constant liquid holdup mass $M_1$ ($\text{kg}$):
1. **Salt Mass Balance:**
   $$M_1 \frac{ds_1}{dt} = \dot{m}_{f}\,s_{\text{sea}} - \dot{m}_{b,1}\,s_1, \quad \text{with } \dot{m}_{b,1} = \max\big(0,\; \dot{m}_f - \dot{m}_{d,1}\big)$$
2. **Total Enthalpy Balance:**
   $$\frac{dH_1}{dt} = \dot{Q}_{\text{solar}}(t) - \dot{Q}_{\text{loss},1}(T_{K,1}) + \dot{m}_f\,h_{\text{sw}}(T_{K,\text{feed}}, s_{\text{sea}}) - \dot{m}_{d,1}\,h_v(T_{K,1}, T_{v,1}) - \dot{m}_{b,1}\,h_{\text{sw}}(T_{K,1}, s_1)$$
   where $\dot{Q}_{\text{loss},1} = (U_{\text{ins}} A_{\text{abs}}) (T_{K,1} - T_{K,\text{amb}})$ and $T_{K,1}$ is recovered at each sub-step from $H_1 = M_1\,h_{\text{sw}}(T_{K,1}, s_1)$ via 2 Newton iterations ($\partial h_{\text{sw}}/\partial T_K \equiv c_{p,\text{sw}}$).
   *(When $T_{K,1}$ is below the cascade activation threshold $T_{\text{sea}} + \sum \text{BPE} + 0.5\text{ K}$, $\dot{m}_{d,1} = 0$ and solar input goes strictly into sensible warming.)*

### 4.3 Module C — $N$-Stage Forward-Feed Opaque MED Cascade & Submerged Condenser
At each quasi-steady cascade evaluation given Stage-1 state $(T_{K,1}, s_1, \dot{m}_{d,1}, \dot{m}_{b,1})$:
- For stages $i = 2 \dots N$ (each with opaque wall area $A_{\text{wall}}$ and condensation-mode heat-transfer coefficient $U_{\text{wall}} = 2,200\text{ W/(m}^2\cdot\text{K)}$ for *Filmwise* or $5,200\text{ W/(m}^2\cdot\text{K)}$ for *Hydrophobic Dropwise*):
  1. **Condensing Heat Flux from Stage $i-1$ Vapor:**
     $$\dot{Q}_{\text{wall},i} = \dot{m}_{d,i-1} \Big[ h_v(T_{K,i-1}, T_{v,i-1}) - h_{f,w}(T_{v,i-1}) \Big] = U_{\text{wall}}\,A_{\text{wall}}\,\big(T_{v,i-1} - T_{K,i}\big)$$
     Note the effective driving force penalty: $\Delta T_{\text{eff},i} = (T_{K,i-1} - T_{K,i}) - \text{BPE}_{i-1} > 0$.
  2. **Stage $i$ Combined Boiling + Brine-Flash Enthalpy & Mass Balance:**
     $$\dot{m}_{b,i-1}\,h_{\text{sw}}(T_{K,i-1}, s_{i-1}) + \dot{Q}_{\text{wall},i} = \dot{m}_{d,i}\,h_v(T_{K,i}, T_{v,i}) + \dot{m}_{b,i}\,h_{\text{sw}}(T_{K,i}, s_i)$$
     $$\dot{m}_{b,i} = \dot{m}_{b,i-1} - \dot{m}_{d,i}, \qquad s_i = s_{i-1} \frac{\dot{m}_{b,i-1}}{\dot{m}_{b,i}}$$
- **Submerged Opaque Hull Condenser (Final Boundary Condition):**
  Stage-$N$ vapor condenses at $T_{v,N} = T_{K,N} - \text{BPE}_N$ against submerged seawater-cooled fins of area $A_{\text{hull}}$ and wave-assisted overall conductance $U_{\text{hull}}(H_s, T_p) = U_{\text{hull},0} + k_{\text{wave}} \left(\frac{\pi H_s}{T_p}\right)^{0.8}$:
  $$\dot{Q}_{\text{hull}} = \dot{m}_{d,N} \Big[ h_v(T_{K,N}, T_{v,N}) - h_{f,w}(T_{v,N}) \Big] = U_{\text{hull}}\,A_{\text{hull}}\,\big(T_{v,N} - T_{K,\text{sea}}\big)$$
  Solving this coupled system determines the unique stage temperature profile $(T_{K,2} \dots T_{K,N})$ and stage vapor rates $(\dot{m}_{d,1} \dots \dot{m}_{d,N})$ consistent with $T_{K,1}$ and $T_{K,\text{sea}}$.
- **Gain Output Ratio (GOR):**
  $$\text{GOR} = \frac{\left(\sum_{i=1}^{N} M_{d,i}\right) \cdot h_{fg,w}(373.15\text{ K})}{\int_{0}^{24\text{h}} \dot{Q}_{\text{solar}}(t)\,dt}$$
  *(Normalized to standard reference latent enthalpy $2,256,596\text{ J/kg}$ per standard desalination convention so GOR reflects true thermal multiplication independent of top brine temperature.)*

---

## 5. Ground-Truth Numerical Test Vectors (Mandatory `pytest` Assertions)

The **Physics & Mojo FFI Critic** must verify that `tests/test_physics_vv.py` and `tests/test_mojo_parity.py` assert these exact values within the stated tolerances.

### 5.1 Vector Suite 1: Seawater Correlations & Scaling Thresholds (`rtol = 1e-5`)

| Test ID | $T_C$ ($^\circ\text{C}$) | $T_K$ ($\text{K}$) | $s$ ($\text{kg/kg}$) | $CF$ | $\text{BPE}$ ($\text{K}$) | $c_{p,\text{sw}}$ ($\text{J/kg}\cdot\text{K}$) | $\rho_{\text{sw}}$ ($\text{kg/m}^3$) | $h_{fg,w}$ ($\text{J/kg}$) | $T_{C,\text{crit,CaSO4}}$ ($^\circ\text{C}$) | Scaling Margin ($\text{K}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TV-SW-1A`** | `25.0` | `298.15` | `0.0350` | `1.00` | `0.309329` | `4000.77` | `1023.56` | `2441808.0` | `122.00` (Hemi) | `+97.00` (`SAFE`) |
| **`TV-SW-1B`** | `60.0` | `333.15` | `0.0525` | `1.50` | `0.630952` | `3934.25` | `1021.84` | `2357804.0` | `105.61` (Hemi) | `+45.61` (`SAFE`) |
| **`TV-SW-1C`** | `100.0` | `373.15` | `0.0700` | `2.00` | `1.139230` | `3882.53` | `1010.00` | `2256596.0` | `84.07` (Gypsum) | `-15.93` (`CRITICAL`) |
| **`TV-SW-1D`** | `110.0` | `383.15` | `0.0490` | `1.40` | `0.800739` | `3988.74` | `987.31` | `2229821.0` | `108.53` (Hemi) | `-1.47` (`CRITICAL`*) |

*\*Note on `TV-SW-1D`: Confirms the knife-edge volumetric Stage-1 threshold at $CF = 1.40$ where $110.0^\circ\text{C}$ trips the $108.535^\circ\text{C}$ hemihydrate boundary by $-1.465\text{ K}$, while lowering $T_1$ to $105.0^\circ\text{C}$ restores a $+3.535\text{ K}$ `SAFE` margin.*
*(Phase-crossover invariant check: assert $|T_{C,\text{hemi}}(1.703) - T_{C,\text{gypsum}}(1.703)| < 0.05\text{ K}$ near $100.0^\circ\text{C}$.)*

### 5.2 Vector Suite 2: Etendue & Wave-Tilt Optical Capture (`atol = 1e-4`, $\sigma_{\text{beam}} = 0.020\text{ rad}$)

| Test ID | Concentration $C$ | $\theta_{\text{accept}}$ ($\text{rad}$ / $\text{deg}$) | Wave Tilt $\|\theta_{\text{tilt}}\|$ ($\text{rad}$ / $\text{deg}$) | Expected $\eta_{\text{capture}}$ | Physical Regime |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`TV-OPT-2A`** | `3.0` | `0.339837` (`19.471°`) | `0.087266` (`5.000°`) | `1.00000` | Wide-angle 3x dome holds full lock in moderate swell |
| **`TV-OPT-2B`** | `6.0` | `0.167448` (`9.594°`) | `0.167448` (`9.594°`) | `0.50000` | Exact half-power cliff ($|\theta_{\text{tilt}}| \equiv \theta_{\text{accept}}$) |
| **`TV-OPT-2C`** | `15.0` | `0.066716` (`3.823°`) | `0.095001` (`5.443°`) | `0.07865` | $1\text{-}\sigma\sqrt{2}$ outside 15x cone ($\frac{1}{2}\operatorname{erfc}(1.0)$) |
| **`TV-OPT-2D`** | `15.0` | `0.066716` (`3.823°`) | `0.139626` (`8.000°`) | `0.00013` | Severe over-focused focal spill in rough swell |

### 5.3 Vector Suite 3: Thermodynamic Conservation & Ceiling Bounds

1. **`TV-LIM-3A` (Single-Stage Latent Ceiling):**
   - Inputs: $N = 1$, steady absorbed thermal power $\dot{Q}_{\text{net}} = 1000.0\text{ W}$ ($A_{\text{ap}} = 1.0\text{ m}^2$, losses disabled $\dot{Q}_{\text{loss},1} = 0$), feed at $T_{\text{feed}} = 298.15\text{ K}$ ($25.0^\circ\text{C}$), $s_{\text{feed}} = 0.035\text{ kg/kg}$, Recovery Ratio $R_w = \dot{m}_{d,1}/\dot{m}_f = 0.50$ ($s_1 = 0.070\text{ kg/kg}$).
   - Hard upper bound (regeneratively preheated $100^\circ\text{C}$ latent limit): $\dot{m}_{d,1} < \frac{1000.0}{2,256,596} \times 3600 = \mathbf{1.59532\text{ kg/hr/m}^2}$.
   - Exact unpreheated steady balance at $T_{K,1} = 373.15\text{ K}$ ($100.0^\circ\text{C}$, $T_{v,1} = 372.0108\text{ K}$): assert $\dot{m}_{d,1} \in [1.255,\; 1.270]\text{ kg/hr/m}^2$ and control-volume residual $|\dot{Q}_{\text{net}} + \dot{m}_f h_{\text{sw}}(T_{\text{feed}}, s_f) - \dot{m}_{d,1} h_v - \dot{m}_{b,1} h_{\text{sw}}(T_{K,1}, s_1)| / \dot{Q}_{\text{net}} < 10^{-10}$.

2. **`TV-LIM-3B` (BPE Cascade Choking Invariant):**
   - Inputs: $T_{K,\text{sea}} = 293.15\text{ K}$ ($20.0^\circ\text{C}$), $s_{\text{feed}} = 0.035\text{ kg/kg}$, low Stage-1 temperature $T_{K,1} = 297.15\text{ K}$ ($24.0^\circ\text{C}$, total span $\Delta T_{\text{total}} = 4.0\text{ K}$).
   - Compare $N = 3$ stages ($\sum \text{BPE}_i \approx 1.05\text{ K} < 4.0\text{ K} \implies$ positive distillate flow $\dot{m}_d > 0$) against $N = 12$ stages ($\sum_{i=1}^{12} \text{BPE}_i > 3.8\text{ K} \implies$ effective per-stage $\Delta T_{\text{eff},i}$ collapses near zero and cascade yield drops sharply below $N = 3$).

3. **`TV-PAR-3C` (24-Hr Dynamic Diurnal Conservation & Mojo AVX2 Parity):**
   - Across all four UI presets (*San Diego Clear Summer*, *Coastal Marine Layer*, *Rough Swell $H_s = 3\text{ m}$*, *Over-Focused Tilt Miss*):
     - Integrated 24-hour water mass residual $< 10^{-6}$ relative.
     - Integrated 24-hour salt mass residual $< 10^{-6}$ relative.
     - Integrated 24-hour First-Law thermal energy residual $< 10^{-5}$ relative.
     - Relative discrepancy between Python (`scipy.integrate.solve_ivp`, `RK45`, `rtol=1e-7, atol=1e-9`) and Mojo (`solve_diurnal_med_mojo` in `tribikos_kernels.so`) $< 10^{-5}$ on Daily Liters, GOR, and Peak $T_{K,1}$.