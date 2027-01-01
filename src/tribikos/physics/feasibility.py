"""Milestone 5 — Physical packaging, mass distribution & hydrostatic stability screening.

Implements ``PHYSICS_SPEC.md`` §6 strictly in base SI units (``m``, ``m²``,
``m³``, ``m⁴``, ``kg``, ``kg/m³``) without modifying any M1–M4 thermal/optical
equations or the frozen ``FFI_ABI_VERSION = 1`` Mojo ABI contract.

Key engineering guardrails:
1. Canonical stepped-spar hull geometry (``REFERENCE_SPAR_HULL``) matches the
   M4 Capytaine BEM ``SPAR_GEOM`` definition with waterline ``z = 0`` positive
   upward and separate above-water freeboard structure.
2. Keeps ideal-cylinder M4 hydrostatic fixture values (at assumed
   ``z_G = -1.600 m``) strictly separate from component-summed ``z_G``.
3. Distinguishes optical aperture area (``A_ap``), flat transverse receiver
   window area (``A_abs = A_ap / C``), heat-transfer wall area (``A_wall``),
   and usable internal hull cross-sections—explicitly rejecting spar receiver
   placement when ``D_win > D_spar`` before evaluating collar placement on its
   own radial and axial dimensions.
4. Separates dry mass, operating liquid inventory (including Stage-1 holdup
   ``M_1``), and solid ballast; never adds invisible ballast or silently shifts
   the waterline; withholds balanced-draft ``GM`` whenever flotation or ballast
   cavity volume fails to balance.
5. Evaluates the nominal realization plus all exact ``2^14 = 16,384`` corners of
   the 14 independent ``UncertainRange`` inputs via vectorized NumPy arithmetic
   (skipping zero-width dimensions automatically) so antithetic worst-case corners
   yield honest ``PASS`` / ``FAIL`` / ``UNDETERMINED`` verdicts, and missing
   decisive inputs propagate directly to ``UNDETERMINED``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from tribikos.physics.seawater import p_sat_w, rho_sw
from tribikos.schemas import G_M_PER_S2, RHO_DISTILLATE_REF_KG_M3, SimulationConfig

# ---------------------------------------------------------------------------
# Locked Material & Structural Constants (Base SI)
# ---------------------------------------------------------------------------
RHO_STEEL_316L_KG_M3: float = 7980.0
RHO_CUNI_90_10_KG_M3: float = 8940.0
RHO_QUARTZ_KG_M3: float = 2203.0
RHO_PMMA_KG_M3: float = 1190.0
RHO_PIR_INSULATION_KG_M3: float = 48.0
RHO_SYNTACTIC_FOAM_KG_M3: float = 120.0

WINDOW_UPPER_BEZEL_M: float = 0.020
WINDOW_LOWER_SEAL_M: float = 0.030
WINDOW_FLANGE_HEIGHT_M: float = WINDOW_UPPER_BEZEL_M + WINDOW_LOWER_SEAL_M
BOTTOM_ENDCAP_HEIGHT_M: float = 0.040
FIN_PACKING_DENSITY_M2_M3: float = 50.0
WALL_SHEET_THICKNESS_M: float = 0.0015
DAMPING_PLATE_RIB_FACTOR: float = 1.30
DOME_CURVED_SURFACE_FACTOR: float = 1.35
DOME_HEIGHT_TO_DIAMETER_RATIO: float = 0.45
M4_REFERENCE_Z_G_M: float = -1.600
M4_REFERENCE_T_SEA_K: float = 293.15
M4_REFERENCE_S_SEA_KG_KG: float = 0.035
M4_REFERENCE_T_N_PITCH_S: float = 14.0

# Precomputed exact 2^14 = 16,384 vertex bit-table for the 14 independent UncertainRange inputs
_N_UNCERTAIN_PARAMS: int = 14
_HYPERCUBE_BITS_14: NDArray[np.bool_] = (
    (
        (
            np.arange(1 << _N_UNCERTAIN_PARAMS, dtype=np.uint32)[:, None]
            >> np.arange(_N_UNCERTAIN_PARAMS, dtype=np.uint32)
        )
        & 1
    )
    .astype(np.bool_)
)


class FeasibilityVerdict(StrEnum):
    """Three-state physical feasibility verdict plus ``NOT_APPLICABLE`` for withheld checks."""

    PASS = "PASS"
    FAIL = "FAIL"
    UNDETERMINED = "UNDETERMINED"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class StageSealMode(StrEnum):
    """Inter-stage vapor/brine hydraulic seal architecture inside the spar."""

    FLOAT_ORIFICE = "float_orifice"
    GRAVITY_LOOP_SEAL = "gravity_loop_seal"


class SealVerificationStatus(StrEnum):
    """Explicit M5 hydraulic-seal verification status distinguishing unverified traps & 1-stage."""

    NOT_APPLICABLE = "NOT_APPLICABLE"
    ASSUMED_MECHANICAL_TRAP_UNVERIFIED = "ASSUMED_MECHANICAL_TRAP_UNVERIFIED"
    PASSIVE_LOOP_UNVERIFIED = "PASSIVE_LOOP_UNVERIFIED"


class BallastMaterial(StrEnum):
    """Solid internal ballast material presets with realistic packed densities."""

    CAST_IRON = "cast_iron"
    STEEL_SHOT = "steel_shot"
    CONCRETE = "concrete"
    LEAD = "lead"


class _AutoSentinel(Enum):
    """Internal sentinel distinguishing omitted auto-resolved inputs from explicit ``None``."""

    AUTO = "auto"


_AUTO = _AutoSentinel.AUTO


@dataclass(frozen=True, slots=True)
class UncertainRange:
    """Explicit engineering uncertainty interval ``[low, nominal, high]`` in base SI."""

    low: float
    nominal: float
    high: float
    unit: str = ""
    origin: str = ""

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.low)
            and math.isfinite(self.nominal)
            and math.isfinite(self.high)
        ):
            raise ValueError(
                f"UncertainRange bounds must be finite: ({self.low}, {self.nominal}, {self.high})"
            )
        if not (self.low <= self.nominal <= self.high):
            raise ValueError(
                "UncertainRange requires low <= nominal <= high; "
                f"got ({self.low}, {self.nominal}, {self.high})"
            )

    @classmethod
    def point(
        cls,
        value: float,
        unit: str = "",
        origin: str = "Exact fixed value",
    ) -> UncertainRange:
        """Create a zero-width deterministic range ``[value, value, value]``."""
        return cls(low=value, nominal=value, high=value, unit=unit, origin=origin)


@dataclass(frozen=True, slots=True)
class UncertainScalar:
    """Envelope ``[low, nominal, high]`` of a derived physical metric across uncertainty corners."""

    low: float
    nominal: float
    high: float
    unit: str


BALLAST_DENSITY_PRESETS: dict[BallastMaterial, UncertainRange] = {
    BallastMaterial.CAST_IRON: UncertainRange(
        6200.0,
        6800.0,
        7200.0,
        "kg/m^3",
        "Fitted cast-iron ballast blocks/pigs (~86-96% packing of 7,200 kg/m^3 cast iron)",
    ),
    BallastMaterial.STEEL_SHOT: UncertainRange(
        4300.0,
        4600.0,
        4900.0,
        "kg/m^3",
        "Marine epoxy-bound steel shot (~55-63% packing of 7,850 kg/m^3 carbon steel)",
    ),
    BallastMaterial.CONCRETE: UncertainRange(
        2300.0,
        2400.0,
        2500.0,
        "kg/m^3",
        "Poured marine reinforced concrete ballast",
    ),
    BallastMaterial.LEAD: UncertainRange(
        10800.0,
        11100.0,
        11340.0,
        "kg/m^3",
        "Cast encapsulated lead ballast ingots (~95-100% of 11,340 kg/m^3)",
    ),
}

STAGE_HEIGHT_PRESETS: dict[StageSealMode, UncertainRange] = {
    StageSealMode.FLOAT_ORIFICE: UncertainRange(
        0.25,
        0.33,
        0.42,
        "m",
        "Compact mechanical float-orifice trap stage: 80-150 mm boiling disengagement + "
        "80-120 mm demister + 90-150 mm vapor plenum, trough & condensing bulkhead",
    ),
    StageSealMode.GRAVITY_LOOP_SEAL: UncertainRange(
        0.55,
        0.62,
        0.70,
        "m",
        "Assumed geometric stage envelope for passive gravity loop seal (~5.5-7.0 kPa "
        "max single-module static head; inter-stage dP capacity & U-leg routing unverified in M5)",
    ),
}


@dataclass(frozen=True, slots=True)
class SparHullGeometry:
    """Canonical stepped-spar buoy hull dimensions in base SI (waterline ``z = 0``, ``+z`` up)."""

    collar_radius_m: float = 0.720
    collar_draft_m: float = 0.450
    spar_radius_m: float = 0.340
    spar_bottom_depth_m: float = 3.800
    plate_radius_m: float = 0.780
    plate_bottom_depth_m: float = 3.880
    freeboard_height_m: float = 0.300

    def __post_init__(self) -> None:
        vals = (
            self.collar_radius_m,
            self.collar_draft_m,
            self.spar_radius_m,
            self.spar_bottom_depth_m,
            self.plate_radius_m,
            self.plate_bottom_depth_m,
            self.freeboard_height_m,
        )
        if not all(math.isfinite(v) and v > 0.0 for v in vals):
            raise ValueError(f"All SparHullGeometry dimensions must be finite and > 0: {vals}")
        if self.spar_radius_m >= self.collar_radius_m:
            raise ValueError("spar_radius_m must be < collar_radius_m")
        if self.spar_radius_m >= self.plate_radius_m:
            raise ValueError("spar_radius_m must be < plate_radius_m")
        if not (self.collar_draft_m < self.spar_bottom_depth_m < self.plate_bottom_depth_m):
            raise ValueError(
                "Require collar_draft_m < spar_bottom_depth_m < plate_bottom_depth_m"
            )

    @property
    def collar_diameter_m(self) -> float:
        return 2.0 * self.collar_radius_m

    @property
    def spar_diameter_m(self) -> float:
        return 2.0 * self.spar_radius_m

    @property
    def plate_diameter_m(self) -> float:
        return 2.0 * self.plate_radius_m

    @property
    def spar_length_m(self) -> float:
        return self.spar_bottom_depth_m - self.collar_draft_m

    @property
    def plate_thickness_m(self) -> float:
        return self.plate_bottom_depth_m - self.spar_bottom_depth_m

    @property
    def collar_total_height_m(self) -> float:
        return self.collar_draft_m + self.freeboard_height_m


# Canonical M4 Capytaine reference hull (matches notebooks/colab_level2_surrogate.ipynb SPAR_GEOM)
REFERENCE_SPAR_HULL: SparHullGeometry = SparHullGeometry()


@dataclass(frozen=True, slots=True)
class HullHydrostatics:
    """Exact displaced volume, supported mass, and waterplane hydrostatics at ``z = 0``."""

    rho_sw_kg_m3: float
    v_collar_m3: float
    v_spar_m3: float
    v_plate_m3: float
    v_disp_m3: float
    m_disp_kg: float
    z_b_m: float
    i_wp_m4: float
    bm_m: float
    z_m_m: float


def compute_hull_hydrostatics(
    hull: SparHullGeometry = REFERENCE_SPAR_HULL,
    t_sea_k: float = 293.15,
    s_sea_kg_kg: float = 0.035,
) -> HullHydrostatics:
    """Compute displaced volume, supported mass, ``z_B``, ``I_wp``, ``BM``, and ``z_M``."""
    rho = rho_sw(t_sea_k, s_sea_kg_kg)
    v_c = math.pi * hull.collar_radius_m**2 * hull.collar_draft_m
    v_s = math.pi * hull.spar_radius_m**2 * hull.spar_length_m
    v_p = math.pi * hull.plate_radius_m**2 * hull.plate_thickness_m
    v_disp = v_c + v_s + v_p
    m_disp = rho * v_disp

    z_c = -0.5 * hull.collar_draft_m
    z_s = -0.5 * (hull.collar_draft_m + hull.spar_bottom_depth_m)
    z_p = -0.5 * (hull.spar_bottom_depth_m + hull.plate_bottom_depth_m)
    z_b = (v_c * z_c + v_s * z_s + v_p * z_p) / v_disp

    i_wp = 0.25 * math.pi * hull.collar_radius_m**4
    bm = i_wp / v_disp
    z_m = z_b + bm

    return HullHydrostatics(
        rho_sw_kg_m3=rho,
        v_collar_m3=v_c,
        v_spar_m3=v_s,
        v_plate_m3=v_p,
        v_disp_m3=v_disp,
        m_disp_kg=m_disp,
        z_b_m=z_b,
        i_wp_m4=i_wp,
        bm_m=bm,
        z_m_m=z_m,
    )


def compute_m4_reference_dry_i55_kg_m2(
    hull: SparHullGeometry = REFERENCE_SPAR_HULL,
    *,
    assumed_z_g_m: float = M4_REFERENCE_Z_G_M,
    t_n_pitch_s: float = M4_REFERENCE_T_N_PITCH_S,
    t_sea_k: float = M4_REFERENCE_T_SEA_K,
    s_sea_kg_kg: float = M4_REFERENCE_S_SEA_KG_KG,
) -> float:
    """Compute M4 tuned dry pitch inertia ``I_55`` matching ``colab_level2_surrogate.ipynb``."""
    hydro = compute_hull_hydrostatics(hull=hull, t_sea_k=t_sea_k, s_sea_kg_kg=s_sea_kg_kg)
    rho = hydro.rho_sw_kg_m3
    m_kg = hydro.m_disp_kg
    gm_l = hydro.z_m_m - assumed_z_g_m
    c55 = m_kg * G_M_PER_S2 * gm_l

    segments = (
        (hull.collar_radius_m, -hull.collar_draft_m, 0.0),
        (hull.spar_radius_m, -hull.spar_bottom_depth_m, -hull.collar_draft_m),
        (hull.plate_radius_m, -hull.plate_bottom_depth_m, -hull.spar_bottom_depth_m),
    )
    a11 = 0.0
    a15 = 0.0
    a55_cyl = 0.0
    for r_seg, z_lo, z_hi in segments:
        u_lo = z_lo - assumed_z_g_m
        u_hi = z_hi - assumed_z_g_m
        a_lin = rho * math.pi * r_seg**2
        a11 += a_lin * (u_hi - u_lo)
        a15 += a_lin * 0.5 * (u_hi**2 - u_lo**2)
        a55_cyl += a_lin * (1.0 / 3.0) * (u_hi**3 - u_lo**3)
    a55_plate = (16.0 / 45.0) * rho * (hull.plate_radius_m**5 - hull.spar_radius_m**5)
    a55 = a55_cyl + a55_plate

    omega_n = 2.0 * math.pi / t_n_pitch_s
    i55_eff = c55 / (omega_n**2)
    return i55_eff + (a15**2) / (m_kg + a11) - a55


# Derived M4 tuned dry pitch inertia (~8,020.374 kg*m^2 at 293.15 K, 0.035 kg/kg, T_n = 14.0 s)
M4_REFERENCE_I55_KG_M2: float = compute_m4_reference_dry_i55_kg_m2()


@dataclass(frozen=True, slots=True)
class M4HydrostaticFixture:
    """Standalone ideal-cylinder M4 hydrostatic fixture (separate from component-summed ``z_G``)."""

    hydrostatics: HullHydrostatics
    assumed_z_g_m: float
    gm_uncorrected_m: float
    note: str


def evaluate_m4_hydrostatic_fixture(
    hull: SparHullGeometry = REFERENCE_SPAR_HULL,
    assumed_z_g_m: float = M4_REFERENCE_Z_G_M,
    t_sea_k: float = 293.15,
    s_sea_kg_kg: float = 0.035,
) -> M4HydrostaticFixture:
    """Reproduce the ideal-cylinder M4 reference hydrostatics at assumed ``z_G = -1.600 m``."""
    hydro = compute_hull_hydrostatics(hull=hull, t_sea_k=t_sea_k, s_sea_kg_kg=s_sea_kg_kg)
    gm_uncorr = hydro.z_m_m - assumed_z_g_m
    return M4HydrostaticFixture(
        hydrostatics=hydro,
        assumed_z_g_m=assumed_z_g_m,
        gm_uncorrected_m=gm_uncorr,
        note=(
            "Ideal stepped-cylinder M4 fixture using assumed z_G (NOT derived from the M5 "
            "component mass budget; kept strictly separate for verification)."
        ),
    )


@dataclass(frozen=True, slots=True)
class PackagingAssumptions:
    """Explicit engineering packaging & mass assumptions with uncertainty ranges (base SI).

    Passing ``None`` for any decisive ``UncertainRange`` field marks that input as
    unknown/missing and propagates to ``FeasibilityVerdict.UNDETERMINED``.
    """

    collar_shell_thickness_m: UncertainRange | None = UncertainRange(
        0.005,
        0.006,
        0.008,
        "m",
        "ASME VIII-1 external vacuum + wave-slap 316L stainless steel collar shell",
    )
    spar_shell_thickness_m: UncertainRange | None = UncertainRange(
        0.004,
        0.005,
        0.0065,
        "m",
        "ASME VIII-1 external vacuum + 3.8 m hydrostatic head 316L spar trunk shell",
    )
    stiffener_mass_factor: UncertainRange | None = UncertainRange(
        1.15,
        1.25,
        1.35,
        "-",
        "Ring-stiffener, weldment, and bolted vacuum-flange shell mass multiplier",
    )
    insulation_thickness_m: UncertainRange | None = UncertainRange(
        0.025,
        0.030,
        0.040,
        "m",
        "Closed-cell marine PIR insulation jacket (k~0.024 W/(m*K), matching UA_shell~0.80 W/K)",
    )
    radial_service_clearance_m: UncertainRange | None = UncertainRange(
        0.035,
        0.045,
        0.055,
        "m",
        "Annular pipe, distillate downcomer, and vacuum/NCG manifold chase",
    )
    stage_seal_mode: StageSealMode = StageSealMode.FLOAT_ORIFICE
    stage_module_height_m: UncertainRange | None | _AutoSentinel = _AUTO
    stage_module_height_override: UncertainRange | None = None
    stage1_headspace_m: UncertainRange | None = UncertainRange(
        0.16,
        0.20,
        0.24,
        "m",
        "Stage-1 volumetric boiling splash disengagement + wire-mesh demister pad",
    )
    downstream_stage_holdup_kg: UncertainRange | None = UncertainRange(
        1.0,
        1.8,
        2.8,
        "kg",
        "Downstream stage boiling brine tray + inter-stage seal liquid mass per stage",
    )
    dome_areal_mass_kg_m2: UncertainRange | None = UncertainRange(
        14.0,
        20.0,
        28.0,
        "kg/m^2",
        "Ribbed UV-PMMA Fresnel dome + marine bezel + tracking/mount ring (per curved m^2)",
    )
    outrigger_areal_mass_kg_m2: UncertainRange | None = UncertainRange(
        12.0,
        18.0,
        26.0,
        "kg/m^2",
        "Cantilevered 316L support ring over aperture overhang beyond collar footprint",
    )
    aux_equipment_mass_kg: UncertainRange | None = UncertainRange(
        28.0,
        40.0,
        55.0,
        "kg",
        "Vacuum/NCG pump, feed/distillate micro-pumps, sensors, manifolds & buffer battery",
    )
    aux_bay_height_m: UncertainRange | None = UncertainRange(
        0.22,
        0.28,
        0.35,
        "m",
        "Upper spar auxiliary equipment bay immediately below the collar step",
    )
    condenser_base_height_m: UncertainRange | None = UncertainRange(
        0.24,
        0.30,
        0.36,
        "m",
        "Submerged hull condenser shell & fin zone minimum axial height",
    )
    ballast_material: BallastMaterial = BallastMaterial.CAST_IRON
    ballast_density_kg_m3: UncertainRange | None | _AutoSentinel = _AUTO
    ballast_z_offset_m: float = 0.0
    retained_product_mass_kg: float = 0.0
    free_surface_baffle_count: int = 1
    draft_balance_tol_kg: float = 0.5

    def __post_init__(self) -> None:
        if not math.isfinite(self.ballast_z_offset_m) or self.ballast_z_offset_m < 0.0:
            raise ValueError(
                f"ballast_z_offset_m must be finite and >= 0, got {self.ballast_z_offset_m}"
            )
        if (
            not math.isfinite(self.retained_product_mass_kg)
            or self.retained_product_mass_kg < 0.0
        ):
            raise ValueError(
                "retained_product_mass_kg must be finite and >= 0, "
                f"got {self.retained_product_mass_kg}"
            )
        if self.free_surface_baffle_count < 1:
            raise ValueError(
                f"free_surface_baffle_count must be >= 1, got {self.free_surface_baffle_count}"
            )
        if not math.isfinite(self.draft_balance_tol_kg) or self.draft_balance_tol_kg <= 0.0:
            raise ValueError(
                f"draft_balance_tol_kg must be finite and > 0, got {self.draft_balance_tol_kg}"
            )

    def resolved_stage_module_height(self) -> UncertainRange | None:
        """Resolve effective downstream stage module height range, preserving explicit ``None``."""
        if self.stage_module_height_override is not None:
            return self.stage_module_height_override
        if self.stage_module_height_m is _AUTO:
            return STAGE_HEIGHT_PRESETS[self.stage_seal_mode]
        return self.stage_module_height_m

    def resolved_ballast_density(self) -> UncertainRange | None:
        """Resolve effective solid ballast density range, preserving explicit ``None``."""
        if self.ballast_density_kg_m3 is _AUTO:
            return BALLAST_DENSITY_PRESETS[self.ballast_material]
        return self.ballast_density_kg_m3

    @classmethod
    def deterministic_nominal(
        cls,
        *,
        stage_seal_mode: StageSealMode = StageSealMode.FLOAT_ORIFICE,
        ballast_material: BallastMaterial = BallastMaterial.CAST_IRON,
        ballast_z_offset_m: float = 0.0,
        retained_product_mass_kg: float = 0.0,
        free_surface_baffle_count: int = 1,
        draft_balance_tol_kg: float = 0.5,
        stage_module_height_m: float | None = None,
        ballast_density_kg_m3: float | None = None,
    ) -> PackagingAssumptions:
        """Build a zero-width deterministic assumption set at nominal values (fixed dimensions)."""
        base = cls(
            stage_seal_mode=stage_seal_mode,
            ballast_material=ballast_material,
            ballast_z_offset_m=ballast_z_offset_m,
            retained_product_mass_kg=retained_product_mass_kg,
            free_surface_baffle_count=free_surface_baffle_count,
            draft_balance_tol_kg=draft_balance_tol_kg,
        )
        r_stage = base.resolved_stage_module_height()
        r_bal = base.resolved_ballast_density()
        assert (
            base.collar_shell_thickness_m is not None
            and base.spar_shell_thickness_m is not None
            and base.stiffener_mass_factor is not None
            and base.insulation_thickness_m is not None
            and base.radial_service_clearance_m is not None
            and r_stage is not None
            and base.stage1_headspace_m is not None
            and base.downstream_stage_holdup_kg is not None
            and base.dome_areal_mass_kg_m2 is not None
            and base.outrigger_areal_mass_kg_m2 is not None
            and base.aux_equipment_mass_kg is not None
            and base.aux_bay_height_m is not None
            and base.condenser_base_height_m is not None
            and r_bal is not None
        )
        h_val = stage_module_height_m if stage_module_height_m is not None else r_stage.nominal
        b_val = ballast_density_kg_m3 if ballast_density_kg_m3 is not None else r_bal.nominal
        return cls(
            collar_shell_thickness_m=UncertainRange.point(
                base.collar_shell_thickness_m.nominal, "m", base.collar_shell_thickness_m.origin
            ),
            spar_shell_thickness_m=UncertainRange.point(
                base.spar_shell_thickness_m.nominal, "m", base.spar_shell_thickness_m.origin
            ),
            stiffener_mass_factor=UncertainRange.point(
                base.stiffener_mass_factor.nominal, "-", base.stiffener_mass_factor.origin
            ),
            insulation_thickness_m=UncertainRange.point(
                base.insulation_thickness_m.nominal, "m", base.insulation_thickness_m.origin
            ),
            radial_service_clearance_m=UncertainRange.point(
                base.radial_service_clearance_m.nominal, "m", base.radial_service_clearance_m.origin
            ),
            stage_seal_mode=stage_seal_mode,
            stage_module_height_m=UncertainRange.point(h_val, "m", r_stage.origin),
            stage1_headspace_m=UncertainRange.point(
                base.stage1_headspace_m.nominal, "m", base.stage1_headspace_m.origin
            ),
            downstream_stage_holdup_kg=UncertainRange.point(
                base.downstream_stage_holdup_kg.nominal,
                "kg",
                base.downstream_stage_holdup_kg.origin,
            ),
            dome_areal_mass_kg_m2=UncertainRange.point(
                base.dome_areal_mass_kg_m2.nominal, "kg/m^2", base.dome_areal_mass_kg_m2.origin
            ),
            outrigger_areal_mass_kg_m2=UncertainRange.point(
                base.outrigger_areal_mass_kg_m2.nominal,
                "kg/m^2",
                base.outrigger_areal_mass_kg_m2.origin,
            ),
            aux_equipment_mass_kg=UncertainRange.point(
                base.aux_equipment_mass_kg.nominal, "kg", base.aux_equipment_mass_kg.origin
            ),
            aux_bay_height_m=UncertainRange.point(
                base.aux_bay_height_m.nominal, "m", base.aux_bay_height_m.origin
            ),
            condenser_base_height_m=UncertainRange.point(
                base.condenser_base_height_m.nominal, "m", base.condenser_base_height_m.origin
            ),
            ballast_material=ballast_material,
            ballast_density_kg_m3=UncertainRange.point(b_val, "kg/m^3", r_bal.origin),
            ballast_z_offset_m=ballast_z_offset_m,
            retained_product_mass_kg=retained_product_mass_kg,
            free_surface_baffle_count=free_surface_baffle_count,
            draft_balance_tol_kg=draft_balance_tol_kg,
        )


@dataclass(frozen=True, slots=True)
class ComponentMassEntry:
    """Single weighed component with exact vertical span and centroid (base SI)."""

    name: str
    category: Literal["dry", "operating_liquid", "ballast"]
    mass_kg: float
    z_bottom_m: float
    z_top_m: float
    z_cm_m: float
    origin: str


@dataclass(frozen=True, slots=True)
class ScaleSectionBlock:
    """Axisymmetric cylindrical/annular cross-section block in true SI coordinates."""

    label: str
    category: str
    z_bottom_m: float
    z_top_m: float
    r_inner_m: float
    r_outer_m: float


@dataclass(frozen=True, slots=True)
class ScaleSectionGeometry:
    """To-scale cross-section geometry payload for API/UI rendering (base SI)."""

    hull: SparHullGeometry
    waterline_z_m: float
    z_b_m: float
    z_g_m: float | None
    z_m_m: float
    aperture_radius_m: float
    receiver_window_radius_m: float
    collar_usable_radius_m: float
    spar_usable_radius_m: float
    blocks: tuple[ScaleSectionBlock, ...]


@dataclass(frozen=True, slots=True)
class CheckVerdict:
    """Separate structured verdict for fit, mass balance, or stability."""

    name: str
    verdict: FeasibilityVerdict
    margin: UncertainScalar | None
    limiting_component: str
    reason: str


@dataclass(frozen=True, slots=True)
class AreaComparison:
    """Explicit separation of optical, receiver, heat-transfer, and hull physical areas."""

    aperture_area_m2: float
    aperture_diameter_m: float
    collar_outer_diameter_m: float
    radial_overhang_m: float
    overhang_area_m2: float
    receiver_area_m2: float
    receiver_window_diameter_m: float
    receiver_window_thickness_m: float
    spar_gross_diameter_m: float
    spar_gross_area_m2: float
    spar_usable_diameter_m: float
    spar_usable_area_m2: float
    collar_usable_diameter_m: float
    collar_usable_area_m2: float
    spar_receiver_gross_margin_m: float
    spar_receiver_usable_margin_m: float
    spar_receiver_fits: bool
    collar_receiver_radial_margin_m: float
    collar_receiver_axial_margin_m: float
    a_wall_m2: float
    a_wall_excess_m2: float
    folded_hx_extra_height_per_stage_m: float


@dataclass(frozen=True, slots=True)
class MassBudgetSummary:
    """Dry, operating-liquid, and ballast mass budget separated at design draft ``z = 0``."""

    displaced_mass_kg: float
    dry_mass_kg: UncertainScalar
    operating_liquid_mass_kg: UncertainScalar
    unballasted_operating_mass_kg: UncertainScalar
    required_ballast_mass_kg: UncertainScalar
    required_ballast_volume_m3: UncertainScalar
    available_ballast_volume_m3: UncertainScalar
    ballast_height_m: UncertainScalar
    ballast_z_cm_m: UncertainScalar | None
    ballast_density_kg_m3: UncertainScalar
    components_nominal: tuple[ComponentMassEntry, ...]


@dataclass(frozen=True, slots=True)
class StabilitySummary:
    """Balanced-draft initial hydrostatic stability metrics (withheld when unbalanced)."""

    balanced_draft_nominal: bool
    z_b_m: float
    z_m_m: float
    bm_m: float
    i_wp_m4: float
    z_g_m: UncertainScalar | None
    gm_uncorrected_m: UncertainScalar | None
    gm_free_surface_correction_m: UncertainScalar | None
    gm_effective_m: UncertainScalar | None
    provisional_note: str


@dataclass(frozen=True, slots=True)
class SealHydraulicsAdvisory:
    """Inter-stage seal hydraulic head & U-leg routing advisory (unverified in M5)."""

    seal_mode: StageSealMode
    verification_status: SealVerificationStatus
    pressure_and_routing_verified: bool
    max_single_module_static_head_m: float
    max_single_module_static_head_kpa: float
    snapshot_max_delta_p_kpa: float | None
    snapshot_required_static_head_m: float | None
    snapshot_head_shortfall_flag: bool
    note: str


@dataclass(frozen=True, slots=True)
class PhysicalFeasibilityReport:
    """Complete Milestone 5 packaging, mass budget, and hydrostatic stability report (base SI)."""

    overall_verdict: FeasibilityVerdict
    first_failing_constraint: str | None
    first_failing_margin: UncertainScalar | None
    first_failing_reason: str
    fit_check: CheckVerdict
    mass_balance_check: CheckVerdict
    stability_check: CheckVerdict
    spar_spare_height_m: UncertainScalar
    spar_pre_ballast_height_m: UncertainScalar
    hull: SparHullGeometry
    hydrostatics: HullHydrostatics
    m4_fixture: M4HydrostaticFixture
    areas: AreaComparison
    mass_budget: MassBudgetSummary
    stability: StabilitySummary
    section_geometry: ScaleSectionGeometry
    seal_advisory: SealHydraulicsAdvisory
    m4_rao_reference_only: bool
    m4_rao_reference_reason: str
    missing_inputs: tuple[str, ...]
    corner_count: int


# ---------------------------------------------------------------------------
# Internal Deterministic Single-Realization Evaluator
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _PointParams:
    t_shell_c: float
    t_shell_s: float
    stiffener_factor: float
    t_ins: float
    c_service: float
    h_stage: float
    h_stage1_head: float
    m_stage_liquid: float
    dome_areal_mass: float
    outrigger_areal_mass: float
    m_aux: float
    h_aux: float
    h_cond_base: float
    rho_ballast: float


@dataclass(frozen=True, slots=True)
class _RealizationResult:
    areas: AreaComparison
    components: tuple[ComponentMassEntry, ...]
    blocks: tuple[ScaleSectionBlock, ...]
    dry_mass_kg: float
    operating_liquid_mass_kg: float
    unballasted_mass_kg: float
    required_ballast_mass_kg: float
    required_ballast_vol_m3: float
    available_ballast_vol_m3: float
    ballast_height_m: float
    ballast_z_cm_m: float | None
    spar_pre_ballast_height_m: float
    spar_spare_height_m: float
    fit_margin_m: float
    fit_limiting: str
    fit_reason: str
    mass_balanced: bool
    hydro_valid: bool
    mass_margin_kg: float
    mass_limiting: str
    mass_reason: str
    z_g_m: float | None
    gm_uncorr_m: float | None
    gm_fsc_m: float | None
    gm_eff_m: float | None
    i55_est_kg_m2: float | None


def _evaluate_realization(
    config: SimulationConfig,
    hull: SparHullGeometry,
    hydro: HullHydrostatics,
    assumptions: PackagingAssumptions,
    p: _PointParams,
) -> _RealizationResult:
    """Evaluate exact geometry, component masses, flotation balance, and GM for one realization."""
    n_stages = config.n_stages
    n_down = n_stages - 1
    rho_sea = hydro.rho_sw_kg_m3

    # 1. Optical aperture & overhang
    d_ap = 2.0 * math.sqrt(config.aperture_area_m2 / math.pi)
    r_ap = 0.5 * d_ap
    radial_overhang = max(0.0, r_ap - hull.collar_radius_m)
    collar_footprint_m2 = math.pi * hull.collar_radius_m**2
    overhang_area = max(0.0, config.aperture_area_m2 - collar_footprint_m2)
    h_dome = DOME_HEIGHT_TO_DIAMETER_RATIO * d_ap

    # 2. Flat transverse receiver window (A_abs = A_ap / C) & internal diameters
    a_abs = config.aperture_area_m2 / config.concentration_ratio
    d_win = 2.0 * math.sqrt(a_abs / math.pi)
    r_win = 0.5 * d_win
    # Roark clamped circular plate under 105 kPa vacuum, 12 MPa allowable bending stress
    t_win = max(0.010, 0.081 * r_win)

    d_collar_usable = 2.0 * (hull.collar_radius_m - p.t_shell_c - p.t_ins - p.c_service)
    a_collar_usable = 0.25 * math.pi * max(d_collar_usable, 0.0) ** 2
    d_spar_inner = 2.0 * (hull.spar_radius_m - p.t_shell_s)
    a_spar_inner = 0.25 * math.pi * max(d_spar_inner, 0.0) ** 2
    d_spar_usable = 2.0 * (hull.spar_radius_m - p.t_shell_s - p.t_ins - p.c_service)
    a_spar_usable = 0.25 * math.pi * max(d_spar_usable, 0.0) ** 2
    a_spar_gross = math.pi * hull.spar_radius_m**2

    # One-sided radial margins (m per side = (D_bore - D_win) / 2)
    spar_rx_gross_margin = 0.5 * (hull.spar_diameter_m - d_win)
    spar_rx_usable_margin = 0.5 * (d_spar_usable - d_win)
    spar_rx_fits = (spar_rx_gross_margin >= 0.0) and (spar_rx_usable_margin >= 0.0)

    collar_rx_radial_margin = 0.5 * (d_collar_usable - d_win)
    d_pool_1 = max(0.10, min(max(d_collar_usable, 0.10), max(d_win, 0.50)))
    r_pool_1 = 0.5 * d_pool_1
    a_pool_1 = math.pi * r_pool_1**2
    v_pool_1 = config.holdup_mass_1_kg / rho_sea
    # Actual unclamped fluid depth vs minimum 35 mm dry structural receiver pan height
    h_fluid_1 = v_pool_1 / max(a_pool_1, 1.0e-9)
    h_pan_1 = max(0.035, h_fluid_1)
    h_collar_req = (
        WINDOW_FLANGE_HEIGHT_M
        + t_win
        + p.h_stage1_head
        + h_pan_1
        + p.t_ins
        + p.t_shell_c
    )
    collar_rx_axial_margin = hull.collar_total_height_m - h_collar_req

    # 3. Inter-stage heat-transfer area (A_wall) vs usable spar cross-section
    a_wall_excess = max(0.0, config.a_wall_m2 - a_spar_usable)
    dh_hx = (
        a_wall_excess / (FIN_PACKING_DENSITY_M2_M3 * max(a_spar_usable, 1.0e-6))
        if a_wall_excess > 0.0
        else 0.0
    )
    h_stage_eff = p.h_stage + dh_hx

    # 4. Submerged hull condenser, optional onboard bladder storage & spar axial stack
    h_cond = max(p.h_cond_base, config.a_hull_m2 / (math.pi * max(d_spar_inner, 0.10)))
    v_storage_m3 = assumptions.retained_product_mass_kg / RHO_DISTILLATE_REF_KG_M3
    h_storage = (
        v_storage_m3 / max(a_spar_inner, 1.0e-9)
        if assumptions.retained_product_mass_kg > 0.0
        else 0.0
    )
    h_stack = p.h_aux + n_down * h_stage_eff + h_cond + h_storage + BOTTOM_ENDCAP_HEIGHT_M
    h_spar_pre_ballast = hull.spar_length_m - h_stack

    areas = AreaComparison(
        aperture_area_m2=config.aperture_area_m2,
        aperture_diameter_m=d_ap,
        collar_outer_diameter_m=hull.collar_diameter_m,
        radial_overhang_m=radial_overhang,
        overhang_area_m2=overhang_area,
        receiver_area_m2=a_abs,
        receiver_window_diameter_m=d_win,
        receiver_window_thickness_m=t_win,
        spar_gross_diameter_m=hull.spar_diameter_m,
        spar_gross_area_m2=a_spar_gross,
        spar_usable_diameter_m=d_spar_usable,
        spar_usable_area_m2=a_spar_usable,
        collar_usable_diameter_m=d_collar_usable,
        collar_usable_area_m2=a_collar_usable,
        spar_receiver_gross_margin_m=spar_rx_gross_margin,
        spar_receiver_usable_margin_m=spar_rx_usable_margin,
        spar_receiver_fits=spar_rx_fits,
        collar_receiver_radial_margin_m=collar_rx_radial_margin,
        collar_receiver_axial_margin_m=collar_rx_axial_margin,
        a_wall_m2=config.a_wall_m2,
        a_wall_excess_m2=a_wall_excess,
        folded_hx_extra_height_per_stage_m=dh_hx,
    )

    # 5. Component-by-component dry & operating liquid mass budget
    components: list[ComponentMassEntry] = []
    blocks: list[ScaleSectionBlock] = []
    # (mass_kg, z_bottom_m, z_top_m, z_cm_m, r_inner_m, r_outer_m) for pitch inertia I_55
    inertia_terms: list[tuple[float, float, float, float, float, float]] = []

    # 5a. Optical Fresnel dome & mount ring
    m_dome = p.dome_areal_mass * (DOME_CURVED_SURFACE_FACTOR * config.aperture_area_m2)
    z_dome_bot = hull.freeboard_height_m
    z_dome_top = hull.freeboard_height_m + h_dome
    z_dome_cm = z_dome_bot + 0.35 * h_dome
    components.append(
        ComponentMassEntry(
            name="Fresnel optical dome & mount ring",
            category="dry",
            mass_kg=m_dome,
            z_bottom_m=z_dome_bot,
            z_top_m=z_dome_top,
            z_cm_m=z_dome_cm,
            origin="UV-PMMA ribbed dome + marine bezel scaled by 1.35 * A_ap",
        )
    )
    inertia_terms.append((m_dome, z_dome_bot, z_dome_top, z_dome_cm, 0.0, r_ap))
    blocks.append(
        ScaleSectionBlock(
            label="Fresnel Dome (A_ap)",
            category="optics",
            z_bottom_m=z_dome_bot,
            z_top_m=z_dome_top,
            r_inner_m=0.0,
            r_outer_m=r_ap,
        )
    )

    # 5b. Overhanging aperture outrigger ring (if D_ap > D_collar)
    if overhang_area > 0.0:
        m_outrigger = p.outrigger_areal_mass * overhang_area
        components.append(
            ComponentMassEntry(
                name="Aperture overhang outrigger ring",
                category="dry",
                mass_kg=m_outrigger,
                z_bottom_m=hull.freeboard_height_m - 0.030,
                z_top_m=hull.freeboard_height_m + 0.030,
                z_cm_m=hull.freeboard_height_m,
                origin="Cantilevered 316L support ring over max(0, A_ap - pi*R_c^2)",
            )
        )
        inertia_terms.append(
            (
                m_outrigger,
                hull.freeboard_height_m - 0.030,
                hull.freeboard_height_m + 0.030,
                hull.freeboard_height_m,
                hull.collar_radius_m,
                r_ap,
            )
        )
        blocks.append(
            ScaleSectionBlock(
                label="Outrigger Support Ring",
                category="optics",
                z_bottom_m=hull.freeboard_height_m - 0.030,
                z_top_m=hull.freeboard_height_m + 0.030,
                r_inner_m=hull.collar_radius_m,
                r_outer_m=r_ap,
            )
        )

    # 5c. Collar 316L hull shell (wall + bottom step + weather-tight top deck around window)
    a_c_wall = 2.0 * math.pi * hull.collar_radius_m * hull.collar_total_height_m
    a_c_step = math.pi * (hull.collar_radius_m**2 - hull.spar_radius_m**2)
    a_c_deck = max(0.0, math.pi * (hull.collar_radius_m**2 - min(r_win, hull.collar_radius_m) ** 2))
    scale_c = p.t_shell_c * RHO_STEEL_316L_KG_M3 * p.stiffener_factor
    m_c_wall = a_c_wall * scale_c
    m_c_step = a_c_step * scale_c
    m_c_deck = a_c_deck * scale_c
    m_collar = m_c_wall + m_c_step + m_c_deck
    z_c_wall = 0.5 * (hull.freeboard_height_m - hull.collar_draft_m)
    z_collar_cm = (
        m_c_wall * z_c_wall
        + m_c_step * (-hull.collar_draft_m)
        + m_c_deck * hull.freeboard_height_m
    ) / m_collar
    components.append(
        ComponentMassEntry(
            name="Collar pressure hull (316L)",
            category="dry",
            mass_kg=m_collar,
            z_bottom_m=-hull.collar_draft_m,
            z_top_m=hull.freeboard_height_m,
            z_cm_m=z_collar_cm,
            origin="316L cylinder + step ring + top vacuum deck with ring-stiffener factor",
        )
    )
    inertia_terms.append(
        (
            m_collar,
            -hull.collar_draft_m,
            hull.freeboard_height_m,
            z_collar_cm,
            max(0.0, hull.collar_radius_m - p.t_shell_c),
            hull.collar_radius_m,
        )
    )
    blocks.append(
        ScaleSectionBlock(
            label="Collar Hull (316L)",
            category="hull",
            z_bottom_m=-hull.collar_draft_m,
            z_top_m=hull.freeboard_height_m,
            r_inner_m=hull.collar_radius_m - p.t_shell_c,
            r_outer_m=hull.collar_radius_m,
        )
    )

    # 5d. Spar trunk 316L hull shell (cylinder + bottom circular endcap)
    a_s_wall = 2.0 * math.pi * hull.spar_radius_m * hull.spar_length_m
    a_s_bot = math.pi * hull.spar_radius_m**2
    scale_s = p.t_shell_s * RHO_STEEL_316L_KG_M3 * p.stiffener_factor
    m_s_wall = a_s_wall * scale_s
    m_s_bot = a_s_bot * scale_s
    m_spar = m_s_wall + m_s_bot
    z_s_wall = -0.5 * (hull.collar_draft_m + hull.spar_bottom_depth_m)
    z_spar_cm = (m_s_wall * z_s_wall + m_s_bot * (-hull.spar_bottom_depth_m)) / m_spar
    components.append(
        ComponentMassEntry(
            name="Spar trunk pressure hull (316L)",
            category="dry",
            mass_kg=m_spar,
            z_bottom_m=-hull.spar_bottom_depth_m,
            z_top_m=-hull.collar_draft_m,
            z_cm_m=z_spar_cm,
            origin="316L cylinder + bottom bulkhead cap with ring-stiffener factor",
        )
    )
    inertia_terms.append(
        (
            m_spar,
            -hull.spar_bottom_depth_m,
            -hull.collar_draft_m,
            z_spar_cm,
            max(0.0, hull.spar_radius_m - p.t_shell_s),
            hull.spar_radius_m,
        )
    )
    blocks.append(
        ScaleSectionBlock(
            label="Spar Hull (316L)",
            category="hull",
            z_bottom_m=-hull.spar_bottom_depth_m,
            z_top_m=-hull.collar_draft_m,
            r_inner_m=hull.spar_radius_m - p.t_shell_s,
            r_outer_m=hull.spar_radius_m,
        )
    )

    # 5e. Watertight buoyant damping plate (stiffened 316L skin + syntactic-foam core)
    a_plate_skin = (
        2.0 * math.pi * (hull.plate_radius_m**2 - hull.spar_radius_m**2)
        + 2.0 * math.pi * hull.plate_radius_m * hull.plate_thickness_m
    )
    m_plate_skin = a_plate_skin * p.t_shell_c * RHO_STEEL_316L_KG_M3 * DAMPING_PLATE_RIB_FACTOR
    m_plate_core = hydro.v_plate_m3 * RHO_SYNTACTIC_FOAM_KG_M3
    m_plate = m_plate_skin + m_plate_core
    z_plate_cm = -0.5 * (hull.spar_bottom_depth_m + hull.plate_bottom_depth_m)
    components.append(
        ComponentMassEntry(
            name="Watertight damping plate (316L + syntactic foam)",
            category="dry",
            mass_kg=m_plate,
            z_bottom_m=-hull.plate_bottom_depth_m,
            z_top_m=-hull.spar_bottom_depth_m,
            z_cm_m=z_plate_cm,
            origin="Stiffened 316L annular skin (1.30x rib factor) + 120 kg/m^3 foam core",
        )
    )
    inertia_terms.append(
        (
            m_plate,
            -hull.plate_bottom_depth_m,
            -hull.spar_bottom_depth_m,
            z_plate_cm,
            0.0,
            hull.plate_radius_m,
        )
    )
    blocks.append(
        ScaleSectionBlock(
            label="Buoyant Damping Plate",
            category="hull",
            z_bottom_m=-hull.plate_bottom_depth_m,
            z_top_m=-hull.spar_bottom_depth_m,
            r_inner_m=0.0,
            r_outer_m=hull.plate_radius_m,
        )
    )

    # 5f. Quartz receiver window & Stage-1 volumetric absorber pan (collar placement)
    m_quartz = math.pi * r_win**2 * t_win * RHO_QUARTZ_KG_M3
    m_win_bezel = 2.0 * math.pi * r_win * 0.040 * 0.012 * RHO_STEEL_316L_KG_M3
    m_window_total = m_quartz + m_win_bezel
    z_win_top = hull.freeboard_height_m - WINDOW_UPPER_BEZEL_M
    z_win_bot = z_win_top - t_win
    components.append(
        ComponentMassEntry(
            name="Quartz receiver window & clamping flange",
            category="dry",
            mass_kg=m_window_total,
            z_bottom_m=z_win_bot,
            z_top_m=z_win_top,
            z_cm_m=0.5 * (z_win_bot + z_win_top),
            origin=(
                "Fused silica (2,203 kg/m^3, Roark 105 kPa vacuum thickness) + 316L bezel "
                "(20 mm upper bezel + 30 mm lower seal)"
            ),
        )
    )
    inertia_terms.append(
        (m_window_total, z_win_bot, z_win_top, 0.5 * (z_win_bot + z_win_top), 0.0, r_win)
    )
    blocks.append(
        ScaleSectionBlock(
            label="Stage-1 Quartz Window (Collar)",
            category="receiver",
            z_bottom_m=z_win_bot,
            z_top_m=z_win_top,
            r_inner_m=0.0,
            r_outer_m=r_win,
        )
    )
    # Ghost outline showing rejected spar placement when D_win > D_spar_usable
    if not spar_rx_fits:
        ghost_label = (
            f"Rejected Spar Receiver (D_win={d_win:.3f}m > "
            f"Ø{hull.spar_diameter_m:.2f}m gross spar)"
            if spar_rx_gross_margin < 0.0
            else (
                f"Rejected Spar Receiver (D_win={d_win:.3f}m > "
                f"Ø{d_spar_usable:.2f}m usable spar bore)"
            )
        )
        blocks.append(
            ScaleSectionBlock(
                label=ghost_label,
                category="rejected_ghost",
                z_bottom_m=-hull.collar_draft_m - t_win,
                z_top_m=-hull.collar_draft_m,
                r_inner_m=0.0,
                r_outer_m=r_win,
            )
        )

    z_pool1_bot = -hull.collar_draft_m + p.t_shell_c + p.t_ins
    z_pool1_fluid_top = z_pool1_bot + h_fluid_1
    z_pan1_top = z_pool1_bot + h_pan_1
    a_pan_1 = a_pool_1 + 2.0 * math.pi * r_pool_1 * (h_pan_1 + 0.060)
    m_stage1_hw = a_pan_1 * 0.002 * RHO_CUNI_90_10_KG_M3 + 4.5
    z_s1_hw_top = z_pan1_top + p.h_stage1_head
    z_s1_hw_cm = z_pool1_bot + 0.5 * (h_pan_1 + p.h_stage1_head)
    components.append(
        ComponentMassEntry(
            name="Stage-1 absorber basin & demister hardware",
            category="dry",
            mass_kg=m_stage1_hw,
            z_bottom_m=z_pool1_bot,
            z_top_m=z_s1_hw_top,
            z_cm_m=z_s1_hw_cm,
            origin=(
                "90-10 CuNi volumetric basin (min 35 mm pan structural reservation, 2 mm wall) "
                "+ stainless wire-mesh demister & ring"
            ),
        )
    )
    inertia_terms.append((m_stage1_hw, z_pool1_bot, z_s1_hw_top, z_s1_hw_cm, 0.0, r_pool_1))
    components.append(
        ComponentMassEntry(
            name="Stage-1 boiling seawater inventory (M_1)",
            category="operating_liquid",
            mass_kg=config.holdup_mass_1_kg,
            z_bottom_m=z_pool1_bot,
            z_top_m=z_pool1_fluid_top,
            z_cm_m=z_pool1_bot + 0.5 * h_fluid_1,
            origin=(
                "SimulationConfig.holdup_mass_1_kg (unclamped fluid depth "
                f"{1000.0 * h_fluid_1:.1f} mm over {a_pool_1:.3f} m^2)"
            ),
        )
    )
    inertia_terms.append(
        (
            config.holdup_mass_1_kg,
            z_pool1_bot,
            z_pool1_fluid_top,
            z_pool1_bot + 0.5 * h_fluid_1,
            0.0,
            r_pool_1,
        )
    )
    blocks.append(
        ScaleSectionBlock(
            label="Stage-1 Brine Pool (M_1)",
            category="liquid",
            z_bottom_m=z_pool1_bot,
            z_top_m=z_pool1_fluid_top,
            r_inner_m=0.0,
            r_outer_m=r_pool_1,
        )
    )

    # 5g. Closed-cell marine PIR insulation jacket (collar wall + collar step ring + spar stages)
    h_ins_spar = n_down * h_stage_eff
    v_ins_c_wall = (
        2.0 * math.pi * (hull.collar_radius_m - p.t_shell_c) * hull.collar_total_height_m * p.t_ins
    )
    v_ins_c_step = a_c_step * p.t_ins
    v_ins_spar = 2.0 * math.pi * (hull.spar_radius_m - p.t_shell_s) * h_ins_spar * p.t_ins
    m_ins_c_wall = v_ins_c_wall * RHO_PIR_INSULATION_KG_M3
    m_ins_c_step = v_ins_c_step * RHO_PIR_INSULATION_KG_M3
    m_ins_s = v_ins_spar * RHO_PIR_INSULATION_KG_M3
    m_ins = m_ins_c_wall + m_ins_c_step + m_ins_s
    z_ins_s_cm = -hull.collar_draft_m - p.h_aux - 0.5 * h_ins_spar
    z_ins_cm = (
        m_ins_c_wall * z_c_wall
        + m_ins_c_step * (-hull.collar_draft_m)
        + m_ins_s * z_ins_s_cm
    ) / max(m_ins, 1.0e-12)
    z_ins_bot = (
        -hull.collar_draft_m
        if h_ins_spar == 0.0
        else -hull.collar_draft_m - p.h_aux - h_ins_spar
    )
    components.append(
        ComponentMassEntry(
            name="Marine PIR thermal insulation jacket",
            category="dry",
            mass_kg=m_ins,
            z_bottom_m=z_ins_bot,
            z_top_m=hull.freeboard_height_m,
            z_cm_m=z_ins_cm,
            origin="Closed-cell PIR foam (48 kg/m^3) lining collar wall/step + heated MED spar",
        )
    )
    inertia_terms.append(
        (
            m_ins_c_wall,
            -hull.collar_draft_m,
            hull.freeboard_height_m,
            z_c_wall,
            max(0.0, hull.collar_radius_m - p.t_shell_c - p.t_ins),
            max(0.0, hull.collar_radius_m - p.t_shell_c),
        )
    )
    inertia_terms.append(
        (
            m_ins_c_step,
            -hull.collar_draft_m,
            -hull.collar_draft_m + p.t_ins,
            -hull.collar_draft_m,
            hull.spar_radius_m,
            hull.collar_radius_m,
        )
    )
    if m_ins_s > 0.0:
        inertia_terms.append(
            (
                m_ins_s,
                z_ins_bot,
                -hull.collar_draft_m - p.h_aux,
                z_ins_s_cm,
                max(0.0, hull.spar_radius_m - p.t_shell_s - p.t_ins),
                max(0.0, hull.spar_radius_m - p.t_shell_s),
            )
        )

    # 5h. Upper spar auxiliary equipment bay
    z_aux_top = -hull.collar_draft_m
    z_aux_bot = z_aux_top - p.h_aux
    r_stage_vis = max(0.05, 0.5 * d_spar_usable)
    components.append(
        ComponentMassEntry(
            name="Auxiliary equipment bay (pumps, vacuum, battery)",
            category="dry",
            mass_kg=p.m_aux,
            z_bottom_m=z_aux_bot,
            z_top_m=z_aux_top,
            z_cm_m=0.5 * (z_aux_bot + z_aux_top),
            origin="Vacuum/NCG pump, feed/distillate micro-pumps, valves, sensors & buffer battery",
        )
    )
    inertia_terms.append(
        (p.m_aux, z_aux_bot, z_aux_top, 0.5 * (z_aux_bot + z_aux_top), 0.0, r_stage_vis)
    )
    blocks.append(
        ScaleSectionBlock(
            label="Aux / Vacuum / Pump Bay",
            category="equipment",
            z_bottom_m=z_aux_bot,
            z_top_m=z_aux_top,
            r_inner_m=0.0,
            r_outer_m=r_stage_vis,
        )
    )

    # 5i. Downstream N - 1 MED stage cassettes (dry CuNi walls/fins + tray liquid inventory)
    seal_hw_kg = 3.5 if assumptions.stage_seal_mode is StageSealMode.FLOAT_ORIFICE else 6.0
    m_wall_sheet_per_stage = (
        max(a_spar_usable, config.a_wall_m2) * WALL_SHEET_THICKNESS_M * RHO_CUNI_90_10_KG_M3
    )
    m_tray_rim_per_stage = (
        math.pi * max(d_spar_usable, 0.10) * 0.080 * WALL_SHEET_THICKNESS_M * RHO_CUNI_90_10_KG_M3
    )
    m_stage_dry_each = m_wall_sheet_per_stage + m_tray_rim_per_stage + seal_hw_kg
    h_fluid_stage = (p.m_stage_liquid / rho_sea) / max(a_spar_usable, 1.0e-6)

    z_cursor = z_aux_bot
    for stage_num in range(2, n_stages + 1):
        z_st_top = z_cursor
        z_st_bot = z_cursor - h_stage_eff
        z_cursor = z_st_bot
        z_st_cm = 0.5 * (z_st_bot + z_st_top)
        components.append(
            ComponentMassEntry(
                name=f"MED Stage {stage_num} CuNi cassette & seal",
                category="dry",
                mass_kg=m_stage_dry_each,
                z_bottom_m=z_st_bot,
                z_top_m=z_st_top,
                z_cm_m=z_st_cm,
                origin=(
                    f"90-10 CuNi wall/fins (max(A_wall, A_spar_usable), 1.5 mm) + "
                    f"80 mm structural splash-lip rim + {assumptions.stage_seal_mode.value} hw"
                ),
            )
        )
        inertia_terms.append((m_stage_dry_each, z_st_bot, z_st_top, z_st_cm, 0.0, r_stage_vis))
        components.append(
            ComponentMassEntry(
                name=f"MED Stage {stage_num} brine tray liquid",
                category="operating_liquid",
                mass_kg=p.m_stage_liquid,
                z_bottom_m=z_st_bot,
                z_top_m=z_st_bot + h_fluid_stage,
                z_cm_m=z_st_bot + 0.5 * h_fluid_stage,
                origin=(
                    "Downstream stage boiling brine tray liquid "
                    f"(unclamped depth {1000.0 * h_fluid_stage:.1f} mm inside 80 mm splash rim)"
                ),
            )
        )
        inertia_terms.append(
            (
                p.m_stage_liquid,
                z_st_bot,
                z_st_bot + h_fluid_stage,
                z_st_bot + 0.5 * h_fluid_stage,
                0.0,
                r_stage_vis,
            )
        )
        blocks.append(
            ScaleSectionBlock(
                label=f"Stage {stage_num}",
                category="stage",
                z_bottom_m=z_st_bot,
                z_top_m=z_st_top,
                r_inner_m=0.0,
                r_outer_m=r_stage_vis,
            )
        )

    # 5j. Submerged hull condenser & optional pressed-full onboard distillate bladder
    z_cond_top = z_cursor
    z_cond_bot = z_cond_top - h_cond
    r_spar_in_vis = max(0.05, 0.5 * d_spar_inner)
    m_cond = max(config.a_hull_m2, 0.25) * 0.002 * RHO_CUNI_90_10_KG_M3 + 12.0
    components.append(
        ComponentMassEntry(
            name="Submerged hull condenser & distillate header",
            category="dry",
            mass_kg=m_cond,
            z_bottom_m=z_cond_bot,
            z_top_m=z_cond_top,
            z_cm_m=0.5 * (z_cond_bot + z_cond_top),
            origin="90-10 CuNi hull condenser fins + distillate collection header",
        )
    )
    inertia_terms.append(
        (m_cond, z_cond_bot, z_cond_top, 0.5 * (z_cond_bot + z_cond_top), 0.0, r_spar_in_vis)
    )
    blocks.append(
        ScaleSectionBlock(
            label="Submerged Hull Condenser",
            category="condenser",
            z_bottom_m=z_cond_bot,
            z_top_m=z_cond_top,
            r_inner_m=0.0,
            r_outer_m=r_spar_in_vis,
        )
    )

    if assumptions.retained_product_mass_kg > 0.0:
        z_storage_top = z_cond_bot
        z_storage_bot = z_cond_bot - h_storage
        z_storage_cm = 0.5 * (z_storage_bot + z_storage_top)
        components.append(
            ComponentMassEntry(
                name="Retained onboard freshwater bladder",
                category="operating_liquid",
                mass_kg=assumptions.retained_product_mass_kg,
                z_bottom_m=z_storage_bot,
                z_top_m=z_storage_top,
                z_cm_m=z_storage_cm,
                origin=(
                    "Pressed-full flexible elastomeric potable-water bladder "
                    f"({RHO_DISTILLATE_REF_KG_M3:.4f} kg/m^3; zero air-water free surface)"
                ),
            )
        )
        inertia_terms.append(
            (
                assumptions.retained_product_mass_kg,
                z_storage_bot,
                z_storage_top,
                z_storage_cm,
                0.0,
                r_spar_in_vis,
            )
        )
        blocks.append(
            ScaleSectionBlock(
                label="Onboard Distillate Bladder",
                category="storage",
                z_bottom_m=z_storage_bot,
                z_top_m=z_storage_top,
                r_inner_m=0.0,
                r_outer_m=r_spar_in_vis,
            )
        )

    # 6. Totals before ballast, required ballast, and available ballast cavity
    dry_mass = sum(c.mass_kg for c in components if c.category == "dry")
    liquid_mass = sum(c.mass_kg for c in components if c.category == "operating_liquid")
    unballasted_mass = dry_mass + liquid_mass
    req_ballast_mass = hydro.m_disp_kg - unballasted_mass

    avail_ballast_height_raw = h_spar_pre_ballast - assumptions.ballast_z_offset_m
    avail_ballast_height = max(0.0, avail_ballast_height_raw)
    avail_ballast_vol = avail_ballast_height * a_spar_inner

    if req_ballast_mass >= 0.0:
        req_ballast_vol = req_ballast_mass / p.rho_ballast
        ballast_height = req_ballast_vol / max(a_spar_inner, 1.0e-9)
    else:
        req_ballast_vol = 0.0
        ballast_height = 0.0

    h_spar_spare = h_spar_pre_ballast - (ballast_height + assumptions.ballast_z_offset_m)

    # 7. Fit check margin (worst of collar radial, collar axial, and spar axial spare height)
    fit_candidates: list[tuple[float, str, str]] = [
        (
            collar_rx_radial_margin,
            "Collar receiver radial clearance",
            (
                f"One-sided radial gap {collar_rx_radial_margin:+.3f} m "
                f"(R_win={r_win:.3f} m vs usable collar radius {0.5 * d_collar_usable:.3f} m; "
                f"spar placement rejected at R_s={hull.spar_radius_m:.3f} m)"
                if not spar_rx_fits
                else f"One-sided radial gap {collar_rx_radial_margin:+.3f} m "
                f"(R_win={r_win:.3f} m vs usable collar radius {0.5 * d_collar_usable:.3f} m)"
            ),
        ),
        (
            collar_rx_axial_margin,
            "Collar Stage-1 axial height",
            f"Collar required height {h_collar_req:.3f} m vs total collar height "
            f"{hull.collar_total_height_m:.3f} m",
        ),
        (
            h_spar_spare,
            f"Spar axial stack + ballast ({n_stages} stages, {assumptions.stage_seal_mode.value})",
            f"Stack {h_stack:.3f} m + ballast {ballast_height:.3f} m + offset "
            f"{assumptions.ballast_z_offset_m:.3f} m vs spar length {hull.spar_length_m:.3f} m",
        ),
    ]
    fit_margin, fit_limiting, fit_reason = min(fit_candidates, key=lambda item: item[0])

    # 8. Flotation & ballast cavity mass balance check (NO invisible ballast!)
    max_ballast_mass_fit = avail_ballast_vol * p.rho_ballast
    if req_ballast_mass < -assumptions.draft_balance_tol_kg:
        mass_balanced = False
        mass_margin_kg = req_ballast_mass  # negative: overweight by |req_ballast_mass|
        mass_limiting = "Overweight at design waterline (z = 0)"
        mass_reason = (
            f"Unballasted operating mass {unballasted_mass:.1f} kg exceeds displaced mass "
            f"{hydro.m_disp_kg:.1f} kg by {-req_ballast_mass:.1f} kg"
        )
        ballast_z_cm: float | None = None
    elif avail_ballast_height_raw < -1.0e-12 or req_ballast_vol > avail_ballast_vol + 1.0e-12:
        mass_balanced = False
        mass_margin_kg = (
            avail_ballast_height_raw * a_spar_inner * p.rho_ballast - max(req_ballast_mass, 0.0)
            if avail_ballast_height_raw < -1.0e-12
            else max_ballast_mass_fit - req_ballast_mass
        )
        mass_limiting = "Insufficient spar ballast cavity volume"
        mass_reason = (
            f"Required ballast {req_ballast_mass:.1f} kg ({req_ballast_vol:.3f} m^3 at "
            f"{p.rho_ballast:.0f} kg/m^3) exceeds available cavity {avail_ballast_vol:.3f} m^3 "
            f"(capacity {max_ballast_mass_fit:.1f} kg, pre-ballast height "
            f"{h_spar_pre_ballast:.3f} m)"
        )
        ballast_z_cm = None
    else:
        mass_balanced = True
        mass_margin_kg = min(
            hydro.m_disp_kg - unballasted_mass,
            max_ballast_mass_fit - req_ballast_mass,
        )
        mass_limiting = "Solid ballast cavity capacity"
        mass_reason = (
            f"Balanced at z = 0 with {req_ballast_mass:.1f} kg "
            f"{assumptions.ballast_material.value} ballast "
            f"({req_ballast_vol:.3f} / {avail_ballast_vol:.3f} m^3 cavity used)"
        )
        z_bal_bot = (
            -hull.spar_bottom_depth_m + BOTTOM_ENDCAP_HEIGHT_M + assumptions.ballast_z_offset_m
        )
        z_bal_top = z_bal_bot + ballast_height
        ballast_z_cm = 0.5 * (z_bal_bot + z_bal_top)
        if req_ballast_mass > 0.0:
            components.append(
                ComponentMassEntry(
                    name=f"Internal solid ballast ({assumptions.ballast_material.value})",
                    category="ballast",
                    mass_kg=req_ballast_mass,
                    z_bottom_m=z_bal_bot,
                    z_top_m=z_bal_top,
                    z_cm_m=ballast_z_cm,
                    origin=(
                        f"{assumptions.ballast_material.value} ({p.rho_ballast:.0f} kg/m^3), "
                        f"z_offset={assumptions.ballast_z_offset_m:.3f} m"
                    ),
                )
            )
            inertia_terms.append(
                (req_ballast_mass, z_bal_bot, z_bal_top, ballast_z_cm, 0.0, r_spar_in_vis)
            )
            blocks.append(
                ScaleSectionBlock(
                    label=f"Solid Ballast ({assumptions.ballast_material.value})",
                    category="ballast",
                    z_bottom_m=z_bal_bot,
                    z_top_m=z_bal_top,
                    r_inner_m=0.0,
                    r_outer_m=r_spar_in_vis,
                )
            )

    # 9. Balanced-draft stability (strictly gated on BOTH flotation balance AND hull containment)
    hydro_valid = mass_balanced and (fit_margin >= -1.0e-12)
    if hydro_valid:
        total_loaded_mass = sum(c.mass_kg for c in components)
        if abs(total_loaded_mass - hydro.m_disp_kg) > assumptions.draft_balance_tol_kg:
            mass_balanced = False
            hydro_valid = False
            z_g: float | None = None
            gm_uncorr: float | None = None
            gm_fsc: float | None = None
            gm_eff: float | None = None
            i55_est: float | None = None
        else:
            z_g = sum(c.mass_kg * c.z_cm_m for c in components) / total_loaded_mass
            gm_uncorr = hydro.z_m_m - z_g
            i_fs_1 = 0.25 * math.pi * r_pool_1**4
            i_fs_tray = 0.25 * math.pi * (0.5 * max(d_spar_usable, 0.0)) ** 4
            baffle_sq = float(assumptions.free_surface_baffle_count**2)
            gm_fsc = rho_sea * (i_fs_1 + float(n_down) * i_fs_tray) / (
                total_loaded_mass * baffle_sq
            )
            gm_eff = gm_uncorr - gm_fsc
            i55_est = sum(
                m
                * (
                    0.25 * (r_out**2 + r_in**2)
                    + (z_top - z_bot) ** 2 / 12.0
                    + (z_cm - z_g) ** 2
                )
                for m, z_bot, z_top, z_cm, r_in, r_out in inertia_terms
            )
    else:
        z_g = None
        gm_uncorr = None
        gm_fsc = None
        gm_eff = None
        i55_est = None

    return _RealizationResult(
        areas=areas,
        components=tuple(components),
        blocks=tuple(blocks),
        dry_mass_kg=dry_mass,
        operating_liquid_mass_kg=liquid_mass,
        unballasted_mass_kg=unballasted_mass,
        required_ballast_mass_kg=req_ballast_mass,
        required_ballast_vol_m3=req_ballast_vol,
        available_ballast_vol_m3=avail_ballast_vol,
        ballast_height_m=ballast_height,
        ballast_z_cm_m=ballast_z_cm,
        spar_pre_ballast_height_m=h_spar_pre_ballast,
        spar_spare_height_m=h_spar_spare,
        fit_margin_m=fit_margin,
        fit_limiting=fit_limiting,
        fit_reason=fit_reason,
        mass_balanced=mass_balanced,
        hydro_valid=hydro_valid,
        mass_margin_kg=mass_margin_kg,
        mass_limiting=mass_limiting,
        mass_reason=mass_reason,
        z_g_m=z_g,
        gm_uncorr_m=gm_uncorr,
        gm_fsc_m=gm_fsc,
        gm_eff_m=gm_eff,
        i55_est_kg_m2=i55_est,
    )


@dataclass(frozen=True, slots=True)
class _VectorizedCorners:
    """Exact NumPy arrays evaluated across all unique vertices of the 14-D uncertainty box."""

    params_matrix: tuple[NDArray[np.float64], ...]
    dry_mass_kg: NDArray[np.float64]
    operating_liquid_mass_kg: NDArray[np.float64]
    unballasted_mass_kg: NDArray[np.float64]
    required_ballast_mass_kg: NDArray[np.float64]
    required_ballast_vol_m3: NDArray[np.float64]
    available_ballast_vol_m3: NDArray[np.float64]
    ballast_height_m: NDArray[np.float64]
    ballast_z_cm_m: NDArray[np.float64]
    spar_pre_ballast_height_m: NDArray[np.float64]
    spar_spare_height_m: NDArray[np.float64]
    fit_margin_m: NDArray[np.float64]
    mass_balanced: NDArray[np.bool_]
    hydro_valid: NDArray[np.bool_]
    mass_margin_kg: NDArray[np.float64]
    z_g_m: NDArray[np.float64]
    gm_uncorr_m: NDArray[np.float64]
    gm_fsc_m: NDArray[np.float64]
    gm_eff_m: NDArray[np.float64]


def _build_corner_param_arrays(
    ranges: tuple[UncertainRange, ...],
) -> tuple[NDArray[np.float64], ...]:
    """Build exact 1-D vertex arrays over the active dimensions of the 14-D hypercube."""
    active_dims = [idx for idx, rng in enumerate(ranges) if rng.high > rng.low]
    n_active = len(active_dims)
    n_corners = 1 << n_active
    bits = _HYPERCUBE_BITS_14[:n_corners, :n_active]
    active_col = {dim_idx: col for col, dim_idx in enumerate(active_dims)}
    arrays: list[NDArray[np.float64]] = []
    for dim_idx, rng in enumerate(ranges):
        if dim_idx in active_col:
            mask = bits[:, active_col[dim_idx]]
            arrays.append(np.where(mask, rng.high, rng.low).astype(np.float64))
        else:
            arrays.append(np.full(n_corners, rng.nominal, dtype=np.float64))
    return tuple(arrays)


def _extract_point_params(
    params_matrix: tuple[NDArray[np.float64], ...],
    idx: int,
) -> _PointParams:
    return _PointParams(
        t_shell_c=float(params_matrix[0][idx]),
        t_shell_s=float(params_matrix[1][idx]),
        stiffener_factor=float(params_matrix[2][idx]),
        t_ins=float(params_matrix[3][idx]),
        c_service=float(params_matrix[4][idx]),
        h_stage=float(params_matrix[5][idx]),
        h_stage1_head=float(params_matrix[6][idx]),
        m_stage_liquid=float(params_matrix[7][idx]),
        dome_areal_mass=float(params_matrix[8][idx]),
        outrigger_areal_mass=float(params_matrix[9][idx]),
        m_aux=float(params_matrix[10][idx]),
        h_aux=float(params_matrix[11][idx]),
        h_cond_base=float(params_matrix[12][idx]),
        rho_ballast=float(params_matrix[13][idx]),
    )


def _evaluate_corners_vectorized(
    config: SimulationConfig,
    hull: SparHullGeometry,
    hydro: HullHydrostatics,
    assumptions: PackagingAssumptions,
    ranges: tuple[UncertainRange, ...],
) -> _VectorizedCorners:
    """Vectorized exact replica of ``_evaluate_realization`` across all ``2^k`` box corners."""
    params_matrix = _build_corner_param_arrays(ranges)
    (
        t_shell_c,
        t_shell_s,
        stiffener_factor,
        t_ins,
        c_service,
        h_stage,
        h_stage1_head,
        m_stage_liquid,
        dome_areal_mass,
        outrigger_areal_mass,
        m_aux,
        h_aux,
        h_cond_base,
        rho_ballast,
    ) = params_matrix

    n_stages = config.n_stages
    n_down = n_stages - 1
    rho_sea = hydro.rho_sw_kg_m3

    # 1. Optical aperture & receiver window (scalars independent of the 14 uncertain params)
    d_ap = 2.0 * math.sqrt(config.aperture_area_m2 / math.pi)
    h_dome = DOME_HEIGHT_TO_DIAMETER_RATIO * d_ap
    collar_footprint_m2 = math.pi * hull.collar_radius_m**2
    overhang_area = max(0.0, config.aperture_area_m2 - collar_footprint_m2)

    a_abs = config.aperture_area_m2 / config.concentration_ratio
    d_win = 2.0 * math.sqrt(a_abs / math.pi)
    r_win = 0.5 * d_win
    t_win = max(0.010, 0.081 * r_win)

    # 2. Internal bores & collar margins
    d_collar_usable = 2.0 * (hull.collar_radius_m - t_shell_c - t_ins - c_service)
    d_spar_inner = 2.0 * (hull.spar_radius_m - t_shell_s)
    a_spar_inner = 0.25 * math.pi * np.maximum(d_spar_inner, 0.0) ** 2
    d_spar_usable = 2.0 * (hull.spar_radius_m - t_shell_s - t_ins - c_service)
    a_spar_usable = 0.25 * math.pi * np.maximum(d_spar_usable, 0.0) ** 2

    collar_rx_radial_margin = 0.5 * (d_collar_usable - d_win)
    d_pool_1 = np.maximum(0.10, np.minimum(np.maximum(d_collar_usable, 0.10), max(d_win, 0.50)))
    r_pool_1 = 0.5 * d_pool_1
    a_pool_1 = math.pi * r_pool_1**2
    v_pool_1 = config.holdup_mass_1_kg / rho_sea
    h_fluid_1 = v_pool_1 / np.maximum(a_pool_1, 1.0e-9)
    h_pan_1 = np.maximum(0.035, h_fluid_1)
    h_collar_req = (
        WINDOW_FLANGE_HEIGHT_M + t_win + h_stage1_head + h_pan_1 + t_ins + t_shell_c
    )
    collar_rx_axial_margin = hull.collar_total_height_m - h_collar_req

    # 3. Folded HX & spar stack including optional onboard bladder storage
    a_wall_excess = np.maximum(0.0, config.a_wall_m2 - a_spar_usable)
    dh_hx = np.where(
        a_wall_excess > 0.0,
        a_wall_excess / (FIN_PACKING_DENSITY_M2_M3 * np.maximum(a_spar_usable, 1.0e-6)),
        0.0,
    )
    h_stage_eff = h_stage + dh_hx

    h_cond = np.maximum(h_cond_base, config.a_hull_m2 / (math.pi * np.maximum(d_spar_inner, 0.10)))
    if assumptions.retained_product_mass_kg > 0.0:
        v_storage_m3 = assumptions.retained_product_mass_kg / RHO_DISTILLATE_REF_KG_M3
        h_storage = v_storage_m3 / np.maximum(a_spar_inner, 1.0e-9)
    else:
        h_storage = np.zeros_like(t_shell_c)

    h_stack = h_aux + n_down * h_stage_eff + h_cond + h_storage + BOTTOM_ENDCAP_HEIGHT_M
    h_spar_pre_ballast = hull.spar_length_m - h_stack

    # 4. Dry & operating liquid masses + first moments (m * z_cm)
    m_dome = dome_areal_mass * (DOME_CURVED_SURFACE_FACTOR * config.aperture_area_m2)
    z_dome_cm = hull.freeboard_height_m + 0.35 * h_dome

    if overhang_area > 0.0:
        m_outrigger = outrigger_areal_mass * overhang_area
        mz_outrigger = m_outrigger * hull.freeboard_height_m
    else:
        m_outrigger = np.zeros_like(t_shell_c)
        mz_outrigger = np.zeros_like(t_shell_c)

    a_c_wall = 2.0 * math.pi * hull.collar_radius_m * hull.collar_total_height_m
    a_c_step = math.pi * (hull.collar_radius_m**2 - hull.spar_radius_m**2)
    a_c_deck = max(0.0, math.pi * (hull.collar_radius_m**2 - min(r_win, hull.collar_radius_m) ** 2))
    scale_c = t_shell_c * RHO_STEEL_316L_KG_M3 * stiffener_factor
    m_c_wall = a_c_wall * scale_c
    m_c_step = a_c_step * scale_c
    m_c_deck = a_c_deck * scale_c
    m_collar = m_c_wall + m_c_step + m_c_deck
    z_c_wall = 0.5 * (hull.freeboard_height_m - hull.collar_draft_m)
    mz_collar = (
        m_c_wall * z_c_wall
        + m_c_step * (-hull.collar_draft_m)
        + m_c_deck * hull.freeboard_height_m
    )

    a_s_wall = 2.0 * math.pi * hull.spar_radius_m * hull.spar_length_m
    a_s_bot = math.pi * hull.spar_radius_m**2
    scale_s = t_shell_s * RHO_STEEL_316L_KG_M3 * stiffener_factor
    m_s_wall = a_s_wall * scale_s
    m_s_bot = a_s_bot * scale_s
    m_spar = m_s_wall + m_s_bot
    z_s_wall = -0.5 * (hull.collar_draft_m + hull.spar_bottom_depth_m)
    mz_spar = m_s_wall * z_s_wall + m_s_bot * (-hull.spar_bottom_depth_m)

    a_plate_skin = (
        2.0 * math.pi * (hull.plate_radius_m**2 - hull.spar_radius_m**2)
        + 2.0 * math.pi * hull.plate_radius_m * hull.plate_thickness_m
    )
    m_plate = (
        a_plate_skin * t_shell_c * RHO_STEEL_316L_KG_M3 * DAMPING_PLATE_RIB_FACTOR
        + hydro.v_plate_m3 * RHO_SYNTACTIC_FOAM_KG_M3
    )
    z_plate_cm = -0.5 * (hull.spar_bottom_depth_m + hull.plate_bottom_depth_m)
    mz_plate = m_plate * z_plate_cm

    m_quartz = math.pi * r_win**2 * t_win * RHO_QUARTZ_KG_M3
    m_win_bezel = 2.0 * math.pi * r_win * 0.040 * 0.012 * RHO_STEEL_316L_KG_M3
    m_window_total = m_quartz + m_win_bezel
    z_win_cm = hull.freeboard_height_m - WINDOW_UPPER_BEZEL_M - 0.5 * t_win
    mz_window = m_window_total * z_win_cm

    z_pool1_bot = -hull.collar_draft_m + t_shell_c + t_ins
    a_pan_1 = a_pool_1 + 2.0 * math.pi * r_pool_1 * (h_pan_1 + 0.060)
    m_stage1_hw = a_pan_1 * 0.002 * RHO_CUNI_90_10_KG_M3 + 4.5
    mz_stage1_hw = m_stage1_hw * (z_pool1_bot + 0.5 * (h_pan_1 + h_stage1_head))
    m_liq_1 = config.holdup_mass_1_kg
    mz_liq_1 = m_liq_1 * (z_pool1_bot + 0.5 * h_fluid_1)

    h_ins_spar = n_down * h_stage_eff
    m_ins_c_wall = (
        2.0 * math.pi * (hull.collar_radius_m - t_shell_c) * hull.collar_total_height_m * t_ins
        * RHO_PIR_INSULATION_KG_M3
    )
    m_ins_c_step = a_c_step * t_ins * RHO_PIR_INSULATION_KG_M3
    m_ins_s = (
        2.0 * math.pi * (hull.spar_radius_m - t_shell_s) * h_ins_spar * t_ins
        * RHO_PIR_INSULATION_KG_M3
    )
    m_ins = m_ins_c_wall + m_ins_c_step + m_ins_s
    z_ins_s_cm = -hull.collar_draft_m - h_aux - 0.5 * h_ins_spar
    mz_ins = m_ins_c_wall * z_c_wall + m_ins_c_step * (-hull.collar_draft_m) + m_ins_s * z_ins_s_cm

    z_aux_bot = -hull.collar_draft_m - h_aux
    mz_aux = m_aux * (-hull.collar_draft_m - 0.5 * h_aux)

    seal_hw_kg = 3.5 if assumptions.stage_seal_mode is StageSealMode.FLOAT_ORIFICE else 6.0
    m_stage_dry_each = (
        np.maximum(a_spar_usable, config.a_wall_m2) * WALL_SHEET_THICKNESS_M * RHO_CUNI_90_10_KG_M3
        + math.pi * np.maximum(d_spar_usable, 0.10) * 0.080 * WALL_SHEET_THICKNESS_M
        * RHO_CUNI_90_10_KG_M3
        + seal_hw_kg
    )
    m_stages_dry = n_down * m_stage_dry_each
    mz_stages_dry = m_stages_dry * (z_aux_bot - 0.5 * n_down * h_stage_eff)
    h_fluid_stage = (m_stage_liquid / rho_sea) / np.maximum(a_spar_usable, 1.0e-6)
    m_stages_liq = n_down * m_stage_liquid
    mz_stages_liq = (
        m_stages_liq * (z_aux_bot - 0.5 * (n_down + 1) * h_stage_eff + 0.5 * h_fluid_stage)
        if n_down > 0
        else np.zeros_like(t_shell_c)
    )

    z_cond_top = z_aux_bot - n_down * h_stage_eff
    z_cond_bot = z_cond_top - h_cond
    m_cond = max(config.a_hull_m2, 0.25) * 0.002 * RHO_CUNI_90_10_KG_M3 + 12.0
    mz_cond = m_cond * (z_cond_top - 0.5 * h_cond)

    if assumptions.retained_product_mass_kg > 0.0:
        m_storage = assumptions.retained_product_mass_kg
        mz_storage = m_storage * (z_cond_bot - 0.5 * h_storage)
    else:
        m_storage = 0.0
        mz_storage = np.zeros_like(t_shell_c)

    dry_mass = (
        m_dome
        + m_outrigger
        + m_collar
        + m_spar
        + m_plate
        + m_window_total
        + m_stage1_hw
        + m_ins
        + m_aux
        + m_stages_dry
        + m_cond
    )
    liquid_mass = m_liq_1 + m_stages_liq + m_storage
    unballasted_mass = dry_mass + liquid_mass
    req_ballast_mass = hydro.m_disp_kg - unballasted_mass

    avail_ballast_height_raw = h_spar_pre_ballast - assumptions.ballast_z_offset_m
    avail_ballast_height = np.maximum(0.0, avail_ballast_height_raw)
    avail_ballast_vol = avail_ballast_height * a_spar_inner

    req_ballast_vol = np.where(req_ballast_mass >= 0.0, req_ballast_mass / rho_ballast, 0.0)
    ballast_height = np.where(
        req_ballast_mass >= 0.0,
        req_ballast_vol / np.maximum(a_spar_inner, 1.0e-9),
        0.0,
    )
    h_spar_spare = h_spar_pre_ballast - (ballast_height + assumptions.ballast_z_offset_m)
    fit_margin = np.minimum(
        np.minimum(collar_rx_radial_margin, collar_rx_axial_margin), h_spar_spare
    )

    # 5. Flotation & ballast cavity balance
    max_ballast_mass_fit = avail_ballast_vol * rho_ballast
    overweight = req_ballast_mass < -assumptions.draft_balance_tol_kg
    cavity_short = (~overweight) & (
        (avail_ballast_height_raw < -1.0e-12) | (req_ballast_vol > avail_ballast_vol + 1.0e-12)
    )
    mass_balanced = (~overweight) & (~cavity_short)

    mass_margin_cavity_short = np.where(
        avail_ballast_height_raw < -1.0e-12,
        avail_ballast_height_raw * a_spar_inner * rho_ballast - np.maximum(req_ballast_mass, 0.0),
        max_ballast_mass_fit - req_ballast_mass,
    )
    mass_margin_bal = np.minimum(
        hydro.m_disp_kg - unballasted_mass, max_ballast_mass_fit - req_ballast_mass
    )
    mass_margin = np.where(
        overweight,
        req_ballast_mass,
        np.where(cavity_short, mass_margin_cavity_short, mass_margin_bal),
    )

    z_bal_bot = (
        -hull.spar_bottom_depth_m + BOTTOM_ENDCAP_HEIGHT_M + assumptions.ballast_z_offset_m
    )
    ballast_z_cm_raw = z_bal_bot + 0.5 * ballast_height
    ballast_z_cm = np.where(mass_balanced, ballast_z_cm_raw, np.nan)

    # 6. Hydrostatic stability gated on BOTH flotation balance AND hull containment
    total_loaded_mass = unballasted_mass + np.maximum(req_ballast_mass, 0.0)
    within_draft_tol = (
        np.abs(total_loaded_mass - hydro.m_disp_kg) <= assumptions.draft_balance_tol_kg
    )
    mass_balanced = mass_balanced & within_draft_tol
    hydro_valid = mass_balanced & (fit_margin >= -1.0e-12)

    mz_unbal = (
        m_dome * z_dome_cm
        + mz_outrigger
        + mz_collar
        + mz_spar
        + mz_plate
        + mz_window
        + mz_stage1_hw
        + mz_liq_1
        + mz_ins
        + mz_aux
        + mz_stages_dry
        + mz_stages_liq
        + mz_cond
        + mz_storage
    )
    mz_bal = np.where(req_ballast_mass > 0.0, req_ballast_mass * ballast_z_cm_raw, 0.0)
    z_g_raw = (mz_unbal + mz_bal) / total_loaded_mass
    gm_uncorr_raw = hydro.z_m_m - z_g_raw

    i_fs_1 = 0.25 * math.pi * r_pool_1**4
    i_fs_tray = 0.25 * math.pi * (0.5 * np.maximum(d_spar_usable, 0.0)) ** 4
    baffle_sq = float(assumptions.free_surface_baffle_count**2)
    gm_fsc_raw = rho_sea * (i_fs_1 + float(n_down) * i_fs_tray) / (total_loaded_mass * baffle_sq)
    gm_eff_raw = gm_uncorr_raw - gm_fsc_raw

    z_g = np.where(hydro_valid, z_g_raw, np.nan)
    gm_uncorr = np.where(hydro_valid, gm_uncorr_raw, np.nan)
    gm_fsc = np.where(hydro_valid, gm_fsc_raw, np.nan)
    gm_eff = np.where(hydro_valid, gm_eff_raw, np.nan)

    return _VectorizedCorners(
        params_matrix=params_matrix,
        dry_mass_kg=dry_mass,
        operating_liquid_mass_kg=liquid_mass,
        unballasted_mass_kg=unballasted_mass,
        required_ballast_mass_kg=req_ballast_mass,
        required_ballast_vol_m3=req_ballast_vol,
        available_ballast_vol_m3=avail_ballast_vol,
        ballast_height_m=ballast_height,
        ballast_z_cm_m=ballast_z_cm,
        spar_pre_ballast_height_m=h_spar_pre_ballast,
        spar_spare_height_m=h_spar_spare,
        fit_margin_m=fit_margin,
        mass_balanced=mass_balanced,
        hydro_valid=hydro_valid,
        mass_margin_kg=mass_margin,
        z_g_m=z_g,
        gm_uncorr_m=gm_uncorr,
        gm_fsc_m=gm_fsc,
        gm_eff_m=gm_eff,
    )


@dataclass(frozen=True, slots=True)
class _Interval:
    """Closed real interval ``[lo, hi]`` for certified natural interval arithmetic."""

    lo: float
    hi: float

    @classmethod
    def point(cls, val: float) -> _Interval:
        return cls(val, val)

    @classmethod
    def from_range(cls, rng: UncertainRange) -> _Interval:
        return cls(rng.low, rng.high)

    def __add__(self, other: _Interval | float) -> _Interval:
        if isinstance(other, _Interval):
            return _Interval(self.lo + other.lo, self.hi + other.hi)
        return _Interval(self.lo + other, self.hi + other)

    def __radd__(self, other: float) -> _Interval:
        return _Interval(other + self.lo, other + self.hi)

    def __sub__(self, other: _Interval | float) -> _Interval:
        if isinstance(other, _Interval):
            return _Interval(self.lo - other.hi, self.hi - other.lo)
        return _Interval(self.lo - other, self.hi - other)

    def __rsub__(self, other: float) -> _Interval:
        return _Interval(other - self.hi, other - self.lo)

    def __neg__(self) -> _Interval:
        return _Interval(-self.hi, -self.lo)

    def __mul__(self, other: _Interval | float) -> _Interval:
        if isinstance(other, _Interval):
            prods = (
                self.lo * other.lo,
                self.lo * other.hi,
                self.hi * other.lo,
                self.hi * other.hi,
            )
            return _Interval(min(prods), max(prods))
        a = self.lo * other
        b = self.hi * other
        return _Interval(min(a, b), max(a, b))

    def __rmul__(self, other: float) -> _Interval:
        return self.__mul__(other)

    def __truediv__(self, other: _Interval | float) -> _Interval:
        if isinstance(other, _Interval):
            if other.lo <= 0.0:
                raise ValueError(f"Interval division requires positive divisor: {other}")
            return self * _Interval(1.0 / other.hi, 1.0 / other.lo)
        if other <= 0.0:
            raise ValueError(f"Scalar division requires positive divisor: {other}")
        return _Interval(self.lo / other, self.hi / other)

    def __rtruediv__(self, other: float) -> _Interval:
        if self.lo <= 0.0:
            raise ValueError(f"Reciprocal requires positive interval: {self}")
        return _Interval.point(other) * _Interval(1.0 / self.hi, 1.0 / self.lo)

    def sq(self) -> _Interval:
        if self.lo >= 0.0:
            return _Interval(self.lo * self.lo, self.hi * self.hi)
        if self.hi <= 0.0:
            return _Interval(self.hi * self.hi, self.lo * self.lo)
        return _Interval(0.0, max(self.lo * self.lo, self.hi * self.hi))

    def pow4(self) -> _Interval:
        return self.sq().sq()

    def max_const(self, val: float) -> _Interval:
        return _Interval(max(self.lo, val), max(self.hi, val))

    def min_const(self, val: float) -> _Interval:
        return _Interval(min(self.lo, val), min(self.hi, val))

    def max_iv(self, other: _Interval) -> _Interval:
        return _Interval(max(self.lo, other.lo), max(self.hi, other.hi))

    def min_iv(self, other: _Interval) -> _Interval:
        return _Interval(min(self.lo, other.lo), min(self.hi, other.hi))


@dataclass(frozen=True, slots=True)
class _CertifiedConstraintBounds:
    """Certified continuous-box interval bounds ``[lo, hi]`` on all 7 elementary constraints."""

    c_collar_radial_m: _Interval
    c_collar_axial_m: _Interval
    c_spar_spare_m: _Interval
    c_overweight_kg: _Interval
    c_avail_bay_m: _Interval
    c_ballast_cap_kg: _Interval
    c_gm_eff_m: _Interval


def _evaluate_interval_bounds(
    config: SimulationConfig,
    hull: SparHullGeometry,
    hydro: HullHydrostatics,
    assumptions: PackagingAssumptions,
    ranges: tuple[UncertainRange, ...],
) -> _CertifiedConstraintBounds:
    """Compute certified interval enclosures for all 7 elementary constraints over box ``B``."""
    iv = tuple(_Interval.from_range(r) for r in ranges)
    (
        t_shell_c,
        t_shell_s,
        stiffener_factor,
        t_ins,
        c_service,
        h_stage,
        h_stage1_head,
        m_stage_liquid,
        dome_areal_mass,
        outrigger_areal_mass,
        m_aux,
        h_aux,
        h_cond_base,
        rho_ballast,
    ) = iv

    n_stages = config.n_stages
    n_down = n_stages - 1
    rho_sea = hydro.rho_sw_kg_m3
    m_disp = hydro.m_disp_kg

    d_ap = 2.0 * math.sqrt(config.aperture_area_m2 / math.pi)
    h_dome = DOME_HEIGHT_TO_DIAMETER_RATIO * d_ap
    collar_footprint_m2 = math.pi * hull.collar_radius_m**2
    overhang_area = max(0.0, config.aperture_area_m2 - collar_footprint_m2)

    a_abs = config.aperture_area_m2 / config.concentration_ratio
    d_win = 2.0 * math.sqrt(a_abs / math.pi)
    r_win = 0.5 * d_win
    t_win = max(0.010, 0.081 * r_win)

    # 1. Internal bores & collar constraints (exact linear forms in t_shell, t_ins, c_service)
    d_collar_usable = (hull.collar_radius_m - t_shell_c - t_ins - c_service) * 2.0
    d_spar_inner = (hull.spar_radius_m - t_shell_s) * 2.0
    a_spar_inner = d_spar_inner.max_const(0.0).sq() * (0.25 * math.pi)
    d_spar_usable = (hull.spar_radius_m - t_shell_s - t_ins - c_service) * 2.0
    a_spar_usable = d_spar_usable.max_const(0.0).sq() * (0.25 * math.pi)

    c_collar_radial = (d_collar_usable - d_win) * 0.5

    d_pool_1 = d_collar_usable.max_const(0.10).min_const(max(d_win, 0.50)).max_const(0.10)
    r_pool_1 = d_pool_1 * 0.5
    a_pool_1 = r_pool_1.sq() * math.pi
    v_pool_1 = config.holdup_mass_1_kg / rho_sea
    h_fluid_1 = v_pool_1 / a_pool_1.max_const(1.0e-9)
    h_pan_1 = h_fluid_1.max_const(0.035)
    h_collar_req = (
        WINDOW_FLANGE_HEIGHT_M + t_win + h_stage1_head + h_pan_1 + t_ins + t_shell_c
    )
    c_collar_axial = hull.collar_total_height_m - h_collar_req

    # 2. Folded HX & spar stack
    a_wall_excess = (config.a_wall_m2 - a_spar_usable).max_const(0.0)
    if a_wall_excess.hi > 0.0:
        dh_hx = a_wall_excess / (a_spar_usable.max_const(1.0e-6) * FIN_PACKING_DENSITY_M2_M3)
    else:
        dh_hx = _Interval.point(0.0)
    h_stage_eff = h_stage + dh_hx

    h_cond_min = config.a_hull_m2 / (d_spar_inner.max_const(0.10) * math.pi)
    h_cond = h_cond_base.max_iv(h_cond_min)
    if assumptions.retained_product_mass_kg > 0.0:
        v_storage_m3 = assumptions.retained_product_mass_kg / RHO_DISTILLATE_REF_KG_M3
        h_storage = v_storage_m3 / a_spar_inner.max_const(1.0e-9)
    else:
        h_storage = _Interval.point(0.0)

    h_stack = h_aux + h_stage_eff * float(n_down) + h_cond + h_storage + BOTTOM_ENDCAP_HEIGHT_M
    h_spar_pre_ballast = hull.spar_length_m - h_stack
    c_avail_bay = h_spar_pre_ballast - assumptions.ballast_z_offset_m
    avail_ballast_height = c_avail_bay.max_const(0.0)
    avail_ballast_vol = avail_ballast_height * a_spar_inner

    # 3. Component masses & vertical centroids (grouped cleanly to minimize wrapping)
    m_dome = dome_areal_mass * (DOME_CURVED_SURFACE_FACTOR * config.aperture_area_m2)
    z_dome_cm = _Interval.point(hull.freeboard_height_m + 0.35 * h_dome)

    m_outrigger = (
        outrigger_areal_mass * overhang_area if overhang_area > 0.0 else _Interval.point(0.0)
    )
    z_outrigger_cm = _Interval.point(hull.freeboard_height_m)

    a_c_wall = 2.0 * math.pi * hull.collar_radius_m * hull.collar_total_height_m
    a_c_step = math.pi * (hull.collar_radius_m**2 - hull.spar_radius_m**2)
    a_c_deck = max(0.0, math.pi * (hull.collar_radius_m**2 - min(r_win, hull.collar_radius_m) ** 2))
    scale_c = t_shell_c * stiffener_factor * RHO_STEEL_316L_KG_M3
    m_c_wall = scale_c * a_c_wall
    m_c_step = scale_c * a_c_step
    m_c_deck = scale_c * a_c_deck
    m_collar = scale_c * (a_c_wall + a_c_step + a_c_deck)
    z_c_wall = 0.5 * (hull.freeboard_height_m - hull.collar_draft_m)
    z_collar_cm_val = (
        a_c_wall * z_c_wall + a_c_step * (-hull.collar_draft_m) + a_c_deck * hull.freeboard_height_m
    ) / (a_c_wall + a_c_step + a_c_deck)
    z_collar_cm = _Interval.point(z_collar_cm_val)

    a_s_wall = 2.0 * math.pi * hull.spar_radius_m * hull.spar_length_m
    a_s_bot = math.pi * hull.spar_radius_m**2
    scale_s = t_shell_s * stiffener_factor * RHO_STEEL_316L_KG_M3
    m_spar = scale_s * (a_s_wall + a_s_bot)
    z_s_wall = -0.5 * (hull.collar_draft_m + hull.spar_bottom_depth_m)
    z_spar_cm_val = (a_s_wall * z_s_wall + a_s_bot * (-hull.spar_bottom_depth_m)) / (
        a_s_wall + a_s_bot
    )
    z_spar_cm = _Interval.point(z_spar_cm_val)

    a_plate_skin = (
        2.0 * math.pi * (hull.plate_radius_m**2 - hull.spar_radius_m**2)
        + 2.0 * math.pi * hull.plate_radius_m * hull.plate_thickness_m
    )
    m_plate = (
        t_shell_c * (a_plate_skin * RHO_STEEL_316L_KG_M3 * DAMPING_PLATE_RIB_FACTOR)
        + hydro.v_plate_m3 * RHO_SYNTACTIC_FOAM_KG_M3
    )
    z_plate_cm = _Interval.point(-0.5 * (hull.spar_bottom_depth_m + hull.plate_bottom_depth_m))

    m_window_val = (
        math.pi * r_win**2 * t_win * RHO_QUARTZ_KG_M3
        + 2.0 * math.pi * r_win * 0.040 * 0.012 * RHO_STEEL_316L_KG_M3
    )
    m_window = _Interval.point(m_window_val)
    z_win_cm = _Interval.point(hull.freeboard_height_m - WINDOW_UPPER_BEZEL_M - 0.5 * t_win)

    z_pool1_bot = -hull.collar_draft_m + t_shell_c + t_ins
    a_pan_1 = a_pool_1 + r_pool_1 * (h_pan_1 + 0.060) * (2.0 * math.pi)
    m_stage1_hw = a_pan_1 * (0.002 * RHO_CUNI_90_10_KG_M3) + 4.5
    z_stage1_hw_cm = z_pool1_bot + (h_pan_1 + h_stage1_head) * 0.5
    m_liq_1 = _Interval.point(config.holdup_mass_1_kg)
    z_liq_1_cm = z_pool1_bot + h_fluid_1 * 0.5

    h_ins_spar = h_stage_eff * float(n_down)
    m_ins_c_wall = (
        (hull.collar_radius_m - t_shell_c)
        * t_ins
        * (2.0 * math.pi * hull.collar_total_height_m * RHO_PIR_INSULATION_KG_M3)
    )
    m_ins_c_step = t_ins * (a_c_step * RHO_PIR_INSULATION_KG_M3)
    m_ins_s = (
        (hull.spar_radius_m - t_shell_s)
        * h_ins_spar
        * t_ins
        * (2.0 * math.pi * RHO_PIR_INSULATION_KG_M3)
    )
    z_ins_c_wall_cm = _Interval.point(z_c_wall)
    z_ins_c_step_cm = _Interval.point(-hull.collar_draft_m)
    z_ins_s_cm = -hull.collar_draft_m - h_aux - h_ins_spar * 0.5

    z_aux_bot = -hull.collar_draft_m - h_aux
    z_aux_cm = -hull.collar_draft_m - h_aux * 0.5

    seal_hw_kg = 3.5 if assumptions.stage_seal_mode is StageSealMode.FLOAT_ORIFICE else 6.0
    m_stage_dry_each = (
        a_spar_usable.max_const(config.a_wall_m2) * (WALL_SHEET_THICKNESS_M * RHO_CUNI_90_10_KG_M3)
        + d_spar_usable.max_const(0.10)
        * (math.pi * 0.080 * WALL_SHEET_THICKNESS_M * RHO_CUNI_90_10_KG_M3)
        + seal_hw_kg
    )
    m_stages_dry = m_stage_dry_each * float(n_down)
    z_stages_dry_cm = z_aux_bot - h_stage_eff * (0.5 * float(n_down))
    h_fluid_stage = (m_stage_liquid / rho_sea) / a_spar_usable.max_const(1.0e-6)
    m_stages_liq = m_stage_liquid * float(n_down)
    z_stages_liq_cm = (
        z_aux_bot - h_stage_eff * (0.5 * float(n_down + 1)) + h_fluid_stage * 0.5
        if n_down > 0
        else _Interval.point(0.0)
    )

    z_cond_top = z_aux_bot - h_stage_eff * float(n_down)
    z_cond_bot = z_cond_top - h_cond
    m_cond = _Interval.point(max(config.a_hull_m2, 0.25) * 0.002 * RHO_CUNI_90_10_KG_M3 + 12.0)
    z_cond_cm = z_cond_top - h_cond * 0.5

    m_storage = _Interval.point(assumptions.retained_product_mass_kg)
    z_storage_cm = z_cond_bot - h_storage * 0.5

    # Exact total unballasted mass & elementary balance constraints
    dry_mass = (
        m_dome
        + m_outrigger
        + m_collar
        + m_spar
        + m_plate
        + m_window
        + m_stage1_hw
        + m_ins_c_wall
        + m_ins_c_step
        + m_ins_s
        + m_aux
        + m_stages_dry
        + m_cond
    )
    liquid_mass = m_liq_1 + m_stages_liq + m_storage
    unballasted_mass = dry_mass + liquid_mass
    req_ballast_mass = m_disp - unballasted_mass

    c_overweight = (m_disp + assumptions.draft_balance_tol_kg) - unballasted_mass
    req_ballast_pos = req_ballast_mass.max_const(0.0)
    req_ballast_vol = req_ballast_pos / rho_ballast
    ballast_height = req_ballast_vol / a_spar_inner.max_const(1.0e-9)
    c_spar_spare = h_spar_pre_ballast - (ballast_height + assumptions.ballast_z_offset_m)
    c_ballast_cap = avail_ballast_vol * rho_ballast - req_ballast_pos

    # 4. Certified GM_eff interval bound using exact ballast-referenced regrouping
    #    z_G = z_bal + (1 / M_disp) * sum_i m_i * (z_i - z_bal)  when M_bal >= 0
    z_bal_bot = (
        -hull.spar_bottom_depth_m + BOTTOM_ENDCAP_HEIGHT_M + assumptions.ballast_z_offset_m
    )
    # On any balanced realization, ballast height cannot exceed available bay height
    h_bal_valid = ballast_height.min_iv(avail_ballast_height)
    z_bal_cm = z_bal_bot + h_bal_valid * 0.5

    mass_centroid_pairs: tuple[tuple[_Interval, _Interval], ...] = (
        (m_dome, z_dome_cm),
        (m_outrigger, z_outrigger_cm),
        (m_collar, z_collar_cm),
        (m_spar, z_spar_cm),
        (m_plate, z_plate_cm),
        (m_window, z_win_cm),
        (m_stage1_hw, z_stage1_hw_cm),
        (m_liq_1, z_liq_1_cm),
        (m_ins_c_wall, z_ins_c_wall_cm),
        (m_ins_c_step, z_ins_c_step_cm),
        (m_ins_s, z_ins_s_cm),
        (m_aux, z_aux_cm),
        (m_stages_dry, z_stages_dry_cm),
        (m_stages_liq, z_stages_liq_cm),
        (m_cond, z_cond_cm),
        (m_storage, z_storage_cm),
    )

    if req_ballast_mass.lo >= 0.0:
        # Exact M_total == M_disp identity -> zero spurious ballast-subtraction wrapping!
        delta_mz = _Interval.point(0.0)
        for m_i, z_i in mass_centroid_pairs:
            if m_i.hi > 0.0 or m_i.lo < 0.0:
                delta_mz = delta_mz + m_i * (z_i - z_bal_cm)
        z_g_iv = z_bal_cm + delta_mz / m_disp
        m_tot_iv = _Interval.point(m_disp)
    else:
        mz_unbal_iv = _Interval.point(0.0)
        for m_i, z_i in mass_centroid_pairs:
            if m_i.hi > 0.0 or m_i.lo < 0.0:
                mz_unbal_iv = mz_unbal_iv + m_i * z_i
        m_tot_iv = _Interval(m_disp, m_disp + assumptions.draft_balance_tol_kg)
        z_g_iv = (mz_unbal_iv + req_ballast_pos * z_bal_cm) / m_tot_iv

    i_fs_1_iv = r_pool_1.pow4() * (0.25 * math.pi)
    i_fs_tray_iv = (d_spar_usable.max_const(0.0) * 0.5).pow4() * (0.25 * math.pi)
    baffle_sq = float(assumptions.free_surface_baffle_count**2)
    gm_fsc_iv = (i_fs_1_iv + i_fs_tray_iv * float(n_down)) * rho_sea / (m_tot_iv * baffle_sq)
    c_gm_eff = (hydro.z_m_m - z_g_iv) - gm_fsc_iv

    # Silence unused local aliases kept for structural clarity
    _ = (m_c_wall, m_c_step, m_c_deck)

    return _CertifiedConstraintBounds(
        c_collar_radial_m=c_collar_radial,
        c_collar_axial_m=c_collar_axial,
        c_spar_spare_m=c_spar_spare,
        c_overweight_kg=c_overweight,
        c_avail_bay_m=c_avail_bay,
        c_ballast_cap_kg=c_ballast_cap,
        c_gm_eff_m=c_gm_eff,
    )


def _build_seal_advisory(
    config: SimulationConfig,
    hydro: HullHydrostatics,
    opts: PackagingAssumptions,
    stage_height_range: UncertainRange | None,
    stage_vapor_temps_k: Sequence[float] | None,
) -> SealHydraulicsAdvisory:
    """Build inter-stage hydraulic seal qualification & optional thermal snapshot dP check."""
    mode = opts.stage_seal_mode
    h_max = (
        stage_height_range.high
        if stage_height_range is not None
        else STAGE_HEIGHT_PRESETS[mode].high
    )
    max_head_kpa = hydro.rho_sw_kg_m3 * G_M_PER_S2 * h_max / 1000.0

    if config.n_stages == 1:
        verification_status = SealVerificationStatus.NOT_APPLICABLE
    elif mode is StageSealMode.GRAVITY_LOOP_SEAL:
        verification_status = SealVerificationStatus.PASSIVE_LOOP_UNVERIFIED
    else:
        verification_status = SealVerificationStatus.ASSUMED_MECHANICAL_TRAP_UNVERIFIED

    # M5 does not verify inter-stage pressure-seal valve/orifice or passive U-leg hydraulics
    verified = False

    snap_dp_kpa: float | None = None
    snap_req_head_m: float | None = None
    snapshot_withheld = False
    if stage_vapor_temps_k is not None and config.n_stages >= 2:
        raw_temps = [float(t) for t in stage_vapor_temps_k]
        if len(raw_temps) == config.n_stages and all(
            math.isfinite(t) and 275.15 <= t <= 410.15 for t in raw_temps
        ):
            max_dp_pa = max(
                max(0.0, p_sat_w(t_i) - p_sat_w(t_ip1))
                for t_i, t_ip1 in zip(raw_temps, raw_temps[1:], strict=False)
            )
            snap_dp_kpa = max_dp_pa / 1000.0
            snap_req_head_m = max_dp_pa / (hydro.rho_sw_kg_m3 * G_M_PER_S2)
        else:
            snapshot_withheld = True

    shortfall = bool(
        mode is StageSealMode.GRAVITY_LOOP_SEAL
        and config.n_stages >= 2
        and snap_req_head_m is not None
        and snap_req_head_m > h_max
    )

    if mode is StageSealMode.GRAVITY_LOOP_SEAL and config.n_stages >= 2:
        if shortfall and snap_dp_kpa is not None and snap_req_head_m is not None:
            note = (
                f"Advisory — gravity loop-seal pressure capacity & external U-leg routing are "
                f"unverified in M5: simultaneous thermal snapshot requires dP = {snap_dp_kpa:.2f} "
                f"kPa ({snap_req_head_m:.2f} m static brine head), exceeding the assumed "
                f"single-module height ceiling ({h_max:.2f} m / {max_head_kpa:.2f} kPa)."
            )
        elif snap_dp_kpa is not None and snap_req_head_m is not None:
            note = (
                f"Advisory — gravity loop-seal pressure capacity & external U-leg routing are "
                f"unverified in M5: assumed 0.55-0.70 m module envelope caps single-module static "
                f"head at {max_head_kpa:.2f} kPa; this single snapshot shows dP = "
                f"{snap_dp_kpa:.2f} kPa ({snap_req_head_m:.2f} m head), which does not establish "
                "all-day pressure-seal adequacy."
            )
        else:
            withheld_suffix = (
                " (Supplied temperature snapshot was incomplete or out of [275.15, 410.15] K "
                "domain and was withheld rather than pairing non-adjacent stages.)"
                if snapshot_withheld
                else ""
            )
            note = (
                f"Advisory — gravity loop-seal pressure capacity & external U-leg routing are "
                f"unverified in M5: 0.55-0.70 m is an assumed geometric stage envelope "
                f"(max ~{max_head_kpa:.2f} kPa single-module static head); inter-stage vapor dP "
                f"must be verified separately against transient thermal states.{withheld_suffix}"
            )
    elif config.n_stages == 1:
        note = "Single-stage configuration requires no inter-stage vapor/brine hydraulic seal."
    else:
        note = (
            "Mechanical float-orifice inter-stage trap assumed for geometric height screening; "
            "orifice/float valve pressure capacity and condensate routing are unverified in M5."
        )

    return SealHydraulicsAdvisory(
        seal_mode=mode,
        verification_status=verification_status,
        pressure_and_routing_verified=verified,
        max_single_module_static_head_m=h_max,
        max_single_module_static_head_kpa=max_head_kpa,
        snapshot_max_delta_p_kpa=snap_dp_kpa,
        snapshot_required_static_head_m=snap_req_head_m,
        snapshot_head_shortfall_flag=shortfall,
        note=note,
    )


def _envelope_arr(arr: NDArray[np.float64], nominal: float, unit: str) -> UncertainScalar:
    low = min(nominal, float(np.min(arr)))
    high = max(nominal, float(np.max(arr)))
    return UncertainScalar(low=low, nominal=nominal, high=high, unit=unit)


def evaluate_physical_feasibility(
    config: SimulationConfig,
    hull: SparHullGeometry = REFERENCE_SPAR_HULL,
    assumptions: PackagingAssumptions | None = None,
    *,
    stage_vapor_temps_k: Sequence[float] | None = None,
) -> PhysicalFeasibilityReport:
    """Evaluate packaging fit, flotation mass balance, and initial hydrostatic stability.

    Combines exact sampled witnesses (nominal + all ``2^k`` vertices, ``16,384`` when
    all 14 ``UncertainRange`` inputs have ``low < high``) with certified natural interval
    bounds over the continuous 14-D hyper-rectangle so neither ``PASS`` nor ``FAIL`` is
    claimed without sound box-wide evidence.
    """
    opts = assumptions if assumptions is not None else PackagingAssumptions()
    hydro = compute_hull_hydrostatics(
        hull=hull, t_sea_k=config.t_sea_k, s_sea_kg_kg=config.s_sea_kg_kg
    )
    m4_fixture = evaluate_m4_hydrostatic_fixture(
        hull=hull,
        assumed_z_g_m=M4_REFERENCE_Z_G_M,
        t_sea_k=config.t_sea_k,
        s_sea_kg_kg=config.s_sea_kg_kg,
    )

    stage_height_range = opts.resolved_stage_module_height()
    ballast_density_range = opts.resolved_ballast_density()
    seal_advisory = _build_seal_advisory(
        config, hydro, opts, stage_height_range, stage_vapor_temps_k
    )

    decisive_fields: dict[str, UncertainRange | None] = {
        "collar_shell_thickness_m": opts.collar_shell_thickness_m,
        "spar_shell_thickness_m": opts.spar_shell_thickness_m,
        "stiffener_mass_factor": opts.stiffener_mass_factor,
        "insulation_thickness_m": opts.insulation_thickness_m,
        "radial_service_clearance_m": opts.radial_service_clearance_m,
        "stage_module_height_m": stage_height_range,
        "stage1_headspace_m": opts.stage1_headspace_m,
        "downstream_stage_holdup_kg": opts.downstream_stage_holdup_kg,
        "dome_areal_mass_kg_m2": opts.dome_areal_mass_kg_m2,
        "outrigger_areal_mass_kg_m2": opts.outrigger_areal_mass_kg_m2,
        "aux_equipment_mass_kg": opts.aux_equipment_mass_kg,
        "aux_bay_height_m": opts.aux_bay_height_m,
        "condenser_base_height_m": opts.condenser_base_height_m,
        "ballast_density_kg_m3": ballast_density_range,
    }
    missing = tuple(name for name, rng in decisive_fields.items() if rng is None)

    if missing:
        # Still compute exact nominal reference areas with default fallback purely for geometry
        # display, while flagging ALL verdicts as UNDETERMINED due to missing decisive inputs.
        fallback = PackagingAssumptions(
            stage_seal_mode=opts.stage_seal_mode,
            ballast_material=opts.ballast_material,
            ballast_z_offset_m=opts.ballast_z_offset_m,
            retained_product_mass_kg=opts.retained_product_mass_kg,
            free_surface_baffle_count=opts.free_surface_baffle_count,
            draft_balance_tol_kg=opts.draft_balance_tol_kg,
        )
        fb_stage = fallback.resolved_stage_module_height()
        fb_bal = fallback.resolved_ballast_density()
        assert (
            fallback.collar_shell_thickness_m is not None
            and fallback.spar_shell_thickness_m is not None
            and fallback.stiffener_mass_factor is not None
            and fallback.insulation_thickness_m is not None
            and fallback.radial_service_clearance_m is not None
            and fb_stage is not None
            and fallback.stage1_headspace_m is not None
            and fallback.downstream_stage_holdup_kg is not None
            and fallback.dome_areal_mass_kg_m2 is not None
            and fallback.outrigger_areal_mass_kg_m2 is not None
            and fallback.aux_equipment_mass_kg is not None
            and fallback.aux_bay_height_m is not None
            and fallback.condenser_base_height_m is not None
            and fb_bal is not None
        )
        p_fb = _PointParams(
            t_shell_c=(
                opts.collar_shell_thickness_m.nominal
                if opts.collar_shell_thickness_m is not None
                else fallback.collar_shell_thickness_m.nominal
            ),
            t_shell_s=(
                opts.spar_shell_thickness_m.nominal
                if opts.spar_shell_thickness_m is not None
                else fallback.spar_shell_thickness_m.nominal
            ),
            stiffener_factor=(
                opts.stiffener_mass_factor.nominal
                if opts.stiffener_mass_factor is not None
                else fallback.stiffener_mass_factor.nominal
            ),
            t_ins=(
                opts.insulation_thickness_m.nominal
                if opts.insulation_thickness_m is not None
                else fallback.insulation_thickness_m.nominal
            ),
            c_service=(
                opts.radial_service_clearance_m.nominal
                if opts.radial_service_clearance_m is not None
                else fallback.radial_service_clearance_m.nominal
            ),
            h_stage=(
                stage_height_range.nominal
                if stage_height_range is not None
                else fb_stage.nominal
            ),
            h_stage1_head=(
                opts.stage1_headspace_m.nominal
                if opts.stage1_headspace_m is not None
                else fallback.stage1_headspace_m.nominal
            ),
            m_stage_liquid=(
                opts.downstream_stage_holdup_kg.nominal
                if opts.downstream_stage_holdup_kg is not None
                else fallback.downstream_stage_holdup_kg.nominal
            ),
            dome_areal_mass=(
                opts.dome_areal_mass_kg_m2.nominal
                if opts.dome_areal_mass_kg_m2 is not None
                else fallback.dome_areal_mass_kg_m2.nominal
            ),
            outrigger_areal_mass=(
                opts.outrigger_areal_mass_kg_m2.nominal
                if opts.outrigger_areal_mass_kg_m2 is not None
                else fallback.outrigger_areal_mass_kg_m2.nominal
            ),
            m_aux=(
                opts.aux_equipment_mass_kg.nominal
                if opts.aux_equipment_mass_kg is not None
                else fallback.aux_equipment_mass_kg.nominal
            ),
            h_aux=(
                opts.aux_bay_height_m.nominal
                if opts.aux_bay_height_m is not None
                else fallback.aux_bay_height_m.nominal
            ),
            h_cond_base=(
                opts.condenser_base_height_m.nominal
                if opts.condenser_base_height_m is not None
                else fallback.condenser_base_height_m.nominal
            ),
            rho_ballast=(
                ballast_density_range.nominal
                if ballast_density_range is not None
                else fb_bal.nominal
            ),
        )
        ref = _evaluate_realization(config, hull, hydro, opts, p_fb)
        missing_str = ", ".join(missing)
        reason = f"Missing decisive packaging input(s): {missing_str}"
        zero_m = UncertainScalar(0.0, 0.0, 0.0, "m")
        zero_kg = UncertainScalar(0.0, 0.0, 0.0, "kg")
        zero_m3 = UncertainScalar(0.0, 0.0, 0.0, "m^3")
        zero_rho = UncertainScalar(0.0, 0.0, 0.0, "kg/m^3")
        return PhysicalFeasibilityReport(
            overall_verdict=FeasibilityVerdict.UNDETERMINED,
            first_failing_constraint=f"missing_inputs ({missing_str})",
            first_failing_margin=None,
            first_failing_reason=reason,
            fit_check=CheckVerdict(
                "Geometric Fit", FeasibilityVerdict.UNDETERMINED, None, missing[0], reason
            ),
            mass_balance_check=CheckVerdict(
                "Flotation & Ballast Balance",
                FeasibilityVerdict.UNDETERMINED,
                None,
                missing[0],
                reason,
            ),
            stability_check=CheckVerdict(
                "Initial Hydrostatic Stability (GM)",
                FeasibilityVerdict.UNDETERMINED,
                None,
                missing[0],
                reason,
            ),
            spar_spare_height_m=zero_m,
            spar_pre_ballast_height_m=zero_m,
            hull=hull,
            hydrostatics=hydro,
            m4_fixture=m4_fixture,
            areas=ref.areas,
            mass_budget=MassBudgetSummary(
                displaced_mass_kg=hydro.m_disp_kg,
                dry_mass_kg=zero_kg,
                operating_liquid_mass_kg=zero_kg,
                unballasted_operating_mass_kg=zero_kg,
                required_ballast_mass_kg=zero_kg,
                required_ballast_volume_m3=zero_m3,
                available_ballast_volume_m3=zero_m3,
                ballast_height_m=zero_m,
                ballast_z_cm_m=None,
                ballast_density_kg_m3=zero_rho,
                components_nominal=(),
            ),
            stability=StabilitySummary(
                balanced_draft_nominal=False,
                z_b_m=hydro.z_b_m,
                z_m_m=hydro.z_m_m,
                bm_m=hydro.bm_m,
                i_wp_m4=hydro.i_wp_m4,
                z_g_m=None,
                gm_uncorrected_m=None,
                gm_free_surface_correction_m=None,
                gm_effective_m=None,
                provisional_note=reason,
            ),
            section_geometry=ScaleSectionGeometry(
                hull=hull,
                waterline_z_m=0.0,
                z_b_m=hydro.z_b_m,
                z_g_m=None,
                z_m_m=hydro.z_m_m,
                aperture_radius_m=0.5 * ref.areas.aperture_diameter_m,
                receiver_window_radius_m=0.5 * ref.areas.receiver_window_diameter_m,
                collar_usable_radius_m=0.5 * ref.areas.collar_usable_diameter_m,
                spar_usable_radius_m=0.5 * ref.areas.spar_usable_diameter_m,
                blocks=ref.blocks,
            ),
            seal_advisory=seal_advisory,
            m4_rao_reference_only=True,
            m4_rao_reference_reason=f"DD-09: {reason}; M4 pitch RAO is reference-only.",
            missing_inputs=missing,
            corner_count=0,
        )

    # All decisive ranges are present
    r_tc = opts.collar_shell_thickness_m
    r_ts = opts.spar_shell_thickness_m
    r_stiff = opts.stiffener_mass_factor
    r_ins = opts.insulation_thickness_m
    r_clr = opts.radial_service_clearance_m
    r_hs = stage_height_range
    r_s1h = opts.stage1_headspace_m
    r_mliq = opts.downstream_stage_holdup_kg
    r_dome = opts.dome_areal_mass_kg_m2
    r_out = opts.outrigger_areal_mass_kg_m2
    r_auxm = opts.aux_equipment_mass_kg
    r_auxh = opts.aux_bay_height_m
    r_cond = opts.condenser_base_height_m
    r_rhob = ballast_density_range
    assert (
        r_tc is not None
        and r_ts is not None
        and r_stiff is not None
        and r_ins is not None
        and r_clr is not None
        and r_hs is not None
        and r_s1h is not None
        and r_mliq is not None
        and r_dome is not None
        and r_out is not None
        and r_auxm is not None
        and r_auxh is not None
        and r_cond is not None
        and r_rhob is not None
    )

    ranges_14: tuple[UncertainRange, ...] = (
        r_tc,
        r_ts,
        r_stiff,
        r_ins,
        r_clr,
        r_hs,
        r_s1h,
        r_mliq,
        r_dome,
        r_out,
        r_auxm,
        r_auxh,
        r_cond,
        r_rhob,
    )

    p_nominal = _PointParams(
        t_shell_c=r_tc.nominal,
        t_shell_s=r_ts.nominal,
        stiffener_factor=r_stiff.nominal,
        t_ins=r_ins.nominal,
        c_service=r_clr.nominal,
        h_stage=r_hs.nominal,
        h_stage1_head=r_s1h.nominal,
        m_stage_liquid=r_mliq.nominal,
        dome_areal_mass=r_dome.nominal,
        outrigger_areal_mass=r_out.nominal,
        m_aux=r_auxm.nominal,
        h_aux=r_auxh.nominal,
        h_cond_base=r_cond.nominal,
        rho_ballast=r_rhob.nominal,
    )
    nominal_res = _evaluate_realization(config, hull, hydro, opts, p_nominal)
    vec = _evaluate_corners_vectorized(config, hull, hydro, opts, ranges_14)
    cert = _evaluate_interval_bounds(config, hull, hydro, opts, ranges_14)
    n_corners = int(vec.fit_margin_m.shape[0])

    # Aggregate sampled witness envelopes across nominal + all exact 2^k hypercube corners
    dry_env = _envelope_arr(vec.dry_mass_kg, nominal_res.dry_mass_kg, "kg")
    liq_env = _envelope_arr(
        vec.operating_liquid_mass_kg, nominal_res.operating_liquid_mass_kg, "kg"
    )
    unbal_env = _envelope_arr(vec.unballasted_mass_kg, nominal_res.unballasted_mass_kg, "kg")
    req_bal_m_env = _envelope_arr(
        vec.required_ballast_mass_kg, nominal_res.required_ballast_mass_kg, "kg"
    )
    req_bal_v_env = _envelope_arr(
        vec.required_ballast_vol_m3, nominal_res.required_ballast_vol_m3, "m^3"
    )
    avail_bal_v_env = _envelope_arr(
        vec.available_ballast_vol_m3, nominal_res.available_ballast_vol_m3, "m^3"
    )
    bal_h_env = _envelope_arr(vec.ballast_height_m, nominal_res.ballast_height_m, "m")
    pre_bal_h_env = _envelope_arr(
        vec.spar_pre_ballast_height_m, nominal_res.spar_pre_ballast_height_m, "m"
    )
    spare_h_env = _envelope_arr(vec.spar_spare_height_m, nominal_res.spar_spare_height_m, "m")

    # 1. Fit Check Verdict — sound certified interval rules (no false PASS or false FAIL)
    fit_margin_env = _envelope_arr(vec.fit_margin_m, nominal_res.fit_margin_m, "m")
    idx_worst_fit = int(np.argmin(vec.fit_margin_m))
    if float(vec.fit_margin_m[idx_worst_fit]) < nominal_res.fit_margin_m:
        worst_fit = _evaluate_realization(
            config, hull, hydro, opts, _extract_point_params(vec.params_matrix, idx_worst_fit)
        )
    else:
        worst_fit = nominal_res

    fit_cert_pass = (
        cert.c_collar_radial_m.lo >= -1.0e-12
        and cert.c_collar_axial_m.lo >= -1.0e-12
        and cert.c_spar_spare_m.lo >= -1.0e-12
    )
    fit_cert_fail = (
        cert.c_collar_radial_m.hi < -1.0e-12
        or cert.c_collar_axial_m.hi < -1.0e-12
        or cert.c_spar_spare_m.hi < -1.0e-12
    )
    if fit_margin_env.low >= -1.0e-12 and fit_cert_pass:
        fit_verdict = FeasibilityVerdict.PASS
        fit_reason_str = nominal_res.fit_reason
    elif fit_cert_fail:
        fit_verdict = FeasibilityVerdict.FAIL
        if worst_fit.fit_limiting != nominal_res.fit_limiting:
            fit_reason_str = (
                f"Worst corner ({worst_fit.fit_margin_m:+.3f} m): {worst_fit.fit_reason} "
                f"· Nominal min margin ({nominal_res.fit_margin_m:+.3f} m, "
                f"{nominal_res.fit_limiting}); "
                f"nominal spar spare = {nominal_res.spar_spare_height_m:+.3f} m"
            )
        else:
            fit_reason_str = worst_fit.fit_reason
    else:
        fit_verdict = FeasibilityVerdict.UNDETERMINED
        if fit_margin_env.high < -1.0e-12:
            fit_reason_str = (
                "No sampled design fits. The current bounds cannot rule out a fit between samples. "
                f"Worst corner ({worst_fit.fit_margin_m:+.3f} m): {worst_fit.fit_reason}"
            )
        elif worst_fit.fit_limiting != nominal_res.fit_limiting:
            fit_reason_str = (
                f"Worst corner ({worst_fit.fit_margin_m:+.3f} m): {worst_fit.fit_reason} "
                f"· Nominal min margin ({nominal_res.fit_margin_m:+.3f} m, "
                f"{nominal_res.fit_limiting}); "
                f"nominal spar spare = {nominal_res.spar_spare_height_m:+.3f} m"
            )
        else:
            fit_reason_str = worst_fit.fit_reason
    fit_check = CheckVerdict(
        name="Geometric Fit",
        verdict=fit_verdict,
        margin=fit_margin_env,
        limiting_component=worst_fit.fit_limiting,
        reason=fit_reason_str,
    )

    # 2. Flotation & Ballast Balance Check Verdict — sound certified interval rules
    mass_margin_env = _envelope_arr(vec.mass_margin_kg, nominal_res.mass_margin_kg, "kg")
    idx_worst_mass = int(np.argmin(vec.mass_margin_kg))
    if float(vec.mass_margin_kg[idx_worst_mass]) < nominal_res.mass_margin_kg:
        worst_mass = _evaluate_realization(
            config, hull, hydro, opts, _extract_point_params(vec.params_matrix, idx_worst_mass)
        )
    else:
        worst_mass = nominal_res
    all_balanced = nominal_res.mass_balanced and bool(np.all(vec.mass_balanced))
    any_balanced = nominal_res.mass_balanced or bool(np.any(vec.mass_balanced))
    mass_cert_pass = (
        cert.c_overweight_kg.lo >= -1.0e-12
        and cert.c_avail_bay_m.lo >= -1.0e-12
        and cert.c_ballast_cap_kg.lo >= -1.0e-12
    )
    mass_cert_fail = (
        cert.c_overweight_kg.hi < -1.0e-12
        or cert.c_avail_bay_m.hi < -1.0e-12
        or cert.c_ballast_cap_kg.hi < -1.0e-12
    )
    if all_balanced and mass_cert_pass:
        mass_verdict = FeasibilityVerdict.PASS
        mass_reason_str = nominal_res.mass_reason
    elif mass_cert_fail:
        mass_verdict = FeasibilityVerdict.FAIL
        if worst_mass.mass_limiting != nominal_res.mass_limiting:
            mass_reason_str = (
                f"Worst corner ({worst_mass.mass_margin_kg:+.1f} kg): {worst_mass.mass_reason} "
                f"· Nominal ({nominal_res.mass_margin_kg:+.1f} kg): {nominal_res.mass_reason}"
            )
        else:
            mass_reason_str = worst_mass.mass_reason
    else:
        mass_verdict = FeasibilityVerdict.UNDETERMINED
        if not any_balanced:
            mass_reason_str = (
                "No sampled design balances. The current bounds cannot rule out a balanced loading "
                f"between samples. Worst corner ({worst_mass.mass_margin_kg:+.1f} kg): "
                f"{worst_mass.mass_reason}"
            )
        elif worst_mass.mass_limiting != nominal_res.mass_limiting:
            mass_reason_str = (
                f"Worst corner ({worst_mass.mass_margin_kg:+.1f} kg): {worst_mass.mass_reason} "
                f"· Nominal ({nominal_res.mass_margin_kg:+.1f} kg): {nominal_res.mass_reason}"
            )
        else:
            mass_reason_str = worst_mass.mass_reason
    mass_check = CheckVerdict(
        name="Flotation & Ballast Balance",
        verdict=mass_verdict,
        margin=mass_margin_env,
        limiting_component=worst_mass.mass_limiting,
        reason=mass_reason_str,
    )

    # 3. Initial Hydrostatic Stability (GM) Check — gated on BOTH balance AND hull containment
    valid_bal_z = vec.ballast_z_cm_m[vec.mass_balanced]
    ballast_z_env = (
        _envelope_arr(valid_bal_z, nominal_res.ballast_z_cm_m, "m")
        if (nominal_res.ballast_z_cm_m is not None and valid_bal_z.size > 0)
        else None
    )

    all_hydro_valid = nominal_res.hydro_valid and bool(np.all(vec.hydro_valid))
    any_hydro_valid = nominal_res.hydro_valid or bool(np.any(vec.hydro_valid))
    hydro_certified_impossible = (
        fit_verdict is FeasibilityVerdict.FAIL or mass_verdict is FeasibilityVerdict.FAIL
    )

    if hydro_certified_impossible:
        stability_verdict = FeasibilityVerdict.NOT_APPLICABLE
        z_g_env = None
        gm_uncorr_env = None
        gm_fsc_env = None
        gm_eff_env = None
        stab_limiting = (
            worst_fit.fit_limiting
            if fit_verdict is FeasibilityVerdict.FAIL
            else worst_mass.mass_limiting
        )
        stab_reason = (
            "Balanced-draft GM withheld because watertight hull containment or flotation/ballast "
            "balance is certified infeasible across the uncertainty box; never evaluates bare-hull "
            "stability on an unbalanced or protruding layout."
        )
    elif not any_hydro_valid:
        # Zero valid sampled corners, yet certified bounds do NOT exclude an interior loading
        stability_verdict = FeasibilityVerdict.UNDETERMINED
        z_g_env = None
        gm_uncorr_env = None
        gm_fsc_env = None
        gm_eff_env = None
        stab_limiting = worst_fit.fit_limiting
        stab_reason = (
            "No contained, balanced sample found (GM withheld on invalid samples). "
            "The current bounds cannot rule out a balanced loading between samples."
        )
    else:
        zg_valid = vec.z_g_m[vec.hydro_valid]
        gmu_valid = vec.gm_uncorr_m[vec.hydro_valid]
        fsc_valid = vec.gm_fsc_m[vec.hydro_valid]
        gme_valid = vec.gm_eff_m[vec.hydro_valid]

        if nominal_res.hydro_valid:
            assert (
                nominal_res.z_g_m is not None
                and nominal_res.gm_uncorr_m is not None
                and nominal_res.gm_fsc_m is not None
                and nominal_res.gm_eff_m is not None
            )
            z_g_env = (
                _envelope_arr(zg_valid, nominal_res.z_g_m, "m")
                if zg_valid.size > 0
                else UncertainScalar(nominal_res.z_g_m, nominal_res.z_g_m, nominal_res.z_g_m, "m")
            )
            gm_uncorr_env = (
                _envelope_arr(gmu_valid, nominal_res.gm_uncorr_m, "m")
                if gmu_valid.size > 0
                else UncertainScalar(
                    nominal_res.gm_uncorr_m, nominal_res.gm_uncorr_m, nominal_res.gm_uncorr_m, "m"
                )
            )
            gm_fsc_env = (
                _envelope_arr(fsc_valid, nominal_res.gm_fsc_m, "m")
                if fsc_valid.size > 0
                else UncertainScalar(
                    nominal_res.gm_fsc_m, nominal_res.gm_fsc_m, nominal_res.gm_fsc_m, "m"
                )
            )
            gm_eff_env = (
                _envelope_arr(gme_valid, nominal_res.gm_eff_m, "m")
                if gme_valid.size > 0
                else UncertainScalar(
                    nominal_res.gm_eff_m, nominal_res.gm_eff_m, nominal_res.gm_eff_m, "m"
                )
            )
        else:
            # Nominal design fails containment or balance at z = 0: strictly withhold nominal GM
            z_g_env = None
            gm_uncorr_env = None
            gm_fsc_env = None
            gm_eff_env = None

        if (
            fit_verdict is FeasibilityVerdict.PASS
            and mass_verdict is FeasibilityVerdict.PASS
            and all_hydro_valid
            and gm_eff_env is not None
        ):
            if gm_eff_env.low > 0.0 and cert.c_gm_eff_m.lo > 0.0:
                stability_verdict = FeasibilityVerdict.PASS
                stab_reason = (
                    f"Positive free-surface-corrected GM_eff={gm_eff_env.nominal:+.3f} m "
                    f"[{gm_eff_env.low:+.3f}, {gm_eff_env.high:+.3f}] m (certified lower bound "
                    f"{cert.c_gm_eff_m.lo:+.3f} m > 0) indicates a restoring tendency near upright "
                    "(large-angle righting & storm survival deferred per DD-09)."
                )
            elif gm_eff_env.high <= 0.0 and cert.c_gm_eff_m.hi <= 0.0:
                stability_verdict = FeasibilityVerdict.FAIL
                stab_reason = (
                    f"Non-positive GM_eff={gm_eff_env.nominal:+.3f} m "
                    f"[{gm_eff_env.low:+.3f}, {gm_eff_env.high:+.3f}] m: buoy is initially "
                    "unstable near upright."
                )
            else:
                stability_verdict = FeasibilityVerdict.UNDETERMINED
                stab_reason = (
                    f"GM_eff spans or approaches zero (sampled "
                    f"[{gm_eff_env.low:+.3f}, {gm_eff_env.high:+.3f}] m; certified enclosure "
                    f"[{cert.c_gm_eff_m.lo:+.3f}, {cert.c_gm_eff_m.hi:+.3f}] m)."
                )
            stab_limiting = "Free-surface-corrected initial metacentric height (GM_eff)"
        else:
            valid_corners = int(np.count_nonzero(vec.hydro_valid))
            gme_lo = (
                min(nominal_res.gm_eff_m, float(np.min(gme_valid)))
                if (nominal_res.gm_eff_m is not None and gme_valid.size > 0)
                else (
                    float(np.min(gme_valid))
                    if gme_valid.size > 0
                    else (nominal_res.gm_eff_m or 0.0)
                )
            )
            gme_hi = (
                max(nominal_res.gm_eff_m, float(np.max(gme_valid)))
                if (nominal_res.gm_eff_m is not None and gme_valid.size > 0)
                else (
                    float(np.max(gme_valid))
                    if gme_valid.size > 0
                    else (nominal_res.gm_eff_m or 0.0)
                )
            )
            stability_verdict = FeasibilityVerdict.UNDETERMINED
            stab_limiting = (
                worst_fit.fit_limiting
                if fit_verdict is not FeasibilityVerdict.PASS
                else worst_mass.mass_limiting
            )
            stab_reason = (
                f"Containment/draft balance is undetermined ({valid_corners}/{n_corners} "
                "uncertainty corners valid); valid subset yields GM_eff in "
                f"[{gme_lo:+.3f}, {gme_hi:+.3f}] m"
                + (
                    "; nominal GM withheld because nominal design fails containment or balance."
                    if not nominal_res.hydro_valid
                    else "."
                )
            )

    stability_check = CheckVerdict(
        name="Initial Hydrostatic Stability (GM)",
        verdict=stability_verdict,
        margin=gm_eff_env if stability_verdict is not FeasibilityVerdict.NOT_APPLICABLE else None,
        limiting_component=stab_limiting,
        reason=stab_reason,
    )

    # 4. Overall Verdict & First Failing Constraint (ordered: Fit -> Mass Balance -> Stability)
    ordered_checks = (fit_check, mass_check, stability_check)
    first_fail = next((c for c in ordered_checks if c.verdict is FeasibilityVerdict.FAIL), None)
    first_undet = next(
        (c for c in ordered_checks if c.verdict is FeasibilityVerdict.UNDETERMINED), None
    )

    if first_fail is not None:
        overall_verdict = FeasibilityVerdict.FAIL
        first_constraint: str | None = f"{first_fail.name}: {first_fail.limiting_component}"
        first_margin = first_fail.margin
        first_reason = first_fail.reason
    elif first_undet is not None:
        overall_verdict = FeasibilityVerdict.UNDETERMINED
        first_constraint = f"{first_undet.name}: {first_undet.limiting_component}"
        first_margin = first_undet.margin
        first_reason = first_undet.reason
    else:
        overall_verdict = FeasibilityVerdict.PASS
        first_constraint = None
        first_margin = None
        first_reason = (
            "All geometric fit, flotation/ballast balance, and initial hydrostatic stability "
            f"(GM_eff > 0) checks pass across nominal and all {n_corners:,} uncertainty corners."
        )

    # 5. DD-09 M4 Reference-RAO Warning Flag (hull, seawater, verdict, z_G, FSC, and pitch I_55)
    z_g_nom_val = nominal_res.z_g_m
    gm_fsc_nom = nominal_res.gm_fsc_m
    i55_nom = nominal_res.i55_est_kg_m2
    rao_ref_reasons: list[str] = []
    if not nominal_res.hydro_valid:
        rao_ref_reasons.append(
            "buoy fails watertight containment or flotation balance at M4 waterline z = 0"
        )
    elif overall_verdict is not FeasibilityVerdict.PASS:
        rao_ref_reasons.append(f"overall physical feasibility verdict is {overall_verdict.value}")
    if hull != REFERENCE_SPAR_HULL:
        rao_ref_reasons.append("hull geometry differs from M4 Capytaine reference SPAR_GEOM")
    if (
        abs(config.t_sea_k - M4_REFERENCE_T_SEA_K) > 0.05
        or abs(config.s_sea_kg_kg - M4_REFERENCE_S_SEA_KG_KG) > 1.0e-4
    ):
        rao_ref_reasons.append(
            f"seawater density state ({config.t_sea_k:.2f} K, {config.s_sea_kg_kg:.4f} kg/kg) "
            "differs from M4 reference (293.15 K, 0.0350 kg/kg)"
        )
    if abs(config.t_n_pitch_s - M4_REFERENCE_T_N_PITCH_S) > 1.0e-3:
        rao_ref_reasons.append(
            f"configured T_n_pitch ({config.t_n_pitch_s:.2f} s) differs from M4 14.0 s"
        )
    if z_g_nom_val is not None and abs(z_g_nom_val - M4_REFERENCE_Z_G_M) > 0.02:
        rao_ref_reasons.append(
            f"component-summed z_G ({z_g_nom_val:.3f} m) differs from M4 assumed "
            f"z_G ({M4_REFERENCE_Z_G_M:.3f} m)"
        )
    if gm_fsc_nom is not None and gm_fsc_nom > 1.0e-4:
        rao_ref_reasons.append(
            f"internal liquid free surfaces reduce hydrostatic pitch stiffness by "
            f"dGM_FSC = {gm_fsc_nom:.4f} m relative to M4 rigid-body assumption"
        )
    if (
        i55_nom is not None
        and abs(i55_nom - M4_REFERENCE_I55_KG_M2) / M4_REFERENCE_I55_KG_M2 > 0.05
    ):
        rao_ref_reasons.append(
            f"estimated component pitch inertia I_55 ({i55_nom:.0f} kg*m^2) differs from "
            f"M4 tuned I_55 ({M4_REFERENCE_I55_KG_M2:.0f} kg*m^2)"
        )
    m4_rao_ref_only = bool(rao_ref_reasons)
    m4_rao_reason = (
        "DD-09 Reference RAO Notice: M4 14.0 s Capytaine pitch table is a reference only because "
        + "; ".join(rao_ref_reasons)
        + ". Recomputing 3D BEM inertia & pitch RAO for updated loading is deferred to DD-09."
        if m4_rao_ref_only
        else "Loaded hull, seawater state, z_G, zero-FSC stiffness, and pitch inertia match M4."
    )

    return PhysicalFeasibilityReport(
        overall_verdict=overall_verdict,
        first_failing_constraint=first_constraint,
        first_failing_margin=first_margin,
        first_failing_reason=first_reason,
        fit_check=fit_check,
        mass_balance_check=mass_check,
        stability_check=stability_check,
        spar_spare_height_m=spare_h_env,
        spar_pre_ballast_height_m=pre_bal_h_env,
        hull=hull,
        hydrostatics=hydro,
        m4_fixture=m4_fixture,
        areas=nominal_res.areas,
        mass_budget=MassBudgetSummary(
            displaced_mass_kg=hydro.m_disp_kg,
            dry_mass_kg=dry_env,
            operating_liquid_mass_kg=liq_env,
            unballasted_operating_mass_kg=unbal_env,
            required_ballast_mass_kg=req_bal_m_env,
            required_ballast_volume_m3=req_bal_v_env,
            available_ballast_volume_m3=avail_bal_v_env,
            ballast_height_m=bal_h_env,
            ballast_z_cm_m=ballast_z_env,
            ballast_density_kg_m3=UncertainScalar(
                r_rhob.low, r_rhob.nominal, r_rhob.high, "kg/m^3"
            ),
            components_nominal=nominal_res.components,
        ),
        stability=StabilitySummary(
            balanced_draft_nominal=nominal_res.hydro_valid,
            z_b_m=hydro.z_b_m,
            z_m_m=hydro.z_m_m,
            bm_m=hydro.bm_m,
            i_wp_m4=hydro.i_wp_m4,
            z_g_m=z_g_env,
            gm_uncorrected_m=gm_uncorr_env,
            gm_free_surface_correction_m=gm_fsc_env,
            gm_effective_m=gm_eff_env,
            provisional_note=(
                "Initial metacentric height GM_eff measures restoring tendency near upright only "
                "(free-surface reduced by Stage-1 + downstream trays / N_baffles^2). Large-angle "
                "righting, freeboard immersion, and storm survival remain deferred per DD-09."
            ),
        ),
        section_geometry=ScaleSectionGeometry(
            hull=hull,
            waterline_z_m=0.0,
            z_b_m=hydro.z_b_m,
            z_g_m=nominal_res.z_g_m,
            z_m_m=hydro.z_m_m,
            aperture_radius_m=0.5 * nominal_res.areas.aperture_diameter_m,
            receiver_window_radius_m=0.5 * nominal_res.areas.receiver_window_diameter_m,
            collar_usable_radius_m=0.5 * nominal_res.areas.collar_usable_diameter_m,
            spar_usable_radius_m=0.5 * nominal_res.areas.spar_usable_diameter_m,
            blocks=nominal_res.blocks,
        ),
        seal_advisory=seal_advisory,
        m4_rao_reference_only=m4_rao_ref_only,
        m4_rao_reference_reason=m4_rao_reason,
        missing_inputs=(),
        corner_count=n_corners,
    )


@dataclass(frozen=True, slots=True)
class UncertaintySensitivityEntry:
    """One-at-a-time sensitivity of spare height and GM_eff to a single uncertain assumption."""

    parameter: str
    unit: str
    input_low: float
    input_nominal: float
    input_high: float
    spare_height_swing_m: float
    spare_height_low_m: float
    spare_height_high_m: float
    gm_eff_swing_m: float | None
    verdict: FeasibilityVerdict


def compute_uncertainty_sensitivity(
    config: SimulationConfig,
    hull: SparHullGeometry = REFERENCE_SPAR_HULL,
    assumptions: PackagingAssumptions | None = None,
) -> tuple[UncertaintySensitivityEntry, ...]:
    """Rank uncertain packaging assumptions by one-at-a-time impact on spar spare height.

    Holds every assumption except one at its nominal point value and sweeps the
    selected assumption across its ``[low, high]`` interval. Returns entries
    sorted in descending order of ``spare_height_swing_m``.
    """
    opts = assumptions if assumptions is not None else PackagingAssumptions()
    stage_rng = opts.resolved_stage_module_height()
    bal_rng = opts.resolved_ballast_density()
    field_ranges: list[tuple[str, UncertainRange | None]] = [
        ("collar_shell_thickness_m", opts.collar_shell_thickness_m),
        ("spar_shell_thickness_m", opts.spar_shell_thickness_m),
        ("stiffener_mass_factor", opts.stiffener_mass_factor),
        ("insulation_thickness_m", opts.insulation_thickness_m),
        ("radial_service_clearance_m", opts.radial_service_clearance_m),
        ("stage_module_height_m", stage_rng),
        ("stage1_headspace_m", opts.stage1_headspace_m),
        ("downstream_stage_holdup_kg", opts.downstream_stage_holdup_kg),
        ("dome_areal_mass_kg_m2", opts.dome_areal_mass_kg_m2),
        ("outrigger_areal_mass_kg_m2", opts.outrigger_areal_mass_kg_m2),
        ("aux_equipment_mass_kg", opts.aux_equipment_mass_kg),
        ("aux_bay_height_m", opts.aux_bay_height_m),
        ("condenser_base_height_m", opts.condenser_base_height_m),
        ("ballast_density_kg_m3", bal_rng),
    ]
    missing = [name for name, rng in field_ranges if rng is None]
    if missing:
        raise ValueError(f"Cannot compute sensitivity with missing inputs: {', '.join(missing)}")

    point_map: dict[str, UncertainRange] = {}
    for name, rng in field_ranges:
        assert rng is not None
        point_map[name] = UncertainRange.point(rng.nominal, rng.unit, rng.origin)

    entries: list[UncertaintySensitivityEntry] = []
    for name, rng in field_ranges:
        assert rng is not None
        varied = dict(point_map)
        varied[name] = rng
        oat_opts = PackagingAssumptions(
            collar_shell_thickness_m=varied["collar_shell_thickness_m"],
            spar_shell_thickness_m=varied["spar_shell_thickness_m"],
            stiffener_mass_factor=varied["stiffener_mass_factor"],
            insulation_thickness_m=varied["insulation_thickness_m"],
            radial_service_clearance_m=varied["radial_service_clearance_m"],
            stage_seal_mode=opts.stage_seal_mode,
            stage_module_height_m=varied["stage_module_height_m"],
            stage1_headspace_m=varied["stage1_headspace_m"],
            downstream_stage_holdup_kg=varied["downstream_stage_holdup_kg"],
            dome_areal_mass_kg_m2=varied["dome_areal_mass_kg_m2"],
            outrigger_areal_mass_kg_m2=varied["outrigger_areal_mass_kg_m2"],
            aux_equipment_mass_kg=varied["aux_equipment_mass_kg"],
            aux_bay_height_m=varied["aux_bay_height_m"],
            condenser_base_height_m=varied["condenser_base_height_m"],
            ballast_material=opts.ballast_material,
            ballast_density_kg_m3=varied["ballast_density_kg_m3"],
            ballast_z_offset_m=opts.ballast_z_offset_m,
            retained_product_mass_kg=opts.retained_product_mass_kg,
            free_surface_baffle_count=opts.free_surface_baffle_count,
            draft_balance_tol_kg=opts.draft_balance_tol_kg,
        )
        rep = evaluate_physical_feasibility(config, hull=hull, assumptions=oat_opts)
        sp = rep.spar_spare_height_m
        gm_env = rep.stability.gm_effective_m
        gm_swing = (gm_env.high - gm_env.low) if gm_env is not None else None
        entries.append(
            UncertaintySensitivityEntry(
                parameter=name,
                unit=rng.unit,
                input_low=rng.low,
                input_nominal=rng.nominal,
                input_high=rng.high,
                spare_height_swing_m=sp.high - sp.low,
                spare_height_low_m=sp.low,
                spare_height_high_m=sp.high,
                gm_eff_swing_m=gm_swing,
                verdict=rep.overall_verdict,
            )
        )

    entries.sort(key=lambda e: e.spare_height_swing_m, reverse=True)
    return tuple(entries)


__all__ = [
    "RHO_STEEL_316L_KG_M3",
    "RHO_CUNI_90_10_KG_M3",
    "RHO_QUARTZ_KG_M3",
    "RHO_PMMA_KG_M3",
    "RHO_PIR_INSULATION_KG_M3",
    "RHO_SYNTACTIC_FOAM_KG_M3",
    "M4_REFERENCE_Z_G_M",
    "M4_REFERENCE_I55_KG_M2",
    "FeasibilityVerdict",
    "StageSealMode",
    "SealVerificationStatus",
    "BallastMaterial",
    "UncertainRange",
    "UncertainScalar",
    "BALLAST_DENSITY_PRESETS",
    "STAGE_HEIGHT_PRESETS",
    "SparHullGeometry",
    "REFERENCE_SPAR_HULL",
    "HullHydrostatics",
    "compute_hull_hydrostatics",
    "compute_m4_reference_dry_i55_kg_m2",
    "M4HydrostaticFixture",
    "evaluate_m4_hydrostatic_fixture",
    "PackagingAssumptions",
    "ComponentMassEntry",
    "ScaleSectionBlock",
    "ScaleSectionGeometry",
    "CheckVerdict",
    "AreaComparison",
    "MassBudgetSummary",
    "StabilitySummary",
    "SealHydraulicsAdvisory",
    "PhysicalFeasibilityReport",
    "UncertaintySensitivityEntry",
    "evaluate_physical_feasibility",
    "compute_uncertainty_sensitivity",
]
