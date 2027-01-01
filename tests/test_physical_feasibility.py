"""Milestone 5 V&V suite: physical packaging, mass distribution & hydrostatic stability.

Verifies ``src/tribikos/physics/feasibility.py`` against ``PHYSICS_SPEC.md`` §6
and every acceptance criterion in ``TODOS.md`` Milestone 5:
1. Independent ideal-cylinder M4 hydrostatics & ``colab_level2_surrogate.ipynb``
   ``SPAR_GEOM`` parity (kept strictly separate from component-summed ``z_G``).
2. Optical aperture, flat receiver window, heat-transfer wall, and hull section
   area distinctions (explicit spar receiver rejection vs. collar fit).
3. Stage count matrix (1, 6, 9, 12), 2 m² vs. 25 m² aperture at fixed hull,
   controlled seal-mode flip (float-orifice vs. gravity loop seal), one-at-a-time
   uncertainty sensitivity ranking, exact fit vs. slight interference,
   overweight, insufficient ballast cavity volume, and missing/unknown inputs.
4. Exact vertical mass-shift theorem ``dGM_uncorr = -m * dz / M_disp`` including
   a balanced-draft zero-crossing from positive to negative ``GM``.
5. Bit-for-bit M4 thermal/optical invariance in both Python and Mojo solvers.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest

from tribikos.kernels import is_mojo_available, solve_diurnal_med_mojo
from tribikos.physics import (
    M4_REFERENCE_Z_G_M,
    REFERENCE_SPAR_HULL,
    BallastMaterial,
    FeasibilityVerdict,
    PackagingAssumptions,
    SparHullGeometry,
    StageSealMode,
    UncertainRange,
    compute_hull_hydrostatics,
    compute_uncertainty_sensitivity,
    evaluate_m4_hydrostatic_fixture,
    evaluate_physical_feasibility,
    get_preset,
    rho_sw,
    solve_diurnal_med_python,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M4_NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_level2_surrogate.ipynb"


def _parse_notebook_spar_geom() -> dict[str, float]:
    """Parse ``SPAR_GEOM`` dict directly from the M4 Capytaine notebook source."""
    nb = json.loads(M4_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", ()))
        if "SPAR_GEOM" not in source:
            continue
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "SPAR_GEOM":
                        val = ast.literal_eval(node.value)
                        assert isinstance(val, dict)
                        return {str(k): float(v) for k, v in val.items()}
    raise AssertionError("SPAR_GEOM dictionary not found in colab_level2_surrogate.ipynb")


# ---------------------------------------------------------------------------
# Suite 1: Independent M4 Ideal-Cylinder Hydrostatics & Notebook Parity
# ---------------------------------------------------------------------------
def test_suite1_reference_hull_matches_m4_notebook_spar_geom() -> None:
    """REFERENCE_SPAR_HULL matches SPAR_GEOM in colab_level2_surrogate.ipynb verbatim."""
    nb_geom = _parse_notebook_spar_geom()
    hull = REFERENCE_SPAR_HULL

    assert hull.collar_radius_m == pytest.approx(nb_geom["R_c"], abs=1e-12)
    assert hull.collar_draft_m == pytest.approx(nb_geom["d_c"], abs=1e-12)
    assert hull.spar_radius_m == pytest.approx(nb_geom["R_s"], abs=1e-12)
    assert hull.spar_bottom_depth_m == pytest.approx(nb_geom["d_s"], abs=1e-12)
    assert hull.plate_radius_m == pytest.approx(nb_geom["R_p"], abs=1e-12)
    assert hull.plate_bottom_depth_m == pytest.approx(nb_geom["d_p"], abs=1e-12)
    assert M4_REFERENCE_Z_G_M == pytest.approx(nb_geom["z_G"], abs=1e-12)

    assert hull.collar_diameter_m == pytest.approx(1.440, abs=1e-12)
    assert hull.spar_diameter_m == pytest.approx(0.680, abs=1e-12)
    assert hull.plate_diameter_m == pytest.approx(1.560, abs=1e-12)
    assert hull.spar_length_m == pytest.approx(3.350, abs=1e-12)
    assert hull.plate_thickness_m == pytest.approx(0.080, abs=1e-12)
    assert hull.freeboard_height_m == pytest.approx(0.300, abs=1e-12)


def test_suite1_independent_ideal_cylinder_hydrostatics_and_fixture_separation() -> None:
    """Independently verify V_disp, M_disp, z_B, I_wp, BM, and M4 GM at 1,024.91 kg/m^3."""
    rho_expected = rho_sw(293.15, 0.035)
    assert rho_expected == pytest.approx(1024.910933, rel=1e-7)

    # Independent first-principles cylinder summation
    v_c = math.pi * 0.720**2 * 0.450
    v_s = math.pi * 0.340**2 * (3.800 - 0.450)
    v_p = math.pi * 0.780**2 * (3.880 - 3.800)
    v_disp = v_c + v_s + v_p
    m_disp = rho_expected * v_disp
    z_b = (v_c * (-0.225) + v_s * (-2.125) + v_p * (-3.840)) / v_disp
    i_wp = 0.25 * math.pi * 0.720**4
    bm = i_wp / v_disp
    z_m = z_b + bm
    gm_m4 = z_m - (-1.600)

    hydro = compute_hull_hydrostatics(REFERENCE_SPAR_HULL, t_sea_k=293.15, s_sea_kg_kg=0.035)
    fixture = evaluate_m4_hydrostatic_fixture(
        REFERENCE_SPAR_HULL, assumed_z_g_m=-1.600, t_sea_k=293.15, s_sea_kg_kg=0.035
    )

    assert hydro.v_disp_m3 == pytest.approx(v_disp, rel=1e-12)
    assert hydro.v_disp_m3 == pytest.approx(2.102392, abs=1e-6)
    assert hydro.m_disp_kg == pytest.approx(m_disp, rel=1e-12)
    assert hydro.m_disp_kg == pytest.approx(2154.7640, abs=1e-3)
    assert hydro.z_b_m == pytest.approx(z_b, rel=1e-12)
    assert hydro.z_b_m == pytest.approx(-1.587413, abs=1e-6)
    assert hydro.i_wp_m4 == pytest.approx(i_wp, rel=1e-12)
    assert hydro.bm_m == pytest.approx(bm, rel=1e-12)
    assert fixture.gm_uncorrected_m == pytest.approx(gm_m4, rel=1e-12)
    assert fixture.gm_uncorrected_m == pytest.approx(0.112980, abs=1e-6)

    # Confirm fixture z_G (-1.600 m) is strictly separate from component-summed z_G
    sd = get_preset("san_diego_clear_summer")
    det = PackagingAssumptions.deterministic_nominal()
    rep = evaluate_physical_feasibility(sd, assumptions=det)
    assert rep.m4_fixture.assumed_z_g_m == pytest.approx(-1.600, abs=1e-12)
    assert rep.m4_fixture.gm_uncorrected_m == pytest.approx(0.112980, abs=1e-6)
    assert rep.stability.z_g_m is not None
    assert rep.stability.z_g_m.nominal < -2.30
    assert abs(rep.stability.z_g_m.nominal - rep.m4_fixture.assumed_z_g_m) > 0.50
    assert rep.m4_rao_reference_only is True
    assert "DD-09" in rep.m4_rao_reference_reason


# ---------------------------------------------------------------------------
# Suite 2: Optical, Receiver, Heat-Transfer & Hull Cross-Section Areas
# ---------------------------------------------------------------------------
def test_suite2_spar_vs_collar_receiver_placement_and_aperture_overhang() -> None:
    """2 m^2, 5x receiver (0.400 m^2) is rejected in spar (0.363 m^2) and fits in collar."""
    sd = get_preset("san_diego_clear_summer")
    det = PackagingAssumptions.deterministic_nominal()
    rep = evaluate_physical_feasibility(sd, assumptions=det)
    areas = rep.areas

    # Circular 2.0 m^2 aperture spans 1.595769 m -> +0.077885 m radial overhang beyond 1.440 m
    assert areas.aperture_area_m2 == pytest.approx(2.0, abs=1e-12)
    assert areas.aperture_diameter_m == pytest.approx(1.595769, abs=1e-6)
    assert areas.collar_outer_diameter_m == pytest.approx(1.440, abs=1e-12)
    assert areas.radial_overhang_m == pytest.approx(0.077885, abs=1e-6)
    assert areas.overhang_area_m2 > 0.0
    assert any("outrigger" in c.name.lower() for c in rep.mass_budget.components_nominal)

    # Flat receiver at 5x: A_abs = 0.400 m^2, D_win = 0.713650 m > D_spar = 0.680 m (0.363168 m^2)
    # Margins are true one-sided radial gaps: (D_bore - D_win) / 2
    assert areas.receiver_area_m2 == pytest.approx(0.400, abs=1e-12)
    assert areas.receiver_window_diameter_m == pytest.approx(0.713650, abs=1e-6)
    assert areas.spar_gross_area_m2 == pytest.approx(0.363168, abs=1e-6)
    assert areas.spar_receiver_gross_margin_m == pytest.approx(0.5 * (0.680 - 0.713650), abs=1e-5)
    assert areas.spar_receiver_usable_margin_m == pytest.approx(
        0.5 * (areas.spar_usable_diameter_m - areas.receiver_window_diameter_m), abs=1e-12
    )
    assert areas.spar_receiver_gross_margin_m < 0.0
    assert areas.spar_receiver_usable_margin_m < 0.0
    assert areas.spar_receiver_fits is False
    assert any(b.category == "rejected_ghost" for b in rep.section_geometry.blocks)

    # Collar placement evaluated on its own dimensions passes both radially and axially
    assert areas.collar_receiver_radial_margin_m == pytest.approx(
        0.5 * (areas.collar_usable_diameter_m - areas.receiver_window_diameter_m), abs=1e-12
    )
    assert areas.collar_receiver_radial_margin_m > 0.25
    assert areas.collar_receiver_axial_margin_m > 0.30
    assert rep.fit_check.verdict is FeasibilityVerdict.PASS

    # Unconcentrated 2 m^2 (C = 1x) has D_win = 1.596 m > usable collar bore -> FAIL
    cfg_1x = sd.model_copy(update={"concentration_ratio": 1.0})
    rep_1x = evaluate_physical_feasibility(
        cfg_1x, assumptions=PackagingAssumptions.deterministic_nominal()
    )
    assert rep_1x.areas.collar_receiver_radial_margin_m < 0.0
    assert rep_1x.fit_check.verdict is FeasibilityVerdict.FAIL
    assert rep_1x.overall_verdict is FeasibilityVerdict.FAIL


def test_suite2_a_wall_exceeding_spar_section_uses_folded_hx_height_not_false_reject() -> None:
    """A_wall > A_spar_usable adds pleated cassette height & CuNi mass without false rejection."""
    sd = get_preset("san_diego_clear_summer")
    det = PackagingAssumptions.deterministic_nominal()
    rep_base = evaluate_physical_feasibility(sd, assumptions=det)
    rep_fin = evaluate_physical_feasibility(
        sd.model_copy(update={"a_wall_m2": 0.50}), assumptions=det
    )

    assert rep_base.areas.a_wall_excess_m2 == pytest.approx(0.0, abs=1e-12)
    assert rep_base.areas.folded_hx_extra_height_per_stage_m == pytest.approx(0.0, abs=1e-12)
    assert rep_fin.areas.a_wall_m2 == pytest.approx(0.50, abs=1e-12)
    assert rep_fin.areas.a_wall_excess_m2 > 0.25
    assert rep_fin.areas.folded_hx_extra_height_per_stage_m > 0.02
    assert rep_fin.mass_budget.dry_mass_kg.nominal > rep_base.mass_budget.dry_mass_kg.nominal
    assert rep_fin.spar_spare_height_m.nominal < rep_base.spar_spare_height_m.nominal
    assert rep_fin.overall_verdict is FeasibilityVerdict.PASS


# ---------------------------------------------------------------------------
# Suite 3: Stage Matrix, Aperture Matrix, Controlled Failures & Uncertainty
# ---------------------------------------------------------------------------
def test_suite3_stage_count_matrix_fixed_modules_and_mass_separation() -> None:
    """Compare N = 1, 6, 9, 12 at fixed module dimensions and verify component mass accounting."""
    sd = get_preset("san_diego_clear_summer")
    det = PackagingAssumptions.deterministic_nominal()

    r1 = evaluate_physical_feasibility(sd.model_copy(update={"n_stages": 1}), assumptions=det)
    r6 = evaluate_physical_feasibility(sd.model_copy(update={"n_stages": 6}), assumptions=det)
    r9 = evaluate_physical_feasibility(sd.model_copy(update={"n_stages": 9}), assumptions=det)
    r12 = evaluate_physical_feasibility(sd.model_copy(update={"n_stages": 12}), assumptions=det)

    assert r1.overall_verdict is FeasibilityVerdict.PASS
    assert r6.overall_verdict is FeasibilityVerdict.PASS
    assert r9.overall_verdict is FeasibilityVerdict.FAIL
    assert r12.overall_verdict is FeasibilityVerdict.FAIL

    assert (
        r1.spar_spare_height_m.nominal
        > r6.spar_spare_height_m.nominal
        > 0.0
        > r9.spar_spare_height_m.nominal
        > r12.spar_spare_height_m.nominal
    )

    # Verify strict mass separation and exact component-summed z_G on N = 6
    comps = r6.mass_budget.components_nominal
    dry_sum = sum(c.mass_kg for c in comps if c.category == "dry")
    liq_sum = sum(c.mass_kg for c in comps if c.category == "operating_liquid")
    bal_sum = sum(c.mass_kg for c in comps if c.category == "ballast")
    total_mass = dry_sum + liq_sum + bal_sum

    assert dry_sum == pytest.approx(r6.mass_budget.dry_mass_kg.nominal, rel=1e-12)
    assert liq_sum == pytest.approx(r6.mass_budget.operating_liquid_mass_kg.nominal, rel=1e-12)
    assert bal_sum == pytest.approx(r6.mass_budget.required_ballast_mass_kg.nominal, rel=1e-12)
    assert total_mass == pytest.approx(r6.hydrostatics.m_disp_kg, rel=1e-12)
    # Default 12.0 kg Stage-1 liquid + 5 * 1.8 kg downstream trays = 21.0 kg (0 kg stored product)
    assert liq_sum == pytest.approx(12.0 + 5 * 1.8, abs=1e-12)

    z_g_manual = sum(c.mass_kg * c.z_cm_m for c in comps) / total_mass
    assert r6.stability.z_g_m is not None
    assert r6.stability.gm_uncorrected_m is not None
    assert r6.stability.gm_free_surface_correction_m is not None
    assert r6.stability.gm_effective_m is not None
    assert r6.stability.z_g_m.nominal == pytest.approx(z_g_manual, rel=1e-12)
    assert r6.stability.gm_uncorrected_m.nominal == pytest.approx(
        r6.hydrostatics.z_m_m - z_g_manual, rel=1e-12
    )
    assert r6.stability.gm_effective_m.nominal == pytest.approx(
        r6.stability.gm_uncorrected_m.nominal - r6.stability.gm_free_surface_correction_m.nominal,
        rel=1e-12,
    )

    # Unbalanced N = 9 & N = 12 withhold balanced-draft GM completely
    for r_fail in (r9, r12):
        assert r_fail.stability.balanced_draft_nominal is False
        assert r_fail.stability.z_g_m is None
        assert r_fail.stability.gm_effective_m is None
        assert r_fail.stability_check.verdict is FeasibilityVerdict.NOT_APPLICABLE


def test_suite3_uncertainty_box_seal_flip_and_sensitivity_ranking() -> None:
    """16,384-corner box gives honest verdicts; gravity loop seal fails N=6; stage height leads."""
    sd = get_preset("san_diego_clear_summer")

    r1_u = evaluate_physical_feasibility(sd.model_copy(update={"n_stages": 1}))
    r6_u = evaluate_physical_feasibility(sd)
    r9_u = evaluate_physical_feasibility(sd.model_copy(update={"n_stages": 9}))
    r12_u = evaluate_physical_feasibility(sd.model_copy(update={"n_stages": 12}))

    assert r1_u.corner_count == 16384
    assert r1_u.overall_verdict is FeasibilityVerdict.PASS
    # N=6 nominal passes (+0.683 m), while antithetic extreme corners dip below 0
    assert r6_u.spar_spare_height_m.nominal > 0.60
    assert r6_u.spar_spare_height_m.low < 0.0 < r6_u.spar_spare_height_m.high
    assert r6_u.overall_verdict is FeasibilityVerdict.UNDETERMINED
    # N=9 nominal fails (-0.294 m) while light/compact corners pass -> UNDETERMINED, nominal GM None
    assert r9_u.overall_verdict is FeasibilityVerdict.UNDETERMINED
    assert r9_u.stability.balanced_draft_nominal is False
    assert r9_u.stability.gm_effective_m is None
    assert r9_u.stability_check.verdict is FeasibilityVerdict.UNDETERMINED
    # N=12 fails across all 16,384 corners
    assert r12_u.overall_verdict is FeasibilityVerdict.FAIL
    assert r12_u.stability_check.verdict is FeasibilityVerdict.NOT_APPLICABLE

    # Controlled architectural change: switching N=6 to passive gravity loop seals fails all corners
    r6_gls = evaluate_physical_feasibility(
        sd, assumptions=PackagingAssumptions(stage_seal_mode=StageSealMode.GRAVITY_LOOP_SEAL)
    )
    assert r6_gls.overall_verdict is FeasibilityVerdict.FAIL
    assert r6_gls.fit_check.verdict is FeasibilityVerdict.FAIL
    assert r6_gls.mass_balance_check.verdict is FeasibilityVerdict.FAIL
    assert r6_gls.stability_check.verdict is FeasibilityVerdict.NOT_APPLICABLE
    assert r6_gls.spar_spare_height_m.high < 0.0

    # Sensitivity ranking demonstrates stage_module_height_m dominates the N=6 verdict
    sens = compute_uncertainty_sensitivity(sd)
    assert sens[0].parameter == "stage_module_height_m"
    assert sens[0].spare_height_swing_m > 0.80
    assert sens[0].spare_height_swing_m > 5.0 * sens[1].spare_height_swing_m


def test_suite3_aperture_2m2_vs_25m2_fixed_hull() -> None:
    """25 m^2 aperture at fixed hull fails collar receiver fit, is overweight, and withholds GM."""
    sd = get_preset("san_diego_clear_summer")
    det = PackagingAssumptions.deterministic_nominal()

    r_2 = evaluate_physical_feasibility(sd, assumptions=det)
    r_25 = evaluate_physical_feasibility(
        sd.model_copy(update={"aperture_area_m2": 25.0}), assumptions=det
    )

    assert r_2.overall_verdict is FeasibilityVerdict.PASS
    assert r_25.overall_verdict is FeasibilityVerdict.FAIL
    assert r_25.fit_check.verdict is FeasibilityVerdict.FAIL
    assert r_25.areas.collar_receiver_radial_margin_m < -0.50
    assert r_25.mass_balance_check.verdict is FeasibilityVerdict.FAIL
    assert r_25.mass_budget.required_ballast_mass_kg.nominal < -1000.0
    assert r_25.stability_check.verdict is FeasibilityVerdict.NOT_APPLICABLE
    assert r_25.stability.gm_effective_m is None


def test_suite3_exact_fit_slight_interference_overweight_ballast_space_and_unknowns() -> None:
    """Verify exact 0.000 m fit, -0.001 m interference, overweight, concrete overflow, & None."""
    sd = get_preset("san_diego_clear_summer")
    det = PackagingAssumptions.deterministic_nominal()
    base = evaluate_physical_feasibility(sd, assumptions=det)
    exact_offset = base.spar_spare_height_m.nominal
    assert exact_offset > 0.50

    # 1. Exact fit (spare == 0.000 m) -> PASS
    r_exact = evaluate_physical_feasibility(
        sd,
        assumptions=PackagingAssumptions.deterministic_nominal(ballast_z_offset_m=exact_offset),
    )
    assert r_exact.spar_spare_height_m.nominal == pytest.approx(0.0, abs=1e-12)
    assert r_exact.fit_check.verdict is FeasibilityVerdict.PASS
    assert r_exact.mass_balance_check.verdict is FeasibilityVerdict.PASS
    assert r_exact.stability_check.verdict is FeasibilityVerdict.PASS
    assert r_exact.overall_verdict is FeasibilityVerdict.PASS

    # 2. Slight interference (spare == -0.001 m = -1 mm) -> FAIL & GM withheld
    r_interf = evaluate_physical_feasibility(
        sd,
        assumptions=PackagingAssumptions.deterministic_nominal(
            ballast_z_offset_m=exact_offset + 0.001
        ),
    )
    assert r_interf.spar_spare_height_m.nominal == pytest.approx(-0.001, abs=1e-12)
    assert r_interf.fit_check.verdict is FeasibilityVerdict.FAIL
    assert r_interf.mass_balance_check.verdict is FeasibilityVerdict.FAIL
    assert r_interf.stability_check.verdict is FeasibilityVerdict.NOT_APPLICABLE
    assert r_interf.stability.gm_effective_m is None

    # 3. Overweight at design draft (retained onboard water exceeds displaced mass headroom)
    r_over = evaluate_physical_feasibility(
        sd,
        assumptions=PackagingAssumptions.deterministic_nominal(retained_product_mass_kg=1200.0),
    )
    assert r_over.mass_budget.required_ballast_mass_kg.nominal < 0.0
    assert r_over.mass_balance_check.verdict is FeasibilityVerdict.FAIL
    assert "Overweight" in r_over.mass_balance_check.limiting_component
    assert r_over.stability_check.verdict is FeasibilityVerdict.NOT_APPLICABLE
    assert r_over.stability.gm_effective_m is None

    # 4. Insufficient ballast cavity space (NOT overweight, but concrete ballast overflows bay)
    r_conc = evaluate_physical_feasibility(
        sd,
        assumptions=PackagingAssumptions.deterministic_nominal(
            ballast_material=BallastMaterial.CONCRETE
        ),
    )
    assert r_conc.mass_budget.required_ballast_mass_kg.nominal > 0.0
    assert (
        r_conc.mass_budget.required_ballast_volume_m3.nominal
        > r_conc.mass_budget.available_ballast_volume_m3.nominal
    )
    assert r_conc.mass_balance_check.verdict is FeasibilityVerdict.FAIL
    assert "cavity" in r_conc.mass_balance_check.limiting_component.lower()
    assert r_conc.stability_check.verdict is FeasibilityVerdict.NOT_APPLICABLE
    assert r_conc.stability.gm_effective_m is None

    # 5. Missing / unknown decisive inputs -> UNDETERMINED
    for missing_field, opts in (
        ("stage_module_height_m", PackagingAssumptions(stage_module_height_m=None)),
        ("ballast_density_kg_m3", PackagingAssumptions(ballast_density_kg_m3=None)),
    ):
        r_unk = evaluate_physical_feasibility(sd, assumptions=opts)
        assert r_unk.overall_verdict is FeasibilityVerdict.UNDETERMINED
        assert r_unk.fit_check.verdict is FeasibilityVerdict.UNDETERMINED
        assert r_unk.mass_balance_check.verdict is FeasibilityVerdict.UNDETERMINED
        assert r_unk.stability_check.verdict is FeasibilityVerdict.UNDETERMINED
        assert missing_field in r_unk.missing_inputs

    # 6. Free-surface baffling scales FSC by 1 / N_baffles^2
    r_baf2 = evaluate_physical_feasibility(
        sd,
        assumptions=PackagingAssumptions.deterministic_nominal(free_surface_baffle_count=2),
    )
    assert base.stability.gm_free_surface_correction_m is not None
    assert r_baf2.stability.gm_free_surface_correction_m is not None
    assert r_baf2.stability.gm_free_surface_correction_m.nominal == pytest.approx(
        base.stability.gm_free_surface_correction_m.nominal / 4.0, rel=1e-12
    )


# ---------------------------------------------------------------------------
# Suite 4: Exact Vertical Mass Shift Theorem & Zero-Crossing Stability Failure
# ---------------------------------------------------------------------------
def test_suite4_vertical_mass_shift_theorem_and_gm_zero_crossing() -> None:
    """Shifting fixed mass m upward by dz at constant M_disp changes GM_uncorr by -m*dz/M_disp."""
    cfg_n1 = get_preset("san_diego_clear_summer").model_copy(update={"n_stages": 1})
    r0 = evaluate_physical_feasibility(
        cfg_n1, assumptions=PackagingAssumptions.deterministic_nominal(ballast_z_offset_m=0.0)
    )
    assert r0.overall_verdict is FeasibilityVerdict.PASS
    assert r0.stability.gm_uncorrected_m is not None
    assert r0.stability.gm_effective_m is not None

    m_ballast = r0.mass_budget.required_ballast_mass_kg.nominal
    m_disp = r0.hydrostatics.m_disp_kg
    gm0_u = r0.stability.gm_uncorrected_m.nominal
    assert gm0_u > 0.90

    for dz in (0.50, 1.00, 2.00, 2.15, 2.25):
        rz = evaluate_physical_feasibility(
            cfg_n1, assumptions=PackagingAssumptions.deterministic_nominal(ballast_z_offset_m=dz)
        )
        assert rz.fit_check.verdict is FeasibilityVerdict.PASS
        assert rz.mass_balance_check.verdict is FeasibilityVerdict.PASS
        assert rz.hydrostatics.m_disp_kg == pytest.approx(m_disp, rel=1e-14)
        assert rz.mass_budget.required_ballast_mass_kg.nominal == pytest.approx(
            m_ballast, rel=1e-14
        )
        assert rz.stability.gm_uncorrected_m is not None
        assert rz.stability.gm_effective_m is not None

        expected_delta_gm = -m_ballast * dz / m_disp
        actual_delta_gm = rz.stability.gm_uncorrected_m.nominal - gm0_u
        assert actual_delta_gm == pytest.approx(expected_delta_gm, rel=1e-12, abs=1e-12)

        if dz <= 2.00:
            assert rz.stability.gm_effective_m.nominal > 0.0
            assert rz.stability_check.verdict is FeasibilityVerdict.PASS
            assert rz.overall_verdict is FeasibilityVerdict.PASS
        else:
            # Explicit zero-crossing: fits and balances at z = 0, yet GM < 0 -> FAIL!
            assert rz.stability.gm_uncorrected_m.nominal < 0.0
            assert rz.stability.gm_effective_m.nominal < 0.0
            assert rz.stability_check.verdict is FeasibilityVerdict.FAIL
            assert rz.overall_verdict is FeasibilityVerdict.FAIL


# ---------------------------------------------------------------------------
# Suite 5: Input Validation & M4 Thermal/Optical Solver Invariance
# ---------------------------------------------------------------------------
def test_suite5_hull_and_range_validation_guards() -> None:
    """Reject non-physical hull geometry or invalid uncertainty intervals."""
    with pytest.raises(ValueError, match="low <= nominal <= high"):
        UncertainRange(0.40, 0.30, 0.50)
    with pytest.raises(ValueError, match="spar_radius_m"):
        SparHullGeometry(collar_radius_m=0.50, spar_radius_m=0.60)
    with pytest.raises(ValueError, match="ballast_z_offset_m"):
        PackagingAssumptions(ballast_z_offset_m=-0.05)


def test_suite5_m4_thermal_and_mojo_outputs_unchanged() -> None:
    """M5 feasibility evaluation does not alter M4 Python or Mojo thermal results."""
    sd = get_preset("san_diego_clear_summer")
    py_before = solve_diurnal_med_python(sd)
    rep = evaluate_physical_feasibility(sd)
    py_after = solve_diurnal_med_python(sd)

    assert rep.hull == REFERENCE_SPAR_HULL
    assert py_before.summary.m_distillate_total_kg == py_after.summary.m_distillate_total_kg
    assert py_before.summary.t_k_1_peak == py_after.summary.t_k_1_peak
    assert py_before.summary.gor == py_after.summary.gor
    assert py_before.summary.min_scaling_margin_k == py_after.summary.min_scaling_margin_k
    assert py_before.summary.m_distillate_total_kg == pytest.approx(64.808241, rel=1e-5)

    assert is_mojo_available() is True
    mojo_before = solve_diurnal_med_mojo(sd)
    _ = evaluate_physical_feasibility(sd)
    mojo_after = solve_diurnal_med_mojo(sd)

    assert mojo_before.summary.m_distillate_total_kg == mojo_after.summary.m_distillate_total_kg
    assert mojo_before.summary.t_k_1_peak == mojo_after.summary.t_k_1_peak
    assert mojo_before.summary.gor == mojo_after.summary.gor
    assert mojo_before.summary.m_distillate_total_kg == pytest.approx(
        py_before.summary.m_distillate_total_kg, rel=1e-5
    )


# ---------------------------------------------------------------------------
# Suite 6: Critic Regressions (Blocker 1-2, Major 1-2, Minor 1-2, Parity)
# ---------------------------------------------------------------------------
def test_suite6_blocker1_retained_product_bladder_volume_and_non_overlap() -> None:
    """Retained onboard distillate occupies real bladder height below condenser (no magic space)."""
    sd = get_preset("san_diego_clear_summer")
    det0 = PackagingAssumptions.deterministic_nominal(retained_product_mass_kg=0.0)
    det800 = PackagingAssumptions.deterministic_nominal(retained_product_mass_kg=800.0)

    # Critic Paradox 1: N=9 with 800 kg retained water must stay FAIL (spare < -2.2 m)
    r9_800 = evaluate_physical_feasibility(
        sd.model_copy(update={"n_stages": 9}), assumptions=det800
    )
    assert r9_800.overall_verdict is FeasibilityVerdict.FAIL
    assert r9_800.spar_spare_height_m.nominal < -2.2
    assert r9_800.stability_check.verdict is FeasibilityVerdict.NOT_APPLICABLE
    assert r9_800.stability.gm_effective_m is None

    # Critic Paradox 2: N=6 adding 800 kg water reduces spare height (fails at < -1.2 m)
    r6_0 = evaluate_physical_feasibility(sd, assumptions=det0)
    r6_800 = evaluate_physical_feasibility(sd, assumptions=det800)
    assert r6_800.spar_spare_height_m.nominal < r6_0.spar_spare_height_m.nominal
    assert r6_800.spar_spare_height_m.nominal < -1.2
    assert r6_800.overall_verdict is FeasibilityVerdict.FAIL

    # Moderate onboard storage (50 kg) fits cleanly with dedicated non-overlapping storage block
    r6_50 = evaluate_physical_feasibility(
        sd, assumptions=PackagingAssumptions.deterministic_nominal(retained_product_mass_kg=50.0)
    )
    assert r6_50.overall_verdict is FeasibilityVerdict.PASS
    cond_blk = next(b for b in r6_50.section_geometry.blocks if b.category == "condenser")
    stor_blk = next(b for b in r6_50.section_geometry.blocks if b.category == "storage")
    bal_blk = next(b for b in r6_50.section_geometry.blocks if b.category == "ballast")
    assert stor_blk.z_top_m == pytest.approx(cond_blk.z_bottom_m, abs=1e-12)
    assert stor_blk.z_bottom_m < stor_blk.z_top_m
    assert bal_blk.z_top_m <= stor_blk.z_bottom_m + 1e-12


def test_suite6_blocker2_exact_16384_hypercube_antithetic_corners_and_parity() -> None:
    """Exact 2^14 hypercube catches antithetic corners missed by bundling & matches scalar."""
    import random

    from tribikos.physics.feasibility import (
        _evaluate_corners_vectorized,
        _evaluate_realization,
        _extract_point_params,
        compute_hull_hydrostatics,
    )

    sd = get_preset("san_diego_clear_summer")

    # Critic Counterexample 1: N=5, ballast_z_offset_m=0.3679 -> antithetic bore vs weight corner
    r_ce1 = evaluate_physical_feasibility(
        sd.model_copy(update={"n_stages": 5}),
        assumptions=PackagingAssumptions(ballast_z_offset_m=0.3679),
    )
    assert r_ce1.corner_count == 16384
    assert r_ce1.fit_check.margin is not None
    assert r_ce1.fit_check.margin.low < 0.0 < r_ce1.fit_check.margin.high
    assert r_ce1.overall_verdict is FeasibilityVerdict.UNDETERMINED

    # Critic Counterexample 2: N=1, ballast_z_offset_m=1.944 -> antithetic top/bottom shell corner
    r_ce2 = evaluate_physical_feasibility(
        sd.model_copy(update={"n_stages": 1}),
        assumptions=PackagingAssumptions(ballast_z_offset_m=1.944),
    )
    assert r_ce2.corner_count == 16384
    assert r_ce2.stability.gm_effective_m is not None
    assert r_ce2.stability.gm_effective_m.low < 0.0 < r_ce2.stability.gm_effective_m.high
    assert r_ce2.stability_check.verdict is FeasibilityVerdict.UNDETERMINED
    assert r_ce2.overall_verdict is FeasibilityVerdict.UNDETERMINED

    # Direct parity check: 50 random vertices of the 16,384 hypercube match scalar < 1e-13
    opts = PackagingAssumptions(retained_product_mass_kg=40.0, ballast_z_offset_m=0.10)
    hydro = compute_hull_hydrostatics(REFERENCE_SPAR_HULL, sd.t_sea_k, sd.s_sea_kg_kg)
    r_stage = opts.resolved_stage_module_height()
    r_bal = opts.resolved_ballast_density()
    assert (
        opts.collar_shell_thickness_m is not None
        and opts.spar_shell_thickness_m is not None
        and opts.stiffener_mass_factor is not None
        and opts.insulation_thickness_m is not None
        and opts.radial_service_clearance_m is not None
        and r_stage is not None
        and opts.stage1_headspace_m is not None
        and opts.downstream_stage_holdup_kg is not None
        and opts.dome_areal_mass_kg_m2 is not None
        and opts.outrigger_areal_mass_kg_m2 is not None
        and opts.aux_equipment_mass_kg is not None
        and opts.aux_bay_height_m is not None
        and opts.condenser_base_height_m is not None
        and r_bal is not None
    )
    ranges_14 = (
        opts.collar_shell_thickness_m,
        opts.spar_shell_thickness_m,
        opts.stiffener_mass_factor,
        opts.insulation_thickness_m,
        opts.radial_service_clearance_m,
        r_stage,
        opts.stage1_headspace_m,
        opts.downstream_stage_holdup_kg,
        opts.dome_areal_mass_kg_m2,
        opts.outrigger_areal_mass_kg_m2,
        opts.aux_equipment_mass_kg,
        opts.aux_bay_height_m,
        opts.condenser_base_height_m,
        r_bal,
    )
    vec = _evaluate_corners_vectorized(sd, REFERENCE_SPAR_HULL, hydro, opts, ranges_14)
    rng = random.Random(2026)
    for idx in rng.sample(range(16384), 50):
        sc = _evaluate_realization(
            sd, REFERENCE_SPAR_HULL, hydro, opts, _extract_point_params(vec.params_matrix, idx)
        )
        assert float(vec.dry_mass_kg[idx]) == pytest.approx(sc.dry_mass_kg, rel=1e-13, abs=1e-13)
        assert float(vec.operating_liquid_mass_kg[idx]) == pytest.approx(
            sc.operating_liquid_mass_kg, rel=1e-13, abs=1e-13
        )
        assert float(vec.spar_spare_height_m[idx]) == pytest.approx(
            sc.spar_spare_height_m, rel=1e-13, abs=1e-13
        )
        assert float(vec.fit_margin_m[idx]) == pytest.approx(sc.fit_margin_m, rel=1e-13, abs=1e-13)
        assert bool(vec.mass_balanced[idx]) is sc.mass_balanced
        assert bool(vec.hydro_valid[idx]) is sc.hydro_valid
        if sc.hydro_valid:
            assert sc.gm_eff_m is not None
            assert float(vec.gm_eff_m[idx]) == pytest.approx(sc.gm_eff_m, rel=1e-13, abs=1e-13)


def test_suite6_major1_gm_withheld_on_containment_failure_even_when_weight_balances() -> None:
    """Protruding receiver (C=1.0) or overflowing Stage-1 collar (500 kg) must withhold GM."""
    sd = get_preset("san_diego_clear_summer")
    det = PackagingAssumptions.deterministic_nominal()

    # C = 1.0: D_win = 1.596 m > collar bore 1.278 m, even though mass balances -> withhold GM
    r_1x = evaluate_physical_feasibility(
        sd.model_copy(update={"concentration_ratio": 1.0}), assumptions=det
    )
    assert r_1x.fit_check.verdict is FeasibilityVerdict.FAIL
    assert r_1x.stability_check.verdict is FeasibilityVerdict.NOT_APPLICABLE
    assert r_1x.stability.gm_effective_m is None
    assert r_1x.stability.z_g_m is None

    # Huge Stage-1 holdup (500 kg) overflows collar axial height -> withhold GM
    r_m1 = evaluate_physical_feasibility(
        sd.model_copy(update={"holdup_mass_1_kg": 500.0}), assumptions=det
    )
    assert r_m1.areas.collar_receiver_axial_margin_m < 0.0
    assert r_m1.fit_check.verdict is FeasibilityVerdict.FAIL
    assert r_m1.stability_check.verdict is FeasibilityVerdict.NOT_APPLICABLE
    assert r_m1.stability.gm_effective_m is None


def test_suite6_major2_m4_rao_flag_stays_true_at_zg_minus_1p600_due_to_fsc_and_i55() -> None:
    """Even when ballast is raised to hit z_G == -1.600 m, FSC & pitch inertia flag M4 RAO ref."""
    cfg_n1 = get_preset("san_diego_clear_summer").model_copy(update={"n_stages": 1})
    r0 = evaluate_physical_feasibility(
        cfg_n1, assumptions=PackagingAssumptions.deterministic_nominal(ballast_z_offset_m=0.0)
    )
    assert r0.stability.z_g_m is not None
    m_bal = r0.mass_budget.required_ballast_mass_kg.nominal
    m_disp = r0.hydrostatics.m_disp_kg
    dz_target = (-1.600 - r0.stability.z_g_m.nominal) * m_disp / m_bal
    r_match_zg = evaluate_physical_feasibility(
        cfg_n1,
        assumptions=PackagingAssumptions.deterministic_nominal(ballast_z_offset_m=dz_target),
    )
    assert r_match_zg.overall_verdict is FeasibilityVerdict.PASS
    assert r_match_zg.stability.z_g_m is not None
    assert r_match_zg.stability.z_g_m.nominal == pytest.approx(-1.600, abs=1e-6)
    assert r_match_zg.m4_rao_reference_only is True
    assert "dGM_FSC" in r_match_zg.m4_rao_reference_reason
    assert "I_55" in r_match_zg.m4_rao_reference_reason


def test_suite6_minor1_and_minor2_insulation_centroid_and_window_flange_closure() -> None:
    """Verify collar step-ring insulation centroid, N=1 z_bottom, and exact window flange touch."""
    from tribikos.physics.feasibility import WINDOW_LOWER_SEAL_M, WINDOW_UPPER_BEZEL_M

    sd = get_preset("san_diego_clear_summer")
    det = PackagingAssumptions.deterministic_nominal()

    # MINOR-1: N=1 has zero spar insulation -> z_bottom_m == -collar_draft_m (-0.450 m)
    r1 = evaluate_physical_feasibility(sd.model_copy(update={"n_stages": 1}), assumptions=det)
    ins_comp = next(c for c in r1.mass_budget.components_nominal if "insulation" in c.name.lower())
    assert ins_comp.z_bottom_m == pytest.approx(-REFERENCE_SPAR_HULL.collar_draft_m, abs=1e-12)
    # Step-ring mass at -0.450 m pulls z_cm below the collar wall midpoint (-0.075 m)
    assert ins_comp.z_cm_m < -0.075

    # MINOR-2: Exact block closure when collar_receiver_axial_margin == 0
    margin0 = r1.areas.collar_receiver_axial_margin_m
    det_touch = PackagingAssumptions.deterministic_nominal()
    assert det_touch.stage1_headspace_m is not None
    touch_opts = PackagingAssumptions(
        collar_shell_thickness_m=det_touch.collar_shell_thickness_m,
        spar_shell_thickness_m=det_touch.spar_shell_thickness_m,
        stiffener_mass_factor=det_touch.stiffener_mass_factor,
        insulation_thickness_m=det_touch.insulation_thickness_m,
        radial_service_clearance_m=det_touch.radial_service_clearance_m,
        stage_module_height_m=det_touch.stage_module_height_m,
        stage1_headspace_m=UncertainRange.point(
            det_touch.stage1_headspace_m.nominal + margin0, "m"
        ),
        downstream_stage_holdup_kg=det_touch.downstream_stage_holdup_kg,
        dome_areal_mass_kg_m2=det_touch.dome_areal_mass_kg_m2,
        outrigger_areal_mass_kg_m2=det_touch.outrigger_areal_mass_kg_m2,
        aux_equipment_mass_kg=det_touch.aux_equipment_mass_kg,
        aux_bay_height_m=det_touch.aux_bay_height_m,
        condenser_base_height_m=det_touch.condenser_base_height_m,
        ballast_density_kg_m3=det_touch.ballast_density_kg_m3,
    )
    r_touch = evaluate_physical_feasibility(
        sd.model_copy(update={"n_stages": 1}), assumptions=touch_opts
    )
    assert r_touch.areas.collar_receiver_axial_margin_m == pytest.approx(0.0, abs=1e-12)
    win_blk = next(b for b in r_touch.section_geometry.blocks if b.category == "receiver")
    s1_hw = next(c for c in r_touch.mass_budget.components_nominal if "basin" in c.name.lower())
    assert win_blk.z_top_m == pytest.approx(
        REFERENCE_SPAR_HULL.freeboard_height_m - WINDOW_UPPER_BEZEL_M, abs=1e-12
    )
    assert win_blk.z_bottom_m - WINDOW_LOWER_SEAL_M == pytest.approx(s1_hw.z_top_m, abs=1e-12)


# ---------------------------------------------------------------------------
# Suite 7: Astra M5-R1 Regressions (Certified Interval Bounds, M4 I55, Seal, Depth)
# ---------------------------------------------------------------------------
def test_suite7_astra_interior_feasible_counterexample_stays_undetermined() -> None:
    """Opposing constraints failing opposite box corners must return UNDETERMINED, never FAIL."""
    from dataclasses import replace

    sd = get_preset("san_diego_clear_summer")
    cfg = sd.model_copy(
        update={"n_stages": 10, "aperture_area_m2": 2.68, "concentration_ratio": 2.0}
    )
    box = PackagingAssumptions(ballast_z_offset_m=0.40)

    # 1. Full 14-D box: every vertex fails one of the two opposing constraints, yet interior fits
    r_full = evaluate_physical_feasibility(cfg, assumptions=box)
    assert r_full.corner_count == 16384
    assert r_full.fit_check.verdict is FeasibilityVerdict.UNDETERMINED
    assert r_full.stability_check.verdict is FeasibilityVerdict.UNDETERMINED
    assert r_full.stability.gm_effective_m is None
    assert r_full.overall_verdict is FeasibilityVerdict.UNDETERMINED

    # 2. 1-D collar_shell_thickness_m slice: 5 mm fails spar spare, 8 mm fails collar bore,
    #    interior 6.5 mm PASSES all checks!
    pt = UncertainRange.point
    r_stage = box.resolved_stage_module_height()
    r_bal = box.resolved_ballast_density()
    assert (
        box.spar_shell_thickness_m is not None
        and box.stiffener_mass_factor is not None
        and box.downstream_stage_holdup_kg is not None
        and box.dome_areal_mass_kg_m2 is not None
        and box.outrigger_areal_mass_kg_m2 is not None
        and box.aux_equipment_mass_kg is not None
        and box.insulation_thickness_m is not None
        and box.radial_service_clearance_m is not None
        and box.stage1_headspace_m is not None
        and box.aux_bay_height_m is not None
        and box.condenser_base_height_m is not None
        and r_stage is not None
        and r_bal is not None
    )
    edge = replace(
        box,
        spar_shell_thickness_m=pt(box.spar_shell_thickness_m.high),
        stiffener_mass_factor=pt(box.stiffener_mass_factor.high),
        downstream_stage_holdup_kg=pt(box.downstream_stage_holdup_kg.high),
        dome_areal_mass_kg_m2=pt(box.dome_areal_mass_kg_m2.high),
        outrigger_areal_mass_kg_m2=pt(box.outrigger_areal_mass_kg_m2.high),
        aux_equipment_mass_kg=pt(box.aux_equipment_mass_kg.high),
        insulation_thickness_m=pt(box.insulation_thickness_m.low),
        radial_service_clearance_m=pt(box.radial_service_clearance_m.low),
        stage1_headspace_m=pt(box.stage1_headspace_m.low),
        aux_bay_height_m=pt(box.aux_bay_height_m.low),
        condenser_base_height_m=pt(box.condenser_base_height_m.low),
        stage_module_height_m=pt(r_stage.low),
        ballast_density_kg_m3=pt(r_bal.high),
    )

    r_line = evaluate_physical_feasibility(cfg, assumptions=edge)
    assert r_line.fit_check.verdict is FeasibilityVerdict.UNDETERMINED
    assert r_line.stability_check.verdict is FeasibilityVerdict.UNDETERMINED
    assert r_line.stability.gm_effective_m is None
    assert r_line.overall_verdict is FeasibilityVerdict.UNDETERMINED

    # Interior concrete witness at t_shell_c = 6.5 mm PASSES!
    r_mid = evaluate_physical_feasibility(
        cfg, assumptions=replace(edge, collar_shell_thickness_m=pt(0.0065))
    )
    assert r_mid.overall_verdict is FeasibilityVerdict.PASS
    assert r_mid.areas.collar_receiver_radial_margin_m > 0.0004
    assert r_mid.spar_spare_height_m.nominal > 0.0025
    assert r_mid.stability.gm_effective_m is not None
    assert r_mid.stability.gm_effective_m.nominal > 0.25


def test_suite7_certified_interval_enclosure_soundness_invariant() -> None:
    """Certified interval bounds must always enclose every sampled vertex and nominal point."""
    import numpy as np

    from tribikos.physics.feasibility import (
        _evaluate_corners_vectorized,
        _evaluate_interval_bounds,
    )

    sd = get_preset("san_diego_clear_summer")
    opts = PackagingAssumptions()
    r_stage = opts.resolved_stage_module_height()
    r_bal = opts.resolved_ballast_density()
    assert (
        opts.collar_shell_thickness_m is not None
        and opts.spar_shell_thickness_m is not None
        and opts.stiffener_mass_factor is not None
        and opts.insulation_thickness_m is not None
        and opts.radial_service_clearance_m is not None
        and r_stage is not None
        and opts.stage1_headspace_m is not None
        and opts.downstream_stage_holdup_kg is not None
        and opts.dome_areal_mass_kg_m2 is not None
        and opts.outrigger_areal_mass_kg_m2 is not None
        and opts.aux_equipment_mass_kg is not None
        and opts.aux_bay_height_m is not None
        and opts.condenser_base_height_m is not None
        and r_bal is not None
    )
    ranges_14 = (
        opts.collar_shell_thickness_m,
        opts.spar_shell_thickness_m,
        opts.stiffener_mass_factor,
        opts.insulation_thickness_m,
        opts.radial_service_clearance_m,
        r_stage,
        opts.stage1_headspace_m,
        opts.downstream_stage_holdup_kg,
        opts.dome_areal_mass_kg_m2,
        opts.outrigger_areal_mass_kg_m2,
        opts.aux_equipment_mass_kg,
        opts.aux_bay_height_m,
        opts.condenser_base_height_m,
        r_bal,
    )

    for n_stages in (1, 6, 12):
        cfg = sd.model_copy(update={"n_stages": n_stages})
        hydro = compute_hull_hydrostatics(REFERENCE_SPAR_HULL, cfg.t_sea_k, cfg.s_sea_kg_kg)
        vec = _evaluate_corners_vectorized(cfg, REFERENCE_SPAR_HULL, hydro, opts, ranges_14)
        cert = _evaluate_interval_bounds(cfg, REFERENCE_SPAR_HULL, hydro, opts, ranges_14)

        assert cert.c_spar_spare_m.lo <= float(np.min(vec.spar_spare_height_m)) + 1e-11
        assert cert.c_spar_spare_m.hi >= float(np.max(vec.spar_spare_height_m)) - 1e-11
        if bool(np.any(vec.hydro_valid)):
            gme_v = vec.gm_eff_m[vec.hydro_valid]
            assert cert.c_gm_eff_m.lo <= float(np.min(gme_v)) + 1e-11
            assert cert.c_gm_eff_m.hi >= float(np.max(gme_v)) - 1e-11


def test_suite7_m4_reference_dry_i55_matches_notebook_derivation() -> None:
    """M4_REFERENCE_I55_KG_M2 must match the M4 notebook's 8,020.374 kg*m^2 derivation."""
    from tribikos.physics import M4_REFERENCE_I55_KG_M2, compute_m4_reference_dry_i55_kg_m2
    from tribikos.schemas import G_M_PER_S2

    nb_geom = _parse_notebook_spar_geom()
    rho = rho_sw(293.15, 0.035)
    cyls = (
        (nb_geom["R_c"], nb_geom["d_c"], -0.5 * nb_geom["d_c"]),
        (nb_geom["R_s"], nb_geom["d_s"] - nb_geom["d_c"], -0.5 * (nb_geom["d_c"] + nb_geom["d_s"])),
        (nb_geom["R_p"], nb_geom["d_p"] - nb_geom["d_s"], -0.5 * (nb_geom["d_s"] + nb_geom["d_p"])),
    )
    parts = [(rho * math.pi * r * r * h, h, z) for r, h, z in cyls]
    m_kg = sum(m for m, _, _ in parts)
    z_b = sum(m * z for m, _, z in parts) / m_kg
    z_m = z_b + rho * math.pi * nb_geom["R_c"] ** 4 / (4.0 * m_kg)
    z_g = nb_geom["z_G"]
    c55 = m_kg * G_M_PER_S2 * (z_m - z_g)
    a15 = m_kg * (z_b - z_g)
    a55 = sum(m * ((z - z_g) ** 2 + h * h / 12.0) for m, h, z in parts) + (
        (16.0 / 45.0) * rho * (nb_geom["R_p"] ** 5 - nb_geom["R_s"] ** 5)
    )
    i55_expected = (
        c55 * (nb_geom["T_n_target_s"] / (2.0 * math.pi)) ** 2
        + (a15**2) / (2.0 * m_kg)
        - a55
    )

    assert i55_expected == pytest.approx(8020.374, abs=0.01)
    assert M4_REFERENCE_I55_KG_M2 == pytest.approx(i55_expected, rel=1e-12)
    assert compute_m4_reference_dry_i55_kg_m2() == pytest.approx(i55_expected, rel=1e-12)


def test_suite7_seal_hydraulics_advisory_and_unclamped_fluid_depths() -> None:
    """Verify gravity loop-seal unverified advisory + snapshot shortfall & unclamped fluid depth."""
    sd = get_preset("san_diego_clear_summer")

    # 1. Gravity loop seal without snapshot: unverified advisory
    cfg_3 = sd.model_copy(update={"n_stages": 3, "aperture_area_m2": 4.0})
    opts_gls = PackagingAssumptions(stage_seal_mode=StageSealMode.GRAVITY_LOOP_SEAL)
    r_no_snap = evaluate_physical_feasibility(cfg_3, assumptions=opts_gls)
    assert r_no_snap.seal_advisory.pressure_and_routing_verified is False
    assert r_no_snap.seal_advisory.snapshot_max_delta_p_kpa is None
    assert r_no_snap.seal_advisory.snapshot_head_shortfall_flag is False
    assert "unverified in M5" in r_no_snap.seal_advisory.note

    # 2. Gravity loop seal WITH Astra's 3-stage 4 m^2 Mojo snapshot -> flags ~18.8 kPa / 1.88 m!
    if is_mojo_available():
        diurnal = solve_diurnal_med_mojo(cfg_3)
        temps = [sp.t_v_peak for sp in diurnal.stage_profiles[:3]]
        r_snap = evaluate_physical_feasibility(
            cfg_3, assumptions=opts_gls, stage_vapor_temps_k=temps
        )
        assert r_snap.seal_advisory.pressure_and_routing_verified is False
        assert r_snap.seal_advisory.snapshot_max_delta_p_kpa is not None
        assert r_snap.seal_advisory.snapshot_required_static_head_m is not None
        assert r_snap.seal_advisory.snapshot_max_delta_p_kpa > 15.0
        assert r_snap.seal_advisory.snapshot_required_static_head_m > 1.5
        assert r_snap.seal_advisory.snapshot_head_shortfall_flag is True

    # 3. Unclamped Stage-1 (~29.3 mm) & downstream stage (~8.3 mm) fluid depths
    det = PackagingAssumptions.deterministic_nominal()
    r6 = evaluate_physical_feasibility(sd, assumptions=det)
    rho = r6.hydrostatics.rho_sw_kg_m3
    s1_liq = next(
        c for c in r6.mass_budget.components_nominal if "Stage-1 boiling seawater" in c.name
    )
    h_fluid_1_expected = (12.0 / rho) / 0.400
    assert h_fluid_1_expected == pytest.approx(0.0292708, abs=1e-5)
    assert (s1_liq.z_top_m - s1_liq.z_bottom_m) == pytest.approx(h_fluid_1_expected, rel=1e-12)
    assert s1_liq.z_cm_m == pytest.approx(s1_liq.z_bottom_m + 0.5 * h_fluid_1_expected, rel=1e-12)

    s2_liq = next(
        c for c in r6.mass_budget.components_nominal if "MED Stage 2 brine tray liquid" in c.name
    )
    h_fluid_2_expected = (1.8 / rho) / r6.areas.spar_usable_area_m2
    assert h_fluid_2_expected == pytest.approx(0.00827, abs=1e-4)
    assert (s2_liq.z_top_m - s2_liq.z_bottom_m) == pytest.approx(h_fluid_2_expected, rel=1e-12)
    assert s2_liq.z_cm_m == pytest.approx(s2_liq.z_bottom_m + 0.5 * h_fluid_2_expected, rel=1e-12)


def test_suite7_signoff_followups_cautious_reason_seal_status_and_adjacent_snapshot() -> None:
    """Verify M5-S1 follow-ups: cautious UNDETERMINED copy, SealVerificationStatus & strict len."""
    from tribikos.physics import SealVerificationStatus

    sd = get_preset("san_diego_clear_summer")

    # Follow-Up 1: N=9, ballast_z_offset_m=0.661 has interval dependency widening (cert_hi > 0),
    # so UNDETERMINED copy must stay cautious (never claim every constraint is realizable)
    r_widen = evaluate_physical_feasibility(
        sd.model_copy(update={"n_stages": 9}),
        assumptions=PackagingAssumptions(ballast_z_offset_m=0.661),
    )
    assert r_widen.overall_verdict is FeasibilityVerdict.UNDETERMINED
    assert r_widen.fit_check.reason.startswith(
        "No sampled design fits. The current bounds cannot rule out a fit between samples."
    )
    if r_widen.mass_balance_check.verdict is FeasibilityVerdict.UNDETERMINED:
        assert r_widen.mass_balance_check.reason.startswith(
            "No sampled design balances. The current bounds cannot rule out a balanced loading"
        )
    assert r_widen.stability_check.verdict is FeasibilityVerdict.UNDETERMINED
    assert r_widen.stability_check.reason == (
        "No contained, balanced sample found (GM withheld on invalid samples). "
        "The current bounds cannot rule out a balanced loading between samples."
    )

    # Follow-Up 2: Distinguish 1-stage NOT_APPLICABLE, assumed mechanical trap, & passive loop
    r_n1 = evaluate_physical_feasibility(sd.model_copy(update={"n_stages": 1}))
    assert r_n1.seal_advisory.verification_status is SealVerificationStatus.NOT_APPLICABLE
    assert r_n1.seal_advisory.pressure_and_routing_verified is False

    r_n6_fo = evaluate_physical_feasibility(sd)
    assert (
        r_n6_fo.seal_advisory.verification_status
        is SealVerificationStatus.ASSUMED_MECHANICAL_TRAP_UNVERIFIED
    )
    assert r_n6_fo.seal_advisory.pressure_and_routing_verified is False
    assert "unverified in M5" in r_n6_fo.seal_advisory.note

    cfg_3 = sd.model_copy(update={"n_stages": 3, "aperture_area_m2": 4.0})
    opts_gls = PackagingAssumptions(stage_seal_mode=StageSealMode.GRAVITY_LOOP_SEAL)
    r_n3_gls = evaluate_physical_feasibility(cfg_3, assumptions=opts_gls)
    assert (
        r_n3_gls.seal_advisory.verification_status
        is SealVerificationStatus.PASSIVE_LOOP_UNVERIFIED
    )
    assert r_n3_gls.seal_advisory.pressure_and_routing_verified is False

    # Follow-Up 3: Never drop invalid elements or pair non-adjacent stages on snapshots
    for bad_temps in ([350.0, 200.0, 330.0], [350.0, 330.0]):
        r_bad = evaluate_physical_feasibility(
            cfg_3, assumptions=opts_gls, stage_vapor_temps_k=bad_temps
        )
        assert r_bad.seal_advisory.snapshot_max_delta_p_kpa is None
        assert r_bad.seal_advisory.snapshot_required_static_head_m is None
        assert r_bad.seal_advisory.snapshot_head_shortfall_flag is False
        assert "withheld" in r_bad.seal_advisory.note.lower()

    # Valid complete 3-stage snapshot computes exact adjacent dP (346.19 -> 329.40 -> 310.00 K)
    r_ok = evaluate_physical_feasibility(
        cfg_3, assumptions=opts_gls, stage_vapor_temps_k=[346.19, 329.40, 310.00]
    )
    assert r_ok.seal_advisory.snapshot_max_delta_p_kpa is not None
    assert r_ok.seal_advisory.snapshot_required_static_head_m is not None
    assert r_ok.seal_advisory.snapshot_max_delta_p_kpa > 15.0
    assert r_ok.seal_advisory.snapshot_head_shortfall_flag is True


