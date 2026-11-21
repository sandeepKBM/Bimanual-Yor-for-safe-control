"""levelset_maps: the pure comparison on analytic f, the stubs, the CLI surface.  No simulation (the sim maps are run by the CLI)."""
import numpy as np
import pytest

from world_model.v2.nero.contents import levelset_maps as LM

BOX = [(0.5, 5.0), (0.05, 5.0)]


def f_hyper(x):                                   # a_max(c) = 2 / c : a decreasing boundary like the torque row
    return 2.0 / x[0] - x[1]


def test_compare_reports_evals_boundary_and_agreement():
    ref = [(c, 2.0 / c) for c in np.linspace(0.5, 5.0, 600) if 0.05 <= 2.0 / c <= 5.0]
    r = LM.compare(f_hyper, BOX, (0.5, 0.05), 6, ls_kwargs=dict(n_rays=10, tol=0.01, seed=0, inward_only=True), ref_points=ref, label="t")
    assert r["guarantee"] == "sampled" and "not a certificate" in r["note"]
    assert r["evals"]["grid"] == 36 and r["evals"]["level_set"] > 0
    assert r["n_boundary"] >= 5 and not r["anchor_fails"]
    assert r["ref"]["max_dist_levelset_to_ref"] < 0.03        # bracket tol 0.01 + the reference's point spacing
    assert r["max_dist_levelset_to_grid"] < 2 * r["grid_cell_normalized"][0]
    assert "level set / grid" in LM.table(r)


def test_anchor_fails_is_reported():
    r = LM.compare(lambda x: -1.0, BOX, (0.5, 0.05), 3, ls_kwargs=dict(n_rays=4, tol=0.05))
    assert r["anchor_fails"] and r["n_boundary"] == 0


def test_tilt_and_carry_stubs_raise_with_the_pointer():
    with pytest.raises(NotImplementedError, match="tilt_measure.py:418"):
        LM.tilt_f()
    with pytest.raises(NotImplementedError, match="carry_cert"):
        LM.carry_f()


def test_module_declares_tags():
    assert LM.OK_MIN == 0.9 and "ASSUMED" in LM.__doc__ and "SYNTHETIC" in LM.__doc__
