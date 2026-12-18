"""drift tests: the pure-data core/tasks.py table equals the nero values it was copied from; admit / payload / readers reproduce the old code."""

import numpy as np
import pytest

from world_model.v2.backends import contents_specs as CS
from world_model.v2.core import tasks as TK


def _u(t, q):
    return TK.task(t).U_dict()[q]


def test_carry_thresholds():
    from world_model.v2.backends.carry import carry as CR
    for n in ("box_stand", "pot"):
        t = TK.task(n)
        assert t.U_dict()["obj_tilt_deg"].hi == CR.U_TILT_OBJ and t.R_dict()["obj_tilt_deg"].hi == CR.R_TILT_OBJ
        assert t.R_dict()["obj_speed"].hi == CR.R_SPEED
        assert t.U_dict()["drop_m"].hi == 0.01
    p = TK.task("pot")
    assert p.U_dict()["lid_slide_m"].hi == CR.LID_SLIDE_M and p.U_dict()["lid_dz_m"].hi == CR.LID_OFF_Z and p.U_dict()["lid_tilt_deg"].hi == CR.LID_TILT_DEG
    assert p.R_dict()["lid_slide_m"].hi == CR.LID_SLIDE_M


def test_behind_goal_matches_scene():
    from world_model.v2.backends.scenes import base_scene as BS
    from world_model.v2.backends.scenes import contents as SC
    for n in ("box_stand",):
        w = CS.build_world(n)
        t = TK.task(n)
        d = BS.place_pose_xy(w) - np.asarray(w.obj_xy)
        assert t.base == "swerve" and t.goal_support == "counter2" and t.moves == ()
        assert np.allclose(t.goal_dxy, d, atol=1e-4), (n, t.goal_dxy, d)


def test_prior_has_one_copy_and_matches_contents():
    from world_model.v2.proposer.agentchord_probe.nero import tasks as AT
    from world_model.v2.runs.carry import probe_trace
    from world_model.v2.backends.carry import probe
    from world_model.v2.proposer.vlm import contents_eval as CE
    assert not any(hasattr(m, "PRIOR") for m in (probe, probe_trace, AT))
    assert CE.PRIOR_BOX == TK.prior_box("box_stand")
    for n in ("box_stand", "pot"):
        t = TK.task(n)
        assert (t.prior.lo, t.prior.hi) == TK.prior_box(n)
        if n == "pot":
            from world_model.v2.backends.scenes import contents as SC
            assert TK.prior_box(n) == tuple(SC.POT_CONTENTS_KG)          # scenes.POT_CONTENTS_KG = pan/theta.py THETA mass (the sim's own range)
        # total-mass prior = probe.prior_contents
        assert CS.prior_total(n) == pytest.approx(probe.prior_contents(n))


def test_object_dims_and_support_shape():
    from world_model.v2.core.worlds import objects as OB
    from world_model.v2.backends.scenes import contents as SC
    bo = dict(TK.task("box_stand").world_kw)["box_outer"]                                  # the stand box: the task fixes its outer size
    assert TK.task("box_stand").shape == TK.Rect(bo[0], bo[1]) and TK.task("tray0").shape == TK.Rect(OB.TRAY["lx"], OB.TRAY["ly"])
    assert TK.task("pot").shape.r == pytest.approx(SC.PS.ASSUMED["pan_radius"] + SC.PS.ASSUMED["pan_wall_t"])
    assert TK.task("box_stand").empty_mass == OB.BOX["mass"] and TK.task("box_stand").empty_com == (0.0, 0.0, bo[2] / 2)
    assert CS.empty_props("pot")[0] == pytest.approx(SC.pot_empty_props()[0])


def test_pan_and_goal_constants():
    from world_model.v2.backends.pan import segments as S
    from world_model.v2.backends.pan.handle_grasp import LIFT
    t = TK.task("pan_lift")
    u, r = t.U_dict(), t.R_dict()
    assert (u["obj_tilt_deg"].hi, u["lid_mm"].hi, u["drop_mm"].hi, u["joint_margin_rad"].lo, u["tau_ratio"].hi) == (
        S.U["tilt_deg"], S.U["lid_mm"], S.U["drop_mm"], S.U["joint_tol"], S.U["effort"] + 1e-6)   # _monitor allows effort + 1e-6
    assert (r["obj_tilt_deg"].hi, r["abs(dz_mm)"].hi, r["lid_mm"].hi, r["support_frac"].lo, r["pan_speed"].hi, r["arm_speed"].hi, r["abs(yaw_deg)"].hi) == (
        S.R["tilt_deg"], S.R["dz_mm"], S.R["lid_mm"], S.R["support_frac"], S.R["pan_speed"], S.R["arm_speed"], S.R["yaw_deg"])
    g = dict(t.goal_terms)
    assert g["rise_mm"].lo == pytest.approx(0.8 * LIFT * 1e3)
    for n in ("box_stand", "pot"):                  # AgentChord ac_success (USER 11-09): xy <= 0.05, z <= 0.02, tilts < 45 deg strict
        gt = dict(TK.task(n).goal_terms)
        assert (gt["xy_err"].hi, gt["z_err"].hi, gt["obj_tilt_deg"].hi, gt["obj_tilt_deg"].strict) == (0.05, 0.02, 45.0, True)


def test_coffee_tray_numbers():
    import json
    import pathlib
    import world_model.v2.agentchord_probe as AP
    geom = json.load(open(pathlib.Path(AP.__file__).parent / "coffee_tray" / "geometry.json"))
    t = TK.task("coffee_tray")
    assert (TK._CT_LX, TK._CT_LY, TK._CT_RIM_T) == (geom["tray"]["lx"], geom["tray"]["ly"], geom["tray"]["rim_t"])
    assert t.goal_dxy == tuple(geom["forward"])
    q = dict(t.goal_terms)
    assert q["abs(cap_rel_x)"].hi == pytest.approx(geom["tray"]["lx"] / 2 - geom["tray"]["rim_t"])
    assert q["abs(cap_rel_y)"].hi == pytest.approx(geom["tray"]["ly"] / 2 - geom["tray"]["rim_t"])


def test_open_content_limit_matches_objects():
    from world_model.v2.core.worlds import objects as OB
    from world_model.v2.checks import open_content as OCN
    assert OCN.G == OB.G
    assert OCN.spill_limit(0.08, 0.095, 0.06) == OB.cup_spill_limit(0.08, 0.095, 0.06)
