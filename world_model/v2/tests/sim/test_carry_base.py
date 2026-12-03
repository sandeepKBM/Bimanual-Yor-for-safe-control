"""CarryEpisode(base="swerve", goal_support="counter2"): constructor rules, snapshot/restore of the base, base_move + world-frame arm moves after a turn
(box_behind, route R1 at L1; ~1 min; 11-21: was tray6 light - the nominal tray default hold refuses, claw-vs-mug 5 mm, see stack/tests/test_tray_default_refuses.py).  The fixed-base default stays bit-identical (tests/test_carry.py + the A/B run in the build report)."""
import numpy as np
import pytest

from world_model.v2.backends import contents_specs as CS
from world_model.v2.backends.carry import carry as CR
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.core import base_box as BX
from world_model.v2.core import tasks as TK


def test_default_has_no_base():
    ep = CR.CarryEpisode(SC.TrayWorld(n_cups=2))
    assert ep.base == "" and ep.sb is None and ep.driver is None and ep.step_hooks == [] and ep.goal_support == ""
    with pytest.raises(ValueError):
        ep.base_move(dict(route=[["line", -0.1]], box=BX.as_dict(BX.box_of(0.25))))


def test_constructor_rules():
    with pytest.raises(ValueError):
        CR.CarryEpisode(SC.TrayWorld(n_cups=2), goal_support="counter2")      # needs the swerve scene
    with pytest.raises(ValueError):
        CR.CarryEpisode(SC.TrayWorld(n_cups=2), base="mecanum")


@pytest.fixture(scope="module")
def ep():
    w = CS.build_world("box_behind")
    e = CR.CarryEpisode(w, base="swerve", goal_support="counter2")
    e.set_belief(float(e.truth0["contents_mass"]))
    e.run_phases([("hold", 0.4), ("move", (0, 0, 0.05), 1.0), ("hold", 0.5)])
    return e


def test_snapshot_restore_covers_the_base(ep):
    snaps = []
    ep.run_phases([("base_move", dict(route=[["line", -0.1]], box=BX.as_dict(BX.box_of(0.5))))], branch=lambda e, t: snaps.append((t, e.snapshot())) if len(snaps) < 3 else None)
    assert len(snaps) >= 2
    t, sn = snaps[1]
    assert sn["base"]["active"] and sn["base"]["sb"]["yaw_nom"] is not None
    k0, pose_end = ep.k, ep.sb.pose().copy()
    ep.restore(sn)
    assert ep.k == sn["k"] < k0 and ep.driver.active and np.allclose(ep.sb._v, sn["base"]["sb"]["v"]) and np.array_equal(ep.sb._wi, sn["base"]["sb"]["wi"])
    ep.run_phases([("hold", 4.0)])                                          # the route clock continues from the snapshot (still active until its queue ends)
    assert np.linalg.norm(ep.sb.pose()[:2] - pose_end[:2]) < 5e-3             # same end (the nominal route end), not a stalled or doubled route
    ep.driver.active = False
    ep.run_phases([("move", (0, 0, 0), 0.7)])


def test_base_move_then_world_frame_place(ep):
    """lift 0.05 (done) -> R1 at L1 -> down 0.05 -> release (retreat outward in the ROBOT frame): the object lands on counter2 at the goal, no U."""
    ep.driver.active = False
    w = ep.world
    r = ep.base_move(dict(route=[["line", -0.4], ["turn", 180.0], ["line", 0.5]], box=BX.as_dict(BX.box_of(0.25))))      # the previous test already moved 0.1 m back: total back 0.5, advance 0.5 = R1
    assert r["err_mm"] < 20.0 and abs(r["err_deg"]) < 2.0
    assert r["err_m"] == r["err_mm"] and r["seg_acc_peak"] and all(a["a_peak_mps2"] > 0 for a in r["seg_acc_peak"])      # 11-13 recording keys (err_mm holds metres)
    ep.mark_contents("x")
    assert "x" in ep.contents_poses                           # box world: the loose contents block is recorded
    assert ep.track["viol"] is None
    ep.run_phases([("move", (0, 0, -0.05), 1.0), ("hold", 0.7), ("weld", False), ("retreat", CR.RETREAT, 0.8), ("hold", 1.0)])
    goal = np.array(w.obj_xy) + np.array(TK.task("box_behind").goal_dxy)     # recomputed from the TaskDef (was the tray number [-1.76, 0.0209])
    assert ep.track["viol"] is None, ep.track["viol"]
    assert np.linalg.norm(ep.d.xpos[ep.obj][:2] - goal) < 0.02
    assert abs(ep.d.xpos[ep.obj][2] - ep.z0) < 0.005
    ok, why = ep.in_R()
    assert ok, why
