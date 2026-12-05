"""The grown scene of the set backend starts without the robot being thrown (USER 11-23 "Fix scene + guard", "Pin robot in settle").

  test_cap_top               the start support's top is capped at the carried object's highest underside; its bottom and xy are unchanged; an empty height refuses
  test_pinned_settle_holds   a scene box pushed into the arms: the plain settle moves the robot (> 1 mm), the pinned settle keeps every robot joint at its start value
"""
import numpy as np
import pytest
import mujoco

from world_model.v2.backends import geom_world as GW


def test_cap_top():
    hb = dict(centre=(0.3, -0.2, 0.80), half=(0.3, 0.2, 0.06), yaw=0.0)
    out = GW._cap_top(hb, 0.83, "counter")
    assert out["centre"][2] - out["half"][2] == pytest.approx(0.74)          # bottom unchanged
    assert out["centre"][2] + out["half"][2] == pytest.approx(0.83)          # top capped
    assert out["centre"][:2] == hb["centre"][:2] and out["half"][:2] == hb["half"][:2]
    same = GW._cap_top(hb, 0.90, "counter")                                  # cap above the hull top: unchanged
    assert same["centre"][2] == pytest.approx(0.80) and same["half"][2] == pytest.approx(0.06)
    with pytest.raises(GW.GrownSceneInconsistent):
        GW._cap_top(hb, 0.70, "counter")


def _robot_qpos_idx(m):
    root = m.body_rootid[m.body("base").id]
    idx = []
    for j in range(m.njnt):
        if m.body_rootid[m.jnt_bodyid[j]] == root:
            a = m.jnt_qposadr[j]
            idx += list(range(a, a + GW._QW[int(m.jnt_type[j])]))
    return np.array(idx, int)


def _overlapping_model():
    """the true world 1 scene with the counter pushed 0.15 m toward the robot (into the arm links at their zero pose), as the grown counter of Run 3b world 1 was."""
    import importlib
    from world_model.v2.backends.scenes import base_scene as BS
    W = importlib.import_module("world_model.v2.envs.table_behind.worlds")
    w = W.behind_world("box_bookcase", 1)[1]
    spec = BS.build_spec(w)
    g = next(g for g in spec.worldbody.geoms if g.name == "counter")
    g.pos = [g.pos[0] - 0.15, g.pos[1], g.pos[2]]
    g.size = [g.size[0] + 0.0, g.size[1], g.size[2]]
    return spec.compile()


def test_pinned_settle_holds():
    from world_model.v2.backends.scenes import contents as SC
    m = _overlapping_model()
    qi = _robot_qpos_idx(m)
    d1 = mujoco.MjData(m)
    q0 = d1.qpos[qi].copy()
    SC.settle(m, d1, 0.5)
    moved = float(np.max(np.abs(d1.qpos[qi] - q0)))
    d2 = mujoco.MjData(m)
    GW._pinned_settle(m, d2, 0.5)
    held = float(np.max(np.abs(d2.qpos[qi] - q0)))
    print(f"\nplain settle: robot qpos max change {moved:.4f}; pinned: {held:.2e}")
    assert moved > 1e-3                      # the overlap does throw the robot (the case the pin is for)
    assert held == 0.0
