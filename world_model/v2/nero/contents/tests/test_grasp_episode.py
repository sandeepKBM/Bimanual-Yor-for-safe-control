"""Gate of the grasp as an executed step (11-20 plan series B4).  SIMULATION ONLY, CPU, no network.

  test_free_start_no_U               a free start: arms at the travel pose, welds off, payload model off, the load-state U rows not armed until set_hold
  test_default_start_is_held         the default start is unchanged (held, welded, payload model on)
  test_snapshot_restore_pre_grasp    snapshot() / restore() carry `grasped` / `world_plan` / q0
  test_grasp_tolerance_miss_refuses  a servo that misses the tolerance stops safe: no weld, rec["grasp"]["refused"]

test_grasp_tolerance_miss_refuses is a unit test of the executor with a fabricated segment.
"""
import numpy as np
import pytest

from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.backends.carry import carry as CR
from world_model.v2.executor import executor as EX
from world_model.v2.core import tasks as TK
from world_model.v2.robots.nero_arm import travel_pose as AP

TASK = "box_stand"
GOAL = TK.task(TASK).goal_support


@pytest.fixture(scope="module")
def w2():
    return SM.behind_world(TASK, 2)[1]


def _free(w, **kw):
    return CR.CarryEpisode(w, base="swerve", goal_support=GOAL, start="free", m_hat=0.0, fric_comp=True, **kw)


def test_free_start_no_U(w2):
    import mujoco
    ep = _free(w2)
    assert ep.start == "free" and ep.grasped is False and ep.ctl.on is False
    assert not any(ep.d.eq_active[ep.weld_id[s]] for s in ("left", "right"))
    for s in ("left", "right"):
        assert np.allclose(ep.q0[s], AP.TUCKED_Q[s])
        assert np.allclose(ep.d.qpos[ep.addr[s]], AP.TUCKED_Q[s], atol=1e-6)
    assert abs(ep.claw_frac() - 1.0) < 1e-9
    assert ep._ow_support, "the start support is latched (the object rests on counter 1)"
    ep.run_phases([("hold", 0.2)])
    assert ep.track["viol"] is None
    # the load-state rows are not armed before the grasp: a tilted object raises no obj_tilt U ...
    a = ep.m.jnt_qposadr[ep.m.body_jntadr[ep.obj]]
    q = ep.d.qpos[a + 3:a + 7].copy()
    th = np.radians(20.0)
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.array([np.cos(th / 2), np.sin(th / 2), 0.0, 0.0]), q)
    sn = ep.snapshot()
    ep.d.qpos[a + 2] += 0.08                      # lifted clear of the table (no contact flag), tilted 20 deg
    ep.d.qpos[a + 3:a + 7] = out
    mujoco.mj_forward(ep.m, ep.d)
    ep._check(ep.k * CR.DT, 0.0)
    assert ep.track["viol"] is None
    # ... and are armed after set_hold
    ep.restore(sn)
    ep.set_hold(AP.tucked_q())
    ep.d.qpos[a + 2] += 0.08
    ep.d.qpos[a + 3:a + 7] = out
    mujoco.mj_forward(ep.m, ep.d)
    ep._check(ep.k * CR.DT, 0.0)
    assert ep.track["viol_all"].get("obj_tilt"), ep.track["viol_all"]


def test_default_start_is_held():
    import inspect
    sig = inspect.signature(CR.CarryEpisode.__init__)
    assert sig.parameters["start"].default is None            # None = "free" iff the plan has a grasp step, else "held" (byte-identical for every plan without one)
    ep = CR.CarryEpisode(CR.SC.BoxWorld(), m_hat=0.0)
    assert ep.start == "held" and ep.grasped is True and ep.ctl.on is True
    assert all(ep.d.eq_active[ep.weld_id[s]] for s in ("left", "right"))


def test_snapshot_restore_pre_grasp(w2):
    ep = _free(w2)
    sn = ep.snapshot()
    assert sn["grasped"] is False and sn["world_plan"] is None
    ep.set_hold(AP.tucked_q())
    assert ep.grasped and ep.world_plan is not None and ep.ctl.on and all(ep.d.eq_active[ep.weld_id[s]] for s in ("left", "right"))
    sn2 = ep.snapshot()
    ep.restore(sn)
    assert ep.grasped is False and ep.world_plan is None and ep.ctl.on is False
    assert not any(ep.d.eq_active[ep.weld_id[s]] for s in ("left", "right"))
    ep.restore(sn2)
    assert ep.grasped is True and ep.world_plan is not None and ep.ctl.on is True


def test_grasp_tolerance_miss_refuses(w2):
    from types import SimpleNamespace
    ep = _free(w2)
    q_off = {s: np.asarray(AP.TUCKED_Q[s], float) + 0.05 for s in ("left", "right")}          # a "hold" 0.05 rad away from where the arms stand
    sg = SimpleNamespace(meta=dict(phases=[("hold", 0.05), ("claw", 0.0, 1.0), ("weld", True), ("hold", 0.3)], q_hold=q_off))
    rec = dict(segments=[])
    ok = EX._run_grasp(ep, sg, rec)
    assert ok is False and "refused" in rec["grasp"] and rec["refused"].startswith("refuse (grasp)")
    assert rec["grasp"]["tcp_err_mm"] > EX.GRASP_TOL_MM
    assert ep.grasped is False and not any(ep.d.eq_active[ep.weld_id[s]] for s in ("left", "right"))      # stopped safe: nothing welded
    assert abs(ep.claw_frac() - 1.0) < 1e-9                                                                 # the claws never closed


# 11-21: the carry compile reads the measured `loaded:<task>/<cmd:g>` key of the END card (base_route.carry_tracking_margin); none is measured yet for this task.  SYNTHETIC TEST FIXTURE card
# (stack/tests/synthetic_card.py: margin 0, tagged SYNTHETIC) so this file tests its own logic; it asserts no production card value.  No production fallback.
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    return synthetic_loaded_card_module


# 11-21: the MEASURED arm-track card makes world 2's approach refuse (pinned in test_arm_track_margin.py); this file is plumbing, so it runs on a SYNTHETIC TEST FIXTURE arm-track card (margin 0), asserting no production card value.
from world_model.v2.stack.tests.synthetic_card import synthetic_arm_track_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_arm_track_card(synthetic_arm_track_card_module):
    return synthetic_arm_track_card_module
