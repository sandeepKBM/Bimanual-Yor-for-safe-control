"""F2 (11-13): base_stop recovery, execute-and-continue (executor interrupt), continuation route.  SIMULATION ONLY.  Pure tests first; the MuJoCo ones
build the swerve scene (box_behind; 11-21: the nominal tray default hold refuses, claw-vs-mug 5 mm) and run a ~2 s base line."""
import copy
import math

import numpy as np
import pytest

from world_model.v2.backends import contents_specs as CS
from world_model.v2.backends.carry import carry as CR
from world_model.v2.executor import executor as EX
from world_model.v2.backends import base_route as BR
from world_model.v2.core import base_box as BX
from world_model.v2.planners import closed_chain as CCP
from world_model.v2.core.types import BimanualPlan, Segment


def test_continuation_route_pure():
    assert BR.continuation_route((0, 0, 0), (0, 0, 0)) == ()
    r = BR.continuation_route((0.0, 0.0, 0.0), (-0.3, 0.0, math.pi))                      # straight behind: drive backwards, then turn 180
    assert [k for k, _ in r] == ["line", "turn"] and r[0][1] == pytest.approx(-0.3) and abs(r[1][1]) == pytest.approx(180.0)
    end = BR.route_end((0.0, 0.0, 0.0), r)
    assert np.allclose(end[:2], (-0.3, 0.0), atol=1e-9) and abs(math.remainder(end[2] - math.pi, 2 * math.pi)) < 1e-9
    r = BR.continuation_route((1.0, 1.0, 0.3), (0.2, 0.4, -2.0))                          # far: chunks <= 1 m, <= 4 segments
    assert all(abs(v) <= 1.0 + 1e-9 for k, v in r if k == "line")
    end = BR.route_end((1.0, 1.0, 0.3), r)
    assert np.allclose(end[:2], (0.2, 0.4), atol=1e-9) and abs(math.remainder(end[2] + 2.0, 2 * math.pi)) < 1e-9


def test_base_segment_has_a_stored_backup():
    inp = CCP._nominal_inputs("box_behind")
    pl = CCP.ClosedChainPlanner().plan(None, CCP.SkillCall("plan", {"task": "box_behind", "a_plan": 0.5}), inputs=inp)
    assert pl.segments[1].meta["backup_phases"] == [("base_stop", CCP.BASE_STOP_MAX_S), ("hold", 0.5)]


def _ep():
    e = CR.CarryEpisode(CS.build_world("box_behind"), base="swerve", goal_support="counter2")
    e.set_belief(float(e.truth0["contents_mass"]))
    e.run_phases([("hold", 0.4), ("move", (0, 0, 0.05), 1.0), ("hold", 0.5)])
    return e


def _plan(backup=True):
    ref = dict(route=[["line", -0.6]], base_cmd=0.5, box=BX.as_dict(BX.box_of(0.5)))
    meta = dict(phases=[("base_move", ref)], base_ref=ref, accel=dict(source="test"), backup_phases=[("base_stop", 4.0), ("hold", 0.3)] if backup else None,
                end_pose=None)
    return BimanualPlan(segments=[Segment(mode="carry", t0=0.0, t1=3.0, meta=meta)], planner="test", provenance={}, assumptions={})


def _nom(rec):
    return copy.deepcopy(rec["segments"][0]["nominal"]), copy.deepcopy(rec["segments"][0]["family"])


def test_base_stop_lands_at_rest_and_interrupt_leaves_nominal_unchanged():
    e1 = _ep()
    rec_off = EX.run_segments(e1, _plan(), dict(segments=[]))
    assert "interrupt" not in rec_off
    e2 = _ep()
    p0 = e2.sb.pose().copy()
    rec_on = EX.run_segments(e2, _plan(), dict(segments=[]), interrupt=dict(seg=0, t=0.75))
    assert _nom(rec_on) == _nom(rec_off)                                                    # the interrupt runs AFTER the nominal record
    it = rec_on["interrupt"]
    assert it["t_branch"] == pytest.approx(0.75) and it["backup"] == ["base_stop", "hold"] and "resume" not in it
    ln = it["landing"]
    assert ln["recovery_s"] < 4.5 and ln["viol"] is None or ln["viol"]["kind"] != "base_stop_timeout"
    assert e2.base_stop_log[-1]["at_rest"] and e2.base_stop_log[-1]["v_mps"] < CR.CarryEpisode.BASE_STOP_TOL_MPS
    moved = float(np.linalg.norm(np.array(ln["base_pose"][:2]) - p0[:2]))
    assert 0.0 < moved < 0.55                                                               # stopped well short of the 0.6 m route
    assert ln["base_pose"] != rec_off["segments"][0]["nominal"]  # (landing is a dict of its own)
    assert set(ln) >= {"in_R", "R_fail", "base_pose", "obj_truth", "viol_all", "recovery_s"}


def test_interrupt_without_backup_is_recorded_not_run():
    rec = EX.run_segments(_ep(), _plan(backup=False), dict(segments=[]), interrupt=dict(seg="carry", t=0.5))
    assert "error" in rec["interrupt"] and "landing" not in rec["interrupt"]


def test_resume_refused_without_nominal_end_pose():
    rec = EX.run_segments(_ep(), _plan(), dict(segments=[]), interrupt=dict(seg=0, t=0.75, resume=True))
    assert rec["interrupt"]["resume"]["done"] is False and len(rec["segments"]) == 1


def test_resume_uses_the_drivers_actual_segment_index():
    """USER 11-22: the executor's resume reads the driver's ACTUAL interrupted segment (the reference clock can lag the nominal timeline), not the nominal-time lookup."""
    import types
    ref = dict(route=[["line", -0.3], ["line", -0.3]], base_cmd=0.5, box=BX.as_dict(BX.box_of(0.5)))
    p_end = BR.route_end((0.0, 0.0, 0.0), BR.normalize_route(ref["route"]))
    sg = Segment(mode="carry", t0=0.0, t1=3.0, meta=dict(base_ref=ref, end_pose=tuple(float(a) for a in p_end), phases=[("base_move", ref)]))
    p_now = np.array([-0.1, 0.0, 0.0])                                   # landed 0.1 m into segment 0 (the nominal time tr = 0.5 s says segment 0 too)

    def resume(idx):
        ep = types.SimpleNamespace(base_stop_log=[dict(at_rest=True)], sb=types.SimpleNamespace(pose=lambda: p_now),
                                   driver=types.SimpleNamespace(aborted_index=idx), world=None)
        out = dict(resume_req=True)
        EX._after_landing(ep, None, sg, 0, 0.5, dict(), out)
        return out["resume"]
    r_nom, r_act = resume(None), resume(1)                              # None -> the nominal-time lookup (segment 0); 1 -> the driver said segment 1
    assert r_nom["done"] and r_act["done"]
    assert abs(sum(v for k, v in r_nom["route"] if k == "line") - (-0.5)) < 1e-9          # rest of segment 0 (0.2 m) + segment 1 (0.3 m), driving back
    assert r_nom["route"] != r_act["route"] and len(r_act["route"]) >= 1


# 11-21: the carry compile reads the measured `loaded:<task>/<cmd:g>` key of the END card (base_route.carry_tracking_margin); none is measured yet for this task.  SYNTHETIC TEST FIXTURE card
# (stack/tests/synthetic_card.py: margin 0, tagged SYNTHETIC) so this file tests its own logic; it asserts no production card value.  No production fallback.
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    return synthetic_loaded_card_module


from world_model.v2.stack.tests.synthetic_card import default_plan_cmd_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _default_plan_cmd(default_plan_cmd_module):
    """step 5: the default plan carries no base command; stand-in command 0.25 (test data, see stack/tests/synthetic_card.py)."""
    return default_plan_cmd_module
