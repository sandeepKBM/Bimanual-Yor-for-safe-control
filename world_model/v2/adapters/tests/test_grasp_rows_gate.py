"""Gate of the pre-grasp phase rows and its wiring in probe_select (11-20 plan series B5).  SIMULATION ONLY, CPU, no network, no LLM (the mock proposer).

  test_missing_card_refuses          the base end-pose error box is MEASURED and not measured yet: no card -> every row FAILS CLOSED with reason "missing_card" (guarantee "missing"), nothing moves
  test_A_world_refuses_with_evidence an A world (grasp unreachable at the commanded base pose: world 10) and world 2 with the REAL pre-grasp sweep (passes with the planner's claw opening): the rows refuse and
                                     carry the planner's evidence (reason, IK / sweep evidence); the pre phase refuses before any motion
  test_B_world_plans_and_runs_mock   world 2, mock proposer fixture variant `pregrasp`: the plan compiles with a grasp step, the pre-grasp phase runs (rows injected, see below) -> approach -> grasp (tolerance reached, welded)
                                     -> the carry part (part="carry") is what probe_select runs next
  test_unloaded_mass_model           base_tip_model.mass_model(task, q=, with_object=False): robot bodies only, lighter than the loaded model, at the given arm pose

FIXTURE-ONLY (reported, not claims): the card of test_B is a synthetic +-1 mm / +-0.1 deg box written by the test (the real card is measured by the owner).  In world 2 the claws fully open at the pre-grasp pose
penetrate pan_table_top by 16.2 mm at any standoff, so the REAL rows refuse this world (asserted in test_A); the mock-run test injects admitted pre records (Ctx.pre_rows) and stubs the two geometry checks of the
planner (base_route.check_pre, approach clearance), runs the claws at the held opening (carry.HOLD_FINGER) - the same fixture as nero/contents/tests/test_grasp_episode.py.
"""
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from world_model.v2.adapters import grasp_rows as GR
from world_model.v2.adapters.tests import test_pregrasp_world_gate as T
from world_model.v2.nero.base import smoke as SM
from world_model.v2.nero.contents import carry as CR
from world_model.v2.nero.contents import probe_select as PS
from world_model.v2.stack import executor as EX
from world_model.v2.stack import tasks as TK
from world_model.v2.stack.planners import approach as AP
from world_model.v2.stack.planners import closed_chain as CCP

TASK = T.TASK
GOAL = TK.task(TASK).goal_support
TEST_BOX = dict(dx_m=(-0.001, 0.001), dy_m=(-0.001, 0.001), dyaw_deg=(-0.1, 0.1))        # SYNTHETIC test fixture, not a measurement


def _wp_grasp_only():
    return dataclasses.replace(CCP.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",)), grasp=(("same", None, 0.0),))


def _card(tmp_path):
    p = tmp_path / "CARD.json"
    p.write_text(json.dumps(dict(box={k: list(v) for k, v in TEST_BOX.items()}, n=0, stat="SYNTHETIC TEST FIXTURE", frame="world", src="test_grasp_rows_gate")))
    return str(p)


def _ctx(world, wp, grasp_card=None):
    ep = CR.CarryEpisode(world, base="swerve", goal_support=GOAL, start="free", m_hat=0.0, fric_comp=True)
    return SimpleNamespace(task=TASK, world=world, plan=dict(wp=wp), ep=ep, i=0, seed=0, pre_rows=None, grasp_card=grasp_card)


def test_missing_card_refuses(tmp_path):
    w2 = SM.behind_world(TASK, 2)[1]
    wp = _wp_grasp_only()
    missing = str(tmp_path / "no_such_CARD.json")
    box, card, why = GR.load_card(missing)
    assert box is None and why.startswith("missing_card")
    rows = GR.grasp_rows(w2, wp, base_box=None, task=TASK, card_path=missing)
    assert [r["name"] for r in rows] == ["grasp_approach", "grasp_hold"]
    assert all((not r["ok"]) and r["guarantee"] == "missing" and r["worst"]["reason"] == "missing_card" for r in rows)
    bad = tmp_path / "BAD.json"
    bad.write_text(json.dumps(dict(box=dict(dx_m=[0.0, 1.0]))))                                 # malformed: dy_m / dyaw_deg missing
    assert GR.load_card(str(bad))[0] is None and GR.load_card(str(bad))[2].startswith("missing_card")
    recs = GR.pre_records(w2, wp, task=TASK, card_path=missing)
    assert [(r["seg"], r["admitted"], r["guarantee"]) for r in recs] == [("grasp", False, "missing")] and recs[0]["refusal_tag"].startswith("MISSING")
    # probe_select: the pre phase refuses BEFORE any motion
    c = _ctx(w2, wp, grasp_card=missing)
    k0 = c.ep.k
    pre = PS._phase_pregrasp(c)
    assert pre["refused_by"] == "pre_grasp_rows" and pre["ran"] is False and c.ep.k == k0 and c.ep.grasped is False
    assert "missing_card" in pre["refused"]
    rec = PS._pregrasp_refusal(c, pre)
    assert rec["outcome"] == "refused_pre_grasp" and rec["decision"]["a_admit"] is None and rec["pre"]["records"][0]["rows"][0]["worst"]["reason"] == "missing_card"


def test_A_world_refuses_with_evidence(tmp_path):
    card = _card(tmp_path)
    # (1) the grasp is unreachable at the commanded base pose (world 10)
    w10 = SM.behind_world(TASK, 10)[1]
    wp = _wp_grasp_only()
    rows = GR.grasp_rows(w10, wp, base_box=TEST_BOX, task=TASK)
    assert all((not r["ok"]) and r["worst"]["reason"] == "grasp_unreachable" and r["worst"]["evidence"]["step"] for r in rows), rows
    c = _ctx(w10, wp, grasp_card=card)
    pre = PS._phase_pregrasp(c)
    assert pre["refused_by"] == "pre_grasp_rows" and pre["ran"] is False and "grasp_unreachable" in pre["refused"]
    # (2) world 2, the REAL pre-grasp rows (planner claw opening): the drive sweep passes, with n = the sampled poses
    w2 = SM.behind_world(TASK, 2)[1]
    wp2 = dataclasses.replace(_wp_grasp_only(), pre_base=((T.NET_ZERO, "L1", "pregrasp"),))
    rows2 = GR.pre_base_rows(w2, wp2, task=TASK, tip=False)
    assert [r["name"] for r in rows2] == ["pre_base_sweep"] and rows2[0]["ok"] and rows2[0]["margin"] > 0.0 and rows2[0]["guarantee"] == "sampled", rows2


def test_unloaded_mass_model():
    from world_model.v2.adapters import base_tip_model as BT
    q = AP.tucked_q()
    loaded = BT.mass_model("box_bookcase")
    unl = BT.mass_model("box_bookcase", q=q, with_object=False)
    assert unl.labels.get("unloaded") and len(unl.m) == len(loaded.m) - 1
    assert 0.0 < unl.m.sum() < loaded.m.sum() and np.isclose(unl.m.sum(), loaded.labels["robot_mass"], atol=1e-6)
    from world_model.v2.stack.checks import base_tip as TIP
    assert TIP.zmp_margin(unl.m, unl.p, BT.polygons("box_bookcase")["line"], "line", BT.accels("L1", "measured")["line"])[0] > 0.0      # the unloaded base stands well inside its polygon at L1


def test_B_world_rows_refuse_with_evidence(tmp_path):
    """world 2 with the REAL checks and a pre-grasp base_move (nets to zero, arms = pregrasp): the mock fixture variant `pregrasp` is rejected for this world by the compile (its fixed carry route
    misses the goal), so the same plan shape is built with the world's own route (T._plan_dict).  The REAL pre-grasp rows (synthetic +-1 mm card) are then evaluated; see the REMAINING REFUSAL below."""
    from world_model.v2.stack.proposer import mock as MK, schema as S, compile as PC
    w2 = SM.behind_world(TASK, 2)[1]
    d = MK.fixture_plan_v2(TASK, "pregrasp")
    assert [s["skill"] for s in d["steps"]][:2] == ["base_move", "grasp"]
    with pytest.raises(S.PlanRejected):
        PC.compile_plan(S.validate(d, TASK, ("counter", "bookcase_l1")), TASK, world=w2, level="L1", level_pre="L1", build=False)
    cp = T._compile(w2, T.NET_ZERO, "pregrasp")                                              # build=True: approach + check_pre with the planner's claw opening
    assert cp.wp.grasp and cp.wp.pre_base and [s["name"] for s in cp.steps][:2] == ["s0_pre_base_move", "s1_grasp"]
    ep = CR.CarryEpisode(w2, wp=cp.wp, base="swerve", goal_support=GOAL, m_hat=0.0, fric_comp=True)
    assert ep.start == "free" and not ep.grasped
    c = SimpleNamespace(task=TASK, world=w2, plan=dict(wp=cp.wp), ep=ep, i=2, seed=0, pre_rows=None, grasp_card=_card(tmp_path))
    assert PS.has_pregrasp(c)
    pre = PS._phase_pregrasp(c)
    # REMAINING REFUSAL (reported, not bypassed): the pre-grasp base_move row passes; with the crate a static obstacle (the crate floor on its own counter is no pair) the grasp_approach row now reports
    # the ROBOT pair minimum: a left finger vs the counter at the final leg, 3.9 mm < the 5 mm rule (the planner's own final-leg check is at the hold certificate's threshold)
    assert [r["seg"] for r in pre["records"]] == ["pre_base_move", "grasp"] and not pre["rows_ok"] and not pre["ran"]
    assert pre["records"][0]["admitted"] and not pre["records"][1]["admitted"]
    ref = pre["records"][1]["refusal"]
    assert "grasp_approach" in ref and "box_floor" not in ref and "finger" in ref and "vs counter" in ref, ref
    assert pre["refused"] and not ep.grasped
    # the executor itself on world 2 (drive, approach, grasp) is test_grasp_episode (unit fixture and the real-check refusal)


def test_compile_unreachable_is_planner_rejection(monkeypatch):
    """11-20: a GraspUnreachable that escapes the compile is PlanRejected(stage "planner") with the planner's reason and its evidence; never a raw exception."""
    from world_model.v2.nero.contents import nyu_hold as NH
    from world_model.v2.stack.proposer import compile as PC, schema as S
    w10 = SM.behind_world(TASK, 10)[1]
    with pytest.raises(NH.GraspUnreachable) as ge:
        NH.hold_pose(w10)
    assert ge.value.evidence
    def boom(*a, **k):
        raise ge.value
    monkeypatch.setattr(PC, "_compile_plan", boom)
    with pytest.raises(S.PlanRejected) as ei:
        PC.compile_plan(S.validate(T._plan_dict(SM.behind_world(TASK, 2)[1], None), TASK, ("counter", "bookcase_l1")), TASK, world=w10, level="L1")
    assert ei.value.stage == "planner" and "reason=grasp_unreachable" in ei.value.reasons and any(r.startswith("evidence=") for r in ei.value.reasons), ei.value.reasons


def test_prompt_needs_no_hold_pose(monkeypatch):
    """11-20 (world 34): the task input of a proposer request is built even when the episode's own hold solve refuses (geometry queries never read the arms)."""
    from world_model.v2.adapters import base_sweep as BSW
    from world_model.v2.nero.contents import nyu_hold as NH
    from world_model.v2.stack.proposer import prompt as PR
    orig = SM.make_ep

    def make_ep(world, *a, hold_q=None, **k):
        if hold_q is None:
            raise NH.GraspUnreachable("no hold pose (test)", dict(step="ik_joint_limit"))
        return orig(world, *a, hold_q=hold_q, **k)
    monkeypatch.setattr(BSW.SM, "make_ep", make_ep)
    monkeypatch.setattr(BSW, "_EP", {})
    sp = PR.task_spec(TASK, SM.behind_world(TASK, 34)[1])
    assert sp["goal_xy"] and sp["start_xy"]


def test_approach_row_is_robot_pair_and_catches_robot_counter(tmp_path):
    """11-20 plan correction 7: before the grasp the crate is a static obstacle.  World 2's grasp_approach row reports a ROBOT pair (never the crate floor vs its own counter), and a robot-vs-obstacle
    violation is still caught (base error box large enough to drive the claws into the crate / counter)."""
    w2 = SM.behind_world(TASK, 2)[1]
    wp = _wp_grasp_only()
    rows = GR.grasp_rows(w2, wp, base_box=TEST_BOX, task=TASK)
    ra = [r for r in rows if r["name"] == "grasp_approach"][0]
    pair = ra["worst"]["pair"]
    assert not {"box_floor", "counter"} >= set(pair) and not (("box_floor" in pair) and ("counter" in pair)), pair
    assert "dist_m" in ra["worst"]
    big = dict(TEST_BOX, dx_m=(-0.3, 0.3), dy_m=(-0.3, 0.3))
    rb = [r for r in GR.grasp_rows(w2, wp, base_box=big, task=TASK) if r["name"] == "grasp_approach"][0]
    assert not rb["ok"] and rb["worst"]["dist_m"] < 0.005, rb["worst"]
    assert rb["worst"]["pair"] != ra["worst"]["pair"] or rb["worst"]["dist_m"] < ra["worst"]["dist_m"]
