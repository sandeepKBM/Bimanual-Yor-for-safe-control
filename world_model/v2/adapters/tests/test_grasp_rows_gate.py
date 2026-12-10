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

from world_model.v2.backends import grasp_rows as GR
from world_model.v2.adapters.tests import test_pregrasp_world_gate as T
from world_model.v2.envs.table_behind import base_episode as SM
from world_model.v2.envs.table_behind import worlds as SMW
from world_model.v2.backends.carry import carry as CR
from world_model.v2.runs.carry import probe_select as PS
from world_model.v2.executor import executor as EX
from world_model.v2.core import tasks as TK
from world_model.v2.planners import approach as AP
from world_model.v2.planners import closed_chain as CCP

TASK = T.TASK
GOAL = TK.task(TASK).goal_support
TEST_BOX = dict(dx_m=(-0.001, 0.001), dy_m=(-0.001, 0.001), dyaw_deg=(-0.1, 0.1))        # SYNTHETIC test fixture, not a measurement


def _wp_grasp_only():
    return dataclasses.replace(CCP.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",)), grasp=(("same", None, 0.0),))


def _card(tmp_path):
    p = tmp_path / "CARD.json"
    p.write_text(json.dumps(dict(box={k: list(v) for k, v in TEST_BOX.items()}, n=0, stat="SYNTHETIC TEST FIXTURE", frame="world", src="test_grasp_rows_gate")))
    return str(p)


def _unloaded_fixture(tmp_path, arms="pregrasp"):
    """SYNTHETIC test fixture (not a measurement): the unloaded card with the numbers of the loaded card at command 0.25, so the unloaded tip row has an entry."""
    p = tmp_path / "UNLOADED_FIXTURE.json"
    p.write_text(json.dumps(dict(filter="SYNTHETIC TEST FIXTURE", arms={arms: dict(commands=[0.25], per_cmd={"0.25": dict(n=1, n_stops=0, a_lin=0.8472, alpha=1.7736)})})))
    return str(p)


# the box of key pregrasp/0.25 of the MEASURED end-pose error card (n=676 drives, bimanual_data/results/base_end_error_2026-12-03/CARD_end_error.json), COPIED here so a re-measure does not move this test.
# test_B reads it as the rows' card (grasp_card) and, for the planner-level refusal, as GR.CARD: with the +-1 mm TEST_BOX world 2 is fully admitted (a plumbing fact, not a refusal), with the measured box it refuses.
MEASURED_PRE_BOX = dict(dx_m=[-0.016562442345301465, 0.016562442345301465], dy_m=[-0.014407357207419036, 0.014407357207419036], dyaw_deg=[-1.6092259082824683, 1.6092259082824683])


def _measured_pre_box_card(tmp_path):
    from world_model.v2.stack.tests.synthetic_card import FULL
    p = tmp_path / "MEASURED_PRE_BOX_CARD.json"
    p.write_text(json.dumps(dict(per={"pregrasp/0.25": dict(valid=True, covered=dict(FULL), U_kinds=[], n=676, box=MEASURED_PRE_BOX)}, box=MEASURED_PRE_BOX, n=676, stat="COPY of the MEASURED pregrasp/0.25 box", frame="world", src="test_grasp_rows_gate")))
    return str(p)


def _ctx(world, wp, grasp_card=None):
    ep = CR.CarryEpisode(world, base="swerve", goal_support=GOAL, start="free", m_hat=0.0, fric_comp=True)
    return SimpleNamespace(task=TASK, world=world, plan=dict(wp=wp), ep=ep, i=0, seed=0, pre_rows=None, grasp_card=grasp_card)


def test_missing_card_refuses(tmp_path):
    """USER 11-21: the end-pose card applies only after a drive, so a missing card refuses a plan WITH a pre-grasp base move; a no-move plan never reads it
    (test_grasp_rows_nomove.py)."""
    w2 = SMW.behind_world(TASK, 2)[1]
    wp = dataclasses.replace(_wp_grasp_only(), pre_base=(((("line", 0.05),), 0.25, "tucked"),))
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
    g = [r for r in recs if r["seg"] == "grasp"]
    assert [r["seg"] for r in recs] == ["pre_base_move", "grasp"] and (g[0]["admitted"], g[0]["guarantee"]) == (False, "missing") and g[0]["refusal_tag"].startswith("MISSING")
    # probe_select: the pre phase refuses BEFORE any motion
    c = _ctx(w2, wp, grasp_card=missing)
    k0 = c.ep.k
    pre = PS._phase_pregrasp(c)
    assert pre["refused_by"] == "pre_grasp_rows" and pre["ran"] is False and c.ep.k == k0 and c.ep.grasped is False
    assert "missing_card" in pre["refused"]
    rec = PS._pregrasp_refusal(c, pre)
    assert rec["outcome"] == "refused_pre_grasp" and rec["decision"]["a_admit"] is None and [r for r in rec["pre"]["records"] if r["seg"] == "grasp"][0]["rows"][0]["worst"]["reason"] == "missing_card"


def _per_card(tmp_path, **over):
    e = dict(box=dict(dx_m=[-0.002, 0.002], dy_m=[-0.003, 0.003], dyaw_deg=[-0.2, 0.2]), valid=True, U_kinds=[], n=10, covered=dict(n_segments_max=2, line_m_max=0.3, turn_deg_max=20.0))
    e.update(over)
    p = tmp_path / "PER.json"
    p.write_text(json.dumps({"box": {"dx_m": [-0.01, 0.01], "dy_m": [-0.01, 0.01], "dyaw_deg": [-1.0, 1.0]}, "per": {"tucked/0.25": e}}))
    return str(p)


def test_load_card_per_key(tmp_path):
    """E1 (11-20): the box is per arms / command and covers a route family; absent / invalid / uncovered keys fail closed; a card without `per` keeps the top-level box"""
    route = (("line", 0.2), ("turn", 10.0))
    box, _, why = GR.load_card(_per_card(tmp_path), "tucked", 0.25, route)
    assert why == "" and box["dx_m"] == (-0.002, 0.002) and box["dyaw_deg"] == (-0.2, 0.2)
    assert GR.load_card(_per_card(tmp_path), "tucked", 0.5, route)[2].startswith("missing_card: no box measured for tucked/0.5")
    assert GR.load_card(_per_card(tmp_path), "pregrasp", 0.25, route)[0] is None
    b2, _, w2 = GR.load_card(_per_card(tmp_path, valid=False, U_kinds=["wheel_liftoff"]), "tucked", 0.25, route)
    assert b2 is None and "invalid" in w2 and "wheel_liftoff" in w2
    for r, frag in (((("line", 0.4),), "line"), ((("turn", -25.0),), "turn"), ((("line", 0.1),) * 2 + (("line", 0.4),), "line")):
        b3, _, w3 = GR.load_card(_per_card(tmp_path), "tucked", 0.25, r)
        assert b3 is None and "outside the measured family" in w3 and frag in w3
    b4, _, w4 = GR.load_card(_per_card(tmp_path), "tucked", 0.25, (("line", 0.1),) * 3)                # more segments than measured: relaxed (ASSUMED, USER 11-24), ranges still bind
    assert b4 is not None and w4 == ""
    assert GR.load_card(_per_card(tmp_path), None)[0]["dx_m"] == (-0.01, 0.01)                       # no pre-grasp move: the top-level box
    assert GR.load_card(_card(tmp_path), "tucked", 0.25, route)[0] == {k: tuple(v) for k, v in TEST_BOX.items()}      # a fixture card without `per`
    bad = _per_card(tmp_path, box=dict(dx_m=[0.0, 1.0]))
    assert GR.load_card(bad, "tucked", 0.25, route)[0] is None


def test_unloaded_tip_row_reads_the_unloaded_card_or_is_missing(tmp_path):
    """E1 (11-20): no unloaded card entry -> the unloaded tip row is MISSING (fail closed, no G0b substitute); with an entry it reads it and tags it MEASURED"""
    import dataclasses as dc
    from world_model.v2.backends import base_tip_model as BT
    w2 = SMW.behind_world(TASK, 2)[1]
    q = AP.tucked_q()
    nope = str(tmp_path / "nope.json")
    r = GR._tip_unloaded(TASK, q, 0.25, "tucked", nope)
    assert r.guarantee == "missing" and not r.ok and "unloaded base card" in r.why
    recs = GR.pre_base_rows(w2, dc.replace(_wp_grasp_only(), pre_base=(((("line", 0.05),), 0.25, "tucked"),)), task=TASK, unloaded_card_path=nope)
    assert [x["name"] for x in recs if x["name"] == "pre_base_tip_unloaded"] == ["pre_base_tip_unloaded"] and [x for x in recs if x["name"] == "pre_base_tip_unloaded"][0]["guarantee"] == "missing"
    c = tmp_path / "U.json"
    c.write_text(json.dumps(dict(filter="f", arms=dict(tucked=dict(commands=[0.25], per_cmd={"0.25": dict(n=3, n_stops=0, a_lin=0.3, alpha=0.5)})))))
    r2 = GR._tip_unloaded(TASK, q, 0.25, "tucked", str(c))
    assert r2.guarantee == "sampled" and r2.assumptions["unloaded_accel"] == GR.UNLOADED_TAG and r2.assumptions["accel"]["line"]["source"] == "measured"


def test_A_world_refuses_with_evidence(tmp_path):
    card = _card(tmp_path)
    # (1) the grasp is unreachable at the commanded base pose (world 10)
    w10 = SMW.behind_world(TASK, 10)[1]
    wp = _wp_grasp_only()
    rows = GR.grasp_rows(w10, wp, base_box=TEST_BOX, task=TASK)
    assert all((not r["ok"]) and r["worst"]["reason"] == "grasp_unreachable" and r["worst"]["evidence"]["step"] for r in rows), rows
    c = _ctx(w10, wp, grasp_card=card)
    pre = PS._phase_pregrasp(c)
    assert pre["refused_by"] == "pre_grasp_rows" and pre["ran"] is False and "grasp_unreachable" in pre["refused"]
    # (2) world 2, the REAL pre-grasp rows (planner claw opening): the drive sweep passes, with n = the sampled poses
    w2 = SMW.behind_world(TASK, 2)[1]
    wp2 = dataclasses.replace(_wp_grasp_only(), pre_base=((T.NET_ZERO, 0.25, "pregrasp"),))
    rows2 = GR.pre_base_rows(w2, wp2, task=TASK, tip=False)
    assert [r["name"] for r in rows2] == ["pre_base_sweep"] and rows2[0]["ok"] and rows2[0]["margin"] > 0.0 and rows2[0]["guarantee"] == "sampled", rows2


def test_unloaded_mass_model():
    from world_model.v2.backends import base_tip_model as BT
    q = AP.tucked_q()
    loaded = BT.mass_model("box_bookcase")
    unl = BT.mass_model("box_bookcase", q=q, with_object=False)
    assert unl.labels.get("unloaded") and len(unl.m) == len(loaded.m) - 1
    assert 0.0 < unl.m.sum() < loaded.m.sum() and np.isclose(unl.m.sum(), loaded.labels["robot_mass"], atol=1e-6)
    from world_model.v2.checks import base_tip as TIP
    assert TIP.zmp_margin(unl.m, unl.p, BT.polygons("box_bookcase")["line"], "line", BT.accels(0.25, "measured")["line"])[0] > 0.0      # the unloaded base stands well inside its polygon at command 0.25


def test_B_world_rows_refuse_with_evidence(tmp_path, monkeypatch):
    """world 2 with the REAL checks and a pre-grasp base_move (nets to zero, arms = pregrasp): the mock fixture variant `pregrasp` is rejected for this world by the compile (its fixed carry route
    misses the goal), so the same plan shape is built with the world's own route (T._plan_dict).  The REAL pre-grasp rows (synthetic +-1 mm card) are then evaluated; see the REMAINING REFUSAL below."""
    from world_model.v2.proposer import schema as S
    from world_model.v2.proposer import mock as MK
    from world_model.v2.proposer import compile as PC
    mcard = _measured_pre_box_card(tmp_path)
    w2 = SMW.behind_world(TASK, 2)[1]
    d = MK.fixture_plan_v3(TASK, "pregrasp")
    assert [s["skill"] for s in d["steps"]][:2] == ["base_move", "grasp"]
    with pytest.raises(S.PlanRejected):
        PC.compile_plan(S.validate(d, TASK, ("counter", "bookcase_l1")), TASK, world=w2, cmd=0.25, cmd_pre=0.25, build=False)
    cp = T._compile(w2, T.NET_ZERO, "pregrasp")                                              # build=True: approach + check_pre with the planner's claw opening
    assert cp.wp.grasp and cp.wp.pre_base and [s["name"] for s in cp.steps][:2] == ["s0_pre_base_move", "s1_grasp"]
    with monkeypatch.context() as mp:                                                        # the planner reading the measured box too (GR.CARD): its own approach check (8 corners) refuses world 2
        mp.setattr(GR, "CARD", mcard)
        mp.setattr(CCP, "_GEO", {})                                                           # closed_chain._GEO is keyed without the card box: a fresh memo, else the +-1 mm compile above is returned
        with pytest.raises(S.PlanRejected) as ei:
            T._compile(w2, T.NET_ZERO, "pregrasp")
    assert ei.value.stage == "planner" and "reason=approach_clearance" in ei.value.reasons and "pan_table_top" in ei.value.reasons[0], ei.value.reasons
    ep = CR.CarryEpisode(w2, wp=cp.wp, base="swerve", goal_support=GOAL, m_hat=0.0, fric_comp=True)
    assert ep.start == "free" and not ep.grasped
    c = SimpleNamespace(task=TASK, world=w2, plan=dict(wp=cp.wp), ep=ep, i=2, seed=0, pre_rows=None, grasp_card=mcard, unloaded_card=_unloaded_fixture(tmp_path))
    assert PS.has_pregrasp(c)
    pre = PS._phase_pregrasp(c)
    # REMAINING REFUSAL (reported, not bypassed): the pre-grasp base_move row passes; with the crate a static obstacle (the crate floor on its own counter is no pair) the grasp_approach row reports
    # the ROBOT pair minimum: a left finger vs the counter at the final leg, < the 5 mm rule.  12-09: with the MEASURED pregrasp/0.25 box (copied above) as the rows' box it is left_arm_finger2_col4 vs counter
    # at -5.2 mm (row margin -10.2 mm, worst corner dx -16.6 mm, dy -14.4 mm, dyaw -1.6 deg; the old +-1 mm run read 3.9 mm).  With the +-1 mm TEST_BOX world 2 is fully admitted.
    assert [r["seg"] for r in pre["records"]] == ["pre_base_move", "grasp"] and not pre["rows_ok"] and not pre["ran"]
    assert pre["records"][0]["admitted"] and not pre["records"][1]["admitted"]
    ref = pre["records"][1]["refusal"]
    assert "grasp_approach" in ref and "box_floor" not in ref and "finger" in ref and "vs counter" in ref, ref
    row = pre["records"][1]["rows"][0]
    assert row["name"] == "grasp_approach" and not row["ok"] and row["margin"] < 0.0 and row["worst"]["pair"][1] == "counter" and row["worst"]["dist_m"] < row["worst"]["threshold_m"], row
    assert pre["refused"] and not ep.grasped
    # the executor itself on world 2 (drive, approach, grasp) is test_grasp_episode (unit fixture and the real-check refusal)


def test_compile_unreachable_is_planner_rejection(monkeypatch):
    """11-20: a GraspUnreachable that escapes the compile is PlanRejected(stage "planner") with the planner's reason and its evidence; never a raw exception."""
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.proposer import schema as S
    from world_model.v2.proposer import compile as PC
    w10 = SMW.behind_world(TASK, 10)[1]
    with pytest.raises(NH.GraspUnreachable) as ge:
        NH.hold_pose(w10)
    assert ge.value.evidence
    def boom(*a, **k):
        raise ge.value
    monkeypatch.setattr(PC, "_compile_plan", boom)
    with pytest.raises(S.PlanRejected) as ei:
        PC.compile_plan(S.validate(T._plan_dict(SMW.behind_world(TASK, 2)[1], None), TASK, ("counter", "bookcase_l1")), TASK, world=w10, cmd=0.25)
    assert ei.value.stage == "planner" and "reason=grasp_unreachable" in ei.value.reasons and any(r.startswith("evidence=") for r in ei.value.reasons), ei.value.reasons


def test_prompt_needs_no_hold_pose(monkeypatch):
    """11-20 (world 34): the task input of a proposer request is built even when the episode's own hold solve refuses (geometry queries never read the arms)."""
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.proposer import prompt as PR
    orig = SM.make_ep

    def make_ep(world, *a, hold_q=None, **k):
        if hold_q is None:
            raise NH.GraspUnreachable("no hold pose (test)", dict(step="ik_joint_limit"))
        return orig(world, *a, hold_q=hold_q, **k)
    monkeypatch.setattr(BSW.SM, "make_ep", make_ep)
    monkeypatch.setattr(BSW, "_EP", {})
    sp = PR.task_spec(TASK, SMW.behind_world(TASK, 34)[1])
    assert sp["goal_xy"] and sp["start_xy"]


def test_approach_row_is_robot_pair_and_catches_robot_counter(tmp_path):
    """11-20 plan correction 7: before the grasp the crate is a static obstacle.  World 2's grasp_approach row reports a ROBOT pair (never the crate floor vs its own counter), and a robot-vs-obstacle
    violation is still caught (base error box large enough to drive the claws into the crate / counter)."""
    w2 = SMW.behind_world(TASK, 2)[1]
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


# 11-21: the carry compile reads the measured `loaded:<task>/<cmd:g>` key of the END card (base_route.carry_tracking_margin); none is valid yet (production refuses missing_card).  SYNTHETIC TEST FIXTURE card
# (stack/tests/synthetic_card.py: margin 0, tagged SYNTHETIC) so this file tests its own logic; it asserts no production card value.  No production fallback.
import pytest  # noqa: E402
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    return synthetic_loaded_card_module


# 11-21: the MEASURED arm-track card makes world 2's approach refuse (pinned in test_arm_track_margin.py); these tests are plumbing on world 2, so they run on a SYNTHETIC TEST FIXTURE arm-track card (margin 0).
from world_model.v2.stack.tests.synthetic_card import synthetic_arm_track_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_arm_track_card(synthetic_arm_track_card_module):
    return synthetic_arm_track_card_module


# 12-09: approach.base_end_error_corners reads GR.CARD (grasp_rows.load_card(None, ...)) for any plan with a pre-grasp base_move, so without this the planner would read the PRODUCTION end-error card
# (pregrasp/0.25 box about +-17 mm / +-14 mm / +-1.6 deg) while TEST_BOX (+-1 mm) reached only grasp_rows(base_box=...).  The planner's card is the SYNTHETIC TEST FIXTURE card (its pre-grasp keys carry the
# same +-1 mm / +-0.1 deg box as TEST_BOX); a test that needs another box passes its own card path (test_B: _measured_pre_box_card).
@pytest.fixture(scope="module", autouse=True)
def _grasp_rows_planner_card(synthetic_loaded_card_module):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(GR, "CARD", synthetic_loaded_card_module)
        yield synthetic_loaded_card_module
