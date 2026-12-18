"""the actor-critic loop review fixes of 2026-12-15 (items B, C1-C15, R1-R6).  No physics beyond one model compile, no network, no model call.

  B   time caps: nyu_hold deadline, a failing member ends a what-if, WHAT_IF_CAP_S -> `unknown (time cap)`, REACH_CAP_S -> unknown cells, one HPP budget for the replays of an attempt
  C   loop bugs: critic stop codes, render_failed, no_record rerun, violations without `carry`, request budget 0 skips the critic, number rules, do_not_retry rules, recovery_part_errors on edits,
      reach-map star per attempt, what-if base pose, record_improved by part, actor query skills
  R   runner: probe violations, infrastructure failures and reruns, per-request tokens / cost / versions, block order, tree hash, summary counts
PYTHONPATH=. python -m pytest -q world_model/v2/tests/fast/test_loop_fixes_1215.py"""
import copy
import json
import math
import random
import subprocess
import time
import types

import pytest

from world_model.v2.backends import model_query as MQ
from world_model.v2.backends import reach_map as RM
from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.core import config as CFG
from world_model.v2.proposer import critic as CR
from world_model.v2.proposer import critic_schema as CS
from world_model.v2.proposer import geo_schema as GSC
from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import prompt as PR
from world_model.v2.proposer import propose as PP
from world_model.v2.proposer import schema as S
from world_model.v2.runs import actor_critic_ab as AB
from world_model.v2.runs.carry import geom_loop as GL
from world_model.v2.tests.fast import test_actor_critic_ab as TAB
from world_model.v2.tests.fast import test_ac_integration as TI
from world_model.v2.tests.fast import test_critic_loop as TL
from world_model.v2.tests.fast import test_critic_schema as TCS


# ====================================================================================================================================================================================
# B: time caps
def _ok_report(side_margin=0.5):
    mb = {"left": [side_margin] * 7, "right": [side_margin] * 7}
    return dict(ok=True, q={"left": [0.0] * 7, "right": [0.0] * 7}, margin_by_joint=mb, clear_min_m=0.01, pair=dict(category="world", geoms=["a", "b"], at="hold"), evidence=None, tilt_deg=dict(left=0.0, right=0.0))


def _bad_report():
    return dict(ok=False, q=None, margin_by_joint=None, clear_min_m=0.001, pair=["a", "b"],
                evidence=dict(step="clearance_hold", clear_best_m=0.001, clear_min_required_m=0.005, category="world", pair=["a", "b"]))


class _SetBackend:
    kind = "set"

    def __init__(self, n=3):
        self.n = n

    def members(self, world):
        return list(range(self.n))

    def start_pose(self, world):
        return (0.0, 0.0, 0.0)

    def object_box(self, world):
        return dict(xy=(1.0, 0.0))


def test_a_what_if_stops_at_the_first_member_without_a_hold(monkeypatch):
    calls = []

    def fake(w, grasp=None, base_pose=None, deadline=None):
        calls.append(w)
        return _bad_report() if w == 1 else _ok_report()
    monkeypatch.setattr(NH, "hold_report", fake)
    r = MQ.answer(dict(query="base_shift", dx=0.1), "box_stand", _SetBackend(4), None, geometry_mode=True)
    assert calls == [0, 1]                                                       # members 2 and 3 are not solved: the answer is a conjunction
    assert r["status"] == "ok" and r["verdict"] is False and r["guarantee"] == "refuted"
    assert r["evidence"]["n_members"] == 4 and r["evidence"]["n_ok"] == 1


def test_a_what_if_over_the_time_cap_is_unknown_with_guarantee_none(monkeypatch):
    def slow(w, grasp=None, base_pose=None, deadline=None):
        time.sleep(0.05)
        if deadline is not None and time.monotonic() > deadline:
            raise NH.HoldTimeout("late")
        return _ok_report()
    monkeypatch.setattr(NH, "hold_report", slow)
    monkeypatch.setattr(MQ, "WHAT_IF_CAP_S", 0.02)
    for q in (dict(query="base_shift", dx=0.1), dict(query="roll_flip"), dict(query="lead_arm", arm="left"), dict(query="approach_from", dir="back")):
        r = MQ.answer(q, "box_stand", _SetBackend(2), None, geometry_mode=True)
        assert r["status"] == "unknown" and r["verdict"] is None and r["guarantee"] == "none" and "unknown (time cap)" in r["why"], r


def test_the_default_what_if_cap_is_sixty_seconds():
    assert MQ.WHAT_IF_CAP_S == 60.0


def test_roll_flip_and_lead_arm_pass_the_base_pose_like_base_shift(monkeypatch):
    seen = []

    def fake(w, grasp=None, base_pose=None, deadline=None):
        seen.append(base_pose)
        return _ok_report()
    monkeypatch.setattr(NH, "hold_report", fake)
    for q in (dict(query="roll_flip"), dict(query="lead_arm", arm="left")):
        seen.clear()
        r = MQ.answer(q, "box_stand", _SetBackend(1), None, geometry_mode=True)
        assert r["status"] == "ok" and seen and all(b == (0.0, 0.0, 0.0) for b in seen), (q, seen)        # a pose, not None: the base geoms are in the clearance check


def test_nyu_hold_deadline_raises_and_no_deadline_is_unchanged():
    from world_model.v2.backends.scenes import contents as SC
    w = SC.BoxWorld()
    free = dict(side="same", roll_deg=None, pitch_deg=NH.FREE)
    with pytest.raises(NH.HoldTimeout):
        NH.solve(w, grasp=free, deadline=time.monotonic() - 1.0)
    with pytest.raises(NH.HoldTimeout):
        NH.hold_report(w, grasp=free, base_pose=(0.0, 0.0, 0.0), deadline=time.monotonic() - 1.0)       # not turned into a refusal
    assert not issubclass(NH.HoldTimeout, RuntimeError)


def _reach_env(monkeypatch, tmp_path, delay):
    from world_model.v2.backends import config_pose as CP
    gw = types.SimpleNamespace(key=lambda: "k" * 12)
    monkeypatch.setattr(CP, "_unmoved", lambda g: "w0")
    monkeypatch.setattr(CP, "nominal_base", lambda g, w=None: (0.0, 0.0, 0.0))
    monkeypatch.setattr(RM, "_cell_dir", lambda g, t: tmp_path / "cells")
    monkeypatch.setattr(RM, "_heatmap", lambda rm, path, task: str(path))
    solved = []

    def fake_solve(world, cell, deadline=None):
        if deadline is not None and time.monotonic() > deadline:
            return RM.unknown_cell()
        time.sleep(delay)
        solved.append(cell)
        return dict(ok=True, left_ik=True, right_ik=True, margin_min=0.3, margin_left=0.3, margin_right=0.3, clear_min_m=0.01, pair=None, tilt_deg=None, binding=None, solve_s=delay)
    monkeypatch.setattr(RM, "solve_cell", fake_solve)
    return gw, solved


GRID9 = dict(dx_m=(-0.2, 0.2), dy_m=(-0.2, 0.2), dyaw_deg=(0.0, 0.0), dxy_m=0.2, dyaw_step_deg=15.0)


def test_the_reach_map_wall_cap_leaves_unknown_cells_that_a_later_run_solves(monkeypatch, tmp_path):
    gw, solved = _reach_env(monkeypatch, tmp_path, 0.04)
    rm = RM.reach_map("box_stand", gw, None, grid=GRID9, out_dir=tmp_path, cap_s=0.1)
    assert rm["n"] == 9 and 0 < rm["n_unknown"] < 9 and rm["n_feasible"] + rm["n_unknown"] == 9
    unk = [c for c in rm["grid"] if c.get("unknown")]
    assert all(c["ok"] is False and c["left_ik"] is None and c["margin_min"] is None for c in unk) and all(c not in rm["feasible"] for c in unk)
    assert "UNKNOWN" in "\n".join(RM.reach_lines(rm))
    rm2 = RM.reach_map("box_stand", gw, None, grid=GRID9, out_dir=tmp_path, cap_s=60.0)
    assert rm2["n_unknown"] == 0 and rm2["n_cached"] == 9 - rm["n_unknown"]       # the unknown cells were not cached, the done ones were
    assert RM.REACH_CAP_S == 300.0


def test_with_plan_recomputes_the_star_and_keeps_the_grid(monkeypatch, tmp_path):
    from world_model.v2.backends import config_pose as CP
    gw, solved = _reach_env(monkeypatch, tmp_path, 0.0)
    rm = RM.reach_map("box_stand", gw, None, grid=GRID9, out_dir=tmp_path)
    n0 = len(solved)
    monkeypatch.setattr(CP, "planned_bases", lambda plan, nb: {"grasp": (0.05, 0.0, 0.0), "travel": None})
    rm2 = RM.with_plan(rm, "box_stand", gw, dict(steps=[]), out_dir=tmp_path, tag="a2")
    assert rm2["grid"] == rm["grid"] and rm2["plan_cell"]["dx"] == 0.05 and rm2["image"].endswith("_a2.png") and len(solved) == n0 + 1        # only the star's own cell was solved
    monkeypatch.setattr(CP, "planned_bases", lambda plan, nb: {"grasp": (0.2, 0.0, 0.0), "travel": None})
    rm3 = RM.with_plan(rm2, "box_stand", gw, dict(steps=[]), out_dir=tmp_path, tag="a3")
    assert rm3["plan_cell"]["dx"] == 0.2 and len(solved) == n0 + 1          # a grid cell: no solve


def test_replays_of_one_attempt_share_one_hpp_budget(monkeypatch, tmp_path):
    r, actor, first = TL._run(monkeypatch, tmp_path, [TL._reply(-0.45)], [], critic="mock:critic:fixed")
    r.g.hpp_timeout_s = 100.0
    clock = [0.0]
    monkeypatch.setattr(GL, "time", types.SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0]))
    seen = []

    def geo_check(plan):
        seen.append(r.hpp_opts()["timeout_s"])
        clock[0] += 40.0
        return types.SimpleNamespace(plan_id="x")
    r.geo_check = geo_check
    plan = TL._reply(-0.5)
    plan.update(status="ok", plan_id="abc123abc123")
    edits = [dict(field="steps[2].args.route[0].line", value=v, why="w") for v in (-0.4, -0.3, -0.2)]
    out = r.replay_advice(plan, dict(stage="planner"), dict(edits=edits))
    assert seen == [100.0, 60.0, 20.0]                                         # 3 singles share 100 s: not 100 s each
    assert len(out) == 4 and out[3]["unknown"] is True and "used up" in out[3]["error"] and out[3]["admitted"] is None
    assert r.hpp_opts().get("timeout_s") == 100.0                              # back to the per-world value after the replays


# ====================================================================================================================================================================================
# C1-C7
def test_critic_mode_uses_the_typed_record_history(monkeypatch):
    from world_model.v2.backends import failure_record as FR
    rec = CR.stand_in_record("planner", ["no path"])
    at = dict(stage="planner", reasons=["no path"], record=rec)
    for fb, typed in (("text", False), ("typed", True), ("typed_images", True), ("critic", True)):
        with CFG.override(**(dict(feedback=fb, critic_spec="mock:critic:fixed") if fb == "critic" else dict(feedback=fb))):
            assert ("FAILURE RECORD computed by code" in PR._rejection_line(1, at)) is typed, fb


def test_a_critic_stop_refuses_with_the_rule_and_keeps_the_planner_code():
    rej = dict(stage="planner", reasons=["x", "reason=hpp_no_path"])
    e = GL._last_rejection(rej, ("planner_refused", "msg"), "hpp_no_path", "proposer_error", "stalled", stop_rule="stalled")
    assert e.code == "critic_stop:stalled" and e.extra["last_planner_code"] == "planner_refused" and e.extra["stop_rule"] == "stalled"
    assert GL._last_rejection(rej, ("planner_refused", "msg"), "hpp_no_path", "proposer_error", "w").code == "planner_refused"            # no stop rule: as before
    e2 = GL._last_rejection(dict(stage="schema", reasons=["bad"]), None, None, "proposer_error", "again", stop_rule="repeated_plan")
    assert e2.code == "critic_stop:repeated_plan" and e2.extra["last_planner_code"] is None


def test_the_repeated_plan_stop_ends_the_world_with_critic_stop(monkeypatch, tmp_path):
    same = TL._reply(-0.5)
    r, actor, first = TL._run(monkeypatch, tmp_path, [same, same], [TL.PLANNER, TL.PLANNER, TL.PLANNER], first=json.dumps(same))
    with pytest.raises(GL._Refuse) as ei:
        r.plan_phase(first, "FIRST PROMPT")
    assert ei.value.code == "critic_stop:repeated_plan" and "again" in ei.value.why and ei.value.extra["stop_rule"] == "repeated_plan"
    m = AB.metrics_of(dict(TAB._rec(outcome="refused", code="critic_stop:repeated_plan", final=False, ran=False), critic=dict(stop=dict(rule="repeated_plan", attempt=2))), TAB.CASE_T)
    assert m["critic_stop_rule"] == "repeated_plan" and m["critic_stop"]["attempt"] == 2 and m["critic_stop"]["actor_requests_left"] == 5


def test_typed_images_refuses_the_world_when_the_render_fails(monkeypatch, tmp_path):
    from world_model.v2.perception.carry import failure_views as FV
    TI._stub_views(monkeypatch, tmp_path)
    monkeypatch.setattr(FV, "render_failure", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no gl")))
    r, actor, first = TI._loop(monkeypatch, tmp_path, [TI._refusal()], [TL._reply(-0.45)], feedback="typed_images", critic=None)
    with pytest.raises(GL._Refuse) as ei:
        r.plan_phase(first, "FIRST PROMPT")
    assert ei.value.code == "render_failed" and "no gl" in ei.value.why and "render_failed" in GL.REFUSAL_CODES and actor.prompts == []        # no re-ask without the images
    assert r.rec["failure_images_errors"][0]["attempt"] == 1


def test_the_image_note_says_where_the_robot_is_drawn():
    assert GL.image_note(dict(config=[0.0] * 18)) == GL.IMAGE_NOTE
    n = GL.image_note(dict(kind="no_path_timeout"))
    assert n == GL.IMAGE_NOTE_PLANNED and "failing configuration" in n and "no failing configuration" in n and "failing configuration (top" not in n


def test_no_critic_step_when_the_actor_has_no_request_left(monkeypatch, tmp_path):
    r, actor, first = TL._run(monkeypatch, tmp_path, [TL._reply(-0.45)], [TL.PLANNER, TL.PLANNER], plan_budget=1)
    with pytest.raises(GL._Refuse) as ei:
        r.plan_phase(first, "FIRST PROMPT")
    assert ei.value.code == "request_cap" and r.critic_bud.used == 1 and len(r.rec["critic"]["attempts"]) == 1      # the 2nd rejection found the actor budget empty: no critic call


def test_a_no_record_job_is_rerun_and_an_error_record_with_a_run_is_kept(tmp_path):
    case = _full_case()
    AB.write_atomic(AB.case_file(tmp_path, case["id"]), json.dumps(dict(schema=AB.SCHEMA, id=case["id"], status="no_record")) + "\n")
    assert AB.done_ids(tmp_path) == set()
    wp = AB.job_dir(tmp_path, case) / "worlds" / "w02.json"
    wp.parent.mkdir(parents=True)
    wp.write_text(json.dumps(dict(task="box_stand", outcome="error")))
    assert AB.world_record(tmp_path, case) is None
    wp.write_text(json.dumps(dict(task="box_stand", outcome="error", run=dict(probe=dict(probe_viol=dict(kind="torque"))))))
    assert AB.world_record(tmp_path, case)["run"]["probe"]


def test_violations_are_read_without_a_carry_key():
    f = AB.violations_of
    assert f(dict(run=dict(refused="x"))) == (False, [])
    assert f(dict(run=dict(any_U=True))) == (True, ["any_U"])
    assert f(dict(run=dict(pre_grasp_viol="claw_crate"))) == (True, ["pre_grasp:claw_crate"])
    assert f(dict(run=dict(result=dict(pre_hold_unsafe=True)))) == (True, ["pre_hold_unsafe"])
    assert f(dict(run=dict(carry=dict(segments=[])))) == (True, [])


def test_violations_read_the_probe_and_the_probe_counts_as_moved():
    ran, kinds = AB.violations_of(dict(run=dict(probe=dict(probe_viol=dict(kind="torque_limit")))))
    assert ran and kinds == ["probe:torque_limit"]
    assert AB.violations_of(dict(run=dict(probe=dict(probe_viol=None), refused="x"))) == (True, [])          # the probe ran and was clean, then the job was refused: a run plan with no violation
    m = AB.metrics_of(dict(TAB._rec(outcome="refused", code="static", final=False, ran=False), run=dict(probe=dict(probe_viol=dict(kind="tip")))), TAB.CASE_T)
    assert m["ran_plan"] and m["violations"] == ["probe:tip"]


# ====================================================================================================================================================================================
# C8-C10, C14, C15
def test_a_bare_number_never_gets_a_unit_conversion_and_a_named_unit_does():
    assert not CS.number_known(5.0, 0, [0.005]) and CS.number_known(5.0, 0, [0.005], "mm")
    assert CS.number_known(12.0, 0, [12.0 * math.pi / 180.0], "deg") and not CS.number_known(12.0, 0, [12.0 * math.pi / 180.0])
    assert CS.number_known(0.012, 3, [12.0], "m") and CS.number_known(96.0, 0, [0.96], "cm")
    assert not CS.number_known(5.0, 0, [0.005], "deg")                               # the text names deg, the digest number is a length
    assert CS.unknown_numbers("the gap is 5 mm and 5mm", [0.005]) == [] and CS.unknown_numbers("the gap is 5.0 and 12.5", [0.005]) == [5.0, 12.5]


def test_exponents_and_numbers_glued_to_letters_are_read():
    q = CS._quoted_units("clear 5e-3 m, 1.5E3, dx0.25, v5e-3, 10-20, G1 w02 x2, 0.3m/s")
    vals = [(round(v, 6), d, u) for v, d, _i, u in q]
    assert (0.005, 3, "m") in vals and (1500.0, 0, None) in vals and (0.25, 2, None) in vals and (0.005, 3, None) in vals and (20.0, 0, None) in vals and (0.3, 1, "m") in vals
    assert all(v not in (1.0, 2.0) for v, _d, _u in vals)                              # G1 / w02 / x2 are names
    assert CS.unknown_numbers("clearance 5e-3 m", [0.005]) == [] and CS.unknown_numbers("dx0.37", [0.25]) == [0.37]


def test_invented_two_decimal_numbers_are_mostly_refused_against_a_400_number_digest():
    rng = random.Random(7)
    known = [round(rng.uniform(0.0, 1.0), 4) for _ in range(400)]                      # a digest in metres
    invented = [round(rng.uniform(0.01, 100.0), 2) for _ in range(2000)]
    new = sum(CS.number_known(q, 2, known) for q in invented) / len(invented)
    old = sum(any(abs(q - v * f) <= 0.5e-2 + 1e-9 for v in known for f in (1.0, 1000.0, 100.0, 180.0 / math.pi)) for q in invented) / len(invented)
    assert new < 0.03 and old > 2 * new, (new, old)
    assert all(CS.number_known(round(v, 2), 2, known) for v in known[:20])                # a number of the digest, rounded as written, still passes


def test_do_not_retry_plan_ids_must_be_in_the_history():
    pid = "0123456789ab"
    d = TCS._digest()
    d["history"] = [dict(plan_id=pid, record=None)]
    assert TCS._v(TCS._reply(do_not_retry=[pid]), digest=d).ok
    v = TCS._v(TCS._reply(do_not_retry=["ffffffffffff"]), digest=d)
    assert not v.ok and any("not in the history" in e for e in v.errors)
    assert TCS._v(TCS._reply(do_not_retry=[TCS._plan()["plan_id"]])).ok                  # the current plan may be named


def test_do_not_retry_field_values_must_be_values_of_the_field_and_short():
    ok = TCS._v(TCS._reply(do_not_retry=[dict(field="steps[2].args.route[0].line", value=-0.45)]))
    assert ok.ok, ok.errors
    v = TCS._v(TCS._reply(do_not_retry=[dict(field="steps[2].args.route[0].line", value=-2.5)]))
    assert not v.ok and any("do_not_retry[0]" in e and "plan schema" in e for e in v.errors)
    v = TCS._v(TCS._reply(do_not_retry=[dict(field="steps[9].args.dz", value=0.1)]))
    assert not v.ok and any("do_not_retry[0]" in e for e in v.errors)
    v = TCS._v(TCS._reply(do_not_retry=[dict(field="steps[0].args.side", value="x" * 300)]))
    assert not v.ok and any("200 characters" in e for e in v.errors)


def _two_lift_plan():
    """grasp, lift, lift, base_move, place, release: the two lifts are one carry part (P1) and both name set_down."""
    d = MK.fixture_plan_v3(TCS.TASK, "fixture", "counter2")
    d["steps"].insert(2, dict(skill="lift", args={"dz": 0.03}, why="a second lift"))
    rc = d["recoveries"]
    d["recoveries"] = {"0": rc["0"], "1": rc["1"], "2": rc["1"], "3": rc["2"], "4": rc["3"]}
    tp = S.validate(d, TCS.TASK, TCS.SUPPORTS).to_dict()
    tp.update(task=TCS.TASK, plan_id=S.plan_id(tp))
    return tp


def test_an_edit_that_gives_one_carry_part_two_recoveries_is_refused():
    plan = _two_lift_plan()
    dg = TCS._digest(plan)
    dg["plan"] = dict(S.reply_of(plan), plan_id=plan["plan_id"])
    same = TCS._v(TCS._reply(edits=[dict(field="recoveries[2]", value="set_down", why="the same recovery")]), digest=dg, plan=plan)
    assert not any("recovery" in e and "carry part" in e for e in same.errors), same.errors                  # a no-op edit is no conflict
    v = TCS._v(TCS._reply(edits=[dict(field="recoveries[2]", value="hold", why="hold the crate")]), digest=dg, plan=plan)
    assert not v.ok and any("two recovery skills" in e and "recovery_per_part part=P1" in e for e in v.errors), v.errors
    steps = CS._recovery_steps(S.reply_of(plan))
    assert [(x["index"], x["skill"], x["backup"], x["phase"]) for x in steps][:2] == [(0, "grasp", "hold", "grasp"), (1, "lift", "set_down", None)]


def test_record_improved_counts_a_later_part_and_not_an_earlier_one():
    rec = lambda part, stage="planner", m=None: dict(stage=stage, part=part, evidence=dict(binding_row=dict(name="r", margin=m, limit=0.005)) if m is not None else {})      # noqa: E731
    assert CR.PART_ORDER == ("G0", "G1", "G2", "P1", "P2", "P3")
    assert CR.record_improved(rec("G1"), rec("P1")) and CR.record_improved(rec("P1"), rec("P3")) and CR.record_improved(rec("G0"), rec("G2"))
    assert not CR.record_improved(rec("P2"), rec("G1")) and not CR.record_improved(rec("P1"), rec("P1"))
    assert CR.record_improved(rec("P1", m=-0.05), rec("P1", m=-0.01)) and not CR.record_improved(rec("P1", m=-0.01), rec("P1", m=-0.05))     # same part: the margin rule
    assert CR.record_improved(rec("P3", stage="planner"), rec("G0", stage="admission"))                                                       # the stage still dominates


def test_the_actor_may_not_ask_the_what_if_tools_and_the_critic_may():
    wi = dict(query="base_shift", dx=0.1)
    with pytest.raises(ValueError, match="unknown skill"):
        GSC._check_query(0, wi)
    assert GSC._check_query(0, wi, allowed=GSC.QUERY_SKILLS)["skill"] == "base_shift"
    assert GSC._check_query(0, dict(skill="arm_room", args=dict(object_pose=dict(x=0.1, y=0.2, yaw=0.0))))["skill"] == "arm_room"
    r = object.__new__(GL._Run)
    r.gs = types.SimpleNamespace(entities={})
    with pytest.raises(ValueError, match="unknown skill"):
        r.check_more(dict(probes=[], queries=[wi]))


# ====================================================================================================================================================================================
# C11
def test_the_reach_grid_is_computed_once_and_the_star_is_recomputed_per_attempt(monkeypatch, tmp_path):
    calls = TI._stub_views(monkeypatch, tmp_path)
    stars = []
    from world_model.v2.backends import reach_map as RMm
    monkeypatch.setattr(RMm, "with_plan", lambda rm, task, gw, plan, out_dir=None, tag="", cap_s=None: (stars.append((tag, plan.get("plan_id"))), dict(rm, plan_cell=dict(tag=tag), image=f"img_{tag}.png"))[1])
    r, actor, first = TI._loop(monkeypatch, tmp_path, [TI._refusal(), TI._refusal(), TI._refusal()], [TL._reply(-0.45), TL._reply(-0.40), TL._reply(-0.35)], critic="mock:critic:fixed")
    r.plan_phase(first, "FIRST PROMPT")
    assert len(calls["reach"]) == 1 and [t for t, _ in stars] == ["a2", "a3"]            # the grid once; a star for the 2nd and 3rd attempt
    assert len({p for _, p in stars}) == 2                                                  # each for its own plan
    r2, _a, _f = TI._loop(monkeypatch, tmp_path, [TI._refusal()], [TL._reply(-0.45)], critic="mock:critic:fixed")
    r2._reach = dict(grid=[], n=0)
    monkeypatch.setattr(RMm, "with_plan", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    got = r2.reach_map_once(dict(kind="ik_unreachable"), dict(plan_id="p"), attempt=2)
    assert got["plan_cell"] is None and got["image"] is None and "boom" in r2.rec["critic"]["reach_map_error"]          # a star of another plan is dropped, not shown


# ====================================================================================================================================================================================
# R1 (above) R2
def _full_case():
    return AB.make_cases(["text"], ["stand_fixed"], {"box_stand"})[0][0]


def _infra_rec(why="TimeoutExpired: Command 'claude' timed out after 1800 s"):
    d = TAB._rec(outcome="refused", code="proposer_error", final=False, ran=False)
    d["requests"]["plan"]["log"] = [dict(i=1, kind="round", ok=False, why=why)]
    return d


@pytest.mark.parametrize("why,cls", [("TimeoutExpired: x timed out after 5 s", "timeout"), ("claude exit 1: 429 rate limit", "rate_limit"), ("claude error: you hit your usage limit", "usage_limit"),
                                     ("claude exit 1: Not logged in", "auth"), ("parse: no JSON", None), ("ValueError: bad plan", None)])
def test_infra_class_reads_a_failed_request(why, cls):
    assert AB.infra_class(_infra_rec(why)) == cls


def test_a_failed_critic_round_is_an_infrastructure_failure_too():
    d = TAB._rec()
    d["critic"] = dict(attempts=[dict(attempt=1, rounds=[dict(ok=False, why="rate_limit: slow down")])])
    assert AB.infra_class(d) == "rate_limit"


def test_an_infrastructure_failure_is_an_error_that_is_rerun_at_most_twice(tmp_path, monkeypatch):
    case = _full_case()
    calls = []

    def fake_run(cmd, env=None, stdout=None, stderr=None):
        calls.append(1)
        wp = AB.job_dir(tmp_path, case) / "worlds" / "w02.json"
        wp.parent.mkdir(parents=True, exist_ok=True)
        wp.write_text(json.dumps(_infra_rec()))
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(AB.subprocess, "run", fake_run)
    st = []
    for k in range(3):
        assert AB.done_ids(tmp_path) == set()
        st.append(AB.run_job(case, tmp_path, TAB.CAPS_OLD)[1])
        d = AB.read_case(tmp_path, case["id"])
        assert d["status"] == "error" and d["infra"] == "timeout" and d["metrics"]["refusal_code"] == "infra:timeout" and len(d["attempts"]) == k + 1
    assert st == ["error"] * 3 and len(calls) == 3 and d["final"] is True and AB.done_ids(tmp_path) == {case["id"]}       # 1 run + 2 reruns, then final
    wdir = AB.job_dir(tmp_path, case) / "worlds"
    assert sorted(p.name for p in wdir.iterdir()) == ["w02.infra1.json", "w02.infra2.json", "w02.json"]                   # the failed records are set aside, never overwritten


def test_a_rerun_that_succeeds_keeps_the_history(tmp_path, monkeypatch):
    case = _full_case()
    recs = [_infra_rec(), TAB._rec()]

    def fake_run(cmd, env=None, stdout=None, stderr=None):
        wp = AB.job_dir(tmp_path, case) / "worlds" / "w02.json"
        wp.parent.mkdir(parents=True, exist_ok=True)
        wp.write_text(json.dumps(recs.pop(0)))
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(AB.subprocess, "run", fake_run)
    AB.run_job(case, tmp_path, TAB.CAPS_OLD)
    assert AB.run_job(case, tmp_path, TAB.CAPS_OLD)[1] == "ok"
    d = AB.read_case(tmp_path, case["id"])
    assert d["status"] == "ok" and [a["infra"] for a in d["attempts"]] == ["timeout", None] and d["t_start_unix"] == d["attempts"][0]["t_start_unix"] and d["t_end_unix"] >= d["t_start_unix"]
    assert AB.run_job(case, tmp_path, TAB.CAPS_OLD)[1] == "ok" and len(AB.read_case(tmp_path, case["id"])["attempts"]) == 2             # reading is not a run


# R3
def test_the_claude_cli_meta_keeps_the_served_model_the_version_and_the_cost():
    from world_model.v2.proposer.pan import llm as LLM
    out = "\n".join(json.dumps(x) for x in (dict(type="system", subtype="init", model="claude-sonnet-5-5-2026", claude_code_version="2.1.323"),
                                            dict(type="assistant", message=dict(stop_reason="end_turn")),
                                            dict(type="result", subtype="success", is_error=False, result="{}", usage=dict(input_tokens=11, output_tokens=7), total_cost_usd=0.0123,
                                                 modelUsage={"claude-sonnet-5-5-2026": dict(inputTokens=11)}, duration_ms=5)))
    text, meta = LLM.ClaudeCodeVLM.parse(out)
    assert meta["served_model"] == "claude-sonnet-5-5-2026" and meta["cli_version"] == "2.1.323" and meta["served_models"] == ["claude-sonnet-5-5-2026"] and meta["cost_usd"] == 0.0123
    cs = PP.cli_summary(meta)
    assert cs == dict(tokens=dict(input_tokens=11, output_tokens=7), cost_usd=0.0123, served_model="claude-sonnet-5-5-2026", cli_version="2.1.323", stop_reason="end_turn")
    assert PP.cli_summary(None) is None


def test_geo_request_carries_the_cli_meta_and_the_loop_logs_tokens_cost_and_start(monkeypatch, tmp_path):
    meta = dict(usage=dict(input_tokens=3, output_tokens=4), cost_usd=0.5, served_model="m-1", cli_version="9.9", stop_reason="end_turn")

    class B:
        def ask(self, text, images=(), system=None, max_new_tokens=512, temperature=0.0, n=1):
            return dict(texts=[json.dumps(TL._reply(-0.5))], seconds=0.0, wall_s=0.0, cached=False, cli=meta)
    res = PP.geo_request("p", [], B(), None, system="s")
    assert res["ok"] and res["cli"] == meta
    r, actor, first = TL._run(monkeypatch, tmp_path, [TL._reply(-0.5)], [], feedback="text")
    r.be = B()
    r.plan_bud = PP.RequestBudget(8)
    r.ask("round", "p", None, system="s")
    e = r.log[-1]
    assert e["cli"]["tokens"] == dict(input_tokens=3, output_tokens=4) and e["cli"]["cost_usd"] == 0.5 and e["cli"]["served_model"] == "m-1" and e["cli"]["cli_version"] == "9.9" and e["t_start_unix"] > 1e9


# R4
def test_the_run_order_is_blocks_of_repeat_and_scene_with_a_seeded_random_order_of_live_setups():
    cases, _ = AB.make_cases(None, None, {"box_stand", "box_shelf"})
    assert [c["pos"] for c in cases] == list(range(len(cases)))
    blocks = AB.blocks_of(cases)
    assert [b["block"] for b in blocks] == list(range(len(blocks))) and [b["repeat"] for b in blocks] == sorted(b["repeat"] for b in blocks)
    for b in blocks:
        ids = [c for c in cases if c["id"] in b["order"]]
        assert {(c["repeat"], c["scene"]) for c in ids} == {(b["repeat"], b["scene"])} and [c["id"] for c in sorted(ids, key=lambda c: c["pos"])] == b["order"]
        live = [c["setup"] for c in ids if c["live"]]
        assert sorted(live) == sorted(s.name for s in AB.SETUPS if s.live)              # every live setup once per block
        assert all(not c["live"] for c in sorted(ids, key=lambda c: c["pos"])[:len(ids) - len(live)])      # the scripted oracle first
    again, _ = AB.make_cases(None, None, {"box_stand", "box_shelf"})
    assert [c["id"] for c in again] == [c["id"] for c in cases]                          # the seed fixes the order
    other = AB.order_cases(cases, seed=1)
    assert [c["id"] for c in other] != [c["id"] for c in cases] and {c["id"] for c in other} == {c["id"] for c in cases}


def test_init_writes_the_order_seed_and_the_blocks(tmp_path):
    AB.init(tmp_path, caps=TAB.CAPS_NEW, tasks=TAB.TASKS)
    doc = AB.load_cases(tmp_path)
    cfg = AB.load_config(tmp_path)
    assert doc["order_seed"] == AB.ORDER_SEED == cfg["order_seed"] and doc["blocks"] and [c["id"] for c in doc["cases"]] == [i for b in doc["blocks"] for i in b["order"]]
    assert "random order seeded by" in (tmp_path / "PREREG.md").read_text() and cfg["tree_sha256"] and cfg["max_reruns"] == 2


# R5
def test_the_tree_hash_follows_py_yaml_json_files_and_their_paths(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x = 1\n")
    (tmp_path / "b.json").write_text("{}")
    (tmp_path / "c.txt").write_text("not hashed")
    h = AB.tree_hash(tmp_path)
    assert len(h) == 64 and AB.tree_hash(tmp_path) == h
    (tmp_path / "c.txt").write_text("changed")
    assert AB.tree_hash(tmp_path) == h
    (tmp_path / "pkg" / "a.py").write_text("x = 2\n")
    assert AB.tree_hash(tmp_path) != h
    (tmp_path / "pkg" / "a.py").write_text("x = 1\n")
    (tmp_path / "pkg" / "a.py").rename(tmp_path / "pkg" / "z.py")
    assert AB.tree_hash(tmp_path) != h                                                   # a path is part of it


def test_a_resume_on_another_tree_is_refused(tmp_path):
    AB.init(tmp_path, setups=["scripted"], caps=TAB.CAPS_NEW, tasks=TAB.TASKS)
    cfg = AB.load_config(tmp_path)
    cfg["tree_sha256"] = "0" * 64
    AB.write_atomic(tmp_path / "CONFIG.json", json.dumps(cfg))
    with pytest.raises(SystemExit, match="hashes to"):
        AB.run_all(tmp_path, caps=TAB.CAPS_NEW)


# R6
def _case(setup, scene="stand_w00", rep=0, feedback=None):
    return dict(id=f"{setup}__{scene}__r{rep}", setup=setup, scene=scene, repeat=rep, critic_spec=None, feedback=feedback)


def _attempt(n, pid, stage="planner", part="P1", margin=None):
    ev = dict(binding_row=dict(name="row", margin=margin, limit=0.005)) if margin is not None else {}
    return dict(attempt=n, plan_id=pid, stage=stage, reasons=["r"], record=dict(stage=stage, part=part, kind="clearance_below_min", evidence=ev))


def _wrec(setup, outcome="refused", code=None, attempts=(), final=False, wall=100.0, critic=None, used=3):
    d = TAB._rec(outcome=outcome, code=code, rejected=list(attempts), final=final, critic=critic, used=used, ran=outcome == "delivered")
    d["wall_s"] = wall
    return dict(schema=AB.SCHEMA, id=f"{setup}__stand_w00__r0", case=_case(setup), status="ok", metrics=AB.metrics_of(d, _case(setup, feedback=("critic" if setup.startswith("critic") else "text")), wall))


def test_shadow_stops_apply_the_critic_rules_after_the_fact():
    rep = [_attempt(1, "aaa"), _attempt(2, "bbb"), _attempt(3, "aaa")]
    assert AB.shadow_stop(dict(plan=dict(rejected_attempts=rep))) == dict(rule="repeated_plan", attempt=3)
    st = [_attempt(k, f"p{k}", margin=-0.05) for k in range(1, 5)]                  # the same row, no gain
    assert AB.shadow_stop(dict(plan=dict(rejected_attempts=st)))["rule"] == "stalled"
    gain = [_attempt(k, f"p{k}", margin=-0.05 + 0.02 * k) for k in range(1, 5)]
    assert AB.shadow_stop(dict(plan=dict(rejected_attempts=gain))) is None
    assert AB.progress_of(dict(plan=dict(rejected_attempts=[_attempt(1, "a", "schema", None), _attempt(2, "b", "planner", "P1"), _attempt(3, "c", "planner", "P3"), _attempt(4, "d", "planner", "P2")])
                               )) == dict(pairs=3, improved=2)


def test_the_summary_counts_stops_shadow_stops_progress_and_wall_time_without_replay():
    text = _wrec("text", outcome="delivered", final=True, attempts=[_attempt(1, "aaa"), _attempt(2, "bbb"), _attempt(3, "aaa")], used=4)
    stop = _wrec("critic_opus", outcome="refused", code="critic_stop:stalled", final=False, used=5, wall=300.0,
                 critic=dict(stop=dict(rule="stalled", why="w", attempt=3), attempts=[dict(attempt=1, end="advice", advice=dict(edits=[dict(field="f")]), requests=2, what_ifs=[dict(status="unknown"), dict(status="ok")],
                                                                                           replay=[dict(mode="single", admitted=False, improved=True, wall_s=40.0), dict(mode="all", admitted=None, unknown=True, wall_s=60.0, error="unknown (time cap)")])]))
    ok = _wrec("critic_opus", outcome="delivered", final=True)
    gt = AB.group_summary([text])
    assert gt["shadow"]["would_stop"] == 1 and gt["shadow"]["would_stop_delivered"] == 1 and gt["shadow"]["by_rule"] == {"repeated_plan": 1} and gt["progress"] == dict(pairs=2, improved=0)
    gc = AB.group_summary([stop, ok])
    assert gc["critic_stop_detail"] == [dict(job=stop["id"], rule="stalled", attempt=3, actor_requests_left=3)] and gc["critic_stops"] == {"stalled": 1}
    assert gc["delivered"] == 1 and gc["n"] == 2 and gc["delivered_excl_stops"]["n"] == 1 and gc["delivered_excl_stops"]["k"] == 1
    assert stop["metrics"]["wall_s_excl_replay"] == 200.0 and gc["wall_s"]["max"] == 200.0
    a = gc["advice"]
    assert (a["replay_sets"], a["replay_unknown"], a["replay_attempts"], a["replay_attempts_admitted"], a["replay_attempts_improved"], a["what_ifs_unknown"], a["calls_with_advice"]) == (2, 1, 1, 0, 1, 1, 1)
    recs = [text, stop, ok]
    doc = AB.summarize_records(recs, dict(setups=["text", "critic_opus"]))
    md = AB.summary_md(doc, dict(noise="clean"), recs)
    assert "critic stop rule" in md and "Shadow stops" in md and "stalled at attempt 3, 3 left" in md and "unknown (time cap; not in the rates)" in md and "per advised attempt" in md and "per critic call" in md
    assert "replay time excluded" in md


# ====================================================================================================================================================================================
# planner_defect: our planner's bug ends the world, no critic round
def test_planner_defect_is_a_named_refusal_and_ends_the_world_without_a_critic_round(monkeypatch, tmp_path):
    assert "planner_defect" in GL.REFUSAL_CODES and GL.PLANNER_DEFECT == "planner_defect"
    defect = ("planner", ["the goal configs of part P2 do not join (gap 0.3)", "reason=planner_defect"])
    r, actor, first = TL._run(monkeypatch, tmp_path, [TL._reply(-0.45)], [defect], critic="mock:critic:whatif")
    with pytest.raises(GL._Refuse) as ei:
        r.plan_phase(first, "FIRST PROMPT")
    assert ei.value.code == "planner_defect" and "do not join" in ei.value.why
    assert r.critic_bud.used == 0 and r.plan_bud.used == 0 and actor.prompts == []                    # no critic call, no re-ask of the actor
    assert r.rec["plan"]["rejected_attempts"][0]["reasons"][0].startswith("the goal configs")


def test_the_runner_lists_planner_defects_apart():
    rec = _wrec("text", outcome="refused", code="planner_defect")
    g = AB.group_summary([rec])
    assert g["planner_defects"] == [rec["id"]] and g["refusal_codes"] == {"planner_defect": 1}
    other = AB.group_summary([_wrec("text", outcome="delivered", final=True)])
    assert other["planner_defects"] == []
