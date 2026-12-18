"""The typed failure record (backends/failure_record.py; actor-critic S1): one test per kind, from saved examples and synthetic refusals.  No physics, no network.
PYTHONPATH=. python -m pytest -q world_model/v2/tests/fast/test_failure_record.py"""
import hashlib
import json
import pathlib
import types

import pytest

from world_model.v2.backends import failure_record as FR
from world_model.v2.core import config as CFG
from world_model.v2.core.types import PlanRefused

BOX = pathlib.Path("/data/local/ss5772/box_stand_work")
W02 = BOX / "vlm_live/stand_sonnet/worlds/w02.json"
SHELF_SOL = BOX / "tilt_gate3/s0_g1long/solution.json"
needs = pytest.mark.skipif(not W02.exists(), reason="saved live records not on this host")

PLAN = dict(steps=[dict(skill="grasp", args=dict(side="same", roll_deg=0, pitch_deg=0.0)), dict(skill="lift", args=dict(dz=0.1)),
                   dict(skill="base_move", args=dict(route=[dict(line=-0.5), dict(line=-1.0)], arms="pregrasp")), dict(skill="place", args=dict(support="goal")), dict(skill="release", args={})])
TOP = {"version", "stage", "part", "kind", "summary", "plan_field", "evidence", "raw"}


class Rej(Exception):
    """a PlanRejected stand-in (the record reads .stage, .reasons and the __cause__ chain)."""

    def __init__(self, stage, reasons, cause=None):
        super().__init__("; ".join(reasons))
        self.stage, self.reasons = stage, reasons
        self.__cause__ = cause


def _refused(server_reason, part, detail="", **ri):
    """what planners/hpp_planner.run raises for a server refusal."""
    return PlanRefused(f"hpp: {server_reason} in {part}: {detail}", reason="hpp_no_path", part=part, detail=detail, server_reason=server_reason, workers=[dict(seed=0, refused=server_reason, part=part)],
                       refused_info=ri)


def _rec(ref, plan=PLAN):
    return FR.record_from(Rej("planner", [str(ref), "reason=hpp_no_path", f"part={ref.info['part']}"], ref), plan, None, "box_shelf")


def _check_shape(r):
    assert TOP <= set(r) and r["version"] == 1 and r["kind"] in FR.KINDS and r["stage"] in FR.STAGES
    assert r["part"] in (None,) + FR.PARTS and isinstance(r["plan_field"], list) and isinstance(r["summary"], str) and r["summary"] and "\n" not in r["summary"]
    for k, e in r["evidence"].items():
        assert set(e) == {"value", "unit", "tag"} and e["tag"] in ("MEASURED", "MODEL", "ASSUMED", "SAMPLED"), k
    json.dumps(r)
    if "config" in r:
        assert len(r["config"]) == 18


# ------------------------------------------------------------------------------------------------------------------------------ saved live records
@needs
def test_w02_jump_and_card_out_of_range():
    rej = json.loads(W02.read_text())["plan"]["rejected_attempts"]
    recs = [FR.record_from(dict(stage=a["stage"], reasons=a["reasons"]), PLAN, None, "box_stand") for a in rej]
    assert [r["kind"] for r in recs] == ["closed_chain_jump"] * 2 + ["card_out_of_range"] + ["closed_chain_jump"] * 4
    j = recs[0]
    _check_shape(j)
    assert j["part"] == "P2" and j["plan_field"] == ["steps[2].args.route"] and j["raw"] == rej[0]["reasons"]
    assert j["evidence"]["last_valid_index"]["value"] == 1363 and j["evidence"]["jump_rad"]["value"] == 0.001 and j["evidence"]["median_spacing_rad"]["value"] == 0.0001
    c = recs[2]
    _check_shape(c)
    assert c["stage"] == "compile" and c["plan_field"] == ["steps[2].args.route[1].line"]
    assert c["evidence"]["requested"]["value"] == 1.0 and c["evidence"]["card_range"] == dict(value=dict(line_max=0.961698), unit="m", tag="MEASURED")
    assert "0.961698" in c["summary"] and "loaded:box_stand/0.1" in c["summary"]


def test_shelf_g1_log_text_is_a_timeout_without_a_probe():
    """the saved shelf G1 refusal (tilt_gate3/s0.log): the string alone cannot tell blocked from timeout; the record says so instead of guessing."""
    msg = "hpp: no_path in G1: time out (120s) reached after 120.073s (solve 120.1 s, budget 120 s)"
    r = FR.record_from(dict(stage="planner", reasons=[msg, "reason=hpp_no_path", "part=G1"]), PLAN, None, "box_shelf")
    _check_shape(r)
    assert r["kind"] == "no_path_timeout" and r["part"] == "G1" and r["plan_field"] == ["steps[0].args.side", "steps[0].args.roll_deg"]
    assert r["evidence"]["solve_s"]["value"] == 120.1 and r["evidence"]["budget_s"]["value"] == 120.0
    assert "not decided" in r["summary"] and r["evidence"]["classification"]["tag"] == "ASSUMED"


@pytest.mark.skipif(not SHELF_SOL.exists(), reason="saved solution not on this host")
def test_shelf_g1_saved_solution_info():
    s = json.loads(SHELF_SOL.read_text())
    ref = PlanRefused("x", reason="hpp_no_path", part=s["part"], detail=s["detail"], server_reason=s["refused"], refused_info=s.get("refused_info"))
    r = _rec(ref)
    assert r["kind"] == "no_path_timeout" and r["part"] == "G1" and r["evidence"]["solve_s"]["value"] == 600.1 and r["evidence"]["budget_s"]["value"] == 600.0


# ------------------------------------------------------------------------------------------------------------------------------ one test per kind
PROBE_BLOCKED = dict(applicable=True, n=101, valid_frac=0.62, last_valid_u=0.03, first_invalid_u=0.04, tag="SAMPLED",
                     pairs=[["robot/left_arm_gripper_base_0", "env/counter_part1_0", 31], ["robot/left_arm_gripper_base_0", "robot/right_arm_gripper_base_2", 5]],
                     first_invalid=dict(config_hpp=[0.0] * 3, pairs=[["robot/left_arm_gripper_base_0", "robot/right_arm_gripper_base_2", -0.0021]], joint_margin=dict(left=[0.066, 7], right=[0.038, 7])))


def test_no_path_blocked():
    info = dict(solve_s=120.07, budget_s=120.0, solve_seed_index=5, probe=PROBE_BLOCKED, config18=[0.1] * 18)
    r = _rec(_refused("no_path", "G1", "time out (120s)", **info))
    _check_shape(r)
    e = r["evidence"]
    assert r["kind"] == "no_path_blocked" and e["straight_line_valid_frac"]["value"] == 0.62 and e["n_samples"]["value"] == 101 and e["last_valid_index"]["value"] == 3
    assert e["colliding_pairs"]["value"] == [["left_arm_gripper_base", "right_arm_gripper_base", -0.0021]] and e["joint_margin_rad"]["value"] == dict(left=0.066, right=0.038)
    assert e["colliding_pair_sample_counts"]["value"][0] == ["left_arm_gripper_base", "env/counter_part1", 31]
    assert r["config"] == [0.1] * 18 and r["plan_field"] == ["steps[0].args.side", "steps[0].args.roll_deg"] and "plan_field_basis" in e and "probably blocked" in r["summary"]


def test_no_path_timeout_when_the_straight_line_is_valid():
    r = _rec(_refused("no_path", "P2", "time out", solve_s=300.0, budget_s=300.0, probe=dict(applicable=True, n=101, valid_frac=1.0, last_valid_u=1.0, first_invalid_u=None, pairs=[])))
    assert r["kind"] == "no_path_timeout" and r["evidence"]["straight_line_valid_frac"]["value"] == 1.0 and r["plan_field"] == ["steps[2].args.route"]


def test_no_path_closed_chain_part_is_not_probed():
    r = _rec(_refused("no_path", "P2", "time out", solve_s=300.0, budget_s=300.0, probe=dict(applicable=False, why="closed-chain part: a joint-space line leaves the constraint manifold")))
    assert r["kind"] == "no_path_timeout" and "not decided" in r["summary"] and "straight_line_valid_frac" not in r["evidence"]


def test_start_and_goal_in_collision_and_joint_limit():
    pr = [["robot/right_arm_link5_0", "env/counter_part1_0", -0.004]]
    s = _rec(_refused("no_path", "G0", "start config invalid", which="start", pairs=pr, joint_margin=dict(left=[0.3, 1], right=[0.2, 4]), config18=[0.0] * 18))
    g = _rec(_refused("no_path", "P1", "goal config invalid", which="goal", pairs=pr))
    j = _rec(_refused("no_path", "P3", "goal config invalid", which="goal", pairs=[], joint_margin=dict(left=[-0.02, 3], right=[0.2, 1])))
    assert (s["kind"], g["kind"], j["kind"]) == ("start_in_collision", "goal_in_collision", "joint_limit")
    assert s["evidence"]["colliding_pairs"]["value"] == [["right_arm_link5", "env/counter_part1", -0.004]] and s["config"] == [0.0] * 18
    for r in (s, g, j):
        _check_shape(r)


def test_the_server_endpoint_codes_reach_start_and_goal_in_collision():
    """review 2026-12-15, item 16: the server's own codes start_in_collision / goal_in_collision (which= in refused_info) give the same kinds as the old no_path + which."""
    pr = [["robot/right_arm_link5_0", "env/counter_part1_0", -0.004]]
    s = _rec(_refused("start_in_collision", "G0", "start config invalid", which="start", seed_independent=True, pairs=pr, config18=[0.0] * 18))
    g = _rec(_refused("goal_in_collision", "P1", "goal config invalid", which="goal", seed_independent=False, pairs=pr))
    assert (s["kind"], g["kind"]) == ("start_in_collision", "goal_in_collision")
    assert s["evidence"]["colliding_pairs"]["value"] == [["right_arm_link5", "env/counter_part1", -0.004]]
    for r in (s, g):
        _check_shape(r)


def test_a_grasp_sampler_timeout_is_a_no_path_timeout_not_an_ik_verdict():
    ji = dict(timed_out=True, budget_s=60.0, draws=[dict(JG=dict(tries=3, fails=dict(project=3, chain=0, invalid=0)))])
    r = _rec(_refused("no_junction", "G1", "grasp: timed out", junction="grasp", junction_info=ji, why="time"))
    _check_shape(r)
    assert r["kind"] == "no_path_timeout" and r["evidence"]["junction"]["value"]["timed_out"] is True


def test_ik_unreachable_from_junction_failures():
    ji = dict(draws=[dict(J1=dict(tries=8, fails=dict(project=7, chain=0, invalid=0)))])
    r = _rec(_refused("no_junction", "G1", "grasp over 1 base draws", junction="grasp", junction_info=ji))
    _check_shape(r)
    assert r["kind"] == "ik_unreachable" and r["evidence"]["junction"]["value"]["fail_counts"] == dict(project=7, chain=0, invalid=0)
    r2 = _rec(_refused("no_junction", "P3", "G", junction="G", junction_info=dict(fails=dict(project=0, chain=0, invalid=9))))
    assert r2["kind"] == "goal_in_collision"


def test_grasp_unreachable_joint_limit_and_clearance():
    class GraspUnreachable(PlanRefused):
        pass
    ev = dict(step="ik_joint_limit", sides=[dict(side="left", kind="joint_limit", joint=7, over_rad=0.12)], grasp=dict(side="same", roll_deg=0, pitch_deg=0.0))
    e = GraspUnreachable("no hold pose", reason="grasp_unreachable", evidence=ev)
    r = FR.record_from(Rej("planner", [str(e), "reason=grasp_unreachable"], e), PLAN, None, "box_stand")
    _check_shape(r)
    assert r["kind"] == "joint_limit" and r["plan_field"] == ["steps[0].args.side", "steps[0].args.roll_deg"]
    assert r["evidence"]["joint_over_limit"]["value"] == [["left", 7, 0.12, "joint_limit"]] and "joint 7" in r["summary"]
    ev2 = dict(step="clearance_hold", clear_best_m=0.003, clear_min_required_m=0.005, pair=["robot/left_arm_finger1_0", "crate/obj_6"], grasp=dict(side="same", roll_deg=0, pitch_deg=0.0))
    e2 = GraspUnreachable("no hold pose", reason="grasp_unreachable", evidence=ev2)
    r2 = FR.record_from(Rej("planner", [str(e2)], e2), PLAN, None, "box_stand")
    assert r2["kind"] == "clearance_below_min" and r2["evidence"]["binding_row"]["value"] == dict(name="grasp/clearance_hold", margin=0.003, limit=0.005)


def test_closed_chain_jump_from_the_server_and_from_hpp_plan():
    r = _rec(_refused("discontinuous_path", "P2", "3 waypoint pairs jump", index=40, n_samples=900, n_jumps=3, max_change=0.4, median=0.002, jump_factor=10.0, config18=[0.2] * 18))
    _check_shape(r)
    assert r["kind"] == "closed_chain_jump" and r["evidence"]["last_valid_index"]["value"] == 40 and r["evidence"]["n_samples"]["value"] == 900 and r["config"] == [0.2] * 18
    ref = PlanRefused("hpp_plan: P2 jumps", reason="hpp_waypoint_jump", part="P2", detail=dict(index=7, max_dq=0.3, median=0.002, factor=10.0))
    r2 = FR.record_from(Rej("planner", [str(ref), "reason=hpp_waypoint_jump", "part=P2"], ref), PLAN, None, "box_stand")
    assert r2["kind"] == "closed_chain_jump" and r2["evidence"]["jump_rad"]["value"] == 0.3


def test_clearance_below_min_stats_and_path():
    bad = [["grown", -0.0021, ["robot/left_arm_finger1_4", "env/counter_0"], 0.005, 17]]
    r = _rec(_refused("stats_violation", "P2", "sampled coal clearance below its need", bad_pairs=bad, n_samples=300, config_hpp=[0.0] * 3, config18=[0.0] * 18))
    _check_shape(r)
    assert r["kind"] == "clearance_below_min" and r["evidence"]["binding_row"]["value"] == dict(name="P2/grown_clearance", margin=-0.0021, limit=0.005)
    assert r["evidence"]["colliding_pairs"]["value"] == [["left_arm_finger1", "env/counter", -0.0021]] and r["evidence"]["last_valid_index"]["value"] == 16 and r["plan_field"] == ["steps[2].args.route"]
    p = _rec(_refused("invalid_path", "P3", "final path fails", param=0.31, param_frac=0.62, pairs=[["robot/right_arm_link6_0", "crate/obj_6", -0.001]], joint_margin=dict(left=[0.5, 1], right=[0.4, 2])))
    _check_shape(p)
    assert p["kind"] == "clearance_below_min" and p["evidence"]["path_fraction_at_failure"]["value"] == 0.62 and p["plan_field"] == ["steps[3].args.support", "steps[2].args.route"]


def test_tilt_and_release_blocked():
    t = _rec(_refused("tilt_violation", "P2", "planned crate tilt", tilt_deg=12.5, limit_deg=10.0, index=40, n_samples=300))
    _check_shape(t)
    assert t["kind"] == "tilt" and t["evidence"]["binding_row"]["value"] == dict(name="P2/crate_tilt", margin=-2.5, limit=10.0)
    c = _rec(_refused("claw_tilt_violation", "P2", "claw tilt", side="left", tilt_min_deg=-3.0, tilt_max_deg=35.0, range_deg=[-10.0, 30.0], tol_deg=0.2))
    assert c["kind"] == "tilt" and c["evidence"]["claw_tilt_deg"]["value"] == [-3.0, 35.0]
    rb = _rec(_refused("release_blocked", "P3", "the claws cannot open", bad_pairs=[["tab_other", -0.004, ["robot/left_arm_finger1_0", "crate/obj_6"], 0.0, 0]]))
    _check_shape(rb)
    assert rb["kind"] == "release_blocked" and rb["part"] == "P3"


def test_card_out_of_range_turn_and_segments():
    plan = dict(steps=[dict(skill="base_move", args=dict(route=[dict(line=-0.5), dict(turn=200.0), dict(line=0.1)]))])
    t = FR.record_from(dict(stage="compile", reasons=["missing_card: route outside the measured family of loaded:box_stand/0.1 (|turn| 200 deg > measured max 180 deg)"]), plan, None, "box_stand")
    assert t["kind"] == "card_out_of_range" and t["plan_field"] == ["steps[0].args.route[1].turn"] and t["evidence"]["card_range"]["value"] == dict(turn_max=180.0)
    s = FR.record_from(dict(stage="compile", reasons=["missing_card: route outside the measured family of k (3 segments > measured max 2)"]), plan, None, "box_stand")
    assert s["kind"] == "card_out_of_range" and s["plan_field"] == ["steps[0].args.route"] and s["evidence"]["requested"]["value"] == 3.0


def test_schema_and_unknown_cases_keep_the_raw_text():
    s = FR.record_from(dict(stage="schema", reasons=["steps[2].args.dz: 0.9 outside [0, 0.5]"]), PLAN, None, "box_stand")
    assert s["kind"] == "schema" and s["stage"] == "schema" and s["plan_field"] == ["steps[2].args.dz"] and s["raw"] == ["steps[2].args.dz: 0.9 outside [0, 0.5]"]
    o = FR.record_from(dict(stage="compile", reasons=["step 3 place(goal): the object centre (0.1, 0.2) is not over the support"]), PLAN, None, "box_stand")
    assert o["kind"] == "other" and o["plan_field"] == ["steps[3]"] and "not over the support" in o["raw"][0]
    h = FR.record_from(Rej("planner", ["hpp: boom"], PlanRefused("hpp: boom", reason="hpp_error", part="", detail="x")), PLAN, None, "box_stand")
    assert h["kind"] == "other" and h["raw"] == ["hpp: boom"]
    for r in (s, o, h):
        _check_shape(r)


def test_never_raises():
    for x in (None, 3, dict(), dict(stage="planner", reasons=None), Rej("planner", []), types.SimpleNamespace(stage="x", reasons=[1, 2])):
        r = FR.record_from(x, None, None, None)
        assert r["kind"] in FR.KINDS and r["version"] == 1 and r["summary"]
    assert FR.record_from_run(None)["kind"] == "other"


def test_run_records():
    rows = [dict(phase="static", name="P2/base_tip", ok=False, margin=-0.012, unit="m", guarantee_effective="sampled"), dict(phase="path", name="clear", ok=False, margin=-0.001, unit="m"),
            dict(phase="static", name="ok_row", ok=True, margin=0.2, unit="m")]
    r = FR.record_from_run(dict(outcome="refused", refusal=dict(code="static", why="base tip row refused"), rows=rows), PLAN, None, "box_stand")
    _check_shape(r)
    assert r["stage"] == "admission" and r["kind"] == "tip_margin" and r["evidence"]["binding_row"]["value"] == dict(name="P2/base_tip", margin=-0.012, limit=0.0) and r["plan_field"] == ["steps[2].args.route"]
    s = FR.record_from_run(dict(outcome="failed", refusal=dict(code=None, why="carry ran, outcome not_delivered"), rows=[]), PLAN, None, "box_stand")
    assert s["stage"] == "run" and s["kind"] == "stop_during_run"
    p = FR.record_from_run(dict(outcome="refused", refusal=dict(code="pre_grasp_rows", why="x"), rows=[dict(name="pre/claw_load", ok=False, margin=-1.0)]), PLAN, None, "box_stand")
    assert p["stage"] == "pre_grasp_rows" and p["kind"] == "claw_load"


# ------------------------------------------------------------------------------------------------------------------------------ the feedback setting and the prompt
def test_feedback_setting():
    assert CFG.config().feedback == "text"
    with CFG.override(feedback="typed"):
        assert CFG.config().feedback == "typed"
    assert CFG.config().feedback == "text"
    with pytest.raises(ValueError):
        with CFG.override(feedback="images"):
            CFG.config()


TEXT_SHA256 = "6977a1c61114eedbb987013466d44ce327450b759ab7d5ac86fe84966c13b46f"    # rejection_prompt("pot", 2 attempts, scene_facts); 2026-12-15: the weigh residuals of the card come from the task's claw_guard file (was 8bad9e40... = the 11-09 poslift numbers, commit ca93635c)


def _attempts(records):
    from world_model.v2.proposer import mock as MK
    pl = dict(MK.fixture_plan_v3("pot"), status="ok", plan_id="abc123")
    rs = ["hpp_plan: P2 jumps between waypoints 1 and 2 (max arm joint change 0.001 rad vs median spacing 0.0001, x10 limit)", "reason=hpp_waypoint_jump", "part=P2"]
    a = [dict(plan=pl, reply="x", stage="planner", reasons=rs), dict(plan=None, reply="not json {", stage="schema", reasons=["reply is not JSON"])]
    if records:
        a[0]["record"] = FR.record_from(dict(stage="planner", reasons=rs), PLAN, None, "pot")
        a[1]["record"] = FR.record_from(dict(stage="schema", reasons=["reply is not JSON"]), PLAN, None, "pot")
    return a


def test_text_prompt_is_byte_identical():
    from world_model.v2.proposer import prompt as PR
    f = PR.scene_facts("pot", None)
    for with_records in (False, True):
        t = PR.rejection_prompt("pot", _attempts(with_records), f)
        assert hashlib.sha256(t.encode()).hexdigest() == TEXT_SHA256, with_records


def test_typed_prompt_carries_the_record_instead_of_the_reasons():
    from world_model.v2.proposer import prompt as PR
    f = PR.scene_facts("pot", None)
    text = PR.rejection_prompt("pot", _attempts(True), f)
    with CFG.override(feedback="typed"):
        typed = PR.rejection_prompt("pot", _attempts(True), f)
        bare = PR.rejection_prompt("pot", _attempts(False), f)
    assert bare == text                                                     # no record: the reason strings stay
    assert typed != text and "FAILURE RECORD" in typed and '"kind":"closed_chain_jump"' in typed and "the planned path jumps between waypoints 1 and 2" in typed
    assert "reason=hpp_waypoint_jump" not in typed.split("REJECTED PLAN 1")[1] and '"kind":"schema"' in typed
    assert "\"config\"" not in typed and "\"raw\"" not in typed


# ------------------------------------------------------------------------------------------------------------------------------ the planning loop stores the records
def test_plan_phase_stores_a_record_per_rejected_attempt(monkeypatch):
    from world_model.v2.proposer import schema as S
    from world_model.v2.runs.carry import geom_loop as GL
    r = object.__new__(GL._Run)
    r.task, r.i, r.g = "box_stand", 0, types.SimpleNamespace(spec="mock:x", cache_dir="/nowhere", offline=True, feedback="typed")
    r.rec = dict(plan=dict(final=None, plan_key=None, reasks=0))
    r.plan_bud, r.log, r.gs, r.answers, r.gw = types.SimpleNamespace(used=0), [], None, [], None
    seen = {}
    monkeypatch.setattr("world_model.v2.proposer.prompt.geo_facts", lambda task, gs, answers: dict(task=dict(supports=["counter"])))
    from world_model.v2.proposer import propose as PP
    r.PP, r.be = PP, None

    def reask(task, rejected, facts, spec, cache, offline, budget=None):
        seen["attempts"] = list(rejected)
        return dict(status="ok", plan_id="p2", steps=PLAN["steps"]), dict(request_hash="h", reply_text="r2", wall_s=0.0, cached=False)
    monkeypatch.setattr(PP, "reask_rejected", reask)
    monkeypatch.setattr(PP, "_finish", lambda *a, **k: (dict(status="plan_rejected", stage="schema", reasons=["bad"]), dict(reply_text="r1", request_hash="h1")))
    ref = PlanRefused("hpp: no_path in G1: time out", reason="hpp_no_path", part="G1", detail="time out", server_reason="no_path", refused_info=dict(solve_s=1.0, budget_s=1.0))
    calls = []

    def geo_check(plan):
        calls.append(plan["plan_id"])
        return "compiled"
    r.geo_check = geo_check
    d, acc, facts = r.plan_phase(dict(text="x", request_hash="h1", cached=False, wall_s=0.0), "prompt")
    assert acc == "compiled" and d["plan_id"] == "p2"
    att = r.rec["plan"]["rejected_attempts"]
    assert len(att) == 1 and att[0]["record"]["kind"] == "schema" and att[0]["reasons"] == ["bad"]
    assert seen["attempts"][0]["record"]["kind"] == "schema"
    # and a planner refusal in the chain
    r.rec = dict(plan=dict(final=None, plan_key=None, reasks=0))
    n = dict(k=0)

    def geo_check2(plan):
        n["k"] += 1
        if n["k"] == 1:
            raise S.PlanRejected("planner", [str(ref), "reason=hpp_no_path", "part=G1"]) from ref
        return "compiled"
    r.geo_check = geo_check2
    monkeypatch.setattr(PP, "_finish", lambda *a, **k: (dict(status="ok", plan_id="p1", steps=PLAN["steps"]), dict(reply_text="r1", request_hash="h1")))
    r.plan_phase(dict(text="x", request_hash="h1", cached=False, wall_s=0.0), "prompt")
    rec0 = r.rec["plan"]["rejected_attempts"][0]["record"]
    assert rec0["kind"] == "no_path_timeout" and rec0["part"] == "G1" and rec0["stage"] == "planner"
