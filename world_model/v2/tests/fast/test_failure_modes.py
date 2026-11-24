"""Schema v3 (USER 11-22): failure_modes replace phenomena.  SIMULATION ONLY, CPU, no network.
  test_kind_of_*            kind_of on every row name of the owner's appendix table and on the NON_FAILURE names
  test_kinds_*              KINDS shape; the kinds card equals KINDS, passes the advice lint, reaches the scene facts and the plan prompt
  test_v3_valid_*           the mock fixtures of every task validate as v3 and give a TaskPlan with `phenomena` = phenomena_of(failure_modes)
  test_v3_invalid_*         unknown kind, probe that measures no depends_on id, missing recovery id, no_row / NEW without name, duplicate id, ...
  test_phenomena_roundtrip  v2 fixture -> v3 (mock) -> phenomena_of == the v2 phenomena list, for every task and variant
  test_v2_still_parses      a v2 reply validates as before; reply_of keeps the format of the plan dict
PYTHONPATH=. python -m pytest -q world_model/v2/stack/tests/test_failure_modes.py"""
import copy
import json
import re

import pytest

from world_model.v2.checks import kinds as KD
from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import prompt as PR
from world_model.v2.proposer import schema as S
from world_model.v2.proposer.skills import catalog as CAT
from world_model.v2.tests.sim.test_skill_cards_gate import ADVICE_RE

SUPPORTS = {"box": ("counter", "shelf"), "tray2": ("counter", "shelf"), "tray4": ("counter", "shelf"), "tray6": ("counter", "shelf"), "pot": ("counter", "shelf"),
            "tray6_behind": ("counter", "counter2"), "box_behind": ("counter", "counter2"), "box_bookcase": ("counter", "bookcase_l1"), "box_bookcase_v2": ("counter", "bookcase_l1")}

APPENDIX = {      # the owner's appendix table (docs/status/failure_modes_plan_2026-11-22.md): kind -> row names
    "arm_torque": ["torque_payload", "rest_payload", "base_torque", "base_stop.torque", "base_stop.landing_hold", "stop", "hold_after_stop", "retrace", "advance", "decel_to_target",
                   "hold_poses", "torque_payload[move]", "stop/hold_after_stop"],
    "claw_force": ["claw_dynamic", "claw_payload"],
    "base_tip": ["base_tip", "pre_base_tip_unloaded", "base_stop.tip"],
    "open_content": ["open_content", "base_open_content", "base_stop.open_content", "open_content[move]"],
    "object_tilt": ["obj_tilt"],
    "support": ["support_dest", "landing[hold]", "landing[set_down]", "landing.not_supported", "base_stop.goal_support"],
    "collision": ["collision", "base_sweep", "base_sweep_pre", "pre_base_sweep", "base_stop.continuation", "approach_clearance", "roof_clearance", "base_height"],
    "joint_limits": ["joint_pos", "joint_speed", "retreat_speed"],
    "reach": ["reach", "unreachable", "grasp_unreachable", "disconnected", "fk", "no in-limit solution", "approach_standoff", "approach_via", "approach_rrt", "retreat"],
    "closed_chain": ["closed_chain"],
    "grasp": ["grasp_capture", "grasp_approach", "grasp_hold"],
    "base_stop": ["base_stop.in_route", "base_stop.at_rest", "base_stop.recovery", "base_stop.next_step"],
    "recovery": ["dynamic", "dynamic[0.5]", "R_K", "R_K[goal]", "not_executable"],
    "base_route": ["base_route_form", "base_route_range", "base_plan"],
    "timing": ["toppra"],
    "goal": ["goal", "plan_shape"],
}


def _v3(task="box", variant="fixture"):
    return MK.fixture_plan_v3(task, variant)


def _bad(d, task="box"):
    with pytest.raises(S.PlanRejected) as ei:
        S.validate(d, task, SUPPORTS[task])
    assert ei.value.stage == "schema"
    return " | ".join(ei.value.reasons)


# ----------------------------------------------------------------------------------------------------------------------- kinds
def test_kind_of_every_appendix_name():
    assert set(APPENDIX) == set(KD.KINDS)
    for kind, names in APPENDIX.items():
        for n in names:
            assert KD.kind_of(n) == kind, (n, KD.kind_of(n), kind)


def test_kind_of_exact_before_prefix_and_non_failure():
    assert KD.kind_of("base_stop.tip") == "base_tip" and KD.kind_of("base_stop.unknown_suffix") == "base_stop"
    for n in KD.NON_FAILURE:
        assert KD.kind_of(n) is None, n
    for n in ("rule1:coverage", "tray6:theta_t", "coverage", "U", "R", "", None, "zzz_unknown_row"):
        assert KD.kind_of(n) is None, n
    assert KD.kind_of("prog/torque_payload[seg]") == "arm_torque"        # a merged row is read by its leaf


def test_kinds_shape():
    assert set(KD.KINDS) == set(APPENDIX) and KD.NO_ROW not in KD.KINDS
    for k, v in KD.KINDS.items():
        assert set(v) == {"checks", "unit", "source"} and all(isinstance(v[f], str) and v[f].strip() for f in v), k
        assert ".py" in v["source"], k
    assert KD.kind_ids() == tuple(KD.KINDS) + ("no_row",)


def test_kinds_card_equals_KINDS_and_has_no_advice():
    c = KD.card()
    assert list(c) == list(KD.KINDS) and all(c[k] == dict(checks=KD.KINDS[k]["checks"], unit=KD.KINDS[k]["unit"]) for k in c)
    prose = " ".join(v["checks"] + " " + v["unit"] for v in c.values())      # the kind ids (base_tip ...) are names, not prose
    assert not ADVICE_RE.search(prose), ADVICE_RE.search(prose)


def test_kinds_card_in_prompt():
    assert S.V3_KEYS[0] == "failure_modes" and S.reply_keys() == S.V3_KEYS
    assert PR.PROMPT_VERSION == "v3fm"
    for sysmsg in (PR.system(), PR.system("box_bookcase")):
        assert '"failure_modes"' in sysmsg and '"phenomena": [' not in sysmsg and "no_row" in sysmsg
    f = PR.scene_facts("box")
    assert f["failure_kinds"] == KD.card() and "robot" in f


# ----------------------------------------------------------------------------------------------------------------------- valid
@pytest.mark.parametrize("task", S.TASKS)
def test_v3_valid_fixture(task):
    tp = S.validate(_v3(task), task, SUPPORTS[task])
    assert tp.schema == "v3" and tp.probes == ["weigh"] and tp.failure_modes and tp.phenomena == S.phenomena_of(tp.failure_modes)
    d = tp.to_dict()
    assert d["phenomena"] == tp.phenomena and d["failure_modes"] == tp.failure_modes and set(S.V3_KEYS) <= set(d)
    r = S.reply_of(d)
    assert set(r) == set(S.V3_KEYS) and r["probes"] == [{"skill": "weigh"}]
    assert S.validate(r, task, SUPPORTS[task]).to_dict() == d                # the plan dict re-validates as a reply
    assert S.plan_id(d) == S.plan_id(S.validate(r, task, SUPPORTS[task]).to_dict())


def test_v3_valid_handles_and_geometry_depends_on():
    d = _v3()
    fms = d["failure_modes"]
    fms[1]["handle"] = dict(choice="the grasp side")
    fms[1]["depends_on"] = ["sx", "crate.cz"]
    fms[2]["handle"] = dict(recovery="0")
    fms[2]["depends_on"] = ["none"]
    fms[2]["steps"] = [0, 1]
    tp = S.validate(d, "box", SUPPORTS["box"])
    ph = {p["id"] for p in tp.phenomena}
    assert "PH2" not in ph                                                   # geometry-field / none dependencies give no phenomenon


def test_v3_valid_new_with_name_and_no_row():
    d = _v3("box", "new_phenomenon")
    tp = S.validate(d, "box", SUPPORTS["box"])
    new = [p for p in tp.phenomena if p["id"] == "NEW"]
    assert len(new) == 1 and new[0]["name"] == "contents shift" and "unmeasurable" in new[0]["handle"]


# ----------------------------------------------------------------------------------------------------------------------- invalid
def test_v3_invalid_unknown_kind():
    d = _v3()
    d["failure_modes"][0]["kind"] = "gravity"
    assert "unknown kind 'gravity'" in _bad(d)


def test_v3_invalid_probe_measures_no_depends_on():
    d = _v3()
    e = next(f for f in d["failure_modes"] if f["depends_on"] == ["PH2"])
    e["handle"] = dict(probe="weigh")                                        # weigh measures PH1 only
    assert "does not measure any of depends_on" in _bad(d)
    d = _v3()
    d["failure_modes"][0]["depends_on"] = ["none"]                           # probe handle with nothing it can measure
    assert "does not measure any of depends_on" in _bad(d)


def test_v3_invalid_probe_listing():
    d = _v3()
    d["probes"] = []
    assert "is the handle of" in _bad(d)
    d = _v3("box", "omit_ph1")
    d["probes"] = [dict(skill="weigh")]
    assert "no failure mode names it" in _bad(d)


def test_v3_invalid_missing_recovery_id():
    d = _v3()
    d["failure_modes"][1]["handle"] = dict(recovery="7")
    assert "not a key of recoveries" in _bad(d)


def test_v3_invalid_no_row_and_new_need_a_name():
    d = _v3()
    d["failure_modes"][1]["kind"] = "no_row"
    assert "name: required" in _bad(d)
    d = _v3("box", "new_phenomenon")
    for e in d["failure_modes"]:
        e.pop("name", None)
    assert "name: required" in _bad(d)
    d = _v3()
    d["failure_modes"][0]["name"] = "x"                                      # a name on a normal kind
    assert "name: only for" in _bad(d)


def test_v3_invalid_duplicate_id_and_other_fields():
    d = _v3()
    d["failure_modes"][1]["id"] = d["failure_modes"][0]["id"]
    assert "duplicate id" in _bad(d)
    d = _v3()
    d["failure_modes"][0]["steps"] = [99]
    assert "index outside" in _bad(d)
    d = _v3()
    d["failure_modes"][0]["steps"] = "some"
    assert "steps: must be" in _bad(d)
    d = _v3()
    d["failure_modes"][0]["depends_on"] = ["PH99"]
    assert "unknown value 'PH99'" in _bad(d)
    d = _v3()
    d["failure_modes"][1]["depends_on"] = ["none", "PH2"]
    assert "must be the only value" in _bad(d)
    d = _v3()
    d["failure_modes"][1]["handle"] = dict(choice="a", accept="b")
    assert "exactly one of" in _bad(d)
    d = _v3()
    d["failure_modes"][1]["why"] = "x" * (S.MAX_WHY + 1)
    assert "why: must be" in _bad(d)
    d = _v3()
    d["failure_modes"][0]["extra"] = 1
    assert "unknown keys" in _bad(d)


def test_v3_invalid_numbers_and_belief():
    d = _v3()
    d["failure_modes"][0]["why"] = "mass"
    d["failure_modes"][0]["handle"] = dict(accept="ok")
    d["failure_modes"][0]["depends_on"] = ["PH1", 3]
    assert "unknown value 3" in _bad(d)
    d = _v3("box", "numeric")
    assert "belief" in _bad(d)
    d = _v3("box", "wrong_skill")
    assert "does not measure any of depends_on" in _bad(d)


def test_v3_invalid_missing_key():
    d = _v3()
    del d["failure_modes"]
    assert "missing keys" in _bad(d)


# ----------------------------------------------------------------------------------------------------------------------- phenomena_of
@pytest.mark.parametrize("task", S.TASKS)
@pytest.mark.parametrize("variant", ["fixture", "omit_ph1", "new_phenomenon", "pregrasp"])
def test_phenomena_roundtrip(task, variant):
    if variant == "pregrasp" and task not in S.GRASP_TASKS:
        pytest.skip("grasp tasks only")
    v2 = MK.fixture_plan_v2(task, variant)
    tp = S.validate(MK.to_v3(v2), task, SUPPORTS[task])
    assert tp.phenomena == v2["phenomena"]                                   # ids, why, handles (and the NEW name), same order
    assert tp.to_dict()["phenomena"] == v2["phenomena"] and tp.probes == [q["skill"] for q in v2["probes"]]
    assert S.validate(v2, task, SUPPORTS[task]).phenomena == v2["phenomena"]  # the v2 reply itself still validates to the same list


def test_phenomena_of_shape_rules():
    ph = S.phenomena_of([
        dict(id="f1", kind="arm_torque", steps="all", why="mass", depends_on=["PH1", "PH2"], handle=dict(probe="weigh")),
        dict(id="f2", kind="object_tilt", steps=[1], why="com", depends_on=["PH2", "sx", "none"], handle=dict(choice="level L1")),
        dict(id="f3", kind="no_row", name="shift", steps="all", why="moves", depends_on=["NEW"], handle=dict(accept="not measurable")),
        dict(id="f4", kind="support", steps="all", why="again", depends_on=["PH1"], handle=dict(recovery="0"))])
    assert ph == [dict(id="PH1", why="mass", handle=dict(measure="weigh")),
                  dict(id="PH2", why="mass", handle=dict(unmeasurable="mass")),       # weigh does not measure PH2; the first entry's why (no accept / choice text there)
                  dict(id="NEW", name="shift", why="moves", handle=dict(unmeasurable="not measurable"))]
    assert S.phenomena_of([]) == [] and S.phenomena_of(None) == []


def test_v2_still_parses_and_reply_of_keeps_format():
    d = MK.fixture_plan_v2("box")
    tp = S.validate(d, "box", SUPPORTS["box"])
    assert tp.schema == "v2" and set(S.reply_of(tp.to_dict())) == set(S.V2_KEYS)
    assert S.reply_keys(tp.to_dict()) == S.V2_KEYS and S.reply_keys() == S.V3_KEYS


def test_mock_backend_replies_are_v3():
    be = MK.MockProposer("fixture")
    r = json.loads(be.ask("TASK_ID: box\nfoo")["texts"][0])
    assert "failure_modes" in r and "phenomena" not in r
    for kind in ("omit_ph1", "wrong_skill", "new_phenomenon", "numeric", "t2_reask"):
        r = json.loads(MK.MockProposer(kind).ask("TASK_ID: box\nfoo")["texts"][0])
        assert "failure_modes" in r and "phenomena" not in r, kind
    r = json.loads(MK.MockCallback().ask("TASK_ID: box\nfoo")["texts"][0])
    assert "failure_modes" in r


# ===== wave 2 (owner 11-23): grading (checks/grade.py), the row adapter (runs/carry/probe_select.normalized_rows), the re-ask evidence lines =====
#   test_grade_*              named_failed / missed / false_alarm / no_row / no_kind / unevaluated; worst row; matching by kind
#   test_normalized_rows_*    margin per row shape, sign against ok, unit from KINDS, support_dest taken once
#   test_reask_block_*        reask_evidence_block with / without named_failed; missed never shown
#   test_rejection_prompt_*   rejection_prompt named_failed argument; absent = text unchanged
from world_model.v2.checks import grade as GR  # noqa: E402


def g_row(name, ok, margin=None, step=None):
    k = KD.kind_of(name)
    return dict(name=name, kind=k, ok=ok, margin=margin, unit=KD.KINDS[k]["unit"] if k else None, step=step)


def g_fm(i, kind, handle=None, name=None):
    e = dict(id=i, kind=kind, steps="all", why="x", depends_on=["none"], handle=handle or {"accept": "r"})
    if name:
        e["name"] = name
    return e


def test_grade_named_failed_carries_margin_step_unit_handle():
    g = GR.grade([g_fm("f1", "claw_force", {"choice": "L2"})], [g_row("claw_dynamic", False, -3.1, step=4)])
    assert g["named_failed"] == [dict(id="f1", kind="claw_force", handle={"choice": "L2"}, row="claw_dynamic", step=4, margin=-3.1, unit=KD.KINDS["claw_force"]["unit"])]
    assert g["missed"] == g["false_alarm"] == g["no_row"] == []


def test_grade_missed_and_false_alarm():
    g = GR.grade([g_fm("f1", "base_tip")], [g_row("base_tip", True, 0.2), g_row("claw_payload", False, -1.0, step=2)])
    assert g["named_failed"] == []
    assert g["false_alarm"] == [dict(id="f1", kind="base_tip")]
    assert g["missed"] == [dict(kind="claw_force", row="claw_payload", step=2, margin=-1.0, unit=KD.KINDS["claw_force"]["unit"])]


def test_grade_no_row_no_kind_unevaluated():
    g = GR.grade([g_fm("f1", "no_row", name="slosh"), g_fm("f2", "grasp")], [g_row("planned_path", False), g_row("collision", True, 0.1)])
    assert g["no_row"] == [dict(id="f1", name="slosh")]
    assert g["no_kind"] == [dict(name="planned_path", ok=False)]            # counted, not dropped
    assert g["unevaluated"] == [dict(id="f2", kind="grasp")]
    assert g["named_failed"] == g["missed"] == g["false_alarm"] == []


def test_grade_worst_row_of_kind_and_none_ok_ignored():
    g = GR.grade([g_fm("f1", "collision")], [g_row("collision", False, -0.01, step=1), g_row("base_sweep", False, -0.05, step=3), g_row("approach_clearance", None),
                                             g_row("roof_clearance", False)])
    n = g["named_failed"][0]
    assert (n["row"], n["step"], n["margin"]) == ("base_sweep", 3, -0.05)    # lowest margin; a row without a number ranks last
    assert GR.grade([g_fm("f1", "collision")], [g_row("approach_clearance", None)])["unevaluated"]


def test_grade_matches_by_kind_not_row_and_empty_inputs():
    g = GR.grade([g_fm("f1", "arm_torque")], [g_row("rest_payload", False, -2.0)])
    assert g["named_failed"][0]["row"] == "rest_payload"
    e = GR.grade([], [])
    assert all(e[k] == [] for k in e)
    assert GR.grade(None, None)["named_failed"] == []


def test_named_failed_lines_form():
    nf = [dict(id="f1", kind="claw_force", handle={"choice": "L2"}, row="claw_dynamic", step=4, margin=-3.1, unit="N")]
    assert GR.named_failed_lines(nf) == ["you named claw_force at step 4; its handle (choice: L2) still fails by 3.1 N"]
    nf = [dict(id="f1", kind="support", handle={"accept": "ok"}, row="r", step=None, margin=None, unit=None)]
    assert GR.named_failed_lines(nf) == ["you named support; its handle (accept: ok) still fails"]


def test_normalized_rows_static_margins_and_sign():
    from world_model.v2.backends.carry import envelope as E
    from world_model.v2.runs.carry import probe_select as PS
    sup = dict(ok=False, margin_m=-0.004)
    st = dict(rows={"move": {"torque_payload": dict(ok=False, u_max=1.25), "open_content": dict(ok=True, a_plan=0.5, a_open=0.8), "support_dest": sup, "other": dict(ok=True)},
                    "release": {"support_dest": sup}})
    allr = PS.normalized_rows(st=st)
    rs = {r["name"]: r for r in allr}
    assert len([r for r in allr if r["name"] == "support_dest"]) == 1            # the shared row object is taken once
    assert rs["torque_payload"]["margin"] == pytest.approx(E.U_ADMIT - 1.25)
    assert rs["open_content"]["margin"] == pytest.approx(0.3)
    assert rs["support_dest"]["margin"] == -0.004
    assert rs["other"]["margin"] is None and rs["other"]["kind"] is None
    for n in ("torque_payload", "open_content", "support_dest"):
        assert rs[n]["ok"] == (rs[n]["margin"] >= 0), n                          # margin >= 0 passes
        assert rs[n]["step"] is None
        assert rs[n]["unit"] == KD.KINDS[rs[n]["kind"]]["unit"]


def test_normalized_rows_path_rule1_base():
    from world_model.v2.runs.carry import probe_select as PS
    prows = [dict(name="joint_pos", ok=True, margin=0.1, guarantee="proof"), dict(name="reach", ok=False, margin=-0.02, guarantee="proof"),
             dict(name="collision", ok=False, margin=None, guarantee="missing")]
    r1 = [dict(row="collision", step_index=3, distance_m=0.01, d_min_m=0.03)]
    rs = PS.normalized_rows(prows=prows, rule1=r1, base_why={"L1": ["base_tip: too tall", "base_sweep: hits"], "L2": ["base_tip: again"]})
    by = {(r["name"], r["step"]): r for r in rs}
    assert by[("joint_pos", None)]["ok"] is True and by[("joint_pos", None)]["margin"] >= 0
    assert by[("reach", None)]["ok"] is False and by[("reach", None)]["margin"] < 0
    assert by[("collision", None)]["ok"] is None                                  # a MISSING row is not evaluated
    c = by[("collision", 3)]
    assert c["ok"] is False and c["margin"] == pytest.approx(-0.02) and c["unit"] == KD.KINDS["collision"]["unit"]
    base = [r for r in rs if r["name"].startswith("base_")]
    assert sorted(r["name"] for r in base) == ["base_sweep", "base_tip"]          # one row per name
    assert all(r["ok"] is False and r["margin"] is None and r["step"] is None for r in base)


def test_normalized_rows_feed_grade_end_to_end():
    from world_model.v2.runs.carry import probe_select as PS
    g = GR.grade([g_fm("f1", "object_tilt")], PS.normalized_rows(prows=[dict(name="obj_tilt", ok=False, margin=-0.1, guarantee="sampled")]))
    assert g["named_failed"][0]["margin"] == -0.1


G_EV = dict(trigger="T2", readings=[], failing_rows=[dict(row="claw_dynamic[move]")])
G_NF = [dict(id="f1", kind="claw_force", handle={"choice": "L2"}, row="claw_dynamic", step=4, margin=-3.1, unit="N")]
G_LINE = "you named claw_force at step 4; its handle (choice: L2) still fails by 3.1 N"


def test_reask_block_with_and_without_named_failed():
    base = PR.reask_evidence_block(G_EV)
    withnf = PR.reask_evidence_block(dict(G_EV, named_failed=G_NF))
    assert G_LINE in withnf
    assert PR.NAMED_FAILED_HEAD not in base and "you named" not in base
    assert withnf == base.rstrip("\n") + "\n\n" + PR.NAMED_FAILED_HEAD + "\n" + G_LINE + "\n"          # nothing else changes (the block is appended)
    assert PR.reask_evidence_block(dict(G_EV, named_failed=[])) == base


def test_reask_block_never_shows_missed():
    t = PR.reask_evidence_block(dict(G_EV, named_failed=G_NF, missed=[dict(kind="base_tip", row="base_tip", step=1, margin=-1.0, unit="m")]))
    assert "base_tip" not in t


def test_rejection_prompt_named_failed_arg():
    att = [dict(plan=None, reply="x", stage="compile", reasons=["r1"])]
    plain = PR.rejection_prompt("box", att)
    assert PR.rejection_prompt("box", att, named_failed=None) == plain and PR.rejection_prompt("box", att, named_failed=[]) == plain
    t = PR.rejection_prompt("box", att, named_failed=G_NF)
    assert G_LINE in t and t.index("you named") < t.index("REJECTED PLAN 1")
    assert 'reasons: ["r1"]' in t                                                           # the checker's own reasons are unchanged
