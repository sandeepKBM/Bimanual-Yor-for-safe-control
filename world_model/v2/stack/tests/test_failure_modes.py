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

from world_model.v2.stack.checks import kinds as KD
from world_model.v2.stack.proposer import mock as MK
from world_model.v2.stack.proposer import prompt as PR
from world_model.v2.stack.proposer import schema as S
from world_model.v2.stack.skills import catalog as CAT
from world_model.v2.stack.tests.test_skill_cards_gate import ADVICE_RE

SUPPORTS = {"box": ("counter", "shelf"), "tray2": ("counter", "shelf"), "tray4": ("counter", "shelf"), "tray6": ("counter", "shelf"), "pot": ("counter", "shelf"),
            "tray6_behind": ("counter", "counter2"), "box_behind": ("counter", "counter2"), "box_bookcase": ("counter", "bookcase_l1")}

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
