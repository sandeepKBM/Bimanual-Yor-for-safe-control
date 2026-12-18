"""proposer/critic_schema.py: the critic's reply validator (actor-critic plan S3).  SIMULATION ONLY, CPU, no network.

  an edit to a limit / a clearance / a budget / the skill / the why text -> rejected; recoveries[i] (the first recovery of step i) is editable with a recovery skill name
  a number the digest does not hold (text or why) -> rejected; a number the digest holds (also in mm / deg, or rounded as written) -> passes
  a value outside the plan schema range -> rejected; a good edit -> passes
  a closed `kind`; evidence_refs must resolve; unknown reply keys -> rejected
  what_if only from the closed list, with arguments; what_if without edits = a tool request; ignored in the final round
PYTHONPATH=. python -m pytest -q world_model/v2/tests/fast/test_critic_schema.py"""
import copy
import json

import pytest

from world_model.v2.proposer import critic_schema as CS
from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import schema as S

TASK, SUPPORTS = "box_stand", ("counter", "counter2")


def _plan():
    tp = S.validate(MK.fixture_plan_v3(TASK, "fixture", "counter2"), TASK, SUPPORTS)
    d = tp.to_dict()
    d.update(task=TASK, plan_id=S.plan_id(d))
    return d


def _digest(plan=None):
    plan = plan or _plan()
    rec = dict(stage="planner", part="P1", kind="clearance_below_min", summary="the base drive passes the counter edge", plan_field=["steps[2].args.route[0].line"],
               evidence=dict(binding_row=dict(name="base_sweep", margin=-0.012, limit=0.005), requested=dict(value=0.5, unit="m", tag="MODEL"), card_range=dict(value=[0.0, 0.96], unit="m", tag="MEASURED")),
               raw=["base sweep 12.0 mm too close"])
    return dict(task="box_stand", constraints=dict(plan_format=S.vocabulary(SUPPORTS, base=True, grasp=True)), plan=dict(S.reply_of(plan), plan_id=plan["plan_id"]), records=[rec], history=[],
                scene_digest=dict(box_height_m=0.31), reach_map=None, what_if_answers=[], images=["/x/w03/top.png"])


def _reply(**kw):
    r = dict(diagnosis=dict(kind="clearance_below_min", evidence_refs=["records[0].evidence.binding_row"], text="the sweep clears the edge by -0.012 m, the limit is 0.005 m"), what_if=[],
             edits=[dict(field="steps[2].args.route[0].line", value=-0.45, why="drive back a little less")], do_not_retry=[], confidence=0.6)
    r.update(kw)
    return r


def _v(reply, digest=None, plan=None, final=False):
    plan = plan or _plan()
    return CS.validate_critic_reply(reply, digest or _digest(plan), plan, TASK, SUPPORTS, final=final)


def test_a_good_edit_passes():
    v = _v(_reply())
    assert v.ok and v.kind == "advice", v.errors
    assert v.advice["edits"] == [dict(field="steps[2].args.route[0].line", value=-0.45, why="drive back a little less")]
    assert v.n_numbers == 2


@pytest.mark.parametrize("field", ["limits.clearance_min", "card_range", "budget.actor", "steps[2].skill", "steps[2].why", "recoveries.2", "fallback[0].skill", "steps[2].args.clearance_m",
                                   "steps[2].args.route[0].margin", "steps[0].args.side.x"])
def test_an_edit_outside_the_plan_step_arguments_is_rejected(field):
    v = _v(_reply(edits=[dict(field=field, value=0.0, why="smaller")]))
    assert not v.ok and v.advice is None and any("edits[0]" in e for e in v.errors), v.errors


def _plan_recoveries():
    d = _plan()
    return {k: [r["skill"] for r in v] for k, v in S.reply_of(d)["recoveries"].items()}


def test_a_recovery_edit_passes_and_is_applied():
    plan = _plan()
    old = _plan_recoveries()["1"][0]
    new = next(x for x in S.RECOVERY_SKILLS if x != old)
    v = _v(_reply(edits=[dict(field="recoveries[1]", value=new, why="one recovery for the steps of one carry part")]), plan=plan)
    assert v.ok, v.errors
    assert v.advice["edits"] == [dict(field="recoveries[1]", value=new, why="one recovery for the steps of one carry part")]
    out, err = CS.apply_edits(plan, v.advice["edits"])
    assert err is None and S.reply_of(out)["recoveries"]["1"][0]["skill"] == new and plan["recoveries"]["1"][0]["skill"] == old      # the input is untouched
    assert CS._get(S.reply_of(out), "recoveries[1]") == new
    assert [r["skill"] for r in S.reply_of(out)["recoveries"]["1"][1:]] == [r["skill"] for r in S.reply_of(plan)["recoveries"]["1"][1:]]    # alternatives stay


def test_a_recovery_edit_that_is_a_no_op_is_dropped_with_a_warning():
    old = _plan_recoveries()["1"][0]
    v = _v(_reply(edits=[dict(field="recoveries[1]", value=old, why="same")]))
    assert v.ok and v.advice["edits"] == [] and any("no-op" in w for w in v.warnings)


@pytest.mark.parametrize("value", ["hover", "", 3, None, ["hold"], {"skill": "hold"}])
def test_a_recovery_edit_needs_a_known_recovery_skill_name(value):
    v = _v(_reply(edits=[dict(field="recoveries[1]", value=value, why="x")]))
    assert not v.ok and any("recovery skill name" in e for e in v.errors), v.errors


def test_a_recovery_edit_names_an_existing_step():
    v = _v(_reply(edits=[dict(field="recoveries[40]", value="hold", why="x")]))
    assert not v.ok and any("no step 40" in e for e in v.errors), v.errors
    assert CS.apply_edits(_plan(), [dict(field="recoveries[40]", value="hold", why="w")])[0] is None


def test_a_recovery_do_not_retry_field_is_a_known_field():
    v = _v(_reply(do_not_retry=[dict(field="recoveries[1]", value="hold")]))
    assert v.ok, v.errors


def test_an_edit_to_a_limit_says_so():
    v = _v(_reply(edits=[dict(field="limits.clearance_min", value=0.0, why="smaller")]))
    assert any("limit, bound, clearance, card, budget or margin" in e for e in v.errors)


def test_an_invented_number_in_the_diagnosis_is_rejected():
    v = _v(_reply(diagnosis=dict(kind="clearance_below_min", evidence_refs=[], text="the arm stops 0.37 m short")))
    assert not v.ok and any("0.37" in e and "diagnosis.text" in e for e in v.errors)


def test_an_invented_number_in_an_edit_why_is_rejected():
    v = _v(_reply(edits=[dict(field="steps[2].args.route[0].line", value=-0.45, why="the box is 0.77 m wide")]))
    assert not v.ok and any("edits[0].why" in e and "0.77" in e for e in v.errors)


def test_numbers_of_the_digest_pass_also_in_other_units_and_rounded_as_written():
    t = "the sweep is 12.0 mm too close (limit 5 mm); the card is 0.96 m = 96 cm; requested 0.5 m; margin -0.012 m, about -0.01 m"
    v = _v(_reply(diagnosis=dict(kind="clearance_below_min", evidence_refs=[], text=t)))
    assert v.ok, v.errors


def test_the_edit_value_may_be_quoted_in_its_own_why_and_small_integers_are_free():
    v = _v(_reply(edits=[dict(field="steps[2].args.route[0].line", value=-0.45, why="step 2: drive -0.45 m instead")]))
    assert v.ok, v.errors


def test_plan_ids_and_step_names_are_not_numbers():
    pid = "0123456789ab"
    d = _digest()
    d["history"] = [dict(plan_id=pid, record=None)]
    v = _v(_reply(diagnosis=dict(kind="other", evidence_refs=[], text=f"plan {pid} failed like P1 at steps[2] in w03"), do_not_retry=[pid]), digest=d)
    assert v.ok, v.errors


def test_a_value_outside_the_schema_range_is_rejected():
    v = _v(_reply(edits=[dict(field="steps[2].args.route[0].line", value=-2.5, why="drive far back")]))
    assert not v.ok and any("plan schema" in e for e in v.errors)
    v = _v(_reply(edits=[dict(field="steps[1].args.dz", value=0.5, why="lift high")]))
    assert not v.ok and any("plan schema" in e and "dz" in e for e in v.errors)


def test_an_enum_edit_is_checked_by_the_plan_schema():
    ok = _v(_reply(edits=[dict(field="steps[0].args.side", value="swap", why="the other arm leads")]))
    assert ok.ok, ok.errors
    bad = _v(_reply(edits=[dict(field="steps[0].args.side", value="both", why="both arms lead")]))
    assert not bad.ok and any("plan schema" in e for e in bad.errors)
    bad = _v(_reply(edits=[dict(field="steps[3].args.support", value="roof", why="put it up")]))
    assert not bad.ok


def test_an_edit_of_a_missing_step_or_argument_is_rejected():
    for f in ("steps[9].args.dz", "steps[1].args.dx", "steps[2].args.route[7].line", "steps[2].args.route[1].line"):     # route[1] is a turn segment
        v = _v(_reply(edits=[dict(field=f, value=0.1, why="x")]))
        assert not v.ok and any("edits[0]" in e for e in v.errors), (f, v.errors)


def test_no_op_and_duplicate_edits():
    cur = _plan()["steps"][2]["args"]["route"][0]["line"]
    v = _v(_reply(edits=[dict(field="steps[2].args.route[0].line", value=cur, why="same")]))
    assert v.ok and v.advice["edits"] == [] and any("no-op" in w for w in v.warnings)
    e = dict(field="steps[2].args.route[0].line", value=-0.45, why="a")
    assert not _v(_reply(edits=[e, dict(e, value=-0.4)])).ok


def test_kind_is_a_closed_vocabulary_and_refs_must_resolve():
    assert not _v(_reply(diagnosis=dict(kind="the arm is sad", evidence_refs=[], text="x"))).ok
    assert not _v(_reply(diagnosis=dict(kind="other", evidence_refs=["records[4].evidence"], text="x"))).ok
    assert _v(_reply(diagnosis=dict(kind="other", evidence_refs=["binding_row", "plan.steps[1]", "scene_digest.box_height_m"], text="x"))).ok


def test_unknown_keys_and_wrong_types_are_rejected():
    assert not _v(_reply(set_limit=dict(clearance_min=0.0))).ok
    assert not _v(_reply(confidence=1.5)).ok
    assert not _v("not a dict").ok
    r = _reply()
    del r["confidence"]
    assert not _v(r).ok
    assert not _v(_reply(edits="steps")).ok
    assert not _v(_reply(do_not_retry=[dict(field="limits.x", value=1)])).ok


def test_do_not_retry_numbers_must_be_in_the_digest():
    assert _v(_reply(do_not_retry=[dict(field="steps[2].args.route[0].line", value=0.5)])).ok          # 0.5 = the requested value of the record
    assert not _v(_reply(do_not_retry=[dict(field="steps[2].args.route[0].line", value=0.91)])).ok


def test_edits_on_a_rejected_attempt_without_a_plan_are_refused():
    v = CS.validate_critic_reply(_reply(), _digest(), dict(status="plan_rejected", stage="schema", reasons=["x"]), TASK, SUPPORTS)
    assert not v.ok and any("no valid plan" in e for e in v.errors)
    assert CS.validate_critic_reply(_reply(edits=[]), _digest(), None, TASK, SUPPORTS).ok


def test_what_if_is_a_tool_request_only_without_edits():
    wi = [dict(query="base_shift", dx=0.1, dy=0.0, dyaw=0.0), dict(query="roll_flip"), dict(query="lead_arm", args=dict(arm="left")), dict(query="approach_from", dir="front")]
    v = _v(_reply(edits=[], what_if=wi))
    assert v.ok and v.kind == "what_if" and [q["query"] for q in v.what_if] == ["base_shift", "roll_flip", "lead_arm", "approach_from"]
    assert v.what_if[2]["args"] == dict(arm="left")
    f = _v(_reply(edits=[], what_if=wi), final=True)
    assert f.ok and f.kind == "advice" and f.advice["what_if"] == [] and f.warnings
    both = _v(_reply(what_if=wi[:1]))
    assert both.ok and both.kind == "advice" and both.advice["edits"]


@pytest.mark.parametrize("q", [dict(query="teleport"), dict(query="base_shift", dx=0.1), dict(query="base_shift", dx=5.0, dy=0.0, dyaw=0.0), dict(query="base_shift", dx=0.1, dy=0.0, dyaw=float("nan")),
                               dict(query="lead_arm", arm="middle"), dict(query="roll_flip", extra=1)])
def test_a_bad_what_if_is_rejected(q):
    assert not _v(_reply(edits=[], what_if=[q])).ok


def test_the_validator_does_not_change_the_plan_or_the_digest():
    plan, dg = _plan(), _digest()
    p0, d0 = copy.deepcopy(plan), copy.deepcopy(dg)
    _v(_reply(), digest=dg, plan=plan)
    assert plan == p0 and dg == d0


def test_numbers_in_skips_image_paths_and_reads_strings():
    ns = CS.numbers_in(dict(images=["/a/w03/9.png"], raw=["gap 12.5 mm at G1"], x=[1, 2.5]))
    assert 12.5 in ns and 2.5 in ns and 3.0 not in ns and 9.0 not in ns


def test_a_number_printed_on_a_render_is_known():
    """the renders print code-computed numbers (render_failure's `overlay` lines, carried in the digest as render_overlays): quoting one is not an invented number; one not printed anywhere still is."""
    txt = "the top view shows min clearance counter: -7.0 mm (left_arm_link5 vs env/counter), robot at base (0.123, -0.456) m, yaw 12.5 deg"
    reply = _reply(diagnosis=dict(kind="clearance_below_min", evidence_refs=["records[0]"], text="the arm is 7.0 mm into the counter (-7 mm), the base is at yaw 12.5 deg"))
    assert not _v(reply).ok                                                        # no overlay in the digest: the numbers are not known
    dg = _digest()
    dg["render_overlays"] = [dict(label="top", lines=[txt])]
    v = _v(reply, digest=dg)
    assert v.ok, v.errors
    assert not _v(_reply(diagnosis=dict(kind="clearance_below_min", evidence_refs=["records[0]"], text="the arm is 9.3 mm into the counter")), digest=dg).ok     # not printed: rejected
    assert CS.numbers_in(dg)                                                        # and the digest hash / numbers walk reads the overlays


def test_the_claw_tilt_is_not_an_editable_plan_field_and_not_in_the_digest_or_the_format():
    plan = _plan()
    assert "pitch_deg" not in S.GRASP_STEP_SKILLS["grasp"] and "pitch_deg" not in S.vocabulary(SUPPORTS, base=True, grasp=True)["steps"]["grasp"]
    assert not any("pitch" in k for st in S.reply_of(plan)["steps"] for k in st["args"])              # a compiled plan's grasp args (pitch_deg 0 for the legacy path) are not in the reply format
    v = _v(_reply(edits=[dict(field="steps[0].args.pitch_deg", value=5.0, why="tilt the claw down a little")]))
    assert not v.ok and any("claw tilt" in e and "pitch_deg" in e for e in v.errors), v.errors
    v = _v(_reply(do_not_retry=[dict(field="steps[0].args.pitch_deg", value=5.0)]))
    assert not v.ok and any("claw tilt" in e for e in v.errors), v.errors
    assert CS.editable_plan_field("steps[0].args.roll_deg") and not CS.editable_plan_field("steps[0].args.pitch_deg")


def test_the_digest_drops_the_claw_tilt_from_the_plan_fields_of_a_record():
    from world_model.v2.proposer import critic as CR
    rec = dict(kind="ik_unreachable", plan_field=["steps[0].args.side", "steps[0].args.roll_deg", "steps[0].args.pitch_deg"])
    dg = CR.build_digest(task=TASK, constraints={}, plan=_plan(), records=[rec], history=[dict(plan_id="a" * 12, record=dict(rec))], scene_digest={})
    assert dg["records"][0]["plan_field"] == ["steps[0].args.side", "steps[0].args.roll_deg"] and dg["history"][0]["record"]["plan_field"] == ["steps[0].args.side", "steps[0].args.roll_deg"]
    assert rec["plan_field"][-1] == "steps[0].args.pitch_deg"                                              # the caller's record is not changed
