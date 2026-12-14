"""The plan phase of the geometry loop names the CAUSE of its last rejection (runs/carry/geom_loop._last_rejection), not the loop that gave up."""
from world_model.v2.runs.carry import geom_loop as GL

REPEATED = "the model returned an identical rejected reply 3 times"


def _of(stage, reasons, ref=None, code="proposer_error"):
    return GL._last_rejection(dict(stage=stage, reasons=reasons), ref, GL._planner_reason(reasons), code, REPEATED)


def test_a_missing_card_is_not_a_proposer_error():
    e = _of("compile", ["reason=missing_card", "box_stand: no MEASURED path deviation for loaded:box_stand/0.1"])
    assert e.code == "missing_card" and "loaded:box_stand/0.1" in e.why and "identical" not in e.why


def test_a_planner_refusal_keeps_its_own_name():
    e = _of("planner", ["reason=hpp_no_path", "x"], ref=("planner_refused", "part P3: no path"))
    assert (e.code, e.why, e.extra["planner_reason"]) == ("planner_refused", "part P3: no path", "hpp_no_path")


def test_a_bad_plan_is_the_proposers_and_says_why():
    e = _of("compile", ["step 3 place(counter2): the object centre is not over the support"])
    assert e.code == "proposer_error" and REPEATED in e.why and "not over the support" in e.why
    assert _of("schema", ["no steps"], code="request_cap").code == "request_cap"
