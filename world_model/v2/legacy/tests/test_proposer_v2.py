"""schema v2 tests moved out of tests/sim/test_proposer.py (tasks-yaml Phase 2): they test the v2 reply validator, now world_model/v2/legacy/proposer/schema_v2.py.
PYTHONPATH=. python -m pytest -q world_model/v2/legacy/tests/test_proposer_v2.py -p no:cacheprovider"""
import copy

import pytest

from world_model.v2.legacy.proposer import schema_v2 as V2
from world_model.v2.proposer import compile as PC
from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import prompt as PR
from world_model.v2.proposer import schema as S

TASKS = ("box", "tray6", "pot")
BEHIND = ("tray6_behind", "box_behind")
ALL_V2 = TASKS + BEHIND


def sup2(task):
    return tuple(PR.task_spec(task)["supports"])


def bad2(task, mut, plan=None):
    d = copy.deepcopy(plan if plan is not None else MK.fixture_plan(task))
    mut(d)
    with pytest.raises(S.PlanRejected) as e:
        V2.validate_v2(d, task, sup2(task))
    assert e.value.stage == "schema"
    return e.value.reasons


@pytest.mark.parametrize("task", ALL_V2)
def test_v2_fixture_validates(task):
    d = MK.fixture_plan(task)
    assert set(d) == set(V2.V2_KEYS) and "belief" not in d
    tp = V2.validate_v2(d, task, sup2(task))
    assert tp.schema == "v2" and tp.belief == {} and tp.probes == ["weigh"]
    assert [p["id"] for p in tp.phenomena if "measure" in p["handle"]] == ["PH1"]
    td = tp.to_dict()
    assert set(td) == {"status", "task", "phenomena", "probes", "steps", "recoveries", "fallback"}
    assert V2.reply_of_v2(dict(td, plan_id="x")) == dict({k: td[k] for k in V2.V2_KEYS}, probes=[{"skill": q} for q in td["probes"]])      # reply format: probes are objects (round trip fixed 11-09)
    skills = [s.call.skill for s in tp.steps]
    assert skills == (["lift", "base_move", "place", "release"] if task in BEHIND else ["lift", "move", "place", "release"])


def test_v2_every_bad_reply_class_is_rejected_with_its_reason():
    t = "tray6"
    assert any("belief: not part of this format" in r for r in bad2(t, lambda d: d.update(belief=dict(fill_total_kg=[0, 1]))))
    assert any("covers: not part of this format" in r for r in bad2(t, lambda d: d["recoveries"]["0"][0].update(covers=dict(x=[1, 2]))))
    assert any("unknown phenomenon 'PH9'" in r for r in bad2(t, lambda d: d["phenomena"][0].update(id="PH9")))
    assert any("duplicate phenomenon 'PH1'" in r for r in bad2(t, lambda d: d["phenomena"].append(copy.deepcopy(d["phenomena"][0]))))
    assert any("does not measure 'PH2'" in r for r in bad2(t, lambda d: d["phenomena"][1].update(handle=dict(measure="weigh"))))
    assert any("unknown skill 'tap'" in r for r in bad2(t, lambda d: d["phenomena"][0].update(handle=dict(measure="tap"))))
    assert any("not built" in r for r in bad2(t, lambda d: d["phenomena"][1].update(handle=dict(measure="hold_moment"))))
    assert any("no phenomenon names it" in r for r in bad2(t, lambda d: d["phenomena"][0].update(handle=dict(unmeasurable="skip"))))            # probe without a handle
    assert any("is not in probes" in r for r in bad2(t, lambda d: d.update(probes=[])))                                                       # handle without a probe
    assert any("listed twice" in r for r in bad2(t, lambda d: d["probes"].append(dict(skill="weigh"))))
    assert any("not a built measuring skill" in r for r in bad2(t, lambda d: d["probes"].append(dict(skill="shake_listen"))))
    assert any("exactly one of" in r for r in bad2(t, lambda d: d["phenomena"][0].update(handle=dict(measure="weigh", unmeasurable="x"))))
    assert any("missing keys" in r for r in bad2(t, lambda d: d.pop("probes")))
    assert any("unknown keys" in r for r in bad2(t, lambda d: d["phenomena"][0].update(mass_kg=3)))
    assert any("a number (3.2)" in r for r in bad2(t, lambda d: d["phenomena"][0].update(handle=dict(unmeasurable=3.2))))
    assert any("numbers are allowed only in step args" in r for r in bad2(t, lambda d: d["fallback"][0].update(args=dict(t=1))))
    assert any("missing keys ['name']" in r for r in bad2(t, lambda d: d["phenomena"].append(dict(id="NEW", why="w", handle=dict(unmeasurable="u")))))
    assert any("name" in r and "unknown keys" in r for r in bad2(t, lambda d: d["phenomena"][0].update(name="x")))                          # name only on NEW
    assert any("must be a non-empty string" in r for r in bad2(t, lambda d: d["phenomena"][0].update(why="x" * 401)))
    assert any("unknown skill 'teleport'" in r for r in bad2(t, lambda d: d["steps"].__setitem__(1, dict(skill="teleport", args={}, why="x"))))     # step rules unchanged
    assert any("needs at least one recovery" in r for r in bad2(t, lambda d: d["recoveries"].pop("1")))


def test_v2_new_phenomenon_is_accepted_and_recorded():
    d = MK.fixture_plan_v2("box", "new_phenomenon")
    tp = V2.validate_v2(d, "box", sup2("box"))
    new = [p for p in tp.phenomena if p["id"] == "NEW"]
    assert len(new) == 1 and new[0]["name"] == "contents shift" and "unmeasurable" in new[0]["handle"]
    # omitted PH1 and no probe is a valid reply (PH1 then sits on its fallback)
    tp = V2.validate_v2(MK.fixture_plan_v2("box", "omit_ph1"), "box", sup2("box"))
    assert tp.probes == [] and all(p["id"] != "PH1" for p in tp.phenomena)
    # 'unmeasurable' for a phenomenon that has a built skill is accepted and recorded
    d = MK.fixture_plan("box")
    d["phenomena"][0]["handle"] = dict(unmeasurable="I do not trust it")
    d["probes"] = []
    assert V2.validate_v2(d, "box", sup2("box")).phenomena[0]["handle"] == dict(unmeasurable="I do not trust it")


def test_v2_compile_accepts_a_v2_plan_dict():
    plan = dict(MK.fixture_plan("tray6"), status="ok", task="tray6")
    with pytest.raises(S.PlanRejected) as e:                       # compile validates through schema.validate: a v1/v2 plan dict is refused, naming the legacy validator
        PC.compile_plan(plan, "tray6", build=False)
    assert "legacy/proposer/schema_v2" in " ".join(e.value.reasons)
