"""proposer/schema_v4.py, prompt_v4.py, mock_v4.py (design step 8): strict v4 validation, ids only, hypotheses ordering-only, v3 still validates, mock:v4:oracle."""
import ast
import copy
import json
from pathlib import Path

import pytest

from world_model.v2.core import tasks as TK
from world_model.v2.core.config import override
from world_model.v2.core.types import RECOVERY_KINDS, Target
from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import mock_v4 as M4
from world_model.v2.proposer import prompt_v4 as P4
from world_model.v2.proposer import schema as S
from world_model.v2.proposer import schema_v4 as S4
from world_model.v2.proposer.schema import PlanRejected

V2 = Path(S.__file__).resolve().parents[1]
TASK = "box_bookcase"
SUP = ("counter", "bookcase_l1")


def _reply():
    return copy.deepcopy(M4.oracle_reply(TASK))


def _rejects(d, frag, **kw):
    with pytest.raises(PlanRejected) as e:
        S4.validate_v4(d, TASK, **kw)
    assert frag in "\n".join(e.value.reasons), e.value.reasons
    return e.value.reasons


def test_oracle_reply_validates_to_targets():
    p = S4.validate_v4(_reply(), TASK)
    assert [s.id for s in p.steps] == ["s1", "s2", "s3"]
    assert p.steps[0].target == Target("holding", obj="carried")
    assert p.steps[1].target == Target("on", obj="carried", support="goal_support", region="rg_centre", keep=("level",))
    assert p.steps[2].target == Target("released", obj="carried")
    assert p.recoveries["s2"][0] == Target("on", obj="carried", support="counter") and p.recoveries["s2"][1] == Target("hold_still")
    assert p.fallback == Target("hold_still") and p.roles["goal_support"] == "bookcase_l1_floor"
    assert all(t.kind in RECOVERY_KINDS for v in p.recoveries.values() for t in v)
    d = p.to_dict()
    back = {k: v for k, v in d.items() if k in S4.V4_KEYS}
    back["hypotheses"] = [{k: h[k] for k in ("about", "text", "use")} for h in d["hypotheses"]]
    q = S4.validate_v4(json.loads(json.dumps(back)), TASK)           # to_dict is reply-shaped: it validates again to the same targets
    assert q.steps == p.steps and q.recoveries == p.recoveries and q.fallback == p.fallback


def test_metre_value_where_an_id_belongs_is_rejected_with_its_path():
    d = _reply()
    d["steps"][1]["target"]["region"] = 0.35
    assert any(r.startswith("steps[1].target.region:") and "number" in r for r in _rejects(d, "steps[1].target.region"))
    d = _reply()
    d["steps"][0]["target"]["grasp"] = {"x": 0.1}
    _rejects(d, "steps[0].target.grasp")
    d = _reply()
    d["roles"]["carried"] = 3
    _rejects(d, "roles.carried")
    d = _reply()
    d["queries"][1]["args"]["obj"] = 0.5
    _rejects(d, "queries[1].args.obj: a number")
    d = _reply()
    d["recoveries"]["s2"][0]["target"] = {"on": "carried", "support": "counter", "region": 1.2}
    _rejects(d, "recoveries.s2[0].target.region")
    d = _reply()
    d["steps"][0]["target"] = {"holding": "carried", "dz": 0.1}
    _rejects(d, "unknown keys ['dz']")


def test_bad_shapes_rejected():
    d = _reply(); d["steps"][1]["target"]["on"] = "no_such_role"
    _rejects(d, "not a role")
    d = _reply(); d["steps"][0]["keep"] = ["fast"]
    _rejects(d, "steps[0].keep")
    d = _reply(); d["recoveries"]["s9"] = [dict(target="hold_still")]
    _rejects(d, "recoveries.s9: not a step id")
    d = _reply(); d["recoveries"]["s2"] = [dict(target={"released": "carried"})]
    _rejects(d, "kind 'released' not allowed here")
    d = _reply(); d["fallback"] = dict(target={"back_to": "s1"})
    _rejects(d, "fallback.target: kind 'back_to' not allowed")
    d = _reply(); d["recoveries"]["s1"] = [dict(target={"back_to": "s2"})]
    _rejects(d, "comes after")
    d = _reply(); d["steps"][2]["id"] = "s1"
    _rejects(d, "duplicate step id")
    d = _reply(); d["queries"] = [{"id": f"q{i}", "skill": "supports"} for i in range(7)]
    _rejects(d, "at most 6 per batch")
    d = _reply(); d["queries"][1]["args"]["support"] = {"from": "q9", "pick": "best"}
    _rejects(d, "not an earlier query id")
    d = _reply(); del d["roles"]
    _rejects(d, "missing keys ['roles']")
    d = _reply(); d["planner"] = "hpp"
    _rejects(d, "unknown keys ['planner']")
    d = _reply(); d["hypotheses"][0]["use"] = "narrow theta"
    _rejects(d, "hypotheses[0].use")
    d = _reply(); d["hypotheses"][0]["mass_kg"] = 2
    _rejects(d, "unknown keys")
    d = _reply(); d["roles"]["carried"] = "ghost"
    _rejects(d, "not an entity id", entities=[e["id"] for e in M4.ENTITIES])


def test_hypothesis_record_has_a_slot_for_its_reading():
    p = S4.validate_v4(_reply(), TASK)
    h = p.hypotheses[0]
    assert h.verdict is None and h.reading is None and set(h.to_dict()) == {"about", "text", "use", "verdict", "reading"}
    h2 = h.with_reading("contradicted", {"probe": "weigh", "guarantee": "sampled"})
    assert h2.verdict == "contradicted" and h2.reading["probe"] == "weigh" and h.verdict is None      # the record is not mutated
    with pytest.raises(ValueError):
        h.with_reading("maybe", {})
    assert [x["verdict"] for x in p.to_dict()["hypotheses"]] == [None, None]


def test_no_checker_imports_schema_v4_or_reads_hypotheses():
    offenders = []
    for f in sorted((V2 / "checks").rglob("*.py")):
        tree = ast.parse(f.read_text())
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and any(a.name in ("schema_v4", "mock_v4", "prompt_v4") or (n.module or "").endswith(("schema_v4", "mock_v4")) for a in n.names + [ast.alias(n.module or "")]):
                offenders.append(f"{f.name}:{n.lineno} import")
            if isinstance(n, ast.Import) and any(a.name.endswith("schema_v4") for a in n.names):
                offenders.append(f"{f.name}:{n.lineno} import")
            if isinstance(n, ast.Attribute) and n.attr == "hypotheses":
                offenders.append(f"{f.name}:{n.lineno} .hypotheses")
            if isinstance(n, ast.Constant) and n.value == "hypotheses":
                offenders.append(f"{f.name}:{n.lineno} 'hypotheses'")
    assert not offenders, offenders


def test_v3_reply_still_validates_through_the_old_path():
    d = MK.fixture_plan_v3(TASK)
    tp = S.validate(d, TASK, SUP)
    assert tp.schema == "v3"
    with override(proposer_schema="v3"):
        assert S.validate(d, TASK, SUP).schema == "v3"
    with override(proposer_schema="v4"):
        p = S.validate(_reply(), TASK)
        assert p.schema == "v4" and isinstance(p, S4.ProposalV4)
        with pytest.raises(PlanRejected):             # a v3 reply is not a v4 reply
            S.validate(d, TASK, SUP)


def test_mock_v4_oracle_backend_and_candidate_ids_from_the_stub_tools():
    from world_model.v2.proposer.propose import make_backend
    be = make_backend("mock:v4:oracle", None)
    text = P4.user_prompt_v4(TASK)
    out = be.ask(text)
    p = S4.validate_v4(json.loads(out["texts"][0]), TASK)
    assert out.get("oracle") is True
    tools = M4.stub_tools()
    cands = {c["id"] for c in tools["placements"]({})["candidates"]}
    assert p.steps[1].target.region in cands
    tools["placements"] = lambda a: dict(candidates=[dict(id="rg_other")], best="rg_other")      # the fixture follows the tool map, not constants
    assert S4.validate_v4(M4.oracle_reply(TASK, tools), TASK).steps[1].target.region == "rg_other"
    with pytest.raises(ValueError):
        M4.oracle_reply("tray6")


def test_prompt_v4_is_deterministic_and_reads_the_contract():
    a, b = P4.system_v4(TASK), P4.system_v4(TASK)
    assert a == b
    for w in ("holding", "hold_still", "back_to", "at most 6 queries", "ONE planning request", "best", "keep"):
        assert w in a
    u = P4.user_prompt_v4(TASK, goal="Put the crate in the lower compartment.", entities=list(M4.ENTITIES))
    assert u.startswith("TASK_ID: box_bookcase\nTASK: Put the crate in the lower compartment.") and u.endswith(P4.RETURN_MARK_V4)
    assert TK.task(TASK).goal_support in P4.user_prompt_v4(TASK)


def test_holding_with_a_grasp_field_is_rejected_with_its_path():          # contract v2, USER 2026-12-07: the planner computes the grasp
    d = _reply()
    d["steps"][0]["target"] = {"holding": "carried", "grasp": "same:180:0"}
    reasons = _rejects(d, "steps[0].target.grasp")
    assert any("holding" in r and "grasp" in r for r in reasons)


def test_steps_take_forward_kinds_only():
    for bad in ("hold_still", {"back_to": "s1"}):
        d = _reply()
        d["steps"][1]["target"] = bad
        _rejects(d, "steps[1].target")
    d = _reply()
    d["recoveries"]["s2"] = [dict(target="hold_still"), dict(target={"back_to": "s1"})]       # recoveries keep RECOVERY_KINDS
    S4.validate_v4(d, TASK)
    d = _reply()
    d["fallback"] = dict(target="hold_still")
    S4.validate_v4(d, TASK)
