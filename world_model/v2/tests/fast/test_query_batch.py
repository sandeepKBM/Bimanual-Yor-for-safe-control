"""proposer/query_batch.py (design step 2): references to earlier ids only, the per-batch cap, one charge per batch, a failed query stops the batch.  Pure."""
import pytest

from world_model.v2.core.types import MAX_QUERIES_PER_BATCH
from world_model.v2.proposer import query_batch as QB
from world_model.v2.proposer.propose import RequestBudget

CALLS = []


def _tools():
    CALLS.clear()

    def supports(a):
        CALLS.append(("supports", a))
        return dict(candidates=[dict(id="bookcase_l1"), dict(id="bookcase_l2")], best="bookcase_l1")

    def placements(a):
        CALLS.append(("placements", a))
        return dict(candidates=[dict(id="r_a"), dict(id="r_b")])

    def grasp_modes(a):
        CALLS.append(("grasp_modes", a))
        return dict(status="invalid", why="no such object")

    return dict(supports=supports, placements=placements, grasp_modes=grasp_modes)


Q1 = {"id": "q1", "skill": "supports"}
Q2 = {"id": "q2", "skill": "placements", "args": {"obj": "carried", "support": {"from": "q1", "pick": "best"}}}


def test_valid_batch_runs_in_order_and_resolves_references():
    t = _tools()
    r = QB.run_batch([Q1, Q2], t)
    assert r.ok and [a["id"] for a in r.answers] == ["q1", "q2"]
    assert CALLS[1] == ("placements", {"obj": "carried", "support": "bookcase_l1"})


def test_bad_reference_rejected():
    for bad in ({"from": "q9", "pick": "best"}, {"from": "q1"}, {"from": "q1", "pick": "best", "x": 1}):
        q = {"id": "q2", "skill": "placements", "args": {"support": bad}}
        with pytest.raises(ValueError, match=r"queries\[1\]\.args\.support"):
            QB.validate_batch([Q1, q], _tools().keys())


def test_forward_and_self_reference_rejected():
    fwd = {"id": "q1", "skill": "placements", "args": {"support": {"from": "q2", "pick": "best"}}}
    with pytest.raises(ValueError, match="not an earlier query id"):
        QB.validate_batch([fwd, {"id": "q2", "skill": "supports"}], _tools().keys())
    with pytest.raises(ValueError, match="not an earlier query id"):
        QB.validate_batch([{"id": "q1", "skill": "placements", "args": {"support": {"from": "q1", "pick": "best"}}}], _tools().keys())


def test_cap_is_the_contract_cap():
    ok = [{"id": f"q{i}", "skill": "supports"} for i in range(MAX_QUERIES_PER_BATCH)]
    QB.validate_batch(ok, _tools().keys())
    bad = ok + [{"id": "q_extra", "skill": "supports"}]
    assert len(bad) == 7
    with pytest.raises(ValueError, match="at most 6 per batch"):
        QB.validate_batch(bad, _tools().keys())
    with pytest.raises(ValueError):
        QB.run_batch(bad, _tools())
    assert CALLS == []                      # nothing ran


def test_duplicate_id_unknown_skill_and_number_rejected():
    with pytest.raises(ValueError, match="duplicate query id"):
        QB.validate_batch([Q1, Q1], _tools().keys())
    with pytest.raises(ValueError, match="unknown skill"):
        QB.validate_batch([{"id": "q1", "skill": "teleport"}], _tools().keys())
    with pytest.raises(ValueError, match=r"queries\[0\]\.args\.dx: a number"):
        QB.validate_batch([{"id": "q1", "skill": "supports", "args": {"dx": 0.1}}], _tools().keys())
    # v3 queries keep their numbers when ids_only is off
    QB.validate_batch([{"id": "q1", "skill": "supports", "args": {"object_pose": {"x": 0.3, "y": 0.0, "yaw": 0.0}}}], _tools().keys(), ids_only=False)


def test_batch_costs_one_request():
    b = RequestBudget(8)
    r = QB.run_batch([Q1, Q2, {"id": "q3", "skill": "supports"}], _tools(), budget=b)
    assert r.charge == 1 and b.used == 1
    b2 = RequestBudget(8)
    assert QB.run_batch([], _tools(), budget=b2).charge == 0 and b2.used == 0


def test_failed_query_stops_the_batch_there():
    t = _tools()
    batch = [Q1, {"id": "q2", "skill": "grasp_modes", "args": {"obj": "carried"}}, {"id": "q3", "skill": "supports"}]
    r = QB.run_batch(batch, t)
    assert not r.ok and [a["id"] for a in r.answers] == ["q1"]
    assert r.failure["id"] == "q2" and r.failure["index"] == 1 and "invalid" in r.failure["reason"]
    assert [c[0] for c in CALLS] == ["supports", "grasp_modes"]       # q3 never ran
    assert r.charge == 1


def test_unresolvable_pick_and_raising_tool_fail_the_query():
    t = _tools()
    q = {"id": "q2", "skill": "placements", "args": {"support": {"from": "q1", "pick": "nope"}}}
    r = QB.run_batch([Q1, q], t)
    assert r.failure["id"] == "q2" and "not a candidate" in r.failure["reason"]
    t["supports"] = lambda a: (_ for _ in ()).throw(RuntimeError("boom"))
    r = QB.run_batch([Q1], t)
    assert r.failure["reason"].startswith("RuntimeError") and r.answers == []
