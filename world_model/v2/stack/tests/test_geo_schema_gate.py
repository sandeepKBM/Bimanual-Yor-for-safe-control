"""stack/proposer/geo_schema.py (11-20, task C2): the geometry reply with model-query requests, the query / round caps, the answers block.  Pure (no physics)."""
import re

import pytest

from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import geo_schema as GS
from world_model.v2.proposer.propose import RequestBudget

Q_ARM = {"skill": "arm_room", "args": {"object_pose": {"x": 0.3, "y": -0.2, "yaw": 0.0}}}
Q_PATH = {"skill": "path_clear", "args": {"waypoints": [[0, -0.2, 0], [-0.3, -0.2, 0]], "carrying": True}}


def _reply(queries=None):
    d = MK.geo_reply("box_bookcase")
    if queries is not None:
        d["queries"] = queries
    return d


def test_reply_parses_with_queries():
    gs, probes, qs = GS.validate_geo_reply(_reply([Q_ARM, Q_PATH, {"query": "grasp_room", "side": "swap", "pitch_deg": 10}]))
    assert len(gs.entities) == 5 and len(probes) == 5 and [q["skill"] for q in qs] == ["arm_room", "path_clear", "grasp_room"]
    assert GS.validate_geo_reply(_reply())[2] == []


def test_query_cap():
    qs = [Q_ARM] * GS.MAX_QUERIES_PER_ROUND
    assert GS.check_caps(0, qs, RequestBudget(8))[0]
    ok, why = GS.check_caps(0, qs + [Q_ARM], RequestBudget(8))
    assert not ok and "query cap" in why


def test_round_cap_and_budget():
    assert GS.check_caps(GS.MAX_GEO_ROUNDS - 1, [Q_ARM], RequestBudget(8))[0]
    ok, why = GS.check_caps(GS.MAX_GEO_ROUNDS, [Q_ARM], RequestBudget(8))
    assert not ok and "round cap" in why
    b = RequestBudget(8)
    b.charge(8)
    ok, why = GS.check_caps(0, [Q_ARM], b)
    assert not ok and "budget" in why
    b = RequestBudget(8)
    b.charge(7)
    assert GS.check_caps(0, [Q_ARM], b)[0]
    assert GS.check_caps(0, [], b)[0] and GS.check_caps(0, [Q_ARM], None)[0]


@pytest.mark.parametrize("bad,frag", [
    ({"skill": "teleport", "args": {}}, "unknown skill"),
    ({"skill": "arm_room", "args": {}}, "missing arguments"),
    ({"skill": "arm_room", "args": {"object_pose": "here"}}, "object_pose"),
    ({"skill": "arm_room", "args": {"object_pose": [0, 0, 0], "speed": 1}}, "unknown arguments"),
    ({"skill": "path_clear", "args": {"waypoints": [[0, 0, 0]], "carrying": "yes"}}, "carrying"),
    ({"skill": "grasp_room", "args": {"side": "left"}}, "side"),
    ("arm_room", "not an object")])
def test_unknown_skill_rejected(bad, frag):
    with pytest.raises(ValueError, match=frag):
        GS.validate_geo_reply(_reply([bad]))


def test_answers_block_has_no_advice_words():
    answers = [
        dict(query=Q_ARM, status="limit", n_members=3, n_ok=2, min_margin=0.123456, clear_min_m=0.004287, pair=["a", "b"], guarantee="model", set_guarantee="sampled",
             why="right arm joint 7 over its limit by 0.2500 rad"),
        dict(query=Q_PATH, status="ok", min_dist_m=0.0312, clearance_min_m=0.005, guarantee="model", set_guarantee=None, why="min clearance 0.0312 m >= 0.005 m"),
        dict(query={"skill": "x"}, status="invalid", guarantee="model", set_guarantee=None, why="unknown query 'x'")]
    txt = GS.query_answers_block(answers)
    assert "Q1 arm_room" in txt and "status=limit" in txt and "0.1235" in txt and "joint 7" in txt
    assert not re.search(r"\b(should|try|best|prefer|avoid|recommend|consider)\b|e\.g\.|for example", txt, re.I)
    assert GS.query_answers_block([]) == ""
