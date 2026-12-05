"""last_json: the LAST top-level JSON object; a reply cut at the token cap is no answer."""
import json

import pytest

from world_model.v2.core.reply_json import last_json, last_json_or_reason
from world_model.v2.planners.house.pick import planner as PL
from world_model.v2.proposer import schema as S
from world_model.v2.proposer.vlm import contents_eval as CE
from world_model.v2.proposer.vlm import spec_eval as SE

CUT = '{"total_mass_kg": 1.2, "parts": {"cup": {"m": [1, 2]}}, "p_cover": '


def test_cut_reply_is_none():
    assert last_json(CUT) is None
    assert last_json_or_reason(CUT) == (None, "cut at the token cap")
    assert last_json('{"a": 1} {"b": "x') is None


def test_nested_outer_object():
    d = {"a": 1, "n": {"b": {"c": [1, {"d": 2}]}}}
    assert last_json("ok " + json.dumps(d)) == d


def test_two_objects_last():
    assert last_json('{"a": 1} text {"a": 2}') == {"a": 2}


def test_brace_inside_string():
    assert last_json('{"why": "a } b { c"}') == {"why": "a } b { c"}
    assert last_json('{"x": 1} {"why": "unbalanced { in text"}') == {"why": "unbalanced { in text"}


def test_prose_around_json():
    assert last_json('Sure! ```json\n{"a": 3}\n``` hope that helps.') == {"a": 3}
    assert last_json('draft {oops} final {"a": 4}') == {"a": 4}
    assert last_json_or_reason("no json") == (None, "no JSON object")
    assert last_json_or_reason("") == (None, "no JSON object")


def test_finish_length():
    assert last_json('{"a": 1}', finish="length") is None
    assert last_json('{"a": 1}', finish="stop") == {"a": 1}


def test_think_blocks_ignored():
    assert last_json('<think>{"a": 0}</think>{"a": 5}') == {"a": 5}


def test_parser_parse_reply_cut():
    with pytest.raises(S.PlanRejected) as e:
        S.parse_reply(CUT)
    assert e.value.stage == "parse" and e.value.reasons == ["reply cut at the token cap (no answer)"]


def test_parser_contents_eval_cut():
    assert CE.parse_last_json(CUT) is None


def test_parser_spec_eval_cut():
    assert SE.extract_json(CUT) is None
    assert SE.extract_json('{"a": 1}', finish="length") is None


def test_parser_pick_planner():
    cut = '{"arms": 1, "arm": "left", "why": "x", "mass_kg": ['
    assert PL.parse_vlm_plan(cut) is None
    assert PL.parse_vlm_plan('{"arms": 1, "arm": "left", "why": "a } b"}')["arm"] == "left"
    # last object lacks the arm key: no fallback to the earlier one
    assert PL.parse_vlm_plan('{"arms": 1, "arm": "left"} then {"note": "x"}') is None
