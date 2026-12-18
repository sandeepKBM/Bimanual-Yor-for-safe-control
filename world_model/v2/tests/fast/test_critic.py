"""proposer/critic.py: digest, prompts, the what-if rounds of `advise`, the actor's advice block, the stop-rule helpers, the mock critics.  No physics, no network (a live spec is never built here).
PYTHONPATH=. python -m pytest -q world_model/v2/tests/fast/test_critic.py"""
import json

import pytest

from world_model.v2.proposer import critic as CR
from world_model.v2.proposer import critic_schema as CS
from world_model.v2.proposer import propose as PP
from world_model.v2.tests.fast.test_critic_schema import _digest, _plan, SUPPORTS, TASK


def _advise(variant, budget=8, what_if_fn=None, rounds=CR.MAX_WHAT_IF_ROUNDS):
    dg = _digest()
    return CR.advise(backend=CR.make_backend(f"mock:critic:{variant}"), budget=PP.RequestBudget(budget), spec=f"mock:critic:{variant}", digest=dg, plan=_plan(), task=TASK, supports=SUPPORTS,
                     what_if_fn=what_if_fn or (lambda q: dict(query=q["query"], status="ok", verdict=True, evidence=dict(clearance_m=0.031), guarantee="sampled")), images=["/x/top.png"],
                     max_what_if_rounds=rounds), dg


def test_fixed_critic_gives_valid_advice_in_one_request():
    out, dg = _advise("fixed")
    assert out["end"] == "advice" and out["requests"] == 1 and out["advice"]["edits"][0]["field"].startswith("steps[2].args.route[0]") and out["digest_sha"] == CS.digest_sha(dg)
    assert out["model"] == "scripted" and out["prompt_version"] == CR.CRITIC_PROMPT_VERSION and out["wall_s"] is not None


def test_what_if_round_answers_go_into_the_next_digest_and_may_be_quoted():
    seen = []

    def fn(q):
        seen.append(q)
        return dict(query=q["query"], status="ok", verdict=True, evidence=dict(clearance_m=0.031), guarantee="sampled")
    out, _ = _advise("whatif", what_if_fn=fn)
    assert out["end"] == "advice" and out["requests"] == 2 and seen == [dict(query="base_shift", args=dict(dx=0.1, dy=0.0, dyaw=0.0))]
    assert out["what_ifs"][0]["evidence"]["clearance_m"] == 0.031 and out["what_ifs"][0]["args"]["dx"] == 0.1
    assert CS.resolve_ref(dict(what_if_answers=out["what_ifs"]), "what_if_answers[0].evidence.clearance_m")


def test_a_what_if_tool_that_raises_is_an_answer_not_a_crash():
    def boom(q):
        raise RuntimeError("no hold pose")
    out, _ = _advise("whatif", what_if_fn=boom)
    assert out["end"] == "advice" and out["what_ifs"][0]["status"] == "invalid" and "no hold pose" in out["what_ifs"][0]["why"]


def test_with_no_what_if_round_left_the_critic_must_advise():
    out, _ = _advise("whatif", rounds=0)                                   # the mock asks base_shift only when it is not the last round: here it advises at once
    assert out["end"] == "advice" and out["requests"] == 1 and out["what_ifs"] == []


def test_the_critic_budget_ends_a_what_if_chain_without_advice():
    out, _ = _advise("whatif", budget=1)
    assert out["end"] == "budget" and out["advice"] is None and out["requests"] == 1 and out["rounds"][-1]["ok"] is False


@pytest.mark.parametrize("variant,end", [("invalid", "invalid"), ("invented", "invalid"), ("garbage", "parse")])
def test_a_bad_reply_is_asked_again_once_and_a_second_one_ends_the_critic(variant, end):
    out, _ = _advise(variant)
    assert out["end"] == end and out["advice"] is None and out["requests"] == 2 and out["retries"] == 1 and out["validation"]["ok"] is False and out["validation"]["errors"]
    assert [r["retry"] for r in out["rounds"]] == [False, True]


def test_the_retry_carries_the_validator_errors_and_can_end_in_advice():
    out, _ = _advise("retry")                                              # invented number first, valid once the prompt carries the errors
    assert out["end"] == "advice" and out["requests"] == 2 and out["retries"] == 1 and out["advice"]["edits"]
    assert out["rounds"][0]["validation"]["ok"] is False and out["rounds"][1]["validation"]["ok"] is True and out["rounds"][1]["retry"] is True


class _Scripted(CR.MockCritic):
    """replies one scripted text per request; records the prompts."""
    def __init__(self, texts):
        super().__init__("fixed")
        self.texts, self.prompts = list(texts), []

    def ask(self, text, images=(), system=None, max_new_tokens=512, temperature=0.0, n=1):
        self.calls += 1
        self.prompts.append(text)
        return dict(texts=[self.texts.pop(0)] * n, seconds=0.0, wall_s=0.0, cached=False, backend=self.name)


def _scripted(texts, budget=8):
    be = _Scripted(texts)
    dg = _digest()
    out = CR.advise(backend=be, budget=PP.RequestBudget(budget), spec="mock:critic:fixed", digest=dg, plan=_plan(), task=TASK, supports=SUPPORTS, what_if_fn=lambda q: dict(query=q["query"], status="ok"),
                    images=[])
    return out, be


def _good():
    return json.dumps(CR.MockCritic("fixed")._fixed(_digest()))


def test_a_too_long_diagnosis_is_re_asked_with_the_validator_error_and_the_second_reply_is_used():
    r = json.loads(_good())
    long_ = dict(r, diagnosis=dict(r["diagnosis"], text="x" * (CS.MAX_TEXT + 1)))
    out, be = _scripted([json.dumps(long_), json.dumps(r)])
    assert out["end"] == "advice" and out["requests"] == 2 and out["advice"] is not None
    assert CR.REJECTED_MARK not in be.prompts[0] and CR.REJECTED_MARK in be.prompts[1]
    assert "diagnosis.text" in be.prompts[1] and str(CS.MAX_TEXT) in be.prompts[1] and CR.DIGEST_MARK in be.prompts[1]


def test_two_invalid_replies_in_a_row_end_the_critic_and_a_valid_one_between_them_resets_the_count():
    r = json.loads(_good())
    bad = json.dumps(dict(r, diagnosis=dict(r["diagnosis"], text="x" * (CS.MAX_TEXT + 1))))
    out, _ = _scripted([bad, bad, _good()])
    assert out["end"] == "invalid" and out["requests"] == 2 and out["advice"] is None
    ask = json.dumps(dict(r, what_if=[dict(query="base_shift", dx=0.1, dy=0.0, dyaw=0.0)], edits=[], diagnosis=dict(r["diagnosis"], text="need an answer")))
    out, _ = _scripted([bad, ask, bad, _good()])                           # invalid, what_if (valid), invalid, valid: never two in a row
    assert out["end"] == "advice" and out["requests"] == 4 and out["retries"] == 2


def test_the_retry_is_charged_to_the_critic_budget():
    r = json.loads(_good())
    bad = json.dumps(dict(r, diagnosis=dict(r["diagnosis"], text="x" * (CS.MAX_TEXT + 1))))
    out, _ = _scripted([bad, _good()], budget=1)
    assert out["end"] == "budget" and out["advice"] is None and out["requests"] == 1


def test_the_prompts_say_who_decides_and_what_may_change():
    s = CR.CRITIC_SYSTEM
    for t in ("They decide", "you cannot change them", "steps[i].args.<arg>", "recoveries[i]", "closed list", "ONE JSON object", "do_not_retry"):
        assert t in s, t
    assert all(k in s for k in CS.KINDS) and all(q in s for q in CS.WHAT_IF_QUERIES)
    p = CR.round_prompt(_digest(), 0, 2)
    assert p.startswith("CRITIC ROUND 1") and CR.DIGEST_MARK in p and p.endswith(CR.RETURN_MARK) and "2 rounds left" in p
    assert "LAST round" in CR.round_prompt(_digest(), 2, 2)


def test_the_digest_has_the_contract_keys_and_the_plan_id():
    plan = _plan()
    dg = CR.build_digest(task=TASK, constraints={}, plan=plan, records=[dict(kind="other")], history=[], scene_digest={}, images=["/a.png"])
    assert set(dg) == {"task", "constraints", "plan", "records", "history", "scene_digest", "reach_map", "what_if_answers", "images", "render_overlays"} and dg["plan"]["plan_id"] == plan["plan_id"]
    assert CR.build_digest(task=TASK, constraints={}, plan=dict(status="plan_rejected"), records=[], history=[], scene_digest={})["plan"]["plan_id"] is None
    json.dumps(dg)


def test_actor_block_shows_the_record_without_the_config_and_the_advice_with_old_and_new_values():
    plan = _plan()
    adv = _advise("fixed")[0]["advice"]
    b = CR.actor_block(dict(stage="planner", kind="other", config=[0.0] * 18, raw=["x"]), adv, plan)
    assert "FAILURE RECORD" in b and "0.0, 0.0" not in b and "CRITIC ADVICE" in b and "-0.5 -> -0.4" in b and "confidence 0.50" in b
    assert "CRITIC ADVICE" not in CR.actor_block(dict(stage="planner"), None) and CR.actor_block(None, None) is None


def _bm(*ms, name="base_sweep", limit=0.005):
    return [None if m is None else dict(name=name, margin=m, limit=limit) for m in ms]


def test_binding_margin_reads_both_record_forms():
    assert CR.binding_margin(dict(evidence=dict(binding_row=dict(name="a", margin=-0.1, limit=0.0))))["margin"] == -0.1
    w = dict(evidence=dict(binding_row=dict(value=dict(name="a", margin=dict(value=-0.2), limit=dict(value=0.01)), unit="m", tag="MODEL")))
    assert CR.binding_margin(w) == dict(name="a", margin=-0.2, limit=0.01)
    assert CR.binding_margin(dict(evidence={})) is None and CR.binding_margin(None) is None


def test_stalled_needs_two_rejections_in_a_row_on_the_same_row_without_a_gain():
    assert CR.stalled(_bm(-0.02, -0.02, -0.021))
    assert CR.stalled(_bm(-0.01, -0.02, -0.03))                                    # getting worse is no gain
    assert not CR.stalled(_bm(-0.02, -0.02))                                       # one rejection without a gain is not two
    assert not CR.stalled(_bm(-0.02, -0.02, -0.012))                               # the last one gained
    assert not CR.stalled(_bm(-0.02, -0.012, -0.012))                              # the first gained
    assert not CR.stalled(_bm(-0.02, None, -0.03))                                 # no margin: never a stall
    assert not CR.stalled(_bm(-0.02, -0.02) + [dict(name="other_row", margin=-0.03, limit=0.0)])   # a different binding row is a change
    assert not CR.stalled(_bm(-0.02, -0.02, -0.0199))                              # +0.0001 > 1 % of the limit (0.00005): a gain


def test_repeated_plan():
    assert CR.repeated_plan("a", ["b", "a"]) and not CR.repeated_plan("a", ["b"]) and not CR.repeated_plan(None, [None])


def test_a_live_spec_needs_its_own_cache_dir_and_no_network_is_touched():
    with pytest.raises(ValueError):
        CR.make_backend("claude:claude-sonnet-5-5:high", None)
    with pytest.raises(ValueError):
        CR.MockCritic("nope")
    info = CR.backend_info("claude:claude-opus-5-5:high")
    assert info["model"] == "claude-opus-5-5" and info["reasoning"] == "high"
