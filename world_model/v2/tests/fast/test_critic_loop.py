"""the critic inside the plan loop (actor-critic plan S3 + S4): geom_loop._Run.plan_phase with feedback == "critic".  No physics, no network: the actor is a scripted backend, the critic is a
`mock:critic:*` spec, the checkers are a scripted `geo_check`.  The failure record is the STAND-IN of proposer/critic.stand_in_record (the S1 builder is on another branch); where a test needs a
margin it replaces `_Run.failure_record` with `_margin_records` (clearly named below).

  advice reaches the actor's re-ask (prefix); the record only when the advice is invalid; budgets counted apart; records written (rec["critic"]);
  stop rules: repeated plan id, 2 rejections without a gain in the binding margin, the critic budget; an attempt without a valid plan is not sent to the critic;
  feedback == "text" never touches the critic and keeps today's request text.
PYTHONPATH=. python -m pytest -q world_model/v2/tests/fast/test_critic_loop.py"""
import copy
import json
import types

import pytest

from world_model.v2.proposer import critic as CR
from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import prompt as PR
from world_model.v2.proposer import propose as PP
from world_model.v2.proposer import schema as S
from world_model.v2.proposer.house.lang.backend import Backend
from world_model.v2.runs.carry import geom_loop as GL

TASK, SUPPORTS = "box_stand", ("counter", "counter2")


def _reply(line=-0.5, dz=0.03):
    d = MK.fixture_plan_v3(TASK, "fixture", "counter2")
    d["steps"][2]["args"]["route"][0]["line"] = line
    d["steps"][1]["args"]["dz"] = dz
    return d


def _facts():
    return dict(task=dict(task=TASK, instruction="carry the crate to counter 2", supports=list(SUPPORTS), goal_support="counter2", start_support="counter"), robot=dict(reach_m=0.9),
                vocabulary=S.vocabulary(SUPPORTS, base=True, grasp=True), geometry=dict(entities=[]), query_answers="")


class ScriptedActor(Backend):
    """the actor's backend: replies = list of reply dicts (or strings), the last one repeats; .prompts = the request texts it saw."""
    name, model, reasoning = "scripted-actor", "scripted-actor", None

    def __init__(self, replies):
        self.replies, self.prompts, self.calls = list(replies), [], 0

    def ask(self, text, images=(), system=None, max_new_tokens=512, temperature=0.0, n=1):
        self.prompts.append(text)
        r = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return dict(texts=[r if isinstance(r, str) else json.dumps(r)] * n, seconds=0.0, wall_s=0.0, cached=False, backend=self.name)


def _margin_records(margins, limit=0.005):
    """STAND-IN used by the stall tests: a failure record per rejection whose binding row has the next margin of the list (what S1's record will carry in evidence.binding_row)."""
    it = iter(margins)

    def f(self, d, rej, last_ref, last_reason, record=None):
        m = next(it)
        return dict(stage=rej["stage"], part="P1", kind="clearance_below_min", summary="the drive passes the edge", plan_field=["steps[2].args.route[0].line"],
                    evidence=dict(binding_row=dict(name="base_sweep", margin=m, limit=limit)), raw=list(rej["reasons"]))
    return f


def _run(monkeypatch, tmp_path, actor_replies, rejections, critic="mock:critic:fixed", feedback="critic", plan_budget=8, critic_budget=8, first=None):
    """a _Run at the start of plan_phase.  rejections = [(stage, [reasons]) | None, ...]: the verdict of geo_check on the 1st, 2nd, ... plan; None = admitted."""
    from world_model.v2.proposer import critic as CRm
    r = object.__new__(GL._Run)
    r.task, r.i, r.PP = TASK, 3, PP
    r.g = GL.GeoCfg(spec="mock:actor", cache_dir=tmp_path / "llm_cache", task=TASK, out_dir=tmp_path, feedback=feedback, critic_spec=critic if feedback == "critic" else critic,
                    plan_budget=plan_budget, critic_budget=critic_budget)
    r.rec = dict(requests=dict(plan=dict(max=plan_budget, used=0, log=[])), plan=dict(final=None, reasks=0), assumptions=[])
    if feedback == "critic":
        r.rec["critic"] = dict(spec=critic, budget=dict(max=critic_budget, used=0), attempts=[], stop=None, info=None)
    r.log = r.rec["requests"]["plan"]["log"]
    r.plan_bud, r.critic_bud = PP.RequestBudget(plan_budget), PP.RequestBudget(critic_budget)
    r.critic_be, r.fail_records, r.margins = None, [], []
    r._digest, r._reach, r._reach_failed, r.overlays = None, None, False, {}
    r.answers, r.gs, r.gw, r.phase, r.be = [], None, None, "plan", None
    actor = ScriptedActor(actor_replies)
    monkeypatch.setattr(PP, "make_backend", lambda spec, cache_dir, offline=False, timeout_s=None: actor)
    monkeypatch.setattr(PR, "geo_facts", lambda task, gs, answers=None: _facts())
    script = list(rejections)
    seen = []

    def geo_check(plan):
        seen.append(plan.get("plan_id"))
        v = script.pop(0) if script else None
        if v is not None:
            raise S.PlanRejected(v[0], v[1])
        return types.SimpleNamespace(plan_id=plan.get("plan_id"))
    r.geo_check = geo_check
    r.checked = seen
    first = first if first is not None else json.dumps(_reply())
    return r, actor, dict(text=first, request_hash="h0", cached=False, wall_s=0.0)


def _go(r, first):
    return r.plan_phase(first, "FIRST PROMPT")


PLANNER = ("planner", ["hpp_no_path G1 no_path: time out", "reason=hpp_no_path"])


def test_advice_reaches_the_actor_and_the_budgets_are_counted_apart(monkeypatch, tmp_path):
    r, actor, first = _run(monkeypatch, tmp_path, [_reply(-0.45)], [PLANNER, None])
    pd, cp, facts = _go(r, first)
    assert cp.plan_id == pd["plan_id"] and r.plan_bud.used == 1 and r.critic_bud.used == 1
    p = actor.prompts[0]
    assert "FAILURE RECORD OF YOUR LAST PLAN" in p and "CRITIC ADVICE" in p and "it only advises, the checkers decide" in p
    assert "steps[2].args.route[0].line" in p and "-0.4" in p                                   # the edit: old -> new value shown
    assert p.index("CRITIC ADVICE") < p.index("REJECTED PLAN 1")                                # the prefix sits before the rejected plans
    c = r.rec["critic"]
    a = c["attempts"][0]
    assert a["end"] == "advice" and a["validation"]["ok"] and a["advice"]["edits"] and a["requests"] == 1 and a["digest_sha"] and a["rounds"][0]["reply_text"]
    assert c["info"]["model"] == "scripted" and c["budget"] == dict(max=8, used=1) and c["stop"] is None
    assert r.rec["requests"]["critic"] == dict(max=8, used=1)
    assert r.rec["plan"]["reasks"] == 1 and len(r.rec["plan"]["rejected_attempts"]) == 1


def test_a_what_if_round_costs_a_critic_request_not_an_actor_request(monkeypatch, tmp_path):
    r, actor, first = _run(monkeypatch, tmp_path, [_reply(-0.45)], [PLANNER, None], critic="mock:critic:whatif")
    _go(r, first)
    assert r.critic_bud.used == 2 and r.plan_bud.used == 1
    a = r.rec["critic"]["attempts"][0]
    assert a["requests"] == 2 and a["what_ifs"][0]["query"] == "base_shift" and a["what_ifs"][0]["args"]["dx"] == 0.1
    assert a["what_ifs"][0]["status"] == "refused" and a["what_ifs"][0]["guarantee"] is None     # the real S2 tool; this fast test has no world (gw None): an answer, not a crash
    assert a["end"] == "advice" and len(a["rounds"]) == 2


@pytest.mark.parametrize("variant", ["invalid", "invented", "garbage"])
def test_invalid_advice_is_dropped_and_logged_the_actor_gets_the_record_only(monkeypatch, tmp_path, variant):
    r, actor, first = _run(monkeypatch, tmp_path, [_reply(-0.45)], [PLANNER, None], critic=f"mock:critic:{variant}")
    _go(r, first)
    p = actor.prompts[0]
    assert "FAILURE RECORD OF YOUR LAST PLAN" in p and "CRITIC ADVICE" not in p
    a = r.rec["critic"]["attempts"][0]
    assert a["advice"] is None and a["validation"]["ok"] is False and a["validation"]["errors"] and a["end"] in ("invalid", "parse")
    assert r.critic_bud.used == 2 and r.plan_bud.used == 1                                       # the critic was asked once more with the validator's errors, then dropped


def test_a_repeated_plan_id_stops_the_loop(monkeypatch, tmp_path):
    same = _reply(-0.5)                                                                          # the actor writes the first plan again
    r, actor, first = _run(monkeypatch, tmp_path, [same, same], [PLANNER, PLANNER, PLANNER], first=json.dumps(same))
    with pytest.raises(GL._Refuse) as ei:
        _go(r, first)
    e = ei.value
    assert e.code == "critic_stop:repeated_plan" and "again" in e.why
    c = r.rec["critic"]
    assert c["stop"]["rule"] == "repeated_plan" and c["stop"]["attempt"] == 2
    assert r.critic_bud.used == 1 and r.plan_bud.used == 1                                       # the second rejection did not reach the critic and no third re-ask was made


def test_two_rejections_without_a_gain_in_the_binding_margin_stop_the_loop(monkeypatch, tmp_path):
    monkeypatch.setattr(GL._Run, "failure_record", _margin_records([-0.020, -0.020, -0.021]))
    r, actor, first = _run(monkeypatch, tmp_path, [_reply(-0.45), _reply(-0.4), _reply(-0.35)], [PLANNER] * 5)
    with pytest.raises(GL._Refuse) as ei:
        _go(r, first)
    assert ei.value.code == "critic_stop:stalled" and "without a gain" in ei.value.why
    assert r.rec["critic"]["stop"]["rule"] == "stalled" and r.rec["critic"]["stop"]["attempt"] == 3
    assert r.critic_bud.used == 2 and r.plan_bud.used == 2


def test_a_gain_in_the_margin_does_not_stop_the_loop(monkeypatch, tmp_path):
    monkeypatch.setattr(GL._Run, "failure_record", _margin_records([-0.020, -0.012, -0.006]))
    r, actor, first = _run(monkeypatch, tmp_path, [_reply(-0.45), _reply(-0.4), _reply(-0.35)], [PLANNER] * 3 + [None])
    pd, cp, _ = _go(r, first)
    assert r.critic_bud.used == 3 and r.plan_bud.used == 3 and r.rec["critic"]["stop"] is None


def test_the_critic_budget_ends_the_loop_with_request_cap_naming_the_critic(monkeypatch, tmp_path):
    r, actor, first = _run(monkeypatch, tmp_path, [_reply(-0.45), _reply(-0.4)], [PLANNER] * 4, critic="mock:critic:whatif", critic_budget=2)
    with pytest.raises(GL._Refuse) as ei:
        _go(r, first)                                                                            # attempt 1 uses the 2 critic requests (what-if + advice); attempt 2 finds none left
    e = ei.value
    assert e.code == "request_cap" and e.extra.get("which") == "critic" and "critic request cap" in e.why
    assert r.critic_bud.used == 2 and r.plan_bud.used == 1 and r.rec["critic"]["stop"]["rule"] == "critic_budget"


def test_the_actor_budget_is_its_own_and_unchanged(monkeypatch, tmp_path):
    monkeypatch.setattr(GL._Run, "failure_record", _margin_records([-0.02 + 0.004 * k for k in range(10)]))
    r, actor, first = _run(monkeypatch, tmp_path, [_reply(-0.45 + 0.01 * k) for k in range(10)], [PLANNER] * 12, plan_budget=3)
    with pytest.raises(GL._Refuse) as ei:
        _go(r, first)
    assert ei.value.code == "request_cap" and ei.value.extra.get("which") == "plan"
    assert r.plan_bud.used == 3 and r.critic_bud.used == 3                                       # a critic call was made before each of the 3 re-asks; the 4th rejection finds no actor request left: no critic call (2026-12-15)


def test_an_attempt_without_a_valid_plan_is_not_sent_to_the_critic(monkeypatch, tmp_path):
    r, actor, first = _run(monkeypatch, tmp_path, [_reply(-0.45)], [None], first="this is not json")
    _go(r, first)
    a = r.rec["critic"]["attempts"][0]
    assert "no valid plan" in a["skipped"] and r.critic_bud.used == 0
    assert "FAILURE RECORD OF YOUR LAST PLAN" in actor.prompts[0] and "CRITIC ADVICE" not in actor.prompts[0]


def test_text_mode_never_touches_the_critic_and_keeps_todays_request(monkeypatch, tmp_path):
    r, actor, first = _run(monkeypatch, tmp_path, [_reply(-0.45)], [PLANNER, None], feedback="text", critic="mock:critic:garbage")
    spy = []
    real = PP.reask_rejected
    monkeypatch.setattr(PP, "reask_rejected", lambda *a, **k: (spy.append(k), real(*a, **k))[1])
    pd, cp, _ = _go(r, first)
    assert "critic" not in r.rec and r.critic_bud.used == 0 and r.critic_be is None and r.fail_records == []
    assert "prefix" not in spy[0] and set(spy[0]) == {"budget"}
    assert "CRITIC" not in actor.prompts[0] and "FAILURE RECORD" not in actor.prompts[0]
    d = S.validate_reply(json.dumps(_reply()), TASK, SUPPORTS).to_dict()
    d.update(task=TASK, plan_id=S.plan_id(d))
    expect = PR.rejection_prompt(TASK, [dict(plan=d, reply=json.dumps(_reply()), stage=PLANNER[0], reasons=PLANNER[1])], _facts())
    assert actor.prompts[0] == expect


def test_feedback_modes_and_the_critic_spec_are_checked(tmp_path):
    from world_model.v2.proposer import propose as PPm
    rec = dict(requests=dict(plan=dict(log=[])))
    with pytest.raises(ValueError):
        GL._Run(TASK, 0, None, GL.GeoCfg(spec="mock:geo:ok", cache_dir=tmp_path, task=TASK, feedback="critic"), rec)
    with pytest.raises(ValueError):
        GL._Run(TASK, 0, None, GL.GeoCfg(spec="mock:geo:ok", cache_dir=tmp_path, task=TASK, feedback="debate"), rec)


def test_run3_geo_options(tmp_path):
    from world_model.v2.runs.carry import run3_geo as R3
    base = ["--task", "box_stand", "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit) as e:
        R3.main(base + ["--feedback", "critic"])
    assert "--critic-spec" in str(e.value)
    with pytest.raises(SystemExit) as e:
        R3.main(base + ["--critic-spec", "mock:critic:fixed"])
    assert "only with --feedback critic" in str(e.value)
    with pytest.raises(SystemExit) as e:
        R3.main(base + ["--feedback", "critic", "--critic-spec", "claude:claude-sonnet-5-5:high", "--procs", "2", "--worlds", "0-1"])
    assert "--procs 2 refused" in str(e.value)
    with pytest.raises(SystemExit):
        R3.main(base + ["--feedback", "debate"])
