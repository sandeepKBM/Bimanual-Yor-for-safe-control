"""D1 + D3 gate (11-20): look-ahead record in the executor and the call-back channel.  SIMULATION ONLY, CPU, no model, no network, no subprocess.
   PYTHONPATH=. python -m pytest -q world_model/v2/stack/tests/test_escalation_gate.py
The executor block is tested through `_lookahead_record` with a fake episode (the full run_segments needs physics); see the report for what is not covered."""
import copy
import json
import subprocess
from types import SimpleNamespace

import pytest

from world_model.v2.stack import executor as EX
from world_model.v2.stack import theta as TH
from world_model.v2.stack.proposer import escalate as ES
from world_model.v2.stack.proposer import mock as MK
from world_model.v2.stack.proposer import propose as PP

TASK = "box"


@pytest.fixture(autouse=True)
def _no_subprocess(monkeypatch):
    """a spawned `claude` / `codex` (or any) process fails the test."""
    def boom(*a, **k):
        raise AssertionError(f"subprocess spawned: {a[:1]}")
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setenv("BIMANUAL_NO_NETWORK", "1")


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    p, rec = PP.propose(TASK, backend_spec="mock:fixture", cache_dir=str(tmp_path_factory.mktemp("plan_cache")))
    assert p["status"] == "ok", p
    return p


STATE = dict(step=1, phase="hold", q_note="at rest")
EVID = dict(trigger="future_uncovered", step=2, why="the reading leaves the admitted set")


def chan(tmp_path, plan, spec="mock:callback:5.0", budget=None, **kw):
    return ES.Channel(TASK, spec, str(tmp_path / "cb_cache"), False, budget or PP.RequestBudget(4), plan=plan, **kw)


# ---------------------------------------------------------------- D1: executor record
def box(lo, hi):
    return TH.ThetaSet.box(m=(lo, hi))


def _adm(step):
    A, B = box(1.0, 2.0), box(1.5, 3.0)
    return TH.Admission(step, "A", A, {0.0: [("A", A), ("B", B)], 0.25: [("B", B)], 0.5: [("A", A), ("B", B)]}, box(0.0, 1.2), [], [])


def _world(escalate=None, where="nominal"):
    plan_ = SimpleNamespace(segments=[SimpleNamespace(mode=m) for m in ("lift", "move", "place", "release")])
    certs = {1: dict(admitted=True, admission=_adm(1).to_json()), 2: dict(admitted=True, admission=_adm(2).to_json())}
    ep = SimpleNamespace(k=500)
    events = []
    rt = dict(seg="lift", ix=0, where=where, t_branch=0.0, events=events)
    handles = {} if escalate is None else dict(escalate=escalate)
    return ep, plan_, certs, rt, events, handles


class _Rec:
    def __init__(self):
        self.calls = []

    def notify(self, kind, t_sim, ctx):
        self.calls.append((kind, t_sim, ctx))


def test_event_logged_run_continues():
    th = box(1.2, 1.8)                                         # uncovered at t = 0.25 of steps 1 and 2
    results = []
    for esc in (None, _Rec()):
        ep, plan_, certs, rt, events, handles = _world(esc)
        before = copy.deepcopy((plan_.segments[0].mode, certs, th.to_json()))
        rec = {}
        la = EX._lookahead_record(ep, rt, plan_, certs, 0, th, rec, handles)
        assert copy.deepcopy((plan_.segments[0].mode, certs, th.to_json())) == before        # nothing of the run's inputs changes
        assert [x["step"] for x in la] == [1, 2] and all(x["status"] == "uncovered" for x in la)     # the release step has no table and is not listed
        assert rec["lookahead"][0]["from_step"] == 0 and rec["lookahead"][0]["steps"] == la
        assert [e["kind"] for e in events] == ["future_uncovered"] and events[0]["step"] == 1      # the FIRST uncovered step
        assert not any(e.get("certified") is False for e in events)                               # not counted as an uncertified event
        results.append((rec, events, esc))
    assert results[0][0] == results[1][0] and results[0][1] == results[1][1]                       # same record with and without a handle: no behaviour change
    (kind, t_sim, ctx), = results[1][2].calls
    assert kind == "future_uncovered" and t_sim == pytest.approx(500 * EX.CR.DT) and ctx["step"] == 1 and "why" in ctx and ctx["theta"] is th
    # a covered future step: record, no event, no notify
    ep, plan_, certs, rt, events, handles = _world(_Rec())
    rec = {}
    EX._lookahead_record(ep, rt, plan_, certs, 0, box(1.6, 1.9), rec, handles)
    assert events == [] and handles["escalate"].calls == [] and [x["status"] for x in rec["lookahead"][0]["steps"]] == ["switch", "switch"]


def test_no_send_in_family():
    ep, plan_, certs, rt, events, handles = _world(_Rec(), where="family")
    EX._lookahead_record(ep, rt, plan_, certs, 0, box(1.2, 1.8), {}, handles)
    assert handles["escalate"].calls == []                                                       # never from a family / counterfactual run
    ep, plan_, certs, rt, events, handles = _world(_Rec(), where="nominal")
    EX._lookahead_record(ep, rt, plan_, certs, 0, box(1.2, 1.8), {}, handles)
    assert len(handles["escalate"].calls) == 1


# ---------------------------------------------------------------- D3: channel
def test_ready_respects_latency(tmp_path, plan):
    ch = chan(tmp_path, plan, "mock:callback:5.0")
    p = ch.send(100.0, STATE, EVID, 2)
    assert p.status == "ok" and p.latency_s == pytest.approx(5.0) and p.t_ready == pytest.approx(105.0) and p.plan["status"] == "ok"
    assert ch.ready(100.0) is None and ch.ready(104.99) is None
    got = ch.ready(105.0)
    assert got is p and got.adopt_step == 2
    assert ch.ready(500.0) is None                                                               # delivered once
    r, = ch.record()
    assert [k in r for k in ES.RECORD_KEYS] == [True] * len(ES.RECORD_KEYS)
    assert r["t_send"] == 100.0 and r["t_ready"] == pytest.approx(105.0) and r["plan_id"] == p.plan["plan_id"] and r["request_hash"]


def test_cap_reached_no_call(tmp_path, plan):
    inner = MK.MockCallback(1.0)
    ch = ES.Channel(TASK, "mock:callback", None, False, PP.RequestBudget(1), plan=plan, vlm=inner)
    assert ch.send(0.0, STATE, EVID, 2) is not None
    assert ch.send(10.0, STATE, EVID, 2) is None
    assert inner.calls == 1                                                                      # the second send made no request
    rr = ch.record()
    assert [r["status"] for r in rr] == ["ok", "skipped"] and rr[1]["callback_skipped"] == "request_cap"


def test_replay_by_sequence_and_prompt_match(tmp_path, plan):
    live = chan(tmp_path, plan, "mock:callback:7.5")
    live.send(10.0, STATE, EVID, 2)
    live.send(30.0, dict(STATE, step=2), EVID, 3)
    rec = live.record()
    rec[1]["latency_s"] = 3.0                                                                    # a different stored latency for entry 1
    rp = ES.Channel(TASK, "mock:callback:7.5", None, True, PP.RequestBudget(4), replay=rec, plan=plan)
    p0 = rp.send(11.0, STATE, EVID, 2)                                                           # same prompt as entry 0
    p1 = rp.send(31.0, dict(STATE, step=99), EVID, 3)                                            # a different prompt than entry 1
    assert p0.prompt_match is True and p1.prompt_match is False
    assert p0.latency_s == pytest.approx(7.5) and p1.latency_s == pytest.approx(3.0)             # by sequence index, the stored latency
    assert p0.t_ready == pytest.approx(18.5) and p1.t_ready == pytest.approx(34.0)
    assert p0.plan["plan_id"] == rec[0]["plan_id"] and p1.status == "ok"
    assert [r["prompt_match"] for r in rp.record()] == [True, False]
    assert rp.ready(33.9) is p0 and rp.ready(33.9) is None and rp.ready(34.0) is p1


def test_replay_without_latency_fails_closed(tmp_path, plan):
    live = chan(tmp_path, plan, "mock:callback:2.0")
    live.send(0.0, STATE, EVID, 2)
    rec = live.record()
    rec[0]["latency_s"] = None
    rp = ES.Channel(TASK, "mock:callback:2.0", None, True, PP.RequestBudget(4), replay=rec, plan=plan)
    p = rp.send(0.0, STATE, EVID, 2)
    assert p.status == "error" and p.plan is None and p.t_ready is None
    assert rp.ready(1e9) is None                                                                 # never arrives
    # a replay with fewer entries than sends fails closed too
    p2 = rp.send(1.0, STATE, EVID, 2)
    assert p2.status == "error" and rp.ready(1e9) is None


class _Raises(MK.MockCallback):
    def __init__(self, exc):
        super().__init__(0.0)
        self.exc = exc

    def ask(self, *a, **k):
        raise self.exc


def test_error_and_timeout_recorded(tmp_path, plan):
    ch = ES.Channel(TASK, "mock:callback", None, False, PP.RequestBudget(4), plan=plan, vlm=_Raises(RuntimeError("boom")), timeout_s=60.0)
    p = ch.send(0.0, STATE, EVID, 2)
    assert p.status == "error" and p.plan is None and "boom" in " ".join(p.record["reasons"])
    ch = ES.Channel(TASK, "mock:callback", None, False, PP.RequestBudget(4), plan=plan, vlm=_Raises(subprocess.TimeoutExpired("claude", 60.0)), timeout_s=60.0)
    p = ch.send(5.0, STATE, EVID, 2)
    assert p.status == "timeout" and p.plan is None and p.latency_s == 60.0 and p.t_ready == pytest.approx(65.0)
    assert ch.ready(64.0) is None and ch.ready(65.0) is p
    assert ch.record()[0]["status"] == "timeout"
    # a reply that fails validation is refused, never repaired
    class Bad(MK.MockCallback):
        def ask(self, *a, **k):
            return dict(texts=["not json"], seconds=1.0, wall_s=1.0, cached=False, backend="x")
    ch = ES.Channel(TASK, "mock:callback", None, False, PP.RequestBudget(4), plan=plan, vlm=Bad())
    p = ch.send(0.0, STATE, EVID, 2)
    assert p.status == "refused" and p.plan is None and p.latency_s == pytest.approx(1.0)


def test_no_network(tmp_path, plan):
    """offline replay of a real spec with an empty cache: a recorded miss, no subprocess (the autouse guard fails the test on any spawn); the default timeout constant is tagged."""
    assert ES.CALLBACK_TIMEOUT_S == 300.0
    ch = ES.Channel(TASK, "claude:claude-sonnet-5-5:high", str(tmp_path / "empty"), True, PP.RequestBudget(4), plan=plan)
    p = ch.send(0.0, STATE, EVID, 2)
    assert p.status == "error" and "not in the cache" in " ".join(p.record["reasons"])
    # a live spec is built only on send, and needs a cache dir; with BIMANUAL_NO_NETWORK=1 nothing here spawns
    ch2 = ES.Channel(TASK, "claude:claude-sonnet-5-5:high", None, False, PP.RequestBudget(4), plan=plan)
    p2 = ch2.send(0.0, STATE, EVID, 2)
    assert p2.status == "error" and p2.plan is None
    json.dumps(ch.record())


def test_no_network_env_forces_replay_only(tmp_path, monkeypatch):
    """owner gate (11-20): BIMANUAL_NO_NETWORK=1 makes a live-spec Channel replay-only even with offline=False (backend built by propose.make_backend)."""
    from world_model.v2.stack.proposer import escalate as ES, propose as PP
    monkeypatch.setenv("BIMANUAL_NO_NETWORK", "1")
    ch = ES.Channel("box_bookcase", "claude:claude-sonnet-5-5:high", cache_dir=str(tmp_path), offline=False, budget=PP.RequestBudget(4))
    be = ch._backend()
    assert type(be).__name__ == "CachedVLM" and be.mode == "ro" and type(be.inner).__name__ == "_ReplayOnly"
