"""D1 + D3 gate (11-20): look-ahead record in the executor and the call-back channel.  SIMULATION ONLY, CPU, no model, no network, no subprocess.
   PYTHONPATH=. python -m pytest -q world_model/v2/stack/tests/test_escalation_gate.py
The executor block is tested through `_lookahead_record` with a fake episode (the full run_segments needs physics); see the report for what is not covered."""
import copy
import json
import subprocess
from types import SimpleNamespace

import pytest

from world_model.v2.executor import executor as EX
from world_model.v2.checks import theta as TH
from world_model.v2.proposer import escalate as ES
from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import propose as PP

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
    from world_model.v2.proposer import propose as PP
    from world_model.v2.proposer import escalate as ES
    monkeypatch.setenv("BIMANUAL_NO_NETWORK", "1")
    ch = ES.Channel("box_bookcase", "claude:claude-sonnet-5-5:high", cache_dir=str(tmp_path), offline=False, budget=PP.RequestBudget(4))
    be = ch._backend()
    assert type(be).__name__ == "CachedVLM" and be.mode == "ro" and type(be.inner).__name__ == "_ReplayOnly"


# ================================================================================================================ D4 / D5a: the escalation hook in run_segments (fake episode, no physics)
# A FakeEp stands in for CarryEpisode: run_segments / the hook are exercised for real; stepping, certificates' physics and the replan pipeline are not (see the sim test at the end).
import socket                                                      # noqa: E402

from world_model.v2.nero.contents import runtime_rules as RR       # noqa: E402

DT = EX.CR.DT
SPEC = TH.ReadingSpec("claw_load", "mean", {"m": 1.0}, 0.0, 0.05, "ASSUMED", "test")


def _bx(lo, hi):
    return TH.ThetaSet.box(m=(lo, hi))


def _adm_s(step, a_hi, b_hi=None):
    """one admission: recovery A verified on [1, a_hi] (and B on [1.5, b_hi]) at every table time."""
    A = _bx(1.0, a_hi)
    lst = [("A", A)] + ([("B", _bx(1.5, b_hi))] if b_hi else [])
    return TH.Admission(step, "A", A, {0.0: list(lst), 0.25: list(lst)}, _bx(0.0, 1.2), [], [])


class FakeEp:
    """just what executor.run_segments touches.  Phases advance k (no physics); a hold with ep._bread armed appends the scripted reading of the segment."""
    def __init__(self, reads):
        self.k, self.reads, self.seg, self.welded = 0, reads, None, True
        self.track = dict(viol=None, viol_all=[], tau_ratio=0.1)
        self.ctl = SimpleNamespace(rec=SimpleNamespace(summary=lambda: {}))
        self.phases, self.cc, self.last_accel, self.program_log, self._rt, self._bread = [], None, None, [], None, None
        self.world = self.m = self.d = None
        self.on_run = None

    def store(self, seg):
        self.seg = seg

    def reset_track(self):
        self.track = dict(viol=None, viol_all=[], tau_ratio=0.1)

    def snapshot(self):
        return self.k

    def restore(self, sn):
        self.k = sn

    def in_R(self):
        return True, []

    def landed_safe(self):
        return (not self.welded), (["welded"] if self.welded else [])

    def run_phases(self, phases, branch=None):
        for ph in phases:
            self.phases.append((self.seg, ph[0], round(float(ph[1]), 3) if isinstance(ph[1], (int, float)) else None))
            if ph[0] == "weld":
                self.welded = bool(ph[1])
                continue
            if ph[0] == "program":
                self.k += int(round(1.0 / DT))
                self.welded = False
                continue
            dur = ph[2] if ph[0] in ("move", "to") else (ph[1] if isinstance(ph[1], (int, float)) else 0.5)
            br = self._bread
            if ph[0] == "hold" and br is not None:
                br["reads"].append(dict(y=self.reads.get(self.seg, 1.5), nb=0.01, n=br["n_read"], v_max=0.0, valid=True))
            self.k += int(round(dur / DT))
            if ph[0] == "stop":
                pass
            if ph[0] in ("retreat",):
                self.welded = False


def _seg(name, adm=None, read=True, bk=True):
    meta = dict(phases=[("move", (0, 0, 0.1), 1.0), ("hold", 0.3)], accel=dict(a=1.0), backup_phases=[("stop", 0.5), ("hold", 0.3), ("weld", False), ("hold", 0.2)] if bk else None,
                cc=object() if adm is not None else None, program_phases=None, recoveries={},
                fallback_phases=[("program", dict(kind="fixed", name="fb", phases=[("stop", 0.5), ("weld", False), ("hold", 0.3)]))])
    if adm is not None:
        meta.update(admission=adm, theta_0=_bx(0.0, 4.0), read_spec=SPEC if read else None)
    if meta["cc"] is None:
        meta.pop("cc")
    return SimpleNamespace(mode=name, meta=meta)


@pytest.fixture
def fakeexec(monkeypatch):
    monkeypatch.setattr(EX, "_check_certs", lambda plan, certs: [])
    monkeypatch.setattr(EX, "_attach", lambda sg, rc: sg)
    monkeypatch.setattr(EX, "run_phases", lambda ep, phases, branch=None: ep.run_phases(phases, branch))
    monkeypatch.setattr(EX, "SC", SimpleNamespace(object_truth=lambda m, d: {}))
    monkeypatch.setattr(RR, "landed_state", lambda ep: dict(obj_xy=[0.0, 0.0], obj_z=0.0, supports=["counter"], at_goal=False, goal_row={}, base_pose=None))


def _plan3(a1_hi=3.0, a2_hi=2.0, b2=None):
    """lift (0), move1 (1), move2 (2), release (3).  Step 1 verifies A on [1, a1_hi], step 2 on [1, a2_hi]."""
    segs = [_seg("lift", _adm_s(0, 3.0, 3.0)), _seg("move1", _adm_s(1, a1_hi, a1_hi)), _seg("move2", _adm_s(2, a2_hi, b2)), SimpleNamespace(mode="release", meta=dict(phases=[("weld", False), ("hold", 0.2)], accel=None,
                                                                                                                                         backup_phases=None))]
    certs = {i: dict(admitted=True, admission=s.meta["admission"].to_json(), read_spec=SPEC.to_json()) for i, s in enumerate(segs[:3])}
    return SimpleNamespace(segments=segs), certs


def _stub_replan(n=2, calls=None):
    """a replan that adopts: a fresh 2-segment plan (lift, place) with certificates."""
    def f(c, ep, pend):
        if calls is not None:
            calls.append(pend.id)
        segs = [_seg("n_lift", _adm_s(0, 3.0, 3.0)), _seg("n_place", _adm_s(1, 3.0, 3.0)), SimpleNamespace(mode="release", meta=dict(phases=[("weld", False), ("hold", 0.2)], accel=None, backup_phases=None))]
        certs = {i: dict(admitted=True, admission=s.meta["admission"].to_json(), read_spec=SPEC.to_json()) for i, s in enumerate(segs[:2])}
        return dict(ok=True, done=False, why="admitted", segments=segs, certs=certs, plan_id=pend.plan.get("plan_id"), handles={}, pre_phases=[])
    return f


def _run(tmp_path, plan, reads, spec="mock:callback:5.0", escalate=True, replan=None, budget=None, plan_obj=None, **kw):
    pl, certs = plan_obj if plan_obj is not None else _plan3()
    ep = FakeEp(reads)
    ep.run_phases([("hold", 0.4)])
    ch = chan(tmp_path, plan, spec, budget=budget)
    hook = RR.escalation_hook(SimpleNamespace(), ch, replan=replan or _stub_replan()) if escalate else None
    handles = dict(escalate=hook) if escalate else {}
    rec = dict(segments=[])
    EX.run_segments(ep, pl, rec, False, None, certs=certs, handles=handles)
    return rec, ep, hook, ch


# reads: the claw-load reading at the end of segment X's hold is the boundary reading of the NEXT step (lift -> step 1, move1 -> step 2, move2 -> release: not read).
STABLE = dict(lift=1.5, move1=1.5, move2=1.5)


def _kinds(rec):
    return [e["kind"] for e in rec["rule3"]["events"]]


def test_stable_keeps_going_no_call(tmp_path, plan, fakeexec):
    r_off, _, _, _ = _run(tmp_path, plan, STABLE, escalate=False, plan_obj=_plan3())
    r_on, ep, hook, ch = _run(tmp_path, plan, STABLE, plan_obj=_plan3())
    assert [s["seg"] for s in r_on["segments"]] == ["lift", "move1", "move2", "release"]
    assert r_on["callbacks"] == [] and ch.budget.remaining == 4 and r_on["budget_at_carry_start"]["used"] == 0
    assert "go_safe" not in r_on and r_on["escalation"]["end"] is None
    def scrub(x):                                                                                    # wall-clock fields differ between two runs of the same code
        return {k: scrub(v) for k, v in x.items() if k not in ("lookup_s", "wall_s")} if isinstance(x, dict) else ([scrub(v) for v in x] if isinstance(x, list) else x)
    strip = {k: v for k, v in r_on.items() if k not in ("callbacks", "budget_at_carry_start", "escalation")}
    assert json.dumps(scrub(strip), sort_keys=True, default=str) == json.dumps(scrub(r_off), sort_keys=True, default=str)             # the hook alone changes nothing


# at step 1's boundary: a reading that leaves step 2 uncovered (th = [2.1, 2.2] outside A2 = [1, 2]) but is covered by step 1's A1 = [1, 3] (decision: continue); step 2's boundary reads 1.5 (continue)
UNCOV = dict(lift=2.15, move1=1.5, move2=1.5)


def test_lookahead_sends_and_goes_safe_before_uncovered_step(tmp_path, plan, fakeexec):
    rec, ep, hook, ch = _run(tmp_path, plan, UNCOV, spec="mock:callback:1000.0")
    ks = _kinds(rec)
    assert ks.index("future_uncovered") < ks.index("go_safe")
    fu = next(e for e in rec["rule3"]["events"] if e["kind"] == "future_uncovered")
    assert fu["step"] == 2
    segs = [s["seg"] for s in rec["segments"]]
    assert segs == ["lift", "move1"]                                              # step 2 never started: the robot went safe at its boundary and stayed
    gs, = rec["go_safe"]
    assert gs["step"] == 2 and gs["landing"]["landed_safe"] is True and gs["event"]["ran"] == "fallback"
    cb, = rec["callbacks"]
    assert cb["trigger"] == "future_uncovered" and cb["adopt_step"] == 2 and cb["t_send"] > 0 and cb["status"] == "late"
    assert rec["escalation"]["end"] == "refused" and rec["escalation"]["status"] == "late"
    # the same world with a short latency adopts the reply at rest and runs the new plan to its end
    rec2, ep2, hook2, _ = _run(tmp_path / "b", plan, UNCOV, spec="mock:callback:1.0")
    assert [s["seg"] for s in rec2["segments"]] == ["lift", "move1", "n_lift", "n_place", "release"]
    assert [s.get("epoch") for s in rec2["segments"]] == [None, None, 1, 1, 1]
    assert rec2["callbacks"][0]["status"] == "adopted" and rec2["callbacks"][0]["plan_id"] == plan["plan_id"]
    assert rec2["escalation"]["n_adopted"] == 1 and rec2["escalation"]["end"] is None


def test_reply_ready_early_used_at_rest(tmp_path, plan, fakeexec):
    rec, ep, hook, ch = _run(tmp_path, plan, UNCOV, spec="mock:callback:0.0")
    ks = _kinds(rec)
    assert "at_rest_wait" not in ks and ks.index("go_safe") < ks.index("replan_from_rest")
    assert rec["callbacks"][0]["status"] == "adopted" and rec["callbacks"][0]["t_ready"] == pytest.approx(rec["callbacks"][0]["t_send"])


def test_reply_late_waits_at_rest(tmp_path, plan, fakeexec):
    rec, ep, hook, ch = _run(tmp_path, plan, UNCOV, spec="mock:callback:200.0")
    ks = _kinds(rec)
    assert ks.index("go_safe") < ks.index("at_rest_wait") < ks.index("replan_from_rest")
    w = next(e for e in rec["rule3"]["events"] if e["kind"] == "at_rest_wait")
    cb = rec["callbacks"][0]
    assert cb["status"] == "adopted" and w["until"] == pytest.approx(cb["t_ready"]) and w["until"] - cb["t_send"] == pytest.approx(200.0)
    i0 = next(i for i, p in enumerate(ep.phases) if p[1] == "hold" and p[2] is not None and p[2] > 100)           # the wait is a hold at rest: no move / weld / program in it
    assert ep.phases[i0][2] == pytest.approx(w["wait_s"]) and 0 < w["wait_s"] <= 200.0
    assert ep.k * DT >= cb["t_ready"] - 1e-6


def test_timeout_stays_safe_refused(tmp_path, plan, fakeexec):
    # (1) a reply that would take longer than CALLBACK_TIMEOUT_S: the robot waits exactly the timeout from the send, then stays at rest (status late)
    rec, ep, hook, ch = _run(tmp_path, plan, UNCOV, spec="mock:callback:400.0")
    cb, = rec["callbacks"]
    ev = {e["kind"]: e for e in rec["rule3"]["events"]}
    assert cb["status"] == "late" and rec["escalation"]["end"] == "refused" and "callback_timeout" in ev
    assert ev["callback_timeout"]["t_sim"] == pytest.approx(cb["t_send"] + ES.CALLBACK_TIMEOUT_S, abs=2 * DT)
    assert [s["seg"] for s in rec["segments"]] == ["lift", "move1"] and not any(p[1] in ("move", "program") for p in ep.phases[-3:])
    # (2) the backend itself times out: no reply ever; the same wait, status timeout
    pl, certs = _plan3()
    ep = FakeEp(UNCOV)
    ep.run_phases([("hold", 0.4)])
    ch = ES.Channel(TASK, "mock:callback", None, False, PP.RequestBudget(4), plan=plan, vlm=_Raises(subprocess.TimeoutExpired("claude", 300.0)))
    hook = RR.escalation_hook(SimpleNamespace(), ch, replan=_stub_replan())
    rec = dict(segments=[])
    EX.run_segments(ep, pl, rec, False, None, certs=certs, handles=dict(escalate=hook))
    assert rec["callbacks"][0]["status"] == "timeout" and rec["escalation"]["status"] == "timeout" and rec["escalation"]["end"] == "refused"
    assert [s["seg"] for s in rec["segments"]] == ["lift", "move1"]
    # (3) a reply that fails validation: refused, stays at rest
    class Bad(MK.MockCallback):
        def ask(self, *a, **k):
            return dict(texts=["not json"], seconds=1.0, wall_s=1.0, cached=False, backend="x")
    ep = FakeEp(UNCOV)
    ep.run_phases([("hold", 0.4)])
    ch = ES.Channel(TASK, "mock:callback", None, False, PP.RequestBudget(4), plan=plan, vlm=Bad())
    rec = dict(segments=[])
    EX.run_segments(ep, pl, rec, False, None, certs=certs, handles=dict(escalate=RR.escalation_hook(SimpleNamespace(), ch, replan=_stub_replan())))
    assert rec["callbacks"][0]["status"] == "refused" and rec["escalation"]["end"] == "refused" and [s["seg"] for s in rec["segments"]] == ["lift", "move1"]


# a reading that contradicts the admitted set at step 1's boundary and that NO table covers: the recovery runs for real (the uncertified cascade), the run lands at rest
CONTRA = dict(lift=3.5, move1=1.5, move2=1.5)


def test_contradiction_landing_then_replan(tmp_path, plan, fakeexec):
    rec, ep, hook, ch = _run(tmp_path, plan, CONTRA, spec="mock:callback:10.0")
    ks = _kinds(rec)
    assert ks.index("boundary_contradiction") < ks.index("replan_from_rest") and "go_safe" not in ks      # the landing was the contradiction's recovery, not a go_safe
    assert rec["boundary"]["landing"]["landed_safe"] is True
    assert "at_rest_wait" in ks                                                                        # the 10 s call-back was not ready at the landing
    cb, = rec["callbacks"]                                                                              # ONE call: the look-ahead call at that boundary; the contradiction did not send a second one
    assert cb["status"] == "adopted" and cb["trigger"] == "future_uncovered"
    assert [s["seg"] for s in rec["segments"]] == ["lift", "n_lift", "n_place", "release"]
    # no future step left to be uncovered (a 2-step plan: lift, place, release): the contradiction itself sends the call
    segs = [_seg("lift", _adm_s(0, 3.0, 3.0)), _seg("place", _adm_s(1, 3.0, 3.0)), SimpleNamespace(mode="release", meta=dict(phases=[("weld", False), ("hold", 0.2)], accel=None, backup_phases=None))]
    certs = {i: dict(admitted=True, admission=s.meta["admission"].to_json(), read_spec=SPEC.to_json()) for i, s in enumerate(segs[:2])}
    rec, ep, hook, ch = _run(tmp_path / "c", plan, dict(lift=3.5, place=1.5), spec="mock:callback:3.0", plan_obj=(SimpleNamespace(segments=segs), certs))
    cb, = rec["callbacks"]
    assert cb["trigger"] == "contradiction" and cb["status"] == "adopted"
    assert [s["seg"] for s in rec["segments"]] == ["lift", "n_lift", "n_place", "release"]


def test_hook_no_send_in_family(tmp_path, plan):
    hook = RR.escalation_hook(SimpleNamespace(), chan(tmp_path, plan), replan=_stub_replan())
    hook.notify("future_uncovered", 1.0, dict(step=2, theta=_bx(2.1, 2.2), why="x", where="family"))
    assert hook.ch.record() == [] and hook.go_safe_due(5) is None
    hook.notify("future_uncovered", 1.0, dict(step=2, theta=_bx(2.1, 2.2), why="x", where="nominal"))
    assert len(hook.ch.record()) == 1 and hook.go_safe_due(1) is None and hook.go_safe_due(2)["step"] == 2


def test_callback_budget_4_separate(tmp_path, plan, monkeypatch):
    monkeypatch.setattr(RR, "landed_state", lambda ep: dict(at_goal=False))
    plan_budget = PP.RequestBudget(8)
    ch = chan(tmp_path, plan, "mock:callback:0.0")
    hook = RR.escalation_hook(SimpleNamespace(), ch, replan=_stub_replan())
    assert hook.budget_at_carry_start["used"] == 0 and ch.budget is not plan_budget
    t = 0.0
    for i in range(4):
        hook.notify("future_uncovered", t, dict(step=2, theta=_bx(2.1, 2.2), why=f"w{i}"))
        assert hook.at_rest(t, FakeEp({}))["callback_id"] == i                                      # adopted, the slot is free again
        t += 10.0
    assert ch.budget.remaining == 0 and plan_budget.remaining == 8                                  # 4 call-backs spent, the 8 planning requests untouched
    hook.notify("future_uncovered", t, dict(step=2, theta=_bx(2.1, 2.2), why="fifth"))              # the cap: no call, but the robot still goes safe and then stays
    assert hook.go_safe_due(2)["step"] == 2
    assert hook.at_rest(t, FakeEp({})) is None and hook.end["status"] == "cap"
    rec = {}
    hook.finish(rec)
    assert [c["status"] for c in rec["callbacks"]] == ["adopted"] * 4 + ["cap"] and rec["callbacks"][4]["callback_skipped"] == "request_cap" and rec["escalation"]["end"] == "refused"


def test_hook_no_network(tmp_path, plan, fakeexec, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network socket opened")
    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    rec, ep, hook, ch = _run(tmp_path, plan, UNCOV, spec="mock:callback:1.0")
    assert rec["callbacks"][0]["status"] == "adopted"
    assert ES.CALLBACK_TIMEOUT_S == 300.0 and hook.timeout_s == 300.0                                # ASSUMED (user 11-20)


def test_landed_at_goal_ends_done_without_a_call(tmp_path, plan, fakeexec, monkeypatch):
    monkeypatch.setattr(RR, "landed_state", lambda ep: dict(obj_xy=[0, 0], obj_z=0, supports=["shelf"], at_goal=True, goal_row={}, base_pose=None))
    rec, ep, hook, ch = _run(tmp_path, plan, UNCOV, spec="mock:callback:1000.0")
    assert rec["escalation"]["end"] == "done" and [s["seg"] for s in rec["segments"]] == ["lift", "move1"]
    assert rec["callbacks"][0]["status"] == "unused" and "at_rest_wait" not in _kinds(rec)
