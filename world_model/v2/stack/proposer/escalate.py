"""stack/proposer/escalate.py -- the run-time call-back channel (USER 11-20, D3).  SIMULATION ONLY.

Channel.send(t_sim, state, evidence, adopt_step)  one SYNCHRONOUS call (no thread) through propose.callback; the reply becomes usable at sim time t_send + latency_s
Channel.ready(t_sim)                              the pending reply once t_sim >= t_ready, else None
Channel.record()                                  one dict per send (and per refused send), see RECORD_KEYS

latency_s = the wall time of the real call, or on a cache hit / in replay the ORIGINAL stored latency (house/lang/backend.py orig_wall_s).  A call without a latency never arrives
(fail closed).  The call-back budget is its own RequestBudget (CALLBACK_BUDGET_MAX = 4 per world), apart from the planning budget (8).  A spent budget gives send() -> None and a
record with callback_skipped = "request_cap".  The executor never sends from family / counterfactual runs (stack/executor.py _lookahead_record); the caller (D4) owns the sim clock
(ep.k * DT) and the escalate handle that calls send.

Replay (replay = a list of earlier call-back records, as record() wrote them): send #i returns entry i's reply (record["reply_text"], else the cache JSON at
record["raw_reply_path"]) with entry i's stored latency; prompt_match = (request hash of THIS prompt == the entry's request_hash).  No backend, no network.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from world_model.v2.stack.proposer import propose as PP

CALLBACK_TIMEOUT_S = 300.0  # ASSUMED (user 11-20 plan): wall-clock limit of one call-back; on timeout the robot gets no reply (status "timeout", latency_s = this)
RECORD_KEYS = ("id", "trigger", "t_send", "latency_s", "t_ready", "adopt_step", "status", "request_hash", "plan_id", "prompt_match", "n_reasks")


@dataclass
class Pending:
    id: int
    trigger: str
    t_send: float
    latency_s: "float | None"
    t_ready: "float | None"
    adopt_step: "int | None"
    status: str
    plan: "dict | None"
    record: dict
    request_hash: "str | None" = None
    prompt_match: "bool | None" = None
    delivered: bool = False


class Channel:
    def __init__(self, task, spec, cache_dir=None, offline=False, budget=None, replay=None, timeout_s=CALLBACK_TIMEOUT_S, plan=None, vlm=None, facts=None):
        self.task, self.spec, self.cache_dir, self.offline = task, spec, cache_dir, bool(offline)
        self.budget = budget if budget is not None else PP.RequestBudget(PP.CALLBACK_BUDGET_MAX)
        self.replay = None if replay is None else list(replay)
        self.timeout_s, self.plan, self.facts = timeout_s, plan, facts
        self._vlm = vlm
        self._n_sent = 0                 # sends that reached a call / replay (a skipped send takes no sequence index)
        self._items = []                 # Pending, in send order
        self._skipped = []

    # ---------------------------------------------------------------- backend
    def _model(self):
        if self._vlm is not None:
            return getattr(self._vlm, "model", None) or "unknown"
        return PP.model_of(self.spec)

    def _backend(self):
        """every backend is built by propose.make_backend (the one module allowed to import LLM backends; it also applies BIMANUAL_NO_NETWORK)."""
        if self._vlm is None:
            self._vlm = PP.make_backend(self.spec, self.cache_dir, self.offline, timeout_s=self.timeout_s)
        return self._vlm

    # ---------------------------------------------------------------- send / ready
    def send(self, t_sim, state, evidence, adopt_step, trigger="future_uncovered", plan=None):
        """-> Pending | None (None = the call-back budget is spent; the record says callback_skipped = request_cap)."""
        plan = plan if plan is not None else self.plan
        i = len(self._items) + len(self._skipped)
        if self.budget.remaining < 1:
            self._skipped.append(dict(id=i, trigger=trigger, t_send=float(t_sim), latency_s=None, t_ready=None, adopt_step=adopt_step, status="skipped", request_hash=None, plan_id=None,
                                      prompt_match=None, n_reasks=0, callback_skipped="request_cap", budget=self.budget.record()))
            return None
        seq = self._n_sent
        self._n_sent += 1
        entry, match = None, None
        try:
            if self.replay is not None:
                entry = self.replay[seq] if seq < len(self.replay) else dict(status="error", reasons=[f"replay has no entry {seq}"])
                vlm = PP.ReplayCallback(entry, self._model())
            else:
                vlm = self._backend()
            new, rec = PP.callback(self.task, plan, state, evidence, vlm=vlm, budget=self.budget, timeout_s=self.timeout_s, adopt_step=adopt_step, spec=self.spec, scene_facts=self.facts)
        except Exception as e:                       # never raises into the run
            new, rec = None, PP._cb_rec(self.task, self.spec, "error", [f"{type(e).__name__}: {e}"], adopt_step=adopt_step)
        if entry is not None:
            h = getattr(vlm, "last_hash", None)
            rec["request_hash"] = h
            match = (h is not None and h == entry.get("request_hash"))
            if rec["status"] not in ("ok", "refused"):
                rec["latency_s"] = entry.get("latency_s")          # the stored one; None = never arrives
            rec["prompt_match"] = match
        lat = rec.get("latency_s")
        lat = None if lat is None else float(lat)
        p = Pending(id=i, trigger=trigger, t_send=float(t_sim), latency_s=lat, t_ready=None if lat is None else float(t_sim) + lat, adopt_step=adopt_step, status=rec["status"], plan=new,
                    record=rec, request_hash=rec.get("request_hash"), prompt_match=match)
        self._items.append(p)
        return p

    def ready(self, t_sim):
        """-> the first undelivered Pending with t_sim >= t_send + latency_s (marked delivered), else None.  Calls without a latency never arrive."""
        for p in self._items:
            if not p.delivered and p.t_ready is not None and float(t_sim) >= p.t_ready - 1e-9:
                p.delivered = True
                return p
        return None

    def record(self):
        out = []
        for p in sorted([*self._items, *[SimpleNamespace(id=d["id"], skip=d) for d in self._skipped]], key=lambda x: x.id):
            if hasattr(p, "skip"):
                out.append(dict(p.skip))
                continue
            r = p.record
            out.append(dict(id=p.id, trigger=p.trigger, t_send=p.t_send, latency_s=p.latency_s, t_ready=p.t_ready, adopt_step=p.adopt_step, status=p.status, request_hash=p.request_hash,
                            plan_id=(p.plan or {}).get("plan_id"), prompt_match=p.prompt_match, n_reasks=0, raw_reply_path=r.get("raw_reply_path"), reply_text=r.get("reply_text"),
                            reasons=r.get("reasons"), delivered=p.delivered))
        return out
