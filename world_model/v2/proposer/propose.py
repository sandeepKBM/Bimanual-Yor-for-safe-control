"""proposer/propose.py -- ask the proposer model for the task plan (and re-ask when the probe set is outside B).  SIMULATION ONLY.   (11-05)

    propose(task, scene_facts, image=None, backend_spec="codex:gpt-5.6-sol:high", cache_dir=DIR, offline=False)  -> (plan, record)
    reask(task, plan, probe_set, scene_facts=None, backend_spec=..., cache_dir=DIR, offline=False)              -> (plan, record)

The backend is pan/llm.py's (spec string; CachedVLM stores EVERY request with its response in cache_dir, one JSON per request).  offline=True (or env
BIMANUAL_NO_NETWORK=1): the backend is read-only: a cache hit replays, a miss raises ProposerCacheMiss -- the network is never touched.  A mock spec ("mock:fixture")
never touches the network either.  Codex is a live cloud service: it gets the prompt text and the optional camera image only (pan/llm.py).

plan   = the validated reply as a dict (status "ok": belief, steps, recoveries, fallback, task, proposer) or {"status": "plan_rejected", stage, reasons, task}
record = bounds rule 9: spec, model, reasoning level, backend, caveats, request hash (CachedVLM key), raw reply path (the cache JSON), prompt hash, plan id, status.
A bad reply is never repaired (schema.validate); the rejection is the result and is counted by the caller.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from world_model.v2.proposer.house.lang.backend import Backend, CachedVLM
from world_model.v2.proposer.pan import llm as LLM
from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import prompt as PR
from world_model.v2.proposer import schema as S
from world_model.v2.core.config import config

DEFAULT_SPEC = LLM.DEFAULT                  # "codex:gpt-5.6-sol:high" (USER 11-05)
MAX_IDENTICAL_REJECTED = 3                  # ASSUMED (11-09, not a re-ask cap): stop when the model returns the SAME rejected reply this many times (it ignores the feedback; a livelock, seen with a mock)
MAX_SAME_T4_SIGNATURE = 3              # ASSUMED (USER 11-16 approved N = 3): a T4 (Rule 1 refusal) re-ask loop stops ("t4_repeat") when the failing FIXABLE rows have the same signature on this many consecutive T4 attempts
MAX_NEW_TOKENS = 4096                       # part of the cache key; Codex ignores it (its own limits)


class ProposerCacheMiss(RuntimeError):
    """offline replay asked for a request that is not in the cache.  Raised, never swallowed: the run must not fall back to the network."""


class RequestCapReached(RuntimeError):
    """the run's request budget is used up (USER 11-16: cap 8 requests per run).  Raised by RequestBudget.charge BEFORE the request is sent."""


class RequestBudget:
    """requests per run (USER 11-16: cap 8, ASSUMED by the user).  Every backend request charges 1, including a cache hit in offline replay (it replays a request that was sent).
    The caller shares ONE budget over the run's propose / reask / reask_rejected calls (budget=...); budget=None everywhere = no cap (the old behaviour)."""

    def __init__(self, max_requests=8):
        self.max, self.used = int(max_requests), 0

    @property
    def remaining(self):
        return self.max - self.used

    def charge(self, n=1):
        if self.used + n > self.max:
            raise RequestCapReached(f"request cap reached: {self.used} of {self.max} requests used, {n} more asked")
        self.used += n

    def record(self):
        return dict(max=self.max, used=self.used)


def _capped(task, spec, budget, hist, t0, n_asks=None, kind="until", refusal=None):
    """the (plan, accepted, rec, info) of a loop that ended on the request cap: plan = plan_rejected stage "request_cap", accepted None, info["end_reason"] = info["final"] = "request_cap"."""
    err = f"request cap reached ({budget.record()['used']} of {budget.max} requests)"
    plan = dict(status="plan_rejected", stage="request_cap", reasons=[err], task=task)
    rec = dict(kind="request_cap", task=task, spec=spec, status="plan_rejected", stage="request_cap", reasons=[err])
    if kind == "rule2":
        info = dict(n_asks=n_asks, attempts=hist, proposer_error=None, failure_kind=None, wall_s=round(time.time() - t0, 2))
    else:
        info = dict(n_reasks=len(hist), attempts=hist, accepted_plan_id=None, proposer_wall_s=round(time.time() - t0, 2), proposer_error=None, failure_kind=None, final="request_cap")
    info.update(end_reason="request_cap", budget=budget.record())
    if refusal is not None:                       # the last rejection was a planner / grasp refusal: the run ends with that refusal's kind, not as a cap
        rkind, rerr = refusal
        plan, rec = _ended(task, spec, rerr, rkind)
        info.update(failure_kind=rkind, refusal_reason=rerr, **({} if kind == "rule2" else dict(final=rkind)))
    return plan, None, rec, info


FAILURE_KINDS = ("proposer_error", "planner_refused", "grasp_unreachable")


def _refusal_in_chain(e):
    """the first core.types.PlanRefused in e's __cause__ / __context__ chain (e itself included), else None."""
    from world_model.v2.core.types import PlanRefused
    seen = set()
    while e is not None and id(e) not in seen:
        if isinstance(e, PlanRefused):
            return e
        seen.add(id(e))
        e = e.__cause__ or e.__context__
    return None


def failure_kind(e):
    """who an exception that ended a proposer loop blames (USER 2026-11-28: a planner or grasp refusal is never counted as a proposer failure):
    "grasp_unreachable" (nyu_hold.GraspUnreachable: no hold pose), "planner_refused" (any other core.types.PlanRefused: a planner inside the
    backend, e.g. the mock oracle's truth planner, found no plan), else "proposer_error" (the model or its backend failed).
    A PlanRefused anywhere in the __cause__ / __context__ chain counts (compile_plan wraps it in a PlanRejected("planner"))."""
    r = _refusal_in_chain(e)
    if r is None:
        return "proposer_error"
    return "grasp_unreachable" if any(c.__name__ == "GraspUnreachable" for c in type(r).__mro__) else "planner_refused"


def _refusal_of(rejection):
    """(kind, err) of a schema.PlanRejected whose stage is "planner" and whose cause chain holds a PlanRefused, else None."""
    if getattr(rejection, "stage", None) != "planner" or _refusal_in_chain(rejection) is None:
        return None
    r = _refusal_in_chain(rejection)
    return failure_kind(rejection), f"{type(r).__name__}: {r}"


def _ended(task, spec, err, kind):
    """the (plan, rec) of a loop ended by an exception or a refusal: stage "proposer" for a proposer error, else the failure kind."""
    stage = "proposer" if kind == "proposer_error" else kind
    return (dict(status="plan_rejected", stage=stage, reasons=[err], task=task),
            dict(kind=kind, task=task, spec=spec, status="plan_rejected", stage=stage, reasons=[err]))


class _ReplayOnly(Backend):
    name = "replay-only"

    def __init__(self, model, reasoning=None):
        self.model, self.reasoning = model, reasoning          # reasoning: checked against the cache record (CachedVLM)

    def ask(self, *a, **k):                                   # pragma: no cover - CachedVLM(mode="ro") raises before this
        raise ProposerCacheMiss("offline: a cache miss would need the network")


def _offline(offline, kind="codex"):
    """read-only cache: offline=True always; env BIMANUAL_NO_NETWORK=1 for every real backend (a mock never touches the network, so it may still fill its cache)."""
    return bool(offline) or (kind != "mock" and config().no_network)


def model_of(spec):
    """spec -> model name (no backend built, no network)."""
    if spec.startswith("mock:callback"):
        return "mock-callback"
    if spec.startswith("mock:"):
        return "mock"
    return LLM.info(spec)["model"]


def make_backend(spec, cache_dir, offline=False, timeout_s=None):
    """the ONE place a proposer / call-back backend is built.  timeout_s (D3, 11-20) goes to the live CLI backend.  'mock:callback[:latency]' = the call-back mock."""
    kind, *rest = spec.split(":")
    off = _offline(offline, kind)
    if kind == "mock" and rest and rest[0] == "callback":
        inner = MK.MockCallback(float(rest[1]) if len(rest) > 1 else 0.0)
    elif kind == "mock" and rest and rest[0] == "v4":                           # "mock:v4:oracle": schema v4 fixtures written as targets (proposer/mock_v4.py)
        from world_model.v2.proposer.mock_v4 import MockV4Proposer
        inner = MockV4Proposer(rest[1] if len(rest) > 1 else "oracle")
    elif kind == "mock":
        inner = MK.MockProposer(":".join(rest) if rest else "fixture")          # "mock:geo:<variant>" -> kind "geo:<variant>"
    elif off:
        if not cache_dir:
            raise ValueError("offline replay needs a cache_dir")
        inner = _ReplayOnly(rest[0] if rest else "unknown", rest[1] if len(rest) > 1 else None)
    else:
        inner = LLM.make(spec, timeout_s=timeout_s)            # raw backend: no network call happens before .ask
        if not cache_dir:
            raise ValueError("a live proposer must have a cache_dir (every request is stored)")
    if not cache_dir:
        return inner
    return CachedVLM(inner, cache_dir, mode="ro" if off else "rw")


class ReplayCallback(Backend):
    """returns the stored reply of ONE earlier call-back with its stored latency (cached=True, orig_wall_s); keeps the request hash of the prompt it was asked."""
    name = "replay-callback"

    def __init__(self, entry, model):
        self.entry, self.model, self.last_hash = entry, model, None

    def ask(self, text, images=(), system=None, max_new_tokens=512, temperature=0.0, n=1):
        self.last_hash = CachedVLM.key(SimpleNamespace(inner=SimpleNamespace(model=self.model)), text, [], system, MAX_NEW_TOKENS, 0.0, 1)
        st = self.entry.get("status")
        if st != "ok" and st != "refused":
            raise RuntimeError(f"replayed original call-back status {st}: {self.entry.get('reasons')}" + (" (timeout)" if st == "timeout" else ""))
        reply = self.entry.get("reply_text")
        if reply is None and self.entry.get("raw_reply_path"):
            reply = json.loads(Path(self.entry["raw_reply_path"]).read_text())["response"]["texts"][0]
        if reply is None:
            raise RuntimeError("replay entry has no reply (neither reply_text nor raw_reply_path)")
        return dict(texts=[reply], seconds=0.0, wall_s=0.0, cached=True, backend=self.name, orig_wall_s=self.entry.get("latency_s"))


def _imgs(image, images):
    """image (the old single optional path) + images (list of paths, 11-12 plan images) -> one list of str paths ([] = text-only request: key and text unchanged)."""
    return ([str(image)] if image else []) + [str(p) for p in (images or [])]


def _user(user, images, image_note):
    """the request text: unchanged for a text-only request; with images one short line saying which are attached (identical for every backend)."""
    return user + "\n\n" + image_note if images and image_note else user


def _ask(be, system, user, image):
    imgs = list(image) if isinstance(image, (list, tuple)) else ([image] if image else [])
    key = be.key(user, imgs, system, MAX_NEW_TOKENS, 0.0, 1) if isinstance(be, CachedVLM) else None
    t0 = time.time()
    try:
        out = be.ask(user, images=imgs, system=system, max_new_tokens=MAX_NEW_TOKENS, temperature=0.0, n=1)
    except KeyError as e:
        if isinstance(be, CachedVLM):
            raise ProposerCacheMiss(f"offline: request {key} is not in the cache {be.dir} ({e})") from e
        raise
    return out["texts"][0], out, key, time.time() - t0


def _latency(out, wall):
    """D3 (11-20): the latency the robot would wait: the wall time of a real call, on a cache hit the STORED original wall time (house/lang/backend.py orig_wall_s).
    None when the cache record has none (legacy record): callback() then fails closed."""
    if out.get("cached"):
        v = out.get("orig_wall_s")
        return None if v is None else round(float(v), 3)
    v = out.get("wall_s")                 # the backend's own wall time of the call (a mock reports its configured latency); the caller's stopwatch otherwise
    return round(float(wall if v is None else v), 3)


def _record(kind, task, spec, be, key, out, wall, system, user, image, plan, reply):
    info = LLM.info(spec)
    cache_file = str(Path(be.dir) / f"{key}.json") if isinstance(be, CachedVLM) and key else None
    return dict(kind=kind, task=task, spec=spec, model=info["model"], reasoning=info["reasoning"], backend=info["backend"], caveats=info["caveats"],
                request_hash=key, raw_reply_path=cache_file, prompt_version=PR.PROMPT_VERSION, prompt_sha=hashlib.sha256((system + "\n" + user).encode()).hexdigest()[:16],
                image=(([str(x) for x in image] or None) if isinstance(image, (list, tuple)) else (str(image) if image else None)), cached=bool(out.get("cached")), wall_s=round(float(wall), 2), latency_s=_latency(out, wall), status=plan["status"],
                plan_id=plan.get("plan_id"), reasons=plan.get("reasons"), stage=plan.get("stage"), reply_head=reply[:300],
                note="the plan is the model's reply as validated by proposer/schema.py; no repair, no defaults")


def _finish(kind, task, spec, be, key, out, wall, system, user, image, reply, supports, record_extra=None):
    try:
        tp = S.validate_reply(reply, task, supports)
        d = tp.to_dict()
        d.update(task=task, plan_id=S.plan_id(d))
        info = LLM.info(spec)
        d["proposer"] = dict(spec=spec, model=info["model"], reasoning=info["reasoning"])
    except S.PlanRejected as e:
        d = dict(e.to_dict(), task=task)
    rec = _record(kind, task, spec, be, key, out, wall, system, user, image, d, reply)
    rec["reply_text"] = reply                     # the full raw reply (a re-ask after a schema rejection shows it back to the model)
    rec.update(record_extra or {})
    return d, rec


def propose(task, scene_facts=None, image=None, backend_spec=DEFAULT_SPEC, cache_dir=None, offline=False, world=None, images=None, image_note=None, budget=None):
    """-> (plan dict, record).  scene_facts default = prompt.scene_facts(task) (no hidden truth).  image = optional camera image path (the only extra input)."""
    f = scene_facts if scene_facts is not None else PR.scene_facts(task, world)
    be = make_backend(backend_spec, cache_dir, offline)
    image = _imgs(image, images) if images else image
    user = _user(PR.user_prompt(task, f), images, image_note)
    if budget is not None:
        budget.charge()
    reply, out, key, wall = _ask(be, PR.system(task), user, image)
    return _finish("plan", task, backend_spec, be, key, out, wall, PR.system(task), user, image, reply, tuple(f["task"]["supports"]))


def reask(task, plan, evidence, scene_facts=None, backend_spec=DEFAULT_SPEC, cache_dir=None, offline=False, image=None, world=None, images=None, image_note=None, budget=None):
    """Rule 2 re-ask.  `plan` = a status-ok plan dict.  `evidence` = the evidence dict ({trigger T1|T2|T4, readings, probes_skipped,
    failing_rows, worst, ...}, prompt.reask_evidence_block); ask for a complete new plan; record["evidence"], record["trigger"] say what was asked. 
    -> (new plan dict, record)."""
    if plan.get("status") != "ok":
        raise ValueError("reask needs a plan that validated (status ok)")
    f = scene_facts if scene_facts is not None else PR.scene_facts(task, world)
    be = make_backend(backend_spec, cache_dir, offline)
    image = _imgs(image, images) if images else image
    user = _user(PR.reask_prompt(task, plan, evidence, f), images, image_note)
    if budget is not None:
        budget.charge()
    reply, out, key, wall = _ask(be, PR.system(task), user, image)
    extra = dict(trigger=evidence.get("trigger"), evidence=evidence, previous_plan_id=plan.get("plan_id"))
    return _finish("reask", task, backend_spec, be, key, out, wall, PR.system(task), user, image, reply, tuple(f["task"]["supports"]), extra)


def reask_rule2_until_accepted(task, plan, evidence, check, scene_facts=None, image=None, backend_spec=DEFAULT_SPEC, cache_dir=None, offline=False, world=None, images=None, image_note=None, budget=None):
    """Rule 2 re-ask (schema v2) whose new plan must also be ACCEPTED (validated + compiled by `check`, as propose_until_accepted): the first request is the Rule 2 prompt (plan +
    evidence); every rejection of the new plan is fed back (rejection_prompt with the evidence block kept as its prefix) and the model is asked again, NO cap (user 11-09).
    -> (plan, accepted, rec, info); info = dict(n_asks (Rule 2 request + rejection re-asks), attempts (every REJECTED attempt), proposer_error, wall_s).
    An exception ends the loop (ProposerCacheMiss re-raised): info["failure_kind"] = failure_kind(e); a proposer ERROR (the model / backend) gives plan_rejected stage
    "proposer" and info["proposer_error"]; a planner or grasp refusal inside the backend gives stage "planner_refused" / "grasp_unreachable" and proposer_error None."""
    t0 = time.time()
    rejected, hist = [], []
    f = scene_facts if scene_facts is not None else PR.scene_facts(task, world)
    prefix = PR.reask_evidence_block(evidence)
    n_asks = 0
    last_ref = None
    while True:
        n_asks += 1
        try:
            if not rejected:
                new, rec = reask(task, plan, evidence, f, backend_spec, cache_dir, offline, image, world, images, image_note, budget)
            else:
                new, rec = reask_rejected(task, rejected, f, backend_spec, cache_dir, offline, image, world, prefix=prefix, images=images, image_note=image_note, budget=budget)
        except ProposerCacheMiss:
            raise
        except RequestCapReached:
            return _capped(task, backend_spec, budget, hist, t0, n_asks - 1, kind="rule2", refusal=last_ref)
        except Exception as e:
            err, kind = f"{type(e).__name__}: {e}", failure_kind(e)
            pl, rc = _ended(task, backend_spec, err, kind)
            return (pl, None, rc, dict(n_asks=n_asks, attempts=hist, proposer_error=err if kind == "proposer_error" else None, failure_kind=kind,
                                       wall_s=round(time.time() - t0, 2)))
        accepted, rej, last_ref = None, None, None
        if new.get("status") != "ok":
            rej = dict(stage=new.get("stage"), reasons=list(new.get("reasons") or []))
        else:
            try:
                accepted = check(new)
            except S.PlanRejected as e:
                rej = dict(stage=e.stage, reasons=list(e.reasons))
                last_ref = _refusal_of(e)
        if rej is None:
            return new, accepted, rec, dict(n_asks=n_asks, attempts=hist, proposer_error=None, failure_kind=None, wall_s=round(time.time() - t0, 2))
        hist.append(dict(attempt=n_asks, plan_id=new.get("plan_id"), request_hash=rec.get("request_hash"), **rej))
        rejected.append(dict(plan=new, reply=rec.get("reply_text"), **rej))
        if sum(r["reply"] == rec.get("reply_text") for r in rejected) >= MAX_IDENTICAL_REJECTED:
            err = f"the model returned an identical rejected reply {MAX_IDENTICAL_REJECTED} times"
            if last_ref is not None:                  # USER 11-28: the last rejection was a planner / grasp refusal, so it is not a proposer error
                kind, err = last_ref
                pl, rc = _ended(task, backend_spec, err, kind)
                return pl, None, rc, dict(n_asks=n_asks, attempts=hist, proposer_error=None, failure_kind=kind, refusal_reason=err, wall_s=round(time.time() - t0, 2))
            pl, rc = _ended(task, backend_spec, err, "proposer_error")
            return pl, None, rc, dict(n_asks=n_asks, attempts=hist, proposer_error=err, failure_kind="proposer_error", wall_s=round(time.time() - t0, 2))


def reask_rejected(task, attempts, scene_facts=None, backend_spec=DEFAULT_SPEC, cache_dir=None, offline=False, image=None, world=None, prefix=None, images=None, image_note=None, budget=None):
    """Re-ask after a REJECTED plan (schema / compile / planner).  attempts = [{"plan", "reply", "stage", "reasons"}, ...] oldest first (prompt.rejection_prompt).
    The feedback text is part of the request, hence of the cache key: replays are deterministic and --offline works.  -> (plan dict, record)."""
    f = scene_facts if scene_facts is not None else PR.scene_facts(task, world)
    be = make_backend(backend_spec, cache_dir, offline)
    image = _imgs(image, images) if images else image
    user = _user(PR.rejection_prompt(task, attempts, f, prefix=prefix), images, image_note)
    if budget is not None:
        budget.charge()
    reply, out, key, wall = _ask(be, PR.system(task), user, image)
    return _finish("reask_rejected", task, backend_spec, be, key, out, wall, PR.system(task), user, image, reply, tuple(f["task"]["supports"]),
                   dict(previous_plan_id=(attempts[-1].get("plan") or {}).get("plan_id"), n_prior_rejections=len(attempts)))


def propose_until_accepted(task, check, scene_facts=None, image=None, backend_spec=DEFAULT_SPEC, cache_dir=None, offline=False, world=None, images=None, image_note=None, budget=None):
    """propose, then re-ask on every rejection until a plan is accepted.  NO cap on re-asks (user 11-09), no hidden retry.
    check(plan) -> the accepted object (e.g. a CompiledPlan) or raises schema.PlanRejected (stage, reasons).  A plan that failed validation (status plan_rejected) is rejected
    without calling check.  An exception ends the loop (ProposerCacheMiss under --offline is re-raised): final = failure_kind(e); a proposer ERROR gives plan_rejected stage
"proposer", a planner / grasp refusal inside the backend stage "planner_refused" / "grasp_unreachable" (never counted as a proposer failure).
    -> (plan, accepted, rec, info); rec = the accepted (or last) attempt's record; info = dict(n_reasks, attempts=[{attempt, plan_id, stage, reasons}] for every REJECTED attempt,
    accepted_plan_id, proposer_wall_s, proposer_error, failure_kind, final="accepted"|"proposer_error"|"planner_refused"|"grasp_unreachable"|"request_cap").
    budget = a RequestBudget (shared over the run) or None (no cap).  Each backend request charges 1 BEFORE it is sent; when the budget is exhausted the loop returns (plan_rejected stage
    \"request_cap\", None, rec kind \"request_cap\", info) with info[\"final\"] = info[\"end_reason\"] = \"request_cap\" and info[\"budget\"] = {max, used}."""
    t0 = time.time()
    rejected, hist = [], []
    attempt = 0
    last_ref = None
    while True:
        attempt += 1
        try:
            if not rejected:
                plan, rec = propose(task, scene_facts, image, backend_spec, cache_dir, offline, world, images, image_note, budget)
            else:
                plan, rec = reask_rejected(task, rejected, scene_facts, backend_spec, cache_dir, offline, image, world, images=images, image_note=image_note, budget=budget)
        except ProposerCacheMiss:
            raise
        except RequestCapReached:
            return _capped(task, backend_spec, budget, hist, t0, refusal=last_ref)
        except Exception as e:                       # the proposer failed, or a planner inside its backend (the mock oracle) refused: failure_kind says which
            err, kind = f"{type(e).__name__}: {e}", failure_kind(e)
            plan, rc = _ended(task, backend_spec, err, kind)
            info = dict(n_reasks=len(rejected), attempts=hist, accepted_plan_id=None, proposer_wall_s=round(time.time() - t0, 2),
                        proposer_error=err if kind == "proposer_error" else None, failure_kind=kind, final=kind)
            return plan, None, rc, info
        accepted, rej, last_ref = None, None, None
        if plan.get("status") != "ok":
            rej = dict(stage=plan.get("stage"), reasons=list(plan.get("reasons") or []))
        else:
            try:
                accepted = check(plan)
            except S.PlanRejected as e:
                rej = dict(stage=e.stage, reasons=list(e.reasons))
                last_ref = _refusal_of(e)
        if rej is None:
            info = dict(n_reasks=len(rejected), attempts=hist, accepted_plan_id=plan.get("plan_id"), proposer_wall_s=round(time.time() - t0, 2), proposer_error=None, failure_kind=None, final="accepted")
            return plan, accepted, rec, info
        hist.append(dict(attempt=attempt, plan_id=plan.get("plan_id"), request_hash=rec.get("request_hash"), **rej))
        rejected.append(dict(plan=plan, reply=rec.get("reply_text"), **rej))
        if sum(r["reply"] == rec.get("reply_text") for r in rejected) >= MAX_IDENTICAL_REJECTED:
            err = f"the model returned an identical rejected reply {MAX_IDENTICAL_REJECTED} times"
            kind = "proposer_error"
            if last_ref is not None:                  # USER 11-28: the last rejection was a planner / grasp refusal, so it is not a proposer error
                kind, err = last_ref
            plan, rc = _ended(task, backend_spec, err, kind)
            info = dict(n_reasks=len(rejected), attempts=hist, accepted_plan_id=None, proposer_wall_s=round(time.time() - t0, 2),
                        proposer_error=err if kind == "proposer_error" else None, failure_kind=kind, final=kind)
            if last_ref is not None:
                info["refusal_reason"] = err
            return plan, None, rc, info


CALLBACK_BUDGET_MAX = 4                     # USER 11-20: call-backs per world (planning budget = 8, separate)


def _cb_rec(task, spec, status, reasons, **kw):
    d = dict(kind="callback", task=task, spec=spec, status=status, reasons=reasons, latency_s=None, request_hash=None, plan_id=None)
    d.update(kw)
    return d


def callback(task, plan, state, evidence, *, vlm, budget, timeout_s=None, adopt_step=None, spec=None, scene_facts=None, world=None):
    """D3 (11-20): ONE synchronous run-time call-back.  plan = the running plan (status-ok dict), state = the robot's state at send time, evidence = checker numbers + the new reading,
    adopt_step = the step j the new plan must be adopted at.  vlm = a backend (CachedVLM / raw; timeout_s is set where it is built, llm.make(timeout_s=)).  budget = the CALL-BACK
    RequestBudget (not the planning one).  -> (plan dict | None, record).  Never raises: record["status"] in ok | refused (the reply failed validation; plan None) | cap | error | timeout.
    The record has latency_s (wall time of a real call; on a cache hit the stored original latency; a record without one -> status error, fail closed), adopt_step, request_hash."""
    import subprocess
    spec = spec or getattr(vlm, "spec", None) or f"{getattr(vlm, 'name', 'backend')}:{getattr(vlm, 'model', '?')}"
    extra = dict(adopt_step=adopt_step, timeout_s=timeout_s, previous_plan_id=(plan or {}).get("plan_id"))
    try:
        f = scene_facts if scene_facts is not None else PR.scene_facts(task, world)
        user = PR.callback_prompt(task, plan, state, evidence, f, adopt_step)
        supports = tuple(f["task"]["supports"])
    except Exception as e:
        return None, _cb_rec(task, spec, "error", [f"prompt: {type(e).__name__}: {e}"], **extra)
    try:
        if budget is not None:
            budget.charge()
    except RequestCapReached as e:
        return None, _cb_rec(task, spec, "cap", [str(e)], **extra)
    try:
        reply, out, key, wall = _ask(vlm, PR.system(task), user, None)
    except subprocess.TimeoutExpired as e:
        return None, _cb_rec(task, spec, "timeout", [f"timed out after {timeout_s or e.timeout} s"], **dict(extra, latency_s=timeout_s))
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        low = msg.lower()
        if "timed out" in low or "timeout" in low:
            return None, _cb_rec(task, spec, "timeout", [msg], **dict(extra, latency_s=timeout_s))
        return None, _cb_rec(task, spec, "error", [msg], **extra)
    try:
        d, rec = _finish("callback", task, spec, vlm, key, out, wall, PR.system(task), user, None, reply, supports, extra)
    except Exception as e:
        return None, _cb_rec(task, spec, "error", [f"{type(e).__name__}: {e}"], request_hash=key, **extra)
    if rec.get("latency_s") is None:
        rec["status"], rec["reasons"] = "error", ["no stored latency for this request (fail closed)"]
        return None, rec
    if d.get("status") != "ok":
        rec["status"] = "refused"
        return None, rec
    return d, rec


def cli_summary(cli):
    """the per-request numbers of the Claude CLI meta (backend `cli` dict; a cache hit carries the ones stored when the request was made) -> dict(tokens=usage dict, cost_usd, served_model, cli_version, stop_reason) or None."""
    if not isinstance(cli, dict):
        return None
    return dict(tokens=cli.get("usage"), cost_usd=cli.get("cost_usd"), served_model=cli.get("served_model") or (cli.get("served_models") or [None])[0], cli_version=cli.get("cli_version"), stop_reason=cli.get("stop_reason"))


def geo_request(prompt, images, backend, budget, system=None):
    """one geometry-mode request (first geometry prompt, round prompt, rejection re-ask): charge `budget` (a RequestBudget; None = no cap) BEFORE sending, send prompt + images through
    `backend` (a make_backend() object), parse the LAST top-level JSON object of the reply.  Never raises (a ProposerCacheMiss under offline replay included: it is the result, the loop
    stops on it).  -> dict(ok=True, reply=<dict>, text, request_hash, cached, wall_s, latency_s) or dict(ok=False, why, cap=<True when the budget refused>, text=<raw reply or None>, request_hash).
    A reply that parses is NOT validated here (geo_schema.validate_geo_reply for a geometry reply, schema.validate for a plan): the caller decides which it is.
    system = the system prompt; None -> prompt.geo_system() when that exists (the geometry request has its own system prompt), else none."""
    try:
        if budget is not None:
            try:
                budget.charge()
            except RequestCapReached as e:
                return dict(ok=False, why=str(e), cap=True, text=None, request_hash=None)
        if system is None:
            f = getattr(PR, "geo_system", None)
            system = f() if callable(f) else None
        imgs = [str(p) for p in (images or [])]
        t0 = time.time()
        key = backend.key(prompt, imgs, system, MAX_NEW_TOKENS, 0.0, 1) if isinstance(backend, CachedVLM) else None
        try:
            out = backend.ask(prompt, images=imgs, system=system, max_new_tokens=MAX_NEW_TOKENS, temperature=0.0, n=1)
        except KeyError as e:
            if isinstance(backend, CachedVLM):
                return dict(ok=False, why=f"ProposerCacheMiss: offline: request {key} is not in the cache {backend.dir} ({e})", cap=False, text=None, request_hash=key)
            raise
        wall = time.time() - t0
        text = out["texts"][0]
        try:
            reply = S.parse_reply(text)
        except S.PlanRejected as e:
            return dict(ok=False, why="parse: " + "; ".join(e.reasons), cap=False, text=text, request_hash=key, cli=out.get("cli"))
        return dict(ok=True, reply=reply, text=text, request_hash=key, cached=bool(out.get("cached")), wall_s=round(float(wall), 3), latency_s=_latency(out, wall), cli=out.get("cli"))
    except Exception as e:                                       # never raises: any backend / prompt error is the result
        from world_model.v2.core.types import PlanRefused
        return dict(ok=False, why=f"{type(e).__name__}: {e}", cap=False, text=None, request_hash=None,
                    plan_refused=isinstance(e, PlanRefused),       # True: a planner inside the backend (the mock oracle) refused; not a model failure
                    failure_kind=failure_kind(e))


def main(argv=None):
    """python -m world_model.v2.proposer.propose --task box --cache DIR [--spec codex:gpt-5.6-sol:high] [--offline] --out plan.json
    Prints the prompt with --print-prompt (no model call)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=S.TASKS)
    ap.add_argument("--spec", default=DEFAULT_SPEC)
    ap.add_argument("--cache", help="response cache dir (required except for --print-prompt)")
    ap.add_argument("--offline", action="store_true", help="replay from the cache only; a miss fails (no network)")
    ap.add_argument("--print-prompt", action="store_true")
    ap.add_argument("--out", help="write {plan, record} JSON here")
    a = ap.parse_args(argv)
    if a.print_prompt:
        print(PR.system(a.task) + "\n\n" + PR.user_prompt(a.task))
        return
    plan, rec = propose(a.task, backend_spec=a.spec, cache_dir=a.cache, offline=a.offline)
    print(json.dumps(dict(plan=plan, record=rec), indent=1, default=str))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(plan=plan, record=rec), indent=1, default=str))


if __name__ == "__main__":
    main()
