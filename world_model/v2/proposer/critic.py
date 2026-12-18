"""proposer/critic.py -- the CRITIC of the actor-critic planning loop (plan S3 / S4, contract 2026-12-15).  SIMULATION ONLY.  The critic is a second model call that reads a refused attempt and
advises the actor; the checkers and HPP still decide (LLM-Modulo: the model is a soft critic, the checkers are the hard critics).

    build_digest(...)       the digest the critic reads: task, constraints, the plan, the failure records (code-computed), the history, the scene digest, the reach map, the what-if answers, the image paths
    CRITIC_SYSTEM / round_prompt(digest, ...)   the system prompt and the round prompt (plain: what it is, what it may change, the reply format)
    advise(...)             one refused attempt -> the critic record: what-if rounds (critic asks tools -> answers -> critic again) inside the critic budget, the last reply validated
                            (proposer/critic_schema.validate_critic_reply); an invalid reply is asked again once with the validator\'s errors, then DROPPED and logged
    actor_block(...)        the text the actor gets in its re-ask: the failure record + the validated advice (+ what the critic's edits would change)
    binding_margin / stalled / repeated_plan   the stop rules of the loop (runs/carry/geom_loop.plan_phase)
    make_backend(spec, ...) the critic's backend: "mock:critic:<variant>" (fixed | whatif | invalid | invented | garbage) or any live spec of proposer/pan/llm.py (own cache dir)

No live call is made here: a live spec needs a cache dir and BIMANUAL_NO_NETWORK=1 makes it replay-only (propose.make_backend).  The critic never sees the sim truth: the digest holds only what the
actor sees (the MEASURED set), code-computed records, renders of the measured model and the answers of what-if queries on the set.

Bounds (AGENTS.md): every number below is ASSUMED unless stated.
  CRITIC_BUDGET = 8        USER 2026-12-15 ("8 actor + 8 critic"): critic requests per world; each what-if round is one request; separate from the actor's 8
  MAX_WHAT_IF_ROUNDS = 2   ASSUMED: tool rounds before the critic must advise (so at most 3 critic requests per refused attempt)
  STALL_ROUNDS = 2         ASSUMED (plan S4, "2 rejections in a row with no gain in the binding margin")
  STALL_GAIN_FRAC = 0.01   ASSUMED: a gain is a margin increase of more than 1 % of the row's limit (floor 1e-6 in the row's unit)
"""
from __future__ import annotations

import json
import math
import time

from world_model.v2.proposer import critic_schema as CS
from world_model.v2.proposer import schema as S
from world_model.v2.proposer.house.lang.backend import Backend

CRITIC_PROMPT_VERSION = "critic2"          # recorded with every critic call
CRITIC_BUDGET = 8                          # USER 2026-12-15
MAX_WHAT_IF_ROUNDS = 2                     # ASSUMED
STALL_ROUNDS = 2                           # ASSUMED
STALL_GAIN_FRAC = 0.01                     # ASSUMED
MAX_REPLAYS = 4                            # ASSUMED (raised 2026-12-15): advised edit sets replayed through the checkers per refused attempt (each edit alone, then all together when there are several); a replay is one compile + HPP solve
DIGEST_MARK = "DIGEST (JSON):"
RETURN_MARK = "Return the JSON object now."

CRITIC_SYSTEM = f"""You are the CRITIC of a planning loop for a two-arm mobile robot (a simulation). Three parts work together:
- The ACTOR (another model call) writes a plan: a JSON list of steps (grasp, lift, move, base_move, place, release) with arguments.
- The CHECKERS and the motion planner (code) admit or refuse the plan. They decide. A refused plan never runs.
- You read one refused attempt and advise the actor. You do not admit or refuse anything. Nothing you say changes a limit, a bound, a clearance, a card or a budget, and you cannot change them.

What you get (one JSON digest): the task and its constraints; the plan that was refused; the failure record(s) computed by code (stage, part, kind, a summary, the plan fields it traces to, named evidence numbers with unit and tag, the original reason strings); the history of earlier plans and their records; a scene digest (the measured set); a reach map; answers to what-if queries you asked earlier; paths of rendered images (attached when present). Every number in the digest was computed by code or measured. The images are views of the measured model, not of the true world.

Your job: explain why the plan was refused, using the numbers of the digest (geometry, reach, free space around the robot, the task goal and its constraints), and say which plan fields to change. Rules:
1. Quote a number only as it stands in the digest (you may convert m to mm or cm, and rad to deg). Do not compute new numbers in the diagnosis. If you need a number you do not have, ask a what-if query instead.
2. The only things you may edit are step arguments of the plan: "steps[i].args.<arg>" (for example steps[2].args.dz), one segment of a route: "steps[i].args.route[j].line" (metres) or "steps[i].args.route[j].turn" (degrees), and the recovery of a step: "recoveries[i]" with a recovery skill name as the value (hold, retrace, set_down or let_go; the steps of one carry part must name the same recovery). Every value you propose must stay inside the plan format's ranges (digest.constraints.plan_format). You may not edit the skill, the why text, the fallback, or anything that is not a plan step argument or a step recovery. The claw tilt (pitch) is not a plan field: the planner solves it (claw tips down up to 30 deg, up up to 10 deg) and the what-if answers already search it.
3. The diagnosis kind comes from this closed list: {", ".join(CS.KINDS)}. Use "other" when the digest does not show the cause, and say so with a low confidence. Do not guess a cause that the digest does not support.
4. Do not advise a plan that is already in the history (same plan id) or a field value that an earlier attempt tried and failed. List what the actor should not retry in do_not_retry (12-hex plan ids from the history, or {{"field": ..., "value": ...}}).
5. What-if queries (read-only questions to the robot model, answered by the same quick checkers; each answer says if it is a proof, a sample, or a refutation): {", ".join(CS.WHAT_IF_QUERIES)}. base_shift has dx, dy (metres) and dyaw (degrees), measured from the current base pose; lead_arm has arm (left or right); approach_from has dir (front, back, left or right: the side of the object the base stands on); roll_flip has no argument. Ask at most {CS.MAX_WHAT_IF} per reply. You may ask in at most {MAX_WHAT_IF_ROUNDS} rounds; on the last round you must give your advice.
6. The actor sees your diagnosis and your edits. It may ignore them. Be short and specific. Do not repeat the actor's own reasoning back to it.

Reply with ONE JSON object and nothing else:
{{"diagnosis": {{"kind": <kind>, "evidence_refs": [<paths in the digest, for example "records[0].evidence.binding_row">], "text": <short diagnosis>}},
 "what_if": [{{"query": <name>, <its arguments>}}, ...],
 "edits": [{{"field": "steps[i].args.<arg>", "value": <new value>, "why": <one sentence>}}, ...],
 "do_not_retry": [<plan id or {{"field": ..., "value": ...}}>, ...],
 "confidence": <number from 0 to 1>}}
A reply with what_if and no edits asks for the answers first. A reply with edits is your advice. Use [] for a list you leave empty."""


def jsonable(x):
    return json.loads(json.dumps(x, default=str))


def build_digest(*, task, constraints, plan, records, history, scene_digest, reach_map=None, what_if_answers=None, images=None, render_overlays=None):
    """the contract's digest: {"task", "constraints", "plan", "records", "history", "scene_digest", "reach_map", "what_if_answers", "images"} + "render_overlays" ([{label, lines}]: the text drawn on each render, code-computed; its numbers count as digest numbers for the validator).
    plan = the actor's plan dict (reply format + plan_id); records = [failure record, ...] of THIS attempt; history = [{"plan_id", "record"}, ...] of the earlier attempts, oldest first."""
    pl = dict(S.reply_of(plan), plan_id=plan.get("plan_id")) if isinstance(plan, dict) and plan.get("status") == "ok" else dict(status="no valid plan", plan_id=None)
    def clean(rec):         # a failure record names the plan args it could be fixed by (plan_field): the claw tilt is not one of them (CS.NOT_PLAN_ARGS)
        if isinstance(rec, dict) and isinstance(rec.get("plan_field"), list):
            rec = dict(rec, plan_field=[f for f in rec["plan_field"] if CS.editable_plan_field(f)])
        return rec
    records = [clean(r) for r in records]
    history = [dict(h, record=clean(h.get("record"))) if isinstance(h, dict) else h for h in history]
    return jsonable(dict(task=task, constraints=constraints, plan=pl, records=list(records), history=list(history), scene_digest=scene_digest, reach_map=reach_map,
                         what_if_answers=list(what_if_answers or []), images=[str(p) for p in (images or [])],
                         render_overlays=list(render_overlays or [])))


REJECTED_MARK = "YOUR LAST REPLY WAS REJECTED BY THE VALIDATOR"


def round_prompt(digest, k, max_rounds, rejected=None):
    """the user prompt of critic round k (0-based) of at most max_rounds + 1 requests; the last one cannot ask tools.  rejected = the validator's errors of the reply just before (a retry): the round is asked again with them."""
    left = max_rounds - k
    head = (f"CRITIC ROUND {k + 1}. "
            + (f"You may still ask what-if queries ({left} round{'s' if left != 1 else ''} left after this reply)." if left > 0
               else "This is the LAST round: give your advice now (a what_if in this reply is ignored)."))
    parts = [head] + ([f"{REJECTED_MARK} (nothing in it was used); fix exactly these errors and reply again:\n- " + "\n- ".join(str(e) for e in rejected)] if rejected else [])
    return "\n\n".join(parts + [DIGEST_MARK + "\n" + json.dumps(digest, sort_keys=True), RETURN_MARK])


# ----------------------------------------------------------------------------------------------------------------------- what the actor gets
def _edit_lines(advice, plan):
    out = []
    pr = S.reply_of(plan) if isinstance(plan, dict) and plan.get("status") == "ok" else {}
    for e in advice.get("edits", []):
        old = CS._get(pr, e["field"])
        out.append(f"- {e['field']}: {json.dumps(old)} -> {json.dumps(e['value'])}   ({e['why']})")
    return out


def actor_block(record, advice, plan=None):
    """the prefix of the actor's re-ask (propose.reask_rejected(prefix=...)): the failure record (code) and, when there is validated advice, the critic's advice.  Advisory text only."""
    parts = []
    if record:
        rec = {k: v for k, v in record.items() if k != "config"}
        parts.append("FAILURE RECORD OF YOUR LAST PLAN (computed by code from the checkers; not a model's opinion):\n" + json.dumps(rec, sort_keys=True))
    if advice:
        dg = advice["diagnosis"]
        lines = [f"CRITIC ADVICE (a second model read the record and the scene numbers; it only advises, the checkers decide, you may ignore it; confidence {advice['confidence']:.2f}):",
                 f"- diagnosis ({dg['kind']}): {dg['text']}"]
        if advice.get("edits"):
            lines.append("- suggested changes to your plan (each stays inside the plan format):")
            lines += ["  " + ln for ln in _edit_lines(advice, plan)]
        if advice.get("do_not_retry"):
            lines.append("- do not retry: " + json.dumps(advice["do_not_retry"]))
        parts.append("\n".join(lines))
    return "\n\n".join(parts) if parts else None


def stand_in_record(stage, reasons, ref=None, reason=None):
    """STAND-IN for backends/failure_record.py (ac-typed-1215): a contract-shaped failure record from the stage and the raw reason strings only.  kind "schema" for a parse / schema rejection, else "other";
    no part, no plan_field, no evidence (nothing is guessed).  The owner replaces it with the real builder at the seam geom_loop._Run.failure_record."""
    rs = [str(r) for r in reasons]
    return dict(stage=stage, part=None, kind="schema" if stage in ("parse", "schema") else "other", summary=(rs[0] if rs else "")[:200], plan_field=[], evidence={}, raw=rs,
                stand_in=True, planner_reason=reason, refusal=(list(ref) if ref else None))


# ----------------------------------------------------------------------------------------------------------------------- stop rules
def binding_margin(record):
    """-> dict(name, margin, limit) of the record's binding row (evidence.binding_row), else None.  Both the plain {"name", "margin", "limit"} and the wrapped {"value": {...}} form are read."""
    ev = (record or {}).get("evidence") or {}
    br = ev.get("binding_row")
    if isinstance(br, dict) and isinstance(br.get("value"), dict):
        br = br["value"]
    if not isinstance(br, dict):
        return None

    def val(x):
        x = x.get("value") if isinstance(x, dict) else x
        return float(x) if CS._is_num(x) else None
    m = val(br.get("margin"))
    return None if m is None else dict(name=str(br.get("name")), margin=m, limit=val(br.get("limit")))


def stalled(series, rounds=STALL_ROUNDS, gain_frac=STALL_GAIN_FRAC):
    """series = binding_margin() of each rejected attempt, oldest first (None when a record has no binding row).  True when the last `rounds` rejections each show no gain over the one before,
    on the SAME row (a different binding row counts as a change, not a stall; a missing margin never stalls)."""
    if len(series) < rounds + 1:
        return False
    tail = series[-(rounds + 1):]
    if any(t is None for t in tail) or len({t["name"] for t in tail}) != 1:
        return False
    for a, b in zip(tail[:-1], tail[1:]):
        eps = max(1e-6, gain_frac * abs(b["limit"] if b["limit"] is not None else 0.0))
        if b["margin"] - a["margin"] > eps:
            return False
    return True


STAGE_ORDER = ("schema", "compile", "planner", "pre_grasp_rows", "admission", "run")      # failure-record stages, earliest first (contract)


PART_ORDER = ("G0", "G1", "G2", "P1", "P2", "P3")      # the parts of a carry plan, earliest first (the grasp parts, then the carry parts): a failure in a later part means the earlier parts were solved


def record_improved(prev, nxt):
    """the failure record `nxt` is better than `prev`: it fails at a LATER stage, or at the same stage in a LATER part (PART_ORDER), or at the same stage and part on the same binding row with a larger margin
    (both margins needed).  Else False."""
    sp, sn = (prev or {}).get("stage"), (nxt or {}).get("stage")
    if sp in STAGE_ORDER and sn in STAGE_ORDER and sp != sn:
        return STAGE_ORDER.index(sn) > STAGE_ORDER.index(sp)
    pp, pn = (prev or {}).get("part"), (nxt or {}).get("part")
    if pp in PART_ORDER and pn in PART_ORDER and pp != pn:
        return PART_ORDER.index(pn) > PART_ORDER.index(pp)
    bp, bn = binding_margin(prev), binding_margin(nxt)
    return bp is not None and bn is not None and bp["name"] == bn["name"] and bn["margin"] > bp["margin"]


def repeated_plan(plan_id, earlier_ids):
    """the actor wrote a plan id that an earlier attempt already had (a livelock)."""
    return plan_id is not None and plan_id in set(i for i in earlier_ids if i is not None)


# ----------------------------------------------------------------------------------------------------------------------- the critic call
def backend_info(spec):
    from world_model.v2.proposer.pan import llm as LLM
    return LLM.info(spec)


def make_backend(spec, cache_dir=None, offline=False, timeout_s=None):
    """the critic's backend.  mock:critic:<variant> -> MockCritic (no cache); a live spec -> propose.make_backend (CachedVLM in `cache_dir`, which must not be the actor's)."""
    if str(spec).startswith("mock:critic"):
        return MockCritic(str(spec).split(":", 2)[2] if str(spec).count(":") >= 2 else "fixed")
    from world_model.v2.proposer import propose as PP
    if not cache_dir:
        raise ValueError("a live critic must have a cache_dir of its own (every request is stored)")
    return PP.make_backend(spec, cache_dir, offline, timeout_s)


def advise(*, backend, budget, spec, digest, plan, task, supports, what_if_fn, images=(), max_what_if_rounds=MAX_WHAT_IF_ROUNDS):
    """one refused attempt -> the critic record.  Each critic request (a what-if round included) charges `budget` (a propose.RequestBudget, the critic's own).  The loop:
         ask the critic; a reply that asks what-ifs is answered by what_if_fn(query) -> answer dict and the critic is asked again with the answers in the digest;
         the last round (max_what_if_rounds) cannot ask; an invalid reply (or an unreadable one) is answered ONCE with the validator\'s errors (a critic request, so inside the budget); a second one in a row, or an exhausted budget, ends it with advice None.
    -> dict(end = "advice" | "invalid" | "parse" | "budget" | "error", advice (validated, or None), validation, rounds [one per request], what_ifs [answers], digest_sha, wall_s, requests, spec,
            model, reasoning, backend, caveats, prompt_version).  Never raises."""
    from world_model.v2.proposer import propose as PP
    info = backend_info(spec)
    t0 = time.time()
    out = dict(end="error", advice=None, validation=None, rounds=[], what_ifs=[], digest_sha=CS.digest_sha(digest), wall_s=None, requests=0, retries=0, spec=spec, model=info["model"],
               reasoning=info["reasoning"], backend=info["backend"], caveats=info["caveats"], prompt_version=CRITIC_PROMPT_VERSION)
    d = dict(digest)
    used0 = budget.used
    try:
        k, errs_prev, retries = 0, None, 0
        while k <= max_what_if_rounds:
            final = k == max_what_if_rounds
            d["what_if_answers"] = jsonable(out["what_ifs"])
            t_req = time.time()
            res = PP.geo_request(round_prompt(d, k, max_what_if_rounds, errs_prev), [str(p) for p in images], backend, budget, system=CRITIC_SYSTEM)
            rnd = dict(round=k, retry=errs_prev is not None, ok=bool(res.get("ok")), request_hash=res.get("request_hash"), cached=res.get("cached"), wall_s=res.get("wall_s"), reply_text=res.get("text"),
                       t_start_unix=round(t_req, 1), cli=PP.cli_summary(res.get("cli")),
                       **({} if res.get("ok") else dict(why=str(res.get("why"))[:300])))
            out["rounds"].append(rnd)
            if not res.get("ok"):
                parse = str(res.get("why", "")).startswith("parse:")
                out["validation"] = dict(ok=False, kind="invalid", errors=[str(res.get("why"))[:300]], warnings=[], n_numbers=0)
                if parse and errs_prev is None:                                  # an unreadable reply: ask once more with the parse error (the retry is a critic request)
                    errs_prev, retries = out["validation"]["errors"], retries + 1
                    continue
                out["end"] = "budget" if res.get("cap") else ("parse" if parse else "error")
                break
            v = CS.validate_critic_reply(res["reply"], d, plan, task, supports, final=final)
            out["validation"] = v.record()
            rnd["validation"] = v.record()
            if not v.ok:
                if errs_prev is None:                                            # first invalid reply in a row: ask once more with the validator's errors (counts against the critic budget)
                    errs_prev, retries = list(v.errors), retries + 1
                    continue
                out["end"] = "invalid"                                           # a second one in a row ends it
                break
            errs_prev = None
            if v.kind == "what_if":
                answers = []
                for q in v.what_if:
                    try:
                        a = what_if_fn(q)
                    except Exception as e:                                   # a tool failure is an answer, not a crash
                        a = dict(query=q["query"], status="invalid", why=f"{type(e).__name__}: {e}"[:200], guarantee=None)
                    a = jsonable(a)
                    a.setdefault("query", q["query"])
                    answers.append(dict(a, args=q["args"]))
                out["what_ifs"] += answers
                k += 1
                continue
            out["end"], out["advice"] = "advice", v.advice
            break
        out["retries"] = retries
    except Exception as e:                                                    # never raises
        out["end"] = "error"
        out["validation"] = dict(ok=False, kind="invalid", errors=[f"{type(e).__name__}: {e}"[:300]], warnings=[], n_numbers=0)
    out["requests"] = budget.used - used0
    out["wall_s"] = round(time.time() - t0, 3)
    return out


# ----------------------------------------------------------------------------------------------------------------------- scripted critics (tests; not models)
MOCK_VARIANTS = ("fixed", "whatif", "invalid", "invented", "garbage", "retry")


def _digest_of(text):
    i = text.index(DIGEST_MARK) + len(DIGEST_MARK)
    obj, _ = json.JSONDecoder().raw_decode(text[i:].lstrip())
    return obj


def _first_edit(digest):
    """a valid edit of the digest's plan: the first drive segment shortened, else the first lift / move argument moved inside its range."""
    steps = (digest.get("plan") or {}).get("steps") or []
    for i, st in enumerate(steps):
        a = st.get("args") or {}
        if st.get("skill") == "base_move" and isinstance(a.get("route"), list):
            for j, seg in enumerate(a["route"]):
                if "line" in seg and CS._is_num(seg["line"]) and abs(seg["line"]) > 0.2:
                    return dict(field=f"steps[{i}].args.route[{j}].line", value=round(0.8 * seg["line"], 3), why="a shorter drive leaves more room")
    for i, st in enumerate(steps):
        a = st.get("args") or {}
        if st.get("skill") == "lift" and CS._is_num(a.get("dz")):
            lo, hi = S.STEP_SKILLS["lift"]["dz"]
            v = min(hi, max(lo, round(a["dz"] + 0.01, 3)))
            if v != a["dz"]:
                return dict(field=f"steps[{i}].args.dz", value=v, why="lift a little higher")
    return None


class MockCritic(Backend):
    """spec "mock:critic:<variant>": a scripted critic (never a model).  fixed = a valid diagnosis of the last record's kind with one valid edit; whatif = asks base_shift once, then as fixed;
    invalid = an edit of a clearance limit and an invented number; invented = valid fields but a number that is not in the digest; garbage = not JSON; retry = invented until the prompt carries the validator's errors, then valid.  Reads the digest out of the prompt."""
    name = "mock-critic"

    def __init__(self, variant="fixed"):
        if variant not in MOCK_VARIANTS:
            raise ValueError(f"unknown mock critic {variant!r}; have {MOCK_VARIANTS}")
        self.variant, self.model, self.reasoning, self.calls = variant, f"mock-critic-{variant}", None, 0

    def _fixed(self, d, text="the refusal follows the failure record", extra=None):
        recs = d.get("records") or []
        kind = recs[-1].get("kind") if recs and recs[-1].get("kind") in CS.KINDS else "other"
        e = _first_edit(d)
        out = dict(diagnosis=dict(kind=kind, evidence_refs=["records[-1]"] if recs else [], text=text), what_if=[], edits=[e] if e else [], do_not_retry=[], confidence=0.5)
        out.update(extra or {})
        return out

    def ask(self, text, images=(), system=None, max_new_tokens=512, temperature=0.0, n=1):
        self.calls += 1
        v = self.variant
        if v == "garbage":
            reply = "I think the plan is fine as it stands."
        else:
            d = _digest_of(text)
            if v == "whatif" and not d.get("what_if_answers") and "LAST round" not in text:
                reply = json.dumps(dict(diagnosis=dict(kind="other", evidence_refs=[], text="I need one answer first"), what_if=[dict(query="base_shift", dx=0.1, dy=0.0, dyaw=0.0)], edits=[], do_not_retry=[], confidence=0.2))
            elif v == "retry":                       # invalid (an invented number) until the validator's errors are in the prompt, then valid
                reply = json.dumps(self._fixed(d) if REJECTED_MARK in text else self._fixed(d, "the arm stops 0.37 m short of the box"))
            elif v == "invalid":
                reply = json.dumps(self._fixed(d, "the clearance of 0.37 m is too small", dict(edits=[dict(field="limits.clearance_min", value=0.0, why="smaller clearance")])))
            elif v == "invented":
                reply = json.dumps(self._fixed(d, "the arm stops 0.37 m short of the box"))
            else:
                reply = json.dumps(self._fixed(d))
        return dict(texts=[reply] * n, seconds=0.0, wall_s=0.0, cached=False, backend=self.name)
