"""proposer/schema_v4.py -- schema v4, the reply of the target-state design (docs/design/vlm_target_states_2026-12-06.md §3, step 8).  SIMULATION ONLY.

The reply is {roles, hypotheses, queries, failure_modes, probes, steps, recoveries, fallback}:
  roles        {role name: entity id}                 the ids come from code; the model never invents object names
  hypotheses   [{about, text, use}]                   words that ORDER choices only (use in HYPOTHESIS_USES); no checker reads them; each is kept with the reading that
                                                      confirmed or contradicted it (Hypothesis.verdict / .reading, empty until a reading exists)
  queries      a query batch (proposer/query_batch.py): ids and references, at most MAX_QUERIES_PER_BATCH, one planning request
  failure_modes, probes   as v3 (schema._failure_modes_probes, reused by import); a `handle.recovery` names a key of `recoveries` = a step id
  steps        [{id, target, keep?, why}]             -> core.types.Target; kinds in FORWARD_KINDS only (hold_still / back_to are recovery / fallback targets)
  recoveries   {step id: [{target, keep?}, ...]}      target kinds in RECOVERY_KINDS only; no motion templates
  fallback     {target, keep?}                        kind in RECOVERY_KINDS, not back_to (nothing has moved yet when it runs)
A target is "hold_still" or an object with ONE kind key: {"holding": obj} | {"on": obj, "support": id, "region"?: id} | {"in": obj, "support": id,
"region"?: id} | {"base_at": region id} | {"base_facing": entity} | {"observed": entity, "view"?: id} | {"released": obj} | {"back_to": step id}.
Every value is an id (a role name or an id a tool returns); a JSON number where an id belongs is rejected with the path of the field.  The validator never repairs.
Which ids a tool really returned is checked by the grounder (it refuses an id that is not a candidate), not here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from world_model.v2.core.types import KEEP_CONSTRAINTS, MAX_QUERIES_PER_BATCH, FORWARD_KINDS, RECOVERY_KINDS, Target
from world_model.v2.proposer import query_batch as QB
from world_model.v2.proposer import schema as S
from world_model.v2.proposer.schema import PlanRejected

SCHEMA_V4 = "v4"
V4_KEYS = ("roles", "hypotheses", "queries", "failure_modes", "probes", "steps", "recoveries", "fallback")
HYPOTHESIS_USES = ("probe choice", "candidate order", "viewpoint choice")      # ASSUMED: the three orderings of design §3 (probes first, candidates first, viewpoint)
VERDICTS = ("confirmed", "contradicted")
_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.\-]*$")                              # ASSUMED: id syntax (letters first, no spaces)
_KIND_KEYS = {          # kind -> (the key that names the kind and holds its main id, required other keys, optional other keys); Target field of each key
    "holding": ("holding", (), ()),      # no grasp field (contract v2, USER 2026-12-07): the planner computes the grasp
    "on": ("on", ("support",), ("region",)),
    "in": ("in", ("support",), ("region",)),
    "base_at": ("base_at", (), ()),
    "base_facing": ("base_facing", (), ()),
    "observed": ("observed", (), ("view",)),
    "released": ("released", (), ()),
    "back_to": ("back_to", (), ()),
}
_MAIN_FIELD = {"holding": "obj", "on": "obj", "in": "obj", "released": "obj", "base_at": "region", "base_facing": "entity", "observed": "entity", "back_to": "step"}
_OBJ_KINDS = ("holding", "on", "in", "released")      # the main id is an object: a role name (or an entity id when the caller lists entities)


@dataclass(frozen=True)
class Hypothesis:
    """a guess in words about a role or variable.  `verdict` / `reading` are the slot for the reading that later confirmed or contradicted it (None until then)."""
    about: str
    text: str
    use: str
    verdict: str | None = None        # "confirmed" | "contradicted" | None
    reading: dict | None = None       # the probe reading / tool answer that decided it (its guarantee type and tags ride inside)

    def with_reading(self, verdict: str, reading: dict) -> "Hypothesis":
        if verdict not in VERDICTS:
            raise ValueError(f"verdict {verdict!r} not in {VERDICTS}")
        return replace(self, verdict=verdict, reading=dict(reading))

    def to_dict(self) -> dict:
        return dict(about=self.about, text=self.text, use=self.use, verdict=self.verdict, reading=self.reading)


@dataclass(frozen=True)
class StepV4:
    id: str
    target: Target
    why: str


@dataclass
class ProposalV4:
    task: str
    roles: dict
    hypotheses: tuple
    queries: list                       # the validated batch (JSON as the model wrote it)
    failure_modes: list
    probes: list
    steps: list                         # list[StepV4]
    recoveries: dict                    # {step id: [Target, ...]}
    fallback: Target
    schema: str = SCHEMA_V4
    proposer: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(status="ok", task=self.task, schema=self.schema, roles=self.roles, hypotheses=[h.to_dict() for h in self.hypotheses], queries=self.queries,
                    failure_modes=self.failure_modes, probes=[dict(skill=p) for p in self.probes],
                    steps=[dict(id=s.id, why=s.why, **entry_dict(s.target)) for s in self.steps],
                    recoveries={k: [entry_dict(t) for t in v] for k, v in self.recoveries.items()},
                    fallback=entry_dict(self.fallback))


def target_dict(t: Target) -> dict | str:
    """the JSON form of a Target's kind and ids (as the model writes it); `keep` goes beside the target (entry_dict)."""
    if t.kind == "hold_still":
        return "hold_still"
    out = {t.kind: getattr(t, _MAIN_FIELD[t.kind])}
    for k in ("support", "region", "view"):
        if getattr(t, k) is not None:
            out[k] = getattr(t, k)
    return out


def entry_dict(t: Target) -> dict:
    """{target, keep?} as a recovery / fallback entry is written."""
    return dict(target=target_dict(t), **({"keep": list(t.keep)} if t.keep else {}))


def _is_id(v) -> bool:
    return isinstance(v, str) and bool(_ID_RE.match(v))


def _id_err(v, path):
    """the error of a non-id value at `path` (None when v is an id)."""
    if isinstance(v, bool) or isinstance(v, (int, float)):
        return f"{path}: a number ({v!r}) where an id is expected; the model picks ids and writes no numbers"
    if isinstance(v, (dict, list)) and S._numbers(v, path):
        return f"{S._numbers(v, path)[0][0]}: a number where an id is expected; the model picks ids and writes no numbers"
    if not _is_id(v):
        return f"{path}: expected an id (a role name or an id a tool returned), got {v!r}"
    return None


def _target(raw, where, roles, entities, step_ids, allowed_kinds, errs, keep_raw=None, *, step_index=None):
    """one target (+ the keep list beside it) -> Target or None (errors appended)."""
    n0 = len(errs)
    keep = keep_raw if keep_raw is not None else []
    if not isinstance(keep, list) or any(not isinstance(k, str) for k in keep):
        errs.append(f"{where}.keep: expected a list of constraint names from {list(KEEP_CONSTRAINTS)}")
    else:
        bad = [k for k in keep if k not in KEEP_CONSTRAINTS]
        if bad:
            errs.append(f"{where}.keep: {bad} not in {list(KEEP_CONSTRAINTS)}")
        if len(set(keep)) != len(keep):
            errs.append(f"{where}.keep: duplicate value")
    tw = f"{where}.target"
    if raw == "hold_still":
        kind, body = "hold_still", {}
    elif isinstance(raw, dict) and raw.get("hold_still") is True and len(raw) == 1:
        kind, body = "hold_still", {}
    elif isinstance(raw, dict):
        kinds = [k for k in raw if k in _KIND_KEYS]
        if len(kinds) != 1:
            errs.append(f"{tw}: exactly one kind key from {sorted(_KIND_KEYS)} (or the string \"hold_still\"), got keys {sorted(raw)}")
            for k, v in raw.items():
                if k not in _KIND_KEYS and not isinstance(v, str):
                    e = _id_err(v, f"{tw}.{k}")
                    if e:
                        errs.append(e)
            return None
        kind = kinds[0]
        body = raw
    else:
        errs.append(f"{tw}: expected \"hold_still\" or an object with a kind key, got {raw!r}"
                    + (f"; {S._numbers(raw, tw)[0][0]} is a number" if S._numbers(raw, tw) else ""))
        return None
    if kind not in allowed_kinds:
        errs.append(f"{tw}: kind {kind!r} not allowed here; have {list(allowed_kinds)}")
        return None
    fields: dict = {}
    if kind != "hold_still":
        main, req, opt = _KIND_KEYS[kind]
        extra = [k for k in body if k != main and k not in req and k not in opt]
        miss = [k for k in req if k not in body]
        if extra:
            errs.append(f"{tw}: unknown keys {extra} for kind {kind!r}; have {[main, *req, *opt]}"
                        + ("; a holding target takes no grasp (the planner computes it)" if kind == "holding" and "grasp" in extra else "")
                        + "; fields: " + ", ".join(f"{tw}.{k}" for k in extra))
        if miss:
            errs.append(f"{tw}: missing keys {miss} for kind {kind!r}")
        for k in body:
            if k == main or k in req or k in opt:
                e = _id_err(body[k], f"{tw}.{k}")
                if e:
                    errs.append(e)
        if len(errs) == n0:
            mv = body[main]
            if kind in _OBJ_KINDS and mv not in roles and (entities is None or mv not in entities):
                errs.append(f"{tw}.{main}: {mv!r} is not a role of the reply; have {sorted(roles)}")
            if kind == "back_to":
                if mv not in step_ids:
                    errs.append(f"{tw}.back_to: {mv!r} is not a step id; have {sorted(step_ids)}")
                elif step_index is not None and step_ids[mv] > step_index:
                    errs.append(f"{tw}.back_to: step {mv!r} comes after the step it recovers")
            if kind in ("on", "in") and body["support"] in roles and entities is not None and roles[body["support"]] not in entities:
                errs.append(f"{tw}.support: role {body['support']!r} names no entity")
            fields[_MAIN_FIELD[kind]] = mv
            for k in ("support", "region", "view"):
                if k in body:
                    fields[k] = body[k]
    if len(errs) > n0:
        return None
    try:
        return Target(kind=kind, keep=tuple(keep), **fields)
    except ValueError as e:                        # the contract's own check
        errs.append(f"{tw}: {e}")
        return None


def validate_v4(d, task, supports=("counter", "shelf"), *, tools=None, entities=None) -> ProposalV4:
    """strict validation of the parsed v4 reply `d` for `task` -> ProposalV4, or PlanRejected('schema', every problem found).  Nothing is repaired.
    tools = the tool map's query skills (names); default query_batch.GROUNDER_QUERIES.  entities = the entity ids the code gave (None: not checked).  `supports` is
    accepted for the dispatcher's signature (v4 steps name support ids as targets, checked by the grounder)."""
    if task not in S.TASKS:
        raise PlanRejected("schema", f"unknown task {task!r}")
    errs: list = []
    if not S._keys(d, V4_KEYS, (), "reply", errs):
        raise PlanRejected("schema", errs)
    ents = set(entities) if entities is not None else None

    # roles
    roles: dict = {}
    if not isinstance(d["roles"], dict) or not d["roles"]:
        errs.append("roles: expected a non-empty object {role name: entity id}")
    else:
        for rn, rv in d["roles"].items():
            if not _is_id(rn):
                errs.append(f"roles: role name {rn!r} is not an id")
                continue
            e = _id_err(rv, f"roles.{rn}")
            if e:
                errs.append(e)
            elif ents is not None and rv not in ents:
                errs.append(f"roles.{rn}: {rv!r} is not an entity id; have {sorted(ents)}")
            else:
                roles[rn] = rv

    # hypotheses
    hyps: list = []
    if not isinstance(d["hypotheses"], list):
        errs.append("hypotheses: expected a list")
    else:
        for i, h in enumerate(d["hypotheses"]):
            w = f"hypotheses[{i}]"
            n0 = len(errs)
            if not S._keys(h, ("about", "text", "use"), (), w, errs):
                continue
            nums = S._numbers(h, w)
            if nums:
                errs.append(f"{nums[0][0]}: a number; a hypothesis is words only (it orders choices, no checker reads it)")
            if not _is_id(h["about"]):
                errs.append(f"{w}.about: expected a role name or an entity id, got {h['about']!r}")
            elif h["about"] not in roles and ents is not None and h["about"] not in ents and not S._geometry_field(h["about"]):
                errs.append(f"{w}.about: {h['about']!r} is neither a role, an entity id nor a geometry field; have roles {sorted(roles)}")
            if not S._text_ok(h["text"]):
                errs.append(f"{w}.text: must be a non-empty string of at most {S.MAX_WHY} characters")
            if h["use"] not in HYPOTHESIS_USES:
                errs.append(f"{w}.use: must be one of {list(HYPOTHESIS_USES)}")
            if len(errs) == n0:
                hyps.append(Hypothesis(h["about"], h["text"].strip(), h["use"]))

    # queries (a batch)
    qerrs = QB.batch_errors(d["queries"], tools if tools is not None else QB.GROUNDER_QUERIES, ids_only=True, max_queries=MAX_QUERIES_PER_BATCH)
    errs += qerrs

    # steps
    steps: list = []
    step_ids: dict = {}
    raw_steps = d["steps"]
    if not isinstance(raw_steps, list) or not raw_steps:
        errs.append("steps: expected a non-empty list")
        raw_steps = []
    elif len(raw_steps) > S.MAX_STEPS:
        errs.append(f"steps: {len(raw_steps)} steps, at most {S.MAX_STEPS}")
    for i, st in enumerate(raw_steps):
        w = f"steps[{i}]"
        if not S._keys(st, ("id", "target", "why"), ("keep",), w, errs):
            continue
        if not _is_id(st["id"]):
            errs.append(f"{w}.id: expected an id (string), got {st['id']!r}")
        elif st["id"] in step_ids:
            errs.append(f"{w}.id: duplicate step id {st['id']!r}")
        else:
            step_ids[st["id"]] = i
    for i, st in enumerate(raw_steps):
        w = f"steps[{i}]"
        if not isinstance(st, dict) or not {"id", "target", "why"} <= set(st):
            continue
        if not S._text_ok(st["why"]):
            errs.append(f"{w}.why: must be a non-empty string of at most {S.MAX_WHY} characters")
        t = _target(st["target"], w, roles, ents, step_ids, FORWARD_KINDS, errs, st.get("keep"), step_index=i)
        if t is not None and _is_id(st["id"]) and step_ids.get(st["id"]) == i and S._text_ok(st["why"]):
            steps.append(StepV4(st["id"], t, st["why"].strip()))

    # recoveries: {step id: [{target, keep?}]}
    recs: dict = {}
    if not isinstance(d["recoveries"], dict):
        errs.append("recoveries: expected an object {step id: [target entries]}")
    else:
        for sid, lst in d["recoveries"].items():
            w = f"recoveries.{sid}"
            if sid not in step_ids:
                errs.append(f"{w}: not a step id; have {sorted(step_ids)}")
                continue
            if not isinstance(lst, list) or not lst:
                errs.append(f"{w}: expected a non-empty list of {{target, keep?}} entries")
                continue
            out = []
            for j, e in enumerate(lst):
                if not S._keys(e, ("target",), ("keep",), f"{w}[{j}]", errs):
                    continue
                t = _target(e["target"], f"{w}[{j}]", roles, ents, step_ids, RECOVERY_KINDS, errs, e.get("keep"), step_index=step_ids[sid])
                if t is not None:
                    out.append(t)
            if len(out) == len(lst):
                recs[sid] = out

    # fallback
    fb = None
    if S._keys(d["fallback"], ("target",), ("keep",), "fallback", errs):
        fb = _target(d["fallback"]["target"], "fallback", roles, ents, step_ids, tuple(k for k in RECOVERY_KINDS if k != "back_to"), errs, d["fallback"].get("keep"))

    # failure modes and probes: v3's rules by import
    fms, probes = S._failure_modes_probes(d["failure_modes"], d["probes"], errs, n_steps=len(raw_steps) if isinstance(raw_steps, list) else 0,
                                          recovery_ids=set(d["recoveries"]) if isinstance(d["recoveries"], dict) else set())
    errs += [f"probes: a number ({x!r}) at {w}; the model writes no numbers" for w, x in S._numbers(d["probes"], "probes")]
    if isinstance(d["failure_modes"], list):
        errs += [f"failure_modes: a number ({x!r}) at {w}; numbers are allowed only in the step indices of a failure mode"
                 for w, x in S._numbers([{k: v for k, v in e.items() if k != "steps"} if isinstance(e, dict) else e for e in d["failure_modes"]], "failure_modes")]
    if errs:
        raise PlanRejected("schema", errs)
    return ProposalV4(task, dict(roles), tuple(hyps), list(d["queries"]), fms, probes, steps, recs, fb)


def validate_reply_v4(text, task, supports=("counter", "shelf"), **kw) -> ProposalV4:
    return validate_v4(S.parse_reply(text), task, supports, **kw)
