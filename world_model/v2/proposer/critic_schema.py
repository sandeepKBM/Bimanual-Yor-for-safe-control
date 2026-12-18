"""proposer/critic_schema.py -- the reply format of the CRITIC and its validator (actor-critic plan S3, contract 2026-12-15).  PURE: no physics, no network, no adapters.

The critic is advisory.  The checkers and HPP admit or refuse a plan; nothing the critic says changes a limit, a bound, a clearance, a card or a budget.  This module is the
gate between the critic's reply and the actor: a reply that breaks a rule is DROPPED (the actor then gets the failure record only), never repaired.

Reply (ONE JSON object):
  {"diagnosis": {"kind": <KINDS>, "evidence_refs": [<ref>, ...], "text": str},
   "what_if":   [{"query": <WHAT_IF_QUERIES>, <args flat or under "args">}, ...],          optional, at most MAX_WHAT_IF
   "edits":     [{"field": "steps[i].args.<arg>" | "steps[i].args.route[j].line|turn" | "recoveries[i]", "value": ..., "why": str}, ...],   at most MAX_EDITS
                (recoveries[i]: the first recovery of step i; the value is a recovery skill name of schema.RECOVERY_SKILLS)
   "do_not_retry": [<plan id> | {"field": ..., "value": ...}, ...],
   "confidence": number in [0, 1]}
A reply with `what_if` and no `edits` asks for the tools first (the loop answers and asks again; critic.advise).  With `final=True` (the last round) a `what_if` is ignored (warning).

validate_critic_reply(reply, digest, plan, task, supports, final=False) -> Validation
  errors (any one -> ok False, advice None):
    - a key outside REPLY_KEYS (no "limit", "budget", ... key can exist), a wrong type, a missing key;
    - diagnosis.kind not in KINDS (the closed vocabulary of the failure record); an evidence_ref that does not resolve in the digest;
    - an edit field outside the grammar above (only plan step arguments and the first recovery skill of a step (recoveries[i]) are editable: not skill, why, fallback, nor any limit / bound / clearance / card / budget / margin);
    - an edit that makes the plan break the plan schema (proposer/schema.validate: the ASSUMED outer ranges, the enums, the shape rules), so every value is inside the schema range;
    - a number quoted in diagnosis.text, an edit's why or a do_not_retry value that is not in the digest (see numbers_in / number_known), the edit values of the same reply excepted.  A quoted number
      is known when it equals a digest number at the written precision (x1), or under a unit conversion the text names next to it (5 mm = 0.005 m, 3 deg = 0.0524 rad); "5e-3" is read as 0.005;
    - a do_not_retry plan id that is not in the history (or the current plan), a do_not_retry field value that no editable plan field can take (the schema check of an edit), a value of over MAX_DNR_VALUE_CHARS characters;
    - an edit that leaves one carry part with two recovery skills (proposer/compile.recovery_part_errors on the edited plan);
    - a what_if outside WHAT_IF_QUERIES or with an unknown / non-finite / out-of-range argument.
  warnings (advice kept): a no-op edit (dropped from the advice), a what_if ignored in the final round.

Bounds (AGENTS.md "Bounds and assumptions"): MAX_EDITS, MAX_WHAT_IF, MAX_DO_NOT_RETRY, MAX_TEXT, the what-if argument ranges and the free integers are ASSUMED (a number we chose); see the tags at each.
KINDS is the contract's closed list (= backends/failure_record `kind`).
"""
from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field

from world_model.v2.proposer import geo_schema as GSC
from world_model.v2.proposer import schema as S

KINDS = ("ik_unreachable", "joint_limit", "start_in_collision", "goal_in_collision", "no_path_timeout", "no_path_blocked", "closed_chain_jump", "clearance_below_min", "card_out_of_range",
         "tip_margin", "claw_load", "torque", "tilt", "release_blocked", "stop_during_run", "schema", "other")          # the contract (actor_critic_contract.md), frozen
REPLY_KEYS = ("diagnosis", "what_if", "edits", "do_not_retry", "confidence")
REQUIRED_KEYS = ("diagnosis", "confidence")

MAX_EDITS = 6                 # ASSUMED: edits per reply (a plan has at most MAX_STEPS = 8 steps; a few fields explain one failure)
MAX_WHAT_IF = 4               # ASSUMED: = geo_schema.MAX_QUERIES_PER_ROUND (owner default 11-20)
MAX_DO_NOT_RETRY = 8          # ASSUMED
MAX_TEXT = 1200               # ASSUMED: characters of diagnosis.text
MAX_DNR_VALUE_CHARS = 200     # ASSUMED (review 2026-12-15, approved plan): characters of the JSON of one do_not_retry value
FREE_INT_MAX = S.MAX_STEPS    # ASSUMED: a plain integer 0..MAX_STEPS in a text is a step number / count, not a measurement; it need not be in the digest

# what-if queries (contract: base_shift {dx, dy, dyaw}, roll_flip {}, lead_arm {arm}, approach_from {dir}).  Argument ranges ASSUMED (the contract names the arguments, not their units or ranges):
# dx, dy in metres, dyaw in DEGREES (the units of backends/model_query.base_shift; integration 12-15 fixed a radians / degrees mismatch), dir one of geo_schema.APPROACH_DIRS.
WHAT_IF_QUERIES = {"base_shift": {"dx": (-1.0, 1.0), "dy": (-1.0, 1.0), "dyaw": (-180.0, 180.0)},
                   "roll_flip": {},
                   "lead_arm": {"arm": ("left", "right")},
                   "approach_from": {"dir": GSC.APPROACH_DIRS}}
WHAT_IF_TAG = "ASSUMED argument ranges and units (dx, dy [m] <= 1.0; dyaw [deg] <= 180; arm left|right; dir front|back|left|right); the contract names the arguments only"

_PLAN_ID = re.compile(r"^[0-9a-f]{12}$")
_PLAN_ID_IN_TEXT = re.compile(r"\b[0-9a-f]{12}\b")
_FIELD_ARG = re.compile(r"^steps\[(\d+)\]\.args\.([A-Za-z_]\w*)$")
_FIELD_SEG = re.compile(r"^steps\[(\d+)\]\.args\.route\[(\d+)\]\.(line|turn)$")
_FIELD_REC = re.compile(r"^recoveries\[(\d+)\]$")        # the recovery skill the actor gave step i (the FIRST one: the only one executed); the value is a recovery skill name (schema.RECOVERY_SKILLS)
_FORBIDDEN_WORD = re.compile(r"limit|bound|clearance|card|budget|margin|tol|torque|payload|friction|force|mass", re.I)
# a number in a text: not part of a word (G1, w02, x2), not an index in brackets, not a fraction tail.  Forms: 12, -0.05, 5e-3, 1.5E3 (alt 1); a decimal or an exponent number glued to letters, dx0.25 / v5e-3 (alt 2)
_EXP = r"(?:[eE][-+]?\d+)?"
_NUM = re.compile(rf"(?<![\w.\[])(-?\d+(?:\.\d+)?{_EXP})(?!\d|\.\d|\])|(?<=[A-Za-z_])(-?\d+\.\d+{_EXP}|-?\d+[eE][-+]?\d+)(?!\d|\.\d|\])")
_UNIT_AFTER = re.compile(r"\s?(mm|cm|m|rad|deg|degrees|degree|\u00b0)(?![A-Za-z])")        # the unit the text names next to a number: "5 mm", "0.31m", "12 deg", "57.3\u00b0"
_UNIT_NAME = {"mm": "mm", "cm": "cm", "m": "m", "rad": "rad", "deg": "deg", "degrees": "deg", "degree": "deg", "\u00b0": "deg"}
# MODEL: a text number q written in unit U equals a digest number v (in the other unit of the pair) when q ~ v * f; the digest is mostly SI (m, rad), so mm = 1000 m, cm = 100 m, deg = 57.2958 rad.
# Only the unit the TEXT names next to the number opens a conversion; with no unit (or the same unit) only x1 counts.
_UNIT_FACTORS = {"mm": (1000.0,), "cm": (100.0,), "m": (1.0 / 1000.0, 1.0 / 100.0), "deg": (180.0 / math.pi,), "rad": (math.pi / 180.0,)}


@dataclass
class Validation:
    ok: bool
    kind: str = "invalid"             # "advice" | "what_if" | "invalid"
    advice: dict | None = None        # normalised: diagnosis, what_if ([] when none), edits (valid, non-no-op), do_not_retry, confidence
    what_if: list = field(default_factory=list)      # the normalised what-if queries when kind == "what_if"
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    n_numbers: int = 0                # quoted numbers checked

    def record(self):
        return dict(ok=self.ok, kind=self.kind, errors=list(self.errors), warnings=list(self.warnings), n_numbers=self.n_numbers)


# ----------------------------------------------------------------------------------------------------------------------- numbers
def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def numbers_in(obj, skip_keys=("images", "digest_sha")):
    """every finite number of `obj` (numeric leaves, and the number tokens of its strings), as a sorted list of floats.  Image paths are skipped."""
    out = set()

    def walk(x):
        if isinstance(x, bool):
            return
        if _is_num(x):
            out.add(float(x))
        elif isinstance(x, str):
            for q, _d, _i in _quoted(x):
                out.add(q)
        elif isinstance(x, dict):
            for k, v in x.items():
                if k not in skip_keys:
                    walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    walk(obj)
    return sorted(out)


def _token(tok):
    """a number token ("12", "-0.05", "5e-3") -> (value, decimals as written, is_integer_token).  decimals of a mantissa m e x = max(0, decimals(m) - x): 5e-3 = 0.005 is written to 3 decimals."""
    mant, _, ex = tok.lower().partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    x = int(ex) if ex else 0
    return float(tok), max(0, dec - x), ("." not in mant and not ex)


def _quoted_units(text):
    """-> [(value, decimals, is_integer_token, unit | None)] of the number tokens of `text` (plan ids removed first); unit = "mm" | "cm" | "m" | "rad" | "deg" when the text names it right after the number."""
    t = _PLAN_ID_IN_TEXT.sub(" ", str(text))
    out = []
    for m in _NUM.finditer(t):
        u = _UNIT_AFTER.match(t, m.end())
        out.append(_token(m.group(1) or m.group(2)) + (_UNIT_NAME[u.group(1)] if u else None,))
    return out


def _quoted(text):
    """-> [(value, decimals, is_integer_token)] of the number tokens of `text` (plan ids removed first)."""
    return [q[:3] for q in _quoted_units(text)]


def number_known(q, decimals, known, unit=None):
    """is the quoted number q (written with `decimals` decimals) one of the `known` numbers, rounded as written?  Under x1 always; under a unit conversion (_UNIT_FACTORS: m <-> mm, m <-> cm, rad <-> deg) only when
    the text named `unit` next to the number (a bare number never gets a conversion: with the old four factors an invented 2-decimal number matched a 400-number digest far too often)."""
    tol = 0.5 * 10.0 ** (-decimals) + 1e-9
    fs = (1.0,) + _UNIT_FACTORS.get(unit, ())
    for v in known:
        for f in fs:
            if abs(abs(q) - abs(v * f)) <= tol:        # magnitudes: "7.0 mm into the counter" quotes the printed -7.0 mm
                return True
    return False


def unknown_numbers(text, known, extra=()):
    """the number tokens of `text` that are not in `known` (nor in `extra`, nor a free small integer): [token value, ...]."""
    bad = []
    ex = list(extra)
    for q, dec, is_int, unit in _quoted_units(text):
        if is_int and 0 <= q <= FREE_INT_MAX:
            continue
        if number_known(q, dec, known, unit) or number_known(q, dec, ex, unit):
            continue
        bad.append(q)
    return bad


# ----------------------------------------------------------------------------------------------------------------------- refs
def resolve_ref(digest, ref):
    """does `ref` resolve in the digest?  A dotted / bracketed path ("records[0].evidence.binding_row", "plan.steps[1]") or a bare key of some record's evidence ("binding_row")."""
    if not isinstance(ref, str) or not ref.strip():
        return False
    toks = re.findall(r"[^.\[\]]+", ref.strip())
    cur = digest
    ok = True
    for t in toks:
        if isinstance(cur, dict) and t in cur:
            cur = cur[t]
        elif isinstance(cur, list) and t.lstrip("-").isdigit() and -len(cur) <= int(t) < len(cur):
            cur = cur[int(t)]
        else:
            ok = False
            break
    if ok:
        return True
    if len(toks) == 1:
        for rec in list(digest.get("records") or []) + [h.get("record") for h in (digest.get("history") or []) if isinstance(h, dict)]:
            if isinstance(rec, dict) and toks[0] in (rec.get("evidence") or {}):
                return True
    return False


# ----------------------------------------------------------------------------------------------------------------------- edits
def _apply(plan_reply, field_, value):
    """set `field_` of the (deep-copied) plan reply to value; returns an error text or None."""
    m = _FIELD_SEG.match(field_)
    if m:
        i, j, key = int(m.group(1)), int(m.group(2)), m.group(3)
        try:
            seg = plan_reply["steps"][i]["args"]["route"][j]
        except (KeyError, IndexError, TypeError):
            return f"{field_}: no such route segment in the plan"
        if key not in seg:
            return f"{field_}: segment {j} of the route is a {next(iter(seg))!r} segment (its key is not editable)"
        seg[key] = value
        return None
    m = _FIELD_REC.match(field_)
    if m:
        i = int(m.group(1))
        if not (isinstance(value, str) and value in S.RECOVERY_SKILLS):
            return f"{field_}: the value must be a recovery skill name, one of {list(S.RECOVERY_SKILLS)}, got {value!r}"
        try:
            n_steps = len(plan_reply["steps"])
        except (KeyError, TypeError):
            return "the plan has no steps"
        if not 0 <= i < n_steps:
            return f"{field_}: the plan has no step {i}"
        rec = plan_reply.setdefault("recoveries", {})
        lst = rec.get(str(i))
        if isinstance(lst, list) and lst and isinstance(lst[0], dict):
            lst[0] = {k: v for k, v in lst[0].items() if k != "covers"} | dict(skill=value)            # the first recovery is the one executed; the others stay
        else:
            rec[str(i)] = [dict(skill=value, args={})] + (lst[1:] if isinstance(lst, list) else [])
        return None
    m = _FIELD_ARG.match(field_)
    if not m:
        return f"{field_!r}: not an editable plan field (editable: steps[i].args.<arg>, steps[i].args.route[j].line|turn, recoveries[i])"
    i, name = int(m.group(1)), m.group(2)
    try:
        args = plan_reply["steps"][i]["args"]
    except (KeyError, IndexError, TypeError):
        return f"{field_}: the plan has no step {i}"
    if name not in args:
        return f"{field_}: step {i} ({plan_reply['steps'][i].get('skill')}) has no argument {name!r}; has {sorted(args)}"
    args[name] = value
    return None


def apply_edits(plan, edits):
    """the plan dict `plan` (a status-ok plan of the actor) with `edits` ([{"field", "value", ...}], already validated advice) applied to a deep copy -> (edited plan dict | None, error | None).
    The edited plan has no plan_id (the compile recomputes it); nothing here admits it: the caller runs it through the checkers (geom_loop._Run.replay_advice)."""
    if not (isinstance(plan, dict) and plan.get("status", "ok") == "ok" and "steps" in plan):
        return None, "the attempt has no valid plan to edit"
    out = copy.deepcopy(plan)
    out.pop("plan_id", None)
    for e in edits:
        err = _apply(out, e["field"], copy.deepcopy(e["value"]))
        if err:
            return None, err
    return out, None


def _get(plan_reply, field_):
    m = _FIELD_SEG.match(field_)
    try:
        if m:
            return plan_reply["steps"][int(m.group(1))]["args"]["route"][int(m.group(2))][m.group(3)]
        m = _FIELD_REC.match(field_)
        if m:
            return plan_reply["recoveries"][m.group(1)][0]["skill"]
        m = _FIELD_ARG.match(field_)
        return plan_reply["steps"][int(m.group(1))]["args"][m.group(2)]
    except Exception:
        return None


NOT_PLAN_ARGS = ("pitch_deg",)     # USER 2026-12-15: the claw tilt is solved by the planner (HPP, -10..+30 deg); no plan field carries it, so no edit or do_not_retry may name it


def editable_plan_field(field_):
    """False for a plan field the critic may not name (the claw tilt); True otherwise (the shape is checked by _field_errors)."""
    m = _FIELD_ARG.match(field_) if isinstance(field_, str) else None
    return not (m and m.group(2) in NOT_PLAN_ARGS)


def _field_errors(field_):
    if not isinstance(field_, str):
        return [f"edit field must be a string, got {type(field_).__name__}"]
    if not editable_plan_field(field_):
        return [f"{field_!r}: the claw tilt is solved by the planner (-10..+30 deg); it is not a plan field and cannot be edited"]
    if _FORBIDDEN_WORD.search(field_) and not (_FIELD_ARG.match(field_) or _FIELD_SEG.match(field_) or _FIELD_REC.match(field_)):
        return [f"{field_!r}: a limit, bound, clearance, card, budget or margin is not editable by the critic (the checkers own them)"]
    if not (_FIELD_ARG.match(field_) or _FIELD_SEG.match(field_) or _FIELD_REC.match(field_)):
        return [f"{field_!r}: not an editable plan field (editable: steps[i].args.<arg>, steps[i].args.route[j].line|turn, recoveries[i])"]
    return []


def _recovery_steps(reply):
    """the compiled-step shape proposer/compile.recovery_part_errors reads (index, skill, backup, phase) from a plan REPLY: backup = the first recovery of the step; phase "pre_grasp" for a leading base_move with `arms`,
    "grasp" for the grasp step (as proposer/compile._compile_plan tags them); a step without a recovery is left out."""
    out = []
    for i, st in enumerate(reply.get("steps") or []):
        if not isinstance(st, dict):
            continue
        rs = (reply.get("recoveries") or {}).get(str(i)) or []
        if not (rs and isinstance(rs[0], dict) and rs[0].get("skill")):
            continue
        sk, args = st.get("skill"), (st.get("args") if isinstance(st.get("args"), dict) else {})
        phase = "grasp" if sk == "grasp" else ("pre_grasp" if (i == 0 and sk == "base_move" and "arms" in args) else None)
        out.append(dict(index=i, skill=sk, backup=rs[0]["skill"], phase=phase))
    return out


def _flat_numbers(v):
    out = []
    if _is_num(v):
        out.append(float(v))
    elif isinstance(v, (list, tuple)):
        for x in v:
            out += _flat_numbers(x)
    elif isinstance(v, dict):
        for x in v.values():
            out += _flat_numbers(x)
    return out


def _check_what_if(items, errs):
    out = []
    if not isinstance(items, list):
        errs.append("what_if: must be a list")
        return out
    if len(items) > MAX_WHAT_IF:
        errs.append(f"what_if: {len(items)} queries, at most {MAX_WHAT_IF}")
    for k, q in enumerate(items[:MAX_WHAT_IF]):
        w = f"what_if[{k}]"
        if not isinstance(q, dict) or q.get("query") not in WHAT_IF_QUERIES:
            errs.append(f"{w}: 'query' must be one of {list(WHAT_IF_QUERIES)}")
            continue
        name = q["query"]
        args = q["args"] if isinstance(q.get("args"), dict) else {a: b for a, b in q.items() if a not in ("query", "args")}
        spec = WHAT_IF_QUERIES[name]
        bad = sorted(set(args) - set(spec))
        miss = sorted(set(spec) - set(args))
        if bad or miss:
            errs.append(f"{w} ({name}): arguments must be exactly {sorted(spec)} (unknown {bad}, missing {miss})")
            continue
        for a, rng in spec.items():
            v = args[a]
            if rng == "str":
                if not (isinstance(v, str) and 0 < len(v) <= 20):
                    errs.append(f"{w}.{a}: must be a short string")
            elif isinstance(rng, tuple) and all(_is_num(r) for r in rng):
                if not _is_num(v) or not rng[0] <= v <= rng[1]:
                    errs.append(f"{w}.{a}: must be a finite number in [{rng[0]:.4g}, {rng[1]:.4g}], got {v!r}")
            elif v not in rng:
                errs.append(f"{w}.{a}: must be one of {list(rng)}, got {v!r}")
        out.append(dict(query=name, args=dict(args)))
    return out


# ----------------------------------------------------------------------------------------------------------------------- the validator
def validate_critic_reply(reply, digest, plan, task, supports, final=False) -> Validation:
    """see the module doc.  `plan` = the plan dict the actor wrote (a validated plan, status "ok"; or None / a rejected-plan dict: no edit can be made then); `digest` = the dict the critic was shown."""
    errs, warns = [], []
    if not isinstance(reply, dict):
        return Validation(False, errors=[f"reply: must be a JSON object, got {type(reply).__name__}"])
    extra = [k for k in reply if k not in REPLY_KEYS]
    if extra:
        errs.append(f"reply: unknown keys {extra}; the keys are {list(REPLY_KEYS)} (no key can set a limit, bound, clearance, card or budget)")
    miss = [k for k in REQUIRED_KEYS if k not in reply]
    if miss:
        errs.append(f"reply: missing keys {miss}")
    if errs:
        return Validation(False, errors=errs)
    known = numbers_in(digest)
    n_checked = 0

    # --- diagnosis
    dg = reply["diagnosis"]
    if not isinstance(dg, dict) or set(dg) != {"kind", "evidence_refs", "text"}:
        errs.append("diagnosis: must be an object with exactly the keys kind, evidence_refs, text")
        dg = {}
    else:
        if dg["kind"] not in KINDS:
            errs.append(f"diagnosis.kind: {dg['kind']!r} not in {list(KINDS)}")
        if not isinstance(dg["evidence_refs"], list) or not all(isinstance(r, str) for r in dg["evidence_refs"]):
            errs.append("diagnosis.evidence_refs: must be a list of strings")
        else:
            for r in dg["evidence_refs"]:
                if not resolve_ref(digest, r):
                    errs.append(f"diagnosis.evidence_refs: {r!r} is not in the digest")
        if not (isinstance(dg["text"], str) and dg["text"].strip() and len(dg["text"]) <= MAX_TEXT):
            errs.append(f"diagnosis.text: must be a non-empty string of at most {MAX_TEXT} characters")
    # --- confidence
    c = reply["confidence"]
    if not (_is_num(c) and 0.0 <= c <= 1.0):
        errs.append(f"confidence: must be a number in [0, 1], got {c!r}")
    # --- what_if
    wi = _check_what_if(reply.get("what_if", []) or [], errs) if "what_if" in reply else []
    # --- edits
    raw_edits = reply.get("edits", []) or []
    edits, edit_values = [], []
    if not isinstance(raw_edits, list):
        errs.append("edits: must be a list")
        raw_edits = []
    if len(raw_edits) > MAX_EDITS:
        errs.append(f"edits: {len(raw_edits)} edits, at most {MAX_EDITS}")
    fields_seen = set()
    plan_ok = isinstance(plan, dict) and plan.get("status", "ok") == "ok" and "steps" in plan
    if raw_edits and not plan_ok:
        errs.append("edits: the rejected attempt has no valid plan to edit")
    base = copy.deepcopy(S.reply_of(plan)) if plan_ok and raw_edits else None
    edited = copy.deepcopy(base) if base is not None else None
    for k, e in enumerate(raw_edits[:MAX_EDITS]):
        w = f"edits[{k}]"
        if not isinstance(e, dict) or set(e) != {"field", "value", "why"}:
            errs.append(f"{w}: must be an object with exactly the keys field, value, why")
            continue
        fe = _field_errors(e["field"])
        if fe:
            errs += [f"{w}: {x}" for x in fe]
            continue
        if not (isinstance(e["why"], str) and e["why"].strip() and len(e["why"]) <= S.MAX_WHY):
            errs.append(f"{w}.why: must be a non-empty string of at most {S.MAX_WHY} characters")
        if e["field"] in fields_seen:
            errs.append(f"{w}: the field {e['field']!r} is edited twice")
            continue
        fields_seen.add(e["field"])
        if edited is None:
            continue
        old = _get(base, e["field"])
        ae = _apply(edited, e["field"], copy.deepcopy(e["value"]))
        if ae:
            errs.append(f"{w}: {ae}")
            continue
        if old == e["value"]:
            warns.append(f"{w}: no-op edit (the field already has this value); dropped")
            continue
        edits.append(dict(field=e["field"], value=e["value"], why=e["why"].strip()))
        edit_values += _flat_numbers(e["value"])
    if edited is not None and edits and not [x for x in errs if x.startswith("edits[")]:
        try:
            S.validate(edited, task, tuple(supports))
        except S.PlanRejected as ex:
            errs.append("edits: the edited plan breaks the plan schema (every value must be inside the schema range): " + "; ".join(ex.reasons)[:600])
        else:
            from world_model.v2.proposer.compile import recovery_part_errors      # the compile's own rule (one recovery skill per carry part), asked on the edited plan before it is advised
            rp = recovery_part_errors(_recovery_steps(edited))
            if rp:
                errs.append("edits: the edited plan gives one carry part two recovery skills (recovery_part_errors): " + "; ".join(rp)[:600])
    # --- do_not_retry
    dnr = reply.get("do_not_retry", []) or []
    if not isinstance(dnr, list) or len(dnr) > MAX_DO_NOT_RETRY:
        errs.append(f"do_not_retry: must be a list of at most {MAX_DO_NOT_RETRY} items")
        dnr = []
    dnr_ok = []
    seen_ids = {h.get("plan_id") for h in (digest.get("history") or []) if isinstance(h, dict)} | {(digest.get("plan") or {}).get("plan_id") if isinstance(digest.get("plan"), dict) else None,
                                                                                                   plan.get("plan_id") if isinstance(plan, dict) else None}
    seen_ids.discard(None)
    for k, it in enumerate(dnr):
        w = f"do_not_retry[{k}]"
        if isinstance(it, str) and _PLAN_ID.match(it):
            if it not in seen_ids:
                errs.append(f"{w}: the plan id {it} is not in the history of this world (the rejected attempts and the current plan)")
                continue
            dnr_ok.append(it)
        elif isinstance(it, dict) and set(it) == {"field", "value"}:
            fe = _field_errors(it["field"])
            if fe:
                errs += [f"{w}: {x}" for x in fe]
                continue
            if len(json.dumps(it["value"], default=str)) > MAX_DNR_VALUE_CHARS:
                errs.append(f"{w}: the value is longer than {MAX_DNR_VALUE_CHARS} characters")
                continue
            if not plan_ok:
                errs.append(f"{w}: the attempt has no valid plan, so no plan field can be named")
                continue
            probe = copy.deepcopy(S.reply_of(plan))                    # the value must be one the editable field can take: the same checks as an edit (field exists, schema range)
            ae = _apply(probe, it["field"], copy.deepcopy(it["value"]))
            if ae:
                errs.append(f"{w}: {ae}")
                continue
            try:
                S.validate(probe, task, tuple(supports))
            except S.PlanRejected as ex:
                errs.append(f"{w}: the value is not one the plan field can take (plan schema): " + "; ".join(ex.reasons)[:300])
                continue
            for q in _flat_numbers(it["value"]):
                n_checked += 1
                if not number_known(q, 6, known) and not number_known(q, 6, edit_values):
                    errs.append(f"{w}: the number {q:g} is not in the digest")
            dnr_ok.append(dict(field=it["field"], value=it["value"]))
        else:
            errs.append(f"{w}: must be a 12-hex plan id or {{\"field\", \"value\"}}")
    # --- numbers quoted in the text
    texts = [("diagnosis.text", dg.get("text", ""))] + [(f"edits[{k}].why", e["why"]) for k, e in enumerate(raw_edits[:MAX_EDITS]) if isinstance(e, dict) and isinstance(e.get("why"), str)]
    for name, t in texts:
        n_checked += len(_quoted(t))
        bad = unknown_numbers(t, known, edit_values)
        if bad:
            errs.append(f"{name}: the number(s) {[f'{b:g}' for b in bad]} are not in the digest (quote only numbers of the digest)")
    if errs:
        return Validation(False, errors=errs, warnings=warns, n_numbers=n_checked)
    # --- kind of reply
    if wi and not edits and not final:
        return Validation(True, kind="what_if", what_if=wi, warnings=warns, n_numbers=n_checked,
                          advice=dict(diagnosis=dg, what_if=wi, edits=[], do_not_retry=dnr_ok, confidence=float(c)))
    if wi:
        warns.append("what_if ignored: " + ("the final round" if final else "the reply also has edits (it is advice)"))
    return Validation(True, kind="advice", warnings=warns, n_numbers=n_checked,
                      advice=dict(diagnosis=dict(dg), what_if=[], edits=edits, do_not_retry=dnr_ok, confidence=float(c)))


def digest_sha(digest):
    import hashlib
    return hashlib.sha256(json.dumps(digest, sort_keys=True, default=str).encode()).hexdigest()[:16]
