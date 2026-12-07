"""legacy/proposer/schema_v2.py -- schema v1/v2 reply validation, moved out of proposer/schema.py (tasks-yaml Phase 2).  SIMULATION ONLY.

Schema v2 (11-09): the reply is {phenomena, probes, steps, recoveries, fallback}.  proposer/schema.validate() rejects such a reply with an error naming this module;
call validate_v2 here to replay an old record or cache.  The step / recovery / fallback rules are shared with v3 (schema._plan_parts).
"""
from __future__ import annotations

from world_model.v2.proposer.schema import (MAX_WHY, PlanRejected, TASKS, TaskPlan, _keys, _numbers, _plan_parts, _st, _text_ok)

V2_KEYS = ("phenomena", "probes", "steps", "recoveries", "fallback")           # schema v2 (11-09): the model names phenomena and probes, no number about the contents


def validate_v2(d, task, supports=("counter", "shelf")):
    """schema v2 (11-09 probe-selection build spec s.3): phenomena + probes + steps + recoveries + fallback.  NO number about the contents (no belief, no covers): the
    skills supply the numbers.  Every problem is listed; nothing is repaired, reordered or defaulted."""
    if task not in TASKS:
        raise PlanRejected("schema", f"unknown task {task!r}")
    errs = []
    if isinstance(d, dict) and "belief" in d:
        errs.append("belief: not part of this format (no contents numbers from the model: name phenomena and probes instead)")
    if not _keys({k: v for k, v in d.items() if k != "belief"} if isinstance(d, dict) else d, V2_KEYS, (), "reply", errs):
        raise PlanRejected("schema", errs)
    phen, probes = _phenomena_probes(d["phenomena"], d["probes"], errs)
    steps, fbl = _plan_parts(d, task, supports, errs)
    for sec in ("phenomena", "probes", "recoveries", "fallback"):          # numbers only in step args
        errs += [f"{sec}: a number ({x!r}) at {w}; numbers are allowed only in step args" for w, x in _numbers(d[sec], sec)]
    if errs:
        raise PlanRejected("schema", errs)
    tp = TaskPlan(task, {}, steps, [r for r in fbl if r is not None])
    tp.phenomena, tp.probes, tp.schema = phen, probes, "v2"
    return tp



def _phenomena_probes(raw_ph, raw_pr, errs):
    """validate the `phenomena` and `probes` sections -> (phenomena list of normalized dicts, probe skill ids)."""
    from world_model.v2.proposer.skills import catalog as CAT
    phen, ids, names, measured = [], set(), set(), {}
    if not isinstance(raw_ph, list):
        errs.append("phenomena: must be a list")
        raw_ph = []
    for i, p in enumerate(raw_ph):
        w = f"phenomena[{i}]"
        pid = p.get("id") if isinstance(p, dict) else None
        is_new = pid == CAT.NEW
        if not _keys(p, ("id", "why", "handle") + (("name",) if is_new else ()), (), w, errs):
            continue
        if not is_new and not (isinstance(pid, str) and pid in CAT.PHENOMENA):
            errs.append(f"{w}.id: unknown phenomenon {pid!r}; have {sorted(CAT.PHENOMENA)} or \"{CAT.NEW}\"")
            continue
        if not is_new and pid in ids:
            errs.append(f"{w}.id: duplicate phenomenon {pid!r}")
        if is_new:
            if not _text_ok(p["name"]):
                errs.append(f"{w}.name: must be a non-empty string of at most {MAX_WHY} characters")
            elif str(_st(p["name"])).lower() in names:
                errs.append(f"{w}.name: duplicate NEW phenomenon name {p['name']!r}")
            else:
                names.add(str(_st(p["name"])).lower())
        ids.add(pid)
        if not _text_ok(p["why"]):
            errs.append(f"{w}.why: must be a non-empty string of at most {MAX_WHY} characters")
        h = p["handle"]
        if not _keys(h, (), ("measure", "unmeasurable"), f"{w}.handle", errs):
            continue
        if len(h) != 1:
            errs.append(f"{w}.handle: must have exactly one of \"measure\" or \"unmeasurable\", got {sorted(h)}")
            continue
        if "unmeasurable" in h:
            if not _text_ok(h["unmeasurable"]):
                errs.append(f"{w}.handle.unmeasurable: must be a non-empty reason string of at most {MAX_WHY} characters")
            phen.append(dict(id=pid, why=_st(p["why"]), handle=dict(unmeasurable=_st(h["unmeasurable"])), **({"name": _st(p["name"])} if is_new else {})))
            continue
        sk = h["measure"]
        s = CAT.SKILLS.get(sk) if isinstance(sk, str) else None
        if s is None:
            errs.append(f"{w}.handle.measure: unknown skill {sk!r}; have the built skills {sorted(CAT.built())}")
        elif s.status != "built":
            errs.append(f"{w}.handle.measure: skill {sk!r} is not built (design only); have {sorted(CAT.built())}")
        elif pid not in s.measures:
            errs.append(f"{w}.handle.measure: skill {sk!r} does not measure {pid!r} (it measures {list(s.measures)})")
        else:
            measured.setdefault(sk, []).append(pid)
        phen.append(dict(id=pid, why=_st(p["why"]), handle=dict(measure=sk), **({"name": _st(p["name"])} if is_new else {})))
    probes = []
    if not isinstance(raw_pr, list):
        errs.append("probes: must be a list")
        raw_pr = []
    for i, q in enumerate(raw_pr):
        w = f"probes[{i}]"
        if not _keys(q, ("skill",), (), w, errs):
            continue
        sk = q["skill"]
        if not (isinstance(sk, str) and sk in CAT.SKILLS and CAT.SKILLS[sk].status == "built"):
            errs.append(f"{w}.skill: {sk!r} is not a built measuring skill; have {sorted(CAT.built())}")
            continue
        if sk in probes:
            errs.append(f"{w}.skill: {sk!r} listed twice")
            continue
        probes.append(sk)
        if sk not in measured:
            errs.append(f"{w}.skill: {sk!r} is in probes but no phenomenon names it in handle.measure")
    for sk, pids in measured.items():
        if sk not in probes:
            errs.append(f"probes: skill {sk!r} is the handle of {pids} but is not in probes")
    if len(probes) == len(raw_pr):
        errs += CAT.order_errors(probes)
    return phen, probes


def reply_of_v2(plan):
    """the v2 reply-format part of a v2 plan dict (was schema.reply_of for a plan without failure_modes)."""
    d = {k: plan[k] for k in V2_KEYS if k in plan}
    if isinstance(d.get("probes"), list):
        d["probes"] = [{"skill": q} if isinstance(q, str) else q for q in d["probes"]]
    return d
