"""proposer/query_batch.py -- query batches of the target-state design (docs/design/vlm_target_states_2026-12-06.md §4, step 2).  Pure: no physics, no grounder import.

A reply may carry a list of queries in which a later query names an earlier answer:
    {"id": "q2", "skill": "placements", "args": {"obj": "carried", "support": {"from": "q1", "pick": "best"}}}
The batch is checked as JSON (structure, unique ids, a reference names only an EARLIER query, at most MAX_QUERIES_PER_BATCH queries, skill in a given
tool map) and run locally in order with an injected `tools: {skill: callable(args) -> answer dict}`.  No model-written code runs.  A batch costs ONE
planning request (`charge` = 1; an empty batch costs 0).  A failed query stops the batch there; the answers so far and the failure are returned.

Ids only (USER 2026-12-06): with `ids_only=True` (default, schema v4) a query argument is a string (a role, an entity id or a candidate id), a list of
strings, or a reference; a number anywhere in args is rejected with its path.  `ids_only=False` lets the numeric args of the v3 queries pass (batches
on today's v3 replies).  The v3 per-round caps (geo_schema.MAX_QUERIES_PER_ROUND etc.) are not touched.

Tool answer contract (set by the grounder): a dict; `candidates` = list of dicts each with an "id"; optional `best` = a candidate id; optional `status`.
A query FAILS when its tool raises, returns a non-dict, returns status in FAILED_STATUSES, or when one of its references cannot be resolved
(`pick` not among the earlier answer's candidates, "best" with no `best`).  A resolved reference is replaced by the picked candidate id.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

from world_model.v2.core.types import MAX_QUERIES_PER_BATCH

GROUNDER_QUERIES = ("supports", "placements", "grasp_modes", "regions", "viewpoints")   # the query skills of design §4 (the grounder builds them)
FAILED_STATUSES = ("invalid", "error", "refused")      # ASSUMED answer statuses that stop a batch ("limit" / "missing" are answers, as in v3)
CHARGE_PER_BATCH = 1                                    # design §4 (USER 2026-12-06): one planning request per batch
_QUERY_KEYS = ("id", "skill", "args")
_REF_KEYS = ("from", "pick")


def is_ref(v) -> bool:
    return isinstance(v, dict) and "from" in v


def _num_path(v, path):
    """(path of the first JSON number (not bool) in v) or None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return path
    if isinstance(v, dict):
        for k, x in v.items():
            p = _num_path(x, f"{path}.{k}")
            if p:
                return p
    if isinstance(v, list):
        for i, x in enumerate(v):
            p = _num_path(x, f"{path}[{i}]")
            if p:
                return p
    return None


def _check_arg(v, path, earlier, ids_only, errs):
    if is_ref(v):
        if set(v) != set(_REF_KEYS):
            errs.append(f"{path}: a reference has exactly the keys {list(_REF_KEYS)}, got {sorted(v)}")
        elif not (isinstance(v["from"], str) and v["from"]):
            errs.append(f"{path}.from: expected a query id (string)")
        elif v["from"] not in earlier:
            errs.append(f"{path}.from: {v['from']!r} is not an earlier query id; have {sorted(earlier)}")
        if "pick" in v and not (isinstance(v["pick"], str) and v["pick"]):
            errs.append(f"{path}.pick: expected a candidate id or \"best\" (string)")
        return
    if ids_only:
        n = _num_path(v, path)
        if n:
            errs.append(f"{n}: a number where an id is expected; the model picks ids the tools return and writes no numbers")
            return
        if isinstance(v, str):
            if not v.strip():
                errs.append(f"{path}: empty id")
        elif isinstance(v, list):
            for i, x in enumerate(v):
                if not (isinstance(x, str) and x.strip()):
                    errs.append(f"{path}[{i}]: expected an id (string)")
        else:
            errs.append(f"{path}: expected an id (string), a list of ids or a reference {{\"from\", \"pick\"}}, got {type(v).__name__}")
    elif isinstance(v, dict):                    # v3 pose / grasp objects: a reference may sit inside
        for k, x in v.items():
            if is_ref(x):
                _check_arg(x, f"{path}.{k}", earlier, ids_only, errs)
    elif isinstance(v, list):
        for i, x in enumerate(v):
            if is_ref(x):
                _check_arg(x, f"{path}[{i}]", earlier, ids_only, errs)


def batch_errors(batch, skills: Iterable[str] | None = None, *, ids_only: bool = True, max_queries: int = MAX_QUERIES_PER_BATCH, where: str = "queries") -> list:
    """every problem of the batch, each with the path of its field ([] = valid).  skills = the tool map's names (None: any non-empty string)."""
    errs: list = []
    if not isinstance(batch, list):
        return [f"{where}: expected a list"]
    if len(batch) > max_queries:
        errs.append(f"{where}: {len(batch)} queries, at most {max_queries} per batch")
    names = set(skills) if skills is not None else None
    earlier: set = set()
    for i, q in enumerate(batch):
        w = f"{where}[{i}]"
        if not isinstance(q, dict):
            errs.append(f"{w}: not an object")
            continue
        extra = [k for k in q if k not in _QUERY_KEYS]
        miss = [k for k in ("id", "skill") if k not in q]
        if extra:
            errs.append(f"{w}: unknown keys {extra}; have {list(_QUERY_KEYS)}")
        if miss:
            errs.append(f"{w}: missing keys {miss}")
        qid, sk = q.get("id"), q.get("skill")
        if "id" in q:
            if not (isinstance(qid, str) and qid.strip()):
                errs.append(f"{w}.id: expected a non-empty string")
            elif qid in earlier:
                errs.append(f"{w}.id: duplicate query id {qid!r}")
        if "skill" in q:
            if not (isinstance(sk, str) and sk.strip()):
                errs.append(f"{w}.skill: expected a skill name (string)")
            elif names is not None and sk not in names:
                errs.append(f"{w}.skill: unknown skill {sk!r}; have {sorted(names)}")
        args = q.get("args", {})
        if not isinstance(args, dict):
            errs.append(f"{w}.args: must be an object")
        else:
            for k, v in args.items():
                _check_arg(v, f"{w}.args.{k}", earlier, ids_only, errs)
        if isinstance(qid, str) and qid.strip():
            earlier.add(qid)            # added AFTER its own args: a query cannot name itself
    return errs


def validate_batch(batch, skills: Iterable[str] | None = None, *, ids_only: bool = True, max_queries: int = MAX_QUERIES_PER_BATCH) -> list:
    """-> the batch as given (a list of query dicts), or ValueError listing every problem (nothing is repaired)."""
    errs = batch_errors(batch, skills, ids_only=ids_only, max_queries=max_queries)
    if errs:
        raise ValueError("; ".join(errs))
    return batch


@dataclass
class BatchResult:
    answers: list = field(default_factory=list)      # [{id, skill, args (references resolved), answer}] in order, the queries that ran OK
    failure: dict | None = None                      # {id, skill, index, reason} of the query that stopped the batch
    charge: int = 0                                  # planning requests this batch costs (1 per non-empty batch)

    @property
    def ok(self) -> bool:
        return self.failure is None

    def to_dict(self) -> dict:
        return dict(answers=self.answers, failure=self.failure, charge=self.charge)


class _Unresolved(Exception):
    pass


def _resolve(v, by_id, path):
    if is_ref(v):
        ans = by_id[v["from"]]
        cands = ans.get("candidates") or []
        ids = [c.get("id") for c in cands if isinstance(c, dict)]
        if v["pick"] == "best":
            if not ans.get("best"):
                raise _Unresolved(f"{path}: query {v['from']!r} gave no `best`")
            return ans["best"]
        if v["pick"] not in ids:
            raise _Unresolved(f"{path}: {v['pick']!r} is not a candidate of query {v['from']!r}; have {ids}")
        return v["pick"]
    if isinstance(v, dict):
        return {k: _resolve(x, by_id, f"{path}.{k}") for k, x in v.items()}
    if isinstance(v, list):
        return [_resolve(x, by_id, f"{path}[{i}]") for i, x in enumerate(v)]
    return v


def run_batch(batch, tools: dict, *, ids_only: bool = True, max_queries: int = MAX_QUERIES_PER_BATCH, budget=None) -> BatchResult:
    """validate (ValueError on a malformed batch, nothing runs) and run the queries in order with `tools`.  budget (optional, an object with .charge(n),
    as propose.RequestBudget) is charged `charge` once, before the first query runs (RequestCapReached propagates).  A failed query stops the batch."""
    validate_batch(batch, tools.keys(), ids_only=ids_only, max_queries=max_queries)
    res = BatchResult(charge=CHARGE_PER_BATCH if batch else 0)
    if budget is not None and res.charge:
        budget.charge(res.charge)
    by_id: dict = {}
    for i, q in enumerate(batch):
        qid, sk = q["id"], q["skill"]
        fail = lambda why: dict(id=qid, skill=sk, index=i, reason=why)      # noqa: E731
        try:
            args = _resolve(q.get("args", {}), by_id, f"queries[{i}].args")
        except _Unresolved as e:
            res.failure = fail(str(e))
            break
        try:
            ans = tools[sk](args)
        except Exception as e:                       # a tool that raises is a failed query, not a crashed run
            res.failure = fail(f"{type(e).__name__}: {e}")
            break
        if not isinstance(ans, dict):
            res.failure = fail(f"answer is not an object ({type(ans).__name__})")
            break
        if ans.get("status") in FAILED_STATUSES:
            res.failure = fail(f"status {ans['status']!r}: {ans.get('why', '')}".rstrip(": "))
            break
        by_id[qid] = ans
        res.answers.append(dict(id=qid, skill=sk, args=args, answer=ans))
    return res
