"""proposer/geo_schema.py -- the geometry reply of the proposer, with its model-query requests (USER 11-20, task C2).  PURE: no physics, no adapters import.

validate_geo_reply(d) -> (GeometrySet, probes, queries)
    d = the geometry reply (dict or JSON string): the entities as core/geometry.parse_priors reads them, plus
      "probes":  [{"probe": <probe card id>, "entity": <an entity name of the reply>, ...}]          (as GEO_REPLY_FORMAT)
      "queries": [{"skill": "arm_room"|"reach_room"|"grasp_room"|"path_clear", "args": {...}}]       (optional; {"query": name, ...} is read as the same thing)
      the critic's what-if skills (S2, 12-15) are NOT valid in the actor's reply (ACTOR_QUERY_SKILLS; _check_query(allowed=QUERY_SKILLS) for the critic's side): base_shift {dx, dy, dyaw (deg)}, roll_flip {}, lead_arm {arm: left|right}, approach_from {dir: front|back|left|right}
    Structure and types only; the ranges of the arguments are checked by backends/model_query.answer (status "invalid" with the reason).  ValueError names the first bad item.
check_caps(round_i, queries, budget) -> (ok, reason)
query_answers_block(answers) -> str        the text appended to the next prompt: numbers and statuses of model_query.answer dicts, no advice.

Wiring (not done here; the owner): geo_plan_prompt(task, gs, query_answers=None) appends query_answers_block(answers) after the GEOMETRY STRUCTURE block when query_answers is not empty.
A query round = one request of the planning budget: the driver calls check_caps(round_i, queries, budget), then model_query.answer(q, task, backend, world, geometry_mode=True) for each
query, then budget.charge() once per ROUND for the request that carries the answers back to the proposer.
"""
from __future__ import annotations

import json
import math

from world_model.v2.core import geometry as GM

QUERY_SKILLS = ("arm_room", "reach_room", "grasp_room", "path_clear", "base_shift", "roll_flip", "lead_arm", "approach_from")
ACTOR_QUERY_SKILLS = QUERY_SKILLS[:4]                   # the four the geometry stage offers the actor (proposer/prompt.geo_system); the what-if skills are the critic's, so the actor's prompt is unchanged
APPROACH_DIRS = ("front", "back", "left", "right")      # the same list as backends/model_query.APPROACH_DIRS (this module imports no physics)
MAX_QUERIES_PER_ROUND = 4  # ASSUMED (owner default 11-20)
MAX_GEO_ROUNDS = 3  # ASSUMED (owner default 11-20)
_ARGS = {"arm_room": {"object_pose", "base_pose", "grasp"}, "reach_room": {"object_pose", "base_pose"},
         "grasp_room": {"base_pose", "side", "roll_deg", "pitch_deg"}, "path_clear": {"waypoints", "carrying", "object_pose"},
         "base_shift": {"dx", "dy", "dyaw"}, "roll_flip": set(), "lead_arm": {"arm"}, "approach_from": {"dir"}}
_REQUIRED = {"arm_room": {"object_pose"}, "reach_room": {"object_pose"}, "grasp_room": {"side"}, "path_clear": {"waypoints", "carrying"},
             "base_shift": set(), "roll_flip": set(), "lead_arm": {"arm"}, "approach_from": {"dir"}}


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_pose(v, where):
    if isinstance(v, dict):
        if not {"x", "y"} <= set(v) or not set(v) <= {"x", "y", "yaw", "z"} or not all(_is_num(x) for x in v.values()):
            raise ValueError(f"{where}: expected {{x, y, yaw}} with finite numbers (got {v!r})")
    elif not (isinstance(v, (list, tuple)) and len(v) == 3 and all(_is_num(x) for x in v)):
        raise ValueError(f"{where}: expected {{x, y, yaw}} or [x, y, yaw] with finite numbers (got {v!r})")


def _check_query(i, q, allowed=None):
    """structure check of one query.  allowed = the skill names it may use: ACTOR_QUERY_SKILLS by default (the actor's geometry reply); the critic's what-if tools pass QUERY_SKILLS."""
    where = f"queries[{i}]"
    allowed = ACTOR_QUERY_SKILLS if allowed is None else tuple(allowed)
    if not isinstance(q, dict):
        raise ValueError(f"{where}: not an object")
    name = q.get("skill", q.get("query"))
    if name not in allowed:
        raise ValueError(f"{where}: unknown skill {name!r}; have {list(allowed)}")
    args = q["args"] if isinstance(q.get("args"), dict) else ({} if "args" in q else {k: v for k, v in q.items() if k not in ("skill", "query")})
    if "args" in q and not isinstance(q["args"], dict):
        raise ValueError(f"{where}: args must be an object")
    bad = set(args) - _ARGS[name]
    if bad:
        raise ValueError(f"{where} ({name}): unknown arguments {sorted(bad)}; have {sorted(_ARGS[name])}")
    miss = _REQUIRED[name] - set(args)
    if miss:
        raise ValueError(f"{where} ({name}): missing arguments {sorted(miss)}")
    for k in ("object_pose", "base_pose"):
        if args.get(k) is not None:
            _check_pose(args[k], f"{where}.{k}")
    if name == "path_clear":
        wp = args["waypoints"]
        if not isinstance(wp, list) or not wp:
            raise ValueError(f"{where}.waypoints: expected a non-empty list of poses")
        for j, w in enumerate(wp):
            _check_pose(w, f"{where}.waypoints[{j}]")
        if not isinstance(args["carrying"], bool):
            raise ValueError(f"{where}.carrying: expected true or false")
    if name == "arm_room" and args.get("grasp") is not None and not isinstance(args["grasp"], dict):
        raise ValueError(f"{where}.grasp: expected an object {{side, roll_deg, pitch_deg}}")
    if name == "base_shift":
        if not args:
            raise ValueError(f"{where} (base_shift): give at least one of dx, dy, dyaw")
        for k, v in args.items():
            if not _is_num(v):
                raise ValueError(f"{where}.{k}: expected a finite number (metres for dx, dy; degrees for dyaw)")
    if name == "lead_arm" and args["arm"] not in ("left", "right"):
        raise ValueError(f"{where}.arm: expected 'left' or 'right' (got {args['arm']!r})")
    if name == "approach_from" and args["dir"] not in APPROACH_DIRS:
        raise ValueError(f"{where}.dir: expected one of {list(APPROACH_DIRS)} (got {args['dir']!r})")
    if name == "grasp_room":
        if args["side"] not in ("same", "swap"):
            raise ValueError(f"{where}.side: expected 'same' or 'swap' (got {args['side']!r})")
        if args.get("roll_deg") is not None and not _is_num(args["roll_deg"]):
            raise ValueError(f"{where}.roll_deg: expected null or a number")
        if args.get("pitch_deg") is not None and not _is_num(args["pitch_deg"]):
            raise ValueError(f"{where}.pitch_deg: expected a number")
    return dict(skill=name, args=args)


def validate_geo_reply(d):
    """-> (GeometrySet, probes, queries); ValueError with the reason on any malformed part."""
    if isinstance(d, str):
        try:
            d = json.loads(d)
        except ValueError as e:
            raise ValueError(f"reply is not JSON: {e}")
    gs = GM.parse_priors(d)
    names = set(gs.entities)
    probe_ids = _probe_ids()
    probes = d.get("probes", []) or []
    if not isinstance(probes, list):
        raise ValueError("probes: expected a list")
    for i, p in enumerate(probes):
        if not isinstance(p, dict) or p.get("probe") not in probe_ids:
            raise ValueError(f"probes[{i}]: 'probe' must be one of {list(probe_ids)}")
        if p.get("entity") not in names:
            raise ValueError(f"probes[{i}]: entity {p.get('entity')!r} is not an entity of the reply")
    queries = d.get("queries", []) or []
    if not isinstance(queries, list):
        raise ValueError("queries: expected a list")
    return gs, [dict(p) for p in probes], [_check_query(i, q) for i, q in enumerate(queries)]


def _probe_ids():
    from world_model.v2.proposer.skills import catalog as CAT
    return tuple(c["id"] for c in CAT.geometry_cards() if c.get("kind") in ("probe", "geometry_probe"))


def check_caps(round_i, queries, budget):
    """round_i = number of query rounds ALREADY used (0 for the first).  -> (ok, reason).  Refuses when this would be round MAX_GEO_ROUNDS + 1, when it asks more than
    MAX_QUERIES_PER_ROUND, or when the planning budget (an object with .remaining, as propose.RequestBudget) has < 1 request left.  No queries = no round = ok.  budget None = no budget cap."""
    n = len(queries or [])
    if n == 0:
        return True, "no queries"
    if round_i >= MAX_GEO_ROUNDS:
        return False, f"round cap: {round_i} query rounds already used, at most {MAX_GEO_ROUNDS}"
    if n > MAX_QUERIES_PER_ROUND:
        return False, f"query cap: {n} queries in one round, at most {MAX_QUERIES_PER_ROUND}"
    if budget is not None and budget.remaining < 1:
        return False, f"request budget: {budget.remaining} requests left, a query round costs 1"
    return True, "ok"


def _g(v):
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_g(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_g(x)}" for k, x in v.items()) + "}"
    return str(v)


_NUM_KEYS = ("n_members", "n_ok", "min_margin", "clear_min_m", "pair", "min_dist_m", "clearance_min_m", "n_poses", "margin_by_joint", "by_leg", "worst", "base_offset", "note")


def query_answers_block(answers):
    """the block appended to the next prompt: one entry per answer dict of model_query.answer (status, guarantee, numbers, the limit text).  Numbers and statuses only."""
    if not answers:
        return ""
    lines = ["MODEL QUERY ANSWERS (computed by the robot model from the geometry sets above; status ok = yes, limit = no with the binding limit named, "
             "missing = a needed field has no reading, invalid = malformed query):"]
    for i, a in enumerate(answers, 1):
        q = a.get("query") or {}
        name = q.get("skill", q.get("query")) if isinstance(q, dict) else None
        args = q.get("args") if isinstance(q, dict) and isinstance(q.get("args"), dict) else (
            {k: v for k, v in q.items() if k not in ("skill", "query")} if isinstance(q, dict) else {})
        lines.append(f"Q{i} {name} {json.dumps(args, sort_keys=True)}")
        lines.append(f"  status={a.get('status')}; guarantee={a.get('guarantee')}; set_guarantee={a.get('set_guarantee')}" + (f"; verdict={a.get('verdict')}" if "verdict" in a else ""))
        if isinstance(a.get("evidence"), dict) and a["evidence"]:                  # a what-if answer: its evidence numbers
            lines.append("  evidence: " + _g(a["evidence"]))
        vals = "; ".join(f"{k}={_g(a[k])}" for k in _NUM_KEYS if a.get(k) is not None)
        if vals:
            lines.append("  " + vals)
        lines.append(f"  why: {a.get('why')}")
    return "\n".join(lines)
