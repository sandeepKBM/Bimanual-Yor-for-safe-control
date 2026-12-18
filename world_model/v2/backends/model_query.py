"""backends/model_query.py -- the model-query skills of the proposer (USER 11-20), answered LOCALLY by the checker's own model.  SIMULATION ONLY, no network, no LLM.

    answer(query, task, backend, world, geometry_mode=False) -> dict(query, status, ..., guarantee, set_guarantee, why)      NEVER raises.

Query format (both spellings are read):  {"query": "<name>", <args...>}  (proposer/skills/catalog.geometry_cards)  or  {"skill": "<name>", "args": {...}}  (proposer/geo_schema).

  arm_room(object_pose, base_pose=None, grasp=None)    both claws hold the object at object_pose from base_pose: per-joint margin, min clearance + pair  (nyu_hold.report_at)
  reach_room(object_pose, base_pose=None)              same with the solver's default grasp
  grasp_room(base_pose, side, roll_deg=None, pitch_deg="free")   the hold at the object's CURRENT pose with those grasp arguments from base_pose  (nyu_hold.hold_report)
  path_clear(waypoints, carrying, object_pose=None)    min clearance of the base along straight-line legs between waypoints (backend.sweep) + the first blocking pair

What-if queries (S2, 12-15; for the critic, answered by the same hold solver; contract: {"query", "status": ok|refused|invalid, "verdict": bool|None, "evidence": {...}, "guarantee": sampled|proof|refuted}):
  base_shift(dx, dy, dyaw)     the hold with the base moved by (dx m, dy m, dyaw DEGREES) from the world's CURRENT base pose (at least one given; the others 0)
  roll_flip()                  the hold with the jaw axis forced to roll 0 and to roll 180 (grasp.roll_deg), side "same", at the world's base; verdict = some roll holds; evidence names each
  lead_arm(arm)                the hold at the world's base; verdict = it holds AND the named arm's smallest joint margin is >= the other arm's (the better-conditioned arm leads)
  approach_from(dir)           the hold with the base on the side `dir` of the object (front = as now, back = far side turned 180 deg, left / right = the robot's left / right of the object, turned to face it),
                               at the same distance from the object as now
Time cap: a what-if query that runs past WHAT_IF_CAP_S gives {"status": "unknown", "verdict": None, "guarantee": "none", "why": "unknown (time cap) ..."}: no hold and no refusal was found in the time.
status ok = answered (verdict True / False); refused = the backend lacks what the model needs (GeometryMissing, no start pose, ...); invalid = malformed query.  guarantee: verdict True = "sampled"
(every member of the set backend holds: n_members; the solver is a MODEL search); verdict False = "refuted" (a member with no hold found: the solver searches exact IK branches and DLS seeds, so it is a counterexample
of the search, not a proof that no pose exists).

Units / frames: poses are WORLD frame {"x": m, "y": m, "yaw": rad} (or [x, y, yaw]); base_pose = the base ROTATION CENTRE (the frame of backend.start_pose and of the sweep
waypoints), converted here to nyu_hold's (dx m, dy m, dyaw deg) offset from the start pose.  object_pose of path_clear: the carried object's start xy is moved to it (a shift of the
welded load before the route starts; its z and yaw are not used by the sweep).  grasp = {"side": "same"|"swap", "roll_deg": null|0|180, "pitch_deg": deg | "free" (default: each claw's tilt free in -10..+30 deg, exact finger opening per tilt = the HPP model)}.
status: "ok" = the answer is YES (the hold / the path exists with the values given), "limit" = NO with the binding limit named (joint and rad over, or clearance pair and metres),
"missing" = the backend lacks a field the model needs (GeometryMissing) or is blocked, "invalid" = malformed query / argument out of range.

Backend PROTOCOL (duck-typed, base_sweep and geom_world both satisfy it): start_pose(world), object_box(world), sweep(world, poses, q_hold, obj_off, clearance_min), CLEARANCE_MIN.
A SET backend (answers from a measured GeometrySet) is recognised by `kind == "set"`, a `members` method or a `point_world` function.  members(backend, world) below returns the worlds an
answer must hold for.  guarantee = "model" (the sim's own geometry, MODEL); a set backend also sets set_guarantee = "sampled" (the members checked, not a proof over the set).
The truth backend (base_sweep) reads scene truth: BLOCKED when geometry_mode=True (the proposer must not learn it).
"""
from __future__ import annotations

import dataclasses
import math

from world_model.v2.core.geometry import GeometryMissing

MAX_ABS_M = 10.0          # ASSUMED: sanity range of an x / y argument [m] (not a physical bound; catches unit slips such as mm)
MAX_ABS_PITCH_DEG = 180.0  # ASSUMED: sanity range of pitch_deg
FREE_TILT = "free"         # the default claw tilt of every hold query: free in nyu_hold.TILT_RANGE_DEG per claw, the model HPP plans with (USER 2026-12-14: the claw tilt is solved by HPP, not given)
MAX_WAYPOINTS = 20        # ASSUMED: path_clear waypoint count cap
MAX_POSES = 400           # ASSUMED: path_clear sample cap (compute bound of one sweep)
SET_MEMBERS = "midpoint + all-lower + all-upper carried size"     # ASSUMED: the members of a set answer (3 worlds; the 8 size corners cost 2.7x more)
QUERIES = ("arm_room", "reach_room", "grasp_room", "path_clear")
WHAT_IF = ("base_shift", "roll_flip", "lead_arm", "approach_from")
MAX_SHIFT_M = 1.0         # ASSUMED (raised 12-15): |dx|, |dy| of base_shift [m]; the plan's own base_move line range (proposer/schema BASE_STEP_SKILLS)
MAX_SHIFT_DEG = 180.0     # ASSUMED (raised 12-15): |dyaw| of base_shift [deg]; the plan's own base_move turn range
APPROACH_DIRS = ("front", "back", "left", "right")
WHAT_IF_CAP_S = 60.0      # ASSUMED (raised 12-15): wall cap of ONE what-if query [s] (a shelf query with no hold ran the 1 deg tilt search over every member for hours); past it the answer is `unknown (time cap)`, guarantee "none"
GUARANTEE = "model"
SET_GUARANTEE = "sampled"
BASE_AT_START = (0.0, 0.0, 0.0)     # a what-if at the world's own base pose still passes a base pose, so the base geoms are in the clearance check (as base_shift does); None would skip them


class _Invalid(Exception):
    pass


# ------------------------------------------------------------------------------------------------------------------------------ backend kind / members
def is_set_backend(backend) -> bool:
    return (getattr(backend, "kind", None) == "set" or callable(getattr(backend, "members", None)) or callable(getattr(backend, "point_world", None)))


def members(backend, world) -> list:
    """the sim worlds an answer must hold for.  Truth backend: [world].  Backend with a members(world) method: its list.  Set backend with point_world / object_box_bounds
    (geom_world): the planning point plus the carried crate at its all-lower and all-upper size (box_outer replaced; SET_MEMBERS, ASSUMED).  Raises GeometryMissing as the backend does."""
    f = getattr(backend, "members", None)
    if callable(f):
        return list(f(world))
    if not is_set_backend(backend):
        return [world]
    pw = backend.point_world(world)
    out = [pw]
    ob = getattr(backend, "object_box_bounds", None)
    if callable(ob) and hasattr(pw, "box_outer"):
        b = ob(world)
        for k in (0, 1):
            size = tuple(float(b[f_][k]) for f_ in ("sx", "sy", "sz"))
            if size != tuple(pw.box_outer):
                out.append(dataclasses.replace(pw, box_outer=size))
    return out


# ------------------------------------------------------------------------------------------------------------------------------ argument parsing
def _num(v, name, lim=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise _Invalid(f"{name}: expected a finite number (got {v!r})")
    if lim is not None and abs(v) > lim:
        raise _Invalid(f"{name}: |{v}| > {lim} (out of range; metres and radians)")
    return float(v)


def _pose(v, name, need_yaw=True):
    if isinstance(v, dict):
        if not {"x", "y"} <= set(v) or (need_yaw and "yaw" not in v):
            raise _Invalid(f"{name}: expected keys x, y{', yaw' if need_yaw else ''}")
        unknown = set(v) - {"x", "y", "yaw", "z"}
        if unknown:
            raise _Invalid(f"{name}: unknown keys {sorted(unknown)}")
        return (_num(v["x"], name + ".x", MAX_ABS_M), _num(v["y"], name + ".y", MAX_ABS_M), _num(v.get("yaw", 0.0), name + ".yaw"))
    if isinstance(v, (list, tuple)) and len(v) == 3:
        return (_num(v[0], name + "[0]", MAX_ABS_M), _num(v[1], name + "[1]", MAX_ABS_M), _num(v[2], name + "[2]"))
    raise _Invalid(f"{name}: expected {{x, y, yaw}} or [x, y, yaw]")


def _grasp(v):
    if v is None:
        return None
    if not isinstance(v, dict) or set(v) - {"side", "roll_deg", "pitch_deg"}:
        raise _Invalid("grasp: expected {side, roll_deg, pitch_deg}")
    side = v.get("side", "same")
    roll = v.get("roll_deg", None)
    pitch = v.get("pitch_deg", FREE_TILT)
    if side not in ("same", "swap"):
        raise _Invalid(f"grasp.side {side!r}: expected 'same' or 'swap'")
    if roll is not None and (isinstance(roll, bool) or roll not in (0, 180)):
        raise _Invalid(f"grasp.roll_deg {roll!r}: expected null, 0 or 180")
    pitch = FREE_TILT if pitch is None or pitch == FREE_TILT else _num(pitch, "grasp.pitch_deg", MAX_ABS_PITCH_DEG)
    return dict(side=side, roll_deg=roll, pitch_deg=pitch)


def _parse(query):
    if not isinstance(query, dict):
        raise _Invalid("query: expected an object")
    name = query.get("query", query.get("skill"))
    if name not in QUERIES:
        raise _Invalid(f"unknown query {name!r}; have {list(QUERIES)}")
    if isinstance(query.get("args"), dict):
        args = dict(query["args"])
    else:
        args = {k: v for k, v in query.items() if k not in ("query", "skill", "args")}
    allowed = {"arm_room": {"object_pose", "base_pose", "grasp"}, "reach_room": {"object_pose", "base_pose"},
               "grasp_room": {"base_pose", "side", "roll_deg", "pitch_deg"}, "path_clear": {"waypoints", "carrying", "object_pose"}}[name]
    if set(args) - allowed:
        raise _Invalid(f"{name}: unknown arguments {sorted(set(args) - allowed)}; have {sorted(allowed)}")
    p = {}
    if name in ("arm_room", "reach_room"):
        if "object_pose" not in args:
            raise _Invalid(f"{name}: object_pose is required")
        p["object_pose"] = _pose(args["object_pose"], "object_pose")
        p["base_pose"] = None if args.get("base_pose") is None else _pose(args["base_pose"], "base_pose")
        p["grasp"] = _grasp(args.get("grasp")) if name == "arm_room" else None
    elif name == "grasp_room":
        if "side" not in args:
            raise _Invalid("grasp_room: side is required")
        p["base_pose"] = None if args.get("base_pose") is None else _pose(args["base_pose"], "base_pose")
        p["grasp"] = _grasp(dict(side=args["side"], roll_deg=args.get("roll_deg"), pitch_deg=args.get("pitch_deg", FREE_TILT)))
    else:
        wp = args.get("waypoints")
        if not isinstance(wp, (list, tuple)) or not 1 <= len(wp) <= MAX_WAYPOINTS:
            raise _Invalid(f"waypoints: expected a list of 1..{MAX_WAYPOINTS} poses")
        p["waypoints"] = [_pose(w, f"waypoints[{i}]") for i, w in enumerate(wp)]
        if not isinstance(args.get("carrying"), bool):
            raise _Invalid("carrying: expected true or false")
        p["carrying"] = args["carrying"]
        p["object_pose"] = None if args.get("object_pose") is None else _pose(args["object_pose"], "object_pose", need_yaw=False)
    return name, p


# ------------------------------------------------------------------------------------------------------------------------------ hold queries
def _base_offset(backend, world, base_pose):
    """absolute base rotation-centre pose (x, y, yaw rad) -> nyu_hold base_pose (dx m, dy m, dyaw deg) from backend.start_pose; None when it is the start pose."""
    if base_pose is None:
        return None
    x0, y0, a0 = backend.start_pose(world)
    off = (base_pose[0] - x0, base_pose[1] - y0, math.degrees(base_pose[2] - a0))
    return None if max(abs(v) for v in off) < 1e-9 else tuple(float(v) for v in off)


def _binding(r):
    """-> (structured list, text) of what limits a refused hold (hold_report evidence)."""
    ev = r.get("evidence") or {}
    step = ev.get("step")
    items = []
    if step == "ik_joint_limit":
        for s in ev.get("sides", []):
            if s.get("kind") == "joint_limit":
                items.append(dict(kind="joint_limit", side=s["side"], joint=int(s["joint"]), over_rad=float(s["over_rad"])))
            else:
                items.append(dict(kind="no_exact_ik", side=s.get("side")))
        txt = "; ".join((f"{i['side']} arm joint {i['joint']} over its limit by {i['over_rad']:.4f} rad" if i["kind"] == "joint_limit"
                         else f"{i['side']} arm: no closed-form IK solution at the target") for i in items) or "joint limit"
    elif step in ("clearance_hold", "clearance_lift"):
        items.append(dict(kind=step, clear_best_m=ev.get("clear_best_m"), required_m=ev.get("clear_min_required_m"), category=ev.get("category"), pair=ev.get("pair")))
        txt = f"{step}: largest pair-minimum clearance reached {ev.get('clear_best_m')} m < required {ev.get('clear_min_required_m')} m; category {ev.get('category')}, pair {ev.get('pair')}"
    else:
        items.append(dict(kind=str(step or "unknown"), evidence=ev))
        txt = f"hold refused (step {step}): {ev}"
    return items, txt


def _hold_one(NH, w, obj_pose, off, grasp, deadline=None):
    if grasp is None:                                  # the default hold = the planner's: tilt free per claw (a fixed tilt only when the query names one)
        grasp = dict(side="same", roll_deg=None, pitch_deg=FREE_TILT)
    return NH.hold_report(w, grasp=grasp, base_pose=off, deadline=deadline) if obj_pose is None else NH.report_at(w, obj_pose, base_pose=off, grasp=grasp, deadline=deadline)


def _hold_eval(ws, obj_pose, off, grasp, deadline=None):
    """the hold of the member worlds of `ws` -> (status, vals, why, reports); the one evaluation of every hold query.  The answer is a conjunction over the members, so the evaluation STOPS at the first
    member with no hold (vals n_checked = the members evaluated, n_members = all of them; n_ok counts the checked ones).  deadline = time.monotonic() value: nyu_hold.HoldTimeout past it (propagates)."""
    from world_model.v2.backends.carry import nyu_hold as NH
    rs = []
    for w in ws:
        rs.append(_hold_one(NH, w, obj_pose, off, grasp, deadline))
        if not rs[-1]["ok"]:
            break
    oks = [bool(r["ok"]) for r in rs]
    vals = dict(n_members=len(ws), n_checked=len(rs), n_ok=int(sum(oks)), base_offset=None if off is None else list(off))
    good = [r for r in rs if r["ok"]]
    if good:
        mb = {s: [min(r["margin_by_joint"][s][j] for r in good) for j in range(7)] for s in good[0]["margin_by_joint"]}
        vals["margin_by_joint"] = mb
        vals["min_margin"] = min(min(v) for v in mb.values())
        if good[0].get("tilt_deg"):
            vals["tilt_deg"] = {s: [min(r["tilt_deg"][s] for r in good), max(r["tilt_deg"][s] for r in good)] for s in good[0]["tilt_deg"]}   # the claw tilt found [min, max over the members], deg, + = tip down
    cl = [r for r in rs if r.get("clear_min_m") is not None]
    if cl:
        wr = min(cl, key=lambda r: r["clear_min_m"])
        vals["clear_min_m"] = float(wr["clear_min_m"])
        vals["pair"] = wr["pair"]
    if len(rs) > 1:
        vals["members"] = [dict(ok=bool(r["ok"]), clear_min_m=r.get("clear_min_m")) for r in rs]
    if all(oks):
        return "ok", vals, "both claws hold" + (f" for all {len(rs)} members" if len(rs) > 1 else ""), rs
    bad = rs[oks.index(False)]
    items, txt = _binding(bad)
    vals["binding"] = items
    vals["evidence"] = bad.get("evidence")
    return "limit", vals, txt, rs


def _hold_query(name, p, backend, world):
    off = _base_offset(backend, world, p["base_pose"])
    st, vals, why, _ = _hold_eval(members(backend, world), p.get("object_pose"), off, p["grasp"])
    return st, vals, why


# ------------------------------------------------------------------------------------------------------------------------------ path_clear
def _legs(wps):
    from world_model.v2.backends.base_route import STEP_M, STEP_DEG
    out = [(0,) + tuple(wps[0])]
    for i in range(1, len(wps)):
        (x0, y0, a0), (x1, y1, a1) = wps[i - 1], wps[i]
        n = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0) / STEP_M - 1e-9), math.ceil(abs(math.degrees(a1 - a0)) / STEP_DEG - 1e-9))
        for k in range(1, n + 1):
            f = k / n
            out.append((i, x0 + f * (x1 - x0), y0 + f * (y1 - y0), a0 + f * (a1 - a0)))
    return out


def _path_query(p, backend, world, task=None):
    poses = _legs(p["waypoints"])
    if len(poses) > MAX_POSES:
        raise _Invalid(f"waypoints: {len(poses)} samples (straight legs, 1 cm / 2 deg) > {MAX_POSES}; shorten the path")
    off = (0.0, 0.0, 0.0)
    if p["object_pose"] is not None:
        xy0 = backend.object_box(world)["xy"]
        yaw0 = backend.start_pose(world)[2]
        dx, dy = p["object_pose"][0] - xy0[0], p["object_pose"][1] - xy0[1]
        off = (math.cos(yaw0) * dx + math.sin(yaw0) * dy, -math.sin(yaw0) * dx + math.cos(yaw0) * dy, 0.0)      # world shift -> start frame (R0^T)
    from world_model.v2.backends import base_route as BR
    tname = getattr(task, "name", task)
    from world_model.v2.core import base_box as BX
    margin, mtag, msrc, mcmd = BR.query_tracking_margin(tname, BX.CARD_GRID, card_path=None)
    if margin is None:                                                         # fail closed: the plan rule needs the MEASURED card margin
        raise GeometryMissing(f"path_clear: the plan's base_move rule needs the tracking margin of the end-error card: {mtag}")
    thr, clr = BR.base_drive_threshold(backend)                               # the ONE whole-route rule of base_route.check (USER 2026-12-15, STELA-style): CLEARANCE_MIN only; the card is read for validity (fail closed above)
    rule = dict(name="base_route.check: sweep min distance >= CLEARANCE_MIN (" + BR.BASE_DRIVE_RULE + ")", clearance_min_m=clr, tracking_margin_m=0.0, card_path_dev_m=margin,
                threshold_m=thr, margin_cmd=mcmd, margin_tag=mtag, margin_src=msrc, margin_note="the card margin is NOT added (drift is handled at run time); card read for validity only; route coverage not judged")
    r = backend.sweep(world, poses, obj_off=off, clearance_min=thr)
    md = float(r["min_dist"])
    vals = dict(min_dist_m=md, clearance_min_m=thr, rule=rule, n_poses=int(r.get("n_poses", len(poses))), worst=r.get("worst"),
                by_leg={int(k): float(v) for k, v in (r.get("by_segment") or {}).items()})
    if not p["carrying"]:
        vals["note"] = "the sweep always includes the welded load: with carrying=false the number is a lower bound" + (
            " (the binding pair is in the load group)" if (r.get("worst") or {}).get("group") == "load" else "")
    if md >= thr:
        return "ok", vals, f"min clearance {md:.4f} m >= {thr:.4f} m (plan rule: {clr} m + card margin {margin:.4f} m) along {len(p['waypoints'])} waypoints"
    w = r.get("worst") or {}
    vals["binding"] = [dict(kind="clearance", dist_m=md, required_m=thr, leg=w.get("seg"), pose=w.get("pose"), group=w.get("group"), pair=w.get("pair"))]
    return "limit", vals, f"clearance {md:.4f} m < {thr:.4f} m (plan rule: {clr} m + card margin {margin:.4f} m) at leg {w.get('seg')} pose {w.get('pose')}, {w.get('group')} group, pair {w.get('pair')}"


# ------------------------------------------------------------------------------------------------------------------------------ what-if queries (S2)
def _wi_args(query):
    """-> (name, args) of a what-if query; _Invalid when malformed."""
    name = query.get("query", query.get("skill"))
    args = dict(query["args"]) if isinstance(query.get("args"), dict) else {k: v for k, v in query.items() if k not in ("query", "skill", "args")}
    allowed = {"base_shift": {"dx", "dy", "dyaw"}, "roll_flip": set(), "lead_arm": {"arm"}, "approach_from": {"dir"}}[name]
    if set(args) - allowed:
        raise _Invalid(f"{name}: unknown arguments {sorted(set(args) - allowed)}; have {sorted(allowed)}")
    if name == "base_shift":
        if not args:
            raise _Invalid("base_shift: give at least one of dx, dy, dyaw")
        a = dict(dx=_num(args.get("dx", 0.0), "dx", MAX_SHIFT_M), dy=_num(args.get("dy", 0.0), "dy", MAX_SHIFT_M), dyaw=_num(args.get("dyaw", 0.0), "dyaw", MAX_SHIFT_DEG))
        return name, a
    if name == "lead_arm":
        if args.get("arm") not in ("left", "right"):
            raise _Invalid(f"lead_arm.arm: expected 'left' or 'right' (got {args.get('arm')!r})")
        return name, dict(arm=args["arm"])
    if name == "approach_from":
        if args.get("dir") not in APPROACH_DIRS:
            raise _Invalid(f"approach_from.dir: expected one of {list(APPROACH_DIRS)} (got {args.get('dir')!r})")
        return name, dict(dir=args["dir"])
    return name, {}


def _arm_margins(rs):
    """{side: smallest normalised joint margin over the members that hold}, None for a side when no member holds."""
    good = [r for r in rs if r["ok"]]
    return {s: (min(min(r["margin_by_joint"][s]) for r in good) if good else None) for s in ("left", "right")}


def _summ(st, vals, rs):
    """the numbers of one hold evaluation for the evidence of a what-if answer."""
    d = dict(n_members=vals["n_members"], n_ok=vals["n_ok"], base_offset=vals.get("base_offset"), min_margin=vals.get("min_margin"),
             margin_by_arm=_arm_margins(rs), clear_min_m=vals.get("clear_min_m"), pair=vals.get("pair"))
    if vals.get("tilt_deg"):
        d["claw_tilt_deg"] = vals["tilt_deg"]            # [min, max over the members] of the tilt each claw holds at (+ = tip down; searched in -10..+30, the planner's model)
    if st != "ok":
        d["binding"] = vals.get("binding")
        d["why"] = _binding(next(r for r in rs if not r["ok"]))[1]
    return d


def _wi_out(query, status, verdict, evidence, why, is_set):
    g = None if verdict is None else ("sampled" if verdict else "refuted")
    return dict(query=query, status=status, verdict=verdict, evidence=evidence, guarantee=g, set_guarantee=SET_GUARANTEE if is_set else None, why=why)


def _approach_offset(backend, world, dir_):
    """(dx, dy, dyaw_deg) from the world's current base pose to the pose on side `dir_` of the object at the same distance, turned to face it (module doc).  GeometryMissing / backend errors propagate."""
    x0, y0, a0 = backend.start_pose(world)
    ox, oy = (float(v) for v in backend.object_box(world)["xy"][:2])
    th = {"front": 0.0, "back": math.pi, "left": -math.pi / 2, "right": math.pi / 2}[dir_]
    rx, ry = x0 - ox, y0 - oy
    nx, ny = ox + math.cos(th) * rx - math.sin(th) * ry, oy + math.sin(th) * rx + math.cos(th) * ry
    return (nx - x0, ny - y0, math.degrees(th)), (nx, ny, a0 + th)


def _what_if(query, backend, world, is_set, deadline=None):
    name, a = _wi_args(query)
    ws = members(backend, world)
    if name == "base_shift":
        off = (a["dx"], a["dy"], a["dyaw"])
        st, vals, why, rs = _hold_eval(ws, None, off, None, deadline)
        ev = _summ(st, vals, rs)
        ev["shift"] = dict(dx_m=a["dx"], dy_m=a["dy"], dyaw_deg=a["dyaw"])
        return _wi_out(query, "ok", st == "ok", ev, f"base shifted by dx={a['dx']} m, dy={a['dy']} m, dyaw={a['dyaw']} deg from the current base: {why}", is_set)
    if name == "roll_flip":
        per = {}
        for roll in (0, 180):
            st, vals, why, rs = _hold_eval(ws, None, BASE_AT_START, dict(side="same", roll_deg=roll, pitch_deg=FREE_TILT), deadline)
            per[f"roll_{roll}"] = dict(_summ(st, vals, rs), holds=(st == "ok"))
        holds = [k for k, v in per.items() if v["holds"]]
        return _wi_out(query, "ok", bool(holds), dict(per, rolls_that_hold=holds), "rolls that hold both claws: " + (", ".join(holds) if holds else "none (roll 0 and roll 180 both refused)"), is_set)
    if name == "lead_arm":
        st, vals, why, rs = _hold_eval(ws, None, BASE_AT_START, None, deadline)
        ev = _summ(st, vals, rs)
        other = "right" if a["arm"] == "left" else "left"
        m = ev["margin_by_arm"]
        ev["arm"], ev["other"] = a["arm"], other
        if st != "ok":
            return _wi_out(query, "ok", False, ev, f"no hold at the current base, so no arm can lead: {why}", is_set)
        v = m[a["arm"]] >= m[other]
        return _wi_out(query, "ok", bool(v), ev, f"{a['arm']} arm smallest joint margin {m[a['arm']]:.3f} vs {other} {m[other]:.3f}: " + ("it is the better-conditioned arm" if v else "the other arm has more joint margin"), is_set)
    off, pose = _approach_offset(backend, world, a["dir"])                  # approach_from
    st, vals, why, rs = _hold_eval(ws, None, off, None, deadline)
    ev = _summ(st, vals, rs)
    ev["dir"], ev["base_pose"] = a["dir"], [float(v) for v in pose]
    return _wi_out(query, "ok", st == "ok", ev, f"base on the {a['dir']} side of the object, pose x={pose[0]:.3f} y={pose[1]:.3f} yaw={pose[2]:.3f}: {why}", is_set)


# ------------------------------------------------------------------------------------------------------------------------------ entry point
def _out(query, status, why, vals=None, is_set=False):
    return dict(query=query, status=status, **(vals or {}), guarantee=GUARANTEE, set_guarantee=SET_GUARANTEE if is_set else None, why=why)


def _answer_what_if(query, backend, world, geometry_mode, cap_s=None):
    """a what-if query (module doc); never raises.  Wall cap cap_s (default WHAT_IF_CAP_S): past it status "unknown", verdict None, guarantee "none"."""
    import time
    from world_model.v2.backends.carry import nyu_hold as NH
    is_set = False
    cap = WHAT_IF_CAP_S if cap_s is None else float(cap_s)
    try:
        is_set = is_set_backend(backend)
        if geometry_mode and not is_set:
            return _wi_out(query, "refused", None, {}, "truth backend blocked in geometry mode", False)
        return _what_if(query, backend, world, is_set, deadline=time.monotonic() + cap)
    except NH.HoldTimeout:
        out = _wi_out(query, "unknown", None, dict(time_cap_s=cap), f"unknown (time cap): the hold search did not finish in {cap:g} s (WHAT_IF_CAP_S, ASSUMED); no hold and no refusal found", is_set)
        out["guarantee"] = "none"
        return out
    except _Invalid as e:
        return _wi_out(query, "invalid", None, {}, str(e), is_set)
    except GeometryMissing as e:
        return _wi_out(query, "refused", None, {}, f"GeometryMissing: {e}", is_set)
    except Exception as e:                                                    # never raises
        return _wi_out(query, "refused", None, {}, f"backend error {type(e).__name__}: {str(e)[:300]}", is_set)


def answer(query, task, backend, world, geometry_mode=False) -> dict:
    """see the module docstring.  Never raises."""
    is_set = False
    if isinstance(query, dict) and query.get("query", query.get("skill")) in WHAT_IF:
        return _answer_what_if(query, backend, world, geometry_mode)
    try:
        name, p = _parse(query)
        is_set = is_set_backend(backend)
        if geometry_mode and not is_set:
            return _out(query, "missing", "truth backend blocked in geometry mode", None, False)
        if name == "path_clear":
            st, vals, why = _path_query(p, backend, world, task)
        else:
            st, vals, why = _hold_query(name, p, backend, world)
        return _out(query, st, why, vals, is_set)
    except _Invalid as e:
        return _out(query, "invalid", str(e), None, is_set)
    except GeometryMissing as e:
        return _out(query, "missing", f"GeometryMissing: {e}", None, is_set)
    except Exception as e:                                                    # never raises
        if getattr(e, "reason", None) == "grasp_unreachable":                 # path_clear: backend.sweep needs the arm hold pose of the carried object
            return _out(query, "missing", f"no hold pose for the carried object at its start pose (the sweep needs the arms' hold pose): {str(e)[:200]}", None, is_set)
        return _out(query, "missing", f"backend error {type(e).__name__}: {str(e)[:300]}", None, is_set)
