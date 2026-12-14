"""teleop/web/pick_reach.py -- the `pick_reach` websocket message ("can I pick <object> from here?" / "reach <object>").  SIMULATION ONLY.

    reply = handle(worker, msg)      # -> a `pick_reach_result` dict to send NOW (never raises)

READ-ONLY: it never selects, never moves, never arms.  The typed phrase is matched like pick_query (proposer/house/lang/pick_reach.match: the query words are
dropped, then pick_query.match).  Only a single match asks the planner:
    * non-CHOSEN match (NO_SCAN / NO_MATCH / AMBIGUOUS)  -> final reply now, answer UNKNOWN + why.
    * CHOSEN -> interim reply status=PLANNING (answer None); the sim thread snapshots a COPY of the sim, a worker thread runs `reach_planner`, and the
      final `pick_reach_result` {status CHOSEN, answer YES|NO|UNKNOWN, ...} is sent by the server writer (PickLink.reach.take()).
The proposal -> PickTarget (world frame) conversion: robot-frame centroid / extent / yaw of the scan are rotated by the snapshot base pose
(proposals_pose()); half_extents = extent / 2; mass_kg = (m, m) with m = the proposal's `mass_est`
(assign.est_mass = DENSITY_PRIOR 100 kg/m3 x OBB volume, max'ed with a VLM guess; checks/house/pick/assign.py) -- a point prior, not a measured range.
"""
from __future__ import annotations

import math

from world_model.v2.proposer.house.lang import pick_reach as PR
from world_model.v2.proposer.house.lang import pick_query as PQ
from world_model.v2.backends.house.teleop.web import pick_link as PLK
from world_model.v2.checks.house.pick import assign as A

MAX_TEXT = 200


def _reply(text, req, status, why, **kw):
    return dict(type="pick_reach_result", req=req, text=text, status=status, chosen_id=kw.pop("chosen_id", None), answer=kw.pop("answer", "UNKNOWN"), why=why, **kw)


def target_from_proposal(raw, snap_pose, growth=None):
    """raw proposal (robot frame at the scan) + scan base pose (x, y, yaw, lift) -> world-frame target dict, or None if a field is missing."""
    try:
        cx, cy, cz = (float(v) for v in raw["centroid"])
        a, b, h = (float(v) for v in raw["extent"])
        x, y, th = float(snap_pose[0]), float(snap_pose[1]), float(snap_pose[2])
        c, s = math.cos(th), math.sin(th)
        m = float(raw.get("mass_est") or 0.0) or A.est_mass((a, b, h))
        gx, gz = (0.0, 0.0) if not growth else (float(growth["xy"]), float(growth["z"]))     # USER 2026-12-09: the box grows by the pose error since the scan (box_error.py)
        return dict(center=(x + c * cx - s * cy, y + s * cx + c * cy, cz + 0.5 * gz), half_extents=(a / 2 + gx, b / 2 + gx, h / 2 + 0.5 * gz), yaw=th + float(raw.get("yaw", 0.0)),
                    mass_kg=(m, m), name=str(raw.get("label", "")))
    except (KeyError, TypeError, ValueError):
        return None


def handle(worker, msg):
    text = msg.get("text") if isinstance(msg, dict) else None
    text = text.strip()[:MAX_TEXT] if isinstance(text, str) else ""
    req = msg.get("req") if isinstance(msg, dict) and isinstance(msg.get("req"), (int, str)) else None
    pick = getattr(worker, "pick", None)
    if pick is None:
        return _reply(text, req, PQ.NO_SCAN, "not a pick task")
    tel = (getattr(worker, "telemetry", None) or {}).get("pick") or {}
    fr = tel.get("frame") or [640, 360]
    r = PR.match(text, tel.get("proposals") or [], frame_w=fr[0])
    if r["status"] != PQ.CHOSEN:
        return _reply(text, req, r["status"], r["why"], candidates=r["candidates"], labels=r["labels"], rule=r["rule"])
    oid = r["chosen_id"]
    if getattr(pick, "reach", None) is None:
        return _reply(text, req, PQ.CHOSEN, "no reach planner is wired in this server", chosen_id=oid, rule=r["rule"])
    if pick.running():
        return _reply(text, req, PQ.CHOSEN, f"a pick is running (status {pick.status}); ask again when it is idle", chosen_id=oid, rule=r["rule"])
    if pick.reach.busy():
        return _reply(text, req, PQ.CHOSEN, "the previous reach query is still running", chosen_id=oid, rule=r["rule"])
    raw = next((p for p in pick.ps.proposals_raw() if p.get("id") == oid), None)
    pose = pick.ps.proposals_pose()
    g = pick.growth(worker.sim.pose()) if getattr(worker, "sim", None) is not None and hasattr(pick, "growth") else None
    tgt = None if raw is None or pose is None else target_from_proposal(raw, pose, None if g is None else dict(xy=g["xy"], z=g["z"]))
    if tgt is None:
        return _reply(text, req, PQ.CHOSEN, "the proposal has no 3D box any more; scan again", chosen_id=oid, rule=r["rule"])
    stale = bool(tel.get("stale"))
    pick.enqueue_reach(dict(req=req, text=text, chosen_id=oid, label=(r["candidates"][0] or {}).get("label"), rule=r["rule"], stale=stale, target=tgt))
    return _reply(text, req, "PLANNING", f"{r['why']}; checking with the planner", chosen_id=oid, answer=None, label=(r["candidates"][0] or {}).get("label"), rule=r["rule"])


def final_replies(worker):
    """finished reach answers to push to the client (server writer calls this every loop)."""
    pick = getattr(worker, "pick", None)
    rq = getattr(pick, "reach", None)
    return rq.take() if rq is not None else []
