"""teleop/web/path_query.py -- the `path_query` websocket message ("is the path to <surface> clear?").  SIMULATION ONLY.

    reply = handle(worker, msg)      # -> a `path_query_result` dict to send NOW (never raises)

READ-ONLY: it never moves, arms or selects anything.  The typed phrase is matched against the surfaces of the placement table of the scene
(proposer/house/lang/pick_path.match; core/worlds/pick_placement.PLACEMENT).  Only one MATCHED surface with a stand-off pose asks the checker:
    * no match / ambiguous / no stand-off poses in this run / no checker wired / previous query still running -> final reply now, answer UNKNOWN + why.
    * MATCHED -> interim reply status=PLANNING (answer None); the sim thread snapshots a COPY of the shield grid, a worker thread runs the route check
      (backends/house/teleop/web/path_query.py), and the final `path_query_result` {status DONE, answer YES|NO|UNKNOWN, ...} is sent by the server writer
      (PickLink.path.take()).
The footprint, the wall buffers and the docks are read from the running shield (worker.shield): cfg.fp_wall (chassis only in task=pick) else sim.fp, and in task=pick also the
shield's ReachOver (shield.reach): the route is swept with the shield's two passes (the chassis box vs the whole grid; each arm's hull at the CURRENT arm pose vs the grid minus
the cells that arm is above); cfg.d_wall,
cfg.d_wall_dock, cfg.dock_radius, cfg.loc_margin; shield.docks.  The stand-off poses come from sim.pick_layout (only `--pick-table off` has them).
"""
from __future__ import annotations

from world_model.v2.proposer.house.lang import pick_path as PP


def _reply(text, req, status, why, **kw):
    return dict(type="path_query_result", req=req, text=text, status=status, answer=kw.pop("answer", "UNKNOWN"), surface=kw.pop("surface", None),
                standoff=kw.pop("standoff", None), why=why, stale=False, **kw)


def _fp_of(worker, shield, sim):
    fw = getattr(getattr(shield, "cfg", None), "fp_wall", None)
    if fw is not None:
        return dict(x=list(fw["x"]), y=list(fw["y"])), "shield cfg.fp_wall (chassis only, task=pick)"
    return dict(x=list(sim.fp["x"]), y=list(sim.fp["y"])), "sim.fp (the fixed box of the robot that is built)"


def handle(worker, msg):
    text = msg.get("text") if isinstance(msg, dict) else None
    text = text.strip()[:200] if isinstance(text, str) else ""
    req = msg.get("req") if isinstance(msg, dict) and isinstance(msg.get("req"), (int, str)) else None
    sim = getattr(worker, "sim", None)
    pick = getattr(worker, "pick", None)
    scene = getattr(getattr(worker, "a", None), "scene", None)
    if sim is None or pick is None:
        return _reply(text, req, "DONE", "not a pick task: stand-off poses exist only for --task pick")
    r = PP.match(text, scene)
    if r["status"] != PP.MATCHED:
        return _reply(text, req, "DONE", r["why"], candidates=r["candidates"], surfaces=r["surfaces"])
    name = r["surface"]
    layout = getattr(sim, "pick_layout", None)
    so = None if layout is None else layout.standoffs.get(name)
    if so is None:
        return _reply(text, req, "DONE", "no stand-off poses in this run (--pick-table on): start with --pick-table off", surface=name)
    standoff = dict(x=float(so.x), y=float(so.y), yaw=float(so.yaw), lift=float(so.lift))
    pq = getattr(pick, "path", None)
    if pq is None:
        return _reply(text, req, "DONE", "no path checker is wired in this server", surface=name, standoff=standoff)
    if pq.busy():
        return _reply(text, req, "DONE", "the previous path query is still running", surface=name, standoff=standoff)
    shield = getattr(worker, "shield", None)
    cfg = getattr(shield, "cfg", None)
    if cfg is None:
        return _reply(text, req, "DONE", "no shield in this server: its wall buffers are unknown", surface=name, standoff=standoff)
    fp, fp_src = _fp_of(worker, shield, sim)
    cfgd = dict(d_wall=float(cfg.d_wall), d_wall_dock=float(cfg.d_wall_dock), dock_radius=float(cfg.dock_radius), loc_margin=float(cfg.loc_margin))
    docks = [[float(x), float(y)] for x, y in (getattr(shield, "docks", None) or [])]
    pick.enqueue_path(dict(req=req, text=text, surface=name, standoff=standoff, rule=r["rule"], fp=fp, fp_source=fp_src, cfg=cfgd, docks=docks,
                           reach=getattr(shield, "reach", None)))        # the shield's ReachOver (task=pick): the arm pass of the route check; the sim thread reads it at snapshot time
    return _reply(text, req, "PLANNING", f"{r['why']}; checking the route on the shield grid", answer=None, surface=name, standoff=standoff)


def final_replies(worker):
    """finished path answers to push to the client (server writer calls this every loop)."""
    pick = getattr(worker, "pick", None)
    pq = getattr(pick, "path", None)
    if pq is None:
        return []
    sim = getattr(worker, "sim", None)
    try:
        pose = None if sim is None else [float(v) for v in sim.pose()[:3]]
    except Exception:      # noqa: BLE001
        pose = None
    return pq.take(pose)
