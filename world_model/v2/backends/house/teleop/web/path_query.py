"""teleop/web/path_query.py -- "is the path to <surface> clear?": a static-grid route check on a COPY of the shield's grid, off the sim thread.  SIMULATION ONLY.

    pq = PathQuery()                      # planner = check_route (injectable for tests): planner(snap) -> answer dict; may raise PlannerUnavailable
    pq.submit(sim, job)                   # SIM THREAD only: copies sim.occ_ctrl and sim.d, hands the copy to ONE worker thread; never touches the live data
    for r in pq.take(pose_now): ...       # any thread: finished `path_query_result` dicts (each once); `stale` = the robot moved since the snapshot

Read-only: nothing here moves, arms or selects anything.  The check is STATIC: it reads the grid as it is at query time.  People move, so they are not in it;
the shield's person rows still run live.  What it does, in order (the footprint, buffers and grid are the ones the shield's wall rows use):
  grid        sim.occ_ctrl (the grid the shield reads: house + the pick scene's table / props / furniture tops), copied with its EDT.
  footprint   job["fp"] = shield cfg.fp_wall (chassis only, task=pick) else sim.fp (the fixed box of the robot that is built).  Task=pick (the shield has a ReachOver, job["reach"]): the
              shield's TWO passes, swept along the route with the arms rigid on the base: (1) the chassis box vs the whole grid; (2) each arm's padded xy hull AT THE CURRENT ARM POSE
              AND LIFT (the arms as they are now: at the hold / READY pose when stowed, jogged ones as jogged) vs the grid without the cells that arm is above (cell top hz < the arm's
              live lowest point outside the chassis, teleop/reach_over.py).  The arm pose is read at query time; the check does not know that it will change.
  buffer      required wall clearance per pose = ShieldCfg.d_wall (0.10 m) away from the docks, ShieldCfg.d_wall_dock within ShieldCfg.dock_radius of a dock
              (the stand-off poses, shield.docks), plus ShieldCfg.loc_margin: the rule of Shield._keep_rows.
  route       candidate 1 = the straight line (translate at the robot's yaw, rotate at the end); candidate 2.. = house/nav.astar on the 2 cm planning grid
              (nav.coarsen for the cell grid; free map = exact 1 cm footprint test at the cell centres; the base is holonomic (swerve): ONE constant yaw per route, the stand-off yaw or the robot's own; a ladder of extra pads PLAN_SLACK_M) from a start anchor to an approach anchor in front of the
              stand-off, joined by straight stubs.  The stand-off pose itself is only ever checked on the 1 cm grid (a 2 cm cell cannot place it).
  sweep       every route is densified (1 cm / 3 deg) and each pose is tested on the 1 cm grid: nav.poses_clearance(fp) >= the required clearance.
  answer      YES  a route passes the sweep (length, minimum clearance)
              NO   none does: the first blocking cell of a diagnostic route (see _diagnose) and what occupies it (grid source / house body name)
              UNKNOWN  the planner could not run (PlannerUnavailable / exception): never YES without a swept route.
People are NOT part of the check (the grid has no people; they move, the shield's person rows act live).
ASSUMED numbers (planner heuristics; the YES guard is the sweep with the shield's own buffers): APPROACH_MAX_M, ANCHOR_STEP_M, PLAN_SLACK_M, PLAN_K, SWEEP_STEP_M, SWEEP_STEP_RAD,
STALE_POS_M, STALE_YAW_RAD.
"""
from __future__ import annotations

import math
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
from scipy import ndimage

from world_model.v2.backends.house.teleop.web.pick_link import clean
from world_model.v2.core.planner_unavailable import PlannerUnavailable

APPROACH_MAX_M = 0.80      # ASSUMED: the farthest anchor tried in front of the stand-off / around the start [m]
ANCHOR_STEP_M = 0.05       # ASSUMED: anchor search step [m]
PLAN_SLACK_M = (0.01, 0.02)   # ASSUMED: extra pad of the planning grid on top of the shield buffers (covers raster noise; first is tried first); the sweep always uses the exact buffers
PLAN_K = 2                 # ASSUMED: planning grid pitch = PLAN_K x the 1 cm grid (2 cm)
SWEEP_STEP_M = 0.01        # ASSUMED: pose spacing of the fine sweep [m] (= the fine grid cell)
SWEEP_STEP_RAD = math.radians(3.0)   # ASSUMED: yaw spacing of the fine sweep
STALE_POS_M = 0.05         # ASSUMED: the answer is stale when the base is farther than this from the snapshot pose [m]
STALE_YAW_RAD = math.radians(3.0)    # ASSUMED
ASSUMPTIONS = dict(approach_max_m=APPROACH_MAX_M, anchor_step_m=ANCHOR_STEP_M, plan_slack_m=PLAN_SLACK_M, plan_pitch_cells=PLAN_K, sweep_step_m=SWEEP_STEP_M,
                   sweep_step_deg=math.degrees(SWEEP_STEP_RAD), stale_pos_m=STALE_POS_M, stale_yaw_deg=math.degrees(STALE_YAW_RAD))
NOTE = ("static-grid check at query time: the grid is the shield's map as it is now; people move and are not in it (the shield still runs live); "
        "YES means a swept route exists, not that the operator will drive it")
PLANNER = "straight line, then house/nav.astar on a 2 cm planning grid (8 headings) + 1 cm fine-grid sweep with nav.poses_clearance"


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ------------------------------------------------------------------------------------------------ snapshot (sim thread)
def snapshot(sim, job):
    """copy everything the check reads off the live sim: pose, the shield grid (+EDT), the truth grid, the data (for the occupier lookup)."""
    from world_model.v2.backends.house import nav as N
    g = getattr(sim, "occ_ctrl", None)
    if g is None or getattr(g, "edt", None) is None:
        raise PlannerUnavailable("the sim has no shield grid (occ_ctrl) to check")
    grid = N.Grid(float(g.res), float(g.x0), float(g.y0), np.array(g.occ, bool, copy=True), np.array(g.edt, float, copy=True))
    t = getattr(sim, "occ", None)
    d = mujoco.MjData(sim.m)
    mujoco.mj_copyData(d, sim.m, sim.d)
    pose = tuple(float(v) for v in np.asarray(sim.pose(), float)[:3])
    arms = None
    reach = job.get("reach")
    if reach is not None:
        live = reach.arms(sim)                              # sim thread: the arms at this tick (hull in the robot frame, live lowest z)
        arms = dict(parts=[dict(name=a.name, poly=np.array(a.poly, float), z_low=float(a.z_low)) for a in live], hz=np.array(reach.hz, float, copy=True))
    return dict(job=job, pose=pose, grid=grid, truth=None if t is None else np.array(t.occ, bool, copy=True), m=sim.m, d=d,
                with_people=bool(getattr(sim, "with_people", False)), arms=arms)


# ------------------------------------------------------------------------------------------------ the shield's wall rule
class Need:
    """required wall clearance per pose: the rule of Shield._keep_rows (d_wall_dock within dock_radius of a dock, else d_wall) + loc_margin."""

    def __init__(self, d_wall, d_dock, dock_radius, docks, loc_margin=0.0):
        self.d_wall, self.d_dock, self.rad, self.loc = float(d_wall), float(d_dock), float(dock_radius), float(loc_margin)
        self.docks = np.asarray(docks, float).reshape(-1, 2)

    @classmethod
    def of(cls, job):
        c = job["cfg"]
        return cls(c["d_wall"], c["d_wall_dock"], c["dock_radius"], job.get("docks") or [], c.get("loc_margin", 0.0))

    def zero(self):
        return Need(0.0, 0.0, self.rad, self.docks, 0.0)

    def near_dock(self, x, y):
        if not len(self.docks):
            return np.zeros(np.shape(x), bool)
        dx = np.asarray(x, float)[..., None] - self.docks[:, 0]
        dy = np.asarray(y, float)[..., None] - self.docks[:, 1]
        return (np.hypot(dx, dy) < self.rad).any(axis=-1)

    def at(self, P):
        P = np.atleast_2d(P)
        return np.where(self.near_dock(P[:, 0], P[:, 1]), self.d_dock, self.d_wall) + self.loc


# ------------------------------------------------------------------------------------------------ the footprint = the shield's two passes
ARM_LATTICE_M = 0.02         # interior sample spacing of an arm hull [m] (as nav.rect_pts's interior lattice)


def _poly_pts(poly, step=0.01, interior=ARM_LATTICE_M):
    """robot-frame sample points of a convex counter-clockwise polygon: boundary every `step`, interior lattice every `interior`."""
    poly = np.asarray(poly, float)
    bnd = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        bnd.append(a + (b - a) * (np.arange(n) / n)[:, None])
    gx, gy = np.meshgrid(np.arange(poly[:, 0].min(), poly[:, 0].max() + 1e-9, interior), np.arange(poly[:, 1].min(), poly[:, 1].max() + 1e-9, interior))
    g = np.stack([gx.ravel(), gy.ravel()], 1)
    return np.concatenate(bnd), g[_in_poly(poly, g)]


def _in_poly(poly, pts):
    inside = np.ones(len(pts), bool)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        e = b - a
        inside &= (e[0] * (pts[:, 1] - a[1]) - e[1] * (pts[:, 0] - a[0])) >= -1e-12
    return inside


def _pts_clearance(F, pts, poses):
    """nav.poses_clearance for an arbitrary robot-frame point set: (collide[N], clearance[N]) = (any point on an occupied cell or off the grid, min EDT over the points)."""
    poses = np.atleast_2d(np.asarray(poses, float))
    ny, nx = F.occ.shape
    out_c = np.zeros(len(poses), bool)
    out_d = np.zeros(len(poses))
    for k0 in range(0, len(poses), 64):
        P = poses[k0:k0 + 64]
        c, s = np.cos(P[:, 2])[:, None], np.sin(P[:, 2])[:, None]
        wx = P[:, 0:1] + c * pts[None, :, 0] - s * pts[None, :, 1]
        wy = P[:, 1:2] + s * pts[None, :, 0] + c * pts[None, :, 1]
        ix = np.floor((wx - F.x0) / F.res).astype(int)
        iy = np.floor((wy - F.y0) / F.res).astype(int)
        oob = (ix < 0) | (ix >= nx) | (iy < 0) | (iy >= ny)
        dd = np.where(oob, 0.0, F.edt[np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)])
        out_d[k0:k0 + 64] = dd.min(axis=1)
        out_c[k0:k0 + 64] = (dd <= 0.0).any(axis=1)
    return out_c, out_d


class Foot:
    """the robot's shape for the route check: parts = [(name, shape, pts, grid)]; `shape` is the chassis rectangle (dict x / y) or an arm hull polygon (k, 2), `pts` its robot-frame
    sample points, `grid` the grid that part is checked against (the whole shield grid for the chassis; the grid without the cells that arm is above for an arm)."""

    def __init__(self, parts):
        self.parts = parts

    @classmethod
    def of(cls, snap, fp):
        """chassis rectangle `fp` vs snap["grid"], plus each arm of snap["arms"] (None: chassis only, the old check)."""
        from world_model.v2.backends.house import nav as N
        g = snap["grid"]
        bnd, inn = N.rect_pts(fp)
        parts = [("chassis", fp, np.concatenate([bnd, inn]), g)]
        arms = snap.get("arms")
        if arms:
            hz, cache = arms["hz"], {}
            for a in arms["parts"]:
                key = round(a["z_low"], 6)
                if key not in cache:                           # arms at the same height share the EDT
                    occ = g.occ & ~(hz < a["z_low"])
                    cache[key] = N.Grid(g.res, g.x0, g.y0, occ, ndimage.distance_transform_edt(~occ) * g.res)
                bnd, inn = _poly_pts(a["poly"])
                parts.append((a["name"], np.asarray(a["poly"], float), np.concatenate([bnd, inn]), cache[key]))
        return cls(parts)

    def clearance(self, P):
        col, cl = None, None
        for _n, _s, pts, g in self.parts:
            c, d = _pts_clearance(g, pts, P)
            col, cl = (c, d) if col is None else (col | c, np.minimum(cl, d))
        return col, cl

    def limiting(self, pose):
        """the part with the smallest clearance at `pose` -> (name, pts, grid)."""
        best = min(self.parts, key=lambda t: float(_pts_clearance(t[3], t[2], np.asarray(pose, float)[None])[1][0]))
        return best[0], best[2], best[3]

    def describe(self):
        return [dict(name=n, kind="box" if isinstance(sh, dict) else "arm hull", n_pts=int(len(pts))) for n, sh, pts, _g in self.parts]


# ------------------------------------------------------------------------------------------------ poses
def densify(wps):
    """waypoints [(x, y, yaw)] -> poses (N, 3): xy and yaw interpolated per leg at SWEEP_STEP_M / SWEEP_STEP_RAD (shortest yaw arc)."""
    out = [np.array(wps[0], float)[None]]
    for a, b in zip(wps[:-1], wps[1:]):
        a, b = np.array(a, float), np.array(b, float)
        dyaw = _wrap(b[2] - a[2])
        n = max(1, int(math.ceil(max(math.hypot(*(b[:2] - a[:2])) / SWEEP_STEP_M, abs(dyaw) / SWEEP_STEP_RAD))))
        t = np.arange(1, n + 1) / n
        out.append(np.stack([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * dyaw], 1))
    return np.concatenate(out)


def _corners(wps):
    """the waypoints where the travel direction changes (rotation-only and collinear waypoints dropped): start, corners, end."""
    pts = [wps[0][:2]]
    for p in wps[1:]:
        if math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 1e-9:
            pts.append(tuple(p[:2]))
    out = [pts[0]]
    for a, b, c in zip(pts[:-2], pts[1:-1], pts[2:]):
        if abs(_wrap(math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(b[1] - a[1], b[0] - a[0]))) > 1e-3:
            out.append(b)
    return out + ([pts[-1]] if len(pts) > 1 else [])


def route_length(wps):
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(wps[:-1], wps[1:])))


def sweep(grid, fp, need, wps):
    """-> (ok, i_first_bad | None, clearance[N], need[N], poses[N, 3]).  A pose is bad when it collides or its clearance is below the required buffer."""
    from world_model.v2.backends.house import nav as N
    P = densify(wps)
    col, cl = fp.clearance(P) if isinstance(fp, Foot) else N.poses_clearance(grid, fp, P)
    nd = need.at(P)
    bad = col | (cl < nd - 1e-9)
    i = int(np.argmax(bad)) if bad.any() else None
    return (i is None), i, cl, nd, P


# ------------------------------------------------------------------------------------------------ route candidates
def _free_fine(F, C, fp, pad, h):
    """free (planning-grid shape) at heading h * 45 deg: the robot origin at the coarse cell centre, heading h * 45 deg, has no fine-grid cell with EDT < pad (or occupied)
    inside the footprint rectangle.  Exact on the 1 cm grid (not nav.free_maps, whose 5 cm max-pool and half-diagonal dilation shut a door the shield would pass);
    the offset mask of the rotated rectangle is correlated with the inflated occupancy by FFT.  Outside the grid counts as occupied."""
    from scipy.signal import fftconvolve
    from world_model.v2.backends.house import nav as N
    infl = F.occ | (F.edt < pad - 1e-9) if pad > 0 else F.occ
    poly = None if isinstance(fp, dict) else np.asarray(fp, float)               # an arm hull polygon (counter-clockwise) or the chassis rectangle
    R = int(math.ceil((math.hypot(max(abs(v) for v in fp["x"]), max(abs(v) for v in fp["y"])) if poly is None else float(np.hypot(poly[:, 0], poly[:, 1]).max())) / F.res)) + 1
    big = np.pad(infl, R, constant_values=True).astype(np.float32)
    ii = np.arange(-R, R + 1)
    gx, gy = np.meshgrid(ii * F.res, ii * F.res)
    ny, nx = C.occ.shape
    th = h * 2 * math.pi / N.NTH
    c, s_ = math.cos(th), math.sin(th)
    lx, ly = c * gx + s_ * gy, -s_ * gx + c * gy
    if poly is None:
        msk = ((lx >= fp["x"][0]) & (lx <= fp["x"][1]) & (ly >= fp["y"][0]) & (ly <= fp["y"][1])).astype(np.float32)
    else:
        msk = _in_poly(poly, np.stack([lx.ravel(), ly.ravel()], 1)).reshape(lx.shape).astype(np.float32)
    hit = fftconvolve(big, msk[::-1, ::-1], mode="same")[R:-R, R:-R] > 0.5      # [fine ny, fine nx]
    k = int(round(C.res / F.res))
    sub = ~hit[k // 2::k, k // 2::k]
    f = np.zeros((ny, nx), bool)
    f[:min(ny, sub.shape[0]), :min(nx, sub.shape[1])] = sub[:ny, :nx]
    return f


def _free_at(F, C, fp, need, slack, zone, h):
    """the planning free map at heading h: the dock buffer inside the dock zone, the wall buffer elsewhere (the rule of the shield), both + loc_margin + slack."""
    far_pad = need.d_wall + need.loc + slack
    near_pad = need.d_dock + need.loc + slack
    if isinstance(fp, Foot):                         # every part against its own grid (the shield's two passes): free = free for all of them
        out = None
        for _n, shape, _pts, g in fp.parts:
            f = _free_at(g, C, shape, need, slack, zone, h)
            out = f if out is None else (out & f)
        return out
    far = _free_fine(F, C, fp, far_pad, h)
    near = far if abs(near_pad - far_pad) < 1e-12 else _free_fine(F, C, fp, near_pad, h)
    return np.where(zone, near, far)


def _dock_zone(C, need):
    cx = C.x0 + (np.arange(C.occ.shape[1]) + 0.5) * C.res
    cy = C.y0 + (np.arange(C.occ.shape[0]) + 0.5) * C.res
    X, Y = np.meshgrid(cx, cy)
    return need.near_dock(X, Y)


def _cell_free(C, free, x, y, headings):
    ix, iy = (int(v) for v in C.cell(x, y))
    ny, nx = C.occ.shape
    return 0 <= ix < nx and 0 <= iy < ny and any(free[h][iy, ix] for h in headings)


def _goal_anchor(grid, C, free, fp, need, goal, hg, yaw_c):
    """a point in front of the stand-off (backing away from the furniture along -fwd) that is free on the planning grid and joined to the stand-off by a swept straight stub."""
    gx, gy, gyaw = goal
    for d in np.arange(0.0, APPROACH_MAX_M + 1e-9, ANCHOR_STEP_M):
        q = (gx - d * math.cos(gyaw), gy - d * math.sin(gyaw))
        if _cell_free(C, free, q[0], q[1], (hg,)) and sweep(grid, fp, need, [(q[0], q[1], yaw_c), (q[0], q[1], gyaw), goal])[0]:
            return q
    return None


def _start_anchor(grid, C, free_c, fp, need, start, yaw_c):
    """the nearest point around the start (8 directions) that is free on the planning grid at the route yaw and joined to the start by a swept straight stub
    (the yaw turns from the start yaw to the route yaw along the stub)."""
    sx, sy, syaw = start
    dirs = [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]
    for d in np.arange(0.0, APPROACH_MAX_M + 1e-9, ANCHOR_STEP_M):
        for ux, uy in (dirs if d > 0 else dirs[:1]):
            q = (sx + d * ux, sy + d * uy)
            if _cell_free(C, [free_c], q[0], q[1], (0,)) and sweep(grid, fp, need, [start, (q[0], q[1], yaw_c)])[0]:
                return q
    return None


def _astar_waypoints(snap, need, fp, slack, F, C, zone, h_c):
    """one A* candidate: the base is holonomic (swerve), so the route is a translation at ONE constant yaw h_c * 45 deg (nav.astar over the planning grid with the
    footprint free map of that yaw for every move direction); the yaw turns from the start yaw to h_c along the start stub, and to the stand-off yaw at the end.
    -> waypoint list or None."""
    from world_model.v2.backends.house import nav as N
    start, goal = snap["pose"], snap["goal"]
    yaw_c = h_c * 2 * math.pi / N.NTH
    free_c = _free_at(F, C, fp, need, slack, zone, h_c)
    qg = _goal_anchor(snap["grid"], C, [free_c], fp, need, goal, 0, yaw_c)
    qs = _start_anchor(snap["grid"], C, free_c, fp, need, start, yaw_c)
    if qg is None or qs is None:
        return None
    nodes = N.astar(C, [free_c] * N.NTH, (qs[0], qs[1], None), (qg[0], qg[1], None))
    if nodes is None:
        return None
    wps = [tuple(start), (qs[0], qs[1], yaw_c)]
    for x, y, _h in nodes:
        if math.hypot(x - wps[-1][0], y - wps[-1][1]) > 1e-9:
            wps.append((x, y, yaw_c))
    wps += [(qg[0], qg[1], yaw_c), (qg[0], qg[1], goal[2]), tuple(goal)]
    return wps


def _direct(snap):
    s, g = snap["pose"], snap["goal"]
    return [tuple(s), (g[0], g[1], s[2]), tuple(g)]


def _plan(snap, need, fp, F, C, zone, slacks=PLAN_SLACK_M):
    """first candidate route that passes the sweep -> (wps, sweep result) | (None, None)."""
    wps = _direct(snap)
    r = sweep(snap["grid"], fp, need, wps)
    if r[0]:
        return wps, r
    from world_model.v2.backends.house import nav as N
    k = 2 * math.pi / N.NTH
    hs = [int(round(snap["goal"][2] / k)) % N.NTH, int(round(snap["pose"][2] / k)) % N.NTH]
    for sl in slacks:
        for h_c in dict.fromkeys(hs):                 # the stand-off yaw first, then the robot's own yaw
            wps = _astar_waypoints(snap, need, fp, sl, F, C, zone, h_c)
            if wps is None:
                continue
            r = sweep(snap["grid"], fp, need, wps)
            if r[0]:
                return wps, r
    return None, None


# ------------------------------------------------------------------------------------------------ the occupier of a cell
def _geom_top(m, d, g):
    R = d.geom_xmat[g].reshape(3, 3)
    c = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
    return float(c[2] + (np.abs(R) @ m.geom_aabb[g, 3:])[2])


def what_occupies(snap, ox, oy):
    """-> (what, body).  The grid does not store sources; this looks the cell up: cells the pick scene added (pick table / hand-off slab / pp_* props) by rasterising each such
    body, house cells by an upward ray through the collision geoms at the cell centre (as nav.build_occupancy), named by the body."""
    from world_model.v2.backends.house import nav as N
    from world_model.v2.backends.house.teleop import occ_extra as OX
    grid, truth, m, d = snap["grid"], snap["truth"], snap["m"], snap["d"]
    x, y = grid.x0 + (ox + 0.5) * grid.res, grid.y0 + (oy + 0.5) * grid.res
    if m is None or d is None:
        return "map cell (no scene model to look the source up)", None
    if truth is None or not truth[oy, ox]:
        for b in OX.pick_bodies(m, ()):
            if OX.rasterize(grid, m, d, [b])[oy, ox]:
                nm = m.body(b).name
                return ("prop" if nm.startswith("pp_") else "pick-scene body"), nm
        return "map cell (not in the house grid, no pick-scene body found)", None
    mask = np.array([0, 0, 0, 1, 1, 0], np.uint8)
    gid = np.zeros(1, np.int32)
    z0 = -0.3
    for _ in range(6):
        dist = mujoco.mj_ray(m, d, np.array([x, y, z0]), np.array([0.0, 0.0, 1.0]), mask, 1, -1, gid)
        if dist < 0:
            break
        if z0 + dist >= N.ROBOT_TOP:
            break
        g = int(gid[0])
        if _geom_top(m, d, g) > N.Z_BASE:
            nm = m.body(int(m.geom_bodyid[g])).name or ""
            kind = "wall" if "wall" in nm.lower() else ("door" if "door" in nm.lower() else "furniture")
            return kind, nm
        z0 = z0 + dist + 0.002
    return "house grid cell (source not identified)", None


def _blocker(snap, grid, fp, pose, idx):
    """the occupied cell nearest the footprint sample that limits `pose` -> dict(x, y, cell, what, body)."""
    from world_model.v2.backends.house import nav as N
    if isinstance(fp, Foot):                           # the part that limits this pose, with its own grid
        _nm, pts, grid = fp.limiting(pose)
        idx = ndimage.distance_transform_edt(~grid.occ, return_distances=False, return_indices=True)
    else:
        bnd, inn = N.rect_pts(fp)
        pts = np.concatenate([bnd, inn])
    c, s = math.cos(pose[2]), math.sin(pose[2])
    wx = pose[0] + c * pts[:, 0] - s * pts[:, 1]
    wy = pose[1] + s * pts[:, 0] + c * pts[:, 1]
    ix = np.floor((wx - grid.x0) / grid.res).astype(int)
    iy = np.floor((wy - grid.y0) / grid.res).astype(int)
    ny, nx = grid.occ.shape
    oob = (ix < 0) | (ix >= nx) | (iy < 0) | (iy >= ny)
    if oob.any():
        k = int(np.argmax(oob))
        return dict(x=float(wx[k]), y=float(wy[k]), cell=None, what="outside the map grid", body=None)
    dd = grid.edt[iy, ix]
    k = int(np.argmin(dd))
    oy, ox = (int(v) for v in idx[:, iy[k], ix[k]])
    what, body = what_occupies(snap, ox, oy)
    return dict(x=float(grid.x0 + (ox + 0.5) * grid.res), y=float(grid.y0 + (oy + 0.5) * grid.res), cell=[ox, oy], what=what, body=body)


def _blocked_at(snap, grid, fp, need, r):
    """r = a failed sweep result -> the blocked_at dict at its first bad pose."""
    _, i, cl, _nd, P = r
    idx = ndimage.distance_transform_edt(~grid.occ, return_distances=False, return_indices=True)
    b = _blocker(snap, grid, fp, P[i], idx)
    b["part"] = fp.limiting(P[i])[0] if isinstance(fp, Foot) else "chassis"               # which part of the footprint is closest there: "chassis" or an arm root name
    b.update(at_pose=[float(P[i][0]), float(P[i][1]), float(P[i][2])], clearance_m=float(cl[i]), required_m=float(need.at(P[i:i + 1])[0]))    # required = the REAL need, also when the pose was found by a zero-buffer sweep
    return b


def _who(b):
    return "" if b.get("part") in (None, "chassis") else f" (the {b['part']} arm hull is the part that gets there)"


def _diagnose(snap, need, fp, F, C, zone):
    """the answer was NO: (blocked_at, why).  First a route that only has to be collision-free (zero buffer); if one exists the blocking cell is where it first
    comes closer than the shield's buffer.  If none exists, the straight line from the robot to the stand-off: its first blocking cell."""
    grid = snap["grid"]
    need0 = need.zero()
    wps, r0 = _plan(snap, need0, fp, F, C, zone, slacks=(0.01, 0.02))
    if wps is not None:
        r = sweep(grid, fp, need, wps)
        if not r[0]:
            b = _blocked_at(snap, grid, fp, need, r)
            return b, (f"a collision-free route of {route_length(wps):.2f} m exists, but none keeps the shield's wall buffer: it first comes to {b['clearance_m']:.3f} m "
                       f"(needs {b['required_m']:.3f} m) at ({b['at_pose'][0]:.2f}, {b['at_pose'][1]:.2f}) next to {b['what']}{_who(b)}")
    r = sweep(grid, fp, need0, _direct(snap))
    if r[0]:
        r = sweep(grid, fp, need, _direct(snap))
    if not r[0]:
        b = _blocked_at(snap, grid, fp, need, r)
        return b, (f"no collision-free route was found; the straight line from the robot first {'collides with' if b['clearance_m'] <= 0 else 'comes within ' + format(b['clearance_m'], '.3f') + ' m of'} "
                   f"{b['what']}{_who(b)} at ({b['x']:.2f}, {b['y']:.2f}) (the shield needs {b['required_m']:.3f} m there)")
    return None, "no route with the required clearance was found (the planner could not place a start or approach anchor)"


# ------------------------------------------------------------------------------------------------ the check
def check_route(snap):
    """snapshot -> the answer fields of `path_query_result` (YES | NO; raises PlannerUnavailable when it cannot run)."""
    try:
        from world_model.v2.backends.house import nav as N
    except Exception as e:      # noqa: BLE001
        raise PlannerUnavailable(f"house route planner unavailable: {type(e).__name__}: {str(e)[:120]}") from e
    job = snap["job"]
    grid, fp_box = snap["grid"], job["fp"]
    fp = Foot.of(snap, fp_box)                        # chassis box vs the whole grid + (task=pick) each arm hull vs the grid without the cells that arm is above
    st = job["standoff"]
    snap = dict(snap, goal=(float(st["x"]), float(st["y"]), float(st["yaw"])))
    need = Need.of(job)
    F = grid
    C = N.coarsen(F, PLAN_K)
    zone = _dock_zone(C, need)
    t0 = time.perf_counter()
    wps, r = _plan(snap, need, fp, F, C, zone)
    arms = snap.get("arms")
    common = dict(footprint=dict(x=list(fp_box["x"]), y=list(fp_box["y"]), source=job.get("fp_source"),
                                 arms=None if not arms else dict(pose="the arms and lift as they are at query time, rigid on the base along the route (hold / READY pose when stowed)",
                                                                 rule="each arm's padded xy hull vs the shield grid without the cells lower than that arm's live lowest point outside the chassis",
                                                                 z_low_m={a["name"]: (None if not np.isfinite(a["z_low"]) else round(float(a["z_low"]), 3)) for a in arms["parts"]},
                                                                 parts=fp.describe())),
                  required_clear_m=dict(wall=need.d_wall + need.loc, dock=need.d_dock + need.loc, dock_radius=need.rad),
                  people=dict(included=False, in_scene=snap["with_people"],
                              why="the grid holds no people: they move, the shield's person rows act live"),
                  planner=PLANNER, note=NOTE, assumptions=ASSUMPTIONS)
    if wps is not None:
        _, _, cl, nd, P = r
        corner = _corners(wps)
        L = route_length(wps)
        i_min = int(np.argmin(cl))
        out = dict(answer="YES", length_m=L, min_clear_m=float(cl[i_min]), margin_min_m=float((cl - nd).min()), n_poses=int(len(P)),
                   route=[[round(float(p[0]), 3), round(float(p[1]), 3)] for p in corner],
                   why=f"route of {L:.2f} m; closest approach {cl[i_min]:.3f} m at ({P[i_min][0]:.2f}, {P[i_min][1]:.2f}) where the shield needs {nd[i_min]:.3f} m; "
                       f"tightest margin {float((cl - nd).min()):.3f} m")
    else:
        b, why = _diagnose(snap, need, fp, F, C, zone)
        out = dict(answer="NO", why=why, blocked_at=b)
    out.update(common, ms=round((time.perf_counter() - t0) * 1000.0, 1))
    return out


# ------------------------------------------------------------------------------------------------ the worker
class PathQuery:
    def __init__(self, planner=check_route):
        self.planner = planner
        self._ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pathwork")
        self._lock = threading.Lock()
        self._done = queue.Queue()
        self._pending = 0

    def busy(self):
        with self._lock:
            return self._pending > 0

    def _base(self, job):
        return dict(type="path_query_result", req=job.get("req"), text=job.get("text"), status="DONE", surface=job.get("surface"), standoff=job.get("standoff"),
                    rule=job.get("rule"), stale=False)

    def submit(self, sim, job):
        """SIM THREAD.  Snapshot now (the world as the operator sees it), check later on the worker thread."""
        try:
            snap = snapshot(sim, job)
        except PlannerUnavailable as e:
            self._done.put(clean(dict(self._base(job), answer="UNKNOWN", why=str(e))))
            return
        except Exception as e:      # noqa: BLE001
            self._done.put(clean(dict(self._base(job), answer="UNKNOWN", why=f"snapshot error: {type(e).__name__}: {str(e)[:160]}")))
            return
        with self._lock:
            self._pending += 1
        self._ex.submit(self._run, job, snap)

    def _run(self, job, snap):
        base = self._base(job)
        base["snap_pose"] = list(snap["pose"])
        try:
            out = self.planner(snap)
        except PlannerUnavailable as e:
            out = dict(answer="UNKNOWN", why=str(e))
        except Exception as e:      # noqa: BLE001
            out = dict(answer="UNKNOWN", why=f"planner error: {type(e).__name__}: {str(e)[:160]}")
        base.update(out)
        with self._lock:
            self._pending -= 1
        self._done.put(clean(base))

    def take(self, pose_now=None):
        out = []
        while True:
            try:
                r = self._done.get_nowait()
            except queue.Empty:
                return out
            p = r.get("snap_pose")
            if pose_now is not None and p is not None:
                r["stale"] = bool(math.hypot(pose_now[0] - p[0], pose_now[1] - p[1]) > STALE_POS_M or abs(_wrap(pose_now[2] - p[2])) > STALE_YAW_RAD)
            out.append(r)

    def close(self):
        self._ex.shutdown(wait=False, cancel_futures=True)
