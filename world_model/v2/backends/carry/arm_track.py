"""nero/contents/arm_track.py -- MEASURE the arm path-tracking deviation of an executed approach (11-21, USER rule: a safety bound must cover the MEASURED error distribution).  SIMULATION ONLY, CPU.

ArmTrackMonitor is a CarryEpisode step hook.  At every `every`-th control step (EVERY = 5 steps = 25 ms, stated in each record) while the jpath legs of the grasp approach run it records
  deviation   (11-21 change) the margin reads the NEAREST-CONFIG value: per geom, the min over the planned samples of the leg within +- WINDOW_S of the time-matched one (every STRIDE_S) of the max hull-point
              displacement between FK(q actual) and FK(q planned sample); the same-instant value is kept as geom_dev_same_time (information).  The rows check the swept volume of the planned path.
  (same-time definition:) max over the arm's collision geoms (nero.clearance._robot_side: links, claw, fingers; the geoms the approach row checks) of the max displacement of the geom's HULL points between
              FK(q actual) and FK(q planned) (MODEL: mj_kinematics on a scratch MjData; base pose = the ACTUAL base pose at that step; q planned = ep._cmd(side, t), the planned joint path).  Hull points:
              mesh = scipy ConvexHull vertices of the mesh (the max of a convex function over a hull is at a hull vertex, so the max displacement is exact); primitives = the 8 corners of the local bounding
              box (capsule / sphere / cylinder: the box over-approximates, conservative).
  clearance   min over (arm geoms) x (world geoms: nero.clearance.classify) of nero.clearance._dist (convex-hull GJK, the rows' own distance), every CLEAR_EVERY-th step; the object's geoms are not "world" (the claws touch the tabs by design).
  contacts    every step: any contact with an arm geom and a non-robot geom -> (names, max normal force).
The leg of a step = the planned path (ep.paths[side] entry) containing t: first of two = "travel", the last = "final" (the pre-grasp leg is absent when the arms start at the pre-grasp pose).
"""
from __future__ import annotations

import numpy as np
import mujoco

WINDOW_S = 3.0          # ASSUMED (widened from 1.0: w102 per-geom maxima identical, edge hits 692 -> 532): the nearest planned configuration is searched within +- WINDOW_S of planned time around the time-matched sample; edge hits are counted (widen if any)
STRIDE_S = 0.025        # ASSUMED sampling: planned configurations every STRIDE_S (a coarser set only overestimates the nearest-config distance: conservative)
EVERY = 5               # steps between samples (ASSUMED sampling; DT = 5 ms -> 25 ms)
CLEAR_EVERY = 20        # steps between clearance samples (ASSUMED sampling; 100 ms); the distance = nero.clearance._dist (hull GJK, as the rows; mj_geomDistance is unreliable on mesh/box pairs here)
CLEAR_RANGE_M = 0.10    # = nero.clearance._DMAX (the cap of _dist)
DT = 0.005


def arm_geoms(m):
    """-> {side: [geom ids]} of the collision geoms of each arm (links, gripper, fingers)."""
    from world_model.v2.robots.nero_arm import clearance as CL
    out = {"left": [], "right": []}
    for g in range(m.ngeom):
        if m.geom_contype[g] or m.geom_conaffinity[g]:
            s = CL._robot_side(m, g)
            if s:
                out[s].append(g)
    return out


def hull_points(m, g):
    """local-frame points whose max displacement bounds the geom's: mesh -> convex hull vertices, primitive -> the 8 corners of the local bounding box."""
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        me = m.geom_dataid[g]
        v = np.array(m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me] + m.mesh_vertnum[me]], float)
        try:
            from scipy.spatial import ConvexHull
            v = v[ConvexHull(v).vertices]
        except Exception:                                            # degenerate / scipy absent: all vertices (still exact, slower)
            pass
        return v
    sz = np.array(m.geom_size[g], float)
    t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        h = sz[:3]
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        h = np.full(3, sz[0])
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        h = np.array([sz[0], sz[0], sz[1] + sz[0]])
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        h = np.array([sz[0], sz[0], sz[1]])
    else:
        h = np.maximum(sz, 1e-3)[:3] if np.any(sz) else np.full(3, 1e-3)
    return np.array([[sx * h[0], sy * h[1], sz_ * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz_ in (-1, 1)])


def deviation_per_geom(m, d, addr, q_plan, geoms, pts, scratch=None):
    """-> {geom id: max displacement [m] of the geom's hull points} between the pose d.qpos (actual) and the same pose with each arm's joints at q_plan[side] (everything else, incl. the base, as in d).
    `addr` = {side: qpos index array}; `pts` = {geom id: local hull points}."""
    d2 = scratch if scratch is not None else mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    mujoco.mj_kinematics(m, d2)
    X1 = {g: (d2.geom_xpos[g].copy(), d2.geom_xmat[g].reshape(3, 3).copy()) for s in geoms for g in geoms[s]}
    for s in geoms:
        d2.qpos[addr[s]] = np.asarray(q_plan[s], float)
    mujoco.mj_kinematics(m, d2)
    out = {}
    for s in geoms:
        for g in geoms[s]:
            x1, R1 = X1[g]
            x2, R2 = d2.geom_xpos[g], d2.geom_xmat[g].reshape(3, 3)
            p = pts[g]
            out[g] = float(np.linalg.norm((p @ R1.T + x1) - (p @ R2.T + x2), axis=1).max())
    return out


def nearest_config_per_geom(m, d, addr, cands, geoms, pts, scratch=None):
    """-> ({geom id: min over the candidate planned configurations of the max hull-point displacement [m]}, {geom id: argmin candidate index}).  cands = [{side: q}] (the planned samples of the window).  The
    rows check the swept volume of the PLANNED path, so a geom's error is its distance to the nearest planned configuration (Hausdorff-to-nearest-config), not to the same-instant one."""
    d2 = scratch if scratch is not None else mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    mujoco.mj_kinematics(m, d2)
    X1 = {g: (d2.geom_xpos[g].copy(), d2.geom_xmat[g].reshape(3, 3).copy()) for s in geoms for g in geoms[s]}
    best = {g: np.inf for g in X1}
    arg = {g: -1 for g in X1}
    for i, q in enumerate(cands):
        for s in geoms:
            d2.qpos[addr[s]] = np.asarray(q[s], float)
        mujoco.mj_kinematics(m, d2)
        for g, (x1, R1) in X1.items():
            x2, R2 = d2.geom_xpos[g], d2.geom_xmat[g].reshape(3, 3)
            p = pts[g]
            v = float(np.linalg.norm((p @ R1.T + x1) - (p @ R2.T + x2), axis=1).max())
            if v < best[g]:
                best[g], arg[g] = v, i
    return best, arg


def deviation(m, d, addr, q_plan, geoms, pts, scratch=None):
    """-> {side: (max displacement [m], geom id)}: the per-side maximum of deviation_per_geom."""
    pg = deviation_per_geom(m, d, addr, q_plan, geoms, pts, scratch)
    out = {}
    for s in geoms:
        best, bg = 0.0, None
        for g in geoms[s]:
            if pg[g] > best:
                best, bg = pg[g], g
        out[s] = (best, bg)
    return out


def world_geoms(m, obj_body):
    from world_model.v2.robots.nero_arm import clearance as CL
    robot, world, obj = CL.classify(m, obj_body)
    return list(world)


class ArmTrackMonitor:
    """step hook; attach with ep.step_hooks.append(mon), read mon.result() after the legs ran."""

    def __init__(self, ep, n_legs=2, every=EVERY, clear_every=CLEAR_EVERY, with_clearance=True):
        """n_legs = the number of jpath phases that will run (2: travel -> pre-grasp -> hold; 1: the final leg only).  Create BEFORE ep.run_phases (the planned paths of the legs are appended while they run)."""
        self.ep, self.every, self.clear_every, self.with_clearance = ep, int(every), int(clear_every), with_clearance
        self.n_legs, self.len0 = int(n_legs), len(ep.paths["right"])
        m = ep.m
        self.geoms = arm_geoms(m)
        self.pts = {g: hull_points(m, g) for s in self.geoms for g in self.geoms[s]}
        self.scratch = mujoco.MjData(m)
        self.world = world_geoms(m, m.body(ep.obj).name) if with_clearance else []     # tables / counters / shelves / bookcase geoms (nero.clearance.classify; the floor plane is not in it)
        self.arm_set = {g for s in self.geoms for g in self.geoms[s]}
        self.n = 0
        self.t0 = float(ep.d.time)
        self.dev = {}                       # (leg, side) -> max m
        self.dev_geom = {}
        self.geom_dev = {}                  # (leg, side, geom name) -> max m, NEAREST planned configuration (what the margin reads)
        self.geom_dev_same_time = {}        # same, vs the same-instant planned configuration (information only)
        self.dev_same_time = {}
        self.win_edge, self.win_total = 0, 0
        self.q_err = {}                     # (leg, side) -> max |q - q_plan|_inf
        self.min_clear, self.min_pair = np.inf, None
        self.contacts = {}                  # (name1, name2) -> max normal force
        self.n_samples = 0

    def _leg(self, t):
        """leg name of the planned path of this approach containing t (ep.paths[side] entries (t0, t1, waypoints) appended after the monitor was created)."""
        pp = self.ep.paths["right"][self.len0:]
        ix = None
        for i, (t0, t1, _) in enumerate(pp):
            if t0 - 1e-9 <= t <= t1 + 1e-9:
                ix = i
        if ix is None or ix >= self.n_legs:
            return None
        names = ("travel", "final") if self.n_legs == 2 else ("final",)
        return names[ix]

    def _window(self, t, leg):
        """-> (candidate planned configurations [{side: q}] within +- WINDOW_S of t on this leg every STRIDE_S, lo_clipped, hi_clipped): clipped = the window ends at the leg's own first / last sample."""
        ep = self.ep
        names = ("travel", "final") if self.n_legs == 2 else ("final",)
        ix = names.index(leg)
        wp = {s: ep.paths[s][self.len0:][ix] for s in ("left", "right")}
        t0, t1, W = wp["right"]
        n = len(W)
        dt = (t1 - t0) / max(n - 1, 1)
        c = int(round((t - t0) / dt))
        h, st = int(round(WINDOW_S / dt)), max(1, int(round(STRIDE_S / dt)))
        a, b = c - h, c + h
        lo, hi = max(a, 0), min(b, n - 1)
        idx = list(range(lo, hi + 1, st))
        if idx[-1] != hi:
            idx.append(hi)
        return [{s: wp[s][2][min(i, len(wp[s][2]) - 1)] for s in wp} for i in idx], a < 0, b > n - 1

    def __call__(self, ep):
        m, d = ep.m, ep.d
        self.n += 1
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            a1, a2 = g1 in self.arm_set, g2 in self.arm_set
            if a1 != a2:
                other = g2 if a1 else g1
                if self._is_robot(m, other):
                    continue
                f = np.zeros(6)
                mujoco.mj_contactForce(m, d, i, f)
                k = (m.geom(g1).name or str(g1), m.geom(g2).name or str(g2))
                self.contacts[k] = max(self.contacts.get(k, 0.0), float(f[0]))
        if self.n % self.every:
            return
        t = ep.k * DT
        leg = self._leg(t)
        if leg is None:
            return
        self.n_samples += 1
        qp = {s: ep._cmd(s, t) for s in ("left", "right")}
        pgt = deviation_per_geom(m, d, ep.addr, qp, self.geoms, self.pts, self.scratch)           # same instant (information)
        cands, lo, hi_clip = self._window(t, leg)
        pg, arg = nearest_config_per_geom(m, d, ep.addr, cands, self.geoms, self.pts, self.scratch)
        dv = {}
        for s in self.geoms:
            best, bg, bt = 0.0, None, 0.0
            for g in self.geoms[s]:
                nm = m.geom(g).name or str(g)
                k = (leg, s, nm)
                if pg[g] > self.geom_dev.get(k, -1.0):
                    self.geom_dev[k] = pg[g]
                if pgt[g] > self.geom_dev_same_time.get(k, -1.0):
                    self.geom_dev_same_time[k] = pgt[g]
                self.win_total += 1
                if (arg[g] == 0 and not lo) or (arg[g] == len(cands) - 1 and not hi_clip):
                    self.win_edge += 1
                if pg[g] > best:
                    best, bg = pg[g], g
                bt = max(bt, pgt[g])
            dv[s] = (best, bg)
            self.dev_same_time[(leg, s)] = max(self.dev_same_time.get((leg, s), 0.0), bt)
        for s, (v, g) in dv.items():
            if v > self.dev.get((leg, s), -1.0):
                self.dev[(leg, s)], self.dev_geom[(leg, s)] = v, m.geom(g).name if g is not None else None
            e = float(np.max(np.abs(d.qpos[ep.addr[s]] - np.asarray(qp[s]))))
            self.q_err[(leg, s)] = max(self.q_err.get((leg, s), 0.0), e)
        if self.with_clearance and self.world and self.n_samples % max(1, self.clear_every // self.every) == 0:
            from world_model.v2.robots.nero_arm import clearance as CL
            for g in self.arm_set:
                for w in self.world:
                    dd = CL._dist(m, d, g, w)
                    if dd < self.min_clear:
                        self.min_clear, self.min_pair = float(dd), (m.geom(g).name or str(g), m.geom(w).name or str(w), leg)

    @staticmethod
    def _is_robot(m, g):
        from world_model.v2.robots.nero_arm import clearance as CL
        return bool(CL._robot_side(m, g)) or "tab" in (m.geom(g).name or "")

    def result(self):
        legs = sorted({k[0] for k in self.dev})
        by_leg = {l: max(v for (ll, s), v in self.dev.items() if ll == l) for l in legs}
        by_side = {s: max((v for (l, ss), v in self.dev.items() if ss == s), default=None) for s in ("left", "right")}
        gd, gt = {}, {}
        for (l, s, n), v in self.geom_dev.items():
            gd.setdefault(l, {}).setdefault(s, {})[n] = v
        for (l, s, n), v in self.geom_dev_same_time.items():
            gt.setdefault(l, {}).setdefault(s, {})[n] = v
        return dict(geom_dev=gd, geom_dev_same_time=gt, dev_same_time_max_m=max(self.dev_same_time.values(), default=None),
                    window=dict(window_s=WINDOW_S, stride_s=STRIDE_S, edge_hits=self.win_edge, n_geom_samples=self.win_total, tag="ASSUMED window and stride; edge_hits = argmin at a window end that is not the leg's own end"), arm_dev_max_m=max(self.dev.values(), default=None), by_leg=by_leg, by_side=by_side, by_leg_side={f"{l}/{s}": v for (l, s), v in self.dev.items()},
                    worst_geom={f"{l}/{s}": g for (l, s), g in self.dev_geom.items()}, q_err_inf_rad={f"{l}/{s}": v for (l, s), v in self.q_err.items()},
                    min_clear_exec_m=(None if not np.isfinite(self.min_clear) else self.min_clear), min_clear_pair=self.min_pair,
                    contacts=[dict(pair=list(k), max_fn_N=v) for k, v in sorted(self.contacts.items())], n_samples=self.n_samples, every_steps=self.every, dt_s=DT,
                    clear_every_steps=self.clear_every, clear_range_m=CLEAR_RANGE_M, n_world_geoms=len(self.world), n_arm_geoms=len(self.arm_set))


def aggregate(results, settle=None):
    """-> arm_track card dict from per-grasp `result()` dicts (one per executed grasp; entries without a deviation are ignored).  max / p50 / p95 over the per-grasp maxima (max over n, never a bound)."""
    from world_model.v2.core.stats import stats
    rs = [r for r in results if r and r.get("arm_dev_max_m") is not None]

    def st(v):
        x = stats(v)
        return dict(max_m=x["max"], p50=x["p50"], p95=x["p95"], n=x["n"], n_total=x["n_total"], n_nonfinite=x["n_nonfinite"], statistic="max over n")
    legs = sorted({l for r in rs for l in r["by_leg"]})
    sides = ("left", "right")
    ad = st([r["arm_dev_max_m"] for r in rs])
    ad["by_leg"] = {l: st([r["by_leg"][l] for r in rs if l in r["by_leg"]]) for l in legs}
    ad["by_side"] = {s: st([r["by_side"][s] for r in rs if r["by_side"].get(s) is not None]) for s in sides}
    pg = {}                                                          # per_geom[leg][full geom name] = dict(max_m, p95_m, n): max / p95 over the jobs' per-geom maxima
    for r in rs:
        for l, bs in (r.get("geom_dev") or {}).items():
            for s, gs in bs.items():
                for n, v in gs.items():
                    pg.setdefault(l, {}).setdefault(n, []).append(v)
    pgt = {}
    for r in rs:
        for l, bs in (r.get("geom_dev_same_time") or {}).items():
            for s_, gs in bs.items():
                for n, v in gs.items():
                    pgt.setdefault(l, {}).setdefault(n, []).append(v)
    ad["per_geom_same_time"] = {l: {n: dict(max_m=float(max(v)), n=len(v)) for n, v in sorted(g.items())} for l, g in pgt.items()}      # information only (the margin reads per_geom)
    ad["window"] = dict(window_s=WINDOW_S, stride_s=STRIDE_S, edge_hits=sum((r.get("window") or {}).get("edge_hits", 0) for r in rs), n_geom_samples=sum((r.get("window") or {}).get("n_geom_samples", 0) for r in rs))
    ad["per_geom"] = {l: {n: dict(max_m=float(max(v)), p95_m=float(np.percentile(v, 95)), n=len(v), statistic="max over n") for n, v in sorted(g.items())} for l, g in pg.items()}
    return dict(schema="arm_track/1", tag="MEASURED world_model/v2/nero/results/arm_track_2026-11-21", arm_dev=ad,
                min_clear_exec_m=stats([r["min_clear_exec_m"] for r in rs]), n_with_contact=sum(1 for r in rs if r.get("contacts")), settle=settle,
                what_it_leaves_out="simulation truth of the compiled scene (no sensor noise, no hardware); worlds and cells = the admitted held-out set of the run; margin = max over n executed grasps (n above), not a proof",
                model="MODEL: max displacement of the arm collision geoms' hull points between FK(q actual) and FK(q planned) at the actual base pose, every 5th control step of the approach jpath legs")
