"""runs/house/pick/hpp_video.py -- record the hpp_smoke pick (mock perception, whole-body HPP transit, teleop shield in the loop) with a HUD.  SIMULATION ONLY, offline.

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<gpu> python -m world_model.v2.runs.house.pick.hpp_video --scene h5 --standoff worktop --object pp_bottle --scan-lift none --out-dir DIR --name h5_bottle

Left pane = FPV (the head camera the pick perceives with; the proposal boxes are drawn only during the scan / plan phase, where they are valid), right pane = third-person chase camera on the
object.  Bottom = HUD: phase chips PLAN -> TRANSIT -> APPROACH -> CLOSE -> LIFT -> HOLD, sim time, lift, base moved, object lift, shield-altered ticks.
The planning wait (HPP runs in a subprocess while the sim idles) is recorded at a lower frame rate and labelled; every other phase is every 3rd tick.
Writes DIR/<name>.mp4, DIR/<name>_hold.png (HUD at HOLD) and DIR/<name>_row.json (the hpp_smoke row + the recording's own numbers).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import mujoco
import numpy as np

from world_model.v2.backends.house.teleop import sim as S
from world_model.v2.planners.house.pick import propose as PR
from world_model.v2.runs.house.pick import hpp_smoke as HS

CHIPS = ("PLAN", "TRANSIT", "APPROACH", "CLOSE", "LIFT", "HOLD")
CHIP_OF = {"SQUEEZE": "CLOSE"}
PW, PH = 720, 405
HUD_H = 155
EVERY = 3                 # sim ticks per recorded frame
VIEW = {"h5": (1.6, -90.0, -45.0), "office": (1.2, -140.0, -30.0)}      # third-person (distance, azimuth rel. to the robot yaw, elevation): chosen by eye per scene so no wall / counter blocks the view
EVERY_PLAN = 12           # while the planner runs (the sim idles): sparser, labelled


class Chase3:
    """third-person camera: looks at `target` (world xy + z) from behind-left of the robot; own Renderer on the shared model (same as pick/smoke.Chase)."""

    def __init__(self, sim, W, H, view):
        self.view = view
        self.m = sim.m
        self.m.vis.global_.offwidth = max(W, int(self.m.vis.global_.offwidth))
        self.m.vis.global_.offheight = max(H, int(self.m.vis.global_.offheight))
        self.r = mujoco.Renderer(self.m, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    def render(self, sim, target_world):
        yaw = float(sim.pose()[2])
        self.cam.lookat[:] = np.asarray(target_world, float) + np.array([0.0, 0.0, 0.05])
        self.cam.distance, az, self.cam.elevation = self.view
        self.cam.azimuth = math.degrees(yaw) + az
        self.r.update_scene(sim.d, camera=self.cam)
        return self.r.render().copy()

    def close(self):
        self.r.close()


def _closest_on_simplex(P):
    """closest point to the origin on the convex hull of the rows of P (<= 4 points) -> (point, the subset of rows that supports it)."""
    n = len(P)
    best = None
    for mask in range(1, 1 << n):
        idx = [i for i in range(n) if mask >> i & 1]
        Q = P[idx]
        k = len(idx)
        A = np.zeros((k + 1, k + 1))
        A[:k, :k] = Q @ Q.T
        A[:k, k] = 1.0
        A[k, :k] = 1.0
        rhs = np.zeros(k + 1)
        rhs[k] = 1.0
        try:
            lam = np.linalg.solve(A, rhs)[:k]
        except np.linalg.LinAlgError:
            continue
        if (lam < -1e-12).any():
            continue
        pt = lam @ Q
        nrm = float(pt @ pt)
        if best is None or nrm < best[0] - 1e-18:
            best = (nrm, pt, idx)
    return best[1], P[best[2]]


def gjk_distance(supA, supB, tol=1e-10, iters=64):
    """Euclidean distance between two convex sets given by support functions (0.0 if they intersect or touch).  GJK on the Minkowski difference A - B."""
    S = lambda dvec: supA(dvec) - supB(-dvec)
    simplex = np.array([S(np.array([1.0, 0.0, 0.0]))])
    w = simplex[0]
    for _ in range(iters):
        nw = float(w @ w)
        if nw < tol * tol:
            return 0.0
        pnew = S(-w)
        if nw - float(w @ pnew) <= tol * max(nw, 1e-12) + 1e-14:
            return float(np.sqrt(nw))
        simplex = np.vstack([simplex, pnew])
        w, simplex = _closest_on_simplex(simplex)
    return float(np.linalg.norm(w))


class Clearance:
    """SIM-TRUTH distance from the robot (yor_root subtree, collision geoms) to (a) the target object and (b) the house geoms near the start base (furniture, walls; the floor plane is
    excluded: the wheels stand on it), computed on the live physics state (geom_xpos / geom_xmat) as the EXACT Euclidean distance between the convex shapes (GJK on the Minkowski difference;
    meshes = their vertices, boxes, cylinders, capsules, spheres analytic); 0.0 = touching or overlapping (GJK does not give a penetration depth, so overlap is reported as 0, not negative).
    mj_geomDistance was tried first and rejected (it returns an exact 0.0 for box-mesh pairs that are 83 mm apart, or the distmax cap); the engine contact list was rejected too (it omits
    positive-distance mesh pairs).  GJK is checked against a brute-force vertex distance in tests/sim/test_hpp_video_clearance.py.  Sampled every CLR_EVERY ticks from the first tick of the skill,
    per skill phase.  The grasp is a rigid weld, so contact of the FINGER geoms with the target in CLOSE / LIFT / HOLD is the grasp itself and is reported apart.  Not the planner's record."""
    CLR_EVERY = 2
    DMAX = 0.10                                                           # [m] pairs farther than this (bounding spheres) are not evaluated

    def __init__(self, sim, obj):
        from world_model.v2.executor.house.pick.skill import _arm_geom_mask
        m = sim.m
        self.m = m
        col = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        rob = _arm_geom_mask(sim)
        self.rob = [int(g) for g in np.nonzero(rob & col)[0]]
        bid = m.body(obj).id
        self.tgt = [int(g) for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bid and col[g]]
        hh = np.asarray(sim.house_geom, bool)
        b0 = np.asarray(sim.ctrl_pose(), float)[:2]
        mujoco.mj_forward(m, sim.d)
        fur = []
        for g in np.nonzero(hh & col & ~rob)[0]:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            if np.hypot(*(sim.d.geom_xpos[g][:2] - b0)) < 3.0 + float(m.geom_rbound[g]):
                fur.append(int(g))
        self.fur = fur
        self.verts = {}
        self.gn = lambda g: (m.geom(g).name or f"g{g}") + "@" + (m.body(int(m.geom_bodyid[g])).name or "")
        self.is_finger = lambda g: "finger" in (m.geom(g).name or "")
        self.best = {}
        self.n = 0
        self.n_samples = 0
        self.n_pairs = 0
        self.unsupported = set()

    def support(self, d, g):
        """support function of geom g in world frame; None if the type is not handled."""
        m = self.m
        t = int(m.geom_type[g])
        R = d.geom_xmat[g].reshape(3, 3)
        c = d.geom_xpos[g]
        sz = m.geom_size[g]
        if t == mujoco.mjtGeom.mjGEOM_MESH:
            if g not in self.verts:
                mid = int(m.geom_dataid[g])
                self.verts[g] = np.array(m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]], float)
            W = (R @ self.verts[g].T).T + c
            return lambda dv: W[int(np.argmax(W @ dv))]
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            return lambda dv: c + R @ (np.sign(R.T @ dv + 1e-300) * sz)
        if t == mujoco.mjtGeom.mjGEOM_SPHERE:
            return lambda dv: c + sz[0] * dv / max(np.linalg.norm(dv), 1e-300)
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            def f(dv):
                l = R.T @ dv
                p = np.array([0.0, 0.0, np.sign(l[2] + 1e-300) * sz[1]])
                return c + R @ p + sz[0] * dv / max(np.linalg.norm(dv), 1e-300)
            return f
        if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            def f(dv):
                l = R.T @ dv
                rad = np.hypot(l[0], l[1])
                xy = sz[0] * l[:2] / rad if rad > 1e-300 else np.zeros(2)
                return c + R @ np.array([xy[0], xy[1], np.sign(l[2] + 1e-300) * sz[1]])
            return f
        return None

    def _upd(self, key, v, a, b, t):
        if key not in self.best or v < self.best[key][0]:
            self.best[key] = (float(v), self.gn(a), self.gn(b), round(float(t), 2))

    def sample(self, sim, ph):
        self.n += 1
        if self.n % self.CLR_EVERY:
            return
        self.n_samples += 1
        d, m = sim.d, self.m
        xp, rb = d.geom_xpos, m.geom_rbound
        others = [(g, "target") for g in self.tgt] + [(g, "furniture") for g in self.fur]
        og = np.array([g for g, _ in others])
        sup_r = {}
        for a in self.rob:
            near = np.nonzero(np.linalg.norm(xp[og] - xp[a], axis=1) <= rb[og] + rb[a] + self.DMAX)[0]
            for k in near:
                b, what = others[int(k)]
                if a not in sup_r:
                    sup_r[a] = self.support(d, a)
                sa, sb = sup_r[a], self.support(d, b)
                if sa is None or sb is None:
                    self.unsupported.add((int(m.geom_type[a]), int(m.geom_type[b])))
                    continue
                v = gjk_distance(sa, sb)
                self.n_pairs += 1
                if what == "target":
                    cls = "finger" if self.is_finger(a) else "body"
                    self._upd(("target", cls, ph), v, a, b, sim.t)
                    self._upd(("target", cls, "all"), v, a, b, sim.t)
                else:
                    self._upd(("furniture", "all", ph), v, a, b, sim.t)
                    self._upd(("furniture", "all", "all"), v, a, b, sim.t)

    def report(self):
        out = {}
        for (what, cls, ph), (v, a, b, t) in sorted(self.best.items()):
            out[f"{what}|{cls}|{ph}"] = dict(min_dist_mm=round(v * 1e3, 2), robot_geom=a, other_geom=b, sim_t=t)
        return dict(samples=self.n_samples, every_n_ticks=self.CLR_EVERY, bounding_sphere_prefilter_mm=self.DMAX * 1e3, pairs_evaluated=self.n_pairs, unsupported_geom_type_pairs=sorted(map(list, self.unsupported)),
                    n_robot_geoms=len(self.rob), n_target_geoms=len(self.tgt), n_furniture_geoms=len(self.fur),
                    note="sim-truth exact convex distance (GJK), 0.0 = touching or overlapping; a key that is absent = no pair within the prefilter radius in that phase", min=out)


class Recorder:
    def __init__(self, sim, obj, path, png_path, view):
        import imageio.v2 as iio
        from PIL import ImageFont
        self.sim, self.obj, self.png_path = sim, obj, png_path
        self.ego = PR.EgoCam(sim, PW, PH)
        self.chase = Chase3(sim, PW, PH, view)
        self.bid = sim.m.body(obj).id
        self.z0 = None
        self.n = 0
        self.t_req = None
        self.frames = 0
        self.last_t = None
        self.dt = None
        self.props = None
        self.png_done = False
        self.hold_seen_t = None
        self.fps = 16.0
        self.w = iio.get_writer(path, fps=self.fps, codec="libx264", quality=8, macro_block_size=None)
        self.f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        self.fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
        self.clr = Clearance(sim, obj)
        self.plan_info = None                                              # the session's plan record (planners/house/pick/nero_plan.py info), copied when it appears

    def phase(self, ps):
        sk = ps._skill
        if sk is None:
            return "PLAN"
        return CHIP_OF.get(sk.state, sk.state)

    def cb(self, sim, ps, st, info):
        if self.dt is None and self.last_t is not None and sim.t > self.last_t:
            self.dt = sim.t - self.last_t
            self.fps = 1.0 / (self.dt * EVERY)
        self.last_t = sim.t
        if ps._plan_info is not None and self.plan_info is None:
            self.plan_info = ps._plan_info
        ph = self.phase(ps)
        if ps._skill is not None:
            self.clr.sample(sim, ps._skill.state)
        planning = ps._skill is None and ps._status in ("planning", "ready")
        self.n += 1
        if self.n % (EVERY_PLAN if planning else EVERY):
            return
        if ps._skill is not None and ps._skill.hold_t0 is not None and ps._skill.state == "HOLD" and self.hold_seen_t is None:
            self.hold_seen_t = sim.t
        self.frame(sim, ps, st, ph, planning)

    def frame(self, sim, ps, st, ph, planning):
        from PIL import Image, ImageDraw
        if self.z0 is None:
            self.z0 = float(sim.d.xpos[self.bid][2])
        if self.t_req is None and ps._skill is not None:
            self.t_req = ps._skill.t0
        snap = self.ego.snapshot(sim)
        fr = self.ego.render(snap, noise=False)
        rgb = np.ascontiguousarray(fr["rgb"][:, :, :3])
        if ph == "PLAN":
            try:
                pr = ps.proposals()
            except Exception:
                pr = []
            if pr:
                self.props = pr
        if ph == "PLAN" and self.props:
            sel = getattr(ps, "_sel", None)
            rgb = PR.draw_boxes(rgb, [dict(id=p["id"], box2d=p["box2d"], label=p["label"], mode=p["mode"], arm=p["arm"]) for p in self.props if p.get("box2d") is not None], selected=sel)
        third = self.chase.render(sim, sim.d.xpos[self.bid])
        top = np.concatenate([rgb, third], axis=1)
        im = Image.fromarray(top)
        d = ImageDraw.Draw(im, "RGBA")
        for x, txt in ((0, "FPV  head camera (+ proposal boxes during scan)"), (PW, "third-person")):
            d.rectangle([x, 0, x + PW, 24], fill=(0, 0, 0, 150))
            d.text((x + 8, 3), txt, font=self.fs, fill=(255, 255, 255))
        canvas = Image.new("RGB", (2 * PW, PH + HUD_H), (22, 24, 30))
        canvas.paste(im, (0, 0))
        d = ImageDraw.Draw(canvas, "RGBA")
        y0 = PH
        order = list(CHIPS)
        cur = order.index(ph) if ph in order else None
        x = 12
        for i, c in enumerate(order):
            w = 150
            col = (240, 190, 40) if i == cur else ((50, 120, 70) if (cur is not None and i < cur) else (60, 64, 74))
            d.rounded_rectangle([x, y0 + 12, x + w, y0 + 48], radius=8, fill=col)
            d.text((x + 12, y0 + 19), c, font=self.f, fill=(20, 20, 20) if i == cur else (235, 235, 235))
            x += w + 10
        sk = ps._skill
        lift = float(sim.lift_actual())
        base = np.asarray(sim.ctrl_pose(), float)
        zlift = 100.0 * (float(sim.d.xpos[self.bid][2]) - self.z0)
        t_el = (sim.t - self.t_req) if self.t_req is not None else 0.0
        hold_el = (sim.t - sk.hold_t0) if (sk is not None and sk.hold_t0 is not None and sk.state == "HOLD") else None
        base_m = 0.0 if st["base0"] is None else float(np.hypot(*(base[:2] - st["base0"][:2])))
        lines = [
            f"sim t {sim.t:7.2f} s     since request {t_el:6.2f} s     phase {ph}" + ("   (planning: HPP subprocess, frames sparse)" if planning else "") + (f"   hold {hold_el:.2f} s" if hold_el is not None else ""),
            f"lift {lift:5.3f} m     base moved {base_m:5.2f} m     object lift {zlift:5.1f} cm     shield-altered ticks {st['n_interv']} of {st['n_tick']} (transit)     status {ps._status}",
        ]
        for k, ln in enumerate(lines):
            d.text((12, y0 + 62 + 30 * k), ln, font=self.fs, fill=(235, 235, 235))
        d.text((12, y0 + HUD_H - 22), "SIMULATION  |  mock perception, no VLM, no hardware  |  NERO arms, NYU gripper (rigid weld)", font=self.fs, fill=(150, 160, 175))
        arr = np.asarray(canvas)
        self.w.append_data(arr)
        self.frames += 1
        if hold_el is not None and hold_el >= 1.5 and not self.png_done:
            canvas.save(self.png_path)
            self.png_done = True
        self._last = canvas

    def close(self):
        if not self.png_done and getattr(self, "_last", None) is not None:
            pass                                                           # no HOLD reached: no screenshot (not faked)
        self.w.close()
        self.ego.close()
        self.chase.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="h5")
    ap.add_argument("--standoff", default="worktop")
    ap.add_argument("--object", default="pp_bottle")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-s", type=float, default=900.0)
    ap.add_argument("--scan-lift", default="none")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    from world_model.v2.core.config import override
    box = {}

    def cb(sim, ps, st, info):
        if "rec" not in box:
            box["rec"] = Recorder(sim, a.object, os.path.join(a.out_dir, a.name + ".mp4"), os.path.join(a.out_dir, a.name + "_hold.png"), VIEW[a.scene])
        box["rec"].cb(sim, ps, st, info)

    t0 = time.time()
    with override(arms="nero"):
        row = HS.run(a.scene, a.standoff, a.object, a.seed, a.max_s, True, scan_lift=None if a.scan_lift == "none" else float(a.scan_lift), frame_cb=cb)
    rec = box.get("rec")
    if rec is not None:
        rec.close()
        row["recording"] = dict(frames=rec.frames, fps=round(rec.fps, 2), sim_dt=rec.dt, every_n_ticks=EVERY, every_n_ticks_planning=EVERY_PLAN, hold_screenshot=rec.png_done, wall_s=round(time.time() - t0, 1))
    row["scan_lift"] = a.scan_lift
    if rec is not None:
        row["sim_truth_clearance"] = rec.clr.report()
    pi = rec.plan_info if rec is not None else None
    if pi:
        row["plan_record"] = pi                                            # the session's own plan info (arms, plan_ms, ik label / planner clearance); planner-side, NOT sim truth: see sim_truth_clearance
    with open(os.path.join(a.out_dir, a.name + "_row.json"), "w") as f:
        json.dump(row, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in row.items() if k not in ("shield_trace", "timeline", "end_contacts")}, default=str), flush=True)
    return row


if __name__ == "__main__":
    main()
