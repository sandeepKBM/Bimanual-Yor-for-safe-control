"""obj_tracker.py -- FoundationPose live object tracking after a pick scan (teleop).  SIMULATION ONLY; no network, no hardware.

What it does (the pure part; no MuJoCo, no threads -- the threaded feed is executor/house/pick/track_feed.py):
  onboard(pack)   the scan's RGB-D views (the head-camera frames the scan itself rendered) -> one model-free FoundationPose object model per proposed object.
                  Masks are NON-PRIVILEGED: masks.floor_gate_mask (depth + the support plane z the scan estimated + the proposal's xy seed).  A rendered segmentation
                  (pack["eval_inst"], if the caller has one) is used ONLY to score the masks (IoU in the onboarding info); it never makes a mask.
  process(frame)  one head-camera RGB-D frame + the camera pose in the world -> the world pose of every onboarded object, with a per-object score.

Frames.  Object frame of an object = the world frame translated to the object's scan centroid c0 (no rotation).  cam_in_obj = inv(T_w_obj) @ cam_in_world, so the FoundationPose
mesh frame is that object frame, and the pose of the mesh frame in the world now is  T_world = cam_in_world_now @ ob_in_cam.
DISPLACEMENT, not the raw mesh pose, is what the box follows: the model is built from the scan's views (a shell of the visible surface, fatter than the object at the back), so
the pose it settles at differs from c0 by a constant, view-dependent offset (13 mm in z at the first frame, MEASURED).  The first accepted frame (the model seeded on the scan pose,
object at rest) is the reference pose; disp = translation - reference translation, c_world = c0 + disp, dyaw = yaw of (R R_ref^T).  Nothing here reads simulator truth;
`truth` fields of a frame are carried through to the result for the evaluator.

Tracking.  After onboarding the first frame is seeded from the SCAN POSE (init_from_prior, 5 refiner iterations; no global search), later frames use track() (2 iterations) from the
previous pose, both with the learned score.  score < SCORE_MIN counts as a lost frame: the next frame re-seeds from the last accepted world pose; after REREG_AFTER lost frames in a row
a mask-driven register() around the last accepted xy is tried.  An object with no accepted pose is reported ok=False (the caller falls back to its odometry growth).

Numbers (all tagged):
  SCORE_MIN, FIT_MIN, FIT_TOL_M, MOVED_M, MOVED_N, LOST_N, REREG_AFTER   USER 2026-12-10 ("Approved those stuff"), each tagged where it is set.
  TRACK_ERR_XY_BINS  MEASURED <TRACKER_CARD>  tracker error vs sim truth over n frames per camera displacement from the scan view (the p95 is the box growth; ASSUMED choice of the statistic).
"""
from __future__ import annotations

import math
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from world_model.v2.core.results import OBJTRACK_CARD as TRACKER_CARD
from world_model.v2.perception.house.foundation import masks as M

FLIP = np.diag([1.0, -1.0, -1.0])                      # MuJoCo camera <-> OpenCV camera: R_cv = R_mj @ FLIP

SCORE_MIN = 0.0                                        # USER 2026-12-10 ("Approved those stuff"): FoundationPose scorer value (a logit, ~95-150 here) below which a frame is not accepted.  0 = off: the scorer
                                                       # gave 117-125 on good frames and 127-149 on a lost track (card run3), it does not separate them; FIT_MIN does
TRACK_ERR_XY_BINS = ((0.02, 2.0, 0.0048), (0.05, 5.0, 0.0070), (float("inf"), float("inf"), 0.0105))   # MEASURED <TRACKER_CARD> run7_obb, n = 1014 / 398 / 263 accepted frames (2 props, bottle + cube, h5 worktop):
                                                       # (camera displacement from the reference view [m], rotation [deg], p95 xy error vs sim truth [m]), first bin that holds.  p50 2.35 / 4.01 / 2.96 mm,
                                                       # max 7.9 / 13.0 / 16.8 mm.  The model (a box of the scan's own box) fits best from the reference view and drifts as the head moves away.  Camera pose = sim truth
                                                       # (no base-pose estimate error in these numbers); depth = ZED noise model; masks non-privileged.  The p95 as the growth is an ASSUMED choice of statistic
TRACK_ERR_Z_M = 0.001                                  # MODEL: a prop at rest on the scan's support plane keeps its height (TrackCfg.on_support), so z carries only the lift-encoder floor (box_error.LIFT_ENC_RES_M)
MOVED_M = 0.015                                        # USER 2026-12-10 ("Approved those stuff"): tracked centroid displacement from the scan pose, xy [m] (3 x CLEARANCE_MIN, ~4 x the at-rest p95), above which the object moved
MOVED_N = 3                                            # USER 2026-12-10 ("Approved those stuff"): consecutive at-rest results above MOVED_M before the object counts as moved
BEHIND_MIN = 0.5                                       # USER 2026-12-10 ("Approved those stuff"): fraction of the visible box surface at the LAST accepted pose that must show something behind it (observed depth > model depth + FIT_TOL_M) for a lost track to
                                                       # count as "the object is gone from there"; observed depth in front (a hand, an arm) is an occlusion and does not
JUMP_MAX_M = 0.06                                      # USER 2026-12-10 ("Approved those stuff"): a pose more than this [m, xy] from the last accepted one is not accepted (a register() / re-seed that lands elsewhere; card run5: a register
                                                       # jumped 73 mm with fit 0.54).  Above the 30 mm nudge the card moves the bottle by, below the 73 mm of that jump
LOST_N = 3                                             # USER 2026-12-10 ("Approved those stuff"): consecutive lost frames at rest, after a live track, before the scan is stale ("it may have moved")
FIT_TOL_M = 0.015                                      # USER 2026-12-10 ("Approved those stuff"): a box-surface sample counts as an inlier when the observed depth is within this of the model depth
FIT_MIN = 0.4                                          # USER 2026-12-10 ("Approved those stuff"): minimum inlier fraction of the visible box surface for an accepted frame (obb model).  Card run3: accepted-pose frames 0.70-1.0 (nudge phase 0.70-0.83), a lost track 0.0-0.03
REREG_AFTER = 3                                        # USER 2026-12-10 ("Approved those stuff"): lost frames in a row before a mask-driven register()
H_MIN_M = 0.012                                        # USER 2026-12-10 ("Approved those stuff"): onboarding mask ignores pixels below this height above the support plane (depth noise 5 mm at 0.6 m)
MASK_PAD_M = 0.03                                      # USER 2026-12-10 ("Approved those stuff"): mask seed radius = half footprint diagonal + this


@dataclass(frozen=True)
class TrackCfg:
    score_min: float = SCORE_MIN
    track_iters: int = 2
    seed_iters: int = 5
    nof_steps: int | None = None                       # None = the server's default (BundleSDF config n_step)
    min_mask_px: int = 150
    rereg_after: int = REREG_AFTER
    h_min_m: float = H_MIN_M
    mask_pad_m: float = MASK_PAD_M
    fit_min: float = FIT_MIN
    fit_tol_m: float = FIT_TOL_M
    jump_max_m: float = JUMP_MAX_M
    on_support: bool = True                            # MODEL: a prop at rest on the scan's support plane keeps its height; the tracked z is not used (a tall box slides along its vertical axis when
                                                       # the head moves: bottle z error p95 31 mm in the first obb card).  False = the raw tracked z.
    model: str = "obb"                                 # "nof": model-free neural object field from the scan views (shell of the visible surface; ~90 s per object on a 2080 Ti)
                                                       # "obb": a closed box of the scan's own oriented box (extent, yaw, centroid) coloured with the masked pixels' median colour (instant)


def track_err_xy(cam_dpos, cam_drot_deg):
    """p95 xy error [m] of a tracked pose for a camera `cam_dpos` m / `cam_drot_deg` deg away from the view of the reference frame (the first accepted one; None -> the largest bin)."""
    if cam_dpos is None or cam_drot_deg is None:
        return TRACK_ERR_XY_BINS[-1][2]
    for dp, dr, e in TRACK_ERR_XY_BINS:
        if cam_dpos <= dp and cam_drot_deg <= dr:
            return e
    return TRACK_ERR_XY_BINS[-1][2]


def cam_offset(T_a, T_b):
    """(translation [m], rotation angle [deg]) between two camera poses."""
    d = np.linalg.norm(np.asarray(T_a)[:3, 3] - np.asarray(T_b)[:3, 3])
    c = (np.trace(np.asarray(T_a)[:3, :3].T @ np.asarray(T_b)[:3, :3]) - 1.0) / 2.0
    return float(d), float(math.degrees(math.acos(max(-1.0, min(1.0, c)))))


def T_cam_in_world_cv(cam_pos, cam_R_mj):
    """(cam_pos, MuJoCo camera rotation) -> OpenCV camera pose in the world (4x4)."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(cam_R_mj, float).reshape(3, 3) @ FLIP
    T[:3, 3] = np.asarray(cam_pos, float)
    return T


def robot_to_world(p_robot, base):
    """robot-frame point (x forward, y left, z up; origin = base root) -> world, base = (x, y, yaw)."""
    c, s = math.cos(base[2]), math.sin(base[2])
    p = np.asarray(p_robot, float)
    return np.array([base[0] + c * p[0] - s * p[1], base[1] + s * p[0] + c * p[1], p[2]])


def world_to_robot(p_world, base):
    c, s = math.cos(base[2]), math.sin(base[2])
    d = np.asarray(p_world, float) - np.array([base[0], base[1], 0.0])
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])


def yaw_of(R):
    return float(math.atan2(R[1, 0], R[0, 0]))


def object_mask(frame, c_world, extent, base_z, top_z, cfg: TrackCfg):
    """non-privileged mask of ONE proposed object in one frame: floor_gate_mask around its xy seed above the scan's support plane.  frame: depth (H,W) m, K, T_cw (OpenCV cam in world)."""
    a, b, _ = extent
    radius = 0.5 * math.hypot(a, b) + cfg.mask_pad_m
    d = cv2.medianBlur(np.asarray(frame["depth"], np.float32), 3)
    return M.floor_gate_mask(d, frame["K"], frame["T_cw"], c_world[:2], floor_z=float(base_z), h_min=cfg.h_min_m, h_max=float(top_z - base_z) + 0.03,
                             radius=radius, min_px=cfg.min_mask_px)


def box_ply(path, extent, yaw, rgb):
    """closed box mesh (24 vertices, flat normals), half extents extent/2, rotated by `yaw` about +z, centred on the origin, one vertex colour -> ASCII PLY at `path`."""
    a, b, h = (0.5 * float(v) for v in extent)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    faces = [((1, 0, 0), [(a, -b, -h), (a, b, -h), (a, b, h), (a, -b, h)]), ((-1, 0, 0), [(-a, b, -h), (-a, -b, -h), (-a, -b, h), (-a, b, h)]),
             ((0, 1, 0), [(a, b, -h), (-a, b, -h), (-a, b, h), (a, b, h)]), ((0, -1, 0), [(-a, -b, -h), (a, -b, -h), (a, -b, h), (-a, -b, h)]),
             ((0, 0, 1), [(-a, -b, h), (a, -b, h), (a, b, h), (-a, b, h)]), ((0, 0, -1), [(-a, b, -h), (a, b, -h), (a, -b, -h), (-a, -b, -h)])]
    col = [int(max(0, min(255, round(v)))) for v in rgb]
    lines = ["ply", "format ascii 1.0", "element vertex 24", "property float x", "property float y", "property float z", "property float nx", "property float ny", "property float nz",
             "property uchar red", "property uchar green", "property uchar blue", "element face 12", "property list uchar int vertex_indices", "end_header"]
    for n, vs in faces:
        nw = R @ np.array(n, float)
        for v in vs:
            w = R @ np.array(v, float)
            lines.append(f"{w[0]:.6f} {w[1]:.6f} {w[2]:.6f} {nw[0]:.1f} {nw[1]:.1f} {nw[2]:.1f} {col[0]} {col[1]} {col[2]}")
    for k in range(6):
        i = 4 * k
        lines.append(f"3 {i} {i + 1} {i + 2}")
        lines.append(f"3 {i} {i + 2} {i + 3}")
    Path(path).write_text("\n".join(lines) + "\n")


def box_samples(extent, yaw, n=9):
    """surface samples of the box (mesh frame, yaw about +z, centred on the origin): points (N,3) and outward normals (N,3); samples are inset 8 % from the edges."""
    a, b, h = (0.5 * float(v) for v in extent)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    g = (np.arange(n) + 0.5) / n * 2 - 1
    g = g * 0.92
    P, N = [], []
    for ax, half in ((0, (a, b, h)), (1, (a, b, h)), (2, (a, b, h))):
        o1, o2 = [k for k in range(3) if k != ax]
        for sign in (1.0, -1.0):
            u, v = np.meshgrid(g * half[o1], g * half[o2])
            pts = np.zeros((u.size, 3))
            pts[:, ax] = sign * half[ax]
            pts[:, o1], pts[:, o2] = u.ravel(), v.ravel()
            nrm = np.zeros((u.size, 3))
            nrm[:, ax] = sign
            P.append(pts @ R.T)
            N.append(nrm @ R.T)
    return np.concatenate(P), np.concatenate(N)


def fit_inlier_frac(samples, ob_in_cam, depth, K, tol):
    """inlier fraction of the VISIBLE box-surface samples at pose ob_in_cam (mesh frame in the OpenCV camera): observed depth within tol of the model depth.  Pixels with no depth (0: robot
    self-filter, dropout) are not counted.  -> (frac, n_valid); frac = nan below 10 valid samples."""
    P, Nn = samples
    T = np.asarray(ob_in_cam, float)
    pc = P @ T[:3, :3].T + T[:3, 3]
    nc = Nn @ T[:3, :3].T
    vis = (np.einsum("ij,ij->i", nc, -pc) > 0.05 * np.linalg.norm(pc, axis=1)) & (pc[:, 2] > 0.05)
    pc = pc[vis]
    H, W = depth.shape
    u = np.round(K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(int)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    d = np.zeros(len(pc))
    d[inb] = depth[v[inb], u[inb]]
    valid = inb & (d > 0.05)
    nv = int(valid.sum())
    if nv < 10:
        return float("nan"), nv
    return float((np.abs(d[valid] - pc[valid, 2]) < tol).mean()), nv


def behind_frac(samples, ob_in_cam, depth, K, tol):
    """fraction of the visible box-surface samples whose observed depth is BEHIND the model surface by more than tol (nan below 10 valid samples).  The object is gone from the model pose:
    the camera sees what is behind where it was (the support plane, the wall).  Observed depth IN FRONT of the model (a hand, an arm) is an occlusion, not counted."""
    P, Nn = samples
    T = np.asarray(ob_in_cam, float)
    pc = P @ T[:3, :3].T + T[:3, 3]
    nc = Nn @ T[:3, :3].T
    vis = (np.einsum("ij,ij->i", nc, -pc) > 0.05 * np.linalg.norm(pc, axis=1)) & (pc[:, 2] > 0.05)
    pc = pc[vis]
    H, W = depth.shape
    u = np.round(K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(int)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    d = np.zeros(len(pc))
    d[inb] = depth[v[inb], u[inb]]
    valid = inb & (d > 0.05)
    if int(valid.sum()) < 10:
        return float("nan")
    return float(((d[valid] - pc[valid, 2]) > tol).mean())


@dataclass
class _Obj:
    id: int
    name: str
    c0: np.ndarray                                     # scan centroid, world
    yaw0: float
    extent: tuple
    base_z: float
    top_z: float
    T_last: np.ndarray                                 # last accepted pose of the mesh frame in the world (starts at T_w_obj0)
    fresh: bool = True                                 # next frame is seeded from T_last
    lost_n: int = 0
    n_ok: int = 0
    samples: tuple | None = None                       # box surface samples (obb model) for the depth-fit gate
    cam_ref: np.ndarray | None = None                  # the camera pose of that frame: the model's offset from the object is a function of the view, so errors are binned by the distance from it
    ref_T: np.ndarray | None = None                    # first accepted pose of the mesh frame (the model seeded on the scan pose): the displacement reference
    info: dict = field(default_factory=dict)


class ObjTracker:
    """client = foundation.pose_fp.Client (warmed up) or anything with onboard / init_from_prior / track / register of the same signatures."""

    def __init__(self, client, cfg: TrackCfg | None = None, mesh_dir=None):
        self.client = client
        self.cfg = cfg or TrackCfg()
        self.objs: dict[int, _Obj] = {}
        self.serial = None
        self.cam0 = None
        from world_model.v2.perception.house.foundation.pose_fp import SCRATCH
        self.mesh_dir = mesh_dir or SCRATCH                                   # the FoundationPose server reads the mesh from here (a local path both processes see)

    # ------------------------------------------------------------------ onboarding
    def onboard(self, pack):
        """pack = dict(serial, base (x,y,yaw), frames=[dict(rgb, depth, K, cam_pos, cam_R)], props=[dict(id, centroid (robot frame), extent, yaw, base_z, top_z)], eval_inst={frame i: {gt: mask}} optional).
        Blocking (the NOF takes tens of seconds per object).  -> {id: info}; objects whose mask is too small are skipped (info['skipped'])."""
        self.objs, self.serial = {}, pack["serial"]
        self.cam0 = None
        base = np.asarray(pack["base"], float)
        frames = []
        for f in pack["frames"]:
            frames.append(dict(rgb=f["rgb"], depth=f["depth"], K=np.asarray(f["K"], float), T_cw=T_cam_in_world_cv(f["cam_pos"], f["cam_R"])))
        out = {}
        self.cam0 = frames[0]["T_cw"].copy() if frames else None                # the scan view (all scan frames share one camera pose)
        for p in pack["props"]:
            oid = int(p["id"])
            c0 = robot_to_world(p["centroid"], base)
            T0 = np.eye(4)
            T0[:3, 3] = c0
            ext = tuple(float(v) for v in p["extent"])
            ms = [object_mask(f, c0, ext, p["base_z"], p["top_z"], self.cfg) for f in frames]
            npx = [int(m.sum()) for m in ms]
            info = dict(mask_px=npx, n_views=len(frames))
            ev = pack.get("eval_inst")
            if ev is not None and p.get("_gt") is not None:                         # SCORING only
                info["mask_iou_vs_seg"] = [M.iou(m, ev[i][p["_gt"]]) if p["_gt"] in ev[i] else None for i, m in enumerate(ms)]
            use = [i for i, n in enumerate(npx) if n >= self.cfg.min_mask_px]
            if not use:
                info["skipped"] = "mask too small"
                out[oid] = info
                continue
            t0 = time.perf_counter()
            name = f"obj{pack['serial']}_{oid}"
            try:
                if self.cfg.model == "obb":
                    col = np.median(np.concatenate([np.asarray(frames[i]["rgb"])[ms[i]] for i in use]).reshape(-1, 3), axis=0)
                    ply = Path(self.mesh_dir) / f"{name}_{uuid.uuid4().hex[:6]}.ply"
                    ply.parent.mkdir(parents=True, exist_ok=True)
                    box_ply(ply, ext, float(p["yaw"]) + float(base[2]), col)
                    r = self.client.load_mesh(name, str(ply))
                    try:
                        os.unlink(ply)
                    except OSError:
                        pass
                else:
                    Ti = np.linalg.inv(T0)
                    cam_in_obj = np.stack([Ti @ frames[i]["T_cw"] for i in use])
                    r = self.client.onboard(name, np.stack([frames[i]["rgb"] for i in use]), np.stack([frames[i]["depth"] for i in use]),
                                            np.stack([ms[i] for i in use]), cam_in_obj, frames[use[0]]["K"], n_step=self.cfg.nof_steps)
            except Exception as e:      # noqa: BLE001 -- one object failing must not stop the others
                info["skipped"] = f"onboarding failed: {type(e).__name__}: {str(e)[:120]}"
                out[oid] = info
                continue
            info.update(onboard_s=time.perf_counter() - t0, model=self.cfg.model, extents=r.get("extents"), n_vert=r.get("n_vert"), bounds=r.get("bounds"))
            self.objs[oid] = _Obj(id=oid, name=name, c0=c0, yaw0=float(p["yaw"]) + float(base[2]), extent=ext, base_z=float(p["base_z"]),
                                  top_z=float(p["top_z"]), T_last=T0.copy(), info=info,
                                  samples=box_samples(ext, float(p["yaw"]) + float(base[2])) if self.cfg.model == "obb" else None)
            out[oid] = info
        return out

    # ------------------------------------------------------------------ per frame
    def process(self, frame):
        """frame = dict(rgb, depth, K, T_cw, t, [truth]) -> list of per-object result dicts (one per onboarded object).  Blocking: one FoundationPose call per object."""
        res = []
        for o in self.objs.values():
            res.append(self._step(o, frame))
        return res

    def _step(self, o: _Obj, fr):
        cfg = self.cfg
        K, rgb, depth, Tcw = fr["K"], fr["rgb"], fr["depth"], fr["T_cw"]
        t0 = time.perf_counter()
        mode = "track"
        try:
            if o.lost_n >= cfg.rereg_after:
                m = object_mask(fr, o.T_last[:3, 3], o.extent, o.base_z, o.top_z, cfg)
                if int(m.sum()) >= cfg.min_mask_px:
                    mode = "register"
                    pose, score, _ = self.client.register(o.name, rgb, depth, m, K, iters=cfg.seed_iters)
                else:
                    mode = "seed"
                    pose, score, _ = self.client.init_from_prior(o.name, rgb, depth, K, np.linalg.inv(Tcw) @ o.T_last, iters=cfg.seed_iters)
            elif o.fresh or o.lost_n > 0:
                mode = "seed"
                pose, score, _ = self.client.init_from_prior(o.name, rgb, depth, K, np.linalg.inv(Tcw) @ o.T_last, iters=cfg.seed_iters)
            else:
                pose, score, _ = self.client.track(o.name, rgb, depth, K, iters=cfg.track_iters, score=True)
        except Exception as e:      # noqa: BLE001 -- a failed frame is a missing measurement
            o.lost_n += 1
            return dict(id=o.id, serial=self.serial, ok=False, score=float("nan"), mode=mode, error=repr(e)[:160], t=fr.get("t"), ms=1e3 * (time.perf_counter() - t0),
                        lost_n=o.lost_n, c0=o.c0.copy(), truth=fr.get("truth"))
        T_world = Tcw @ np.asarray(pose, float).reshape(4, 4)
        fit, n_fit = (float("nan"), 0) if o.samples is None else fit_inlier_frac(o.samples, pose, depth, K, cfg.fit_tol_m)
        jump = float(np.linalg.norm(T_world[:2, 3] - o.T_last[:2, 3]))
        ok = bool(np.isfinite(score) and score >= cfg.score_min and np.all(np.isfinite(T_world)) and (o.samples is None or (np.isfinite(fit) and fit >= cfg.fit_min)) and jump <= cfg.jump_max_m)       # obb: fewer than 10 visible samples = cannot be verified = not accepted
        if ok:
            o.T_last, o.fresh, o.lost_n = T_world, False, 0
            o.n_ok += 1
            if o.ref_T is None:
                o.ref_T, o.cam_ref = T_world.copy(), Tcw.copy()
        else:
            o.lost_n += 1
        if o.ref_T is None:                                                    # no accepted frame yet: nothing to measure a displacement against
            return dict(id=o.id, serial=self.serial, ok=False, score=float(score), mode=mode, c0=o.c0.copy(), t=fr.get("t"), ms=1e3 * (time.perf_counter() - t0), lost_n=o.lost_n, truth=fr.get("truth"))
        disp = T_world[:3, 3] - o.ref_T[:3, 3]
        if cfg.on_support:
            disp = np.array([disp[0], disp[1], 0.0])
        dpos, drot = cam_offset(Tcw, o.cam_ref)
        behind = float("nan")
        if not ok and o.samples is not None:                                   # a lost frame: does the camera see what is BEHIND the last accepted pose (gone) or something in front (occluded)?
            behind = behind_frac(o.samples, np.linalg.inv(Tcw) @ o.T_last, depth, K, cfg.fit_tol_m)
        return dict(id=o.id, serial=self.serial, ok=ok, score=float(score), fit=float(fit), n_fit=n_fit, behind=behind, cam_dpos=dpos, cam_drot=drot, mode=mode, T_world=T_world, c_world=o.c0 + disp, dyaw=yaw_of(T_world[:3, :3] @ o.ref_T[:3, :3].T),
                    c0=o.c0.copy(), disp=disp, disp_raw=T_world[:3, 3] - o.ref_T[:3, 3], t=fr.get("t"), ms=1e3 * (time.perf_counter() - t0), lost_n=o.lost_n, truth=fr.get("truth"))
