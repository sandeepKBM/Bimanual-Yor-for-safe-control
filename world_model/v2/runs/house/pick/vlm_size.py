"""pick/vlm_size.py -- can a Claude model propose a pick prop's FULL size (length, width, height) well enough that a checker can use it?  SIMULATION ONLY.

Pre-registration: <results>/PREREG.md (written before any model call).  Results: core.results.VLM_SIZE.

    python -m world_model.v2.runs.house.pick.vlm_size arms                      # find the arms-OUT joint configuration (render only), writes arms_out.json
    python -m world_model.v2.runs.house.pick.vlm_size render --group 0..3       # sim renders: views x seeds -> PNG + visible box + fused depth boxes + truth
    python -m world_model.v2.runs.house.pick.vlm_size ask [--limit N] [--models sonnet,opus] [--workers 3]
    python -m world_model.v2.runs.house.pick.vlm_size summary                   # tables -> SUMMARY.md + summary.json

The only remote call is the proposer backend `proposer/pan/llm.py make("claude:<model>:high", cache_dir)` (local Claude Code CLI, no tools, empty cwd): it gets a sim RGB image and text.
One JSON per (prop, view, seed, model) in <results>/calls/, written atomically; the request cache (<results>/llm_cache_<model>) replays it offline.
PRIVILEGED: instance masks (as propose.py), truth = collision hulls of the sim props.  Depth noise = the pipeline's synthetic model.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from world_model.v2.core.results import VLM_SIZE

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MUJOCO_GL", "osmesa")

RESULTS = Path(VLM_SIZE)
LO, HI = 0.0, 0.416                       # lift [m] of the two views (HI = teleop.scene.H_MAX)
SEEDS = (0, 1)
NF = 5                                    # depth frames per (view, seed) (the session's n_fuse)
VIEWS = ("lo", "hi", "L_hi", "R_hi")
MODELS = {"sonnet": "claude:claude-sonnet-5-5:high", "opus": "claude:claude-opus-5-5:high"}
HEAD_VIEWS = ("lo", "hi")                 # the views of the pass rule (the two-lift fusion)
# (scene, prop set, prop, stand-off surface)
COMBOS = (
    ("h5", "default", "pp_bottle", "worktop"), ("h5", "default", "pp_cube", "worktop"), ("h5", "default", "pp_mug", "dining"), ("h5", "default", "pp_crate", "chest"),
    ("h5", "basket", "pp_basket", "worktop_w"),
    ("office", "default", "pp_bottle", "worktop"), ("office", "default", "pp_mug", "worktop"), ("office", "default", "pp_cube", "worktop"), ("office", "default", "pp_crate", "desk"),
    ("office", "basket", "pp_basket", "desk"),
)
GROUPS = (("office", "default"), ("office", "basket"), ("h5", "default"), ("h5", "basket"))     # one TeleopSim each
SYSTEM = ("You are a careful perception assistant. You estimate the real physical size of objects seen by a robot's head camera. "
          "Reply with exactly one JSON object and nothing else.")
PROMPT = ("A robot's head (torso) camera image of a scene is attached ({W}x{H} px). The object to measure is inside the green rectangle.\n"
          "Camera: pinhole, fx={fx} fy={fy} cx={cx} cy={cy} px, mounted {z} m above the floor, looking forward and down. "
          "The visible surface of the object is about {r} m from the camera (median depth).\n"
          "A depth sensor measured only the VISIBLE surface of the object (noisy, a few mm) and found a box of: footprint {a} mm (longer horizontal side) x {b} mm (shorter horizontal side), "
          "height {h} mm. Parts the camera cannot see (the far side, anything hidden) are not included, so the full object can be larger than this box but is not smaller on any side.\n"
          "Say what the object is and estimate its FULL physical size: the footprint's longer side (length_mm), shorter side (width_mm), and the vertical height (height_mm). "
          "For a round object, length and width are both the diameter.\n"
          'Reply with one JSON object: {{"object": "<short name>", "length_mm": <number>, "width_mm": <number>, "height_mm": <number>}}')


# ---------------------------------------------------------------- pure helpers (no physics; unit-tested)
def parse_answer(text):
    """LAST JSON object of the reply with the three size keys -> (dict(object, dims (length>=width, height) in mm), error).  Sizes must be finite, 1..3000 mm."""
    best = None
    for mo in re.finditer(r"\{[^{}]*\}", text or ""):
        try:
            o = json.loads(mo.group(0))
        except ValueError:
            continue
        if isinstance(o, dict) and all(k in o for k in ("length_mm", "width_mm", "height_mm")):
            best = o
    if best is None:
        return None, "no JSON object with length_mm / width_mm / height_mm"
    try:
        L, W, H = (float(best[k]) for k in ("length_mm", "width_mm", "height_mm"))
    except (TypeError, ValueError):
        return None, "non-numeric size"
    if not all(math.isfinite(v) and 1.0 <= v <= 3000.0 for v in (L, W, H)):
        return None, "size out of 1..3000 mm"
    a, b = (L, W) if L >= W else (W, L)
    return dict(object=str(best.get("object", ""))[:60], dims=[a, b, H]), None


def axes_world(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c, s]), np.array([-s, c])


def protrusion(W, ctr, half, yaw):
    """max over hull points W (n,3) of (|L| - half) over the three box axes, mm-free metres: > 0 = the truth sticks out of the box by this much (worst face); <= 0 = inside."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    L = (np.asarray(W) - np.asarray(ctr)) @ R
    return float(np.max(np.abs(L) - np.asarray(half)))


def place_box(vis, used, cam_xy):
    """ASSUMED placement rule (PREREG 4): box axes = the visible box's axes; the footprint centre = the visible centroid shifted away from the camera by 0.5*max(0, used-visible)*(u.v) along each axis
    (v = horizontal camera->object unit); the top = the visible top z, the bottom = top - used height.  -> (ctr (3,), half (3,), yaw)."""
    ua, ub = axes_world(vis["yaw"])
    c = np.array(vis["centroid"][:2], float)
    v = c - np.asarray(cam_xy, float)
    v = v / max(np.linalg.norm(v), 1e-9)
    da, db = max(0.0, used[0] - vis["extent"][0]), max(0.0, used[1] - vis["extent"][1])
    c2 = c + 0.5 * (da * float(ua @ v) * ua + db * float(ub @ v) * ub)
    return np.array([c2[0], c2[1], vis["top_z"] - 0.5 * used[2]]), 0.5 * np.asarray(used, float), float(vis["yaw"])


def q(x, p):
    return None if len(x) == 0 else float(np.percentile(np.asarray(x, float), p))


def stat(x):
    return dict(n=len(x), p50=q(x, 50), p95=q(x, 95), max=(float(np.max(x)) if len(x) else None))


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}_{threading.get_ident()}")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    os.replace(tmp, path)


def tag(scene, prop):
    return f"{scene}_{prop}"


# ---------------------------------------------------------------- render phase (MuJoCo, lazily imported)
def _sim(scene, pset):
    from world_model.v2.core.config import override
    from world_model.v2.backends.house.teleop import sim as S
    with override(arms="nero"):
        return S.TeleopSim(scene, with_people=False, task="pick", pick_table="off", seed=0, pick_props=(None if pset == "default" else pset))


def _make_cam(sim):
    from world_model.v2.planners.house.pick import propose as PR

    class _S:
        pass
    s = _S()
    s.m, s.robot_geom = sim.m, np.array(sim.robot_geom, bool)
    return PR.EgoCam(s, PR.W_DEF, PR.H_DEF)


def _set_robot(m, d, base, lift, arms=None):
    import mujoco
    d.mocap_pos[0] = (base[0], base[1], 0.0)
    qz = np.zeros(4)
    mujoco.mju_axisAngle2Quat(qz, np.array([0, 0, 1.0]), base[2])
    d.mocap_quat[0] = qz
    for j in range(m.njnt):
        if m.joint(j).name in ("Slider_1", "Slider_2"):
            d.qpos[m.jnt_qposadr[j]] = lift / 2
    if arms:
        for s, qa in arms.items():
            for i in range(7):
                d.qpos[m.joint(f"{s}_arm_joint{i + 1}").qposadr[0]] = qa[i]
    mujoco.mj_forward(m, d)


def _cam_pose(base, lift):
    from world_model.v2.backends.house.ocs import fp_render as FR
    o_b, R_b = FR.head_cam_base(lift)
    cy, sy = math.cos(base[2]), math.sin(base[2])
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ o_b + np.array([base[0], base[1], 0.0]), Rz @ R_b, np.array(base, float), float(lift)


def _face_base(base0, shift, tgt_xy):
    """base moved `shift` m along its own left axis, yawed so the CAMERA's forward axis points at the target (camera at robot (0.05, -0.21))."""
    c, s = math.cos(base0[2]), math.sin(base0[2])
    p = np.array([base0[0] - s * shift, base0[1] + c * shift])
    yaw = base0[2]
    for _ in range(20):
        cy, sy = math.cos(yaw), math.sin(yaw)
        co = p + np.array([cy * 0.05 + sy * 0.20955, sy * 0.05 - cy * 0.20955])
        yaw = math.atan2(tgt_xy[1] - co[1], tgt_xy[0] - co[0])
    return np.array([p[0], p[1], yaw])


def _truth(m, d, name):
    from world_model.v2.backends import pick_clearance as PC
    b = m.body(name).id
    Ws = []
    g0 = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g]):
            P, _ = PC.hull_pts(m, g)
            Ws.append(P @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
            g0.append(g)
    W = np.vstack(Ws)
    R = d.xmat[b].reshape(3, 3)
    ext = (W - d.xpos[b]) @ R
    ext = ext.max(0) - ext.min(0)
    round_ = len(g0) == 1 and m.geom_type[g0[0]] in (3, 5)         # capsule / cylinder: round footprint, truth from the geom size
    if round_:
        ext = np.array([2 * m.geom_size[g0[0]][0], 2 * m.geom_size[g0[0]][0], 2 * m.geom_size[g0[0]][1]])
    a, b2 = sorted(ext[:2], reverse=True)
    return dict(dims=[float(a), float(b2), float(ext[2])], round=bool(round_), W=np.round(W, 5), ctr=0.5 * (W.max(0) + W.min(0)))


def _arm_px(cam, m, d, base, lift, arm_geom, arms=None):
    import mujoco
    _set_robot(m, d, base, lift, arms)
    mujoco.mj_copyData(cam.d, cam.m, d)
    fr = cam.render(_cam_pose(base, lift), seed=0, noise=False)
    g = fr["geom"]
    return {s: int(arm_geom[s][np.maximum(g, 0)][g >= 0].sum()) for s in arm_geom}


def _arm_geom(m):
    return {s: np.array([m.body(m.geom_bodyid[g]).name.startswith(f"{s}_arm") for g in range(m.ngeom)]) for s in ("left", "right")}


def cmd_arms(out):
    import mujoco
    from world_model.v2.core.config import override
    sim = _sim("office", "default")
    m = sim.m
    cam = _make_cam(sim)
    so = sim.teleport_standoff("worktop")
    d = mujoco.MjData(m)
    mujoco.mj_copyData(d, m, sim.d)
    base0 = np.array([so.x, so.y, so.yaw])
    ag = _arm_geom(m)
    rng = {s: np.array([m.jnt_range[m.joint(f"{s}_arm_joint{i}").id] for i in range(1, 8)]) for s in ("left", "right")}
    ready = {s: [float(d.qpos[m.joint(f"{s}_arm_joint{i}").qposadr[0]]) for i in range(1, 8)] for s in ("left", "right")}
    px_ready = {str(lf): _arm_px(cam, m, d, base0, lf, ag, ready) for lf in (LO, HI)}
    R = np.random.default_rng(0)
    best = None
    for it in range(600):
        arms = {s: R.uniform(rng[s][:, 0] + 0.05, rng[s][:, 1] - 0.05) for s in rng}
        px = {str(lf): _arm_px(cam, m, d, base0, lf, ag, arms) for lf in (LO, HI)}
        tot = sum(v for p in px.values() for v in p.values())
        if best is None or tot < best[0]:
            best = (tot, arms, px, it)
        if tot == 0:
            break
    tot, arms, px, it = best
    res = dict(arms_out={s: [round(float(v), 4) for v in arms[s]] for s in arms}, arm_px=px, draw=it, ready=ready, arm_px_ready=px_ready,
               rule="numpy default_rng(0), <=600 uniform draws inside joint ranges -0.05 rad, first with 0 arm px at lift 0.0 and 0.416 (office/worktop stand-off); contacts NOT checked (render only)")
    atomic_json(out / "arms_out.json", res)
    print("arms_out", json.dumps(res)[:600], flush=True)
    cam.close()


def _frames_points(cam, m, d, base, lift, arms, obj, seed, ag, keep_first=False):
    """NF noisy frames of one view -> list of world points of `obj` (per frame), list of median depths, first frame (rgb, bbox, mask px), arm px."""
    import mujoco
    from world_model.v2.planners.house.pick import propose as PR
    _set_robot(m, d, base, lift, arms)
    mujoco.mj_copyData(cam.d, cam.m, d)
    sn = _cam_pose(base, lift)
    pts, rr, first, armpx = [], [], None, None
    for k in range(NF):
        fr = cam.render(sn, seed=seed * 77 + 1000 * k)
        inst = PR.instance_masks(cam, fr)
        if armpx is None:
            g = fr["geom"]
            armpx = {s: int(ag[s][np.maximum(g, 0)][g >= 0].sum()) for s in ag}
        if obj not in inst:
            pts.append(np.zeros((0, 3)))
            continue
        mk = inst[obj]
        pts.append(PR.points_world(fr, mk))
        v, u = np.nonzero(mk & (fr["depth"] > 0))
        if len(v):
            rr.append(float(np.median(fr["depth"][v, u])))
        if first is None:
            yy, xx = np.nonzero(mk)
            first = dict(rgb=fr["rgb"][:, :, :3].copy(), bbox=[int(xx.min()) - 2, int(yy.min()) - 2, int(xx.max()) + 2, int(yy.max()) + 2], mask_px=int(mk.sum()), K=fr["K"], cam_pos=fr["cam_pos"])
    return pts, rr, first, armpx


def _obb_median(point_sets, base):
    """per-frame estimate_obb in the robot frame of `base`, median over frames (as fuse_estimates) -> world box dict or None."""
    from world_model.v2.planners.house.pick import propose as PR
    per = []
    for P in point_sets:
        if len(P) >= 25:
            per.append(PR.estimate_obb(PR.to_robot_frame(P, base)))
    if len(per) < 3:
        return None
    ext = np.median(np.array([o["extent"] for o in per]), 0)
    c = np.median(np.stack([o["centroid"] for o in per]), 0)
    top, bz, yaw = (float(np.median([o[k] for o in per])) for k in ("top_z", "base_z", "yaw"))
    cy, sy = math.cos(base[2]), math.sin(base[2])
    cw = [base[0] + cy * c[0] - sy * c[1], base[1] + sy * c[0] + cy * c[1], 0.5 * (top + bz)]
    return dict(extent=[float(v) for v in ext], centroid=[float(v) for v in cw], yaw=float(yaw + base[2]), top_z=top, base_z=bz, n_frames=len(per))


def cmd_render(out, group):
    import cv2
    import mujoco
    scene, pset = GROUPS[group]
    arms_out = json.loads((out / "arms_out.json").read_text())["arms_out"]
    sim = _sim(scene, pset)
    m = sim.m
    cam = _make_cam(sim)
    ag = _arm_geom(m)
    for (sc, ps, prop, surf) in COMBOS:
        if (sc, ps) != (scene, pset):
            continue
        tg = tag(sc, prop)
        if all((out / "fused" / f"{tg}_s{s}.json").exists() for s in SEEDS):
            print("skip", tg, flush=True)
            continue
        t0 = time.time()
        so = sim.teleport_standoff(surf)
        d = mujoco.MjData(m)
        mujoco.mj_copyData(d, m, sim.d)
        base0 = np.array([so.x, so.y, so.yaw])
        ready = {s: [float(d.qpos[m.joint(f"{s}_arm_joint{i}").qposadr[0]]) for i in range(1, 8)] for s in ("left", "right")}
        tr = _truth(m, d, prop)
        atomic_json(out / "truth" / f"{tg}.json", dict(prop=prop, scene=sc, surface=surf, dims=tr["dims"], round=tr["round"], hull=tr["W"], ctr=tr["ctr"], base=base0))
        fwd = np.array([math.cos(base0[2]), math.sin(base0[2])])
        bb = base0.copy()
        bb[:2] -= 0.25 * fwd
        views = {"lo": (base0, LO, arms_out), "hi": (base0, HI, arms_out), "L_hi": (_face_base(bb, +0.5, tr["ctr"][:2]), HI, arms_out), "R_hi": (_face_base(bb, -0.5, tr["ctr"][:2]), HI, arms_out),
                 "ready_lo": (base0, LO, ready), "ready_hi": (base0, HI, ready)}
        pts = {}
        for vn, (base, lift, arms) in views.items():
            for s in SEEDS:
                P, rr, first, armpx = _frames_points(cam, m, d, base, lift, arms, prop, s, ag)
                pts[(vn, s)] = P
                if vn.startswith("ready"):
                    continue
                vis = _obb_median(P, base)
                rec = dict(prop=prop, scene=sc, view=vn, seed=s, base=base, lift=lift, arm_px=armpx, visible=vis, range_m=(float(np.median(rr)) if rr else None),
                           mask_px=(first or {}).get("mask_px"), bbox=(first or {}).get("bbox"), cam_pos=(first or {}).get("cam_pos"), K=(first or {}).get("K"), n_pts=[int(len(p)) for p in P])
                if first is not None and s == SEEDS[0]:
                    png = out / "images" / f"{tg}_{vn}.png"
                    png.parent.mkdir(parents=True, exist_ok=True)
                    im = np.ascontiguousarray(first["rgb"]).copy()
                    x0, y0, x1, y1 = first["bbox"]
                    cv2.rectangle(im, (x0, y0), (x1, y1), (0, 255, 0), 2, cv2.LINE_AA)
                    cv2.imwrite(str(png), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
                atomic_json(out / "renders" / f"{tg}_{vn}_s{s}.json", rec)
        for s in SEEDS:
            fz = {}
            for name, vs, base in (("lo+hi", ("lo", "hi"), base0), ("lo+hi_ready", ("ready_lo", "ready_hi"), base0), ("all4", ("lo", "hi", "L_hi", "R_hi"), base0)):
                sets = [np.vstack([pts[(v, s)][k] for v in vs]) for k in range(NF)]
                fz[name] = _obb_median(sets, base)
            atomic_json(out / "fused" / f"{tg}_s{s}.json", dict(prop=prop, scene=sc, seed=s, fused=fz))
        print("done", tg, f"{time.time() - t0:.0f}s", flush=True)
    cam.close()


# ---------------------------------------------------------------- ask phase
def build_prompt(rec):
    K = np.array(rec["K"])
    vis = rec["visible"]
    return PROMPT.format(W=640, H=360, fx=round(float(K[0][0]), 1), fy=round(float(K[1][1]), 1), cx=round(float(K[0][2]), 1), cy=round(float(K[1][2]), 1),
                         z=round(float(rec["cam_pos"][2]), 2), r=round(float(rec["range_m"]), 2), a=round(vis["extent"][0] * 1e3), b=round(vis["extent"][1] * 1e3), h=round(vis["extent"][2] * 1e3))


def call_id(tg, view, seed, mkey):
    return f"{tg}_{view}_s{seed}_{mkey}"


def jobs(out, models):
    js = []
    for (sc, ps, prop, surf) in COMBOS:
        for vn in VIEWS:
            for s in SEEDS:
                f = out / "renders" / f"{tag(sc, prop)}_{vn}_s{s}.json"
                if not f.exists():
                    continue
                rec = json.loads(f.read_text())
                if rec.get("visible") is None or rec.get("range_m") is None:
                    continue
                for mk in models:
                    js.append((tag(sc, prop), vn, s, mk, rec))
    return js


def run_call(out, job, retries=1, timeout_s=420.0):
    from world_model.v2.proposer.pan import llm
    tg, vn, s, mk, rec = job
    spec = MODELS[mk]
    prompt = build_prompt(rec)
    png = str(out / "images" / f"{tg}_{vn}.png")
    res = dict(id=call_id(tg, vn, s, mk), tag=tg, view=vn, seed=s, model_key=mk, spec=spec, prompt=prompt, system=SYSTEM, image=png, t_start=time.strftime("%Y-%m-%d %H:%M:%S"))
    last_err = None
    for attempt in range(retries + 1):
        be = llm.make(spec, cache_dir=str(out / f"llm_cache_{mk}"), timeout_s=timeout_s)       # one backend per call: its .last meta is not shared between threads
        try:
            r = be.ask(prompt, images=[png], system=SYSTEM, max_new_tokens=2048, temperature=0.0, n=1)
        except Exception as e:                                           # error result, timeout, reply cut at the token cap, rate limit
            last_err = f"{type(e).__name__}: {str(e)[:400]}"
            res.update(attempts=attempt + 1)
            continue
        text = r["texts"][0]
        ans, perr = parse_answer(text)
        cli = r.get("cli") or {}
        res.update(reply=text, wall_s=r.get("wall_s"), orig_wall_s=r.get("orig_wall_s"), cached=bool(r.get("cached")), attempts=attempt + 1,
                   cli={k: cli.get(k) for k in ("cost_usd", "usage", "duration_ms", "duration_api_ms", "stop_reason", "num_turns")})
        if ans is None:
            last_err = "unparsable: " + perr
            continue
        res.update(status="ok", answer=ans, error=None)
        break
    else:
        res.update(status="no_answer", answer=None, error=last_err)
    atomic_json(out / "calls" / f"{res['id']}.json", res)
    return res


def cmd_ask(out, models, limit, workers, retry_failed):
    from world_model.v2.proposer.pan import llm
    js = jobs(out, models)
    todo = []
    for j in js:
        f = out / "calls" / f"{call_id(j[0], j[1], j[2], j[3])}.json"
        if f.exists():
            st = json.loads(f.read_text()).get("status")
            if st == "ok" or not retry_failed:
                continue
        todo.append(j)
    if limit:
        # smoke: one call per model first
        seen, pick = set(), []
        for j in todo:
            if j[3] not in seen:
                seen.add(j[3])
                pick.append(j)
        todo = pick[:limit]
    atomic_json(out / "manifest.json", dict(models={k: llm.info(v) for k, v in MODELS.items()}, seeds=SEEDS, views=VIEWS, lifts=[LO, HI], nf=NF, n_jobs=len(js), system=SYSTEM, prompt_template=PROMPT))
    state = dict(consec=0, ratelim=0, stop=False, done=0)
    lock = threading.Lock()
    print(f"{len(todo)} calls to run ({len(js)} jobs in total), workers={workers}", flush=True)

    def one(j):
        with lock:
            if state["stop"]:
                return None
        r = run_call(out, j)
        with lock:
            state["done"] += 1
            if r["status"] == "ok":
                state["consec"] = 0
            else:
                state["consec"] += 1
                if re.search(r"rate.?limit|429|usage limit|unauthor|401|log ?in", str(r.get("error")), re.I):
                    state["ratelim"] += 1
                if state["consec"] >= 8 or state["ratelim"] >= 2:
                    state["stop"] = True
            ans = r.get("answer")
            print(f"[{state['done']}/{len(todo)}] {r['id']} {r['status']} wall={r.get('wall_s')} cached={r.get('cached')} ans={ans and [round(v) for v in ans['dims']]} err={r.get('error')}", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    if state["stop"]:
        print("STOPPED EARLY by the stopping rule (8 consecutive failures or 2 rate-limit/auth errors)", flush=True)


# ---------------------------------------------------------------- summary
def load_all(out):
    truth = {tag(c[0], c[2]): json.loads((out / "truth" / f"{tag(c[0], c[2])}.json").read_text()) for c in COMBOS if (out / "truth" / f"{tag(c[0], c[2])}.json").exists()}
    renders = {p.stem: json.loads(p.read_text()) for p in (out / "renders").glob("*.json")}
    fused = {p.stem: json.loads(p.read_text()) for p in (out / "fused").glob("*.json")}
    calls = [json.loads(p.read_text()) for p in sorted((out / "calls").glob("*.json"))]
    return truth, renders, fused, calls


def box_vol(dims, pad):
    return float(np.prod(np.asarray(dims, float) + 2.0 * pad))


def evaluate_call(c, truth, renders):
    """-> dict of per-call quantities (mm unless said), or None for no answer."""
    tr = truth[c["tag"]]
    rec = renders[f"{c['tag']}_{c['view']}_s{c['seed']}"]
    vis = rec["visible"]
    ans = np.array(c["answer"]["dims"]) * 1e-3
    td = np.array(tr["dims"])
    ve = np.array(vis["extent"])
    used = np.maximum(ans, ve)
    ctr, half, yaw = place_box(vis, used, rec["cam_pos"][:2])
    prot = protrusion(np.array(tr["hull"]), ctr, half, yaw)
    return dict(err=(ans - td) * 1e3, size_contained=bool(np.all(ans >= td)), consistent_axes=(ans >= ve).tolist(), used=used, prot=prot, placed_contained=bool(prot <= 0.0),
                vis_err=(ve - td) * 1e3)


def pad_of(prots):
    return max(0.0, max(prots)) if len(prots) else 0.0


def summarize(out):
    truth, renders, fused, calls = load_all(out)
    S = dict(n_calls_total=len(calls), props=sorted(truth), models={})
    # depth baseline
    dep = {}
    for key, f in fused.items():
        tg, s = f["scene"] + "_" + f["prop"], f["seed"]
        for name, fb in f["fused"].items():
            if fb is None:
                continue
            ctr = np.array([fb["centroid"][0], fb["centroid"][1], 0.5 * (fb["top_z"] + fb["base_z"])])
            half = 0.5 * np.array(fb["extent"])
            dep.setdefault(name, {})[(tg, s)] = dict(dims=np.array(fb["extent"]), prot=protrusion(np.array(truth[tg]["hull"]), ctr, half, fb["yaw"]),
                                                     err=(np.array(fb["extent"]) - np.array(truth[tg]["dims"])) * 1e3)
    S["depth"] = {}
    for name, dd in dep.items():
        pad = pad_of([v["prot"] for v in dd.values()])
        S["depth"][name] = dict(n=len(dd), pad_mm=pad * 1e3, err_signed_p50_mm=[q([v["err"][i] for v in dd.values()], 50) for i in range(3)],
                                abs_err_p95_mm=[q([abs(v["err"][i]) for v in dd.values()], 95) for i in range(3)], abs_err_max_mm=[max(abs(v["err"][i]) for v in dd.values()) for i in range(3)],
                                placed_contained=float(np.mean([v["prot"] <= 0 for v in dd.values()])), n_props=len({k[0] for k in dd}))
    tags = sorted(truth)
    for mk in MODELS:
        cs = [c for c in calls if c["model_key"] == mk]
        ok = [c for c in cs if c["status"] == "ok"]
        ev = {c["id"]: evaluate_call(c, truth, renders) for c in ok if f"{c['tag']}_{c['view']}_s{c['seed']}" in renders}
        M = dict(spec=MODELS[mk], calls=len(cs), answered=len(ok), no_answer=len(cs) - len(ok), cached=sum(bool(c.get("cached")) for c in cs))
        w = [c["wall_s"] for c in cs if c.get("wall_s") and not c.get("cached")]
        cost = [c["cli"]["cost_usd"] for c in cs if (c.get("cli") or {}).get("cost_usd") and not c.get("cached")]
        M["wall_s"] = stat(w)
        M["wall_s_total_sum"] = float(sum(w))
        M["cost_usd_sum"] = float(sum(cost)) if cost else None
        for scope, views in (("all_views", VIEWS), ("lo_hi", HEAD_VIEWS), ("side_views", ("L_hi", "R_hi"))):
            sub = [c for c in ok if c["view"] in views and c["id"] in ev]
            E = np.array([ev[c["id"]]["err"] for c in sub]) if sub else np.zeros((0, 3))
            R = dict(n=len(sub))
            if len(sub):
                R["err_signed_p50_mm"] = [q(E[:, i], 50) for i in range(3)]
                R["abs_err_p50_mm"] = [q(np.abs(E[:, i]), 50) for i in range(3)]
                R["abs_err_p95_mm"] = [q(np.abs(E[:, i]), 95) for i in range(3)]
                R["abs_err_max_mm"] = [float(np.abs(E[:, i]).max()) for i in range(3)]
                R["under_p95_mm"] = [q(np.maximum(-E[:, i], 0), 95) for i in range(3)]
                R["size_containment"] = float(np.mean([ev[c["id"]]["size_contained"] for c in sub]))
                cons = np.array([ev[c["id"]]["consistent_axes"] for c in sub])
                R["consistency_all_axes"] = float(np.mean(cons.all(1)))
                R["consistency_per_axis"] = [float(v) for v in cons.mean(0)]
                R["placed_containment_prepad"] = float(np.mean([ev[c["id"]]["placed_contained"] for c in sub]))
                R["protrusion_mm"] = stat([ev[c["id"]]["prot"] * 1e3 for c in sub])
                R["visible_err_signed_p50_mm"] = [q([ev[c["id"]]["vis_err"][i] for c in sub], 50) for i in range(3)]
                R["pad_mm"] = pad_of([ev[c["id"]]["prot"] for c in sub]) * 1e3
            M[scope] = R
        # pass rule on lo/hi
        sub = [c for c in ok if c["view"] in HEAD_VIEWS and c["id"] in ev]
        pad = pad_of([ev[c["id"]]["prot"] for c in sub])
        pad_d = S["depth"].get("lo+hi", {}).get("pad_mm", 0.0) * 1e-3
        pad_dr = S["depth"].get("lo+hi_ready", {}).get("pad_mm", 0.0) * 1e-3
        rows, wins, wins_r = [], 0, 0
        loo_hits = []
        for tg in tags:
            mine = [c for c in sub if c["tag"] == tg]
            if not mine:
                continue
            vv = float(np.median([box_vol(ev[c["id"]]["used"], pad) for c in mine]))
            d_ = [v["dims"] for (t, s), v in dep.get("lo+hi", {}).items() if t == tg]
            dr_ = [v["dims"] for (t, s), v in dep.get("lo+hi_ready", {}).items() if t == tg]
            dv = float(np.median([box_vol(x, pad_d) for x in d_])) if d_ else None
            drv = float(np.median([box_vol(x, pad_dr) for x in dr_])) if dr_ else None
            win, win_r = (dv is not None and vv < dv), (drv is not None and vv < drv)
            wins += win
            wins_r += win_r
            other = [ev[c["id"]]["prot"] for c in sub if c["tag"] != tg]
            pad_loo = pad_of(other)
            # LOO: held-out calls contained by a box of used dims grown by the pad of the OTHER instances
            for c in mine:
                tr = truth[tg]
                rec = renders[f"{tg}_{c['view']}_s{c['seed']}"]
                loo_hits.append(ev[c["id"]]["prot"] <= pad_loo)
            rows.append(dict(tag=tg, vlm_vol_cm3=vv * 1e6, depth_vol_cm3=(dv * 1e6 if dv is not None else None), depth_ready_vol_cm3=(drv * 1e6 if drv is not None else None),
                             vlm_smaller=bool(win), pad_loo_mm=pad_loo * 1e3,
                             vlm_dims_mm=[float(np.median([ev[c["id"]]["used"][i] for c in mine]) * 1e3) for i in range(3)], true_dims_mm=[x * 1e3 for x in truth[tg]["dims"]],
                             answer_object=sorted({c["answer"]["object"] for c in mine})))
        M["pass_rule"] = dict(pad_vlm_mm=pad * 1e3, pad_depth_lo_hi_mm=pad_d * 1e3, pad_depth_ready_mm=pad_dr * 1e3, instances=len(rows), vlm_smaller_than_arms_out_depth=int(wins),
                              vlm_smaller_than_ready_depth=int(wins_r), loo_containment=(float(np.mean(loo_hits)) if loo_hits else None), n_loo=len(loo_hits),
                              usable=bool(len(rows) >= 1 and wins >= 5 and loo_hits and float(np.mean(loo_hits)) >= 0.95), rows=rows)
        S["models"][mk] = M
    atomic_json(out / "summary.json", S)
    return S


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def write_md(out, S):
    L = [f"# vlm_size summary ({time.strftime('%Y-%m-%d %H:%M')}); calls on disk: {S['n_calls_total']}", ""]
    for mk, M in S["models"].items():
        L += [f"## {mk} = {M['spec']}", f"calls {M['calls']}, answered {M['answered']}, no answer {M['no_answer']}, cached {M['cached']}; wall s per call p50 {fmt(M['wall_s'].get('p50'))} p95 {fmt(M['wall_s'].get('p95'))} "
              f"max {fmt(M['wall_s'].get('max'))}; summed wall {fmt(M['wall_s_total_sum'], 0)} s; cost usd (CLI report) {fmt(M['cost_usd_sum'], 2)}", ""]
        for scope in ("all_views", "lo_hi", "side_views"):
            R = M.get(scope) or {}
            if not R.get("n"):
                continue
            L += [f"### {scope} (n = {R['n']} calls)", "| axis | signed p50 | |err| p50 | |err| p95 | |err| max | under p95 | visible-box signed p50 |", "|---|---|---|---|---|---|---|"]
            for i, ax in enumerate(("length", "width", "height")):
                L.append(f"| {ax} | {fmt(R['err_signed_p50_mm'][i])} | {fmt(R['abs_err_p50_mm'][i])} | {fmt(R['abs_err_p95_mm'][i])} | {fmt(R['abs_err_max_mm'][i])} | {fmt(R['under_p95_mm'][i])} | {fmt(R['visible_err_signed_p50_mm'][i])} |")
            L += [f"size containment (answer >= truth, 3 axes) {100 * R['size_containment']:.0f} %; consistency (answer >= visible box, 3 axes) {100 * R['consistency_all_axes']:.0f} % (per axis {[round(100 * v) for v in R['consistency_per_axis']]}); "
                  f"placed containment pre-pad {100 * R['placed_containment_prepad']:.0f} %; protrusion mm p50/p95/max {fmt(R['protrusion_mm']['p50'])}/{fmt(R['protrusion_mm']['p95'])}/{fmt(R['protrusion_mm']['max'])}; pad {fmt(R['pad_mm'])} mm", ""]
        P = M.get("pass_rule")
        if P:
            L += ["### pass rule (views lo + hi, volumes in cm3, boxes grown by 2 x pad)", f"pad VLM {fmt(P['pad_vlm_mm'])} mm; pad fused depth (arms out) {fmt(P['pad_depth_lo_hi_mm'])} mm; pad fused depth (arms READY) {fmt(P['pad_depth_ready_mm'])} mm",
                  "| instance | true mm | VLM used mm (median) | VLM box cm3 | depth box cm3 (arms out) | depth box cm3 (READY) | VLM smaller | LOO pad mm | answer |", "|---|---|---|---|---|---|---|---|---|"]
            for r in P["rows"]:
                L.append(f"| {r['tag']} | {[round(v) for v in r['true_dims_mm']]} | {[round(v) for v in r['vlm_dims_mm']]} | {fmt(r['vlm_vol_cm3'], 0)} | {fmt(r['depth_vol_cm3'], 0)} | {fmt(r['depth_ready_vol_cm3'], 0)} | {r['vlm_smaller']} | {fmt(r['pad_loo_mm'])} | {', '.join(r['answer_object'])} |")
            L += [f"VLM smaller than the arms-out fused depth box on {P['vlm_smaller_than_arms_out_depth']}/{P['instances']} instances (than the READY-arms depth box: {P['vlm_smaller_than_ready_depth']}/{P['instances']}); "
                  f"LOO containment of the held-out calls {fmt(None if P['loo_containment'] is None else 100 * P['loo_containment'], 0)} % (n = {P['n_loo']}); verdict: {'USABLE' if P['usable'] else 'NOT usable'} under the pass rule (>= 5/10 and LOO >= 95 %)", ""]
    L += ["## fused depth box on the same views (lo+hi pooled; 5 frames; seeds 0,1)", "| fusion | n | pad mm | signed err p50 (a,b,h) | |err| p95 | |err| max | placed containment pre-pad |", "|---|---|---|---|---|---|---|"]
    for name, D in S["depth"].items():
        L.append(f"| {name} | {D['n']} | {fmt(D['pad_mm'])} | {[round(v, 1) for v in D['err_signed_p50_mm']]} | {[round(v, 1) for v in D['abs_err_p95_mm']]} | {[round(v, 1) for v in D['abs_err_max_mm']]} | {100 * D['placed_contained']:.0f} % |")
    (out / "SUMMARY.md").write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("arms", "render", "ask", "summary"))
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--group", type=int, default=0)
    ap.add_argument("--models", default="sonnet,opus")
    ap.add_argument("--limit", type=int, default=0, help="smoke: run at most this many calls (one per model first)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.phase == "arms":
        cmd_arms(out)
    elif a.phase == "render":
        cmd_render(out, a.group)
    elif a.phase == "ask":
        cmd_ask(out, a.models.split(","), a.limit, min(a.workers, 3), a.retry_failed)
    else:
        S = summarize(out)
        write_md(out, S)
        print((out / "SUMMARY.md").read_text())


if __name__ == "__main__":
    main()
