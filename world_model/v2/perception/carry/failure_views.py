"""perception/carry/failure_views.py -- renders of a FAILED plan, for the actor's re-ask and the critic (S2, 12-15).  SIMULATION ONLY, CPU (MUJOCO_GL=osmesa or EGL).

    render_failure(task, gw, record, plan, out_dir, size=SIZE, pose="auto") -> [{"label", "path", "note"}]     labels: top, front, side_slot (only when the scene has a slot)
    analyse_failure(task, gw, record, plan, pose="auto") -> dict                                                 the numbers behind the images (no rendering)

What is drawn: the MEASURED scene model, i.e. the planning point (interval midpoints) of the GeomWorld `gw` (backends/geom_world.point_world), NEVER the sim truth world.  The robot
stands at
  pose "config"  the record's `config` (18-vector x, y, yaw, lift, left 1..7, right 1..7; the HPP 20 / 27 layouts are read too, backends/config_pose.parse_config)
  pose "grasp"   the plan's grasp base pose: the start pose moved by the plan's pre-grasp base_move route (a base_move step that has `arms`), arms at the hold pose solved there
  pose "travel"  the plan's route end (the carry base_move), arms at the same hold pose (base_sweep ASSUMED A4: the arms hold still during base moves)
  pose "auto"    "config" when the record has one, else "grasp"
Colours (drawn on a copy of the model's geom colours): RED = a robot link in a pair closer than CLEARANCE_MIN (ASSUMED 5 mm, robots/nero_arm/clearance.py) to a scene part or to the other arm;
ORANGE = that scene part / the other arm's link; MAGENTA = a link closer than CLEARANCE_MIN to the carried crate.  Pairs named by the record (`evidence.colliding_pairs`,
[robot link, scene part, distance m]) are coloured when their names resolve to the model's bodies / geoms (HPP names "robot/<body>_<n>" and "env/<geom>_<n>" are read).
The clearance numbers on the images are MODEL: convex-hull GJK distance on the scene above (negative = penetration depth).  The lift is not posed (the sim model has no lift joint, config_pose).
Cameras (MODEL, fixed relative to the base-to-object axis, no real camera): top (down, image up = the robot's heading), front (from behind and above the robot, looking along its heading at the object),
side_slot (from the robot's left at the object's height, looking along the board above the object: only when a static box lies above the object, i.e. the object stands in a slot).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import mujoco

from world_model.v2.robots.nero_arm import clearance as CL
from world_model.v2.backends import config_pose as CP

SIZE = (640, 480)             # (width, height) ASSUMED: small, keeps a request small
TOP_H_M = 2.3                 # ASSUMED: height of the top camera above the floor
FRONT_DIST_M = 1.3            # ASSUMED: distance of the front camera BEHIND the base centre, along the robot heading (it looks along the heading, from 1.7 m high)
SIDE_DIST_M = 2.0             # ASSUMED: distance of the side_slot camera from the object
FOVY_DEG = 60.0               # ASSUMED: vertical field of view of all three cameras
SLOT_XY_PAD_M = 0.05          # ASSUMED: a board counts as "above the object" when its xy extent overlaps the object footprint grown by this
RED, ORANGE, MAGENTA = (0.95, 0.1, 0.1, 1.0), (1.0, 0.55, 0.0, 0.40), (0.85, 0.1, 0.85, 1.0)      # the scene part is see-through: a link inside it stays visible


# ------------------------------------------------------------------------------------------------------------------------------ record / plan access
def _get(o, k, default=None):
    if o is None:
        return default
    if isinstance(o, dict):
        return o.get(k, default)
    if hasattr(o, "to_dict"):
        return o.to_dict().get(k, default)
    return getattr(o, k, default)


# ------------------------------------------------------------------------------------------------------------------------------ name resolution of the record's pairs
def _strip(n):
    n = n.split("/", 1)[1] if "/" in n else n
    k = n.rfind("_")
    return n[:k] if k > 0 and n[k + 1:].isdigit() else n


def _resolve(m, name, robot):
    """geom ids of a record's pair member: robot -> every geom of the body; scene part -> the geom of that name (or the body's geoms).  [] when nothing matches."""
    base = _strip(name)
    cands = [name, base, name.split("/", 1)[-1]] + ([re.sub(r"_part\d+$", "", base)] if re.search(r"_part\d+$", base) else [])      # the measured model has the stand as ONE block: counter_part3 -> counter
    for c in cands:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, c)
        if b >= 0 and (robot or b != 0):
            g = [i for i in range(m.ngeom) if m.geom_bodyid[i] == b and (m.geom_contype[i] | m.geom_conaffinity[i])]
            if g:
                return g
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, c)
        if g >= 0:
            return [g]
    return []


# ------------------------------------------------------------------------------------------------------------------------------ analysis
ARMS_CAP_S = 60.0             # ASSUMED (raised 12-15): wall cap of the hold solve that poses the arms of one render [s]; past it the arms stay at the model's default pose


def _arms_for(gw, base):
    """-> ({side: q7} | None, text): the hold pose of the claws at base `base` (x, y, yaw) in the point world, None when the solver refuses or runs past ARMS_CAP_S.  The grasp model is HPP's and the what-if tools':
    the claw tilt of each claw free in -10..+30 deg (nyu_hold.hold_report with pitch_deg FREE, base geoms in the clearance check, as backends/model_query._hold_one), MODEL."""
    import time
    from world_model.v2.backends.carry import nyu_hold as NH
    nb = CP.nominal_base(gw)
    off = (float(base[0] - nb[0]), float(base[1] - nb[1]), math.degrees(float(base[2] - nb[2])))
    try:
        r = NH.hold_report(CP._unmoved(gw), grasp=dict(side="same", roll_deg=None, pitch_deg=NH.FREE), base_pose=off, deadline=time.monotonic() + ARMS_CAP_S)
    except NH.HoldTimeout:
        return None, f"no hold pose found within {ARMS_CAP_S:g} s (time cap): arms at the model's default pose"
    if not r["ok"]:
        return None, f"no hold pose at this base (the hold solver refuses: {str((r.get('evidence') or {}).get('step'))}): arms at the model's default pose"
    return {s: np.asarray(r["q"][s], float) for s in r["q"]}, "arms at the free-tilt hold pose solved at this base (nyu_hold, HPP's grasp model, MODEL)"


def analyse_failure(task, gw, record, plan, pose="auto"):
    """-> dict(source, base, lift, arms_note, m, d, pairs, hit, near_text, record_pairs, unresolved): the posed model and its pair clearances (see the module doc).  `m` / `d` stay in the dict for the renderer."""
    cfg = _get(record, "config", None)
    if pose == "auto":
        pose = "config" if cfg is not None else "grasp"
    nb = CP.nominal_base(gw)
    arms_note = "arms from the record's config"
    if pose == "config":
        if cfg is None:
            raise ValueError("render_failure: pose='config' but the record has no config")
        m, d, info = CP.posed_scene(gw, cfg)
        source = "the failing configuration of the record"
    else:
        pb = CP.planned_bases(plan, nb)
        base = pb["grasp"] if pose == "grasp" else (pb["travel"] or pb["grasp"])
        arms, arms_note = _arms_for(gw, pb["grasp"])
        m, d, info = CP.posed_scene(gw, None, base=base, arms=arms)
        source = f"the planned {'grasp' if pose == 'grasp' else 'travel'} base pose" + ("" if (pose == "grasp" or pb["travel"]) else " (the plan has no carry base_move: grasp pose shown)")
    pairs = CP.pair_distances(m, d)
    hit = {"red": set(), "orange": set(), "magenta": set()}
    for key in ("world", "arm_arm"):
        for a, b, dist, ga, gb in pairs[key]:
            if dist < CL.CLEARANCE_MIN:
                hit["red"].add(ga)
                hit["orange"].add(gb)
    for a, b, dist, ga, gb in pairs["crate"]:
        if dist < CL.CLEARANCE_MIN:
            hit["magenta"].add(ga)
    rec_pairs, unresolved = [], []
    cp = _get(_get(record, "evidence", {}) or {}, "colliding_pairs", None)
    cp = cp.get("value") if isinstance(cp, dict) else cp
    for item in (cp or []):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        ga, gb = _resolve(m, str(item[0]), True), _resolve(m, str(item[1]), False)
        rec_pairs.append([str(item[0]), str(item[1]), item[2] if len(item) > 2 else None])
        if ga and gb:
            hit["red"].update(ga)
            hit["orange"].update(gb)
        else:
            unresolved.append([str(item[0]), str(item[1])])
    return dict(source=source, pose=pose, base=info["base"], lift=info["lift"], arms_note=arms_note, m=m, d=d, pairs=pairs, hit=hit, record_pairs=rec_pairs, unresolved=unresolved)


def _mm(x):
    return f"{1e3 * x:.1f} mm"


def summary_lines(an):
    """the text lines written on every image (numbers: MODEL convex-hull GJK on the measured-set planning-point scene)."""
    x, y, yaw = an["base"]
    lines = [f"robot at {an['source']}: base ({x:.3f}, {y:.3f}) m, yaw {math.degrees(yaw):.1f} deg" + ("" if an["lift"] is None else f", lift {an['lift']:.3f} (not posed)"),
             ]
    for key, lab in (("world", "scene"), ("arm_arm", "arm-arm"), ("crate", "crate")):
        p = an["pairs"][key]
        lines.append(f"min clearance {lab}: " + (f"{_mm(p[0][2])} ({p[0][0]} vs {p[0][1]})" if p else "> 100 mm"))
    lines.append(f"red/orange: pair < {1e3 * CL.CLEARANCE_MIN:.0f} mm (ASSUMED); magenta: claw-crate. MODEL GJK")
    if an["unresolved"]:
        lines.append(f"record pairs not found in the model: {len(an['unresolved'])}")
    return lines


# ------------------------------------------------------------------------------------------------------------------------------ cameras
def _slot(m, d, obj_xy, half):
    """-> (has_slot, ceiling_bottom_z): a static box whose xy extent overlaps the object footprint (grown by SLOT_XY_PAD_M) and whose bottom is above the object's top."""
    oid = m.body("obj").id
    top = float(d.xpos[oid][2]) + float(half[2])
    best = None
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX or m.geom(g).name == "floor" or not (m.geom_contype[g] | m.geom_conaffinity[g]):
            continue
        R = d.geom_xmat[g].reshape(3, 3)
        he = np.abs(R) @ m.geom_size[g]
        c = d.geom_xpos[g]
        if abs(c[0] - obj_xy[0]) > he[0] + half[0] + SLOT_XY_PAD_M or abs(c[1] - obj_xy[1]) > he[1] + half[1] + SLOT_XY_PAD_M:
            continue
        zb = float(c[2] - he[2])
        if zb >= top - 1e-3 and (best is None or zb < best):
            best = zb
    return best is not None, best


def _cameras(m, d, base):
    """-> {label: (pos, look_at, fovy)}; see the module doc."""
    obj = d.xpos[m.body("obj").id].copy()
    half = np.asarray(m.geom_size[[g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("obj").id][0]][:3], float)
    bx, by, yaw = base
    h = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    left = np.array([-h[1], h[0], 0.0])
    F = np.array([0.5 * (bx + obj[0]), 0.5 * (by + obj[1]), 0.0])
    cams = {"top": (F + np.array([0, 0, TOP_H_M]) - 0.02 * h, F + np.array([0, 0, 0.4]), FOVY_DEG),
            "front": (np.array([bx, by, 0.0]) - FRONT_DIST_M * h + np.array([0, 0, 1.7]), obj + np.array([0, 0, 0.0]), FOVY_DEG)}
    has, zb = _slot(m, d, obj[:2], half)
    if has:
        cams["side_slot"] = (obj + SIDE_DIST_M * left, obj.copy(), FOVY_DEG)
    return cams


# ------------------------------------------------------------------------------------------------------------------------------ rendering
def _visible(m, ids):
    """the geoms to colour for collision geoms `ids`: a collision geom (group 3) is not drawn, so the drawn (group 0-2) geoms of its body are coloured; a static box is drawn itself."""
    out = set()
    for g in ids:
        b = int(m.geom_bodyid[g])
        if b == 0:
            out.add(int(g))
        else:
            out.update(i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_group[i] <= 2)
    return sorted(out)


def _annotate(img, lines, title):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.load_default(size=12)
    h = 16 * (len(lines) + 1) + 6
    dr.rectangle([0, 0, im.width, h], fill=(0, 0, 0, 170))
    dr.text((6, 3), title, fill=(255, 255, 255, 255), font=f)
    for i, t in enumerate(lines):
        dr.text((6, 3 + 16 * (i + 1)), t, fill=(255, 235, 150, 255), font=f)
    return np.asarray(im)


def _png(img):
    import io
    import imageio.v2 as iio
    b = io.BytesIO()
    iio.imwrite(b, img, format="png")
    return b.getvalue()


def render_failure(task, gw, record, plan, out_dir, size=SIZE, pose="auto"):
    """-> [{"label", "path", "note", "overlay"}] one per camera (module doc).  Files: <out_dir>/<label>_<sha256[:12] of the PNG>.png.  The model's own colours are restored (the colouring is on a copy)."""
    from world_model.v2.perception.carry import plan_images as PI
    an = analyse_failure(task, gw, record, plan, pose)
    m, d = an["m"], an["d"]
    w, h = size
    m.vis.global_.offwidth, m.vis.global_.offheight = max(w, m.vis.global_.offwidth), max(h, m.vis.global_.offheight)
    m.vis.global_.fovy = FOVY_DEG
    m.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
    m.vis.headlight.diffuse[:] = (0.75, 0.75, 0.75)
    for ids, col in ((an["hit"]["orange"], ORANGE), (an["hit"]["magenta"], MAGENTA), (an["hit"]["red"], RED)):
        for g in _visible(m, ids):
            m.geom_rgba[g] = col
            if m.geom_matid[g] >= 0:
                m.geom_matid[g] = -1                  # the material would hide the colour
    lines = summary_lines(an)
    note = "; ".join(lines[:4])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = []
    r = mujoco.Renderer(m, h, w)
    try:
        for label, (pos, look, _) in _cameras(m, d, an["base"]).items():
            r.update_scene(d, camera=PI._look_free_camera(pos, look))
            img = _annotate(r.render().copy(), lines, f"{task}  view: {label}")
            b = _png(img)
            p = out_dir / f"{label}_{hashlib.sha256(b).hexdigest()[:12]}.png"
            if not p.exists():
                tmp = p.with_suffix(".tmp")
                tmp.write_bytes(b)
                os.replace(tmp, p)
            res.append(dict(label=label, path=str(p), note=note, overlay=list(lines)))        # overlay = the text lines drawn on the image (code-computed numbers; the critic's number check reads them, no OCR)
    finally:
        r.close()
    return res
