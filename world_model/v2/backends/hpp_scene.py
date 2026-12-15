"""backends/hpp_scene.py -- export the SCENE of one world (obstacles, the crate with its handles, the problem start / goal) for HPP, next to the robot
export of backends/hpp_export.py.  SIMULATION ONLY (no hardware code).  Main env (mujoco, numpy); no pinocchio / HPP import.  H2 of the HPP plan.

Two scene sources, one code path: `model` is a compiled MuJoCo scene
  TRUTH  base_sweep._episode(world).m  (the sim world's compiled swerve scene)
  SET    geom_world.compose(gw)        (the grown measured scene: every board replaced by one box containing all members, crate at its upper size)
Both hold the same bodies: `world` (static boxes + the floor plane), `base` (the robot), `obj` (the crate), `contents` (inside the crate).

export_env     every collidable geom of a STATIC non-robot body (body_rootid == 0) as fixed links of ONE environment URDF.  grow_mode "exact"
               (default, USER 11-27): a box grown by grow_m is the exact Minkowski sum = 3 slabs + 12 edge cylinders + 8 corner spheres
               (grown_pieces); the supports also get a link "<G>__real" (the real box).  grow_mode "inflate" (H2): every half-size + grow_m.
               The inflate MODEL: the grown box contains the Minkowski sum of the box and a ball of radius grow_m, so for any set X
               dist(X, real) >= dist(X, grown) + grow_m: clearing the grown box by d clears the real box by >= d + grow_m (equality where the closest
               point of the real box is on a face interior; the box edges and corners are over-grown, conservative).  The floor plane becomes a thin
               large box whose TOP is FLOOR_RELIEF_M below z_floor and which is NOT grown: the wheels stand ON the floor (distance 0 at the start,
               which coal reads as a collision), growing it would put the robot in collision at every pose.  Contact surfaces (env.srdf): the top
               face of the start support ("counter") and of the goal support (core/worlds/base_scene.GOAL_GEOMS) on the REAL top, lifted CONTACT_LIFT_M.
               The crate ('obj', 'contents') is NOT an obstacle here.  A static shape that is not a box is exported as its oriented bounding box (geom_bbox: cylinder =
               bounding square, sphere, capsule, ellipsoid, mesh = vertex box): never dropped; a shape geom_bbox cannot bound raises by name.
export_crate   the carried object (carried_parts) as a freeflyer-root URDF: crate = body 'obj' (8 boxes: floor, lid, 4 walls, 2 tabs), the 'contents' body (inside) left out;
               tray = its boxes + every mug as a box rigid on the tray; pot = the bounding-square box, the two handles and the lid box.  Handles tab_left / tab_right: the frame of the claw's grasp site (<side>_arm_ee_grasp) at the hold configuration, expressed
               in the crate frame T_obj^-1 T_ee(side): at hold_q each claw frame equals its handle frame EXACTLY (fixed grasp).
               Contact surface "bottom" = the bottom face of box_floor (opposite winding to the supports).
export_world   robot + env + crate + start / goal of one world, problem.json for planners/hpp/load_scene_check.py.  fixed=True (a task with no base move): the goal is
               fixed_goal_pose; the scene is fixed_scene (swerve robot, the task's own supports, no second table).

Tags: CONTACT_LIFT_M, FLOOR_RELIEF_M, FLOOR_HALF_M, FLOOR_THICK_M are USER 11-27 (approved; below).  Everything else is read from the compiled model
(MODEL).
Goal crate pose (MODEL): xy = base_sweep.place_pose_xy (backends/scenes/base_scene.py:136, via base_sweep.goal(world)['goal_xy'],
  base_sweep.py:154-166:
the obj frame origin at the goal), yaw = start yaw + (goal heading - start base yaw) (the crate is welded to the base turn:
base_sweep.support_geo, base_sweep.py:~190), z = goal support top + (start z - start support top) (the same rest offset as the start).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import mujoco

from world_model.v2.backends import hpp_export as HE
from world_model.v2.core import tasks as TK
from world_model.v2.core.worlds.base_scene import GOAL_GEOMS, START_GEOM, scene_of

CONTACT_LIFT_M = 0.002           # USER 11-27 (approved; the HPP spike's value): the support contact surface lies this far ABOVE the real top;
#                                  a surface exactly on the top
#                                  made the resting crate count as colliding.  The exported crate poses are the sim's (they rest ~0.1 mm above the
# top).
FLOOR_RELIEF_M = 0.001           # USER 11-27: the floor box top lies this far BELOW z_floor (wheels touch the floor at the start: 0 = collision)
FLOOR_HALF_M = (10.0, 10.0)      # USER 11-27: floor box half-extents x, y (covers the ~5 m scene)
FLOOR_THICK_M = 0.1              # USER 11-27: floor box thickness
HANDLE_CLEARANCE_M = HE.CLAW_CLEARANCE_M   # USER 11-27 (HPP pre-grasp offset only; as the gripper clearance)
# the jaw sign of the fixed tab grasp (gripper_base y = sign x nyu_hold.JAW): the sign nyu_hold.solve picks on worlds nominal, 2, 3, 9
# (checked 2026-11-28: the hold-derived handles equal tab_handles() with these signs within 0.67 mm / 0.05 deg, the hold IK tolerance)
GRASP_JAW_SIGN = {"left": 1.0, "right": -1.0}


# ---------------------------------------------------------------- model reading
def _T_geom(m, d, g):
    return HE._T(d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3))


def _geom_name(m, g):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)


def goal_geom_name(model, task=None):
    """MODEL: the goal-support geom of the scene: task given = the geom of the scene support flagged `goal: true` (envs/<task>/task.yaml); else the goal geom (other than the start
    support's) that the model holds (the table-behind scenes hold counter 2, the fixed box scene the wall shelf)."""
    if task is not None:
        return next(s["geom"] for s in scene_of(task)["supports"] if s.get("goal"))
    here = [g for g in GOAL_GEOMS.values() if g != START_GEOM and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g) >= 0]
    if len(here) != 1:
        raise ValueError(f"the scene holds {len(here)} goal-support geoms {here}: pass task=")
    return here[0]


def geom_bbox(model, g):
    """MODEL: (centre (3,), half (3,)) of the oriented bounding box of geom g in the GEOM frame.  box = itself; cylinder = its bounding square box (r, r, half
    length: USER 2026-12-06 "Bounding square"); sphere (r, r, r); capsule (r, r, half length + r); ellipsoid = its semi-axes; mesh = the box of its vertices
    (the convex hull MuJoCo collides with lies inside it).  Any other type raises NotImplementedError naming the geom."""
    t, s = int(model.geom_type[g]), model.geom_size[g]
    Gt = mujoco.mjtGeom
    if t == Gt.mjGEOM_BOX or t == Gt.mjGEOM_ELLIPSOID:
        return np.zeros(3), np.array(s[:3], float)
    if t == Gt.mjGEOM_SPHERE:
        return np.zeros(3), np.full(3, float(s[0]))
    if t == Gt.mjGEOM_CYLINDER:
        return np.zeros(3), np.array([s[0], s[0], s[1]], float)
    if t == Gt.mjGEOM_CAPSULE:
        return np.zeros(3), np.array([s[0], s[0], s[1] + s[0]], float)
    if t == Gt.mjGEOM_MESH:
        me = int(model.geom_dataid[g])
        v = np.array(model.mesh_vert[model.mesh_vertadr[me]:model.mesh_vertadr[me] + model.mesh_vertnum[me]], float)
        lo, hi = v.min(0), v.max(0)
        return 0.5 * (lo + hi), 0.5 * (hi - lo)
    raise NotImplementedError(f"geom {_geom_name(model, g)}: type {mujoco.mjtGeom(t).name} has no exported shape (box, sphere, cylinder, capsule, ellipsoid, mesh and the floor plane do)")


def env_boxes(model, grow_m):
    """[dict(name, T (4,4) world pose of the box centre, half (3,) of the EXPORTED
    (grown) box, real_half (3,), geom id, is_floor)] of the obstacles.  A box is itself; every other static shape is its oriented bounding box (geom_bbox:
    cylinder = bounding square, mesh = vertex box; conservative, never dropped); a shape geom_bbox cannot bound raises by name."""
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    out = []
    for g in range(model.ngeom):
        if model.body_rootid[model.geom_bodyid[g]] != 0 or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        t, nm = int(model.geom_type[g]), _geom_name(model, g)
        if t == mujoco.mjtGeom.mjGEOM_PLANE:
            if not np.allclose(d.geom_xmat[g].reshape(3, 3), np.eye(3)):
                raise NotImplementedError(f"plane {nm} not horizontal")
            fz = float(d.geom_xpos[g][2])
            half = np.array([FLOOR_HALF_M[0], FLOOR_HALF_M[1], FLOOR_THICK_M / 2])
            T = HE._T([0.0, 0.0, fz - FLOOR_RELIEF_M - half[2]], np.eye(3))
            out.append(dict(name=nm, T=T, half=half, real_half=half, geom=g, is_floor=True))
        else:
            c, half = geom_bbox(model, g)
            T = _T_geom(model, d, g)
            if c.any():
                T = T @ HE._T(c, np.eye(3))
            out.append(dict(name=nm, T=T, half=half + grow_m, real_half=half.copy(), geom=g, is_floor=False))
    return out


# ---------------------------------------------------------------- environment
GROW_MODES = ("exact", "inflate", "swept")


def _R_axis_z_to(k):
    """rotation taking the cylinder axis (z) onto the box axis k."""
    if k == 2:
        return np.eye(3)
    if k == 0:
        return HE._rpy_to_R(0.0, np.pi / 2, 0.0)         # z -> x
    return HE._rpy_to_R(-np.pi / 2, 0.0, 0.0)            # z -> y


def grown_pieces(half, g):
    """MODEL: the EXACT Minkowski sum of an axis-aligned box (half-sizes `half`, centred at the origin) and a ball of radius g > 0, as the union of
    3 slabs (the box grown by g along ONE axis each), 12 edge cylinders (radius g, the box edge length) and 8 corner spheres (radius g).  Every point
    within g of the box lies in at least one piece and every piece lies within g of the box, so dist(X, union) = dist(X, box) - g for X outside.
    -> [dict(tag, kind 'box' | 'cyl' | 'sph', size (box: full extents; cyl: (radius, length); sph: (radius,)), T (4,4) in the box frame)]."""
    h = np.asarray(half, float)
    out = []
    for k in range(3):
        hk = h.copy()
        hk[k] += g
        out.append(dict(tag=f"s{'xyz'[k]}", kind="box", size=2 * hk, T=np.eye(4)))
    for k in range(3):
        i, j = [a for a in range(3) if a != k]
        for si in (-1, 1):
            for sj in (-1, 1):
                t = np.zeros(3)
                t[i], t[j] = si * h[i], sj * h[j]
                out.append(dict(tag=f"e{'xyz'[k]}{'p' if si > 0 else 'n'}{'p' if sj > 0 else 'n'}", kind="cyl", size=(g, 2 * h[k]),
                                T=HE._T(t, _R_axis_z_to(k))))
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                out.append(dict(tag=f"c{'p' if sx > 0 else 'n'}{'p' if sy > 0 else 'n'}{'p' if sz > 0 else 'n'}", kind="sph", size=(g,),
                                T=HE._T(np.array([sx * h[0], sy * h[1], sz * h[2]]), np.eye(3))))
    return out


def _piece_xml(pc):
    if pc["kind"] == "box":
        return f'<box size="{HE._f(pc["size"])}"/>'
    if pc["kind"] == "cyl":
        return f'<cylinder radius="{HE._f(pc["size"][0])}" length="{HE._f(pc["size"][1])}"/>'
    return f'<sphere radius="{HE._f(pc["size"][0])}"/>'


def _link(name, geo_xml, with_inertia=True):
    ine = '<inertial><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>' if with_inertia else ""
    return f'<link name="{name}">{ine}<visual><geometry>{geo_xml}</geometry></visual><collision><geometry>{geo_xml}</geometry></collision></link>'


def _box_link(name, half, with_inertia=True):
    return _link(name, f'<box size="{HE._f(2 * half)}"/>', with_inertia)


def _contact_xml(name, link, pts, kind):
    """kind 'support' (env: <triangle>, the spike's winding 0 2 1 0 3 2) or 'bottom' (crate: <shape>, 3 0 1 2 3 0 2 3).  pts: 4 points (-,-) (+,-)
      (+,+) (-,+)."""
    pts_s = "  ".join(HE._f(p) for p in pts)
    tri = "<triangle>0 2 1 0 3 2</triangle>" if kind == "support" else "<shape>3 0 1 2 3 0 2 3</shape>"
    return f'<contact name="{name}"><link name="{link}"/>\n<point>{pts_s}</point>\n{tri}</contact>'


def _top_polygon(real_half, lift):
    hx, hy, hz = real_half
    return [(-hx, -hy, hz + lift), (hx, -hy, hz + lift), (hx, hy, hz + lift), (-hx, hy, hz + lift)]


def export_env(out_dir, model, grow_m, contact_geoms=None, grow_mode="exact", task=None):
    """-> the path of env.urdf (see _export_env)."""
    return _export_env(out_dir, model, grow_m, contact_geoms, grow_mode, task)[0]


def _export_env(out_dir, model, grow_m, contact_geoms=None, grow_mode="exact", task=None):
    """-> (path of env.urdf, info = dict(links={obstacle: [link names of its grown pieces]}, real_link={support: link}, grow_mode)).  Writes
    <out_dir>/env.urdf, env.srdf -> the path of env.urdf.  contact_geoms: names of the supports that get a top contact surface (default
    START_GEOM and goal_geom_name(model)).  The surface of geom G is named "<G>_top".
    grow_mode "exact" (default): every box B grown by grow_m is the exact union of grown_pieces(B, grow_m), one fixed link per piece
      (link "<B>" = the first slab, "<B>__<tag>" the others); a support in `contact_geoms` also gets the link "<B>__real" = the REAL box (not grown),
      which the crate is judged against where it rests on the support (the server removes crate vs the grown pieces of that support in that part).
    grow_mode "inflate" (H2): one box per obstacle, every half-size + grow_m (over-grows edges and corners)."""
    if grow_mode not in GROW_MODES:
        raise ValueError(f"grow_mode {grow_mode!r} not in {GROW_MODES}")
    out = pathlib.Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    g = float(grow_m)
    boxes = env_boxes(model, g)
    names = [b["name"] for b in boxes]
    if len(set(names)) != len(names) or any(not n for n in names):
        raise ValueError(f"obstacle geoms need unique names: {names}")
    cg = list(contact_geoms) if contact_geoms is not None else [START_GEOM, goal_geom_name(model, task)]
    cg = list(dict.fromkeys(cg))                  # one support under both ends (the tray / pot tasks): one contact surface
    for n in cg:
        if n not in names:
            raise KeyError(f"contact geom {n!r} is not an exported obstacle ({names})")
    urdf = ['<?xml version="1.0"?>', '<robot name="env">', '<link name="env_root"/>']
    links = {}                                    # obstacle name -> [link names of its grown pieces]
    real_link = {}
    swept = {}                                    # link -> swept-sphere radius [m] the server sets on the link's coal Box (grow_mode "swept")
    for b in boxes:
        n = b["name"]
        if grow_mode == "swept" and not b["is_floor"] and g > 0.0:
            urdf.append(f'<joint name="{n}_fix" type="fixed"><parent link="env_root"/><child link="{n}"/>{HE._origin(b["T"])}</joint>')
            urdf.append(_box_link(n, b["real_half"]))
            links[n] = [n]
            swept[n] = g
            if n in cg:
                ln = f"{n}__real"
                urdf.append(f'<joint name="{ln}_fix" type="fixed"><parent link="env_root"/><child link="{ln}"/>{HE._origin(b["T"])}</joint>')
                urdf.append(_box_link(ln, b["real_half"]))
                real_link[n] = ln
            continue
        if grow_mode == "inflate" or b["is_floor"] or g <= 0.0:
            urdf.append(f'<joint name="{n}_fix" type="fixed"><parent link="env_root"/><child link="{n}"/>{HE._origin(b["T"])}</joint>')
            urdf.append(_box_link(n, b["half"]))
            links[n] = [n]
            continue
        links[n] = []
        for k, pc in enumerate(grown_pieces(b["real_half"], g)):
            ln = n if k == 0 else f"{n}__{pc['tag']}"
            urdf.append(f'<joint name="{ln}_fix" type="fixed"><parent link="env_root"/><child link="{ln}"/>{HE._origin(b["T"] @ pc["T"])}</joint>')
            urdf.append(_link(ln, _piece_xml(pc)))
            links[n].append(ln)
        if n in cg:
            ln = f"{n}__real"
            urdf.append(f'<joint name="{ln}_fix" type="fixed"><parent link="env_root"/><child link="{ln}"/>{HE._origin(b["T"])}</joint>')
            urdf.append(_box_link(ln, b["real_half"]))
            real_link[n] = ln
    urdf.append("</robot>")
    (out / "env.urdf").write_text("\n".join(urdf) + "\n")
    srdf = ['<?xml version="1.0"?>', '<robot name="env">']
    for n in cg:
        b = next(x for x in boxes if x["name"] == n)
        srdf.append(_contact_xml(f"{n}_top", n, _top_polygon(b["real_half"], CONTACT_LIFT_M),
                "support"))      # polygon on the REAL top (link frame = box centre)
    srdf.append("</robot>")
    (out / "env.srdf").write_text("\n".join(srdf) + "\n")
    return str(out / "env.urdf"), dict(links=links, real_link=real_link, grow_mode=grow_mode, swept=swept)


# ---------------------------------------------------------------- crate
POT_HANDLE_PREFIX = "pan_handle"      # the pot's grasp handles (core/worlds/contents.PotWorld; handle 1 along +y = the left arm)


def _collidable(model, g):
    return bool(model.geom_contype[g] or model.geom_conaffinity[g])


def _crate_geoms(model):
    """the collidable geoms of body 'obj' (the carried object: crate, tray body or pot).  Every type geom_bbox can bound is allowed; others raise by name."""
    b = model.body("obj").id
    gs = [g for g in range(model.ngeom) if model.geom_bodyid[g] == b and _collidable(model, g)]
    for g in gs:
        geom_bbox(model, g)
    return gs


def obj_pose(model):
    """T (4,4): the world pose of body 'obj' at the model's qpos0 (the crate's start pose in this scene)."""
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    b = model.body("obj").id
    return HE._T(d.xpos[b], d.xmat[b].reshape(3, 3))


def _bbox_in_frame(model, d, gids, T_frame):
    """(centre (3,), half (3,)) of the axis-aligned box in the frame T_frame (4,4 world pose) that contains the oriented bounding boxes (geom_bbox) of the geoms `gids`."""
    Ti = HE._Tinv(T_frame)
    pts = []
    for g in gids:
        c, h = geom_bbox(model, g)
        Tg = Ti @ _T_geom(model, d, g)
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append(Tg[:3, :3] @ (c + h * np.array([sx, sy, sz])) + Tg[:3, 3])
    pts = np.array(pts)
    lo, hi = pts.min(0), pts.max(0)
    return 0.5 * (lo + hi), 0.5 * (hi - lo)


def carried_parts(model):
    """MODEL: the collision shapes of the carried object in the obj frame, in export order -> [dict(name, T (4,4) in the obj frame, half (3,), role)], role in
    "body" | "tab" | "floor" (the part whose bottom face is the contact surface "bottom": box_floor / tray_base / the pot box) | "mug" | "lid".
      box   the boxes of body 'obj' (floor, lid, 4 walls, 2 tabs), as before; the hidden block ('contents') lies inside the walls: not exported.
      tray  the boxes of 'obj' (base plate, 4 rims, 2 tabs) + every mug ('cup<i>' body: its collidable geom, a free body in the sim) at its START pose as a box
            RIGIDLY attached to the tray (its bounding box, geom_bbox): the mugs are hidden contents that ride with the tray, so the plan keeps them clear of the world.
      pot   ONE box "pot_box" = the bounding box (square footprint) of every non-handle geom of 'obj' (USER 2026-12-06 "Bounding square"; cylinder = bounding square),
            the two handles (pan_handle*) as their own boxes (the grasp handles), ONE box "lid_box" = the bounding box of the lid body (it rides with the pot; the lid is loose
            in the sim, rigid here).  The puck ('contents') lies inside the pot box: not exported."""
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    T_obj = HE._T(d.xpos[model.body("obj").id], d.xmat[model.body("obj").id].reshape(3, 3))
    gs = _crate_geoms(model)
    nm = {g: _geom_name(model, g) for g in gs}
    parts = []
    if any(nm[g].startswith(POT_HANDLE_PREFIX) for g in gs):                       # the pot
        hand = [g for g in gs if nm[g].startswith(POT_HANDLE_PREFIX)]
        c, h = _bbox_in_frame(model, d, [g for g in gs if g not in hand], T_obj)
        parts.append(dict(name="pot_box", T=HE._T(c, np.eye(3)), half=h, role="floor"))
        for g in hand:
            c, h = geom_bbox(model, g)
            parts.append(dict(name=nm[g], T=HE._T(model.geom_pos[g], HE._quat_to_R(model.geom_quat[g])) @ HE._T(c, np.eye(3)), half=h, role="tab"))
        lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "lid")
        lg = [g for g in range(model.ngeom) if lid >= 0 and model.geom_bodyid[g] == lid and _collidable(model, g)]
        if lg:
            c, h = _bbox_in_frame(model, d, lg, T_obj)
            parts.append(dict(name="lid_box", T=HE._T(c, np.eye(3)), half=h, role="lid"))
        return parts
    for g in gs:                                                                 # box / tray body: each geom in the obj frame (boxes exactly as in the MJCF)
        c, h = geom_bbox(model, g)
        T = HE._T(model.geom_pos[g], HE._quat_to_R(model.geom_quat[g]))
        if c.any():
            T = T @ HE._T(c, np.eye(3))
        role = "tab" if nm[g].startswith("tab_") else ("floor" if nm[g] in ("box_floor", "tray_base") else "body")
        parts.append(dict(name=nm[g], T=T, half=h, role=role))
    for b in range(model.nbody):                                                 # the mugs
        if model.body(b).name.startswith("cup"):
            for g in range(model.ngeom):
                if model.geom_bodyid[g] == b and _collidable(model, g):
                    c, h = geom_bbox(model, g)                                   # the mug's own oriented bounding box, carried in the obj frame
                    T = HE._Tinv(T_obj) @ _T_geom(model, d, g)
                    parts.append(dict(name=_geom_name(model, g), T=T @ HE._T(c, np.eye(3)) if c.any() else T, half=h, role="mug"))
    return parts


def has_tabs(model):
    """True when the carried object has the two grasp tabs tab_left / tab_right (box, tray); the pot has handles."""
    return all(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"tab_{s}") >= 0 for s in HE.SIDES)


def set_arms(model, d, hold_q):
    """write hold_q = {side: (7,)} into the arm joints of d (a MjData of `model`)."""
    for s in HE.SIDES:
        for i in range(7):
            d.qpos[model.jnt_qposadr[model.joint(f"{s}_arm_joint{i + 1}").id]] = float(hold_q[s][i])


def ee_frames(model, d, hold_q):
    """{side: T_world_ee (4,4)} of the grasp sites <side>_arm_ee_grasp with the arm joints at hold_q (d is not modified)."""
    d2 = mujoco.MjData(model)
    d2.qpos[:] = d.qpos
    set_arms(model, d2, hold_q)
    mujoco.mj_kinematics(model, d2)
    out = {}
    for s in HE.SIDES:
        sid = model.site(f"{s}_arm_ee_grasp").id
        out[s] = HE._T(d2.site_xpos[sid], d2.site_xmat[sid].reshape(3, 3))
    return out


def tab_handles(model):
    """{tab_<side>: T_crate_handle (4,4)} of the fixed tab grasp built from the crate geometry, with no hold solve (HPP plans the grasp, USER
    2026-11-28): the target of nyu_hold.solve (site obj_grasp_<side> - SHIFT_M x approach, approach = R_obj APPROACH[side]; gripper_base z =
    approach, y = GRASP_JAW_SIGN[side] x JAW) with the ee_grasp site's own rotation on gripper_base (MODEL).  The crate at the model's qpos0."""
    from world_model.v2.backends.carry import nyu_hold as NH
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    T_obj = obj_pose(model)
    out = {}
    for s in HE.SIDES:
        app = T_obj[:3, :3] @ NH.APPROACH[s]
        y = GRASP_JAW_SIGN[s] * NH.JAW
        Rg = np.column_stack([np.cross(y, app), y, app])
        sid = model.site(f"{s}_arm_ee_grasp").id
        C = np.zeros(9)
        mujoco.mju_quat2Mat(C, model.site_quat[sid])
        T = np.eye(4)
        T[:3, :3] = Rg @ C.reshape(3, 3)
        T[:3, 3] = d.site_xpos[model.site(f"obj_grasp_{s}").id] - NH.SHIFT_M * app
        out[f"tab_{s}"] = HE._Tinv(T_obj) @ T
    return out


def nominal_hold_handles(world, task):
    """{tab_<side>: T_crate_handle (4,4)} of an object without tabs (the pot): the claw frames of its captured hold pose (nyu_hold.hold_pose, the pot's W0_liftoff), expressed in
    the obj frame, on the NOMINAL world (obj xy, yaw and counter height at their defaults; the captured pose belongs to the nominal pot).  MODEL: the handles are rigid in the obj
    frame, so the frames hold for every drawn world of the task."""
    from dataclasses import replace
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.backends.scenes import base_scene as BS
    d0 = type(world)()
    nom = replace(world, obj_xy=d0.obj_xy, obj_yaw=d0.obj_yaw, counter_centre=d0.counter_centre)
    m = fixed_scene(nom, task)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ee = ee_frames(m, d, NH.hold_pose(nom))
    T_obj = obj_pose(m)
    return {f"tab_{s}": HE._Tinv(T_obj) @ ee[s] for s in HE.SIDES}


def fixed_scene(world, task):
    """the compiled MuJoCo scene of a FIXED-base task's world for HPP: the swerve variant (the robot HPP exports: base, lift, arms, claws), the task's own supports
    (envs/<task>/task.yaml scene) and NO second table (the fixed-base sim has none).  MODEL."""
    from world_model.v2.backends.scenes import base_scene as BS
    return BS.build_spec(world, base="swerve", second_table=False, scene=scene_of(task)).compile()


def export_crate(out_dir, model, d, hold_q, handles=None):
    """write <out_dir>/crate.urdf, crate.srdf -> dict(urdf, srdf, handles={name: T_crate_handle (4,4)}, T_obj (4,4) start pose, link, contact, geoms (names), tab_geoms {side: name}).
    `model` = the compiled scene (crate + robot), `d` = its MjData with the robot at the START configuration (base pose; the arms are set to hold_q
    here).  The crate root link is 'obj' (frame = the body frame); HPP loads it with a freeflyer root joint.  The collision shapes are carried_parts(model)."""
    out = pathlib.Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    T_obj = obj_pose(model)
    mujoco.mj_forward(model, d)
    if handles is None:                     # the hold-derived handles (the robot starts holding the crate)
        ee = ee_frames(model, d, hold_q)
        handles = {f"tab_{s}": HE._Tinv(T_obj) @ ee[s] for s in HE.SIDES}
    parts = carried_parts(model)
    cols = []
    for p in parts:
        geo = f'<geometry><box size="{HE._f(2 * p["half"])}"/></geometry>'
        cols.append(f'<visual>{HE._origin(p["T"])}{geo}</visual><collision>{HE._origin(p["T"])}{geo}</collision>')
    mass = float(max(model.body_mass[model.body("obj").id], HE._MIN_MASS))
    ine = f'<inertial><mass value="{HE._f(mass)}"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>'  # not used
    (out / "crate.urdf").write_text('<?xml version="1.0"?>\n<robot name="crate"><link name="obj">' + ine + "".join(cols) + "</link></robot>\n")
    srdf = ['<?xml version="1.0"?>', '<robot name="crate">']
    for n, T in handles.items():
        pos = f"{HE._f(T[:3, 3])} {HE._f(HE._R_to_quat(T[:3, :3]))}"
        srdf.append(f'<handle name="{n}" clearance="{HE._f(HANDLE_CLEARANCE_M)}"><position>{pos}</position>'
                    f'<link name="obj"/></handle>')
    fl = next(p for p in parts if p["role"] == "floor")
    if not np.allclose(fl["T"][:3, :3], np.eye(3)):
        raise NotImplementedError(f"{fl['name']} is rotated in the crate frame")
    pf, hf = fl["T"][:3, 3], fl["half"]
    zb = float(pf[2] - hf[2])
    pts = [(pf[0] - hf[0], pf[1] - hf[1], zb), (pf[0] + hf[0], pf[1] - hf[1], zb), (pf[0] + hf[0], pf[1] + hf[1], zb), (pf[0] - hf[0],
            pf[1] + hf[1], zb)]
    srdf.append(_contact_xml("bottom", "obj", pts, "bottom"))
    srdf.append("</robot>")
    (out / "crate.srdf").write_text("\n".join(srdf) + "\n")
    tabs = [p for p in parts if p["role"] == "tab"]
    left, right = (sorted(tabs, key=lambda p: -p["T"][1, 3]) + [None, None])[:2]          # handle 1 along +y = the left arm
    if right is None:
        raise NotImplementedError(f"the carried object has {len(tabs)} grasp tabs / handles, the two-arm grasp needs 2")
    names = [p["name"] for p in parts]
    return dict(urdf=str(out / "crate.urdf"), srdf=str(out / "crate.srdf"), handles=handles, T_obj=T_obj, link="obj", contact="bottom",
                geoms=names, tab_geoms=dict(left=left["name"], right=right["name"]), roles=[p["role"] for p in parts],
                left_out=[n for n in ("contents",) if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) >= 0])


def pose7(T):
    """(4,4) -> [x, y, z, qx, qy, qz, qw] (pinocchio freeflyer order)."""
    w, x, y, z = HE._R_to_quat(T[:3, :3])
    return [float(v) for v in (*T[:3, 3], x, y, z, w)]


# ---------------------------------------------------------------- the world
def _top_z(model, name):
    g = model.geom(name).id
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    return float(d.geom_xpos[g][2] + model.geom_size[g][2])        # axis-aligned boxes (the supports are rotated about z only)


def goal_crate_pose(model, robot_world, T_obj0, start_model=None, task=None):
    """MODEL: T (4,4) of the crate at the goal (see the module doc) and the goal dict of base_sweep.goal(robot_world).  The rest offset (crate z -
    start support top) is read in `start_model` (the model the crate pose T_obj0 comes from; default `model`); the goal support top in `model`."""
    from world_model.v2.backends import base_sweep as BSW
    g = BSW.goal(robot_world)
    dl = float(g["heading"] - BSW.start_pose(robot_world)[2])
    Rz = HE._rpy_to_R(0.0, 0.0, dl)
    z = _top_z(model, goal_geom_name(model, task)) + (T_obj0[2, 3] - _top_z(start_model or model, START_GEOM))
    return HE._T([g["goal_xy"][0], g["goal_xy"][1], z], Rz @ T_obj0[:3, :3]), g


def fixed_goal_pose(model, T_obj0, start_model, task, base_pose):
    """MODEL: T (4,4) of the carried object at the goal of a FIXED-base task and a goal dict shaped like base_sweep.goal: the object frame origin at start xy + the task's
    goal_dxy (core/tasks TaskDef.goal_dxy, goal xy relative to the start; the same offset backends/goal.goal_for uses), the start orientation, z = the goal support top +
    (start z - start support top) (the same rest offset as the start).  The base does not move: heading = the start yaw."""
    dxy = TK.task(task).goal_dxy
    if dxy is None:
        raise ValueError(f"task {task}: no goal_dxy (a fixed-base task states its goal as an offset from the start)")
    gg = goal_geom_name(model, task)
    z = _top_z(model, gg) + (T_obj0[2, 3] - _top_z(start_model, START_GEOM))
    xy = [float(T_obj0[0, 3] + dxy[0]), float(T_obj0[1, 3] + dxy[1])]
    g = dict(goal_xy=xy, heading=float(base_pose[2]), retreat_m=0.0, support=gg)
    return HE._T([xy[0], xy[1], z], T_obj0[:3, :3]), g


def _grip_geoms(ex):
    """HPP geom names ("robot/<link>_<index>") of the claw fingers / gripper bodies (the links whose name has 'gripper' or 'finger': robots/nero_arm/
    clearance._is_grip); they touch the crate by design (the grasp is a rigid weld)."""
    return [f"robot/{g['link']}_{g['index']}" for g in ex["geoms"] if any(k in g["link"] for k in ("gripper", "finger"))]


def export_world(out_dir, scene_model, robot_world, hold_q, grow_m, grow_mode="exact", crate_model=None, extra_env_grows=None, start_arms=None, task=None, fixed=False):
    """the full HPP problem files of one world under out_dir (robot/, env/, crate/, problem.json).
    scene_model: the compiled scene (TRUTH: base_sweep._episode(world).m, SET: geom_world.compose(gw)); robot_world: the sim world the robot is
    exported and positioned from (TRUTH: the world itself, SET: geom_world.point_world(gw)); hold_q = {side: (7,)} (TRUTH base_sweep.hold_q(world),
    SET
    geom_world.hold_q(gw) = base_sweep.hold_q(point_world(gw))).  -> dict(robot=<hpp_export.export dict>, env=dict(urdf, srdf, contacts),
      crate=<export_crate dict>,
    start=dict(q_hpp (robot start), crate_pose (7,), base_pose (x, y, yaw)), goal=dict(crate_pose (7,), goal=base_sweep.goal(...),
      base_pose_route_end),
    problem_json=path).
    crate_model: the compiled scene the CRATE (pose, boxes, handles) is read from; default scene_model.  SET: the POINT world's scene (the handles
      and the crate start from the planning point, not the grown crate; the obstacles stay from scene_model).
    start_arms = {side: (7,)} with hold_q None: the robot starts with these arms and does not hold the crate (HPP plans the grasp, USER
      2026-11-28); the handles are tab_handles(crate model).
    extra_env_grows: {key: grow_m}: further environments written to env_<key>/ (the same boxes grown by another margin); `envs` of the result holds
      every environment ("main" = grow_m) with its piece links.
    fixed: a FIXED-base task (TaskDef.base is None): the goal is fixed_goal_pose (start + goal_dxy on the goal support) and the route-end base pose is the start pose.
    The handles of a grasp-mode problem are tab_handles (box, tray) or nominal_hold_handles (the pot, whose grasp is the handles' captured hold)."""
    from world_model.v2.backends import base_sweep as BSW
    out = pathlib.Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cm = scene_model if crate_model is None else crate_model
    ex = HE.export(out / "robot", robot_world)
    ex_open = HE.export(out / "robot_open", robot_world, claw="open")              # the parts that do not hold the crate (USER 2026-12-14: the claw is binary)
    x, y, yaw = BSW.start_pose(robot_world)
    q = np.zeros(ex["q_map"]["nq"])
    q[:4] = (x, y, np.cos(yaw), np.sin(yaw))
    for s in HE.SIDES:
        for i in range(7):
            q[ex["q_map"][f"{s}_arm_joint{i + 1}"]] = float((hold_q or start_arms)[s][i])   # lift_1 = lift_2 = 0 (as compiled)
    d = mujoco.MjData(cm)
    qm = ex["hpp_to_mj"](q)                                                           # the robot's MuJoCo qpos: base freejoint pose = the planar pose
    a_s, a_r = cm.jnt_qposadr[cm.joint("floating_base").id], ex["model"].jnt_qposadr[ex["model"].joint("floating_base").id]
    d.qpos[a_s:a_s + 7] = qm[a_r:a_r + 7]
    handles = None if hold_q is not None else (tab_handles(cm) if has_tabs(cm) else nominal_hold_handles(robot_world, task))
    crate = export_crate(out / "crate", cm, d, hold_q, handles=handles)
    grows = {"main": float(grow_m), **{k: float(v) for k, v in (extra_env_grows or {}).items()}}
    envs = {}
    for k, gm_ in grows.items():
        u, info = _export_env(out / ("env" if k == "main" else f"env_{k}"), scene_model, gm_, grow_mode=grow_mode, task=task)
        envs[k] = dict(urdf=u, srdf=str(pathlib.Path(u).with_name("env.srdf")), grow_m=gm_, **info)
    env_urdf = envs["main"]["urdf"]
    if fixed:
        T_goal, g = fixed_goal_pose(scene_model, crate["T_obj"], cm, task, (x, y, yaw))
    else:
        T_goal, g = goal_crate_pose(scene_model, robot_world, crate["T_obj"], start_model=cm, task=task)
    start = dict(q_hpp=q.tolist(), crate_pose=pose7(crate["T_obj"]), base_pose=[float(x), float(y), float(yaw)])
    goal = dict(crate_pose=pose7(T_goal), goal=g, base_pose_route_end=[float(x), float(y), float(yaw)] if fixed else [float(v) for v in BSW.required_end_pose(robot_world)])
    env = dict(urdf=env_urdf, srdf=str(pathlib.Path(env_urdf).with_name("env.srdf")),
               contacts=list(dict.fromkeys([f"{START_GEOM}_top", f"{goal_geom_name(scene_model, task)}_top"])))
    sup = dict(start=START_GEOM, goal=goal_geom_name(scene_model, task))
    prob = dict(robot_urdf=ex["urdf"], robot_srdf=ex["srdf"], robot_open_urdf=ex_open["urdf"], robot_open_srdf=ex_open["srdf"], env_urdf=env["urdf"], env_srdf=env["srdf"], crate_urdf=crate["urdf"],
            crate_srdf=crate["srdf"],
                q_robot=start["q_hpp"], crate_pose=start["crate_pose"], goal_crate_pose=goal["crate_pose"], lift_idx=[ex["q_map"]["lift_1"],
                        ex["q_map"]["lift_2"]],
                env_contacts=env["contacts"], grow_m=float(grow_m), grow_mode=grow_mode)
    (out / "problem.json").write_text(json.dumps(prob, indent=1))
    return dict(robot=ex, robot_open=ex_open, env=env, envs=envs, crate=crate, start=start, goal=goal, problem_json=str(out / "problem.json"), grow_m=float(grow_m),
                supports=sup, claw_geoms=_grip_geoms(ex), crate_geoms=[f"crate/obj_{i}" for i in range(len(crate["geoms"]))],
                crate_geom_names={f"crate/obj_{i}": n for i, n in enumerate(crate["geoms"])},
                crate_tabs={s_: f"crate/obj_{crate['geoms'].index(n)}" for s_, n in crate["tab_geoms"].items()})
