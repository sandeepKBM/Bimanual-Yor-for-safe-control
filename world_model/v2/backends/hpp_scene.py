"""backends/hpp_scene.py -- export the SCENE of one world (obstacles, the crate with its handles, the problem start / goal) for HPP, next to the robot
export of backends/hpp_export.py.  SIMULATION ONLY (no hardware code).  Main env (mujoco, numpy); no pinocchio / HPP import.  H2 of the HPP plan.

Two scene sources, one code path: `model` is a compiled MuJoCo scene
  TRUTH  base_sweep._episode(world).m  (the sim world's compiled swerve scene)
  SET    geom_world.compose(gw)        (the grown measured scene: every board replaced by one box containing all members, crate at its upper size)
Both hold the same bodies: `world` (static boxes + the floor plane), `base` (the robot), `obj` (the crate), `contents` (inside the crate).

export_env     every collidable geom of a STATIC non-robot body (body_rootid == 0) as a fixed link of ONE environment URDF.  Boxes grown by grow_m on
               every half-size.  MODEL: the grown box contains the Minkowski sum of the box and a ball of radius grow_m, so for any set X
               dist(X, real) >= dist(X, grown) + grow_m: clearing the grown box by d clears the real box by >= d + grow_m (equality where the closest
               point of the real box is on a face interior; the box edges and corners are over-grown, conservative).  The floor plane becomes a thin
               large box whose TOP is FLOOR_RELIEF_M below z_floor and which is NOT grown: the wheels stand ON the floor (distance 0 at the start,
               which coal reads as a collision), growing it would put the robot in collision at every pose.  Contact surfaces (env.srdf): the top
               face of the start support ("counter") and of the goal support (core/worlds/base_scene.GOAL_GEOMS: "bookcase_l1_floor" for the
               bookcase task, else "counter2") on the REAL top, lifted CONTACT_LIFT_M.
               The crate ('obj', 'contents') is NOT an obstacle here.
export_crate   the crate body 'obj' (8 boxes: floor, lid, 4 walls, 2 tabs) as a freeflyer-root URDF; the 'contents' body (inside the crate) is left
  out.
               Handles tab_left / tab_right: the frame of the claw's grasp site (<side>_arm_ee_grasp) at the hold configuration, expressed in the
                 crate
               frame T_obj^-1 T_ee(side): at hold_q each claw frame equals its handle frame EXACTLY (fixed grasp).  Contact surface "bottom" = the
                 bottom
               face of box_floor (opposite winding to the supports).
export_world   robot + env + crate + start / goal of one world, problem.json for planners/hpp/load_scene_check.py.

Tags: CONTACT_LIFT_M, FLOOR_RELIEF_M, FLOOR_HALF_M, FLOOR_THICK_M are USER 11-27 (approved; below).  Everything else is read from the compiled model (MODEL).
Goal crate pose (MODEL): xy = base_sweep.place_pose_xy (backends/scenes/base_scene.py:136, via base_sweep.goal(world)['goal_xy'],
  base_sweep.py:154-166:
the obj frame origin at the end of the arm insert), yaw = start yaw + (goal heading - start base yaw) (the crate is welded to the base turn:
base_sweep.support_geo, base_sweep.py:~190), z = goal support top + (start z - start support top) (the same rest offset as the start).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import mujoco

from world_model.v2.backends import hpp_export as HE
from world_model.v2.core.worlds.base_scene import GOAL_GEOMS

CONTACT_LIFT_M = 0.002           # USER 11-27 (approved; the HPP spike's value): the support contact surface lies this far ABOVE the real top;
#                                  a surface exactly on the top
#                                  made the resting crate count as colliding.  The exported crate poses are the sim's (they rest ~0.1 mm above the
# top).
FLOOR_RELIEF_M = 0.001           # USER 11-27: the floor box top lies this far BELOW z_floor (wheels touch the floor at the start: 0 = collision)
FLOOR_HALF_M = (10.0, 10.0)      # USER 11-27: floor box half-extents x, y (covers the ~5 m scene)
FLOOR_THICK_M = 0.1              # USER 11-27: floor box thickness
HANDLE_CLEARANCE_M = HE.CLAW_CLEARANCE_M   # USER 11-27 (HPP pre-grasp offset only; as the gripper clearance)
START_GEOM = "counter"


# ---------------------------------------------------------------- model reading
def _T_geom(m, d, g):
    return HE._T(d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3))


def _geom_name(m, g):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)


def goal_geom_name(model):
    """MODEL: the goal-support geom of the scene (bookcase task: 'bookcase_l1_floor'; else 'counter2')."""
    return GOAL_GEOMS["bookcase_l1"] if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, GOAL_GEOMS["bookcase_l1"]) >= 0 else GOAL_GEOMS["counter2"]


def env_boxes(model, grow_m):
    """[dict(name, T (4,4) world pose of the box centre, half (3,) of the EXPORTED (grown) box, real_half (3,), geom id, is_floor)] of the
      obstacles."""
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
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            half = model.geom_size[g].copy()
            out.append(dict(name=nm, T=_T_geom(model, d, g), half=half + grow_m, real_half=half, geom=g, is_floor=False))
        else:
            raise NotImplementedError(f"static geom {nm}: type {t} (only box and the floor plane are exported)")
    return out


def _box_link(name, half, with_inertia=True):
    ine = '<inertial><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>' if with_inertia else ""
    geo = f'<geometry><box size="{HE._f(2 * half)}"/></geometry>'
    return f'<link name="{name}">{ine}<visual>{geo}</visual><collision>{geo}</collision></link>'


def _contact_xml(name, link, pts, kind):
    """kind 'support' (env: <triangle>, the spike's winding 0 2 1 0 3 2) or 'bottom' (crate: <shape>, 3 0 1 2 3 0 2 3).  pts: 4 points (-,-) (+,-)
      (+,+) (-,+)."""
    pts_s = "  ".join(HE._f(p) for p in pts)
    tri = "<triangle>0 2 1 0 3 2</triangle>" if kind == "support" else "<shape>3 0 1 2 3 0 2 3</shape>"
    return f'<contact name="{name}"><link name="{link}"/>\n<point>{pts_s}</point>\n{tri}</contact>'


def _top_polygon(real_half, lift):
    hx, hy, hz = real_half
    return [(-hx, -hy, hz + lift), (hx, -hy, hz + lift), (hx, hy, hz + lift), (-hx, hy, hz + lift)]


# ---------------------------------------------------------------- environment
def export_env(out_dir, model, grow_m, contact_geoms=None):
    """write <out_dir>/env.urdf, env.srdf -> the path of env.urdf.  contact_geoms: names of the supports that get a top contact surface (default
    START_GEOM and goal_geom_name(model)).  The surface of geom G is named "<G>_top"."""
    out = pathlib.Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    boxes = env_boxes(model, float(grow_m))
    names = [b["name"] for b in boxes]
    if len(set(names)) != len(names) or any(not n for n in names):
        raise ValueError(f"obstacle geoms need unique names: {names}")
    urdf = ['<?xml version="1.0"?>', '<robot name="env">', '<link name="env_root"/>']
    for b in boxes:
        urdf.append(f'<joint name="{b["name"]}_fix" type="fixed"><parent link="env_root"/><child link="{b["name"]}"/>{HE._origin(b["T"])}</joint>')
        urdf.append(_box_link(b["name"], b["half"]))
    urdf.append("</robot>")
    (out / "env.urdf").write_text("\n".join(urdf) + "\n")
    cg = list(contact_geoms) if contact_geoms is not None else [START_GEOM, goal_geom_name(model)]
    srdf = ['<?xml version="1.0"?>', '<robot name="env">']
    for n in cg:
        b = next((x for x in boxes if x["name"] == n), None)
        if b is None:
            raise KeyError(f"contact geom {n!r} is not an exported obstacle ({names})")
        srdf.append(_contact_xml(f"{n}_top", n, _top_polygon(b["real_half"], CONTACT_LIFT_M),
                "support"))      # polygon on the REAL top (link frame = box centre)
    srdf.append("</robot>")
    (out / "env.srdf").write_text("\n".join(srdf) + "\n")
    return str(out / "env.urdf")


# ---------------------------------------------------------------- crate
def _crate_geoms(model):
    b = model.body("obj").id
    gs = [g for g in range(model.ngeom) if model.geom_bodyid[g] == b and (model.geom_contype[g] or model.geom_conaffinity[g])]
    for g in gs:
        if int(model.geom_type[g]) != mujoco.mjtGeom.mjGEOM_BOX:
            raise NotImplementedError(f"crate geom {_geom_name(model, g)}: not a box")
    return gs


def obj_pose(model):
    """T (4,4): the world pose of body 'obj' at the model's qpos0 (the crate's start pose in this scene)."""
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    b = model.body("obj").id
    return HE._T(d.xpos[b], d.xmat[b].reshape(3, 3))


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


def export_crate(out_dir, model, d, hold_q):
    """write <out_dir>/crate.urdf, crate.srdf -> dict(urdf, srdf, handles={name: T_crate_handle (4,4)}, T_obj (4,4) start pose, link, contact).
    `model` = the compiled scene (crate + robot), `d` = its MjData with the robot at the START configuration (base pose; the arms are set to hold_q
    here).  The crate root link is 'obj' (frame = the body frame); HPP loads it with a freeflyer root joint."""
    out = pathlib.Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    T_obj = obj_pose(model)
    mujoco.mj_forward(model, d)
    ee = ee_frames(model, d, hold_q)
    handles = {f"tab_{s}": HE._Tinv(T_obj) @ ee[s] for s in HE.SIDES}
    gs = _crate_geoms(model)
    cols = []
    for g in gs:
        T = HE._T(model.geom_pos[g], HE._quat_to_R(model.geom_quat[g]))
        geo = f'<geometry><box size="{HE._f(2 * model.geom_size[g])}"/></geometry>'
        cols.append(f'<visual>{HE._origin(T)}{geo}</visual><collision>{HE._origin(T)}{geo}</collision>')
    mass = float(max(model.body_mass[model.body("obj").id], HE._MIN_MASS))
    ine = f'<inertial><mass value="{HE._f(mass)}"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>'  # not used
    (out / "crate.urdf").write_text('<?xml version="1.0"?>\n<robot name="crate"><link name="obj">' + ine + "".join(cols) + "</link></robot>\n")
    srdf = ['<?xml version="1.0"?>', '<robot name="crate">']
    for n, T in handles.items():
        pos = f"{HE._f(T[:3, 3])} {HE._f(HE._R_to_quat(T[:3, :3]))}"
        srdf.append(f'<handle name="{n}" clearance="{HE._f(HANDLE_CLEARANCE_M)}"><position>{pos}</position>'
                    f'<link name="obj"/></handle>')
    fl = next(g for g in gs if _geom_name(model, g) == "box_floor")
    pf, hf = model.geom_pos[fl], model.geom_size[fl]
    if not np.allclose(model.geom_quat[fl], (1, 0, 0, 0)):
        raise NotImplementedError("box_floor is rotated in the crate frame")
    zb = float(pf[2] - hf[2])
    pts = [(pf[0] - hf[0], pf[1] - hf[1], zb), (pf[0] + hf[0], pf[1] - hf[1], zb), (pf[0] + hf[0], pf[1] + hf[1], zb), (pf[0] - hf[0],
            pf[1] + hf[1], zb)]
    srdf.append(_contact_xml("bottom", "obj", pts, "bottom"))
    srdf.append("</robot>")
    (out / "crate.srdf").write_text("\n".join(srdf) + "\n")
    return dict(urdf=str(out / "crate.urdf"), srdf=str(out / "crate.srdf"), handles=handles, T_obj=T_obj, link="obj", contact="bottom",
                geoms=[_geom_name(model, g) for g in gs], left_out=["contents"])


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


def goal_crate_pose(model, robot_world, T_obj0):
    """MODEL: T (4,4) of the crate at the goal (see the module doc) and the goal dict of base_sweep.goal(robot_world)."""
    from world_model.v2.backends import base_sweep as BSW
    g = BSW.goal(robot_world)
    dl = float(g["heading"] - BSW.start_pose(robot_world)[2])
    Rz = HE._rpy_to_R(0.0, 0.0, dl)
    z = _top_z(model, goal_geom_name(model)) + (T_obj0[2, 3] - _top_z(model, START_GEOM))
    return HE._T([g["goal_xy"][0], g["goal_xy"][1], z], Rz @ T_obj0[:3, :3]), g


def export_world(out_dir, scene_model, robot_world, hold_q, grow_m):
    """the full HPP problem files of one world under out_dir (robot/, env/, crate/, problem.json).
    scene_model: the compiled scene (TRUTH: base_sweep._episode(world).m, SET: geom_world.compose(gw)); robot_world: the sim world the robot is
      exported
    and positioned from (TRUTH: the world itself, SET: geom_world.point_world(gw)); hold_q = {side: (7,)} (TRUTH base_sweep.hold_q(world), SET
    geom_world.hold_q(gw) = base_sweep.hold_q(point_world(gw))).  -> dict(robot=<hpp_export.export dict>, env=dict(urdf, srdf, contacts),
      crate=<export_crate dict>,
    start=dict(q_hpp (robot start), crate_pose (7,), base_pose (x, y, yaw)), goal=dict(crate_pose (7,), goal=base_sweep.goal(...),
      base_pose_route_end),
    problem_json=path)."""
    from world_model.v2.backends import base_sweep as BSW
    out = pathlib.Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ex = HE.export(out / "robot", robot_world)
    x, y, yaw = BSW.start_pose(robot_world)
    q = np.zeros(ex["q_map"]["nq"])
    q[:4] = (x, y, np.cos(yaw), np.sin(yaw))
    for s in HE.SIDES:
        for i in range(7):
            q[ex["q_map"][f"{s}_arm_joint{i + 1}"]] = float(hold_q[s][i])            # lift_1 = lift_2 = 0 (as compiled)
    d = mujoco.MjData(scene_model)
    qm = ex["hpp_to_mj"](q)                                                           # the robot's MuJoCo qpos: base freejoint pose = the planar pose
    a_s, a_r = scene_model.jnt_qposadr[scene_model.joint("floating_base").id], ex["model"].jnt_qposadr[ex["model"].joint("floating_base").id]
    d.qpos[a_s:a_s + 7] = qm[a_r:a_r + 7]
    crate = export_crate(out / "crate", scene_model, d, hold_q)
    env_urdf = export_env(out / "env", scene_model, grow_m)
    T_goal, g = goal_crate_pose(scene_model, robot_world, crate["T_obj"])
    start = dict(q_hpp=q.tolist(), crate_pose=pose7(crate["T_obj"]), base_pose=[float(x), float(y), float(yaw)])
    goal = dict(crate_pose=pose7(T_goal), goal=g, base_pose_route_end=[float(v) for v in BSW.required_end_pose(robot_world)])
    env = dict(urdf=env_urdf, srdf=str(pathlib.Path(env_urdf).with_name("env.srdf")), contacts=[f"{START_GEOM}_top",
            f"{goal_geom_name(scene_model)}_top"])
    prob = dict(robot_urdf=ex["urdf"], robot_srdf=ex["srdf"], env_urdf=env["urdf"], env_srdf=env["srdf"], crate_urdf=crate["urdf"],
            crate_srdf=crate["srdf"],
                q_robot=start["q_hpp"], crate_pose=start["crate_pose"], goal_crate_pose=goal["crate_pose"], lift_idx=[ex["q_map"]["lift_1"],
                        ex["q_map"]["lift_2"]],
                env_contacts=env["contacts"], grow_m=float(grow_m))
    (out / "problem.json").write_text(json.dumps(prob, indent=1))
    return dict(robot=ex, env=env, crate=crate, start=start, goal=goal, problem_json=str(out / "problem.json"), grow_m=float(grow_m))
