"""backends/hpp_pick_export.py -- export the TELEOP robot (the MuJoCo model of the house / office pick scenes: yor_root mocap base + lift + two NERO arms + NYU claws) to ONE URDF + SRDF
for HPP.  SIMULATION ONLY (no hardware code).  Main env (mujoco, scipy; no pinocchio / HPP import).  H2 of the HPP plan (teleop pick, whole body).

One source: the compiled teleop model itself (`TeleopSim.m`, built from robots/nero_arm/build_variant.variant_xml + the house rig).  Nothing is read from the swerve carry scene
(backends/hpp_export.py): that robot has a different chassis (4 steer + 4 drive wheel modules, no mocap base).  The helpers of hpp_export (transforms, hull writer, geom -> URDF shape)
are reused; the body loop is not, because the teleop model has no `base` freejoint and its lift is two sliders under a MuJoCo equality.

Frames and joints
  root      URDF root link `footprint` = the planar joint frame HPP adds (q = (x, y, cos yaw, sin yaw)); the origin is the origin of body `yor_root` (the mocap base pose, z = 0), its heading
            the heading of `yor_root` (BaseSim x, y, yaw = d.mocap_pos / mocap_quat).  The planar pose IS the teleop base pose.
  lift      ONE prismatic joint `lift` = the carriage height h = Slider_1 + Slider_2 [m], 0..H_MAX (MODEL: MuJoCo equality Slider_1 = Slider_2 (eq 'lift_lock'), each 0..0.208; the teleop
            commands h and sets both sliders to h / 2).  The URDF has no coupling (pinocchio ignores <mimic>), so the telescope is exported as one joint on `Lift_Top` (the carriage the arms
            ride on, exact for every collision of the arms and the carriage) and the middle stage `Lift_Middle` is a FIXED link of the base whose collision hull is the SWEPT hull of the
            stage over its travel (hull of the mesh vertices at s1 = 0 and at s1 = 0.208; MODEL, conservative: the stage never leaves it).
  arms      2 x 7 revolute joints, limits = the MJCF ranges (equal to robots/nero_arm/config.URDF_LIMITS: check_limits).
  claws     nut + both jaws of each claw FROZEN as fixed joints at the opening given per side (open_sides: fully open, nut 0 = the pick planner's rule, pick_clearance.PickClearance;
            other sides: the snapshot's own jaw state).  The nut body has no geometry: not exported.
  geometry  collision = every robot geom with contype or conaffinity != 0.  hull="full" (default): a mesh is the convex hull of ALL its vertices (conservative, what the pick planner's
            clearance uses: robots/nero_arm/clearance); "mujoco": the 64-vertex hull MuJoCo collides with.  Box -> <box>.
  pairs     SRDF disable_collisions for every pair of robot bodies that is not enabled.  Enabled = MuJoCo's own pairs (hpp_export.mj_collides) + every arm body vs every chassis body
            (USER 11-27, hpp_export.arm_chassis_pairs) + the pick planner's same-arm rule (pick_clearance.PickClearance._same_arm_pairs: two bodies of one arm, not parent-child, the two
            jaws exempt, STRUCTURAL_SAME_ARM exempt) + every left-arm body vs every right-arm body.
  inertial  mass / inertia of each MuJoCo body, floor 1e-3 kg (ASSUMED; HPP needs a positive mass; not used by planning).
"""
from __future__ import annotations

import pathlib
from itertools import combinations

import mujoco
import numpy as np

from world_model.v2.backends import hpp_export as HE
from world_model.v2.backends import pick_clearance as PCL
from world_model.v2.robots.nero_arm import config as C

SIDES = HE.SIDES
LIFT_JOINT = "lift"
H_MAX = 0.416                                       # MODEL: 2 x 0.208 m (Slider_1 + Slider_2); asserted against the model's slider ranges in export()
ROOT_BODY = "yor_root"
_MIN_MASS = HE._MIN_MASS


def _subtree_bodies(m, root):
    out = []
    for b in range(m.nbody):
        a = b
        while a not in (0, root):
            a = int(m.body_parentid[a])
        if a == root and not m.body(b).name.endswith("_nut"):
            out.append(b)
    return out


def check_limits(m):
    """the MJCF arm joint ranges equal config.URDF_LIMITS (the one source); raises AssertionError otherwise."""
    HE.check_limits(m)


def joint_order():
    return [LIFT_JOINT] + [n for s in SIDES for n in C.joint_names(s)]


def _swept_stage(m, d0, g, axis_body, travel, mesh_dir):
    """collision element of the middle lift stage: the hull of its mesh vertices at s = 0 and s = travel along `axis_body` (the slider axis in the BODY frame)."""
    me = int(m.geom_dataid[g])
    v = np.array(m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me] + m.mesh_vertnum[me]], float)
    Rg = HE._quat_to_R(m.geom_quat[g])
    shift = Rg.T @ (np.asarray(axis_body, float) * travel)            # body-frame shift in the geom frame
    pts, tris = HE._hull(np.vstack([v, v + shift]))
    p = pathlib.Path(mesh_dir) / f"{m.geom(g).name}_swept.stl"
    HE._write_stl(p, pts, tris)
    return f'<mesh filename="{p}"/>'


def pair_rule(m, col_bodies):
    """enabled body pairs (b1 < b2) of the exported robot, see the module doc."""
    enabled = set()
    geoms = {b: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and HE._is_collidable(m, g)] for b in col_bodies}
    for b1, b2 in combinations(col_bodies, 2):
        if any(HE.mj_collides(m, g1, g2) for g1 in geoms[b1] for g2 in geoms[b2]):
            enabled.add((b1, b2))
    enabled |= HE.arm_chassis_pairs(m, col_bodies)
    for b1, b2 in combinations(col_bodies, 2):
        n1, n2 = m.body(b1).name, m.body(b2).name
        s1 = next((s for s in SIDES if n1.startswith(f"{s}_arm_")), None)
        s2 = next((s for s in SIDES if n2.startswith(f"{s}_arm_")), None)
        if s1 is None or s2 is None:
            continue
        if m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1:
            continue
        if s1 != s2:
            enabled.add((b1, b2))                                          # left vs right arm
            continue
        k1, k2 = n1.split("arm_", 1)[1], n2.split("arm_", 1)[1]
        if "finger" in k1 and "finger" in k2:
            continue                                                       # the two jaws of one hand meet when the hand closes
        if (k1, k2) in PCL.STRUCTURAL_SAME_ARM or (k2, k1) in PCL.STRUCTURAL_SAME_ARM:
            enabled.discard((b1, b2))
            continue
        enabled.add((b1, b2))                                              # same-arm rule of PickClearance
    for b1, b2 in list(enabled):
        n1, n2 = m.body(b1).name, m.body(b2).name
        for s in SIDES:
            if n1.startswith(f"{s}_arm_") and n2.startswith(f"{s}_arm_"):
                k1, k2 = n1.split("arm_", 1)[1], n2.split("arm_", 1)[1]
                if (k1, k2) in PCL.STRUCTURAL_SAME_ARM or (k2, k1) in PCL.STRUCTURAL_SAME_ARM:
                    enabled.discard((b1, b2))
    return enabled


def export(out_dir, m, d, open_sides=("left", "right"), hull="full"):
    """write <out_dir>/robot.urdf, robot.srdf, meshes/*.stl from the teleop model `m` (state `d`: only the idle claws' jaw openings are read).
    -> dict(urdf, srdf, joints, q_map, geoms, links, enabled_pairs, state_to_q, q_to_state, limits, hold_frac...).
    q = [x, y, cos yaw, sin yaw, lift, left 1..7, right 1..7] (nq = 19); q_map = {joint: index}."""
    out = pathlib.Path(out_dir).resolve()
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    check_limits(m)
    s1, s2 = m.joint("Slider_1"), m.joint("Slider_2")
    travel = float(m.jnt_range[s1.id][1])
    if not (np.allclose(m.jnt_range[s1.id], (0.0, 0.208)) and np.allclose(m.jnt_range[s2.id], (0.0, 0.208)) and abs(2 * travel - H_MAX) < 1e-9):
        raise AssertionError(f"lift ranges {m.jnt_range[s1.id]} {m.jnt_range[s2.id]}: expected 2 x (0, 0.208) = H_MAX {H_MAX}")
    # kinematic scratch: every movable joint at 0, mocap base at the origin (so the root frame = world), the jaws of the open sides fully open
    k = mujoco.MjData(m)
    k.qpos[:] = m.qpos0
    for s in SIDES:
        for jn in ("gripper_nut", "gripper_joint1", "gripper_joint2"):
            a = int(m.joint(f"{s}_arm_{jn}").qposadr[0])
            k.qpos[a] = 0.0 if s in open_sides else d.qpos[a]
    for n in joint_order()[1:]:
        k.qpos[int(m.joint(n).qposadr[0])] = 0.0
    k.qpos[int(s1.qposadr[0])] = k.qpos[int(s2.qposadr[0])] = 0.0
    k.mocap_pos[0] = 0.0
    k.mocap_quat[0] = (1.0, 0.0, 0.0, 0.0)
    mujoco.mj_forward(m, k)
    root = m.body(ROOT_BODY).id
    bodies = _subtree_bodies(m, root)
    T_w = {b: HE._T(k.xpos[b], k.xmat[b].reshape(3, 3)) for b in bodies}
    T_root = T_w[root]
    mid, top = m.body("Lift_Middle").id, m.body("Lift_Top").id
    ax_w1 = k.xmat[mid].reshape(3, 3) @ m.jnt_axis[s1.id]
    ax_w2 = k.xmat[top].reshape(3, 3) @ m.jnt_axis[s2.id]
    if np.abs(ax_w1 - ax_w2).max() > 1e-9:
        raise AssertionError(f"the two lift sliders are not parallel: {ax_w1} {ax_w2}")
    joints, urdf, geoms, limits = [], ['<link name="footprint"/>'], [], {}
    for b in bodies:
        name = m.body(b).name
        parent = "footprint" if b == root else m.body(m.body_parentid[b]).name
        T_pc = HE._Tinv(T_root) @ T_w[b] if b == root else HE._Tinv(T_w[m.body_parentid[b]]) @ T_w[b]
        js = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b]
        jn, jt, ax, lim = f"{name}_fixed", "fixed", "", ""
        if b == top:                                                    # the carriage joint = Slider_1 + Slider_2
            jn, jt = LIFT_JOINT, "prismatic"
            ax = f'<axis xyz="{HE._f(m.jnt_axis[s2.id])}"/>'
            lim = f'<limit lower="0" upper="{HE._f(H_MAX)}" effort="{HE._f(C.URDF_EFFORT)}" velocity="{HE._f(C.URDF_VEL)}"/>'
            joints.append(jn)
            limits[jn] = (0.0, H_MAX)
        else:
            for j in js:
                if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    raise NotImplementedError(f"{name}: free joint in the robot subtree")
                if m.joint(j).name.startswith(("left_arm_joint", "right_arm_joint")):
                    if len(js) > 1 or np.abs(m.jnt_pos[j]).max() > 0:
                        raise NotImplementedError(f"{name}: several joints or a joint anchor off the body origin")
                    jn, jt = m.joint(j).name, "revolute"
                    lo, hi = (float(x) for x in m.jnt_range[j])
                    ax = f'<axis xyz="{HE._f(m.jnt_axis[j])}"/>'
                    lim = f'<limit lower="{HE._f(lo)}" upper="{HE._f(hi)}" effort="{HE._f(C.URDF_EFFORT)}" velocity="{HE._f(C.URDF_VEL)}"/>'
                    joints.append(jn)
                    limits[jn] = (lo, hi)
        urdf.append(f'<joint name="{jn}" type="{jt}"><parent link="{parent}"/><child link="{name}"/>{HE._origin(T_pc)}{ax}{lim}</joint>')
        mass = max(float(m.body_mass[b]), _MIN_MASS)
        Ri = HE._quat_to_R(m.body_iquat[b])
        I = Ri @ np.diag(np.maximum(m.body_inertia[b], 1e-9)) @ Ri.T
        ine = (f'<inertial><origin xyz="{HE._f(m.body_ipos[b])}"/><mass value="{HE._f(mass)}"/><inertia ixx="{HE._f(I[0, 0])}" ixy="{HE._f(I[0, 1])}" '
               f'ixz="{HE._f(I[0, 2])}" iyy="{HE._f(I[1, 1])}" iyz="{HE._f(I[1, 2])}" izz="{HE._f(I[2, 2])}"/></inertial>')
        cols = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or not HE._is_collidable(m, g):
                continue
            Tg = HE._T(m.geom_pos[g], HE._quat_to_R(m.geom_quat[g]))
            if b == mid:
                els = [(_swept_stage(m, k, g, m.jnt_axis[s1.id], travel, out / "meshes"), np.eye(4))]
            else:
                els = HE._geom_elements(m, g, out / "meshes", hull)
            for shape, Te in els:
                o = HE._origin(Tg @ Te)
                cols.append(f'<visual>{o}<geometry>{shape}</geometry></visual><collision>{o}<geometry>{shape}</geometry></collision>')
                geoms.append(dict(name=m.geom(g).name, geom_id=g, link=name, index=len(cols) - 1))
        urdf.append(f'<link name="{name}">{ine}{"".join(cols)}</link>')
    (out / "robot.urdf").write_text('<?xml version="1.0"?>\n<robot name="yor_nero_teleop">\n' + "\n".join(urdf) + "\n</robot>\n")

    links = [m.body(b).name for b in bodies]
    col_bodies = sorted({int(m.geom_bodyid[g["geom_id"]]) for g in geoms})
    enabled = pair_rule(m, col_bodies)
    srdf = ['<?xml version="1.0"?>', '<robot name="yor_nero_teleop">']
    for s in SIDES:
        site = m.site(f"{s}_arm_ee_grasp")
        q = HE._R_to_quat(HE._quat_to_R(m.site_quat[site.id]))
        srdf.append(f'<gripper name="{s}_claw" clearance="{HE._f(HE.CLAW_CLEARANCE_M)}"><position>{HE._f(m.site_pos[site.id])} {HE._f(q)}</position>'
                    f'<link name="{m.body(m.site_bodyid[site.id]).name}"/></gripper>')
    for b1, b2 in combinations(col_bodies, 2):
        if (b1, b2) not in enabled:
            srdf.append(f'<disable_collisions link1="{m.body(b1).name}" link2="{m.body(b2).name}" reason="rule"/>')
    srdf.append("</robot>")
    (out / "robot.srdf").write_text("\n".join(srdf) + "\n")

    q_map = {n: 4 + i for i, n in enumerate(joints)}
    q_map.update(root=slice(0, 4), nq=4 + len(joints))
    arm_adr = {n: int(m.joint(n).qposadr[0]) for n in joints if n != LIFT_JOINT}
    sl_adr = (int(s1.qposadr[0]), int(s2.qposadr[0]))

    def state_to_q(dd):
        """teleop MjData -> HPP q: the planar pose from the mocap base (x, y, yaw), the lift h = s1 + s2, the arm joints."""
        qr = np.zeros(q_map["nq"])
        R = dd.xmat[root].reshape(3, 3)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        qr[:4] = (float(dd.xpos[root][0]), float(dd.xpos[root][1]), np.cos(yaw), np.sin(yaw))
        qr[q_map[LIFT_JOINT]] = float(dd.qpos[sl_adr[0]] + dd.qpos[sl_adr[1]])
        for n, a in arm_adr.items():
            qr[q_map[n]] = float(dd.qpos[a])
        for n, (lo, hi) in limits.items():                       # a settled joint sits a hair outside its range (lift -0.36 mm seen): HPP refuses a start outside the bounds; clip (the error is the settle noise)
            if n in q_map:
                qr[q_map[n]] = min(max(qr[q_map[n]], lo), hi)
        return qr

    def q_to_state(qr, dd):
        """write HPP q into the scratch MjData `dd` (mocap base pose, both sliders h / 2, arm joints; the jaws keep `dd`'s values); mj_forward is the caller's."""
        yaw = float(np.arctan2(qr[3], qr[2]))
        dd.mocap_pos[0] = (float(qr[0]), float(qr[1]), 0.0)
        dd.mocap_quat[0] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
        h = float(qr[q_map[LIFT_JOINT]])
        dd.qpos[sl_adr[0]] = dd.qpos[sl_adr[1]] = 0.5 * h
        for n, a in arm_adr.items():
            dd.qpos[a] = float(qr[q_map[n]])

    return dict(urdf=str(out / "robot.urdf"), srdf=str(out / "robot.srdf"), joints=joints, q_map=q_map, geoms=geoms, links=links,
                enabled_pairs=sorted((m.body(a).name, m.body(b).name) for a, b in enabled), state_to_q=state_to_q, q_to_state=q_to_state,
                limits=limits, open_sides=tuple(open_sides), hull=hull, root_body=ROOT_BODY)
