"""backends/hpp_export.py -- export our robot (YOR swerve base + lift + two NERO arms + NYU claws) from the compiled MuJoCo swerve scene to ONE URDF + SRDF
for HPP.  SIMULATION ONLY (no hardware code).  Runs in the main env (mujoco, scipy; no pinocchio / HPP import).  H1 of the HPP plan.

Source model: backends/scenes/base_scene.build_spec(world, base="swerve") compiled with the lift ENABLED (build_variant.variant_xml(lift=True): the
YOR 2-stage telescope Slider_1 / Slider_2 that the swerve scene leaves out).  The nominal box_stand world (envs/table_behind/worlds.behind_world)
when `world` is None.  Numbers are read from the compiled model unless tagged.

Frames and joints
  root      the URDF root link `footprint` is the PLANAR joint frame that HPP (loadModel(..., "planar", ...)) and pinocchio (buildModelFromUrdf(...,
            JointModelPlanar())) add: q = (x, y, cos yaw, sin yaw).  Its origin is the BASE ROTATION CENTRE c, its heading the base frame B (x
            forward = front - back module pivots).  c = mean xy of the four steer-joint anchors (backends/scenes/base_geometry.py:14-26;
            robots/yor_base/swerve.py:89-91); yaw0 = SwerveBase._yaw_from (swerve.py:117-119); backends/base_sweep.py:116-127 start_pose uses the
            same (c + base_dpose, yaw0 + dyaw) as the base pose.  The planar pose is the WORLD pose of B.  At (c, yaw0) the robot is at its MuJoCo
            XML pose, so the HPP world frame equals the MuJoCo world frame (footprint z = 0; the robot is mounted at its world height).  The
            freejoint is replaced by it.
  wheels    4 steer + 4 drive joints FIXED at qpos0 (steer 0, drive 0; ASSUMED reference angles).
  lift      Slider_1 (Lift_Middle) and Slider_2 (Lift_Top, carries both arms): two prismatic z joints `lift_1`, `lift_2`, MJCF range 0..0.208 m each
            (MODEL: telescope class of scenes/yor_robot_derived.mjcf; not the +-56 N actuator range).  MuJoCo couples them (Slider_1 = Slider_2;
            height h = s1 + s2, 0..0.416 m).  The URDF has no coupling (pinocchio 3.9 / 4.0 ignore <mimic>): the HPP side locks lift_1 = lift_2
            (H2).
  arms      2 x 7 revolute joints, limits = the MJCF ranges; export() raises unless they equal robots/nero_arm/config.URDF_LIMITS (the one source).
  claws     nut + both jaws of each claw FROZEN as fixed joints, one export per claw state: claw="open" fully open (the parts that do not hold
            the object), claw="closed" at the carry hold opening nyu_hold.hold_finger_frac()
            (backends/carry/nyu_hold.py:122; the value carry.HOLD_FINGER, carry.py:66, takes), applied with robots/nero_arm/gripper.set_opening.
            The nut body has no geometry: not exported.
  geometry  collision = every robot geom with contype or conaffinity != 0 (group-3 collision geoms; visual geoms are 0/0 and dropped).  Types
            present: box (-> <box>) and mesh.  MuJoCo collides the CONVEX HULL of a mesh, capped at 64 vertices (mesh_graph): that hull is written
            as an ASCII STL in <out_dir>/meshes/ and referenced by absolute path (hull="full": the hull of all mesh_vert, conservative, what
            robots/nero_arm/clearance.py uses).  sphere -> <sphere>, cylinder -> <cylinder>, capsule -> <cylinder> + two <sphere> at +-half-length (URDF has no
            capsule); these three are not in the robot and not exercised.  visual = the same elements as collision.
  inertial  mass / inertia of each MuJoCo body, floor 1e-3 kg (ASSUMED; HPP needs a positive mass; not used by planning).
SRDF
  grippers  left_claw / right_claw at the ee_grasp sites nyu_hold.solve aims with (<side>_arm_ee_grasp on <side>_arm_gripper_base): position and
            quaternion (w x y z) of the site frame in its link; export(grip_shift_m=) moves the position along the gripper_base z axis (the claw-tilt pivot: the tab centre).  clearance 0.02 m: USER 11-27 (HPP pre-grasp offset only; the spike's value).
  disable   every link pair with no MuJoCo-colliding geom pair: parent-child bodies (MuJoCo filterparent), <exclude> pairs, contype / conaffinity
            filtering ((c1 & a2) | (c2 & a1) == 0).  In this model only left-arm vs right-arm pairs stay enabled (the base and lift never collide
            with the arms in MuJoCo).  Added (USER 11-27): arm vs chassis (base, wheels, lift) pairs, see arm_chassis_pairs.
"""
from __future__ import annotations

import pathlib
import re
from contextlib import contextmanager
from itertools import combinations

import numpy as np
import mujoco
from scipy.spatial import ConvexHull

from world_model.v2.robots.nero_arm import config as C
from world_model.v2.robots.nero_arm import gripper as G

SIDES = ("left", "right")
CLAW_CLEARANCE_M = 0.02          # USER 11-27 (SRDF gripper clearance; pre-grasp offset only)
_MIN_MASS = 1e-3                 # ASSUMED: floor for zero-mass bodies (HPP / pinocchio need a positive mass; not used by planning)


# ---------------------------------------------------------------- model
@contextmanager
def _lift_enabled():
    from world_model.v2.backends.scenes import contents as SC
    orig = SC.BV.variant_xml
    SC.BV.variant_xml = lambda *a, **k: orig(*a, **dict(k, lift=True))
    try:
        yield
    finally:
        SC.BV.variant_xml = orig


def compile_model(world):
    """-> MjModel of build_spec(world, base='swerve') with the lift joints (Slider_1, Slider_2) enabled.  The caller supplies the world (backends may
    not import envs; the nominal box_stand world is envs/table_behind/worlds.behind_world("box_stand", 0, nominal=True)[1])."""
    from world_model.v2.backends.scenes import base_scene as BS
    with _lift_enabled():
        return BS.build_spec(world, base="swerve").compile()


# ---------------------------------------------------------------- small maths
def _quat_to_R(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def _R_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def _T(p, R):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def _Tinv(T):
    return _T(-T[:3, :3].T @ T[:3, 3], T[:3, :3].T)


def _rpy(R):
    """URDF rpy (R = Rz(y) Ry(p) Rx(r)) of R; gimbal lock (|p| = 90 deg) takes y = 0.  The base body is pitched 90 deg within 3e-8 rad, where rpy is
    ill-conditioned: verified by reconstruction (max abs error <= 1e-7 rad, ~1e-9 measured)."""
    cp = np.hypot(R[0, 0], R[1, 0])
    p = np.arctan2(-R[2, 0], cp)
    if cp > 1e-9:
        r, y = np.arctan2(R[2, 1], R[2, 2]), np.arctan2(R[1, 0], R[0, 0])
    else:
        y = 0.0
        r = np.arctan2(-R[1, 2], R[1, 1])
    Rr = _rpy_to_R(r, p, y)
    if np.abs(Rr - R).max() > 1e-7:
        raise RuntimeError(f"rpy reconstruction error {np.abs(Rr - R).max():.2e}")
    return r, p, y


def _rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def _f(v):
    return " ".join(repr(float(x)) for x in np.atleast_1d(v))


def _origin(T):
    return f'<origin xyz="{_f(T[:3, 3])}" rpy="{_f(_rpy(T[:3, :3]))}"/>'


# ---------------------------------------------------------------- base frame B
def base_frame(m, d):
    """(c (2,), z_floor, yaw0): rotation centre xy, floor z, heading of B at the XML pose (d mj_forward'ed at qpos0); as base_geometry."""
    P = np.array([d.xanchor[m.joint(f"{n}_steer").id] for n in ("front_left", "back_left", "front_right", "back_right")])
    f = P[[0, 2], :2].mean(0) - P[[1, 3], :2].mean(0)
    return P[:, :2].mean(0), float(m.geom_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")][2]), float(np.arctan2(f[1], f[0]))


def _T_w_fp(c, yaw):
    return _T([c[0], c[1], 0.0], _rpy_to_R(0, 0, yaw))


# ---------------------------------------------------------------- geometry
def _hull(verts):
    h = ConvexHull(verts)
    pts = verts[h.vertices]
    ids = {int(v): i for i, v in enumerate(h.vertices)}
    tris = []
    for s, eq in zip(h.simplices, h.equations):
        a, b, c = verts[s]
        if np.dot(np.cross(b - a, c - a), eq[:3]) < 0:
            s = s[[0, 2, 1]]
        tris.append([ids[int(v)] for v in s])
    return pts, np.array(tris)


def _write_stl(path, pts, tris):
    lines = [f"solid {path.stem}"]
    for t in tris:
        a, b, c = pts[t]
        n = np.cross(b - a, c - a)
        n = n / np.linalg.norm(n)
        lines.append(f"facet normal {_f(n)}\n outer loop")
        lines += [f"  vertex {_f(v)}" for v in (a, b, c)]
        lines.append(" endloop\nendfacet")
    lines.append(f"endsolid {path.stem}")
    path.write_text("\n".join(lines) + "\n")


def _mj_hull_ids(m, me):
    """vertex ids (into the mesh's mesh_vert block) of the convex hull MuJoCo collides with (mesh_graph: [nvert, nface, vert_edgeadr,
    vert_globalid, ...]).  The hull is
    capped at 64 vertices (inscribed in the full vertex hull: 10 % smaller volume on arm link meshes, up to 6 mm closer surfaces)."""
    ga, nv = m.mesh_graphadr[me], m.mesh_graph[m.mesh_graphadr[me]]
    return np.array(m.mesh_graph[ga + 2 + nv:ga + 2 + 2 * nv], int)


def _geom_elements(m, g, mesh_dir, hull="mujoco"):
    """[(shape xml, extra T (4,4) in the geom frame)] of MuJoCo geom g."""
    t, s = int(m.geom_type[g]), m.geom_size[g]
    I4 = np.eye(4)
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return [(f'<box size="{_f(2 * s)}"/>', I4)]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return [(f'<sphere radius="{_f(s[0])}"/>', I4)]
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return [(f'<cylinder radius="{_f(s[0])}" length="{_f(2 * s[1])}"/>', I4)]
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        up = lambda z: _T([0, 0, z], np.eye(3))
        return [(f'<cylinder radius="{_f(s[0])}" length="{_f(2 * s[1])}"/>', I4),
                (f'<sphere radius="{_f(s[0])}"/>', up(s[1])), (f'<sphere radius="{_f(s[0])}"/>', up(-s[1]))]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        me = m.geom_dataid[g]
        v = np.array(m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me] + m.mesh_vertnum[me]], float)
        pts, tris = _hull(v[_mj_hull_ids(m, me)] if hull == "mujoco" else v)
        p = mesh_dir / f"{m.geom(g).name}.stl"
        _write_stl(p, pts, tris)
        return [(f'<mesh filename="{p}"/>', I4)]
    raise NotImplementedError(f"geom type {t} of {m.geom(g).name}")


# ---------------------------------------------------------------- export
def _robot_bodies(m):
    """body ids of the robot subtree (body `base` and its descendants, MuJoCo depth-first order); the nut bodies (no geometry) are dropped."""
    base = m.body("base").id
    out = []
    for b in range(m.nbody):
        a = b
        while a not in (0, base):
            a = m.body_parentid[a]
        if a == base and not m.body(b).name.endswith("_nut"):
            out.append(b)
    return out


def _is_collidable(m, g):
    return bool(m.geom_contype[g] or m.geom_conaffinity[g])


def mj_collides(m, g1, g2):
    """MuJoCo's pair rule on geoms of different bodies: not parent-child, not <exclude>d, and (c1 & a2) | (c2 & a1)."""
    b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
    if b1 == b2:
        return False
    if m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1:
        return False
    sig = (min(b1, b2) << 16) + max(b1, b2)
    if sig in set(int(x) for x in m.exclude_signature):
        return False
    return bool((m.geom_contype[g1] & m.geom_conaffinity[g2]) | (m.geom_contype[g2] & m.geom_conaffinity[g1]))


def _is_arm(m, b):
    return m.body(b).name.startswith(tuple(f"{s}_arm_" for s in SIDES))


def arm_chassis_pairs(m, col_bodies):
    """USER 11-27 ("yes", asked whether HPP should check arm vs base and arm vs lift although MuJoCo does not): every arm body vs every chassis body
    (base, wheels, lift; MuJoCo filters these pairs by contype / conaffinity) is enabled, except parent-child pairs.  No pair touches at the
    nominal hold pose (coal, tests/sim/test_hpp_robot_export.py::test_hold_pose_self_clear).  -> set of (b1, b2), b1 < b2."""
    return {(b1, b2) for b1, b2 in combinations(col_bodies, 2)
            if _is_arm(m, b1) != _is_arm(m, b2) and m.body_parentid[b1] != b2 and m.body_parentid[b2] != b1}


def check_limits(m):
    """assert the MJCF arm joint ranges equal config.URDF_LIMITS (the one source); raises AssertionError otherwise."""
    for side in SIDES:
        for i, n in enumerate(C.joint_names(side)):
            lo, hi = m.jnt_range[m.joint(n).id]
            if not (np.isclose(lo, C.URDF_LIMITS[i, 0], rtol=0, atol=1e-9) and np.isclose(hi, C.URDF_LIMITS[i, 1], rtol=0, atol=1e-9)):
                raise AssertionError(f"{n}: MJCF range ({lo}, {hi}) != config.URDF_LIMITS {C.URDF_LIMITS[i].tolist()}")


def export(out_dir, world, hull="mujoco", claw="closed", pitch_deg=0.0, grip_shift_m=0.0, meshes_dir=None, finger_joints=False):
    """write <out_dir>/robot.urdf, robot.srdf, meshes/*.stl.  -> dict(urdf, srdf, joints, q_map, geoms, links, enabled_pairs, mj_to_hpp,
    hpp_to_mj, base_frame, hold_frac).
    hull: "mujoco" (default) = the hull MuJoCo collides with (mesh_graph, <= 64 vertices); "full" = the hull of all mesh vertices (conservative;
    what robots/nero_arm/clearance.py uses).
    claw: "closed" = both claws at the hold opening (nyu_hold.hold_finger_frac) | "open" = fully open (opening 1.0): the two states of the binary claw (USER 2026-12-14).
    pitch_deg (claw "closed" only; claw-tilt 2026-12-15): the closed opening of a claw tilted by this angle about the object x axis, nyu_hold.hold_opening(pitch=) (MODEL; sign irrelevant).  0 = the
      straight hold opening, exactly as before.
    grip_shift_m: the SRDF gripper frame lies this far further along the approach (the gripper_base z axis) than the ee_grasp site: the gripper frame is then at the TAB CENTRE
      (grip_shift_m = nyu_hold.SHIFT_M, the pivot of the claw tilt, see hpp_scene.export_crate), not at the site.  0 = the site, as before.
    finger_joints (claw tilt, 2026-12-15): the four jaw hinges (<side>_arm_gripper_joint1/2) are exported as REVOLUTE joints (value = the jaw angle theta [rad], closing positive; origin at theta = 0), not as
      fixed links at one opening: ONE robot for every claw state, the server locks the fingers at the opening of the part (open: nyu_gripper.THETA_POLY[0]; closed: nyu_hold hold opening at the solved tilt).
      `claw` and `pitch_deg` are then ignored (hold_frac = None).  The joint range is widened to the open pose (the polynomial's theta(0) is -1e-4 rad, below the MJCF range 0).
    meshes_dir: where the collision hull STLs are written (default <out_dir>/meshes); the hulls do not depend on the claw opening, so the opening variants share one directory.
    joints: movable joint names in HPP q order after the planar root (q = [x, y, cos, sin, *joints]); q_map = {joint: index in q} (+ 'root':
    slice(0, 4), 'nq')."""
    from world_model.v2.backends.carry import nyu_hold as NH
    out = pathlib.Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mesh_dir = out / "meshes" if meshes_dir is None else pathlib.Path(meshes_dir).resolve()
    mesh_dir.mkdir(parents=True, exist_ok=True)
    m = compile_model(world)
    check_limits(m)
    d = mujoco.MjData(m)
    if claw not in ("closed", "open"):
        raise ValueError(f"hpp_export.export: claw {claw!r} is not closed | open")
    if finger_joints:
        hold = None
    elif claw == "open":
        hold = 1.0
    elif float(pitch_deg) == 0.0:
        hold = float(NH.hold_finger_frac())
    else:
        hold = float(NH.hold_opening(pitch=float(pitch_deg))["frac"])
    for s in SIDES:
        G.set_opening(m, d, s, 1.0 if hold is None else hold)                       # qpos0 otherwise: arms 0, lift 0, wheels 0, base at its XML pose
        if hold is None:                                   # finger_joints: the body frames at theta = 0 (the joint origin), the value is the joint's
            for k in (1, 2):
                d.qpos[m.jnt_qposadr[m.joint(f"{s}_arm_gripper_joint{k}").id]] = 0.0
    mujoco.mj_forward(m, d)
    c, fz, yaw0 = base_frame(m, d)
    T_w_fp = _T_w_fp(c, yaw0)
    bodies = _robot_bodies(m)
    base = m.body("base").id
    T_w = {b: _T(d.xpos[b], d.xmat[b].reshape(3, 3)) for b in bodies}
    joints, urdf, geoms, limits = [], [], [], {}
    urdf.append('<link name="footprint"/>')
    for b in bodies:
        name = m.body(b).name
        parent = "footprint" if b == base else m.body(m.body_parentid[b]).name
        T_pc = _Tinv(T_w_fp) @ T_w[b] if b == base else _Tinv(T_w[m.body_parentid[b]]) @ T_w[b]
        js = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b and m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
        jn, jt, ax, lim = f"{name}_fixed", "fixed", "", ""
        if js:
            j = js[0]
            if len(js) > 1 or np.abs(m.jnt_pos[j]).max() > 0:
                raise NotImplementedError(f"{name}: several joints or a joint anchor off the body origin")
            movable = (m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
                       and (m.joint(j).name.startswith(("left_arm_joint", "right_arm_joint", "Slider_"))
                            or (finger_joints and m.joint(j).name.startswith(("left_arm_gripper_joint", "right_arm_gripper_joint")))))
            if movable:
                jn = m.joint(j).name
                if jn.startswith("Slider_"):
                    jn = "lift_" + jn[-1]
                jt = "prismatic" if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else "revolute"
                lo, hi = (float(x) for x in m.jnt_range[j])
                if "gripper_joint" in jn:
                    lo = min(lo, -1e-3)                    # MODEL: the open pose theta(u = 0) = THETA_POLY[0] = -1.03e-4 rad lies below the MJCF range [0, 0.82]
                ax = f'<axis xyz="{_f(m.jnt_axis[j])}"/>'
                lim = f'<limit lower="{_f(lo)}" upper="{_f(hi)}" effort="{_f(C.URDF_EFFORT)}" velocity="{_f(C.URDF_VEL)}"/>'
                joints.append(jn)
                limits[jn] = (lo, hi)
        urdf.append(f'<joint name="{jn}" type="{jt}"><parent link="{parent}"/><child link="{name}"/>{_origin(T_pc)}{ax}{lim}</joint>')
        mass = max(float(m.body_mass[b]), _MIN_MASS)
        Ri = _quat_to_R(m.body_iquat[b])
        I = Ri @ np.diag(np.maximum(m.body_inertia[b], 1e-9)) @ Ri.T
        ine = (f'<inertial><origin xyz="{_f(m.body_ipos[b])}"/><mass value="{_f(mass)}"/><inertia ixx="{_f(I[0, 0])}" ixy="{_f(I[0, 1])}" '
               f'ixz="{_f(I[0, 2])}" iyy="{_f(I[1, 1])}" iyz="{_f(I[1, 2])}" izz="{_f(I[2, 2])}"/></inertial>')
        cols = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or not _is_collidable(m, g):
                continue
            Tg = _T(m.geom_pos[g], _quat_to_R(m.geom_quat[g]))
            for shape, Te in _geom_elements(m, g, mesh_dir, hull):
                o = _origin(Tg @ Te)
                cols.append(f'<visual>{o}<geometry>{shape}</geometry></visual><collision>{o}<geometry>{shape}</geometry></collision>')
                geoms.append(dict(name=m.geom(g).name, geom_id=g, link=name, index=len(cols) - 1))
        urdf.append(f'<link name="{name}">{ine}{"".join(cols)}</link>')
    urdf_txt = '<?xml version="1.0"?>\n<robot name="yor_nero">\n' + "\n".join(urdf) + "\n</robot>\n"
    (out / "robot.urdf").write_text(urdf_txt)

    # ---- SRDF
    links = [m.body(b).name for b in bodies]
    col_bodies = sorted({int(m.geom_bodyid[g["geom_id"]]) for g in geoms})
    enabled = set()
    for b1, b2 in combinations(col_bodies, 2):
        if any(mj_collides(m, g1, g2) for g1 in range(m.ngeom) if m.geom_bodyid[g1] == b1 and _is_collidable(m, g1)
               for g2 in range(m.ngeom) if m.geom_bodyid[g2] == b2 and _is_collidable(m, g2)):
            enabled.add((b1, b2))
    chassis_extra = arm_chassis_pairs(m, col_bodies)
    enabled |= chassis_extra
    srdf = ['<?xml version="1.0"?>', '<robot name="yor_nero">']
    for s in SIDES:
        site = m.site(f"{s}_arm_ee_grasp")
        q = _R_to_quat(_quat_to_R(m.site_quat[site.id]))
        body = m.body(m.site_bodyid[site.id]).name
        pos = np.array(m.site_pos[site.id], float)
        if float(grip_shift_m) != 0.0:
            if not body.endswith("gripper_base"):
                raise NotImplementedError(f"{s}_arm_ee_grasp is on {body}, not a gripper_base: the approach axis (its z) is not known")
            pos = pos + float(grip_shift_m) * np.array([0.0, 0.0, 1.0])       # MODEL: gripper_base z = the approach (hpp_scene.tab_handles), the site lies SHIFT_M outside the tab centre along -approach
        srdf.append(f'<gripper name="{s}_claw" clearance="{_f(CLAW_CLEARANCE_M)}"><position>{_f(pos)} {_f(q)}</position>'
                    f'<link name="{m.body(m.site_bodyid[site.id]).name}"/></gripper>')
    for b1, b2 in combinations(col_bodies, 2):
        if (b1, b2) not in enabled:
            srdf.append(f'<disable_collisions link1="{m.body(b1).name}" link2="{m.body(b2).name}" reason="MuJoCo"/>')
    srdf.append("</robot>")
    (out / "robot.srdf").write_text("\n".join(srdf) + "\n")

    q_map = {n: 4 + i for i, n in enumerate(joints)}
    q_map.update(root=slice(0, 4), nq=4 + len(joints))
    T_fp_base = _Tinv(T_w_fp) @ T_w[base]
    mj_adr = {n: int(m.jnt_qposadr[m.joint(("Slider_" + n[-1]) if n.startswith("lift_") else n).id]) for n in joints}

    def mj_to_hpp(qpos):
        """MuJoCo qpos (m.nq,) -> HPP q (4 + len(joints),): the base freejoint pose gives the planar pose of B."""
        adr = int(m.jnt_qposadr[m.joint("floating_base").id])
        T_w_B = _T(qpos[adr:adr + 3], _quat_to_R(qpos[adr + 3:adr + 7])) @ _Tinv(T_fp_base)     # = the footprint frame (pose of B, z = 0)
        yaw = float(np.arctan2(T_w_B[1, 0], T_w_B[0, 0]))
        q = np.zeros(q_map["nq"])
        q[:4] = (T_w_B[0, 3], T_w_B[1, 3], np.cos(yaw), np.sin(yaw))
        for n, i in q_map.items():
            if n in mj_adr:
                q[i] = qpos[mj_adr[n]]
        return q

    def hpp_to_mj(q, qpos=None):
        """HPP q -> MuJoCo qpos (m.nq,) (entries not in q, e.g. the gripper joints, keep `qpos` or the model's qpos0 with the hold opening)."""
        out_q = (d.qpos.copy() if qpos is None else np.array(qpos, float))
        adr = int(m.jnt_qposadr[m.joint("floating_base").id])
        T = _T_w_fp_xy(q[0], q[1], np.arctan2(q[3], q[2])) @ T_fp_base
        out_q[adr:adr + 3] = T[:3, 3]
        out_q[adr + 3:adr + 7] = _R_to_quat(T[:3, :3])
        for n, a in mj_adr.items():
            out_q[a] = q[q_map[n]]
        return out_q

    return dict(urdf=str(out / "robot.urdf"), srdf=str(out / "robot.srdf"), joints=joints, q_map=q_map, geoms=geoms, links=links,
                enabled_pairs=sorted((m.body(a).name, m.body(b).name) for a, b in enabled), mj_to_hpp=mj_to_hpp, hpp_to_mj=hpp_to_mj,
                base_frame=dict(centre_xy=c.tolist(), z_floor=fz, yaw0=yaw0), hold_frac=hold, limits=limits, model=m)


def _T_w_fp_xy(x, y, yaw):
    return _T_w_fp((x, y), yaw)
