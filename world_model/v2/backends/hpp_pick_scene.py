"""backends/hpp_pick_scene.py -- the HPP obstacle scene of a teleop pick (house / office): every collidable non-robot geom of the compiled teleop model inside a CROP BOX around the robot and the target,
as fixed links of one env URDF.  SIMULATION ONLY.  Main env (mujoco, numpy; no pinocchio / HPP import).  H2 of the HPP plan.

Shapes (what and why)
  box geom        -> <box> of the geom's own half sizes (exact).
  every other     -> the CONVEX HULL of the geom's collision points as an ASCII STL (hpp_export._hull / _write_stl): mesh = the hull of all its vertices (robots/nero_arm/clearance._hull_pts, the
                     shape the pick planner's clearance backend (backends/pick_clearance.hull_pts) measures; MuJoCo collides with a hull of at most 64 vertices of the same mesh, inside it);
                     cylinder = its hull; sphere / capsule = the circumscribed polytope of pick_clearance (vertices on the sphere of radius r / cos 0.15 rad).  A hull, not a bounding box: a bounding
                     box of a chair or a desk mesh would block the arm where the hull does not, and a hull is the shape the clearance rule already uses.  Conservative (contains the geom), never dropped.
  plane geom      -> the floor box of hpp_scene.env_boxes (FLOOR_* constants, USER 11-27).
The target object (found by PickClearance by name / box) is NOT in the env: the server adds it as the analytic estimated box, like plan_pick.  The static geoms the target stands on (PickClearance
`supports`: within support_tol of the box at the start) are listed so the lift leg can exempt them.
Margin: each obstacle link carries swept_m = the planner's clearance rule (robots/nero_arm/clearance.CLEARANCE_MIN via PickCfg.clearance_min_m), the server sets it as the coal swept-sphere radius
(the exact Minkowski sum of the shape and a ball).

Crop box (ASSUMED sizes, raised to the user in the report): the xy rectangle [min, max] of the base start box (start xy +- BASE_BOX_HALF_M) and the target xy, grown by CROP_PAD_M.  z is not cropped.
A geom is exported when its world xy bounding box overlaps the rectangle (any overlap: nothing inside the crop is dropped).  `info` lists the geoms seen, exported and dropped, by kind.  The robot's own chassis / lift geoms (PickClearance.static holds them) are not obstacles here: they are the exported robot.
  BASE_BOX_HALF_M  ASSUMED  how far the base may move from its start in one pick plan (the problem's planar joint bounds)
  CROP_PAD_M       ASSUMED  margin around it: the NERO reach (about 0.6 m, config) + the chassis half length (about 0.35 m), rounded up
"""
from __future__ import annotations

import pathlib

import mujoco
import numpy as np

from world_model.v2.backends import hpp_export as HE
from world_model.v2.backends import hpp_pick_export as PE
from world_model.v2.backends import hpp_scene as HS
from world_model.v2.backends import pick_clearance as PCL

BASE_BOX_HALF_M = 0.5            # ASSUMED (raised to the user): half side of the box the base may move in, around its start xy
CROP_PAD_M = 1.2                 # ASSUMED (raised to the user): the crop rectangle = (base box + target) grown by this


def crop_rect(base_xy, target_xy, base_box_half=BASE_BOX_HALF_M, pad=CROP_PAD_M, reach=0.0):
    """-> (xmin, ymin, xmax, ymax) [m].  The old rectangle (base box + target grown by `pad`), widened so that the base box grown by `reach` (the arm's sampled reach, arm_reach_m) is inside:
    found by tests/sim/test_hpp_pick_scene (2026-12-10): the fixed pad left out geoms within the arm's reach of the base on the side away from the target."""
    b = np.asarray(base_xy, float)
    t = np.asarray(target_xy, float)
    lo = np.minimum(np.minimum(b - base_box_half, t) - pad, b - base_box_half - reach)
    hi = np.maximum(np.maximum(b + base_box_half, t) + pad, b + base_box_half + reach)
    return (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))


def _overlaps(P, crop):
    lo, hi = P[:, :2].min(0), P[:, :2].max(0)
    return not (hi[0] < crop[0] or lo[0] > crop[2] or hi[1] < crop[1] or lo[1] > crop[3])


def export_env(out_dir, pc: "PCL.PickClearance", crop, margin_m):
    """write <out_dir>/env.urdf (+ meshes/) of the geoms of `pc` (its `static` list: every collidable geom that is neither an arm geom nor the target) inside `crop`; -> info dict(urdf, links,
    swept (link -> radius), supports (link names), counts, crop, margin_m).  `pc` = backends.pick_clearance.PickClearance of the snapshot (arms = the two arms, so every non-arm geom is static)."""
    m = pc.m
    out = pathlib.Path(out_dir).resolve()
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    urdf = ['<?xml version="1.0"?>', '<robot name="pick_env">', '<link name="env_root"/>']
    links, swept = [], {}
    cnt = dict(seen=0, exported=0, box=0, hull=0, floor=0, dropped_out_of_crop=0, robot_chassis_skipped=0)
    robot_bodies = set(PE._subtree_bodies(m, m.body(PE.ROOT_BODY).id))
    dropped_xy = []                                                        # xy bounds [xmin, ymin, xmax, ymax] of every geom left out by the crop (tests/sim/test_hpp_pick_scene: nothing within reach is left out)
    kind_of = {}
    support_links = []
    for g in pc.static:
        if int(m.geom_bodyid[g]) in robot_bodies:                          # PickClearance.static holds the chassis / lift geoms (they are obstacles for the ARM there); here they are the robot
            cnt["robot_chassis_skipped"] += 1
            continue
        cnt["seen"] += 1
        if not _overlaps(pc.Ws[g], crop):
            cnt["dropped_out_of_crop"] += 1
            dropped_xy.append([float(v) for v in (*pc.Ws[g][:, :2].min(0), *pc.Ws[g][:, :2].max(0))])
            continue
        name = f"g{g}"
        T = HE._T(pc.d.geom_xpos[g], pc.d.geom_xmat[g].reshape(3, 3))
        t = int(m.geom_type[g])
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            shape, kind = f'<box size="{HE._f(2 * m.geom_size[g][:3])}"/>', "box"
        else:
            P, _ = pc.hp[g]
            pts, tris = HE._hull(np.asarray(P, float))
            p = out / "meshes" / f"{name}.stl"
            HE._write_stl(p, pts, tris)
            shape, kind = f'<mesh filename="{p}"/>', "hull"
        urdf.append(f'<joint name="{name}_fix" type="fixed"><parent link="env_root"/><child link="{name}"/>{HE._origin(T)}</joint>')
        urdf.append(HS._link(name, shape))
        links.append(dict(link=name, geom=g, geom_name=m.geom(g).name or f"g{g}", body=m.body(m.geom_bodyid[g]).name, kind=kind))
        swept[name] = float(margin_m)
        cnt["exported"] += 1
        cnt[kind] += 1
        if g in pc.supports:
            support_links.append(name)
    for g, z in pc.floors:                                               # horizontal floor planes (not in pc.static)
        cnt["seen"] += 1
        half = np.array([HS.FLOOR_HALF_M[0], HS.FLOOR_HALF_M[1], HS.FLOOR_THICK_M / 2])
        T = HE._T([0.0, 0.0, z - HS.FLOOR_RELIEF_M - half[2]], np.eye(3))
        name = f"floor{g}"
        urdf.append(f'<joint name="{name}_fix" type="fixed"><parent link="env_root"/><child link="{name}"/>{HE._origin(T)}</joint>')
        urdf.append(HS._box_link(name, half))
        links.append(dict(link=name, geom=g, geom_name=m.geom(g).name or f"g{g}", body="world", kind="floor"))
        cnt["exported"] += 1
        cnt["floor"] += 1
        # the floor is exported at 0 margin (hpp_scene: the wheels touch it); the planner's clearance rule measures arm geoms vs it through PickClearance.floors (signed z), checked after planning
    urdf.append("</robot>")
    (out / "env.urdf").write_text("\n".join(urdf) + "\n")
    (out / "env.srdf").write_text('<?xml version="1.0"?>\n<robot name="pick_env">\n</robot>\n')
    return dict(urdf=str(out / "env.urdf"), srdf=str(out / "env.srdf"), links=links, swept=swept, supports=support_links, counts=cnt, dropped_xy=dropped_xy, crop=list(crop), margin_m=float(margin_m))


def arm_reach_sampled_m(m, d, arm, n=400, seed=0):
    """MODEL: the largest horizontal distance [m] from the base root (yor_root) of any collision geom of `arm` (+ the geom's bounding radius), over n joint vectors drawn uniformly inside the arm's
    joint ranges (the lift and the other arm as in `d`).  A sampled lower bound of the true reach, with the geom radius added; used by tests/sim/test_hpp_pick_scene (crop pad: nothing within
    base box + reach of the start base is left out of the crop)."""
    rng = np.random.default_rng(seed)
    jids = [m.joint(f"{arm}_arm_joint{i}").id for i in range(1, 8)]
    sub = set(PE._subtree_bodies(m, int(m.jnt_bodyid[jids[0]])))
    gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub and (m.geom_contype[g] or m.geom_conaffinity[g])]
    dd = mujoco.MjData(m)
    mujoco.mj_copyData(dd, m, d)
    root = dd.xpos[m.body(PE.ROOT_BODY).id][:2].copy()
    best = 0.0
    for _ in range(n):
        for j in jids:
            lo, hi = m.jnt_range[j]
            dd.qpos[m.jnt_qposadr[j]] = rng.uniform(lo, hi)
        mujoco.mj_kinematics(m, dd)
        r = np.hypot(*(dd.geom_xpos[gs, :2] - root).T) + m.geom_rbound[gs]
        best = max(best, float(r.max()))
    return best


def arm_reach_m(m, d, arm):
    """MODEL (link-length sum, an UPPER bound): the largest distance [m] a collision geom of `arm` can be from the base root (yor_root) = the sum of the body offsets along the kinematic chain from the root to
    the geom (+ the geom's own offset + its bounding radius + the full stroke of every slide joint on the way).  Horizontal reach <= this path length.  Replaces the sampled lower bound
    (arm_reach_sampled_m) for the crop (review 2026-12-10)."""
    root = m.body(PE.ROOT_BODY).id
    first = int(m.jnt_bodyid[m.joint(f"{arm}_arm_joint1").id])
    sub = set(PE._subtree_bodies(m, first))
    stroke = {}
    for j in range(m.njnt):
        if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_SLIDE):
            lo, hi = m.jnt_range[j]
            stroke[int(m.jnt_bodyid[j])] = stroke.get(int(m.jnt_bodyid[j]), 0.0) + float(hi - lo)
    L = {}

    def length(b):
        if b == root:
            return 0.0
        if b not in L:
            L[b] = length(int(m.body_parentid[b])) + float(np.linalg.norm(m.body_pos[b])) + stroke.get(b, 0.0)
        return L[b]
    best = 0.0
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b in sub and (m.geom_contype[g] or m.geom_conaffinity[g]):
            best = max(best, length(b) + float(np.linalg.norm(m.geom_pos[g])) + float(m.geom_rbound[g]))
    return best


def arm_joint_levers_m(m, d, arm):
    """MODEL (link-length sums, upper bounds): for each joint j = 1..7 of `arm`, the largest distance [m] of a collision geom below joint j's body from that body = the sum of body offsets along the chain + the geom's own
    offset + its bounding radius.  A rotation of joint j by delta moves any point of the arm beyond it by at most L_j * delta."""
    out = []
    for j in range(1, 8):
        bj = int(m.jnt_bodyid[m.joint(f"{arm}_arm_joint{j}").id])
        sub = set(PE._subtree_bodies(m, bj))
        L = {bj: 0.0}

        def length(b):
            if b not in L:
                L[b] = length(int(m.body_parentid[b])) + float(np.linalg.norm(m.body_pos[b]))
            return L[b]
        best = 0.0
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b in sub and (m.geom_contype[g] or m.geom_conaffinity[g]):
                best = max(best, length(b) + float(np.linalg.norm(m.geom_pos[g])) + float(m.geom_rbound[g]))
        out.append(best)
    return out
