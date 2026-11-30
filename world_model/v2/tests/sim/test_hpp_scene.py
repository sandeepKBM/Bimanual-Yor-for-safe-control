"""test_hpp_scene.py -- H2: the scene files exported by backends/hpp_scene.py (env boxes, crate + handles, start / goal) agree with the compiled
  MuJoCo scene
and load in HPP.  SIMULATION ONLY (compiles scenes; no network).

GROW_M = 0.003 m is the grow_m of the tests (ASSUMED test value): at the nominal hold pose left_arm_link4 stands 5.66 mm (coal, real box) from the
  pan table edge, and
a box grown by g is g * sqrt(2) closer at an edge, so the nominal hold is REFUSED by the grown scene for g >= ~5 mm (test_grown_scene_refuses_5mm
  prints it).

Checks (pass thresholds are ASSUMED, chosen here)
  handles   at hold_q, each gripper frame (pinocchio FK of the exported robot URDF at the exported start q, SRDF gripper frame) equals its handle
    frame (exported crate
            pose x SRDF handle frame): <= 1e-6 m / 1e-6 rad.   nominal world; drawn worlds 0..4 where nyu_hold.hold_pose succeeds (GraspUnreachable
              is reported).
  boxes     every exported box of env.urdf (parsed back from the file) equals its MuJoCo geom: centre / rotation / half-size + grow_m <= 1e-9.
  grow      coal distance robot geoms -> real box minus -> grown box: d_real - d_grown >= grow_m always (containment); == grow_m for face-closest
    pairs (a synthetic
            probe straight above a top face: exact to 1e-9; over the robot pairs the maximum excess is printed).
  HPP       robot + env + crate in one pyhpp Device + ConstraintGraphFactory graph (planners/hpp/load_scene_check.py): start config valid, "both
    grasped" residual <= 1e-4.
  SET       the same exports from geom_world.compose(gw) of a GeometrySet built from the truth boxes (err 2 mm) of the nominal world: handles
    exact; the start config is NOT
            collision-free (finger vs the 3 mm raised, 1 mm larger grown crate), reported.
"""
import json
import pathlib
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import mujoco
import pinocchio as pin
import coal

from world_model.v2.planners.hpp import HPP_PYTHON
from world_model.v2.backends import hpp_export as HE
from world_model.v2.backends import hpp_scene as HS
from world_model.v2.backends import base_sweep as BSW
from world_model.v2.envs.table_behind.worlds import behind_world

GROW_M = 0.003                    # ASSUMED (USER 2026-11-29) test value (see the module doc)
TOL_HANDLE_POS, TOL_HANDLE_ROT = 1e-6, 1e-6          # ASSUMED (USER 2026-11-29)
TOL_BOX = 1e-9                                       # ASSUMED (USER 2026-11-29)
TOL_RESID = 1e-4                                     # ASSUMED (USER 2026-11-29)
CHECK = str(pathlib.Path(__file__).resolve().parents[2] / "planners/hpp/load_scene_check.py")


def _rot_err(R1, R2):
    E = R1.T @ R2
    v = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    return float(np.arctan2(np.linalg.norm(v), 0.5 * (np.trace(E) - 1.0)))


def _pose_T(p7):
    T = np.eye(4)
    T[:3, :3] = pin.Quaternion(p7[6], p7[3], p7[4], p7[5]).toRotationMatrix()     # (w, x, y, z); p7 = xyz + qx qy qz qw
    T[:3, 3] = p7[:3]
    return T


def _srdf_frames(path, tag):
    """{name: (link, T (4,4))} of the <gripper> or <handle> elements (position = xyz + quaternion w x y z)."""
    out = {}
    for e in ET.parse(path).getroot().iter(tag):
        v = [float(t) for t in e.find("position").text.split()]
        out[e.get("name")] = (e.find("link").get("name"), HE._T(v[:3], HE._quat_to_R(v[3:7])))
    return out


def handle_errors(r):
    """(max pos error, max rot error) between the gripper frames (robot URDF FK at r['start']['q_hpp']) and the handle frames (crate pose x
      handle)."""
    ex = r["robot"]
    model = pin.buildModelFromUrdf(ex["urdf"], pin.JointModelPlanar())
    data = model.createData()
    q = np.asarray(r["start"]["q_hpp"])
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    grip = _srdf_frames(ex["srdf"], "gripper")
    hand = _srdf_frames(r["crate"]["srdf"], "handle")
    T_obj = _pose_T(r["start"]["crate_pose"])
    ep, er = 0.0, 0.0
    for s in HE.SIDES:
        link, Tg = grip[f"{s}_claw"]
        fid = model.getFrameId(link)
        T_l = data.oMf[fid]
        Tw = HE._T(T_l.translation, T_l.rotation) @ Tg
        Th = T_obj @ hand[f"tab_{s}"][1]
        ep, er = max(ep, float(np.linalg.norm(Tw[:3, 3] - Th[:3, 3]))), max(er, _rot_err(Tw[:3, :3], Th[:3, :3]))
    return ep, er


def run_hpp_check(r):
    out = subprocess.run([HPP_PYTHON, CHECK, r["problem_json"]], capture_output=True, text=True, timeout=600,
                         env={"PATH": "/usr/bin:/bin", "BIMANUAL_NO_NETWORK": "1"})
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def nom(tmp_path_factory):
    w = behind_world("box_bookcase", 0, nominal=True)[1]
    m = BSW._episode(w).m
    r = HS.export_world(tmp_path_factory.mktemp("hpp_scene"), m, w, BSW.hold_q(w), GROW_M, grow_mode="inflate")
    return dict(w=w, m=m, r=r)


def test_handles_equal_gripper_frames(nom):
    ep, er = handle_errors(nom["r"])
    print(f"\nnominal world: handle vs gripper frame, max position error {ep:.3e} m, max rotation error {er:.3e} rad")
    assert ep <= TOL_HANDLE_POS and er <= TOL_HANDLE_ROT
    assert set(nom["r"]["crate"]["handles"]) == {"tab_left", "tab_right"} and nom["r"]["crate"]["left_out"] == ["contents"]


def test_exported_boxes_equal_mujoco(nom):
    m = nom["m"]
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    root = ET.parse(nom["r"]["env"]["urdf"]).getroot()
    pos = {j.get("name")[:-4]: j for j in root.iter("joint") if j.get("name").endswith("_fix")}
    worst, n = 0.0, 0
    static = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == 0 and (m.geom_contype[g] or m.geom_conaffinity[g])]
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in static]
    assert sorted(pos) == sorted(names) and len(names) == 11, (sorted(pos), names)
    for g, nm in zip(static, names):
        o = pos[nm].find("origin")
        c = np.array(o.get("xyz").split(), float)
        R = HE._rpy_to_R(*[float(v) for v in o.get("rpy").split()])
        link = next(l for l in root.iter("link") if l.get("name") == nm)
        size = np.array(link.find("collision/geometry/box").get("size").split(), float)
        if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_PLANE:                  # the floor: top FLOOR_RELIEF_M below the plane, not grown
            assert abs((c[2] + size[2] / 2) - (d.geom_xpos[g][2] - HS.FLOOR_RELIEF_M)) <= TOL_BOX and np.allclose(size[:2],
                    2 * np.array(HS.FLOOR_HALF_M))
            continue
        e = max(np.abs(c - d.geom_xpos[g]).max(), np.abs(R - d.geom_xmat[g].reshape(3, 3)).max(), np.abs(size / 2 - (m.geom_size[g] + GROW_M)).max())
        worst, n = max(worst, float(e)), n + 1
    print(f"\nboxes: {len(names)} exported ({', '.join(names)}); {n} boxes compared, max |centre|, |rotation|, |half + grow| error {worst:.3e}")
    assert worst <= TOL_BOX


def _coal_boxes(nom):
    m = nom["m"]
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    out = []
    for b in HS.env_boxes(m, GROW_M):
        if b["is_floor"]:
            continue
        T = b["T"]
        out.append((b["name"], coal.Box(*(2 * b["real_half"])), coal.Box(*(2 * b["half"])), coal.Transform3s(T[:3, :3], T[:3, 3])))
    return out


def test_grow_distance(nom):
    """boxes only: d(X, real) - d(X, grown) >= grow_m (the grown box contains the Minkowski sum); equal where the closest point is on a face
      interior."""
    req, res = coal.DistanceRequest(), coal.DistanceResult()
    boxes = _coal_boxes(nom)

    def dist(g1, t1, g2, t2):
        res.clear()
        coal.distance(g1, t1, g2, t2, req, res)
        return float(res.min_distance)
    # synthetic face probe: a small box 5 cm straight above the top face centre of every box (the closest point is a face-interior point)
    worst_probe = 0.0
    for nm, real, grown, T in boxes:
        top = T.getTranslation() + T.getRotation() @ np.array([0, 0, real.halfSide[2] + 0.05 + 0.01])
        probe, Tp = coal.Box(0.02, 0.02, 0.02), coal.Transform3s(T.getRotation(), top)
        worst_probe = max(worst_probe, abs(dist(probe, Tp, real, T) - dist(probe, Tp, grown, T) - GROW_M))
    # robot geoms at the exported start configuration
    ex = nom["r"]["robot"]
    model = pin.buildModelFromUrdf(ex["urdf"], pin.JointModelPlanar())
    gm = pin.buildGeomFromUrdf(model, ex["urdf"], pin.GeometryType.COLLISION)
    data, gdata = model.createData(), pin.GeometryData(gm)
    q = np.asarray(nom["r"]["start"]["q_hpp"])
    pin.forwardKinematics(model, data, q)
    pin.updateGeometryPlacements(model, data, gm, gdata, q)
    n, n_eq, min_gap, max_excess = 0, 0, np.inf, 0.0
    for i, go in enumerate(gm.geometryObjects):
        Tg = coal.Transform3s(gdata.oMg[i].rotation, gdata.oMg[i].translation)
        for nm, real, grown, T in boxes:
            dr = dist(go.geometry, Tg, real, T)
            if dr > 0.15:
                continue
            dg = dist(go.geometry, Tg, grown, T)
            gap = dr - dg
            n += 1
            min_gap, max_excess = min(min_gap, gap), max(max_excess, gap - GROW_M)
            n_eq += int(abs(gap - GROW_M) <= 1e-6)
    print(f"\ngrow: face probe |d_real - d_grown - grow| max {worst_probe:.2e} over {len(boxes)} boxes; "
          f"robot geoms vs boxes within 0.15 m: {n} pairs, min (d_real - d_grown) "
          f"{min_gap:.6f} (grow {GROW_M}), {n_eq} pairs exact to 1e-6, max excess over grow {max_excess:.4f} m (edge / corner closest points)")
    assert worst_probe <= TOL_BOX and n > 0 and min_gap >= GROW_M - 1e-9


def test_goal_pose(nom):
    r, w = nom["r"], nom["w"]
    g = r["goal"]["goal"]
    p7 = r["goal"]["crate_pose"]
    sup = BSW.supports(w)["bookcase_l1"]
    (cx, cy), (hx, hy), yaw = sup["centre"], sup["half"], sup["yaw"]
    u = np.array([p7[0] - cx, p7[1] - cy]) @ np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]]).T
    T0, T1 = _pose_T(r["start"]["crate_pose"]), _pose_T(p7)
    dl = g["heading"] - BSW.start_pose(w)[2]
    print(f"\ngoal crate xy {p7[:2]} in the goal support frame {u.round(4)} (support half {hx}, {hy}); "
          f"z {p7[2]:.4f} (support top {sup['top']}); turn dl {dl:.4f} rad")
    assert np.allclose(p7[:2], g["goal_xy"]) and abs(u[0]) <= hx and abs(u[1]) <= hy
    assert abs((p7[2] - sup["top"]) - (r["start"]["crate_pose"][2] - BSW.supports(w)["counter"]["top"])) <= 1e-12
    assert _rot_err(T0[:3, :3], T1[:3, :3]) == pytest.approx(abs(dl), abs=1e-9) or abs(abs(dl) - np.pi) < 1e-6


def test_hpp_loads_all_three(nom):
    j = run_hpp_check(nom["r"])
    print(f"\nHPP (nominal, TRUTH): config_size {j['config_size']}, valid {j['valid']} {j['report']!r}, state {j['state']}, "
          f"residual max {j['residual_max']:.3e} "
          f"(norm {j['residual_norm']:.3e}), crate-support min distance {j['crate_support_min_dist']:.2e} m, grippers {j['grippers']}")
    assert j["valid"], j["report"]
    assert j["residual_max"] <= TOL_RESID and j["applied_ok"] and j["crate_support_min_dist"] >= 0.0
    assert j["grippers"] == ["robot/left_claw", "robot/right_claw"] and len(j["state"]) == 1


def test_grown_scene_refuses_5mm(nom, tmp_path):
    """not a pass / fail of the export: reports what grow_m = CLEARANCE_MIN (5 mm) does to the nominal hold."""
    from world_model.v2.robots.nero_arm.clearance import CLEARANCE_MIN
    r = HS.export_world(tmp_path, nom["m"], nom["w"], BSW.hold_q(nom["w"]), CLEARANCE_MIN, grow_mode="inflate")
    j = run_hpp_check(r)
    print(f"\ngrow_m = CLEARANCE_MIN = {CLEARANCE_MIN} m: start config valid {j['valid']} ({j['report']!r})")


@pytest.mark.parametrize("i", range(5))
def test_drawn_worlds(i, tmp_path):
    from world_model.v2.backends.carry import nyu_hold as NH
    w = behind_world("box_bookcase", i)[1]
    m = BSW._episode(w).m
    env = HS.export_env(tmp_path / "env", m, GROW_M, grow_mode="inflate")
    assert pathlib.Path(env).exists() and len(list(ET.parse(env).getroot().iter("joint"))) == 11
    try:
        hq = BSW.hold_q(w)
    except NH.GraspUnreachable as e:
        print(f"\ndrawn world {i}: GraspUnreachable ({str(e)[:100]}); env exported, handles not checked")
        return
    r = HS.export_world(tmp_path / "w", m, w, hq, GROW_M, grow_mode="inflate")
    ep, er = handle_errors(r)
    print(f"\ndrawn world {i}: handle vs gripper max position error {ep:.3e} m, rotation {er:.3e} rad; "
          f"start crate {np.round(r['start']['crate_pose'][:3], 4)}, "
          f"goal crate {np.round(r['goal']['crate_pose'][:3], 4)}")
    assert ep <= TOL_HANDLE_POS and er <= TOL_HANDLE_ROT


def _truth_set(m, crate_world):
    """a GeometrySet of the truth boxes of the compiled scene `m` (err 2 mm, source MODEL fixture) for the SET path."""
    from world_model.v2.core import geometry as G
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    gs = G.GeometrySet()
    err = 0.002

    def add(name, kind, roles, vals):
        gs.add_entity(name, kind, roles)
        for f, v in vals.items():
            gs.add_reading(name, f, G.Reading("measure_box", float(v), err if f != "yaw" else 0.0, "sampled", "test fixture from the truth boxes",
                    10))
    for g in range(m.ngeom):
        if m.body_rootid[m.geom_bodyid[g]] != 0 or not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        R = d.geom_xmat[g].reshape(3, 3)
        roles = ("start_support",) if nm == "counter" else ("goal_support",) if nm == HS.goal_geom_name(m) else ()
        kind = "support" if roles else "obstacle"
        add(nm, kind, roles, dict(cx=d.geom_xpos[g][0], cy=d.geom_xpos[g][1], cz=d.geom_xpos[g][2], sx=2 * m.geom_size[g][0],
                sy=2 * m.geom_size[g][1],
                                  sz=2 * m.geom_size[g][2], yaw=np.arctan2(R[1, 0], R[0, 0])))
    bo = crate_world.box_outer
    add("crate", "object", ("carried",), dict(cx=crate_world.obj_xy[0], cy=crate_world.obj_xy[1], cz=m.body_pos[m.body("obj").id][2] + bo[2] / 2,
            sx=bo[0], sy=bo[1], sz=bo[2],
                                              yaw=crate_world.obj_yaw))
    return gs


def test_set_source(nom, tmp_path):
    from world_model.v2.backends import geom_world as GW
    w = nom["w"]
    gs = _truth_set(nom["m"], w)
    gw = GW.GeomWorld(gs, "box_bookcase", base_world=w)
    pm = GW.compose(gw)
    pw = GW.point_world(gw)
    r = HS.export_world(tmp_path, pm, pw, GW.hold_q(gw), GROW_M, grow_mode="inflate")
    ep, er = handle_errors(r)
    j = run_hpp_check(r)
    rt = nom["r"]
    print(f"\nSET source: handle vs gripper max position error {ep:.3e} m, rotation {er:.3e} rad; "
          f"HPP valid {j['valid']} {j['report']!r}, residual max {j['residual_max']:.3e}; "
          f"crate start {np.round(r['start']['crate_pose'][:3], 4)} (truth {np.round(rt['start']['crate_pose'][:3], 4)}), "
          f"goal {np.round(r['goal']['crate_pose'][:3], 4)} "
          f"(truth {np.round(rt['goal']['crate_pose'][:3], 4)})")
    assert ep <= TOL_HANDLE_POS and er <= TOL_HANDLE_ROT
    assert j["residual_max"] <= TOL_RESID and j["applied_ok"]
    # KNOWN GAP (reported, not loosened): the grown scene's crate sits 3 mm higher than the point crate the hold_q was solved on (and 1 mm larger),
    # the finger-tab clearance of
    # the truth hold is 1.3 mm (coal), so the fixed grasp penetrates by ~1.7 mm: the only collision allowed here is finger vs crate.
    assert j["valid"] or "crate/obj" in j["report"], j["report"]
