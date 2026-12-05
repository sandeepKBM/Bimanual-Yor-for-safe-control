"""test_hpp_robot_export.py -- H1: the URDF / SRDF exported by backends/hpp_export.py agree with the compiled MuJoCo swerve scene.  SIMULATION
ONLY (compiles the scene).

Checks (all bounds are pass thresholds chosen here, ASSUMED; the measured maxima are printed with -s)
  FK        1000 random configs (seed 0) inside the joint limits: pinocchio (exported URDF, planar root) vs mujoco mj_kinematics (base freejoint
            moved by the SE(2) displacement of the planar pose, as backends/base_sweep.py does): both claw grasp-site frames and every exported
            collision geom frame, position <= 1e-6 m, rotation <= 1e-6 rad.
  limits    MJCF joint ranges == URDF (pinocchio) limits == robots/nero_arm/config.URDF_LIMITS (arms); the lift stages 0..0.208 m.
  distance  200 random configs, ONE fixed box obstacle near the arms: coal distance (pinocchio geometry of the exported URDF) vs mujoco
            mj_geomDistance on the same robot-geom / box pairs, pairs within 0.2 m, |delta d| <= 1 mm.  Where mj_geomDistance reads 0.0 but coal
            reads separated, exact GJK on MuJoCo's hull is the reference; where coal reads penetration, MuJoCo must read <= 1 mm.
  HPP       the files load in HPP (subprocess planners.hpp.HPP_PYTHON, planners/hpp/load_check.py): joint count and the two gripper names.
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
from world_model.v2.backends import hpp_export as RE
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.robots.nero_arm import config as C
from world_model.v2.robots.nero_arm import gripper as G

POS_TOL, ROT_TOL = 1e-6, 1e-6     # ASSUMED (USER 2026-11-29) pass thresholds (m, rad)
DIST_TOL, DIST_NEAR = 1e-3, 0.2   # ASSUMED (USER 2026-11-29) (m)
N_FK, N_DIST = 1000, 200


@pytest.fixture(scope="module")
def exp(tmp_path_factory):
    return RE.export(tmp_path_factory.mktemp("hpp_export"), behind_world("box_bookcase", 0, nominal=True)[1])


def _rand_q(rng, r, base=True):
    """(x, y, yaw, lift (2,), qL (7,), qR (7,)) uniform inside the limits."""
    lim = C.URDF_LIMITS
    bf = r["base_frame"]
    x, y, yaw = (rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-np.pi, np.pi)) if base else (*bf["centre_xy"], bf["yaw0"])
    return x, y, yaw, rng.uniform(0, 0.208, 2), rng.uniform(lim[:, 0], lim[:, 1]), rng.uniform(lim[:, 0], lim[:, 1])


def _pin_q(r, x, y, yaw, lift, qL, qR):
    q = np.zeros(r["q_map"]["nq"])
    q[:4] = (x, y, np.cos(yaw), np.sin(yaw))
    vals = dict(lift_1=lift[0], lift_2=lift[1])
    vals.update({f"left_arm_joint{i + 1}": qL[i] for i in range(7)})
    vals.update({f"right_arm_joint{i + 1}": qR[i] for i in range(7)})
    for n, v in vals.items():
        q[r["q_map"][n]] = v
    return q


def _mj_data(r, x, y, yaw, lift, qL, qR):
    """MuJoCo data of the config; the base freejoint moved by the SE(2) displacement (c, yaw0) -> (x, y, yaw) (not the exporter's frames)."""
    m = r["model"]
    d = mujoco.MjData(m)
    for s in RE.SIDES:
        G.set_opening(m, d, s, r["hold_frac"])
    for n, v in dict(Slider_1=lift[0], Slider_2=lift[1]).items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    for side, q in (("left", qL), ("right", qR)):
        for i, n in enumerate(C.joint_names(side)):
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = q[i]
    a = m.jnt_qposadr[m.joint("floating_base").id]
    c, yaw0 = np.array(r["base_frame"]["centre_xy"]), r["base_frame"]["yaw0"]
    dy = yaw - yaw0
    Rz = np.array([[np.cos(dy), -np.sin(dy)], [np.sin(dy), np.cos(dy)]])
    d.qpos[a:a + 2] = np.array([x, y]) + Rz @ (d.qpos[a:a + 2] - c)
    qz = np.array([np.cos(dy / 2), 0, 0, np.sin(dy / 2)])
    qn = np.zeros(4)
    mujoco.mju_mulQuat(qn, qz, d.qpos[a + 3:a + 7].copy())
    d.qpos[a + 3:a + 7] = qn
    mujoco.mj_kinematics(m, d)
    return d


def _rot_err(R1, R2):
    E = R1.T @ R2
    v = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    return float(np.arctan2(np.linalg.norm(v), 0.5 * (np.trace(E) - 1.0)))


def _srdf_grippers(path):
    out = {}
    for g in ET.parse(path).getroot().iter("gripper"):
        v = [float(t) for t in g.find("position").text.split()]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.array(v[3:7]))                      # SRDF quaternion order: w x y z
        out[g.get("name")] = (g.find("link").get("name"), v[:3], R.reshape(3, 3))
    return out


def _pin(exp):
    model = pin.buildModelFromUrdf(exp["urdf"], pin.JointModelPlanar())
    gm = pin.buildGeomFromUrdf(model, exp["urdf"], pin.GeometryType.COLLISION)
    return model, gm


def test_fk_matches_mujoco(exp):
    model, gm = _pin(exp)
    data, gdata = model.createData(), pin.GeometryData(gm)
    assert list(model.names)[2:] == exp["joints"]
    for n in exp["joints"]:
        assert model.joints[model.getJointId(n)].idx_q == exp["q_map"][n]
    assert model.nq == exp["q_map"]["nq"]
    grip = _srdf_grippers(exp["srdf"])
    assert sorted(grip) == ["left_claw", "right_claw"]
    gid = {g["name"] + f"#{g['index']}": gm.getGeometryId(f"{g['link']}_{g['index']}") for g in exp["geoms"]}
    m = exp["model"]
    rng = np.random.default_rng(0)
    e_pos_site = e_rot_site = e_pos_geom = e_rot_geom = e_rt = 0.0
    for _ in range(N_FK):
        cfg = _rand_q(rng, exp)
        q = _pin_q(exp, *cfg)
        d = _mj_data(exp, *cfg)
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        pin.updateGeometryPlacements(model, data, gm, gdata, q)
        for side in RE.SIDES:
            link, p, R = grip[f"{side}_claw"]
            T = data.oMf[model.getFrameId(link)]
            pw, Rw = T.translation + T.rotation @ np.array(p), T.rotation @ R
            s = m.site(f"{side}_arm_ee_grasp").id
            e_pos_site = max(e_pos_site, float(np.linalg.norm(pw - d.site_xpos[s])))
            e_rot_site = max(e_rot_site, _rot_err(Rw, d.site_xmat[s].reshape(3, 3)))
        for g in exp["geoms"]:
            T = gdata.oMg[gid[g["name"] + f"#{g['index']}"]]
            e_pos_geom = max(e_pos_geom, float(np.linalg.norm(T.translation - d.geom_xpos[g["geom_id"]])))
            e_rot_geom = max(e_rot_geom, _rot_err(T.rotation, d.geom_xmat[g["geom_id"]].reshape(3, 3)))
        qr, qb = exp["mj_to_hpp"](d.qpos), exp["hpp_to_mj"](q)                  # mapping round trip (quaternions compared up to sign)
        e_rt = max(e_rt, float(np.abs(qr - q).max()), float(np.abs(qb[:3] - d.qpos[:3]).max()),
                   min(float(np.abs(qb[3:7] - d.qpos[3:7]).max()), float(np.abs(qb[3:7] + d.qpos[3:7]).max())))
    print(f"\nFK n={N_FK}: site pos {e_pos_site:.2e} m rot {e_rot_site:.2e} rad; geoms ({len(exp['geoms'])}) pos {e_pos_geom:.2e} m "
          f"rot {e_rot_geom:.2e} rad; "
          f"q-map round trip {e_rt:.2e}")
    assert max(e_pos_site, e_pos_geom) <= POS_TOL and max(e_rot_site, e_rot_geom) <= ROT_TOL
    assert e_rt <= 1e-9


def test_joint_limits_equal(exp):
    m = exp["model"]
    model, _ = _pin(exp)
    for side in RE.SIDES:
        for i, n in enumerate(C.joint_names(side)):
            mj = tuple(m.jnt_range[m.joint(n).id])
            idx = model.joints[model.getJointId(n)].idx_q
            pn = (model.lowerPositionLimit[idx], model.upperPositionLimit[idx])
            assert np.allclose(mj, C.URDF_LIMITS[i], atol=1e-9, rtol=0), (n, mj)
            assert np.allclose(pn, C.URDF_LIMITS[i], atol=1e-9, rtol=0), (n, pn)
    for n, s in (("lift_1", "Slider_1"), ("lift_2", "Slider_2")):
        idx = model.joints[model.getJointId(n)].idx_q
        assert np.allclose(m.jnt_range[m.joint(s).id], (0.0, 0.208))
        assert np.allclose((model.lowerPositionLimit[idx], model.upperPositionLimit[idx]), (0.0, 0.208))
    assert exp["limits"]["left_arm_joint4"] == tuple(m.jnt_range[m.joint("left_arm_joint4").id])


def _obstacle_model(exp, center, half):
    from world_model.v2.backends.scenes import base_scene as BS
    with RE._lift_enabled():
        spec = BS.build_spec(behind_world("box_bookcase", 0, nominal=True)[1], base="swerve")
    spec.worldbody.add_geom(name="hpp_obst", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half), pos=list(center), contype=1, conaffinity=1)
    return spec.compile()


def _gjk_mj_hull(m, d, g, centre, half):
    """exact distance [m] between mesh geom g (MuJoCo's collision hull, world frame) and the axis-aligned obstacle box (Numba GJK of
    robots/nero_arm/clearance.py; separated pairs only)."""
    from world_model.v2.robots.nero_arm.clearance import _gjk
    me = int(m.geom_dataid[g])
    V = m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me] + m.mesh_vertnum[me]][RE._mj_hull_ids(m, me)]
    W = V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    B = centre + half * np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    return _gjk(W, B)


def test_distance_matches_mujoco(exp):
    model, gm = _pin(exp)
    data, gdata = model.createData(), pin.GeometryData(gm)
    rng = np.random.default_rng(1)
    # the box: centred between the claw sites of a forward-reaching pose of the base at its XML pose (fixed obstacle near the arms)
    ref = _mj_data(exp, *_rand_q(rng, exp, base=False)[:3], [0.1, 0.1], np.array([0, .8, 0, 1.2, 0, 0, 0.]), np.array([0, .8, 0, 1.2, 0, 0, 0.]))
    mm = exp["model"]
    site = np.mean([ref.site_xpos[mm.site(f"{s}_arm_ee_grasp").id] for s in RE.SIDES], axis=0)
    half = np.array([0.10, 0.15, 0.08])
    centre = site + np.array([0.05, 0.0, -0.05])
    m2 = _obstacle_model(exp, centre, half)
    obst = m2.geom("hpp_obst").id
    box = coal.Box(*(2 * half))
    Tbox = coal.Transform3s(np.eye(3), centre)
    req, res = coal.DistanceRequest(), coal.DistanceResult()
    gid = {(g["name"], g["index"]): gm.getGeometryId(f"{g['link']}_{g['index']}") for g in exp["geoms"]}
    diffs, n_pen, n_gjk = [], 0, 0
    for _ in range(N_DIST):
        cfg = _rand_q(rng, exp, base=False)
        q = _pin_q(exp, *cfg)
        d = _mj_data(exp, *cfg)                                         # the robot part of m2 equals exp["model"]'s (same builder): evaluate on m2
        d2 = mujoco.MjData(m2)
        d2.qpos[:] = 0
        for j in range(exp["model"].njnt):                                # copy the qpos by joint name (m2 has the obstacle but no extra joints)
            n = exp["model"].joint(j).name
            if n and m2.joint(n).type == exp["model"].jnt_type[j] and exp["model"].jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE or n == "floating_base":
                a1, a2 = exp["model"].jnt_qposadr[j], m2.jnt_qposadr[m2.joint(n).id]
                k = 7 if n == "floating_base" else 1
                d2.qpos[a2:a2 + k] = d.qpos[a1:a1 + k]
        for j in range(exp["model"].njnt):
            n = exp["model"].joint(j).name
            if exp["model"].jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and n not in ("floating_base",):
                a1, a2 = exp["model"].jnt_qposadr[j], m2.jnt_qposadr[m2.joint(n).id]
                d2.qpos[a2:a2 + 7] = d.qpos[a1:a1 + 7]
        mujoco.mj_kinematics(m2, d2)
        pin.forwardKinematics(model, data, q)
        pin.updateGeometryPlacements(model, data, gm, gdata, q)
        for g in exp["geoms"]:
            g2 = m2.geom(g["name"]).id
            fromto = np.zeros(6)
            dmj = mujoco.mj_geomDistance(m2, d2, g2, obst, DIST_NEAR + 0.05, fromto)
            if dmj >= DIST_NEAR:
                continue
            T = gdata.oMg[gid[(g["name"], g["index"])]]
            res.clear()
            coal.distance(gm.geometryObjects[gid[(g["name"], g["index"])]].geometry, coal.Transform3s(T.rotation, T.translation), box, Tbox, req, res)
            if res.min_distance <= 0.0:                      # coal: penetrating; MuJoCo must not read clearly separated
                assert dmj <= DIST_TOL, (g["name"], res.min_distance, dmj)
                n_pen += 1
                continue
            if dmj <= 0.0:                                   # mj_geomDistance reads 0.0 for some separated mesh pairs (robots/nero_arm/clearance.py
                d_ref = _gjk_mj_hull(m2, d2, g2, centre, half)   # _dist docstring): judge coal against exact GJK on MuJoCo's hull instead
                n_gjk += 1
            else:
                d_ref = dmj
            diffs.append(abs(res.min_distance - d_ref))
    diffs = np.array(diffs)
    print(f"\ndistance: {N_DIST} configs, {len(diffs)} pairs within {DIST_NEAR} m (penetrating by coal: {n_pen}; "
          f"mj_geomDistance 0.0 judged by GJK: {n_gjk}): "
          f"max |dd| {diffs.max():.2e} m, "
          f"p95 {np.percentile(diffs, 95):.2e} m, median {np.median(diffs):.2e} m")
    assert len(diffs) >= 100
    assert diffs.max() <= DIST_TOL


def test_loads_in_hpp(exp):
    out = subprocess.run([HPP_PYTHON, str(pathlib.Path(__file__).resolve().parents[2] / "planners/hpp/load_check.py"), exp["urdf"], exp["srdf"]],
                         capture_output=True, text=True, timeout=300, env={"PATH": "/usr/bin:/bin", "BIMANUAL_NO_NETWORK": "1"})
    assert out.returncode == 0, out.stderr[-2000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    print("\nHPP:", {k: r[k] for k in ("config_size", "n_joints", "grippers", "n_geometry_objects")})
    assert r["n_joints"] == 1 + len(exp["joints"]) == 17
    assert r["config_size"] == exp["q_map"]["nq"] == 20
    assert r["grippers"] == ["robot/left_claw", "robot/right_claw"]
    assert r["n_geometry_objects"] == len(exp["geoms"])


def test_hold_pose_self_clear(exp):
    """USER 11-27: arm vs chassis pairs are enabled.  At the nominal hold pose no enabled self pair penetrates (coal on the exported model)."""
    from world_model.v2.backends.carry import nyu_hold as NH
    model, gm = _pin(exp)
    gm.addAllCollisionPairs()
    pin.removeCollisionPairs(model, gm, exp["srdf"])
    data, gdata = model.createData(), pin.GeometryData(gm)
    m = exp["model"]
    d = mujoco.MjData(m)
    hp = NH.hold_pose(behind_world("box_bookcase", 0, nominal=True)[1])
    for s in RE.SIDES:
        for n, v in zip(C.joint_names(s), np.asarray(hp[s])):
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    pin.computeDistances(model, data, gm, gdata, np.asarray(exp["mj_to_hpp"](d.qpos)))
    dmin = min(r.min_distance for r in gdata.distanceResults)
    chassis = {m.body(b).name for b in range(m.nbody)} - {n for n in exp["links"] if n.startswith(("left_arm_", "right_arm_"))}
    n_chassis = sum(1 for a, b in exp["enabled_pairs"] if (a in chassis) != (b in chassis))
    print(f"\nhold pose: {len(gdata.distanceResults)} enabled geom pairs, min distance {dmin:.4f} m; arm-chassis link pairs enabled {n_chassis}")
    assert n_chassis > 0 and dmin > 0.0
