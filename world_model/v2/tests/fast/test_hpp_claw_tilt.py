"""tests/fast/test_hpp_claw_tilt.py -- HPP solves the claw tilt at the handle (claw-tilt 2026-12-15).  No HPP env, no server (the HPP-env half is tests/sim/test_hpp_claw_tilt.py).

  frames    hpp_scene.tab_handles(pivot=True): the handle origin is the TAB CENTRE (the old handle moved by SHIFT_M along the approach), same rotation; the SRDF gripper frame of
            hpp_export.export(grip_shift_m=SHIFT_M) is the ee_grasp site moved by SHIFT_M along the gripper_base z axis; at tilt 0 the claw's gripper_base pose (handle x gripper^-1) is the same
            as the old fixed grasp's, to 1e-9
  mask      tilt_axes / tilt_masks: the free rotation is about the handle axis that is the OBJECT x axis; export_crate writes it as <mask> in the SRDF; an oblique axis raises
  problem   a box_stand grasp problem.json: grasp.tilt (range [-10, 30], axes, approach_local, the finger joints + jaw parameters, claw_crate_clear_m), ONE robot URDF (the four jaw hinges are revolute
            joints; their pose = the old fixed export at that opening), no grid / per-tilt files, the gripper
            frame at the tab centre in robot.srdf, the pot (no tabs) keeps the fixed 6-D grasp (no mask, no tilt block, gripper at the site)
  opening   nyu_hold.hold_opening(pitch=): continuous at 0, non-decreasing in |pitch|, the jump per 0.25 deg bounded by the theta grid (MEASURED 12-15: max 0.0053 of the opening fraction)
"""
import json
import pathlib
import re
import tempfile

import mujoco
import numpy as np
import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_export as HE
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.backends import hpp_scene as HS
from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.core import base_box as BX
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.robots.nero_arm import gripper as G
from world_model.v2.robots.nero_arm import jaw_opening as JO
from world_model.v2.robots.nero_arm import nyu_gripper as NG
from world_model.v2.robots.nero_arm import travel_pose as AP

TOL = 1e-9
OPEN_STEP_MAX = 0.006         # MEASURED 2026-12-15 (hold_opening, 0..30 deg in 0.25 deg steps): max jump 0.0053 of the opening fraction (the theta grid is 0.002 rad)


@pytest.fixture(scope="module")
def box_problem(tmp_path_factory):
    _, w = behind_world("box_stand", 0, nominal=True)
    seed_arms, _ = BSW.hold_guess(w, "box_stand")
    out = tmp_path_factory.mktemp("box")
    pj = HPR.build_problem(out, w, BSW, cmd=BX.ROUTE_CMD, seed=0, task="box_stand", grasp=True, start_arms=AP.TUCKED_Q, seed_arms=seed_arms)
    return w, json.loads(pathlib.Path(pj).read_text()), pathlib.Path(pj).parent


def _srdf_gripper(path, side):
    txt = pathlib.Path(path).read_text()
    m = re.search(rf'<gripper name="{side}_claw"[^>]*><position>([^<]*)</position>', txt)
    return np.array([float(v) for v in m.group(1).split()])


def _srdf_handle(path, name):
    txt = pathlib.Path(path).read_text()
    m = re.search(rf'<handle name="{name}"[^>]*><position>([^<]*)</position>(<mask>([^<]*)</mask>)?', txt)
    return np.array([float(v) for v in m.group(1).split()]), (None if m.group(3) is None else [int(v) for v in m.group(3).split()])


# ---------------------------------------------------------------------------------------------------------------------------- frames
def test_pivot_handles_sit_at_the_tab_centre():
    _, w = behind_world("box_stand", 0, nominal=True)
    m = BSW._episode(w).m
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    T_obj = HS.obj_pose(m)
    old, new = HS.tab_handles(m), HS.tab_handles(m, pivot=True)
    for s in HE.SIDES:
        n = f"tab_{s}"
        tab_c = HE._Tinv(T_obj) @ np.append(d.site_xpos[m.site(f"obj_grasp_{s}").id], 1.0)
        assert np.allclose(new[n][:3, 3], tab_c[:3], atol=TOL)                       # the origin = the tab centre
        assert np.allclose(new[n][:3, :3], old[n][:3, :3], atol=TOL)                 # same rotation
        app = NH.APPROACH[s] @ np.eye(3)                                             # crate frame = obj frame: the approach is the table value
        assert np.allclose(new[n][:3, 3] - old[n][:3, 3], NH.SHIFT_M * app, atol=TOL)  # old = pivot - SHIFT x approach


def test_gripper_frame_shift_keeps_the_straight_grasp(tmp_path, box_problem):
    w, P, out = box_problem
    m = BSW._episode(w).m
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    old, new = HS.tab_handles(m), HS.tab_handles(m, pivot=True)
    for s in HE.SIDES:
        site = m.site(f"{s}_arm_ee_grasp")
        g_new = _srdf_gripper(out / "robot" / "robot.srdf", s)
        assert P["files"]["robot_open_srdf"] == P["files"]["robot_srdf"]                  # one robot (the jaws are joints), no separate open robot
        assert np.allclose(g_new[:3], m.site_pos[site.id] + NH.SHIFT_M * np.array([0.0, 0.0, 1.0]), atol=1e-12)      # moved along the gripper_base z axis (the approach)
        assert np.allclose(g_new[3:], m.site_quat[site.id])                                                         # same orientation
        # at tilt 0 the gripper_base pose is the old one: handle x gripper^-1, in the crate frame
        C = np.zeros(9)
        mujoco.mju_quat2Mat(C, m.site_quat[site.id])
        T_site, T_grip = HE._T(m.site_pos[site.id], C.reshape(3, 3)), HE._T(g_new[:3], C.reshape(3, 3))
        gb_old = old[f"tab_{s}"] @ HE._Tinv(T_site)
        gb_new = new[f"tab_{s}"] @ HE._Tinv(T_grip)
        assert np.allclose(gb_old, gb_new, atol=1e-9)


def test_export_without_shift_is_unchanged(tmp_path):
    _, w = behind_world("box_stand", 0, nominal=True)
    ex = HE.export(tmp_path / "r", w)
    m = ex["model"]
    for s in HE.SIDES:
        assert np.allclose(_srdf_gripper(tmp_path / "r" / "robot.srdf", s)[:3], m.site_pos[m.site(f"{s}_arm_ee_grasp").id], atol=1e-12)


# ---------------------------------------------------------------------------------------------------------------------------- mask
def test_free_axis_is_the_object_x_axis(box_problem):
    w, P, out = box_problem
    m = BSW._episode(w).m
    handles = HS.tab_handles(m, pivot=True)
    axes = HS.tilt_axes(handles)
    masks = HS.tilt_masks(handles)
    for n, T in handles.items():
        k, sig = axes[n]
        assert np.allclose(T[:3, k], sig * np.array([1.0, 0.0, 0.0]), atol=1e-9)         # handle axis k = sigma x the crate x axis
        assert masks[n].count(False) == 1 and masks[n][3 + k] is False and all(masks[n][:3])
        pos, mk = _srdf_handle(out / "crate" / "crate.srdf", n)
        assert mk == [int(b) for b in masks[n]]                                          # written as <mask> in the SRDF
        assert P["grasp"]["tilt"]["free_axis"][n] == k and P["grasp"]["tilt"]["axis_sign"][n] == sig


def test_oblique_free_axis_raises():
    T = np.eye(4)
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="not a handle frame axis"):
        HS.tilt_axes({"tab_left": T})


# ---------------------------------------------------------------------------------------------------------------------------- problem
def test_problem_tilt_block(box_problem):
    w, P, out = box_problem
    t = P["grasp"]["tilt"]
    assert t["range_deg"] == [-10.0, 30.0] and "ASSUMED" in t["range_tag"] and t["sign"] == {"left": 1.0, "right": -1.0}
    assert "grid_deg" not in t and "closed" not in t                                       # no grid: the exact opening is computed per solved tilt
    assert t["pivot_shift_m"] == NH.SHIFT_M and t["axis_crate"] == [1.0, 0.0, 0.0]
    for s in ("left", "right"):
        assert np.allclose(t["approach_local"][s], [0.0, 0.0, 1.0])                      # the site frame has no rotation on gripper_base in this model
    f = t["fingers"]
    assert f["open_theta"] == pytest.approx(NG.THETA_POLY[0]) and f["straight_theta"] == pytest.approx(NH.hold_opening()["theta"])
    assert t["claw_crate_clear_m"] == 0.005 and "ASSUMED" in t["claw_crate_tag"]
    assert not any(k.startswith("robot_closed") for k in P["files"])
    for s_, ids in f["idx"].items():                                                      # the four jaw hinges are joints of the one robot, in the mapping
        assert P["mapping"]["fingers"][s_] == ids and len(ids) == 2
        for n_, i_ in zip(f["joints"][s_], ids):
            assert re.search(rf'<joint name="{n_}" type="revolute">', pathlib.Path(P["files"]["robot_urdf"]).read_text())
    assert P["mapping"]["nq"] == len(P["q_robot"]) == 24
    for ids in f["idx"].values():
        assert [P["q_robot"][i] for i in ids] == [f["open_theta"]] * 2                      # the claw starts open
    for p_ in (0.0, 7.5, 30.0):                                                           # the problem's jaw parameters give hold_opening's angle (jaw_opening.theta_hold)
        assert JO.theta_hold(f["jaw"], p_) == NH.hold_opening(pitch=p_)["theta"]


def test_finger_joint_reproduces_the_closed_fingers():
    """the ONE robot with the jaw hinges as joints, at theta, has the finger pose of the old fixed export at that opening: origin(theta = 0) x Rot(axis, theta) = the MuJoCo finger body pose
    in gripper_base at qpos theta (the opening of hold_opening at 0 and 30 deg)."""
    _, w = behind_world("box_stand", 0, nominal=True)
    ex = HE.export(pathlib.Path(tempfile.mkdtemp()), w, finger_joints=True, grip_shift_m=NH.SHIFT_M)
    m = ex["model"]
    txt = pathlib.Path(ex["urdf"]).read_text()
    for p_ in (0.0, 30.0):
        th = NH.hold_opening(pitch=p_)["theta"]
        d = mujoco.MjData(m)
        for s in HE.SIDES:
            G.set_opening(m, d, s, 1.0)
            for k in (1, 2):
                d.qpos[m.jnt_qposadr[m.joint(f"{s}_arm_gripper_joint{k}").id]] = th
        mujoco.mj_forward(m, d)
        for s in HE.SIDES:
            gb = m.body(f"{s}_arm_gripper_base").id
            Tgb = HE._T(d.xpos[gb], d.xmat[gb].reshape(3, 3))
            for k in (1, 2):
                n_ = f"{s}_arm_gripper_joint{k}"
                body = m.body(f"{s}_arm_finger{k}").id
                T_rel = HE._Tinv(Tgb) @ HE._T(d.xpos[body], d.xmat[body].reshape(3, 3))
                mo = re.search(rf'<joint name="{n_}" type="revolute"><parent link="([^"]*)"/><child link="[^"]*"/><origin xyz="([^"]*)" rpy="([^"]*)"/><axis xyz="([^"]*)"/>', txt)
                assert mo and mo.group(1) == f"{s}_arm_gripper_base"
                T0 = np.eye(4)
                T0[:3, 3] = [float(v) for v in mo.group(2).split()]
                T0[:3, :3] = HE._rpy_to_R(*[float(v) for v in mo.group(3).split()])
                ax = np.array([float(v) for v in mo.group(4).split()])
                Rj = np.eye(4)
                Rj[:3, :3] = _axis_R(ax, th)
                assert np.allclose(T0 @ Rj, T_rel, atol=2e-6), (s, k, p_)


def _axis_R(ax, a):
    ax = ax / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def test_pot_keeps_the_fixed_grasp(tmp_path):
    from world_model.v2.tests.fast.test_hpp_scene_kinds import _world
    w = _world("pot")
    pj = HPR.build_problem(tmp_path, w, BSW, cmd=None, grasp=True, start_arms=AP.TUCKED_Q, task="pot")
    P = json.loads(pathlib.Path(pj).read_text())
    assert "tilt" not in P["grasp"] and not any(k.startswith("robot_closed") for k in P["files"])
    assert "<mask>" not in pathlib.Path(P["files"]["crate_srdf"]).read_text()
    m = HE.export(tmp_path / "chk", w)["model"]
    for s in HE.SIDES:
        assert np.allclose(_srdf_gripper(P["files"]["robot_srdf"], s)[:3], m.site_pos[m.site(f"{s}_arm_ee_grasp").id], atol=1e-12)


# ---------------------------------------------------------------------------------------------------------------------------- opening
def test_hold_opening_is_continuous_and_monotone_in_pitch():
    f0 = NH.hold_opening()["frac"]
    assert NH.hold_opening(pitch=1e-9)["frac"] == f0 and NH.hold_opening(pitch=-1e-9)["frac"] == f0      # continuous at 0 (the sign is irrelevant)
    ps = np.arange(0.0, 30.01, 0.25)
    fr = np.array([NH.hold_opening(pitch=p)["frac"] for p in ps])
    d = np.diff(fr)
    assert np.all(d >= 0.0) and d.max() <= OPEN_STEP_MAX
    assert NH.hold_opening(pitch=-12.0)["frac"] == NH.hold_opening(pitch=12.0)["frac"]
    assert fr[-1] > fr[0] + 0.25                                                          # the 30 deg opening is clearly wider


def test_tilt_range_is_the_users():
    assert HS.TILT_RANGE_DEG == (-10.0, 30.0) and not hasattr(HS, "tilt_grid") and not hasattr(HS, "TILT_GRID_DEG")
