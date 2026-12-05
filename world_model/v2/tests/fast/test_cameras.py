"""One camera model: perception/cameras.py specs carry tags and sources, and every head / torso camera call site reads ZED_HEAD."""
import importlib

import numpy as np
import pytest

from world_model.v2.perception import cameras as C


def test_specs_carry_tag_and_source():
    for n in ("zed_nav", "zed_head", "wrist_l", "wrist_r"):
        c = C.get(n)
        assert c.tag and c.source and c.name == n
        assert c.fovy_deg > 0 and c.baseline_m > 0
    assert "ASSUMED" in C.ZED_HEAD.tag and "confirm on hardware" in C.ZED_HEAD.tag
    assert "zed_pub_node.py" in C.ZED_NAV.source and C.ZED_NAV.pitch_deg == 23.8
    assert C.ZED_NAV.pos[0] == 0.2143 and abs(C.ZED_NAV.pos[1] - (-0.20955 + 0.0603)) < 1e-12
    assert C.WRIST_L.fovy_deg == C.WRIST_R.fovy_deg == 53.1
    assert C.ZED_HEAD.pos == (0.05, -0.20955, 1.15) and C.ZED_HEAD.pitch_deg == 36.3
    assert C.ZED_HEAD.fovy_deg == 70.0 and C.ZED_HEAD.baseline_m == 0.12


def test_rotations_are_proper():
    for c in C.CAMERAS.values():
        R = c.rot()
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-5) and np.linalg.det(R) > 0
    f = -C.ZED_HEAD.rot()[:, 2]                          # looks forward and down
    assert f[0] > 0 and f[2] < 0 and abs(np.degrees(np.arcsin(-f[2])) - 36.3) < 1e-9


def test_lift_top_local_pos():
    p = C.lift_top_local_pos(C.ZED_HEAD)
    assert np.allclose(p, (-0.0501, 0.0, 0.5358), atol=1e-6)


def test_head_call_sites_resolve_to_zed_head():
    H = C.ZED_HEAD
    D = importlib.import_module("world_model.v2.backends.tray_rep.perception.depth_sim")
    assert np.allclose(D._HEAD_POS_ROBOT, H.pos) and np.allclose(D._HEAD_R, H.rot())
    for k in ("head", "head_low", "head_aim"):
        assert D.CAMERAS[k].fovy == H.fovy_deg and D.CAMERAS[k].baseline == H.baseline_m
    assert D.CAMERAS["zed_nav"].fovy == C.ZED_NAV.fovy_deg
    assert D.CAMERAS["wrist_l"].fovy == C.WRIST_L.fovy_deg
    PB = importlib.import_module("world_model.v2.backends.house.perception_bridge")
    assert np.allclose(PB.HEAD_NEW_POS_LIFT0, H.pos) and PB.HEAD_PITCH_CURRENT == H.pitch_deg
    for rig in ("head", "headN"):
        sp = PB._spec_head_new("lift", H.pitch_deg)
        assert sp.fovy == H.fovy_deg and np.allclose(sp.pos, H.pos) and sp.mount == "lift"
    sa = PB._spec_head(np.array([0.4, -0.2, 0.95]), aim=True)
    assert np.allclose(sa.pos, H.pos) and sa.fovy == H.fovy_deg and sa.mount == "base"
    CP = importlib.import_module("world_model.v2.backends.house.office.compose")
    assert np.allclose(CP.HEAD_POS_LIFT0, H.pos) and CP.HEAD_PITCH_DEG == H.pitch_deg and CP.HEAD_FOVY == H.fovy_deg
    RG = importlib.import_module("world_model.v2.backends.house.zed_demo.rig")
    assert np.allclose(RG.HEAD_POS, H.pos) and RG.HEAD_PITCH_DEG == H.pitch_deg and RG.ZED_FOVY == H.fovy_deg and RG.ZED_BASELINE == H.baseline_m
    SC = importlib.import_module("world_model.v2.perception.house.stereo.cfg")
    assert np.allclose(SC.HEAD_POS, H.pos) and SC.HEAD_PITCH_DEG == H.pitch_deg and SC.ZED_FOVY == H.fovy_deg and SC.ZED_BASELINE == H.baseline_m
    FR = importlib.import_module("world_model.v2.backends.house.ocs.fp_render")
    assert np.allclose(FR.HEAD_POS, H.pos) and FR.HEAD_PITCH_DEG == H.pitch_deg and FR.HEAD_FOVY == H.fovy_deg and FR.HEAD_BASELINE == H.baseline_m
    RP = importlib.import_module("world_model.v2.backends.house.teleop.web.render_proc")
    assert np.allclose(RP.EGO_POS, H.pos) and RP.EGO_PITCH_DEG == H.pitch_deg and RP.EGO_FOVY == H.fovy_deg
    PI = importlib.import_module("world_model.v2.perception.carry.plan_images")
    assert PI.ZED_FOVY_DEG == H.fovy_deg and PI.ZED_PITCH_DEG == H.pitch_deg and np.allclose(PI.ZED_LOCAL_POS, C.lift_top_local_pos(H))


def test_scene_head_cam_is_zed_head():
    import mujoco
    from pathlib import Path
    xml = Path(__file__).resolve().parents[4] / "scenes" / "scene_yor_canonical.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cid = m.camera("head_cam").id
    assert np.allclose(d.cam_xpos[cid], C.ZED_HEAD.pos, atol=1e-9) and m.cam_fovy[cid] == C.ZED_HEAD.fovy_deg
    fwd = -d.cam_xmat[cid].reshape(3, 3)[:, 2]
    assert abs(np.degrees(np.arcsin(-fwd[2])) - C.ZED_HEAD.pitch_deg) < 0.01 and fwd[0] > 0
    assert m.camera("head_cam_legacy_front").id >= 0


def test_scripts_zed_camera_uses_zed_head():
    import sys
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[4])
    if root not in sys.path:
        sys.path.insert(0, root)
    Z = importlib.import_module("scripts.zed_camera")
    assert Z.ZED_FOVY_DEG == C.ZED_HEAD.fovy_deg and np.allclose(Z._ZED_POS_LOCAL, C.lift_top_local_pos(C.ZED_HEAD))
