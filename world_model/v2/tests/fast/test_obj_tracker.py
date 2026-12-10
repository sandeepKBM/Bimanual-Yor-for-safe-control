"""object tracker adapter, CPU only: frame conversions, non-privileged onboarding masks, the per-object state machine against a FAKE FoundationPose client, the GPU config rule."""
import math

import numpy as np
import pytest

from world_model.v2.perception.house.foundation import obj_tracker as OT
from world_model.v2.perception.house.foundation import pose_fp as PF


def test_gpu_config_rule():
    with pytest.raises(AssertionError):
        PF.Client(gpu=3)                                         # old behaviour: GPUs 5 and 6 only
    with pytest.raises(AssertionError):
        PF.FPConfig(gpu=3, allowed=PF.LEGACY_GPUS)
    assert PF.FPConfig(gpu=3).allowed is None                    # a caller-locked GPU: no restriction here, no default GPU either
    with pytest.raises(TypeError):
        PF.FPConfig()                                            # gpu is required


def test_frames_roundtrip_and_cv_pose():
    base = (1.0, 2.0, 0.7)
    p = np.array([0.5, -0.2, 0.9])
    w = OT.robot_to_world(p, base)
    assert np.allclose(OT.world_to_robot(w, base), p)
    T = OT.T_cam_in_world_cv([1, 2, 3], np.eye(3))
    assert np.allclose(T[:3, :3], np.diag([1, -1, -1])) and np.allclose(T[:3, 3], [1, 2, 3])
    assert abs(OT.yaw_of(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])) - math.pi / 2) < 1e-12


def _scene(H=120, W=160):
    """camera 1 m above a table (z = 0.7) looking straight down; two 5 cm boxes (8 cm tall) 40 cm apart."""
    f = 100.0
    K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [0.0, 0.0, 1.7]
    depth = np.full((H, W), 1.0, np.float32)

    def box(cx, cy, hw=0.05):
        u0, u1 = int(round(79.5 + (cx - hw) * f / 0.92)), int(round(79.5 + (cx + hw) * f / 0.92))
        v0, v1 = int(round(59.5 - (cy + hw) * f / 0.92)), int(round(59.5 - (cy - hw) * f / 0.92))
        depth[v0:v1, u0:u1] = 0.92
    box(0.0, 0.0)
    box(0.40, 0.0)
    return depth, K, T


def test_object_mask_is_per_object_and_uses_depth_only():
    depth, K, T = _scene()
    fr = dict(depth=depth, K=K, T_cw=T)
    cfg = OT.TrackCfg(min_mask_px=20, h_min_m=0.012)
    m0 = OT.object_mask(fr, np.array([0.0, 0.0, 0.74]), (0.1, 0.1, 0.08), 0.70, 0.78, cfg)
    m1 = OT.object_mask(fr, np.array([0.40, 0.0, 0.74]), (0.1, 0.1, 0.08), 0.70, 0.78, cfg)
    assert m0.sum() > 100 and m1.sum() > 100
    assert not (m0 & m1).any()                                   # each seed picks only its own box
    ys, xs = np.nonzero(m0)
    assert xs.mean() < 79.5 + 10 and m1[np.nonzero(m1)[0].mean().astype(int), np.nonzero(m1)[1].mean().astype(int)]


class FakeClient:
    """records calls; returns scripted poses (ob_in_cam) and scores."""

    def __init__(self):
        self.calls = []
        self.script = []                                          # list of (pose 4x4, score) popped per pose call
        self.fail = False

    def onboard(self, name, rgbs, depths, masks, cam_in_obj, K, n_step=None, save_mesh=None):
        self.calls.append(("onboard", name, np.asarray(masks).shape, np.asarray(cam_in_obj).copy(), n_step))
        return dict(extents=[0.05, 0.05, 0.08], n_vert=10, bounds=[[0, 0, 0], [1, 1, 1]])

    def _pose(self, kind, name):
        self.calls.append((kind, name))
        if self.fail:
            raise RuntimeError("server error")
        return self.script.pop(0) + (1.0,)

    def load_mesh(self, name, path):
        self.calls.append(("load_mesh", name, open(path).read()))
        return dict(ok=True)

    def init_from_prior(self, name, rgb, depth, K, prior_pose, iters=5):
        self.calls.append(("prior", name, np.asarray(prior_pose).copy(), iters))
        p, s = self.script.pop(0)
        return p, s, 1.0

    def track(self, name, rgb, depth, K, iters=2, score=False):
        self.calls.append(("track", name, iters, score))
        p, s = self.script.pop(0)
        return p, s, 1.0

    def register(self, name, rgb, depth, mask, K, iters=5, up_cam=None):
        self.calls.append(("register", name, int(np.asarray(mask).sum()), iters))
        p, s = self.script.pop(0)
        return p, s, 1.0


def _pack():
    depth, K, T = _scene()
    rgb = np.zeros(depth.shape + (3,), np.uint8)
    cam_R = np.diag([1.0, 1.0, 1.0])                              # MuJoCo camera looking -z (down) = identity
    fr = dict(rgb=rgb, depth=depth, K=K, cam_pos=np.array([0.0, 0.0, 1.7]), cam_R=cam_R)
    props = [dict(id=1, centroid=np.array([0.0, 0.0, 0.74]), extent=(0.1, 0.1, 0.08), yaw=0.0, base_z=0.70, top_z=0.78),
             dict(id=2, centroid=np.array([5.0, 5.0, 0.74]), extent=(0.1, 0.1, 0.08), yaw=0.0, base_z=0.70, top_z=0.78)]   # object 2 is outside every view: no mask
    return dict(serial=7, base=np.array([0.0, 0.0, 0.0]), frames=[fr, fr], props=props)


def _ob_in_cam(Tcw, T_world):
    return np.linalg.inv(Tcw) @ T_world


def test_onboard_builds_object_frame_views_and_skips_a_maskless_object():
    c = FakeClient()
    tr = OT.ObjTracker(c, OT.TrackCfg(min_mask_px=20, nof_steps=300, model="nof"))
    info = tr.onboard(_pack())
    assert "skipped" in info[2] and 1 in tr.objs and 2 not in tr.objs
    kind, name, mshape, cam_in_obj, n_step = c.calls[0]
    assert kind == "onboard" and mshape[0] == 2 and n_step == 300
    Tcw = OT.T_cam_in_world_cv([0, 0, 1.7], np.eye(3))
    T0 = np.eye(4)
    T0[:3, 3] = [0.0, 0.0, 0.74]
    assert np.allclose(cam_in_obj[0], np.linalg.inv(T0) @ Tcw)  # camera pose in the OBJECT frame (world translated to the scan centroid)


def test_process_seeds_from_the_scan_pose_then_tracks_and_composes_the_world_pose():
    c = FakeClient()
    tr = OT.ObjTracker(c, OT.TrackCfg(min_mask_px=20, score_min=0.5, on_support=False, model="nof"))
    tr.onboard(_pack())
    c.calls.clear()
    Tcw = OT.T_cam_in_world_cv([0, 0, 1.7], np.eye(3))
    T_now = np.eye(4)
    T_now[:3, 3] = [0.01, -0.02, 0.745]
    fr = dict(rgb=np.zeros((120, 160, 3), np.uint8), depth=np.ones((120, 160), np.float32), K=np.eye(3), T_cw=Tcw, t=1.0, truth="eval-only")
    c.script = [(_ob_in_cam(Tcw, T_now), 0.9)]
    r = tr.process(fr)[0]
    kind = c.calls[0]
    T0 = np.eye(4)
    T0[:3, 3] = [0.0, 0.0, 0.74]
    assert kind[0] == "prior" and np.allclose(kind[2], np.linalg.inv(Tcw) @ T0) and kind[3] == 5      # first frame: seeded from the scan pose
    assert r["ok"] and np.allclose(r["disp"], 0.0) and np.allclose(r["c_world"], [0.0, 0.0, 0.74]) and r["truth"] == "eval-only"      # the first accepted frame is the reference
    T_next = T_now.copy()
    T_next[:3, 3] += [0.02, 0.0, -0.001]
    c.script = [(_ob_in_cam(Tcw, T_next), 0.9)]
    r = tr.process(fr)[0]
    assert c.calls[1][0] == "track" and c.calls[1][3] is True and r["ok"]
    assert np.allclose(r["disp"], [0.02, 0.0, -0.001]) and np.allclose(r["c_world"], [0.02, 0.0, 0.739])        # displacement from the reference, added to the scan centroid


def test_lost_frames_reseed_then_register_and_never_report_a_low_score_as_ok():
    c = FakeClient()
    tr = OT.ObjTracker(c, OT.TrackCfg(min_mask_px=20, score_min=0.5, rereg_after=2, model="nof"))
    tr.onboard(_pack())
    c.calls.clear()
    Tcw = OT.T_cam_in_world_cv([0, 0, 1.7], np.eye(3))
    T0 = np.eye(4)
    T0[:3, 3] = [0.0, 0.0, 0.74]
    P = _ob_in_cam(Tcw, T0)
    fr = dict(rgb=np.zeros((120, 160, 3), np.uint8), depth=_scene()[0], K=_scene()[1], T_cw=Tcw, t=0.0)
    c.script = [(P, 0.9), (P, 0.1), (P, 0.1), (P, 0.1), (P, 0.9)]
    out = [tr.process(fr)[0] for _ in range(5)]
    ok = [r["ok"] for r in out]
    assert ok == [True, False, False, False, True]
    kinds = [x[0] for x in c.calls]
    assert kinds == ["prior", "track", "prior", "register", "register"]      # lost -> re-seed from the last accepted pose; rereg_after lost in a row -> mask-driven register, repeated until a frame is accepted
    c.fail = True
    c.script = []
    r = tr.process(fr)[0]
    assert r["ok"] is False and "error" in r                              # a failing server call is a lost frame, not an exception


def test_obb_model_writes_a_closed_coloured_box_of_the_scan_box(tmp_path):
    c = FakeClient()
    pk = _pack()
    pk["frames"][0]["rgb"][...] = (200, 40, 40)
    tr = OT.ObjTracker(c, OT.TrackCfg(min_mask_px=20, model="obb"), mesh_dir=tmp_path)
    tr.onboard(pk)
    kind, name, txt = c.calls[0]
    assert kind == "load_mesh" and 1 in tr.objs and not any(x[0] == "onboard" for x in c.calls)
    rows = [l.split() for l in txt.splitlines()]
    V = np.array([[float(v) for v in r[:3]] for r in rows if len(r) == 9])
    assert V.shape == (24, 3) and np.allclose(V.max(0) - V.min(0), [0.1, 0.1, 0.08])      # the scan box (0.1 x 0.1 x 0.08), centred on the object frame origin
    assert np.allclose(V.mean(0), 0.0) and {r[6:9] and tuple(r[6:9]) for r in rows if len(r) == 9} <= {("200", "40", "40"), ("0", "0", "0")}
    assert sum(1 for r in rows if r[0] == "3") == 12 and not list(tmp_path.iterdir())    # 12 triangles; the temporary file is removed


def test_box_ply_yaw_rotates_the_footprint(tmp_path):
    OT.box_ply(tmp_path / "b.ply", (0.2, 0.1, 0.05), math.pi / 2, (10, 20, 30))
    V = np.array([[float(v) for v in l.split()[:3]] for l in (tmp_path / "b.ply").read_text().splitlines() if len(l.split()) == 9])
    assert np.allclose(V.max(0) - V.min(0), [0.1, 0.2, 0.05])


def test_box_fit_inlier_fraction_separates_the_right_pose_from_a_wrong_one():
    depth, K, T = _scene()
    tr_obj = OT.box_samples((0.1, 0.1, 0.08), 0.0)
    Tcw = T
    T_ok = np.eye(4)
    T_ok[:3, 3] = [0.0, 0.0, 0.74]
    f_ok, n_ok = OT.fit_inlier_frac(tr_obj, np.linalg.inv(Tcw) @ T_ok, depth, K, 0.015)
    assert n_ok >= 10 and f_ok > 0.95                                   # only the top face faces this camera; it sits at the observed depth
    T_bad = T_ok.copy()
    T_bad[:3, 3] = [0.0, 0.0, 0.80]                                      # 6 cm too high: the top face is in front of the observed surface
    assert OT.fit_inlier_frac(tr_obj, np.linalg.inv(Tcw) @ T_bad, depth, K, 0.015)[0] < 0.1
    T_off = T_ok.copy()
    T_off[:3, 3] = [3.0, 0.0, 0.74]                                      # outside the image: nothing to compare
    assert np.isnan(OT.fit_inlier_frac(tr_obj, np.linalg.inv(Tcw) @ T_off, depth, K, 0.015)[0])


def test_on_support_keeps_the_scan_height_and_a_bad_fit_is_not_accepted(tmp_path):
    c = FakeClient()
    tr = OT.ObjTracker(c, OT.TrackCfg(min_mask_px=20, model="obb", fit_min=0.5, on_support=True), mesh_dir=tmp_path)
    pk = _pack()
    tr.onboard(pk)
    c.calls.clear()
    depth, K, Tcw = _scene()
    fr = dict(rgb=np.zeros((120, 160, 3), np.uint8), depth=depth, K=K, T_cw=Tcw, t=0.0)
    T0 = np.eye(4)
    T0[:3, 3] = [0.0, 0.0, 0.74]
    T_up = T0.copy()
    T_up[:3, 3] = [0.01, 0.0, 0.745]
    c.script = [(np.linalg.inv(Tcw) @ T0, 0.9), (np.linalg.inv(Tcw) @ T_up, 0.9)]
    r0 = tr.process(fr)[0]
    r1 = tr.process(fr)[0]
    assert r0["ok"] and r0["fit"] > 0.9
    assert np.allclose(r1["disp"], [0.01, 0.0, 0.0]) and np.isclose(r1["disp_raw"][2], 0.005)    # z held to the scan height, the raw z is kept for the evaluator
    T_bad = T0.copy()
    T_bad[:3, 3] = [0.0, 0.0, 0.80]
    c.script = [(np.linalg.inv(Tcw) @ T_bad, 0.99)]
    r2 = tr.process(fr)[0]
    assert r2["ok"] is False and r2["fit"] < 0.5                           # a high score does not make a pose that disagrees with the depth acceptable
    T_out = T0.copy()
    T_out[:3, 3] = [0.0, 0.0, 0.74]
    c.script = [(np.linalg.inv(Tcw) @ T_out, 0.9)]
    blank = dict(fr, depth=np.zeros_like(depth))                            # nothing to compare with (all pixels invalid): a pose that cannot be verified is not accepted
    assert tr.process(blank)[0]["ok"] is False


def test_track_error_bins_and_camera_offset(monkeypatch):
    monkeypatch.setattr(OT, "TRACK_ERR_XY_BINS", ((0.02, 2.0, 0.003), (0.05, 5.0, 0.006), (float("inf"), float("inf"), 0.009)))
    assert OT.track_err_xy(0.01, 1.0) == 0.003 and OT.track_err_xy(0.03, 1.0) == 0.006 and OT.track_err_xy(0.01, 4.0) == 0.006 and OT.track_err_xy(0.5, 90.0) == 0.009
    assert OT.track_err_xy(None, None) == 0.009
    Ta = OT.T_cam_in_world_cv([0, 0, 1], np.eye(3))
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    Tb = OT.T_cam_in_world_cv([0.03, 0.04, 1], Rz)
    d, a = OT.cam_offset(Ta, Tb)
    assert abs(d - 0.05) < 1e-9 and abs(a - 90.0) < 1e-6


def test_results_carry_the_camera_offset_from_the_reference_view_and_a_jump_is_not_accepted():
    c = FakeClient()
    tr = OT.ObjTracker(c, OT.TrackCfg(min_mask_px=20, score_min=0.0, on_support=False, model="nof", jump_max_m=0.06))
    tr.onboard(_pack())
    T0 = np.eye(4)
    T0[:3, 3] = [0.0, 0.0, 0.74]
    cams = [OT.T_cam_in_world_cv([0.0, 0.0, 1.7], np.eye(3)), OT.T_cam_in_world_cv([0.03, 0.0, 1.7], np.eye(3))]
    T_far = T0.copy()
    T_far[:3, 3] = [0.08, 0.0, 0.74]
    poses = [T0, T0, T_far]
    cams.append(cams[1])
    c.script = [(np.linalg.inv(Tc) @ Tp, 0.9) for Tc, Tp in zip(cams, poses)]
    out = []
    for Tc in cams:
        out.append(tr.process(dict(rgb=np.zeros((120, 160, 3), np.uint8), depth=_scene()[0], K=_scene()[1], T_cw=Tc, t=0.0))[0])
    assert out[0]["cam_dpos"] == 0.0 and abs(out[1]["cam_dpos"] - 0.03) < 1e-9 and abs(out[1]["cam_drot"]) < 1e-6
    assert out[1]["ok"] and out[2]["ok"] is False                       # 8 cm from the last accepted pose: not accepted whatever its score


def test_behind_fraction_separates_gone_from_occluded():
    depth, K, T = _scene()
    smp = OT.box_samples((0.1, 0.1, 0.08), 0.0)
    T_ok = np.eye(4)
    T_ok[:3, 3] = [0.0, 0.0, 0.74]
    P = np.linalg.inv(T) @ T_ok
    assert OT.behind_frac(smp, P, depth, K, 0.015) < 0.05                               # the object is where the model is
    gone = depth.copy()
    gone[:] = 1.0                                                                       # nothing on the table: the observed surface is the table, 8 cm behind the model's top face
    assert OT.behind_frac(smp, P, gone, K, 0.015) > 0.9
    hand = depth.copy()
    hand[:] = 0.5                                                                       # a hand 0.5 m from the camera, in front of the model
    assert OT.behind_frac(smp, P, hand, K, 0.015) < 0.05


def test_constants_match_the_card_when_it_exists():
    import json
    import os
    if not os.path.exists(OT.TRACKER_CARD):
        pytest.skip("card not on this machine")
    c = json.load(open(OT.TRACKER_CARD))
    assert c["fit_min"] == OT.FIT_MIN and c["score_min"] == OT.SCORE_MIN and c["on_support"] is True
    p95 = [v["ALL"]["exy_mm"]["p95"] for v in c["by_bin_accepted"].values()]
    assert [round(e * 1e3, 1) for _, _, e in OT.TRACK_ERR_XY_BINS] == [round(float(np.ceil(x * 10) / 10), 1) for x in p95]      # p95, rounded up to 0.1 mm
