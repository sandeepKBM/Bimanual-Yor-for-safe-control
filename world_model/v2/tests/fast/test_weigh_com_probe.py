"""A2: the probe's COM hook (ClawGuardProbe._after_free / measured) on synthetic free reads, the CALIB "COM" reader and the calibration summary.  No simulation."""
import json
import types

import numpy as np
import pytest

from world_model.v2.backends.carry import probe as PR
from world_model.v2.runs import probe_run as RUN
from world_model.v2.tests.fast.test_probe_com import make_claws, rz

G = 9.81


def fake_probe(opt, d_obj, M=2.55, m_c=2.3, yaw=0.3, eps_lo=0.0855, interval=None, why_reads=1):
    """a ClawGuardProbe shell whose ladder 'ended free' with `why_reads` synthetic reads of a crate whose contents sit d_obj (object frame, xy) from the claw midpoint (the empty crate at the middle)."""
    pr = object.__new__(PR.ClawGuardProbe)
    pr.weigh_com, pr.eps_lo, pr.eps_claw, pr.task = opt, eps_lo, 0.06, "box_stand"
    pr.ep = types.SimpleNamespace(world=types.SimpleNamespace(grasp_z=0.1))
    pr.frame_in = dict(yaw_c=yaw)
    pr.M_lo, pr.M_hi = (M - 0.1, M + 0.1) if interval is None else interval
    pr.com, pr._free_sides, pr._com_box = None, None, None
    c_tot_obj = (m_c * np.asarray(d_obj, float)) / M                                        # empty crate COM at the claw midpoint (xy)
    d_world = rz(yaw)[:2, :2] @ c_tot_obj
    claws = make_claws((d_world[0], d_world[1], 0.05), M=M, axis=(np.cos(yaw + np.pi / 2), np.sin(yaw + np.pi / 2)))
    sides = dict(L={"left": 0.5 * M, "right": 0.5 * M}, nb={"left": 0.01, "right": 0.01})
    pr._rung_reads = [dict(claws=claws, free=True, sides=sides, rung=3)] * why_reads
    pr._com_truth_diag = lambda claws, pw: dict(note="stub")
    pr._lever_residual = lambda sides: dict(resid_N=0.7)
    return pr


@pytest.fixture(autouse=True)
def eps(monkeypatch):
    monkeypatch.setattr(PR, "_com_calib", lambda task, need=PR.COM_EPS_KEYS: {k: (dict(EPS_COM_LAT=0.003, EPS_COM_FORE=0.012, EPS_LEVER_N=0.5, EPS_COM_Z_TILT=0.0, EPS_COM_Z_ACCEL=0.0)[k], "test") for k in need})


def test_prior_does_nothing():
    pr = fake_probe("prior", (0.04, -0.05))
    pr._after_free("free", 0.0)
    assert pr.com is None and pr.measured() is None


def test_xy_box_holds_the_true_contents_com_in_the_object_frame():
    pr = fake_probe("xy", (0.04, -0.05))
    pr._after_free("free", 0.005)
    com = pr.com
    lo, hi = np.array(com["box"][0], dtype=float), np.array(com["box"][1], dtype=float)
    assert lo[0] <= 0.04 <= hi[0] and lo[1] <= -0.05 <= hi[1] and com["box"][0][2] is None and com["box"][1][2] is None
    assert com["eps"]["EPS_COM_FORE"]["value"] == 0.012 and com["frame"]["yaw_c"] == 0.3 and com["n_reads"] == 1
    assert hi[0] - lo[0] < 0.1 and hi[1] - lo[1] < 0.1                                      # noise-free reads: the width is the residual, scaled by k
    json.dumps(com)
    m = pr.measured()
    assert m.com_box is not None and m.com_box[0][2] == -np.inf and m.com_box[1][2] == np.inf
    assert m.eps_lever_N == 0.5 and pr.com["eps_lever_N"]["value"] == 0.5                   # the MEASURED lever residual (stand-in), not the probe's own per-claw read


def test_a_ladder_that_did_not_end_free_gives_no_box_and_no_measured():
    pr = fake_probe("xy", (0.04, -0.05))
    pr._after_free("rung_not_admissible", 0.0)
    assert pr.com["box"] is None and "not free" in pr.com["reason"] and pr.measured() is None


def test_light_object_gives_no_box_and_no_measured_loads():
    pr = fake_probe("xy", (0.04, -0.05), M=2.55, interval=(0.2, 2.6))                       # the lower mass bound is below the empty crate (0.25 kg)
    pr._after_free("free", 0.0)
    assert pr.com["box"] is None and "empty crate" in pr.com["reason"]
    m = pr.measured()
    assert m is None                                                                          # review 6: no COM box, no measured quantity at all


def test_missing_com_calibration_fails_closed(monkeypatch):
    monkeypatch.undo()
    pr = fake_probe("xy", (0.0, 0.0))
    with pytest.raises(ValueError, match="COM"):
        pr._after_free("free", 0.0)


def test_calibration_run_uses_zero_residuals_and_the_calib_option():
    pr = fake_probe("calib", (0.04, -0.05), eps_lo=0.0)
    pr._after_free("free", 0.0)
    assert pr.com["eps"]["EPS_COM_LAT"]["value"] == 0.0 and pr.com["box"] is not None
    with pytest.raises(ValueError):                                                         # "calib" only for a calibration run
        fake = object.__new__(PR.ClawGuardProbe)
        PR.ClawGuardProbe.__init__(fake, types.SimpleNamespace(step_hooks=[]), "box_stand", 0.1, 0.03, weigh_com="calib")


def test_com_calib_reader(tmp_path, monkeypatch):
    f = tmp_path / "CALIB.json"
    f.write_text(json.dumps(dict(COM=dict(per_task=dict(box_stand=dict(EPS_COM_LAT=dict(value=0.0021, n=20), EPS_COM_FORE=dict(value=0.0118, n=20)))))))
    monkeypatch.undo()                                                                      # the autouse stand-in off: the real reader
    monkeypatch.setenv("PL_CLAW_CALIB", str(f))
    got = PR._com_calib("box_stand")
    assert got["EPS_COM_LAT"][0] == 0.0021 and "COM.per_task[box_stand] n=20" in got["EPS_COM_FORE"][1]
    with pytest.raises(ValueError, match="EPS_COM_Z_TILT"):
        PR._com_calib("box_stand", need=("EPS_COM_Z_TILT",))
    with pytest.raises(ValueError):
        PR._com_calib("pot")


def test_com_calib_missing_names_the_reason_before_any_ladder(tmp_path, monkeypatch):
    monkeypatch.undo()
    f = tmp_path / "CALIB.json"
    f.write_text(json.dumps(dict(COM=dict(per_task=dict(box_stand=dict(EPS_COM_LAT=dict(value=0.002, n=20), EPS_COM_FORE=dict(value=0.003, n=20)))))))
    monkeypatch.setenv("PL_CLAW_CALIB", str(f))
    why = PR.com_calib_missing("box_stand", "xy")
    assert why and "EPS_LEVER_N" in why and "xy" in why                                       # the lever residual is part of every option
    assert PR.com_calib_missing("box_stand", "prior") is None
    assert "EPS_COM_Z_TILT" in PR.com_calib_need("xy_tilt") and "EPS_COM_Z_TILT" not in PR.com_calib_need("xy_accel")
    f.write_text(json.dumps(dict(COM=dict(per_task=dict(box_stand=dict(EPS_COM_LAT=dict(value=0.002, n=20), EPS_COM_FORE=dict(value=0.003, n=20), EPS_LEVER_N=dict(value=2.0, n=20)))))))
    assert PR.com_calib_missing("box_stand", "xy") is None


def test_com_summary_is_the_max_over_worlds_per_task():
    rows = [dict(task="box_stand", i=i, com=dict(sim_truth_diag=dict(err_lat=l, err_fore=f), lever=dict(resid_N=10 * l + 1), height=dict(tilt=dict(err_z_m=zt), accel=dict(err_z_m=za))))
            for i, (l, f, zt, za) in enumerate([(0.001, -0.004, 0.02, -0.03), (-0.002, 0.009, -0.05, 0.01), (0.0005, 0.001, 0.0, 0.0)])]
    rows.append(dict(task="box_stand", i=3, error="boom"))
    rows.append(dict(task="pot", i=0, com=dict(sim_truth_diag=dict(err_lat=0.007, err_fore=-0.001))))
    s = RUN.com_summary(rows)
    b = s["per_task"]["box_stand"]
    assert b["EPS_COM_LAT"]["value"] == 0.002 and b["EPS_COM_FORE"]["value"] == 0.009 and b["EPS_COM_FORE"]["n"] == 3
    assert b["EPS_LEVER_N"]["value"] == pytest.approx(1.01, abs=1e-6) and b["EPS_LEVER_N"]["n"] == 3
    assert b["EPS_COM_Z_TILT"]["value"] == 0.05 and b["EPS_COM_Z_ACCEL"]["value"] == 0.03
    assert s["per_task"]["pot"]["EPS_COM_LAT"]["value"] == 0.007 and "EPS_COM_Z_TILT" not in s["per_task"]["pot"]
    assert s["EPS_COM_LAT"]["value"] == 0.007                                               # pooled


def test_calibration_and_evaluation_seeds_are_disjoint():
    cal = {PR._seed("calib", "box_stand", i) for i in range(20)}
    e2e = {PR._seed("e2e", "box_stand", i) for i in range(200)}
    assert not cal & e2e


def test_frame_has_no_sim_truth_default_in_a_run_but_a_calibration_takes_its_own_world():
    pr = fake_probe("xy_tilt", (0.0, 0.0), eps_lo=0.0855)
    pr.ep = types.SimpleNamespace(world=types.SimpleNamespace(grasp_z=0.1, box_outer=(0.2, 0.3, 0.15)))
    pr.frame_in = dict(yaw_c=0.3)
    fr = pr._frame()
    assert np.isnan(fr["o_z"]) and np.isnan(fr["c_e_z"]) and fr["box_outer"] is None and fr["yaw_c"] == 0.3      # review 5: the truth world is not read
    pr.frame_in = dict(o_z=0.09, c_e_z=0.11, box_outer=(0.21, 0.31, 0.16))
    assert pr._frame()["o_z"] == 0.09 and pr._frame()["box_outer"] == (0.21, 0.31, 0.16)
    pc = fake_probe("calib", (0.0, 0.0), eps_lo=0.0)
    pc.ep = pr.ep
    pc.frame_in = {}
    assert pc._frame()["o_z"] == 0.1 and pc._frame()["box_outer"] == (0.2, 0.3, 0.15)                         # a calibration run measures against its own sim world


def test_a_motion_that_did_not_return_drops_the_whole_height(monkeypatch):
    pr = fake_probe("xy_tilt", (0.0, 0.0), eps_lo=0.0855)
    pr._extra_lift = pr._zc_now = 0.0
    seq = iter([dict(status="ok", z_total_iv=[-0.2, 0.3]), dict(status="no_return", z_total_iv=None, reason="x")])
    monkeypatch.setattr(pr, "_tilt_height", lambda ax, fr, eps: next(seq))
    out = pr._height("xy_tilt", 0.0, dict(o_z=0.1))
    assert out["z_total_iv"] is None and out["gate_failed"] == ["tilt/y: no_return"]            # review 4: fall back to the xy set
    seq = iter([dict(status="ok", z_total_iv=[-0.2, 0.3]), dict(status="ok", z_total_iv=[-0.1, 0.4])])
    out = pr._height("xy_tilt", 0.0, dict(o_z=0.1))
    assert out["z_total_iv"] == [-0.1, 0.3] and "gate_failed" not in out
