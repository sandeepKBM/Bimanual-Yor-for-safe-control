"""nero/base/end_error_card.py, pure parts (no physics): error definition, accel filter, stop formulas, random routes, aggregation, coverage.  SIMULATION ONLY, CPU."""
import math

import numpy as np
import pytest

from world_model.v2.runs import end_error_card as E
from world_model.v2.backends import base_route as BR


def test_end_error_def():
    # yaw wraps at +-180: planned end yaw 179 deg, actual -179.5 deg -> +1.5 deg
    e = E.end_error((0, 0, 0), (("turn", 179.0),), (0.0, 0.0, math.radians(-179.5)))
    assert e["dyaw_deg"] == pytest.approx(1.5, abs=1e-9)
    # along / lat rotate with the planned end yaw (90 deg): a world +x shift is lateral -1 mm... lat = -dx sin + dy cos
    e = E.end_error((0, 0, 0), (("turn", 90.0),), (0.001, 0.0, math.pi / 2))
    assert e["along_m"] == pytest.approx(0.0, abs=1e-12) and e["lat_m"] == pytest.approx(-0.001) and e["dx_m"] == pytest.approx(0.001)
    # the error is vs the PLAN: a settled start 0.54 mm off the planned start counts (a line of 0.05 m reaching its own nominal from the settled start)
    start_plan, start_sim = (0.0, -0.20955, 0.0), (-0.00054, -0.20955, 0.0)
    e = E.end_error(start_plan, (("line", 0.05),), (start_sim[0] + 0.05, start_sim[1], 0.0))
    assert e["dx_m"] == pytest.approx(-0.00054) and e["dy_m"] == pytest.approx(0.0, abs=1e-12)


def test_accel_peaks_constant_accel():
    dt, a, al = E.DT, 0.5, 0.7
    t = np.arange(0, 3.0, dt)
    # x = a t^2 / 2 along +x, yaw = al t^2 / 2
    P = np.stack([0.5 * a * t ** 2, np.zeros_like(t), 0.5 * al * t ** 2], 1)
    a_lin, alpha = E.accel_peaks(P, first=20, trim_end=20)
    assert a_lin == pytest.approx(a, abs=1e-6) and alpha == pytest.approx(al, abs=1e-6)
    assert all(math.isnan(x) for x in E.accel_peaks(P[:5]))
    # unwrap: yaw crossing +-pi does not give a spike
    P2 = P.copy()
    P2[:, 2] = (P2[:, 2] + 3.0 + math.pi) % (2 * math.pi) - math.pi
    assert E.accel_peaks(P2, first=20, trim_end=20)[1] == pytest.approx(al, abs=1e-6)


def test_stop_record_formula():
    """a line stop from v = 0.5 m/s at a = 0.5 that overshoots the model distance v^2 / 2a = 0.25 m by 3 mm, drifting 2 mm sideways and 0.01 rad"""
    caps = (0.5, 0.5, 1.0, 1.0)
    p0 = np.array([1.0, 2.0, 0.0])
    poses = [np.array([1.0 + 0.253 * min(i / 100, 1.0), 2.0 + 0.002 * min(i / 100, 1.0), 0.01 * min(i / 100, 1.0)]) for i in range(1, 301)]
    log = dict(T_s=1.4, at_rest=True, pose=poses[-1].tolist())
    r = E.stop_record(p0, [0.5, 0.0, 0.0], caps, poses, log, U=["x"])
    assert r["d_lin_model"] == pytest.approx(0.25) and r["extra_lin"] == pytest.approx(math.hypot(0.253, 0.002) - 0.25, abs=1e-12)
    assert r["extra_ang"] == pytest.approx(0.01) and r["settle_s"] == pytest.approx(1.4 - 1.0)
    assert r["lat_drift_m"] == pytest.approx(0.002) and r["yaw_drift_rad"] == pytest.approx(0.01) and r["U"] == ["x"]
    # a turn stop: yaw change is the motion, no yaw drift recorded
    r2 = E.stop_record(p0, [0.0, 0.0, 0.5], caps, [p0 + [0, 0, 0.1]] * 30, dict(T_s=1.0, at_rest=True, pose=[1.0, 2.0, 0.126]))
    assert r2["yaw_drift_rad"] == 0.0 and r2["extra_ang"] == pytest.approx(0.126 - 0.125)


def test_random_routes_in_ranges_and_deterministic():
    R = E.random_routes()
    assert len(R) == E.N_RANDOM and R == E.random_routes()
    for r in R:
        assert not BR.check_ranges(r) and 1 <= len(r) <= BR.CARD_ROUTE_SEGMENTS
        for k, v in r:
            assert abs(v) >= (BR.MIN_LINE_M if k == "line" else BR.MIN_TURN_DEG)


def test_jobs_counts_and_ids():
    J = E.jobs()
    ids = [j["job_id"] for j in J]
    assert len(ids) == len(set(ids))
    n = {f: sum(1 for j in J if j["family"] == f) for f in E.FAMILIES}
    assert n == {"C": 23, "C_open": 23, "G": 566 * 2, "R": E.N_RANDOM * 2}
    assert [j["family"] for j in J][:1] == ["C"] and all(j["stops"] == (j["family"] == "C") for j in J)
    assert all(j["open"] == (j["family"] != "C") for j in J) and len(E.jobs(arms=("tucked",), families=("C",))) == 18


def _rec(fam, arms, lv, route, dx, dy, dyaw, U=(), st="ok", stops=(), a=0.3, al=0.4):
    r = dict(job_id=f"{fam}-{route}-{dx}", family=fam, world=5, cell=[0, 0, 0], route=[list(s) for s in route], arms=arms, base_cmd=lv, status=st)
    if st == "ok":
        r.update(err=dict(dx_m=dx, dy_m=dy, dyaw_deg=dyaw, along_m=dx, lat_m=dy), U_kinds=list(U), a_lin_route=a, alpha_route=al, tilt_max_deg=0.1, wheels_off_max=0, stops=list(stops))
    return r


def _stop(a=0.6, al=0.9):
    return dict(extra_lin=0.002, extra_ang=0.001, settle_s=0.3, T_s=1.0, at_rest=True, acc_peak=0.5, alpha_peak=0.5, lat_drift_m=0.001, yaw_drift_rad=0.002, U=[], a_g0=a, alpha_g0=al)


def test_aggregate_box():
    L = (("line", 0.5),)
    recs = [_rec("C", "tucked", 0.25, L, 0.001, -0.002, 0.1, stops=[_stop()]),
            _rec("G", "tucked", 0.25, (("line", 0.2), ("turn", -30.0)), -0.004, 0.001, -0.3, U=["route_unfinished"]),
            _rec("G", "tucked", 0.25, L, 0, 0, 0, st="sweep_refused"), _rec("R", "tucked", 0.25, L, 0, 0, 0, st="error"),
            _rec("C", "tucked", 0.5, L, 0.001, 0.001, 0.1), _rec("G", "tucked", 0.5, L, 0.0, 0.0, 0.0, U=["collision"]),
            _rec("C", "pregrasp", 0.25, L, 0.003, 0.0, 0.2)]
    end, unl = E.aggregate(recs)
    k = end["per"]["tucked/0.25"]
    assert k["n"] == 2 and not k["valid"] and k["counts"] == dict(n_total=4, n_error=1, n_refused=1) and k["U_kinds"] == ["route_unfinished"]                       # a route_unfinished run is kept
    assert k["box"] == dict(dx_m=[-0.004, 0.004], dy_m=[-0.002, 0.002], dyaw_deg=[-0.3, 0.3])
    assert k["signed"]["dx_m"] == [-0.004, 0.001] and k["covered"] == dict(n_segments_max=2, line_m_max=0.5, turn_deg_max=30.0)
    assert k["n_sweep_refused"] == {"G": 1} and k["n_error"] == {"R": 1}                              # counted, not in n
    assert set(k["by_family"]) == {"C", "G"} and k["by_family"]["C"]["n"] == 1
    assert not end["per"]["tucked/0.5"]["valid"]                                                      # a contact invalidates the key (wheel_liftoff does not since USER 11-22: test_path_dev.test_hover_is_not_a_failure_but_other_kinds_are)
    assert end["n_valid_keys"] == 1 and end["n"] == 1 and end["box"]["dx_m"] == [-0.003, 0.003] and end["tag"] == "MEASURED"
    u = unl["arms"]["tucked"]["per_cmd"]["0.25"]
    assert u["n"] == 2 and u["n_stops"] == 1 and u["a_lin"] == 0.6 and u["alpha"] == 0.9 and u["a_lin_route"] == 0.3 and u["U_kinds"] == []
    assert "extra_overshoot_m" not in unl["arms"]["tucked"]["per_cmd"].get("0.5", {})              # no stops there: no stop fields
    # no valid key: the top-level box is omitted
    end2, _ = E.aggregate([_rec("C", "tucked", 0.25, L, 0, 0, 0, U=["collision"])])
    assert "box" not in end2


def test_covers_and_grasp_rows_copy_agree():
    from world_model.v2.backends import grasp_rows as GR
    cov = dict(n_segments_max=2, line_m_max=0.5, turn_deg_max=30.0)
    for route in ((("line", 0.5),), (("line", 0.6),), (("turn", -31.0),), (("line", 0.1), ("turn", 10.0), ("line", 0.1)), (("line", -0.5), ("turn", 30.0))):
        assert E.covers(cov, route) == GR.covers(cov, route)
    assert E.covers(cov, (("line", 0.5),)) == "" and "segments" in E.covers(cov, (("line", 0.1),) * 3) and "line" in E.covers(cov, (("line", 0.6),)) and "turn" in E.covers(cov, (("turn", 31.0),))
    assert E.covers({}, (("line", 0.1),)) == "covered malformed"
