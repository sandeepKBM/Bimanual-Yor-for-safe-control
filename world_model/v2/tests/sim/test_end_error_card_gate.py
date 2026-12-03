"""Owner gate of nero/base/end_error_card.py with physics, short (one world, one 0.05 m line at command 0.25).  SIMULATION ONLY, CPU, no network.

  test_constants_match_the_sim   DT / the branch stride / the accel filter length are the carry's, the driver's and the G0 monitor's
  test_one_run_is_finite         a G-family run on the open floor: status ok, finite error and peaks, no U other than route_unfinished
  test_stops_do_not_perturb_route the counterfactual stops (snapshot -> base_stop -> restore) leave the route result bit-identical, and every stop comes to rest
"""
import math

import numpy as np
import pytest

from world_model.v2.runs import end_error_card as E


def _job(stops):
    return dict(job_id="T-0", family="G", world=5, cell=[0.05, 0.0, 0.0], route=None, arms="tucked", pose_ix=0, open=True, stops=stops, cmds=[0.25])


def test_constants_match_the_sim():
    from world_model.v2.envs.table_behind import base_episode as SM
    from world_model.v2.robots.yor_base import drive as DR
    from world_model.v2.backends.carry import carry as CR
    assert E.DT == CR.DT == DR.DT and E.STOP_STRIDE_S == DR.BRANCH_PERIOD_S and E.ACC_SMOOTH == SM.G0Monitor.SMOOTH
    import world_model.v2.core.base_box as BX
    assert tuple(E.CMDS) == tuple(BX.CARD_GRID)


@pytest.fixture(scope="module")
def runs():
    return E.run_one(_job(False), 0.25, {}), E.run_one(_job(True), 0.25, {})


def test_one_run_is_finite(runs):
    r = runs[0]
    assert r["status"] == "ok" and set(r["U_kinds"]) <= E.OK_KINDS, (r["status"], r.get("why"), r.get("U_kinds"))
    assert all(math.isfinite(v) for v in r["err"].values()) and abs(r["err"]["dx_m"]) < 0.02 and abs(r["err"]["dyaw_deg"]) < 2.0
    assert r["tilt_max_deg"] < 5.0 and r["a_lin_route"] is not None and 0.0 < r["a_lin_route"] < 2.0 and r["alpha_route"] is not None and r["stops"] == []
    assert r["start_plan"][1] == pytest.approx(r["start_sim"][1], abs=1e-3) and abs(r["start_sim"][1] - E.OPEN_DPOSE[1]) < 1.0       # the run really stands at the open pose


def test_stops_do_not_perturb_route(runs):
    a, b = runs
    assert b["status"] == "ok" and len(b["stops"]) >= 3
    assert a["end"] == b["end"] and a["err"] == b["err"] and a["a_lin_route"] == b["a_lin_route"] and a["U_kinds"] == b["U_kinds"]
    assert all(s["at_rest"] and all(math.isfinite(s[k]) for k in ("extra_lin", "extra_ang", "settle_s", "a_g0", "alpha_g0", "lat_drift_m")) for s in b["stops"])
    assert all(s["U"] == [] for s in b["stops"]), [s["U"] for s in b["stops"]]
