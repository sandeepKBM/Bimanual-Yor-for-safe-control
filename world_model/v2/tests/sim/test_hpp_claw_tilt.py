"""tests/sim/test_hpp_claw_tilt.py -- the HPP-env half of the claw tilt (claw-tilt 2026-12-15; the frame / mask / export half is tests/fast/test_hpp_claw_tilt.py).  Needs planners/hpp.HPP_PYTHON.

  read      planners/hpp/tilt_check.py on the nominal box_stand problem: JG sampled with the tilt free is inside [-10, +30] deg; JG re-projected at tilt -10, 0, 15, 30 reads back that tilt (0.01 deg),
            the claw frame sits at the tab centre (pivot residual <= 1 mm) and the world approach direction of each claw equals nyu_hold.solve's definition
            (Ro @ Rx(+-p) @ APPROACH, left +p / right -p; p > 0 = tips down: approach z = -sin p)
  bounds    with the range narrowed to [hi + 5, hi + 10] the same draw is rejected (no config, fails["tilt"] counts it)
  solve     the nominal box_stand plan (seed 0) through planners/hpp_planner.run: every part ok, the solved tilt in range on both claws, the tilt constant along P1-P3 (<= server.TILT_TOL_DEG), the grasp
            residual of the closed chain small, each claw's jaw angle = hold_opening(pitch=|its tilt|) exactly, the claw-crate clearance >= 5 mm, the legs along the SOLVED approach, solution["tilt"] in _meta
"""
import json
import os
import pathlib
import subprocess

import numpy as np
import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.core import base_box as BX
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.planners.hpp import HPP_PYTHON
from world_model.v2.robots.nero_arm import travel_pose as AP

READ_DEG = 0.01           # the tilt read back after a projection to 1e-4 (rad on the log6 rows): 0.0057 deg
APPROACH_TOL = 1e-4
PIVOT_M = 1e-3            # ASSUMED: the claw frame within 1 mm of the tab centre (the projection error threshold is 1e-4)
TILTS = (-10.0, 0.0, 15.0, 30.0)
EDGES = (-10.1, 29.9, 30.1)   # just outside / inside the inner range [lo + tol, hi - tol] and the user range [-10, 30]
TILT_TOL_DEG = 0.2        # = planners/hpp/server.TILT_TOL_DEG (ASSUMED)

pytestmark = pytest.mark.skipif(not pathlib.Path(HPP_PYTHON).exists(), reason="HPP env missing")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    _, w = behind_world("box_stand", 0, nominal=True)
    seed_arms, _ = BSW.hold_guess(w, "box_stand")
    out = tmp_path_factory.mktemp("tilt")
    pj = HPR.build_problem(out, w, BSW, cmd=BX.ROUTE_CMD, seed=0, task="box_stand", grasp=True, start_arms=AP.TUCKED_Q, seed_arms=seed_arms)
    return pathlib.Path(pj)


@pytest.fixture(scope="module")
def check(built):
    res = built.parent / "tilt_check.json"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(PYTHONHASHSEED="0", OMP_NUM_THREADS="1", BIMANUAL_NO_NETWORK="1")
    script = pathlib.Path(__file__).resolve().parents[2] / "planners" / "hpp" / "tilt_check.py"
    r = subprocess.run([HPP_PYTHON, str(script), str(built), str(res)] + [f"{t:g}" for t in TILTS + EDGES], capture_output=True, text=True, env=env, timeout=900)
    assert res.exists(), r.stderr[-1500:]
    return json.loads(res.read_text())


def _quat_R(q7):
    x, y, z, w = q7[3:7]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def test_natural_tilt_is_in_range(check):
    nat = check["natural"]
    assert nat is not None
    lo, hi = check["range_deg"]
    for s in ("left", "right"):
        assert lo <= nat["tilt"][s]["tilt_deg"] <= hi
        assert nat["tilt"][s]["off_axis_rad"] <= 1e-4 and nat["tilt"][s]["pivot_m"] <= PIVOT_M


@pytest.mark.parametrize("t", TILTS)
def test_read_tilt_matches_nyu_hold_convention(check, t):
    row = check["fixed"][f"{t:g}"]
    assert row["projected"], f"no projection at tilt {t} in {row['starts']} starts"
    Ro = _quat_R(check["crate_pose"])
    for s in ("left", "right"):
        assert abs(row["tilt"][s]["tilt_deg"] - t) <= READ_DEG
        assert row["tilt"][s]["pivot_m"] <= PIVOT_M and row["tilt"][s]["off_axis_rad"] <= 1e-3
        a = np.deg2rad(t) * (1.0 if s == "left" else -1.0)                                  # nyu_hold.solve: +p for the left tab, -p for the right
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])
        want = Ro @ (Rx @ NH.APPROACH[s])
        assert np.allclose(row["approach"][s], want, atol=APPROACH_TOL)
        assert row["approach"][s][2] == pytest.approx(-np.sin(np.deg2rad(t)), abs=APPROACH_TOL)    # tips down: the approach points below the horizon by t


def test_range_slack_never_extends_the_user_range(check):
    """a tilt past the user range [-10, 30] deg is rejected at JG even inside the constancy tolerance (30.1 and -10.1 deg), and so is a tilt inside the user range but outside the
    inner range [lo + tol, hi - tol] (29.9)."""
    for t in EDGES:
        row = check["fixed"][f"{t:g}"]
        assert row["projected"], f"no projection at tilt {t}"
        assert row["tilt"]["left"]["tilt_deg"] == pytest.approx(t, abs=READ_DEG)
        assert row["jg_accepts"] is False, t
    assert check["fixed"]["30.1"]["in_range"] is False and check["fixed"]["-10.1"]["in_range"] is False
    assert check["fixed"]["29.9"]["in_range"] is True
    for t in (-10.0, 0.0, 15.0):
        assert check["fixed"][f"{t:g}"]["jg_accepts"] is (t != -10.0)


def test_tilted_projection_refuses_a_free_crate(check):
    assert check["free_crate_raises"] is True


def test_claw_crate_check_rejects_and_names_the_refusal(check):
    r = check["claw_crate_refusal"]
    assert r["config_returned"] is False and r["fails"]["claw_crate"] > 0 and r["reason"] == "claw_crate_collision"
    assert check["claw_crate_clear_nominal_m"] >= 0.005, check["claw_crate_clear_nominal_m"]           # the natural JG keeps the 5 mm


def test_out_of_range_tilt_is_rejected(check):
    r = check["rejected"]
    assert r["config_returned"] is False and r["fails"]["tilt"] > 0


def test_server_solves_box_stand_with_a_tilt(built):
    from world_model.v2.planners import hpp_planner as HPL
    r = HPL.run(str(built), cache_dir=str(built.parent / "cache"))
    for n in ("G0", "G1", "G2", "P1", "P2", "P3"):
        assert r[n]["stats"]["ok"], n
    tl = r["_meta"]["tilt"]
    lo, hi = tl["range_deg"]
    assert all(lo <= v <= hi for v in tl["tilt_deg"].values())
    for s in ("left", "right"):                                          # each claw's fingers at the EXACT hold opening of its own tilt (no grid)
        assert tl["finger_theta_rad"][s] == NH.hold_opening(pitch=abs(tl["tilt_deg"][s]))["theta"]
    for n in ("P1", "P2", "P3"):                                         # the tilt is the grasp leaf's constant
        tb = r[n]["stats"]["claw_tilt_deg"]
        for s in ("left", "right"):
            assert lo <= tb[s]["min"] and tb[s]["max"] <= hi          # exact range, no slack
            assert max(abs(tb[s]["min"] - tl["tilt_deg"][s]), abs(tb[s]["max"] - tl["tilt_deg"][s])) <= TILT_TOL_DEG
        assert r[n]["stats"]["min_claw_crate_pair_m"] >= 0.005 - 1e-5          # the closed claw vs the crate (all but the gripped tab): the 5 mm of grasp.tilt.claw_crate_clear_m
        assert r[n]["stats"]["closed_chain_residual_max_m"] <= 2e-3 and r[n]["stats"]["closed_chain_residual_max_rad"] <= 2e-3
    if not r["G2"]["leg"].get("bent"):
        assert r["G2"]["leg"]["max_err"] <= 1e-5
