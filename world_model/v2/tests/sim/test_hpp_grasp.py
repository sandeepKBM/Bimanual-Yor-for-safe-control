"""tests/sim/test_hpp_grasp.py -- HPP grasp mode (USER 2026-11-28 "ofc for 2 and 3": HPP plans the grasp).

  handles   hpp_scene.tab_handles (built from the crate geometry, no hold solve) equal the hold-derived handles (T_obj^-1 T_ee at
            base_sweep.hold_q) on the nominal world and drawn world 3 within the hold IK tolerance (TOL_HANDLE_M / TOL_HANDLE_DEG)
  problem   a grasp-mode problem.json of a grasp_unreachable world (drawn world 0: no hold pose at its start base) builds: mode "grasp", the start
            arms in q_robot, the pre-grasp offset from its USER 11-27 source, one tab geom per side
  server    grasp mode of drawn world 3 (solved on 11-28, G1 in 6 s) through planners/hpp_planner.run with SHORT budgets, seed 0, both base
            solves: a solution (a refusal fails the test) with every part's sampled stats ok and a straight grasp leg (claw path off its line
            <= TOL_LINE_M) unless the leg is bent.  base_solve "free" (USER 2026-11-29): the grasp junction records base_solve "free" and the
            base pose it solved; "locked": the 11-28 record (draw 0 = the start pose, offset 0)
"""
import json
import pathlib

import mujoco
import numpy as np
import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_export as HE
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.backends import hpp_scene as HS
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.planners import approach as AP
from world_model.v2.planners.hpp import HPP_PYTHON

TOL_HANDLE_M = 1e-3       # USER 2026-11-28: the hold IK tolerance band (measured 11-28: 0.63-0.67 mm on worlds nominal, 2, 3, 9)
TOL_HANDLE_DEG = 0.1      # USER 2026-11-28 (measured 11-28: 0.05 deg)
SHORT_BUDGET_S = 60.0     # USER 2026-11-28: G1 of drawn world 3 solved in 6 s (11-28)
TOL_LINE_M = 1e-5         # USER 2026-11-28: the leg's DLS solves each step to 1e-8 (log6 norm)


def _rot_deg(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1.0) / 2.0, -1.0, 1.0))))


@pytest.mark.parametrize("wi,nominal", [(0, True), (3, False)])
def test_tab_handles_equal_hold_handles(wi, nominal):
    _, w = behind_world("box_bookcase", wi, nominal=nominal)
    m = BSW._episode(w).m
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    T_obj = HS.obj_pose(m)
    ee = HS.ee_frames(m, d, BSW.hold_q(w))
    built = HS.tab_handles(m)
    for s in HE.SIDES:
        Th = HE._Tinv(T_obj) @ ee[s]
        Tb = built[f"tab_{s}"]
        assert np.linalg.norm(Tb[:3, 3] - Th[:3, 3]) <= TOL_HANDLE_M
        assert _rot_deg(Tb[:3, :3], Th[:3, :3]) <= TOL_HANDLE_DEG


def test_grasp_problem_of_unreachable_world(tmp_path):
    _, w = behind_world("box_bookcase", 0, nominal=False)
    pj = HPR.build_problem(tmp_path / "p", w, BSW, cmd=0.25, grasp=True, start_arms=AP.TUCKED_Q, task="box_bookcase")
    P = json.loads(pathlib.Path(pj).read_text())
    assert P["mode"] == "grasp"
    G = P["grasp"]
    assert G["pregrasp_m"] == pytest.approx(HE.CLAW_CLEARANCE_M + HS.HANDLE_CLEARANCE_M)
    for s in ("left", "right"):
        assert [P["q_robot"][i] for i in P["mapping"][s]] == pytest.approx(list(AP.TUCKED_Q[s]))
        assert G["tabs"][s] in P["pairs"]["crate_geoms"]
        assert np.linalg.norm(G["approach"][s]) == pytest.approx(1.0)
    assert G["tabs"]["left"] != G["tabs"]["right"]


@pytest.mark.parametrize("base_solve", ["free", "locked"])
def test_grasp_mode_server(tmp_path, base_solve):
    if not pathlib.Path(HPP_PYTHON).exists():
        pytest.skip("HPP env missing")
    from world_model.v2.planners import hpp_planner as HPL
    _, w = behind_world("box_bookcase", 3, nominal=False)
    pj = HPR.build_problem(tmp_path / "p", w, BSW, cmd=0.25, seed=0, task="box_bookcase", grasp=True, start_arms=AP.TUCKED_Q, seed_arms=BSW.hold_q(w),
                           budget={k: SHORT_BUDGET_S for k in ("G0", "G1", "P1", "P2", "P3")}, base_solve=base_solve)
    r = HPL.run(pj, parts=["G0", "G1", "G2", "P1"], cache_dir=str(tmp_path / "cache"))
    for n in ("G0", "G1", "G2", "P1"):
        assert r[n]["stats"]["ok"], n
    g = json.loads((tmp_path / "p" / "solution.json").read_text())["junctions"]["grasp"]
    if base_solve == "free":                                       # USER 2026-11-29: the base pose comes out of the JG projection
        assert g["base_solve"] == "free" and len(g["base_pose"]) == 3
    else:                                                          # the 11-28 record: draw 0 = the start pose
        assert g["base_solve"] == "locked" and g["draw"] == 0 and g["offset"] == pytest.approx([0.0, 0.0, 0.0])
    # the leg: each claw on its approach line (the server's DLS residual, log6 norm, max over the steps); base and crate fixed along it
    if not r["G2"]["leg"].get("bent"):
        assert r["G2"]["leg"]["max_err"] <= TOL_LINE_M
    hq = r["G2"]["hpp_q"]
    assert np.abs(hq[:, -7:] - hq[0, -7:]).max() <= 1e-9
    assert np.abs(hq[:, :4] - hq[0, :4]).max() <= 1e-9


from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    """step 5: BASE_END_ERROR_CARD is None until re-measured; stand-in card (test data, not a measurement): margin 0, tagged SYNTHETIC TEST FIXTURE (stack/tests/synthetic_card.py)."""
    return synthetic_loaded_card_module
