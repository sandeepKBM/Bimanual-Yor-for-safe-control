"""tests/sim/test_hpp_wb.py -- H5: an HPP grasp-mode plan of drawn world 3 (planned here with short budgets), timed by planners/hpp_plan and run
in the sim through ("wb_track", refs, T) (runs/hpp_wb_smoke).

  runs      every part runs through wb_track (smoke on one world, not a rate)
  still     a part whose base reference stands still (P1) does not count as base motion (no load_world_contact at the lift)
  steers    the no-hold steering of the tracker: the base error of P3 (reference still) shrinks over the part (11-29: it stayed at 101.4 mm
            when a gated twist below v_hold held every steer)
  in_R      (xfail, open: USER question 11-29) the episode ends in R with no violation.  It does not yet: at a steer swing past a module's
            +-pi joint limit the alignment gate stalls the base for ~0.8 s while the reference runs on (P2 base error 84-140 mm, 11-29)
"""
import json
import pathlib

import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.planners import approach as AP
from world_model.v2.planners.hpp import HPP_PYTHON

SHORT_BUDGET_S = 60.0     # USER 2026-11-28 (as test_hpp_grasp)


@pytest.fixture(scope="module")
def wb_run(tmp_path_factory):
    if not pathlib.Path(HPP_PYTHON).exists():
        pytest.skip("HPP env not installed")
    from world_model.v2.planners import hpp_planner as HPL
    from world_model.v2.runs import hpp_wb_smoke as WS
    tmp_path = tmp_path_factory.mktemp("wb")
    _, w = behind_world("box_bookcase", 3, nominal=False)
    pj = HPR.build_problem(tmp_path / "p", w, BSW, seed=0, grasp=True, start_arms=AP.TUCKED_Q, seed_arms=BSW.hold_q(w),
                           budget={k: SHORT_BUDGET_S for k in ("G0", "G1", "P1", "P2", "P3")})
    HPL.run(pj, parts=["G0", "G1", "G2", "P1", "P2", "P3"], cache_dir=str(tmp_path / "cache"))
    out = tmp_path / "wb.json"                                   # load_solution reads <dir>/workers/*/solution.json, then <dir>/solution.json
    assert WS.main(["--world", "3", "--solution-dir", str(tmp_path / "p"), "--out", str(out)]) == 0
    return json.loads(out.read_text())


def test_wb_track_runs(wb_run):
    r = wb_run
    assert set(r["parts"]) >= {"G1", "G2", "P1", "P2", "P3"}
    assert r["parts"]["P1"]["base"]["moves"] is False
    s = r["parts"]["P3"]["base"]["series"]["pos_err_m"]
    assert s[-1] < s[0]


@pytest.mark.xfail(strict=False, reason="open (11-29): base tracking stalls at steer swings past the +-pi joint limit; USER question pending")
def test_wb_track_ends_in_R(wb_run):
    assert wb_run["in_R"] is True and wb_run["viol"] is None, (wb_run["R_fail"], wb_run["viol"])
