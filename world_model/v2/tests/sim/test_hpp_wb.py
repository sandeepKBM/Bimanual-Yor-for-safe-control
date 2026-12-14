"""tests/sim/test_hpp_wb.py -- H5: an HPP grasp-mode plan of drawn world 3 (planned here with short budgets), timed by planners/hpp_plan and run
in the sim through ("wb_track", refs, T) (runs/hpp_wb_smoke).

  runs      every part runs through wb_track (smoke on one world, not a rate)
  still     a part whose base reference stands still (P1) does not count as base motion (no load_world_contact at the lift)
  steers    the no-hold steering of the tracker: the base error of P3 (reference still) shrinks over the part (11-29: it stayed at 101.4 mm
            when a gated twist below v_hold held every steer)
  recheck   the timed path of every part passes the server's coal stats with the planned needs, or is refused as hpp_timed_clearance;
            a deliberately broken timed path (crate 0.3 m into the floor on P2) is refused
  in_R      (xfail, not strict) the episode ends in R with no violation.  The HPP plan differs between runs (wall-clock budgets); before the
            path clock a steer swing past a module's +-pi range stalled the base (P2 error 84-140 mm, in_R 1 of 2 plans); with the clock the
            11-28 plan ends in R (P2 error max 11.7 mm).  One world: xfail until H6 measures it over worlds
"""
import json
import pathlib

import pytest

from world_model.v2.core import base_box as BX
from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.robots.nero_arm import travel_pose as AP
from world_model.v2.planners.hpp import HPP_PYTHON

SHORT_BUDGET_S = 60.0     # USER 2026-11-28 (as test_hpp_grasp)


@pytest.fixture(scope="module")
def wb_run(tmp_path_factory):
    if not pathlib.Path(HPP_PYTHON).exists():
        pytest.skip("HPP env not installed")
    from world_model.v2.planners import hpp_planner as HPL
    from world_model.v2.runs import hpp_wb_smoke as WS
    tmp_path = tmp_path_factory.mktemp("wb")
    _, w = behind_world("box_stand", 3, nominal=False)
    pj = HPR.build_problem(tmp_path / "p", w, BSW, cmd=0.25, seed=0, task="box_stand", grasp=True, start_arms=AP.TUCKED_Q, seed_arms=BSW.hold_q(w),
                           budget={k: SHORT_BUDGET_S for k in ("G0", "G1", "P1", "P2", "P3")})
    HPL.run(pj, parts=["G0", "G1", "G2", "P1", "P2", "P3"], cache_dir=str(tmp_path / "cache"))
    out = tmp_path / "wb.json"                                   # load_solution reads <dir>/workers/*/solution.json, then <dir>/solution.json
    assert WS.main(["--world", "3", "--cmd", "0.25", "--solution-dir", str(tmp_path / "p"), "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    r["_dir"] = str(tmp_path / "p")
    return r


def test_timed_recheck_ran(wb_run):
    """USER 2026-11-29 "yes to 1": every timed part was judged by the server's coal stats (a below-need part is a clean hpp_timed_clearance refusal)."""
    rc = wb_run["recheck"]
    assert rc is not None
    assert rc["ok"] or rc["reason"] == "hpp_timed_clearance", rc
    if rc["ok"]:
        assert set(rc["parts"]) >= {"G1", "G2", "P1", "P2", "P3"} and all(v["ok"] for v in rc["parts"].values())


def test_recheck_refuses_a_bad_timed_path(wb_run, tmp_path):
    """the recheck refuses (hpp_timed_clearance) when the timed P2 carries the crate 0.3 m into the floor (a deliberately broken path)."""
    from world_model.v2.core.types import PlanRefused
    from world_model.v2.planners import hpp_plan as HP
    from world_model.v2.planners import hpp_planner as HPL
    from world_model.v2.runs import hpp_wb_smoke as WS
    d = pathlib.Path(wb_run["_dir"])
    P = json.loads((d / "problem.json").read_text())
    parts, src = WS.load_solution(d)
    _B = BX.box_of(0.25)
    segs, _ = HP.segments(parts, (_B.v, _B.a, _B.w, _B.alpha), a_plan=1.0, cmd=0.25)
    rows = {k: v for k, v in HP.recheck_rows(segs, P["mapping"]).items() if k == "P2"}
    rows["P2"][:, -5] -= 0.3                                       # crate z (freeflyer x, y, z, quaternion: the last 7 entries)
    with pytest.raises(PlanRefused) as e:
        HPL.recheck(d / "problem.json", src, rows, tmp_path / "bad.json")
    assert e.value.info.get("reason") == "hpp_timed_clearance"


def test_wb_track_runs(wb_run):
    r = wb_run
    assert set(r["parts"]) >= {"G1", "G2", "P1", "P2", "P3"}
    assert r["parts"]["P1"]["base"]["moves"] is False
    s = r["parts"]["P3"]["base"]["series"]["pos_err_m"]
    assert s[-1] < s[0]


@pytest.mark.xfail(strict=False, reason="one world, plans differ between runs; measured over worlds in H6")
def test_wb_track_ends_in_R(wb_run):
    assert wb_run["in_R"] is True and wb_run["viol"] is None, (wb_run["R_fail"], wb_run["viol"])


from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    """step 5: BASE_END_ERROR_CARD is None until re-measured; stand-in card (test data, not a measurement): margin 0, tagged SYNTHETIC TEST FIXTURE (stack/tests/synthetic_card.py)."""
    return synthetic_loaded_card_module
