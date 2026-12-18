"""The nominal box_shelf grasp problem (seed 0) re-planned with the HPP server: the G1 refusal becomes a typed record.  The problem is BUILT here with the current hpp_problem (2026-12-15: the saved
tilt_gate3 problem.json predates the claw-tilt `fingers` block and the server now KeyErrors on it).  With the current claw-tilt design the nominal shelf grasp is refused at G1 as `no_junction`
(the grasp sampler's projection fails; the old design refused as `no_path`, whose record is tested on synthetic refusals in tests/fast/test_failure_record.py).  Needs the HPP env; minutes.
PYTHONPATH=. python -m pytest -q world_model/v2/tests/sim/test_failure_record_shelf.py   The G1 / G2 budgets are cut to 15 s."""
import json
import pathlib
import subprocess

import pytest

from world_model.v2.backends import failure_record as FR
from world_model.v2.core.types import PlanRefused
from world_model.v2.planners import hpp_planner as HPL

pytestmark = pytest.mark.skipif(not pathlib.Path(HPL.HPP_PYTHON).exists(), reason="needs the HPP env")


def test_shelf_g1_refusal_record(tmp_path):
    from world_model.v2.backends import base_sweep as BSW, hpp_problem as HPR
    from world_model.v2.core import base_box as BX
    from world_model.v2.robots.nero_arm import travel_pose as AP
    pj = pathlib.Path(HPR.build_problem(tmp_path / "p", BSW.world_default("box_shelf"), BSW, cmd=BX.ROUTE_CMD, seed=0, task="box_shelf", grasp=True, start_arms=AP.TUCKED_Q))
    P = json.loads(pj.read_text())
    P["budget_s"]["G1"] = P["budget_s"]["G2"] = 15.0
    pj.write_text(json.dumps(P))
    sj = tmp_path / "solution.json"
    r = subprocess.run([HPL.HPP_PYTHON, str(HPL.SERVER), str(pj), str(sj), "--seed", "0", "--parts", "G0,G1,G2"], capture_output=True, text=True, timeout=900, env=dict(HPL._env()))
    assert sj.exists(), r.stderr[-800:]
    sol = json.loads(sj.read_text())
    assert sol["refused"] in ("no_path", "no_junction") and sol["part"] == "G1", (sol.get("refused"), sol.get("part"), sol.get("detail"))
    ri = HPL._with_config18(sol["refused_info"], P["mapping"])
    ref = PlanRefused(f"hpp: {sol['refused']} in G1", reason="hpp_no_path", part="G1", detail=sol["detail"], server_reason=sol["refused"], workers=[dict(seed=0)], refused_info=ri)
    rec = FR.record_from(_Rej(ref), None, None, "box_shelf")
    ev = rec["evidence"]
    assert rec["part"] == "G1" and rec["kind"] in FR.KINDS and rec["kind"] != "other" and rec["summary"], rec
    if sol["refused"] == "no_path":
        assert rec["kind"] in ("no_path_blocked", "no_path_timeout") and ev["straight_line_valid_frac"]["tag"] == "SAMPLED" and len(rec["config"]) == 18
    else:
        assert ev["junction"]["tag"] == "SAMPLED" and ev["junction"]["value"]["fail_counts"], ev


class _Rej(Exception):
    def __init__(self, ref):
        super().__init__("planner")
        self.stage, self.reasons, self.__cause__ = "planner", [str(ref), "reason=hpp_no_path", "part=G1"], ref
