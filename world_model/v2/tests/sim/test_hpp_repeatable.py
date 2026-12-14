"""The same HPP problem gives the same junctions at every start, whatever PYTHONHASHSEED the caller has (planners/hpp_planner._env fixes it).
Needs the HPP env (westeros).  SIMULATION ONLY, CPU."""
import json
import pathlib
import subprocess

import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.planners import hpp_planner as HPL
from world_model.v2.planners.hpp import HPP_PYTHON
from world_model.v2.robots.nero_arm import travel_pose as TP
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: F401


@pytest.mark.skipif(not pathlib.Path(HPP_PYTHON).exists(), reason="HPP env not installed")
def test_same_problem_same_junctions(tmp_path, monkeypatch, synthetic_loaded_card_module):  # noqa: F811
    _, w = behind_world("box_stand", 2, nominal=True)
    pj = HPR.build_problem(tmp_path / "p", w, BSW, cmd=0.1, seed=0, task="box_stand", grasp=True, start_arms=TP.TUCKED_Q, seed_arms=BSW.hold_q(w))
    got = []
    for k, caller in enumerate(("0", "3", "8", "random")):           # 3 and 8 order the constraints differently from 0
        monkeypatch.setenv("PYTHONHASHSEED", caller)
        out = tmp_path / f"s{k}.json"
        subprocess.run([HPP_PYTHON, str(HPL.SERVER), str(pj), str(out), "--junctions-only"], env=HPL._env(), capture_output=True, timeout=600)
        d = json.loads(out.read_text())
        got.append((d.get("refused"), d["junction_q"]))
    assert all(g == got[0] for g in got[1:])
