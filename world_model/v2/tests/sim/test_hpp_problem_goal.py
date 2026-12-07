"""Step 6 gate: backends/hpp_problem.build_problem(goal=GoalSpec).  For drawn box_bookcase worlds the problem built from the goal the TASK states, written as a GoalSpec
(backends/hpp_goal.goal_spec_of_task), is the problem the old call path builds (same problem.json after the out-dir paths are normalised, same HPP content key); a GoalSpec with another goal
region changes exactly the goal fields.  The HPP server is NOT started.  SIMULATION ONLY."""
import json
import pathlib

import pytest

from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_goal as HG
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.core.types import PlanRefused
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.planners import hpp_planner as HPL

WORLDS = (1, 2, 3)          # drawn worlds with a hold pose (worlds 0, 4-8 have none: grasp_unreachable)


def _read(pj):
    P = json.loads(pathlib.Path(pj).read_text())
    out = P["out_dir"]
    return json.loads(json.dumps(P).replace(out, "<OUT>"))




@pytest.mark.parametrize("wi", WORLDS)
def test_task_goal_as_goalspec_gives_the_same_problem(wi, tmp_path):
    _, w = behind_world("box_bookcase", wi)
    old = HPR.build_problem(tmp_path / "old", w, BSW, cmd=0.25, seed=0, task="box_bookcase")
    P_old = _read(old)
    goal = HG.goal_spec_of_task(dict(goal=dict(crate_pose=P_old["goal_crate_pose"], base_pose_route_end=P_old["goal"]["base_pose"]), supports=dict(goal="bookcase_l1_floor")))
    new = HPR.build_problem(tmp_path / "new", w, BSW, cmd=0.25, seed=0, goal=goal, task="box_bookcase")
    P_new = _read(new)
    assert P_new == P_old
    assert HPL.content_key(new) == HPL.content_key(old)


def test_a_different_goal_region_changes_only_the_goal_fields(tmp_path):
    _, w = behind_world("box_bookcase", 2)
    old = HPR.build_problem(tmp_path / "old", w, BSW, cmd=0.25, seed=0, task="box_bookcase")
    P_old = _read(old)
    goal = HG.goal_spec_of_task(dict(goal=dict(crate_pose=P_old["goal_crate_pose"], base_pose_route_end=P_old["goal"]["base_pose"]), supports=dict(goal="bookcase_l1_floor")))
    r = goal.obj_region
    import dataclasses
    from world_model.v2.core.types import PoseRegion
    moved = dataclasses.replace(goal, obj_region=PoseRegion("world", (r.lo[0] + 0.02, r.lo[1] - 0.01, r.lo[2]), (r.hi[0] + 0.02, r.hi[1] - 0.01, r.hi[2]), r.yaw))
    new = HPR.build_problem(tmp_path / "moved", w, BSW, cmd=0.25, seed=0, goal=moved, task="box_bookcase")
    P_new = _read(new)
    diff = {k for k in P_old if P_old[k] != P_new[k]}
    assert diff == {"goal_crate_pose", "goal"}, diff
    assert P_new["goal_crate_pose"][0] == pytest.approx(P_old["goal_crate_pose"][0] + 0.02) and P_new["goal_crate_pose"][1] == pytest.approx(P_old["goal_crate_pose"][1] - 0.01)
    assert P_new["goal"]["goal_xy"] == pytest.approx(P_new["goal_crate_pose"][:2]) and P_new["goal"]["base_region"] == P_old["goal"]["base_region"]
    assert HPL.content_key(new) != HPL.content_key(old)


def test_another_goal_support_is_refused(tmp_path):
    import dataclasses
    _, w = behind_world("box_bookcase", 2)
    old = HPR.build_problem(tmp_path / "old", w, BSW, cmd=0.25, seed=0, task="box_bookcase")
    P = _read(old)
    goal = HG.goal_spec_of_task(dict(goal=dict(crate_pose=P["goal_crate_pose"], base_pose_route_end=P["goal"]["base_pose"]), supports=dict(goal="bookcase_l1_floor")))
    with pytest.raises(PlanRefused) as e:
        HPR.build_problem(tmp_path / "x", w, BSW, cmd=0.25, seed=0, goal=dataclasses.replace(goal, support_id="counter2"), task="box_bookcase")
    assert e.value.info["reason"] == "goal_support"
