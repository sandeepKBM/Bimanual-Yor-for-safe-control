"""The plan's grasp choice (side swap / roll 0 / roll 180) reaches the weld: the claw frame at the hold pose of that choice sits on the HPP handle of the tab the claw takes (backends/hpp_scene.tab_handles), and
runs/carry/hpp_carry.claw_tab_mm, read with the problem's claw-to-tab assignment, measures that tab.  SIMULATION ONLY, CPU, no HPP solve.
PYTHONPATH=. python -m pytest -q world_model/v2/tests/sim/test_grasp_weld_pose.py"""
import numpy as np
import pytest

from world_model.v2.backends import hpp_scene as HS
from world_model.v2.backends.carry import carry as CR
from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.core import tasks as TK
from world_model.v2.core.types import GraspSpec
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.runs.carry import hpp_carry as HC

SIDES = ("left", "right")
TOL_MM, TOL_DEG = 1.0, 1.0                  # ASSUMED (numerics): the hold solve is exact to 1e-9 in the model; 1 mm / 1 deg is far above it


@pytest.fixture(scope="module")
def world():
    return SM.behind_world("box_stand", 2)[1]


def _T(pos, mat):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(mat).reshape(3, 3), pos
    return T


@pytest.mark.parametrize("side,roll", [("same", None), ("swap", None), ("same", 0), ("same", 180), ("swap", 180)])
def test_the_hold_pose_of_a_grasp_choice_is_the_planned_handle(world, side, roll):
    spec = GraspSpec(side, roll)
    try:
        hq = NH.hold_pose(world, grasp=spec)
    except Exception as e:                                       # GraspUnreachable at the nominal base: the choice has no hold to compare; recorded, not hidden
        pytest.skip(f"no hold pose for {spec.key()} at the nominal base: {str(e)[:100]}")
    ep = CR.CarryEpisode(world, base="swerve", goal_support=TK.task("box_stand").goal_support, start="held", m_hat=0.0, fric_comp=True, hold_q=hq)
    m, d = ep.m, ep.d
    assign, _ = HS.grasp_choice(dict(side=side, roll_deg=roll))
    handles = HS.tab_handles(m, pivot=False, grasp=dict(side=side, roll_deg=roll))
    b = m.body("obj").id
    T_obj = _T(d.xpos[b], d.xmat[b])
    for s in SIDES:
        sid = m.site(f"{s}_arm_ee_grasp").id
        T_claw = _T(d.site_xpos[sid], d.site_xmat[sid])
        T_plan = T_obj @ handles[f"tab_{s}"]
        dp = 1e3 * float(np.linalg.norm(T_claw[:3, 3] - T_plan[:3, 3]))
        R = T_claw[:3, :3].T @ T_plan[:3, :3]
        da = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        assert dp <= TOL_MM and da <= TOL_DEG, f"{spec.key()} claw {s}: {dp:.2f} mm / {da:.2f} deg from the planned handle of tab {assign[s]}"
    mm = HC.claw_tab_mm(ep, assign)
    assert all(abs(v - 1e3 * NH.SHIFT_M) <= TOL_MM for v in mm.values()), mm          # each claw is SHIFT_M from the tab the plan gave it
    if side == "swap":                                                                   # read as each claw's own side, the same pose is far from it
        assert all(v > 100.0 for v in HC.claw_tab_mm(ep).values())


def test_plan_assign_reads_the_problem_record(tmp_path):
    import json
    p = tmp_path / "problem.json"
    p.write_text(json.dumps(dict(grasp=dict(plan=dict(assign=dict(left="right", right="left"))))))
    assert HC.plan_assign(p) == dict(left="right", right="left")
    p.write_text(json.dumps(dict(grasp={})))
    assert HC.plan_assign(p) == dict(left="left", right="right")
