"""box_bookcase_v2 = box_bookcase with the bookcase layout the user approved on 11-23 (T7CY3), carried as DATA of the task (TaskDef.world_kw), so any process that builds a world
from the task name gets it.

  test_v2_scene_geoms_equal_reference   the compiled v2 scene of world 2 has the geoms the 11-24 layout sim recorded (bookcase_layout_sim_2026-11-24/w02.json, 4-decimal rounding)
  test_box_bookcase_unchanged           box_bookcase: task facts, geoms, goal of worlds 0 and 2 equal the values printed at commit 2432b51 (before box_bookcase_v2 existed)
  test_spawn_worker_gets_v2_layout      a spawn worker (as tilt_measure's pool) building world 2 / a measurement world of box_bookcase_v2 has the v2 fields and geometry
  test_v2_goal_and_oracle_plan          the goal (place_pose_xy / base_sweep.goal) and the mock oracle plan of world 2 compile and end within the compile goal tolerance; the full compile fails closed on the missing loaded card key
  test_episode_task_name                a CarryEpisode names its own task: box_bookcase_v2 world -> box_bookcase_v2, box_bookcase world -> box_bookcase
"""
import multiprocessing as mp

import numpy as np
import pytest

from world_model.v2.backends import base_sweep as BW
from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.core import tasks as TK
from world_model.v2.envs.table_behind import worlds as SM

V2, V1 = "box_bookcase_v2", "box_bookcase"
GEOMS = ("pan_table_top", "counter", "counter2", "bookcase_side_left", "bookcase_side_right", "bookcase_l1_floor", "bookcase_l1_base")

# bookcase_layout_sim_2026-11-24/w02.json episode_geoms[0] (the episode built with the layout; size / pos rounded to 4 decimals there), with the v2 object y offset
# scaled by 0.12/0.15 (USER 11-26 "Scale by counter width", 4d505df): the bookcase follows the object y (-0.7 mm in world 2)
REF_V2_W2 = {
    "pan_table_top": dict(size=[0.3, 0.45, 0.01], pos=[0.5, -0.21, 0.68]),
    "counter": dict(size=[0.2, 0.12, 0.03], pos=[0.33, -0.22, 0.7611]),
    "bookcase_side_left": dict(size=[0.225, 0.01, 0.7492], pos=[-2.1582, 0.4402, 0.7564]),
    "bookcase_side_right": dict(size=[0.225, 0.01, 0.7492], pos=[-2.1288, -0.7794, 0.7564]),
    "bookcase_l1_floor": dict(size=[0.225, 0.15, 0.01], pos=[-2.1435, -0.1696, 0.7811]),
    "bookcase_l1_base": dict(size=[0.225, 0.6, 0.01], pos=[-2.1435, -0.1696, 0.6311]),
}
# box_bookcase at 2432b51 (printed before the edit): goal xy and geoms of world 0 and 2
REF_V1 = {
    0: dict(goal_xy=[-2.082902, -0.272433],
            geoms={"bookcase_l1_floor": dict(pos=[-2.124087, -0.272433, 0.819669], size=[0.225, 0.15, 0.01]),
                   "bookcase_side_left": dict(pos=[-2.151967, 0.286872, 0.800799], size=[0.225, 0.01, 0.793646]),
                   "counter": dict(pos=[0.33, -0.22, 0.799669], size=[0.2, 0.15, 0.03]), "pan_table_top": dict(pos=[0.5, -0.21, 0.75], size=[0.3, 0.45, 0.01])}),
    2: dict(goal_xy=[-2.086623, -0.168928],
            geoms={"bookcase_l1_floor": dict(pos=[-2.113471, -0.168928, 0.78113], size=[0.225, 0.15, 0.01]),
                   "bookcase_side_left": dict(pos=[-2.126954, 0.39091, 0.756356], size=[0.225, 0.01, 0.749203]),
                   "counter": dict(pos=[0.33, -0.22, 0.76113], size=[0.2, 0.15, 0.03]), "pan_table_top": dict(pos=[0.5, -0.21, 0.75], size=[0.3, 0.45, 0.01])}),
}
ROUTE_RB = (("RB", (("line", -0.5), ("turn", 180.0), ("line", 1.0), ("line", 0.25))),)


def _geoms(world):
    m = BS.compose(world)
    out = {}
    for j in range(m.ngeom):
        nm = m.geom(j).name
        if nm in GEOMS or nm.startswith("bookcase_"):
            out[nm] = dict(size=[float(x) for x in m.geom_size[j]], pos=[float(x) for x in m.geom_pos[j]])
    return out


def test_v2_scene_geoms_equal_reference():
    w = SM.behind_world(V2, 2)[1]
    g = _geoms(w)
    for nm, ref in REF_V2_W2.items():
        assert np.allclose(g[nm]["size"], ref["size"], atol=1e-4), (nm, g[nm]["size"], ref["size"])
        assert np.allclose(g[nm]["pos"], ref["pos"], atol=1e-4), (nm, g[nm]["pos"], ref["pos"])
    assert "counter2" not in g                                        # the bookcase replaces counter 2


def test_box_bookcase_unchanged():
    t = TK.task(V1)
    assert t.routes == ROUTE_RB and t.insert_m == 0.05 and t.goal_support == "bookcase_l1" and np.allclose(t.goal_dxy, (-2.56, 0.0209))
    assert t.world_kw == (("shelf", False), ("bookcase", True))
    for i, ref in REF_V1.items():
        w = SM.behind_world(V1, i)[1]
        assert w.bc_dims == () and w.counter_half == (0.20, 0.15, 0.03)
        assert np.allclose(BS.place_pose_xy(w), ref["goal_xy"], atol=1e-5)
        g = _geoms(w)
        for nm, r in ref["geoms"].items():
            assert np.allclose(g[nm]["size"], r["size"], atol=1e-5) and np.allclose(g[nm]["pos"], r["pos"], atol=1e-5), (i, nm)


def test_v2_task_facts():
    t = TK.task(V2)
    assert t.routes == ROUTE_RB and t.insert_m == 0.0 and t.goal_support == "bookcase_l1" and t.base == "swerve" and np.allclose(t.goal_dxy, (-2.51, 0.0209))
    assert V2 in TK.BASE_TASKS and V2 in TK.GRASP_TASKS and V2 in TK.BOOKCASE_TASKS and TK.fixed_task(V2) == "box"
    w1, w2 = SM.behind_world(V1, 2)[1], SM.behind_world(V2, 2)[1]
    assert dict(w2.bc_dims) == {"inner_w": 1.20, "gap_m": -0.22, "insert_m": 0.0} and w2.counter_half == (0.20, 0.12, 0.03) and w2.table_top_z == pytest.approx(w1.table_top_z - 0.07)
    assert (w2.box_outer, w2.bc_dxy, w2.bc_yaw, w2.bc_l1_h) == (w1.box_outer, w1.bc_dxy, w1.bc_yaw, w1.bc_l1_h)      # the same world draw, the other layout
    cy = -0.22                                                        # counter centre y (REF_V2_W2 "counter")
    assert w2.obj_xy[0] == w1.obj_xy[0] and w2.obj_xy[1] - cy == pytest.approx((w1.obj_xy[1] - cy) * 0.12 / 0.15, abs=1e-9)      # USER 11-26 "Scale by counter width" (4d505df)
    assert BW.goal(w2)["insert_m"] == 0.0 and BW.goal(w1)["insert_m"] == 0.05
    assert np.allclose(np.asarray(BS.place_pose_xy(w2)), np.asarray(BS.bookcase_geometry(w2)["box_end_xy"]))      # no insert: the goal is the end of the route


def test_spawn_worker_gets_v2_layout():
    from world_model.v2.backends.carry import tilt_measure as TM
    ctx = mp.get_context("spawn")
    with ctx.Pool(1) as pool:
        _, w = pool.apply(SM.behind_world, (V2, 2))
        geo = pool.apply(BS.bookcase_geometry, (w,))
        wm = pool.apply(TM._plan_world, (V2, (0.5, 4.0), 0))
        _, w1 = pool.apply(SM.behind_world, (V1, 2))
    here = SM.behind_world(V2, 2)[1]
    assert w == here and dict(w.bc_dims) == {"inner_w": 1.20, "gap_m": -0.22, "insert_m": 0.0} and w.counter_half == (0.20, 0.12, 0.03)
    assert geo == pytest.approx(BS.bookcase_geometry(here)) or all(np.allclose(geo[k], BS.bookcase_geometry(here)[k]) for k in geo)
    assert (geo["y1"] - geo["y0"]) == pytest.approx(1.20)
    assert dict(wm.bc_dims) == {"inner_w": 1.20, "gap_m": -0.22, "insert_m": 0.0} and wm.counter_half == (0.20, 0.12, 0.03) and wm.bookcase       # the measurement-world sampler of the spawn pool
    assert w1.bc_dims == ()


def test_v2_goal_and_oracle_plan(monkeypatch, tmp_path):
    """the v2 goal and oracle plan; the compile goal check adds the MEASURED loaded base end-error (USER 11-24 "5 cm incl. base error"), so it needs a
    loaded:box_bookcase_v2 card key: absent -> missing_card (no card data copied); with a SYNTHETIC TEST FIXTURE key (zero end box) the goal check passes."""
    import json
    from world_model.v2.backends import base_route as BR
    from world_model.v2.proposer import compile as PC, mock as MK, prompt as PRM, schema as PS
    from world_model.v2.stack.tests.synthetic_card import synthetic_card
    w = SM.behind_world(V2, 2)[1]
    spec = PRM.task_spec(V2, w)
    assert np.allclose(spec["goal_xy"], BS.place_pose_xy(w), atol=1e-4) and spec["goal_support"] == "bookcase_l1"
    d = MK.oracle_plan(V2, 2, "bookcase_l1", lift_extra=0.03)
    assert [s["skill"] for s in d["steps"]] == ["grasp", "lift", "base_move", "place", "release"] and set(d["recoveries"]) == {"0", "1", "2", "3"}      # no insert step
    tp = PS.validate(d, V2, tuple(PRM.task_spec(V2)["supports"]))
    monkeypatch.setattr(BR, "END_CARDS_EXTRA", ())                                  # the installed card only: it has no v2 key
    for build in (False, True):
        with pytest.raises(PS.PlanRejected, match=r"missing_card.*loaded:box_bookcase_v2/0.25"):
            PC.compile_plan(tp, V2, world=w, cmd=0.25, build=build)
    p = tmp_path / "SYNTHETIC_CARD.json"
    p.write_text(json.dumps(synthetic_card(tasks=(V2,))))
    monkeypatch.setattr(BR, "END_CARD", str(p))
    cp = PC.compile_plan(tp, V2, world=w, cmd=0.25, build=False)                # the compile's goal check (xy tolerance, goal support) without the planner
    assert cp.goal["miss_m"] <= cp.goal["goal_tol_m"] and cp.goal["end_support"] == "bookcase_l1", cp.goal
    d1 = MK.oracle_plan(V1, 1, "bookcase_l1")                                     # world 1: world 2 of box_bookcase has no route that passes the whole-route check
    assert [s["skill"] for s in d1["steps"]] == ["grasp", "lift", "base_move", "move", "place", "release"]      # box_bookcase keeps its insert step


def test_episode_task_name():
    from world_model.v2.backends.carry import carry as CR
    for task in (V1, V2):
        w = SM.behind_world(task, 1)[1]
        ep = CR.CarryEpisode(w, base="swerve", goal_support="bookcase_l1")
        assert ep.task_name() == task
