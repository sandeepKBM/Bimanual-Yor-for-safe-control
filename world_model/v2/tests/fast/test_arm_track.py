"""arm path-tracking deviation (11-21): the displacement math on a stub model, the aggregation into the card, and grasp_settle skipping cells the pre-grasp records refuse."""
import math

import mujoco
import numpy as np

from world_model.v2.backends.carry import arm_track as AT
from world_model.v2.runs.carry import assumed_sweep as AS

XML = """<mujoco><worldbody>
<body name="left_arm_link1" pos="0 1 0"><joint name="jl" type="hinge" axis="0 0 1"/><geom name="gl" type="box" size="0.5 0.05 0.05" pos="0.5 0 0" contype="1" conaffinity="1"/></body>
<body name="right_arm_link1" pos="0 -1 0"><joint name="jr" type="hinge" axis="0 0 1"/><geom name="gr" type="capsule" size="0.05 0.4" fromto="0 0 0 0.8 0 0" contype="1" conaffinity="1"/></body>
<geom name="tbl" type="box" size="1 1 0.1" pos="5 0 0" contype="1" conaffinity="1"/>
</worldbody></mujoco>"""


def _setup():
    m = mujoco.MjData  # noqa: F841
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    addr = {"left": np.array([m.jnt_qposadr[m.joint("jl").id]]), "right": np.array([m.jnt_qposadr[m.joint("jr").id]])}
    return m, d, addr


def test_arm_geoms_by_side():
    m, d, addr = _setup()
    g = AT.arm_geoms(m)
    assert [m.geom(i).name for i in g["left"]] == ["gl"] and [m.geom(i).name for i in g["right"]] == ["gr"]


def test_deviation_equals_chord_of_the_farthest_hull_point():
    m, d, addr = _setup()
    g = AT.arm_geoms(m)
    pts = {i: AT.hull_points(m, i) for s in g for i in g[s]}
    d.qpos[addr["left"]] = 0.30
    d.qpos[addr["right"]] = -0.20
    dv = AT.deviation(m, d, addr, {"left": [0.40], "right": [-0.20]}, g, pts)
    r_far = math.hypot(1.0, 0.05)                                    # farthest box corner from the hinge (pivot at the body origin, geom at x 0.5 +- 0.5, y +- 0.05)
    assert abs(dv["left"][0] - 2 * r_far * math.sin(0.10 / 2)) < 1e-9
    assert dv["right"][0] < 1e-12                                    # actual == planned: zero
    dv2 = AT.deviation(m, d, addr, {"left": [0.30], "right": [0.0]}, g, pts)
    r_cap = math.hypot(0.8 + 0.05, 0.05)                              # capsule bbox corner (documented over-approximation): x 0.8 + r, y +- r
    assert dv2["left"][0] < 1e-12 and abs(dv2["right"][0] - 2 * r_cap * math.sin(0.20 / 2)) < 1e-6


def test_aggregate_card():
    rs = [dict(geom_dev=dict(travel=dict(right={"right_arm_finger1_col4": 0.01 * (i + 1)}, left={"left_arm_link1_col": 0.001}), final=dict(right={"right_arm_finger1_col4": 0.002})), arm_dev_max_m=0.01 * (i + 1), by_leg=dict(travel=0.01 * (i + 1), final=0.002), by_side=dict(left=0.001, right=0.01 * (i + 1)), min_clear_exec_m=0.02 + i * 0.001, contacts=[]) for i in range(4)]
    rs.append(None)
    c = AT.aggregate(rs)
    ad = c["arm_dev"]
    assert ad["n"] == 4 and abs(ad["max_m"] - 0.04) < 1e-12 and ad["statistic"] == "max over n" and abs(ad["by_leg"]["final"]["max_m"] - 0.002) < 1e-12
    pgm = ad["per_geom"]["travel"]["right_arm_finger1_col4"]
    assert abs(pgm["max_m"] - 0.04) < 1e-12 and pgm["n"] == 4 and pgm["statistic"] == "max over n" and abs(ad["per_geom"]["travel"]["left_arm_link1_col"]["max_m"] - 0.001) < 1e-12
    assert abs(ad["per_geom"]["final"]["right_arm_finger1_col4"]["p95_m"] - 0.002) < 1e-12
    assert c["tag"].startswith("MEASURED world_model/v2/nero/results/arm_track_2026-11-21") and c["n_with_contact"] == 0
    assert ad["n_total"] == 4 and ad["n_nonfinite"] == 0 and ad["by_leg"]["final"]["n_total"] == ad["by_leg"]["final"]["n"]
    assert c["min_clear_exec_m"]["n_total"] == 4 and "n_nonfinite" in c["min_clear_exec_m"]


def test_grasp_settle_skips_a_refused_cell(monkeypatch):
    """a cell whose pre-grasp records do not admit is recorded as skipped with the refusing row, never executed"""
    from world_model.v2.backends import grasp_rows as GR
    from world_model.v2.executor import executor as EX
    rec = dict(seg="grasp", admitted=False, refusal="grasp_approach: approach leg to_pre at base error [0, 0, 3]: a vs b at -15.4 mm", rows=[dict(name="grasp_approach", ok=False, margin=-0.02, n=9, why="x", worst=dict(corner=[0, 0, 3]))])
    monkeypatch.setattr(AS, "plan_of", lambda i, classes, mc: ("W", dict(cls="base_move", cell=[0.05, 0, 0], route=[], arms="tucked"), object()))
    monkeypatch.setattr(GR, "pre_records", lambda *a, **k: [rec])
    monkeypatch.setattr(EX, "_run_grasp", lambda *a, **k: (_ for _ in ()).throw(AssertionError("executed a refused cell")))
    out = AS.w_grasp_settle(dict(world=100), None)
    assert out["skipped"] is True and "grasp_approach" in out["refusal"] and out["admission"]["admitted"] is False and "table" not in out
    assert out["admission"]["rows"][0]["rows"][0]["name"] == "grasp_approach"
    assert out["admission"]["arm_margin"].startswith("zero")


def test_leg_names_from_the_planned_paths():
    from types import SimpleNamespace
    z = [np.zeros(7)] * 2
    mon = AT.ArmTrackMonitor.__new__(AT.ArmTrackMonitor)
    mon.ep = SimpleNamespace(paths={"right": [(0.0, 1.0, z), (2.0, 5.0, z), (5.0, 6.0, z)]})   # one older path, then this approach's two legs
    mon.len0, mon.n_legs = 1, 2
    assert mon._leg(3.0) == "travel" and mon._leg(5.5) == "final" and mon._leg(0.5) is None and mon._leg(7.0) is None
    mon.n_legs = 1
    assert mon._leg(3.0) == "final" and mon._leg(5.5) is None


def test_nearest_config_is_spatial_not_temporal():
    """the arm is ON the planned path but ahead of schedule: the same-instant deviation is large, the nearest-config deviation is ~0; off the path it equals the chord to the nearest sample"""
    m, d, addr = _setup()
    g = AT.arm_geoms(m)
    pts = {i: AT.hull_points(m, i) for s in g for i in g[s]}
    d.qpos[addr["left"]] = 0.50
    d.qpos[addr["right"]] = 0.0
    cands = [{"left": [0.1 * k], "right": [0.0]} for k in range(0, 9)]          # the planned path passes 0.5
    same = AT.deviation_per_geom(m, d, addr, cands[1], g, pts)                    # same instant = the sample at 0.1 (the arm is ahead)
    near, arg = AT.nearest_config_per_geom(m, d, addr, cands, g, pts)
    gl = g["left"][0]
    r_far = math.hypot(1.0, 0.05)
    assert abs(same[gl] - 2 * r_far * math.sin(0.40 / 2)) < 1e-9 and near[gl] < 1e-12 and arg[gl] == 5
    d.qpos[addr["left"]] = 0.53                                                   # 0.03 rad off the path: the chord to the nearest sample (0.5)
    near2, _ = AT.nearest_config_per_geom(m, d, addr, cands, g, pts)
    assert abs(near2[gl] - 2 * r_far * math.sin(0.03 / 2)) < 1e-9


def test_admit_kwargs_and_job_keys():
    k = AS.admit_kwargs("card")
    assert "base_box" not in k and k["arm_margin"] == dict(travel=0.0, final=0.0, all=0.0)
    n = AS.admit_kwargs("nominal")
    assert n["base_box"] == AS.ZERO_BOX and n["arm_margin"]["all"] == 0.0
    assert "arm_margin" not in AS.admit_kwargs("nominal", "/some/CARD.json") and AS.admit_kwargs("card", "/x")["arm_track_card_path"] == "/x"
    import pytest
    with pytest.raises(ValueError):
        AS.admit_kwargs("corners")
    assert AS.cell_job_key(100) == "w100" and AS.cell_job_key(7, 2) == "w007_c2"
    from world_model.v2.backends import grasp_rows as GR
    assert GR.corners(AS.ZERO_BOX) == [(0.0, 0.0, 0.0)]                 # the zero box = the nominal pose only


def test_cells_of_scans_after_the_class_cell_and_caps(tmp_path):
    cl = dict(cls="base_move", cell=[0.05, 0.0, 0], n_tried=2, arms="tucked")
    grid = [(0.0, 0.05, 0), (0.05, 0.0, 0), (0.0, 0.0, -5), (0.0, 0.0, 5), (0.05, 0.05, 0), (0.1, 0.0, 0)]
    seen = []

    def fake_compile(w, route, arms):
        seen.append(route)
        if route == ("bad",):
            raise RuntimeError("refused")
    import world_model.v2.envs.table_behind.worlds as SM
    orig_route, orig_world = AS.cell_route, SM.behind_world
    AS.cell_route = lambda w, cell: ("bad",) if cell == (0.0, 0.0, 5) else ("ok", cell)
    SM.behind_world = lambda task, i: (None, "W")
    try:
        got = AS.cells_of(100, cl, 6, 3, tmp_path, compile_fn=fake_compile, cells_fn=lambda n: grid[:n])
        assert got == [[0.05, 0.0, 0], [0.0, 0.0, -5], [0.05, 0.05, 0]]            # class cell first; grid resumes after n_tried = 2; the refused (0, 0, 5) is skipped; cap 3
        assert len(seen) == 3
        n0 = len(seen)
        assert AS.cells_of(100, cl, 6, 3, tmp_path, compile_fn=fake_compile, cells_fn=lambda n: grid[:n]) == got and len(seen) == n0       # cached
        assert AS.cells_of(1, dict(cls="default_ok"), 6, 3, tmp_path) == [] and AS.cells_of(1, dict(cls="none"), 6, 3, tmp_path) == []
    finally:
        AS.cell_route, SM.behind_world = orig_route, orig_world


def test_grasp_settle_nominal_admission_and_cell_k(monkeypatch):
    """--admit-box nominal reaches pre_records as the zero box; --cells all: cell k beyond the compiling cells of the world is a skipped record, never executed"""
    from world_model.v2.backends import grasp_rows as GR
    from world_model.v2.executor import executor as EX
    import world_model.v2.envs.table_behind.worlds as SM
    seen = {}
    rec = dict(seg="grasp", admitted=False, refusal="x", rows=[])

    def fake_pre(w, cp, **kw):
        seen.update(kw)
        return [rec]
    monkeypatch.setattr(GR, "pre_records", fake_pre)
    monkeypatch.setattr(EX, "_run_grasp", lambda *a, **k: (_ for _ in ()).throw(AssertionError("executed")))
    monkeypatch.setattr(AS, "plan_of", lambda i, classes, mc: ("W", dict(cls="base_move", cell=[0.05, 0, 0], route=[], arms="tucked"), object()))
    out = AS.w_grasp_settle(dict(world=100, admit_box="nominal"), None)
    assert seen["base_box"] == AS.ZERO_BOX and seen["arm_margin"]["all"] == 0.0 and out["admit_box"] == "nominal" and out["admission"]["admit_box"] == "nominal" and out["skipped"]
    monkeypatch.setattr(SM, "behind_world", lambda task, i: (None, "W"))
    monkeypatch.setattr(AS, "cells_of", lambda *a, **k: [[0.05, 0, 0], [0, 0, -5]])
    cls = {"100": dict(cls="base_move", cell=[0.05, 0, 0], n_tried=1, arms="tucked")}
    o2 = AS.w_grasp_settle(dict(world=100, cell_k=3, classes=cls, max_cells_per_world=4), None)
    assert o2["skipped"] and "no cell 3" in o2["refusal"]
    o3 = AS.w_grasp_settle(dict(world=101, cell_k=1, classes={"101": dict(cls="default_ok", arms="tucked")}), None)
    assert o3["skipped"]
