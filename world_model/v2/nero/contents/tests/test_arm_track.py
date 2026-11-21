"""arm path-tracking deviation (11-21): the displacement math on a stub model, the aggregation into the card, and grasp_settle skipping cells the pre-grasp records refuse."""
import math

import mujoco
import numpy as np

from world_model.v2.nero.contents import arm_track as AT
from world_model.v2.nero.contents import assumed_sweep as AS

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


def test_grasp_settle_skips_a_refused_cell(monkeypatch):
    """a cell whose pre-grasp records do not admit is recorded as skipped with the refusing row, never executed"""
    from world_model.v2.adapters import grasp_rows as GR
    from world_model.v2.stack import executor as EX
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
