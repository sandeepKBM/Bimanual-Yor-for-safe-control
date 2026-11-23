"""grasp_approach margin = CLEARANCE_MIN + the MEASURED arm path deviation (nero/arm_track_card): read per leg from the card; a missing / malformed card -> missing_card (11-21)."""
import json

import pytest

from world_model.v2.robots.nero_arm import arm_track_card as ATC
from world_model.v2.stack.tests.synthetic_card import synthetic_arm_track_card  # noqa: F401  SYNTHETIC TEST FIXTURE (margin 0): the plumbing test needs world 2 to compile


def _card(tmp_path, **ad):
    p = tmp_path / "CARD.json"
    base = dict(max_m=0.03, p50=0.01, p95=0.02, n=7, statistic="max over n", by_leg=dict(travel=dict(max_m=0.03, n=7), final=dict(max_m=0.004, n=7)))
    base.update(ad)
    p.write_text(json.dumps(dict(schema="arm_track/1", tag="MEASURED world_model/v2/nero/results/arm_track_2026-11-21", arm_dev=base)))
    return p


def test_margins_per_leg_and_fallback(tmp_path):
    c, why = ATC.load(_card(tmp_path))
    assert why == "" and ATC.margins(c) == dict(travel=0.03, final=0.004, all=0.03)
    c2, _ = ATC.load(_card(tmp_path, by_leg=dict(travel=dict(max_m=0.03, n=1))))
    assert ATC.margins(c2)["final"] == 0.03                              # a leg the card lacks falls back to the overall max
    assert ATC.travel_pair_margin(_card(tmp_path))("right_arm_link1_col") == 0.03


def test_missing_or_malformed_card(tmp_path):
    for p in (tmp_path / "nope.json", None):
        c, why = ATC.load(p if p is not None else tmp_path / "also_nope.json")
        assert c is None and why.startswith("missing_card")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(dict(arm_dev=dict(max_m=-1.0, n=3))))
    assert ATC.load(bad)[0] is None
    bad.write_text("{")
    assert ATC.load(bad)[0] is None
    assert ATC.travel_pair_margin(tmp_path / "nope.json") is None      # planner side: no margin until installed (grasp_rows is the gate)


def test_grasp_rows_margin_read_and_missing_card(tmp_path, synthetic_arm_track_card):
    """grasp_rows on the world-2 plan of test_grasp_rows_gate (synthetic +-1 mm base box): explicit zero margins = the pre-11-21 row; a 0.1 m margin lowers the approach margin and names the arm path deviation in
    the reason; the card path is read (margins + source in the row's assumptions); no card -> grasp_approach missing_card (hold row unchanged)"""
    from world_model.v2.backends import grasp_rows as GR
    from world_model.v2.adapters.tests import test_grasp_rows_gate as G
    from world_model.v2.adapters.tests import test_pregrasp_world_gate as T
    from world_model.v2.envs.table_behind import worlds as SM
    w2 = SM.behind_world(G.TASK, 2)[1]
    cp = T._compile(w2, T.NET_ZERO, "pregrasp")
    z = dict(travel=0.0, final=0.0, all=0.0)
    r0 = GR.grasp_rows(w2, cp.wp, base_box=G.TEST_BOX, task=G.TASK, arm_margin=z)
    rb = GR.grasp_rows(w2, cp.wp, base_box=G.TEST_BOX, task=G.TASK, arm_margin=dict(travel=0.1, final=0.1, all=0.1))
    a0, ab = r0[0], rb[0]
    assert a0["name"] == ab["name"] == "grasp_approach" and ab["margin"] <= a0["margin"] + 1e-12 and ab["assumptions"]["arm_track"]["margins_m"]["travel"] == 0.1
    if not ab["ok"]:
        assert "arm path deviation" in ab["why"]
    card = _card(tmp_path)
    rc = GR.grasp_rows(w2, cp.wp, base_box=G.TEST_BOX, task=G.TASK, arm_track_card_path=str(card))
    assert rc[0]["assumptions"]["arm_track"]["margins_m"] == dict(travel=0.03, final=0.004) and rc[0]["assumptions"]["arm_track"]["source"] == str(card)
    rm = GR.grasp_rows(w2, cp.wp, base_box=G.TEST_BOX, task=G.TASK, arm_track_card_path=str(tmp_path / "nope.json"))
    assert rm[0]["name"] == "grasp_approach" and not rm[0]["ok"] and rm[0]["guarantee"] == "missing" and rm[0]["worst"]["reason"] == "missing_card"
    assert rm[1]["name"] == "grasp_hold" and rm[1]["ok"] == r0[1]["ok"] and rm[1]["margin"] == r0[1]["margin"]


def test_per_geom_margin_read_and_absent_geom_uses_overall_max(tmp_path):
    p = _card(tmp_path, per_geom=dict(travel={"right_arm_finger1_col4": dict(max_m=0.045, p95_m=0.04, n=3), "left_arm_link2_col": dict(max_m=0.004, p95_m=0.003, n=3)},
                                      final={"right_arm_finger1_col4": dict(max_m=0.008, p95_m=0.007, n=3)}))
    c, why = ATC.load(p)
    assert why == ""
    fn, mx = ATC.pair_margin(c, "travel")
    assert fn("right_arm_finger1_col4") == 0.045 and fn("left_arm_link2_col") == 0.004 and mx == 0.045
    assert fn("left_arm_link7_col") == 0.03                          # absent geom: the leg's overall max (by_leg.travel.max_m)
    assert fn("base_wheel") == 0.0 and fn("pan_table_top") == 0.0     # a non-arm geom has no arm deviation
    fnf, mxf = ATC.pair_margin(c, "final")
    assert fnf("right_arm_finger1_col4") == 0.008 and fnf("left_arm_link2_col") == 0.004 and mxf == 0.008      # final: overall max of the leg (0.004) for an absent geom
    c0, _ = ATC.load(_card(tmp_path))                                  # a card without per_geom: every arm geom gets the leg's overall max
    assert ATC.pair_margin(c0, "travel")[0]("right_arm_link3_col") == 0.03
    bad = _card(tmp_path, per_geom=dict(travel={"right_arm_link1_col": dict(max_m=-1.0)}))
    assert ATC.load(bad)[0] is None
    assert ATC.const_pair_margin(0.02)[0]("left_arm_link1_col") == 0.02


def test_sweep_pair_margin_is_subtracted_per_pair():
    """base_sweep.sweep subtracts pair_margin(first geom name) from each pair's distance: a margin of d on the arm geoms lowers min_dist by exactly the worst pair's margin"""
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.adapters.tests import test_grasp_rows_gate as G
    from world_model.v2.envs.table_behind import worlds as SM
    w2 = SM.behind_world(G.TASK, 2)[1]
    poses = [(0, *BSW.start_pose(w2))]
    r0 = BSW.sweep(w2, poses)
    r1 = BSW.sweep(w2, poses, pair_margin=lambda name: 0.01 if name.startswith(("left_arm", "right_arm")) else 0.0)
    assert r1["min_dist"] <= r0["min_dist"] + 1e-12 and r0["min_dist"] - r1["min_dist"] <= 0.01 + 1e-9


# 11-21: the carry compile reads the measured `loaded:<task>/<level>` key of the END card (base_route.carry_tracking_margin); none is valid yet (production refuses missing_card).  SYNTHETIC TEST FIXTURE card
# (stack/tests/synthetic_card.py: margin 0, tagged SYNTHETIC) so this file tests its own logic; it asserts no production card value.  No production fallback.
import pytest  # noqa: E402
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    return synthetic_loaded_card_module


def test_production_card_world2_grasp_approach_refuses(monkeypatch):
    """PRODUCTION arm-track card (nero/results/arm_track_2026-11-21, MEASURED, n = 53): world 2 of box_bookcase has no standoff whose approach clears (every standoff tried refuses with reason approach_clearance).
    Pins the real consequence of the installed card; plumbing tests use the SYNTHETIC arm-track card (stack/tests/synthetic_card.py) and do not assert this."""
    import dataclasses
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.planners import closed_chain as CCP
    assert ATC.ARM_TRACK_CARD.name == "CARD.json" and "arm_track_2026-11-21" in str(ATC.ARM_TRACK_CARD) and BSW.ARM_TRACK_PAIR_MARGIN is not None
    from world_model.v2.planners import approach as AP
    for mod, name in ((AP, "_APPROACH"), (CCP, "_GEO"), (CCP, "_PLANS")):      # the memos are keyed on the inputs, not on the margin: a world-2 entry made under the synthetic card must not be read
        monkeypatch.setattr(mod, name, {})
    w2 = SM.behind_world("box_bookcase", 2)[1]
    wp = dataclasses.replace(CCP.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",)), grasp=(("same", None, 0.0),))
    with pytest.raises(CCP.PlanRefused) as ei:
        AP.approach_for(CCP.inputs_for_world("box_bookcase", w2, wp))
    info = ei.value.info
    assert info.get("reason") == "approach_clearance" and info.get("standoffs_tried") and all(r["reason"] == "approach_clearance" for r in info["standoffs_tried"]), (info.get("reason"), str(ei.value)[:300])
