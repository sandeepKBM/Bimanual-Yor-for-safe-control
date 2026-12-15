"""grasp_approach margin = CLEARANCE_MIN + the MEASURED arm path deviation (robots/nero_arm/arm_track_card): read per leg from the card; a missing / malformed card -> missing_card (11-21)."""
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
    assert ATC.travel_pair_margin(tmp_path / "nope.json") is None      # planner side: no margin until installed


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
    from world_model.v2.envs.table_behind import worlds as SM
    w2 = SM.behind_world("box_stand", 2)[1]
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
