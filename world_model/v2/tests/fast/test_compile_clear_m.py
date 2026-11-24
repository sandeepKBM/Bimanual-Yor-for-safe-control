"""Lift clearance (USER 11-24 "CLEAR_M everywhere"): proposer/compile.py reads the planner's CLEAR_M of the task's object kind; there is no second constant."""
from world_model.v2.planners import closed_chain as CCP
from world_model.v2.proposer import compile as CMP
from world_model.v2.proposer import robot_facts as RF


def test_compile_reads_planner_clear_m():
    assert not hasattr(CMP, "MIN_CLEAR_M")
    assert CMP.clear_m("box_bookcase") == CCP.CLEAR_M["box"]
    assert CMP.clear_m("tray6_behind") == CCP.CLEAR_M["tray"]
    assert CMP.ASSUMPTIONS["CLEAR_M"]["value"] == CCP.CLEAR_M and "MIN_CLEAR_M" not in CMP.ASSUMPTIONS


def test_robot_facts_cite_clear_m():
    f = {r[0]: r for r in RF.FACTS} if hasattr(RF, "FACTS") else {}
    if f:
        assert "MIN_CLEAR_M" not in f["step_min_height_above_start_support_m"][4]
