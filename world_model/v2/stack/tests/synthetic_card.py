"""SYNTHETIC TEST FIXTURE (11-21): an end-error card with loaded keys for tasks that have no measured `loaded:<task>/<cmd>` key yet, so a test of a carry compile / run tests its own logic.
Not a measurement: path_dev.dev_max_m = DEV_M (0 = the old margin-less behaviour), tag "SYNTHETIC TEST FIXTURE".  There is NO production fallback: the card holds only these keys."""
import json

import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.core import base_box as BX

TASKS = ("box_bookcase", "box_behind", "tray6_behind")
DEV_M = 0.0
END_BOX_M = 0.0           # SYNTHETIC: half-width of the loaded entries' end-pose error box (dx_m, dy_m); 0 = no base end-error in the goal check
PRE_BOX_M = 0.001         # SYNTHETIC: half-width of the PRE-GRASP entries' end-pose error box (dx_m, dy_m): the +-1 mm of the grasp-rows tests' TEST_BOX
PRE_BOX_DEG = 0.1         # SYNTHETIC: ... and of dyaw_deg
FULL = dict(n_segments_max=BR.CARD_ROUTE_SEGMENTS, line_m_max=BR.MAX_LINE_M, turn_deg_max=BR.MAX_TURN_DEG)


def synthetic_card(tasks=TASKS, dev_m=DEV_M) -> dict:
    card = {"per": {}}
    for t in tasks:
        for x in BX.CARD_GRID:
            card["per"].setdefault(f"loaded:{t}/{x:g}", dict(valid=True, covered=dict(FULL), U_kinds=[], n=0, box=dict(dx_m=[-END_BOX_M, END_BOX_M], dy_m=[-END_BOX_M, END_BOX_M], dyaw_deg=[0.0, 0.0]), path_dev=dict(dev_max_m=dev_m, n=0, tag="SYNTHETIC TEST FIXTURE", statistic="none: not measured")))
    for arms in ("tucked", "pregrasp"):                       # pre-grasp keys: the fields the planner reads (grasp_rows.load_card: valid, covered, box; base_route.pre_tracking_margin: covered, path_dev), like the production card's keys
        for x in BX.CARD_GRID:
            e = card["per"].setdefault(f"{arms}/{x:g}", {})
            e.setdefault("valid", True)
            e.setdefault("covered", dict(FULL))
            e.setdefault("U_kinds", [])
            e.setdefault("n", 0)
            e.setdefault("box", dict(dx_m=[-PRE_BOX_M, PRE_BOX_M], dy_m=[-PRE_BOX_M, PRE_BOX_M], dyaw_deg=[-PRE_BOX_DEG, PRE_BOX_DEG]))
            e.setdefault("path_dev", dict(dev_max_m=dev_m, n=0, tag="SYNTHETIC TEST FIXTURE", statistic="none: not measured"))
    card["synthetic"] = "SYNTHETIC TEST FIXTURE: loaded keys added for tests"
    return card


@pytest.fixture
def synthetic_loaded_card(monkeypatch, tmp_path):
    p = tmp_path / "SYNTHETIC_CARD.json"
    p.write_text(json.dumps(synthetic_card()))
    monkeypatch.setattr(BR, "END_CARD", str(p))
    return str(p)


@pytest.fixture(scope="module")
def synthetic_loaded_card_module(tmp_path_factory):
    """module-scoped twin of `synthetic_loaded_card` (for module-scoped fixtures)."""
    p = tmp_path_factory.mktemp("synthetic_card") / "SYNTHETIC_CARD.json"
    p.write_text(json.dumps(synthetic_card()))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(BR, "END_CARD", str(p))
        yield str(p)


# ---- default plan with an explicit base command (step 5, contract rule 1: no default command) ----------------------------------------------------------------------------------------
# closed_chain.default_waypoint_form selects the table-behind default plan's route at closed_chain.route_select_cmd() (core/base_box.ROUTE_CMD, USER 2026-12-04 "Always 0.1").
# These fixtures pin the command of the default plan's base move to a fixed grid command instead, so a test does not move when a card is re-measured: a test stand-in (test data, not
# an admission); 0.25 = the command the old default level L1 had.
STAND_IN_CMD = 0.25


def _stamp_default_cmd(mp, cmd):
    import dataclasses
    from world_model.v2.planners import closed_chain as CCP
    orig = CCP.default_waypoint_form

    def default_waypoint_form(*a, **k):
        form, wp = orig(*a, **k)
        return form, dataclasses.replace(wp, base=tuple((b[0], b[1], cmd) for b in wp.base))
    mp.setattr(CCP, "default_waypoint_form", default_waypoint_form)


@pytest.fixture
def default_plan_cmd(monkeypatch):
    _stamp_default_cmd(monkeypatch, STAND_IN_CMD)


@pytest.fixture(scope="module")
def default_plan_cmd_module():
    with pytest.MonkeyPatch.context() as mp:
        _stamp_default_cmd(mp, STAND_IN_CMD)
        yield


# ---- arm path-tracking card (nero/arm_track_card): SYNTHETIC TEST FIXTURE (11-21) -------------------------------------------------------------------------------------------------------
# The measured card (nero/results/arm_track_2026-11-21/CARD.json, n = 53, final leg max 36.4 mm) makes world 2's grasp approach refuse (pinned in adapters/tests/test_arm_track_margin.py).  Plumbing tests
# that need world 2 to compile use this card instead: margin ARM_DEV_M per leg (0 = the pre-card behaviour).  Not a measurement: tag "SYNTHETIC TEST FIXTURE"; no production fallback.
ARM_DEV_M = 0.0


def synthetic_arm_track_card_dict(dev_m=ARM_DEV_M) -> dict:
    leg = dict(max_m=dev_m, p50=dev_m, p95=dev_m, n=1, statistic="none: not measured")
    return dict(schema="arm_track/1", tag="SYNTHETIC TEST FIXTURE", arm_dev=dict(max_m=dev_m, p50=dev_m, p95=dev_m, n=1, statistic="none: not measured", by_leg=dict(travel=dict(leg), final=dict(leg))))


@pytest.fixture(scope="module")
def synthetic_arm_track_card_module(tmp_path_factory):
    """module-scoped: ATC.ARM_TRACK_CARD, and the import-time copies base_sweep / geom_world.ARM_TRACK_PAIR_MARGIN (read by the approach planner), point at the synthetic card."""
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.robots.nero_arm import arm_track_card as ATC
    p = tmp_path_factory.mktemp("synthetic_arm_track") / "SYNTHETIC_ARM_TRACK_CARD.json"
    p.write_text(json.dumps(synthetic_arm_track_card_dict()))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ATC, "ARM_TRACK_CARD", p)
        fn = ATC.travel_pair_margin(p)
        mp.setattr(BSW, "ARM_TRACK_PAIR_MARGIN", fn)
        mp.setattr(GW, "ARM_TRACK_PAIR_MARGIN", fn)
        ff = ATC.final_pair_margin(p)
        mp.setattr(BSW, "ARM_TRACK_FINAL_PAIR_MARGIN", ff)
        mp.setattr(GW, "ARM_TRACK_FINAL_PAIR_MARGIN", ff)
        yield str(p)


@pytest.fixture
def synthetic_arm_track_card(monkeypatch, tmp_path):
    """function-scoped twin of `synthetic_arm_track_card_module` (for a single test in a file that also pins the production card)."""
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.robots.nero_arm import arm_track_card as ATC
    p = tmp_path / "SYNTHETIC_ARM_TRACK_CARD.json"
    p.write_text(json.dumps(synthetic_arm_track_card_dict()))
    monkeypatch.setattr(ATC, "ARM_TRACK_CARD", p)
    fn = ATC.travel_pair_margin(p)
    monkeypatch.setattr(BSW, "ARM_TRACK_PAIR_MARGIN", fn)
    monkeypatch.setattr(GW, "ARM_TRACK_PAIR_MARGIN", fn)
    ff = ATC.final_pair_margin(p)
    monkeypatch.setattr(BSW, "ARM_TRACK_FINAL_PAIR_MARGIN", ff)
    monkeypatch.setattr(GW, "ARM_TRACK_FINAL_PAIR_MARGIN", ff)
    return str(p)
