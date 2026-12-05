"""wheel_liftoff needs a base tilt (USER 2026-12-03 "Flag only with tilt"); route selection at the highest usable card command (USER 2026-12-03 "Highest usable card cmd")."""
import numpy as np
import pytest

from world_model.v2.core.types import PlanRefused
from world_model.v2.robots.yor_base import monitors as MON


class _D:
    """no contacts: every wheel is off the floor."""
    ncon = 0
    contact = []
    xmat = np.tile(np.eye(3).ravel(), (2, 1))


def _mon():
    b = MON.BaseMonitors.__new__(MON.BaseMonitors)
    b.m, b.arm_g, b.robot_g, b.load_g, b.world_g, b.floor_g, b.wheel_g = None, set(), set(), set(), set(), set(), {}
    b.base_id, b.R0 = 1, np.eye(3)
    b.off_floor, b.flagged, b.flagged_ever, b.max_off = np.zeros(4, int), set(), set(), 0
    b.n_hover_steps, b.hover_tilt_max_deg = 0, 0.0
    return b


def _run(tilt, n=MON.LIFTOFF_STEPS + 5):
    b, flags = _mon(), []
    for k in range(n):
        b.step(_D(), k * 0.005, lambda kind, t, **kw: flags.append((kind, kw)), base_tilt_deg=tilt)
    return b, flags


def test_level_edge_off_is_a_hover_not_a_flag():
    b, flags = _run(0.5 * MON.LIFTOFF_TILT_DEG)
    assert flags == []
    assert b.n_hover_steps == 6 and b.hover_tilt_max_deg == pytest.approx(0.5 * MON.LIFTOFF_TILT_DEG)


def test_tilted_edge_off_flags_liftoff():
    b, flags = _run(MON.LIFTOFF_TILT_DEG)
    assert flags and all(k == "wheel_liftoff" for k, _ in flags) and b.n_hover_steps == 0


def test_tilt_computed_from_the_base_when_not_given():
    b, flags = _run(float("nan"))          # identity orientation = level: a hover
    assert flags == [] and b.n_hover_steps > 0


def test_hover_counters_round_trip_through_state():
    b, _ = _run(0.0)
    c = _mon()
    c.set_state(b.state())
    assert (c.n_hover_steps, c.hover_tilt_max_deg) == (b.n_hover_steps, b.hover_tilt_max_deg)


def _card(mp, tmp_path, commands):
    import json
    from world_model.v2.core import results as RES
    p = tmp_path / "CARD.json"
    p.write_text(json.dumps({"commands": commands}))
    mp.setattr(RES, "BASE_ACCEL_CARD", str(p))


def test_route_select_cmd_is_the_route_cmd(monkeypatch, tmp_path):
    """USER 2026-12-04 "Always 0.1": the route is selected at core/base_box.ROUTE_CMD, not at the highest usable command."""
    from world_model.v2.core import base_box as BX
    from world_model.v2.planners import closed_chain as CCP
    _card(monkeypatch, tmp_path, {"0.1": {"usable": True}, "0.25": {"usable": True}, "0.5": {"usable": True}, "0.7": {"usable": False}, "1": {"usable": False}})
    assert BX.ROUTE_CMD == 0.1 and CCP.route_select_cmd() == 0.1


def test_route_select_cmd_refuses_when_the_route_cmd_is_not_usable(monkeypatch, tmp_path):
    from world_model.v2.planners import closed_chain as CCP
    _card(monkeypatch, tmp_path, {"0.1": {"usable": False}, "0.25": {"usable": True}, "0.5": {"usable": True}})
    with pytest.raises(PlanRefused) as e:
        CCP.route_select_cmd()
    assert e.value.info.get("reason") == "missing_card"


def test_route_select_cmd_without_a_usable_command_refuses(monkeypatch, tmp_path):
    from world_model.v2.core import results as RES
    from world_model.v2.planners import closed_chain as CCP
    _card(monkeypatch, tmp_path, {"0.7": {"usable": False}})
    with pytest.raises(PlanRefused):
        CCP.route_select_cmd()
    _card(monkeypatch, tmp_path, {})
    with pytest.raises(PlanRefused):
        CCP.route_select_cmd()
    monkeypatch.setattr(RES, "BASE_ACCEL_CARD", None)
    with pytest.raises(PlanRefused):
        CCP.route_select_cmd()
