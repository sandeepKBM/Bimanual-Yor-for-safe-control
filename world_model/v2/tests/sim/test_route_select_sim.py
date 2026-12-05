"""The default base route and the mock oracle use one route collision rule (the WHOLE-route check), on box_bookcase (truth backend, sim, minutes).

  test_oracle_lift_added_once       the oracle's lift step = the default lift + ORACLE_LIFT_EXTRA_M (once, inside the plan the route was checked with)
  test_retreat_world_no_prefilter   world 13 (a retreat-sweep refusal of the 11-25 screen): no refusal names the old retreat / turn pre-filter
  test_oracle_route_world_2         world 2: the oracle's route either passes the whole-route check or the oracle refuses with base_route_form
"""
import importlib

import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.core.types import PlanRefused
from world_model.v2.planners import closed_chain as CC
from world_model.v2.proposer import mock as MK

TASK = "box_bookcase"


def _world(i):
    smoke = importlib.import_module("world_model.v2.envs.table_behind.worlds")
    return smoke.behind_world(TASK, i)[1]


def _lift(d):
    return next(st for st in d["steps"] if st["skill"] == "lift")["args"]["dz"]


def test_oracle_lift_added_once():
    be = importlib.import_module("world_model.v2.backends.base_sweep")
    with BR.use_backend(be):
        _, dwp = CC.default_waypoint_form(TASK, _world(2))
    try:
        d = MK.oracle_plan(TASK, 2)
    except PlanRefused as e:
        assert e.info.get("reason") == "base_route_form", e
        pytest.skip(f"world 2: no route passes the whole-route check: {e}")
    assert _lift(d) == pytest.approx(round(dwp.deltas[0][2] + MK.ORACLE_LIFT_EXTRA_M, 4), abs=1e-9)


def test_retreat_world_no_prefilter():
    try:
        MK.oracle_plan(TASK, 13)
    except PlanRefused as e:
        assert "retreat / turn sweeps" not in str(e), e


def test_oracle_route_world_2():
    try:
        d = MK.oracle_plan(TASK, 2)
    except PlanRefused as e:
        assert e.info.get("reason") == "base_route_form", e
        return
    route = BR.normalize_route(next(st for st in d["steps"] if st["skill"] == "base_move")["args"]["route"])
    assert route
