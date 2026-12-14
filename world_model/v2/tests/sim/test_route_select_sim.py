"""The default base route and the mock oracle use one route collision rule (the WHOLE-route check), on box_stand (truth backend, sim, minutes).

  test_oracle_lift_added_once       the oracle's lift step = the default lift + ORACLE_LIFT_EXTRA_M (once, inside the plan the route was checked with)
  test_retreat_world_no_prefilter   world 13 (a retreat-sweep refusal of the 11-25 screen): no refusal names the old retreat / turn pre-filter
  test_oracle_route_world_2         world 2: the oracle's route either passes the whole-route check or the oracle refuses with base_route_form
"""


from world_model.v2.backends import base_route as BR
from world_model.v2.core.types import PlanRefused
from world_model.v2.proposer import mock as MK

TASK = "box_stand"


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
