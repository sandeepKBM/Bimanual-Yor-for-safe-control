"""Regression (11-20): the base_height refusal over a MEASURED set formats `gbs`; it was undefined (NameError -> outcome=error instead of PlanRefused).  SIMULATION ONLY."""
import copy
import importlib

import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.planners import closed_chain as CCP
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card  # noqa: F401  (SYNTHETIC TEST FIXTURE card: loaded keys of box_behind)


class _WideSet:
    """the truth backend with a MEASURED-set-like geo_bounds: the goal support's top interval is widened upward (a test double; the numbers are ASSUMED test values)."""

    def __init__(self, dz):
        self._be = importlib.import_module("world_model.v2.backends.base_sweep")
        self._dz = dz

    def __getattr__(self, k):
        return getattr(self._be, k)

    def geo_bounds(self, world):
        gb = copy.deepcopy(self._be.geo_bounds(world))
        gs = BR._goal_support(self._be.supports(world))
        lo, hi = gb["supports"][gs]["top"]
        gb["supports"][gs]["top"] = (lo, hi + self._dz)
        return gb


def test_base_height_refusal_over_set_is_planrefused_not_nameerror(synthetic_loaded_card):
    inp = CCP._nominal_inputs("box_behind")
    g = CCP.geometry_for(inp)                                          # truth backend: passes
    with pytest.raises(CCP.PlanRefused) as e:
        BR.check(inp.world, "box_behind", inp.wp, g, CCP.CLEAR_M["box"], backend=_WideSet(0.5))
    assert e.value.info["reason"] == "base_height"
    assert "worst end of the measured set" in str(e.value)


from world_model.v2.stack.tests.synthetic_card import default_plan_cmd_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _default_plan_cmd(default_plan_cmd_module):
    """step 5: the default plan carries no base command; stand-in command 0.25 (test data, see stack/tests/synthetic_card.py)."""
    return default_plan_cmd_module
