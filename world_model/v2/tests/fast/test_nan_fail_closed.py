"""A NaN never passes a certificate check (fallback audit 2026-12-03, F01 / F02): covers() refuses a NaN route value or max,
bound_margin(NaN) is -inf (outside)."""
import math

import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.backends import grasp_rows as GR
from world_model.v2.checks.row import bound_margin, inside
from world_model.v2.core.types import Bound
from world_model.v2.runs import end_error_card as EC

COV = dict(n_segments_max=4, line_m_max=1.0, turn_deg_max=90.0)


@pytest.mark.parametrize("covers", [BR.covers, GR.covers, EC.covers])
def test_covers_refuses_nan(covers):
    assert covers(COV, [("line", 0.5), ("turn", 30.0)]) == ""
    assert covers(COV, [("line", float("nan"))]) != ""
    assert covers(COV, [("turn", float("nan"))]) != ""
    assert covers(COV, [("shift", float("inf"))]) != ""
    assert covers(dict(COV, line_m_max=float("nan")), [("line", 0.1)]) != ""


@pytest.mark.parametrize("covers", [BR.covers, GR.covers, EC.covers])
def test_covers_unchanged_without_turn_key(covers):
    """a card with no turn_deg_max still covers a lines-only route (as before)."""
    assert covers(dict(n_segments_max=2, line_m_max=1.0), [("line", 0.3)]) == ""


def test_bound_margin_nan_is_outside():
    b = Bound(0.0, 1.0, "MODEL")
    assert bound_margin(0.25, b) == pytest.approx(0.25)
    assert bound_margin(float("nan"), b) == -math.inf and not inside(bound_margin(float("nan"), b), b)
    assert bound_margin(float("nan"), Bound(-math.inf, math.inf, "MODEL")) == -math.inf
