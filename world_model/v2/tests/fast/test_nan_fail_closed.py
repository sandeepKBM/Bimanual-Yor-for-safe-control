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


def test_nan_bound_end_is_outside():
    """a NaN bound end is no bound: outside, never 'does not bind' (safety-math review 2026-12-03)."""
    assert bound_margin(0.5, Bound(float("nan"), 1.0, "MODEL")) == -math.inf
    assert bound_margin(5.0, Bound(0.0, float("nan"), "MODEL")) == -math.inf


def test_support_row_nan_fails():
    import numpy as np
    from world_model.v2.checks import support as SUP
    from world_model.v2.core import tasks as TK
    from world_model.v2.core.worlds.objects import Contents
    c = Contents(1.0, 2.0, np.array([[0.0, 0.0, 0.05]]))
    ok = SUP.support_row(TK.task("box"), np.array([0.0, 0.0]), (-1.0, 1.0), (-1.0, 1.0), 0.5, (0, 0, 0), c)
    assert ok.ok
    r = SUP.support_row(TK.task("box"), np.array([float("nan"), 0.0]), (-1.0, 1.0), (-1.0, 1.0), 0.5, (0, 0, 0), c)
    assert not r.ok


def test_envelope_worst_nan_is_inf():
    """envelope.worst: a NaN utilisation becomes +inf, so u <= limit, m_max and a_max all refuse."""
    import numpy as np
    from world_model.v2.backends.carry import envelope as E

    class _E(E.Envelope if hasattr(E, "Envelope") else object):
        def __init__(self):
            pass

        def u(self, wp, pi, acc, mode):
            return float("nan"), {}

    e = _E()
    u, det = E.Envelope.worst(e, np.array([[1.0, 0.0, 0.0, 0.05]]), ["p0"]) if hasattr(E, "Envelope") else (None, None)
    assert u == float("inf") and det["nonfinite"]


def test_quat_zero_norm_raises():
    import pytest
    from world_model.v2.backends import hpp_static as HS
    with pytest.raises(ValueError):
        HS.quat_R((0.0, 0.0, 0.0, 0.0))
