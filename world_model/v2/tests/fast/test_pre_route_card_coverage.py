"""Pre-grasp base routes (USER 11-24 "Segments ASSUMED, ranges card"): the planner (base_route.check_pre) and the job (grasp_rows.load_card) apply the SAME card_covers on the
same card entry: the segment count is relaxed (ASSUMED), the MEASURED line / turn ranges bind, and the refusal text is the same."""
import json
import types

import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.backends import grasp_rows as GR
from world_model.v2.core.types import PlanRefused

COV = dict(n_segments_max=2, line_m_max=0.5, turn_deg_max=40.0)
PD = dict(lat_max_m=0.01, yaw_max_deg=1.0, R_m=0.7, dev_max_m=0.02, n=10, statistic="max over n", tag="MEASURED x")
ENTRY = dict(box=dict(dx_m=[-0.002, 0.002], dy_m=[-0.003, 0.003], dyaw_deg=[-0.2, 0.2]), valid=True, U_kinds=[], n=10, covered=COV, path_dev=PD)


class Backend:
    CLEARANCE_MIN = 0.005

    def start_pose(self, world):
        return (1.0, 2.0, 0.0)

    def sweep(self, world, poses, **kw):
        return dict(min_dist=1.0, worst=dict(seg=0, pair=["a", "b"], group="robot", pose=list(poses[0][1:])))


def _card(tmp_path):
    p = tmp_path / "C.json"
    p.write_text(json.dumps({"per": {"tucked/0.25": ENTRY}}))
    return str(p)


def _wp(route):
    return types.SimpleNamespace(pre_base=((tuple(route), 0.25, "tucked"),))


def _planner(tmp_path, route):
    try:
        return BR.check_pre(None, _wp(route), backend=Backend(), card_path=_card(tmp_path)), ""
    except PlanRefused as e:
        assert e.info["reason"] == "missing_card"
        return None, str(e)


def test_segments_relaxed_same_in_planner_and_job(tmp_path):
    route = (("line", 0.1),) * 3                                                   # 3 > 2 measured segments, ranges inside
    info, _ = _planner(tmp_path, route)
    assert info is not None and "ASSUMED (USER 11-24)" in info["tracking_margin_tag"]
    box, _c, why = GR.load_card(_card(tmp_path), "tucked", 0.25, route)
    assert box is not None and why == ""


@pytest.mark.parametrize("route,frag", [((("line", 0.6),), "line"), ((("turn", 45.0),), "turn"), ((("line", 0.1),) * 3 + (("line", 0.7),), "line")])
def test_range_outside_card_refused_with_the_jobs_text(tmp_path, route, frag):
    info, msg = _planner(tmp_path, route)
    assert info is None
    _b, _c, why = GR.load_card(_card(tmp_path), "tucked", 0.25, route)
    assert why.startswith("missing_card: route outside the measured family") and frag in why
    assert why in msg
