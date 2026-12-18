"""base_route tracking margin (11-21): pre-grasp = MEASURED path_dev.dev_max_m of the end-error card key arms/<cmd> (missing -> refuse missing_card); carry = G0b card path_dev, else 0 with a key tag.  Pure (stub backend)."""
import json
import types

import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.planners import waypoint_plan as CCP
from world_model.v2.core.types import PlanRefused

ROUTE = (("line", 0.3), ("turn", 30.0))


class Backend:
    CLEARANCE_MIN = 0.005

    def __init__(self, min_dist=1.0):
        self.min_dist, self.calls = min_dist, []

    def start_pose(self, world):
        return (1.0, 2.0, 0.0)

    def sweep(self, world, poses, **kw):
        self.calls.append(kw)
        return dict(min_dist=self.min_dist, worst=dict(seg=0, pair=["a", "b"], group="robot", pose=list(poses[0][1:])))


def _wp(arms="tucked", cmd=0.25):
    return types.SimpleNamespace(pre_base=((ROUTE, cmd, arms),))


def _card(tmp_path, per):
    p = tmp_path / "CARD.json"
    p.write_text(json.dumps(dict(per=per)))
    return str(p)


COV = dict(n_segments_max=4, line_m_max=1.0, turn_deg_max=180.0)
PD = dict(lat_max_m=0.01, yaw_max_deg=1.0, R_m=0.7, dev_max_m=0.02, n=702, statistic="max over n", tag="MEASURED x")


def test_pre_margin_read_from_card(tmp_path):
    card = _card(tmp_path, {"tucked/0.25": dict(covered=COV, path_dev=PD), "tucked/0.5": dict(covered=COV, path_dev=dict(PD, dev_max_m=0.05))})
    be = Backend()
    info = BR.check_pre(None, _wp("tucked", 0.5), backend=be, card_path=card)
    # USER 2026-12-15 (STELA-style): the card is READ (key tucked/0.5: 0.05 m, recorded in the tag) but the plan clearance is CLEARANCE_MIN only
    assert info["tracking_margin_m"] == 0.0 and BR.BASE_DRIVE_RULE in info["tracking_margin_tag"] and "0.0500" in info["tracking_margin_tag"] and info["tracking_margin_src"] == card
    assert be.calls[0]["clearance_min"] == pytest.approx(0.005)                           # no drift in the sweep threshold
    assert "0.0200" in BR.check_pre(None, _wp("tucked", 0.25), backend=Backend(), card_path=card)["tracking_margin_tag"]


def test_pre_margin_refuses_when_sweep_inside_margin(tmp_path):
    card = _card(tmp_path, {"tucked/0.25": dict(covered=COV, path_dev=PD)})
    BR.check_pre(None, _wp(), backend=Backend(min_dist=0.02), card_path=card)             # 20 mm >= 5 mm: the card drift (20 mm) is not added (USER 2026-12-15)
    with pytest.raises(PlanRefused) as e:
        BR.check_pre(None, _wp(), backend=Backend(min_dist=0.004), card_path=card)        # 4 mm < 5 mm
    assert e.value.info["reason"] == "base_sweep_pre"


@pytest.mark.parametrize("per", [{"tucked/0.25": dict(box={})}, {"pregrasp/0.25": dict(path_dev=PD)}, {"tucked/0.25": dict(covered=COV, path_dev=dict(PD, dev_max_m="x"))}, {"tucked/0.25": dict(covered=COV, path_dev=dict(PD, dev_max_m=-1.0))}])
def test_pre_missing_path_dev_fails_closed(tmp_path, per):
    with pytest.raises(PlanRefused) as e:
        BR.check_pre(None, _wp(), backend=Backend(), card_path=_card(tmp_path, per))
    assert e.value.info["reason"] == "missing_card" and "tucked/0.25" in str(e.value)


def test_pre_missing_card_file_fails_closed(tmp_path):
    with pytest.raises(PlanRefused) as e:
        BR.check_pre(None, _wp(), backend=Backend(), card_path=str(tmp_path / "nope.json"))
    assert e.value.info["reason"] == "missing_card"


def test_pre_explicit_margin_bypasses_card():
    be = Backend()
    info = BR.check_pre(None, _wp(), backend=be, margin_m=0.0)
    assert info["tracking_margin_m"] == 0.0 and "explicit" in info["tracking_margin_tag"] and info["tracking_margin_src"] is None



def _loaded_card(tmp_path, **kw):
    e = dict(valid=True, covered=COV, path_dev=PD)
    e.update(kw)
    return _card(tmp_path, {"loaded:box_stand/0.25": e})


def test_carry_margin_read(tmp_path):
    card = _loaded_card(tmp_path)
    m, tag, src = BR.carry_tracking_margin(0.25, "box_stand", ROUTE, card)
    assert m == 0.02 and tag.startswith("MEASURED ") and "loaded:box_stand/0.25" in tag and src == card


@pytest.mark.parametrize("kw, frag", [(dict(valid=False, U_kinds=["wheel_liftoff"]), "invalid"), (dict(covered=dict(COV, line_m_max=0.2)), "outside the measured family"),
                                      (dict(path_dev=None), "no MEASURED path deviation"), (dict(covered=None), "malformed|no MEASURED|outside")])
def test_carry_margin_fails_closed(tmp_path, kw, frag):
    import re
    m, why, _ = BR.carry_tracking_margin(0.25, "box_stand", ROUTE, _loaded_card(tmp_path, **kw))
    assert m is None and why.startswith("missing_card") and re.search(frag, why)


def test_carry_margin_missing_key_or_card(tmp_path):
    assert BR.carry_tracking_margin(0.5, "box_stand", ROUTE, _loaded_card(tmp_path))[0] is None            # command not measured
    assert BR.carry_tracking_margin(0.25, "pot", ROUTE, _loaded_card(tmp_path))[0] is None             # other task
    assert BR.carry_tracking_margin(0.25, "box_stand", ROUTE, str(tmp_path / "nope.json"))[0] is None
    assert BR.carry_tracking_margin(0.25, "box_stand", ROUTE, _card(tmp_path, {"tucked/0.25": dict(path_dev=PD)}))[0] is None   # a pre-grasp key does not serve the loaded drive


class Geo:
    """planned-geometry stand-in for check_continuation: bounds / offs / q / info['base'] (what check() stored)."""
    def __init__(self, info=None):
        import numpy as np
        self.bounds = {"s0": (0, 1)}
        self.offs = [np.zeros(3), np.zeros(3)]
        self.q = {"left": np.zeros((2, 7)), "right": np.zeros((2, 7))}
        self.info = {"base": dict(base_cmd=0.25, task="box_stand")} if info is None else info


def test_continuation_uses_loaded_margin(tmp_path):
    card = _loaded_card(tmp_path)
    be = Backend(min_dist=1.0)
    r = BR.check_continuation(None, Geo(), "s0", (0.0, 0.0, 0.0), ROUTE, backend=be, card_path=card)
    assert r["ok"] and r["tracking_margin_m"] == 0.0 and be.calls[0]["clearance_min"] == pytest.approx(0.005) and BR.BASE_DRIVE_RULE in r["tracking_margin_tag"]      # USER 2026-12-15: the card drift (20 mm) is not added
    assert BR.check_continuation(None, Geo(), "s0", (0.0, 0.0, 0.0), ROUTE, backend=Backend(min_dist=0.02), card_path=card)["ok"]            # 20 mm >= 5 mm
    assert not BR.check_continuation(None, Geo(), "s0", (0.0, 0.0, 0.0), ROUTE, backend=Backend(min_dist=0.004), card_path=card)["ok"]     # 4 mm < 5 mm


def test_continuation_fails_closed(tmp_path):
    be = Backend()
    (tmp_path / "a").mkdir()
    bad = _loaded_card(tmp_path / "a", valid=False)
    for card, geo in ((bad, Geo()), (_loaded_card(tmp_path), Geo(info={})), (str(tmp_path / "nope.json"), Geo())):
        r = BR.check_continuation(None, geo, "s0", (0.0, 0.0, 0.0), ROUTE, backend=be, card_path=card)
        assert r["ok"] is False and r["reason"] == "missing_card" and r["min_dist_m"] < 0 and not be.calls
    r = BR.check_continuation(None, Geo(), "s0", (0.0, 0.0, 0.0), ROUTE, backend=be, margin_m=0.0)         # explicit override
    assert r["ok"] and "explicit" in r["tracking_margin_tag"]


def test_carry_margin_extra_cards(tmp_path, monkeypatch):
    """no explicit card: END_CARD first, then BR.END_CARDS_EXTRA; a key found in END_CARD is never taken from an extra card; a missing extra file is no error; a key in neither is missing_card."""
    main = _loaded_card(tmp_path)                                                                  # loaded:box_stand/0.25, dev 0.02
    (tmp_path / "x").mkdir()
    extra = _card(tmp_path / "x", {"loaded:box_stand/0.35": dict(valid=True, covered=COV, path_dev=dict(PD, dev_max_m=0.03)),
                             "loaded:box_stand/0.25": dict(valid=True, covered=COV, path_dev=dict(PD, dev_max_m=0.09))})
    monkeypatch.setattr(BR, "END_CARD", main)
    monkeypatch.setattr(BR, "END_CARDS_EXTRA", (str(tmp_path / "nope.json"), extra))
    m, tag, src = BR.carry_tracking_margin(0.35, "box_stand", ROUTE)
    assert m == 0.03 and src == extra and "loaded:box_stand/0.35" in tag
    assert BR.carry_tracking_margin(0.25, "box_stand", ROUTE)[0] == 0.02                       # the installed key wins
    m, why, _ = BR.carry_tracking_margin(0.5, "box_stand", ROUTE)
    assert m is None and why.startswith("missing_card")
    assert BR.carry_tracking_margin(0.35, "box_stand", ROUTE, main)[0] is None               # an explicit card is the only one read
