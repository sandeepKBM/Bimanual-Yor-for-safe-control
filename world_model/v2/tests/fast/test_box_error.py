"""box_error.py: growth formula from LocCfg, stale rule (USER 2026-12-09 "everything should"), grown target."""
import math

from world_model.v2.backends.house.teleop.web import box_error as BE
from world_model.v2.perception.house.loc.estimator import LocCfg


def test_growth_formula_and_floors():
    c = LocCfg()
    g = BE.growth(c, 0.0, 0.0, 1.0)
    assert g["xy"] == BE.POSE_RES_M and g["z"] == BE.LIFT_ENC_RES_M            # at rest: the ASSUMED floors, never 0
    d, th, r = 0.25, 0.3, 0.8
    want = BE.K_SIGMA * (c.sig_drift_xy * math.sqrt(d) + r * (c.vio_drift_yaw * math.sqrt(d) + c.vio_drift_rot * math.sqrt(th)))
    assert abs(BE.growth(c, d, th, r)["xy"] - want) < 1e-12
    assert BE.growth(None, d, th, r)["xy"] == BE.growth(LocCfg(), d, th, r)["xy"]
    assert BE.growth(c, 1.0, 0, 1.0)["xy"] > BE.growth(c, 0.1, 0, 1.0)["xy"]


def test_stale_rule():
    assert BE.ABSORB_M == 0.005
    assert BE.stale_reason(BE.growth(None, 0.0, 0.0, 1.0)) is None
    assert "mm" in BE.stale_reason(BE.growth(None, 1.0, 0.0, 1.0))
    assert "moved" in BE.stale_reason(BE.growth(None, 0.0, 0.0, 1.0), touched=True)


def test_grown_target_grows_xy_both_sides_and_z_on_top():
    c, h, y = BE.grown_target((1.0, 2.0, 0.9), (0.025, 0.025, 0.03), 0.4, dict(xy=0.004, z=0.002))
    assert h == (0.029, 0.029, 0.031) and c == (1.0, 2.0, 0.901) and y == 0.4
