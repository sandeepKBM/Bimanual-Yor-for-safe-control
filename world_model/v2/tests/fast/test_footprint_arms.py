"""the fixed footprint follows the arms of the run (core.config `arms`), for every safety consumer.  No physics.

F1 of the T1 review: NERO's hold box (unpadded, MEASURED with GM.LiveFootprint on a built NERO TeleopSim, tests/sim/test_footprint_nero_sim.py) spans
y [-0.668, +0.249] m, x [-0.1556, 0.550] m; the Piper box FP (y [-0.644, +0.130]) does not contain it.
"""
import numpy as np
import pytest

from world_model.v2.backends.house.gatekeeper import belief as BL
from world_model.v2.backends.house.teleop import geom as GM
from world_model.v2.backends.house.teleop import shield as SH
from world_model.v2.core.config import override
from world_model.v2.proposer.house.checkers import library as LIB

NERO_HOLD = dict(x=[-0.1556, 0.5500], y=[-0.6683, 0.2490])      # MEASURED (n=1 build, pad 0), scene h5; the hold pose does not depend on the scene
PIPER_FP = dict(x=[-0.1645576, 0.5770901], y=[-0.6438942, 0.1303877])


def _contains(fp, box):
    return all(fp[k][0] <= box[k][0] and fp[k][1] >= box[k][1] for k in ("x", "y"))


class _FakeSim:                      # no `fp` attribute: the shield falls back to the config
    m = None


def test_piper_unchanged():
    with override(arms="piper"):
        assert GM.fixed_fp() is GM.FP and GM.FP == PIPER_FP
        assert not _contains(GM.fixed_fp(), NERO_HOLD)               # the reason F1 exists
        assert SH.Shield(SH.ShieldCfg()).footprint_of(_FakeSim()) == PIPER_FP


def test_nero_through_config_every_consumer():
    with override(arms="nero"):                                      # the config, not the CLI flag
        fp = GM.fixed_fp()
        assert fp is GM.NERO_FP and _contains(fp, NERO_HOLD)
        assert _contains(fp, dict(x=NERO_HOLD["x"], y=[-0.668, 0.249]))      # the numbers of the review, explicitly
        sh = SH.Shield(SH.ShieldCfg())
        assert sh.fp_now == fp and sh.footprint_of(_FakeSim()) == fp
        # shield boundary points (the wall rows) span the whole NERO box
        P = sh._pts
        assert P[:, 1].max() >= fp["y"][1] - 0.05 and P[:, 1].min() <= fp["y"][0] + 0.05
        # people distance: a person standing 5 cm beyond the Piper +y edge is INSIDE the NERO box's hold extent
        d_nero = GM.rect_dist_point(np.array([0.2, 0.18]), np.zeros(3))[0]
        assert d_nero < 0                                            # inside the box (default fp = fixed_fp())
        # wall / boundary points of the default footprint
        B = GM.boundary_pts(step=0.02)
        assert B[:, 1].max() >= NERO_HOLD["y"][1] and B[:, 1].min() <= NERO_HOLD["y"][0]
    with override(arms="piper"):
        d_piper = GM.rect_dist_point(np.array([0.2, 0.18]), np.zeros(3))[0]
        assert d_piper > 0.04                                        # the Piper box left it outside: the footprints really differ


def test_default_dataclass_footprints_follow_config():
    import dataclasses
    n = 0
    for mod, name in ((BL, None), (LIB, None)):
        for obj in vars(mod).values():
            if dataclasses.is_dataclass(obj) and "fp" in {f.name for f in dataclasses.fields(obj)}:
                f = {f.name: f for f in dataclasses.fields(obj)}["fp"]
                if f.default_factory is dataclasses.MISSING:
                    continue
                n += 1
                with override(arms="nero"):
                    assert f.default_factory() == GM.NERO_FP, obj
                with override(arms="piper"):
                    assert f.default_factory() == PIPER_FP, obj
    assert n >= 2                                                    # the belief and the checker-library config


def test_bad_kind():
    with pytest.raises(ValueError):
        GM.fixed_fp("tripod")
