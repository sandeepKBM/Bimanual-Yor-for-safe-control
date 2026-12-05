"""certificate-side substitutions are refused or recorded, never silent (F11-F22).  Offline, tiny MuJoCo models only."""
import math
import types

import mujoco
import numpy as np
import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import collision_rows as COLR
from world_model.v2.checks import support as SUP
from world_model.v2.checks.row import Row
from world_model.v2.core import ir
from world_model.v2.planners import z3_oracle_contents as Z3


# ---- F11
def test_row_requires_guarantee():
    with pytest.raises(ValueError, match="guarantee"):
        Row("x", False)
    assert Row("x", True, guarantee="proof").guarantee == "proof"
    assert Row("x", True, 1.0, "m", "sampled").guarantee == "sampled"


# ---- F12
def test_review_clearance_restores():
    assert BR.REVIEW_BASE_CLEARANCE_M is None
    be = types.SimpleNamespace(CLEARANCE_MIN=0.005)
    with BR.review_clearance(0.02):
        assert BR._base_clr(be) == 0.02
        with BR.review_clearance(0.03):
            assert BR._base_clr(be) == 0.03
        assert BR._base_clr(be) == 0.02
    assert BR.REVIEW_BASE_CLEARANCE_M is None and BR._base_clr(be) == 0.005
    with pytest.raises(RuntimeError):
        with BR.review_clearance(0.02):
            raise RuntimeError("boom")
    assert BR.REVIEW_BASE_CLEARANCE_M is None


# ---- F13
def test_min_margin_counts_nan():
    m, nan = Z3._min_margin([dict(margin=0.3), dict(margin=float("nan")), dict(margin=0.1), dict(margin=None), dict(margin=math.inf)])
    assert m == 0.1 and nan == 1
    assert Z3._min_margin([]) == (None, 0)
    assert "1 NaN" in Z3._nan_note(1) and Z3._nan_note(0) == ""


# ---- F14
class _C:
    def pi_vertices(self):
        return [np.array([0.0, 0.0, 0.0, 0.0])]


def _row(geo):
    import world_model.v2.core.tasks as TK
    return SUP.support_row(TK.task("box"), (0.0, 0.0), (-1.0, 1.0), (-1.0, 1.0), 0.5, (0, 0, 0), _C(), geo=geo)


def test_support_row_geo_needs_yaws():
    assert _row(None).guarantee == "proof"
    with pytest.raises(ValueError, match="obj_yaw"):
        _row(dict(footprint=(0.2, 0.2)))
    with pytest.raises(ValueError, match="sup_yaw"):
        _row(dict(obj_yaw=0.0, sup_centre=(0.0, 0.0), sup_half=(1.0, 1.0)))
    assert _row(dict(obj_yaw=0.0, sup_yaw=0.0, sup_centre=(0.0, 0.0), sup_half=(1.0, 1.0))).ok


def test_support_row_zero_total_mass_raises():
    import world_model.v2.core.tasks as TK
    with pytest.raises(ValueError, match="total mass"):
        SUP.support_row(TK.task("box"), (0.0, 0.0), (-1.0, 1.0), (-1.0, 1.0), 0.0, (0, 0, 0), _C(), geo=None)


# ---- F18
def test_ir_from_dict_requires_margin_and_d():
    with pytest.raises(ValueError, match="margin"):
        ir.from_dict({"inside": {"a": "a", "b": "b"}}, {"a": object(), "b": object()}, {})
    with pytest.raises(ValueError, match="'d'"):
        ir.from_dict({"clear": {"a": "a", "b": "b"}}, {"a": object(), "b": object()}, {})
    assert ir.Clear.__dataclass_fields__["far"].default == ir.FAR_DEFAULT_M


# ---- F20
def test_pair_speed_missing_moving_geom_raises():
    sc = types.SimpleNamespace(pairs=dict(arm_world=[(1, 5), (1, -1)], arm_arm=[(1, 2)]), static={5}, moving={1, 2})
    sp = {1: np.array([1.0, 2.0]), 2: np.array([0.5, 0.5])}
    S = COLR._pair_speed(sc, "arm_world", sp, 2)
    assert np.allclose(S, [[1.0, 1.0], [2.0, 2.0]])               # world geom 5 and the floor: speed 0
    assert np.allclose(COLR._pair_speed(sc, "arm_arm", sp, 2), [[1.5], [2.5]])
    with pytest.raises(KeyError, match="geom 2"):
        COLR._pair_speed(sc, "arm_arm", {1: sp[1]}, 2)


# ---- F21
_XML = """<mujoco><worldbody>
<geom name="s1" type="sphere" size="0.1" pos="0 0 0"/>
<geom name="s2" type="sphere" size="0.2" pos="0.7 0 0"/>
<geom name="cap" type="capsule" size="0.05 0.2" pos="0 1 0.5" euler="0 90 0"/>
<geom name="box" type="box" size="0.3 0.3 0.1" pos="0 1 0"/>
</worldbody></mujoco>"""


def test_mj_geomdistance_matches_analytic_and_is_counted():
    m = mujoco.MjModel.from_xml_string(_XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    used = set()
    ss = BSW._dist(m, d, g("s1"), g("s2"), 5.0, used)
    assert ss == pytest.approx(0.7 - 0.1 - 0.2, abs=1e-9)         # sphere-sphere: centre distance - radii
    cb = BSW._dist(m, d, g("cap"), g("box"), 5.0, used)
    assert cb == pytest.approx(0.5 - 0.1 - 0.05, abs=1e-9)        # capsule axis along x at z = 0.5 above a box top z = 0.1, capsule radius 0.05
    assert used == {(g("s1"), g("s2")), (g("cap"), g("box"))}


# ---- F22
def test_sweep_raises_when_hold_pose_unreachable_and_no_hold_q(monkeypatch):
    from world_model.v2.backends.carry import nyu_hold as NH

    def unreachable(*a, **k):
        raise NH.GraspUnreachable("test: no hold pose")
    monkeypatch.setattr(NH, "hold_pose", unreachable)
    monkeypatch.setattr(BSW, "_episode", lambda w: (_ for _ in ()).throw(AssertionError("an episode was built before the hold was solved")))
    world = types.SimpleNamespace()
    with pytest.raises(NH.GraspUnreachable):
        BSW.sweep(world, [(0, 0.0, 0.0, 0.0)])
