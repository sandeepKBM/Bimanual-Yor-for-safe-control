"""model-keyed caches must not read another model's entry when MuJoCo reuses a dead model's address (id(MjModel) keys did)."""
import gc
import weakref

import mujoco
import numpy as np
import pytest

from world_model.v2.robots.nero_arm import clearance as CL
from world_model.v2.backends.carry import coop_imp as CI
from world_model.v2.backends.pan import segments as SG


_T = "<mujoco><worldbody><geom type='box' size='{a} {b} {c}'/><geom type='box' pos='1 0 0' size='{d} {e} {f}'/>{j}</worldbody></mujoco>"
_JOINTS = "<body><joint type='hinge'/><geom size='.01'/></body>"


def _model(a, njoint=0):
    return mujoco.MjModel.from_xml_string(_T.format(a=a, b=a * 2, c=a * 3, d=a * 4, e=a * 5, f=a * 6, j=_JOINTS * njoint))


def _reuse_case(call, a_joints, b_joints, tries=500):
    """build A (a_joints), call(A), drop it, build B (b_joints, other sizes) at once; repeat until id(B) == id(A) (MuJoCo reuses the address
    most of the time).  Returns (A_nq, B) with the reuse ASSERTED, or (None, None) if it did not happen in `tries`."""
    for i in range(tries):
        A = _model(0.1, a_joints)
        call(A)
        aid, anq = id(A), A.nq
        del A
        B = _model(0.2 + 0.001 * i, b_joints)
        if id(B) == aid:
            return anq, B
        del B
    return None, None


def test_clearance_hull_not_stale_after_address_reuse():
    anq, B = _reuse_case(lambda A: CL._hull_pts(A, 0), 2, 0)
    if B is None:
        pytest.skip("no address reuse within 500 tries")
    assert B not in CL._HULL
    P, r = CL._hull_pts(B, 0)
    h = B.geom_size[0]
    want = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * h
    assert np.array_equal(P, want) and abs(r - np.linalg.norm(want, axis=1).max()) < 1e-12


def test_clearance_cache_holds_no_strong_ref():
    A = _model(0.1)
    CL._hull_pts(A, 0)
    w = weakref.ref(A)
    del A
    gc.collect()
    assert w() is None


def test_coop_scratch_not_stale_after_address_reuse():
    """the old id(m) entry's MjData pins its model, so for _scratch the address can not actually be reused; this checks the shape either way."""
    anq, B = _reuse_case(lambda A: CI._scratch(A), 2, 0, tries=50)
    if B is None:
        B = _model(0.5, 0)
    anq = _model(0.1, 2).nq
    assert B.nq != anq
    d = CI._scratch(B)
    assert d.qpos.shape == (B.nq,) and CI._scratch(B) is d


def test_segments_cache_keyed_on_model_object():
    assert isinstance(SG._VERT_CACHE, weakref.WeakKeyDictionary)
    assert isinstance(CL._HULL, weakref.WeakKeyDictionary) and isinstance(CI._SCR, weakref.WeakKeyDictionary)
    A, B = _model(0.1), _model(0.2)
    SG._VERT_CACHE.setdefault(A, {})["left"] = ("A", [])
    assert B not in SG._VERT_CACHE
