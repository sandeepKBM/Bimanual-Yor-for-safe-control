"""reach_over / shield no-deeper rows: the nearest-free direction of `ReachOver.overlap`, the row reduction `_cone_vertices`, the live-z grid.  No sim, no network.
python -m pytest -q world_model/v2/tests/fast/test_reach_over_rows.py"""
import numpy as np
import pytest
from scipy import ndimage

from world_model.v2.backends.house import nav as N
from world_model.v2.backends.house.teleop import reach_over as RO
from world_model.v2.backends.house.teleop import shield as SH


def _stub(occ, hz, res=0.01):
    """a ReachOver without a sim: only what grid_z / overlap read."""
    ro = RO.ReachOver.__new__(RO.ReachOver)
    ro.base = N.Grid(res, 0.0, 0.0, occ, ndimage.distance_transform_edt(~occ) * res)
    ro.hz = hz
    ro._cache, ro._free_cache = {}, {}
    return ro


def _block(h=0.75, res=0.01):
    occ = np.zeros((300, 300), bool)
    occ[100:200, 100:150] = True                                   # x in [1.00, 1.50), y in [1.00, 2.00)
    hz = np.full(occ.shape, -np.inf)
    hz[occ] = h
    return occ, hz


def test_grid_z_clears_cells_below_the_live_z_and_rounds_down():
    occ, hz = _block(0.75)
    ro = _stub(occ, hz)
    assert ro.grid_z(0.80).occ.sum() == 0                          # arm above the top: reach-over
    assert ro.grid_z(0.74).occ.sum() == occ.sum()                  # arm below the top: obstacle
    assert ro.grid_z(0.7551).occ.sum() == 0 and ro.grid_z(0.7549).occ.sum() == occ.sum()      # rounded DOWN to Z_QUANT (0.005): 0.7549 -> 0.750, not above the 0.75 top
    assert ro.grid_z(np.inf).occ.sum() == 0                        # an arm inside the chassis box
    hz2 = hz.copy(); hz2[occ] = -np.inf
    assert _stub(occ, hz2).grid_z(1.0).occ.sum() == occ.sum()      # unknown height: never cleared


def test_overlap_rows_point_to_the_nearest_free_cell_in_the_robot_frame():
    occ, hz = _block()
    ro = _stub(occ, hz)
    poly = np.array([[0.9, 1.3], [1.2, 1.3], [1.2, 1.6], [0.9, 1.6]])          # robot-frame hull, partly over the block's -x face
    arm = RO.ArmLive("a", poly, poly, 0.6)
    q, e = ro.overlap(arm, ro.base, (0.0, 0.0, 0.0))
    assert len(q) > 500 and np.allclose(np.hypot(e[:, 0], e[:, 1]), 1.0)
    assert (q[:, 0] > 0.99).all() and (q[:, 0] < 1.21).all()
    mid = np.argmin(np.hypot(q[:, 0] - 1.05, q[:, 1] - 1.45))
    assert e[mid, 0] < -0.99                                       # 5 cm from the -x face: out through it
    # the same hull at a base yaw of +90 deg: the world -x direction is the robot -y... (e is rotated into the robot frame)
    th = np.pi / 2
    Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pose = (0.0, 0.0, th)
    poly_r = (poly - 0.0) @ Rm                                     # R^T p for the world polygon `poly`
    q2, e2 = ro.overlap(RO.ArmLive("a", poly_r, poly_r, 0.6), ro.base, pose)
    assert len(q2) == len(q)
    mid2 = np.argmin(np.hypot(q2[:, 0] - (Rm.T @ np.array([1.05, 1.45]))[0], q2[:, 1] - (Rm.T @ np.array([1.05, 1.45]))[1]))
    assert np.allclose(e2[mid2], Rm.T @ np.array([-1.0, 0.0]), atol=0.05)


def test_overlap_empty_when_the_hull_is_off_the_block():
    occ, hz = _block()
    ro = _stub(occ, hz)
    poly = np.array([[0.2, 0.2], [0.5, 0.2], [0.5, 0.5], [0.2, 0.5]])
    q, e = ro.overlap(RO.ArmLive("a", poly, poly, 0.6), ro.base, (0.0, 0.0, 0.0))
    assert q.shape == (0, 2) and e.shape == (0, 2)


def _rows(rng, n, spread, centre=0.0):
    ang = rng.uniform(-spread, spread, n) + centre
    e = np.stack([np.cos(ang), np.sin(ang)], 1)
    q = rng.uniform(-0.5, 0.5, (n, 2))
    return np.stack([e[:, 0], e[:, 1], q[:, 0] * e[:, 1] - q[:, 1] * e[:, 0]], 1)


@pytest.mark.parametrize("seed", range(5))
def test_cone_vertices_keep_the_feasible_set(seed):
    rng = np.random.default_rng(seed)
    rows = _rows(rng, 400, 1.0, centre=rng.uniform(-3, 3))                        # all rows in an open half-space: reduced to the extreme rays
    red = SH._cone_vertices(rows)
    assert 3 <= len(red) < 40
    U = rng.normal(size=(40000, 3))
    ok_all = (U @ rows.T >= 0).all(axis=1)
    ok_red = (U @ red.T >= 0).all(axis=1)
    assert ok_all.any() and (ok_all == ok_red).all()


def test_cone_vertices_rows_pointing_both_ways_are_all_kept():
    rng = np.random.default_rng(7)
    rows = np.concatenate([_rows(rng, 50, 0.3, 0.0), _rows(rng, 50, 0.3, np.pi)])       # e and -e: the feasible set is lower-dimensional
    red = SH._cone_vertices(rows)
    U = rng.normal(size=(20000, 3))
    assert ((U @ rows.T >= 0).all(axis=1) == (U @ red.T >= 0).all(axis=1)).all()
    assert len(red) >= 50


def test_cone_vertices_few_rows_pass_through_and_degenerate_sets_do_not_crash():
    r = np.array([[1.0, 0.0, 0.2], [0.0, 1.0, -0.1]])
    assert len(SH._cone_vertices(r)) == 2
    R = np.tile(np.array([[1.0, 0.0, 0.1]]), (50, 1)) * np.linspace(1, 2, 50)[:, None]     # all parallel
    assert len(SH._cone_vertices(R)) >= 1
    cop = np.stack([np.cos(np.linspace(0, 1.5, 60)), np.sin(np.linspace(0, 1.5, 60)), np.zeros(60)], 1)   # coplanar, one half-space
    red = SH._cone_vertices(cop)
    assert 2 <= len(red) <= 3
