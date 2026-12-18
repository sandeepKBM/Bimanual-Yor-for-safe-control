"""runs/probe_com_study.py pure helpers: the wrench COM (statics), interval arithmetic, axes, the case grid.  No simulation."""
import numpy as np
import pytest

from world_model.v2.runs import probe_com_study as S


def _claws(com, M=3.0, split=0.37, fx=2.0, fy=-1.0, Ml=(0.3, -0.2, 0.1)):
    """wrenches (F, M at each TCP) that hold a mass M with COM `com` (world axes, vertical gravity): any vertical split, any squeeze force, any claw moment Ml of the left claw."""
    g = S.G
    pl, pr = np.array([0.0, 0.15, 0.9]), np.array([0.0, -0.15, 0.9])
    O = 0.5 * (pl + pr)
    Fl, Fr = np.array([fx, fy, split * M * g]), np.array([-fx, -fy, (1 - split) * M * g])
    Mt = np.cross(np.asarray(com, float) - O, np.array([0.0, 0.0, M * g]))              # total moment the arms apply about O
    Ml = np.asarray(Ml, float)
    Mr = Mt - Ml - np.cross(pl - O, Fl) - np.cross(pr - O, Fr)
    b = np.full(6, 0.0)
    return [dict(w=np.r_[Fl, Ml], b=b, p=pl), dict(w=np.r_[Fr, Mr], b=b, p=pr)], O


@pytest.mark.parametrize("split,Ml", [(0.5, (0, 0, 0)), (0.2, (1.0, -0.5, 0.2)), (0.9, (-3.0, 2.0, 0.0))])
def test_wrench_com_independent_of_the_split(split, Ml):
    claws, O = _claws((0.031, -0.047, 0.8), split=split, Ml=Ml)
    r = S.wrench_com(claws, O)
    assert r["x"] == pytest.approx(0.031 - O[0], abs=1e-9)
    assert r["y"] == pytest.approx(-0.047 - O[1], abs=1e-9)
    assert r["Fz"] / S.G == pytest.approx(3.0)


def test_wrench_com_height_does_not_enter():
    a, O = _claws((0.02, 0.01, 0.6))
    b, _ = _claws((0.02, 0.01, 1.4))
    ra, rb = S.wrench_com(a, O), S.wrench_com(b, O)
    assert ra["x"] == pytest.approx(rb["x"]) and ra["y"] == pytest.approx(rb["y"])


def test_wrench_com_interval_contains_truth_under_bounded_noise():
    rng = np.random.default_rng(0)
    claws, O = _claws((0.031, -0.047, 0.8))
    b = np.array([0.05, 0.05, 0.05, 0.02, 0.02, 0.02])
    for c in claws:
        c["b"] = b
    for _ in range(50):
        noisy = [dict(c, w=c["w"] + rng.uniform(-b, b)) for c in claws]
        r = S.wrench_com(noisy, O)
        assert r["x_lo"] <= 0.031 - O[0] <= r["x_hi"] and r["y_lo"] <= -0.047 - O[1] <= r["y_hi"]


def test_ratio_interval_and_none():
    assert S.ratio_interval(1.0, 2.0, 2.0, 4.0) == (0.25, 1.0)
    assert S.ratio_interval(-1.0, 2.0, 1.0, 2.0) == (-1.0, 2.0)
    assert S.ratio_interval(1.0, 2.0, 0.0, 1.0) is None


def test_axes_and_projection():
    a, f = S.axes([0.4, 0.2, 1.0], [0.4, -0.2, 1.0])
    assert np.allclose(a, [0, 1, 0]) and np.allclose(f, [1, 0, 0])
    lo, hi = S.proj_interval((-0.01, 0.02), (0.0, 0.03), np.array([0.0, 1.0]))
    assert (lo, hi) == (0.0, 0.03)


def test_stats_uses_magnitude_and_drops_none():
    s = S.stats([-1.0, 2.0, None, 3.0])
    assert s["n"] == 3 and s["max"] == 3.0


def test_cases_grid_counts_and_unique_ids():
    g = S.cases("grid")
    assert len(g) == len({c["id"] for c in g}) == 23 * 3 * 2
    assert len(S.cases("smoke")) == 2
    xs = {tuple(c["xy"]) for c in g if c["group"] == "xy"}
    assert len(xs) == 9 and (0.0, 0.0) in xs
