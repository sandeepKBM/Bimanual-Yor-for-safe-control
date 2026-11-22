"""levelset: analytic checks (disc, half-plane, L-shape non-star-shaped, 1-D), evals vs grid, determinism.  Pure numpy."""
import numpy as np

from world_model.v2.checks import levelset as LS

BOX2 = [(0.0, 1.0), (0.0, 1.0)]


def disc(x, c=(0.3, 0.4), r=0.25):
    return r - float(np.hypot(x[0] - c[0], x[1] - c[1]))        # margin >= 0 inside


def test_disc_boundary_and_evals_vs_grid():
    tol = 1e-3
    ls = LS.ray_bisect(disc, BOX2, anchor=(0.3, 0.4), n_rays=24, tol=tol, seed=1)
    assert ls.guarantee == "sampled" and "not a certificate" in ls.note and not ls.anchor_fails
    assert len(ls.boundary) == 24                                # the disc is inside the box: every ray crosses
    for b in ls.boundary:
        assert abs(disc(np.array(b["x"]))) < 2 * tol and b["width"] < tol
    assert not ls.nonmonotone_rays
    grid_evals = (int(np.ceil(1 / tol)) + 1) ** 2                # grid with spacing tol (the same boundary resolution)
    assert ls.n_evals < grid_evals / 100


def test_distance_to_grid_boundary():
    ls = LS.ray_bisect(disc, BOX2, (0.3, 0.4), n_rays=24, tol=1e-3, seed=0)
    g = LS.grid_scan(disc, BOX2, 41)
    gp = LS.grid_boundary_points(g)
    assert len(gp) > 20
    assert LS.boundary_distance(ls.boundary_points(), gp, BOX2) < 1.0 / 40       # within one grid cell
    assert ls.n_evals < g.n_evals


def test_half_plane_axis_and_no_crossing():
    f = lambda x: 0.6 - x[0]                                      # passes for x0 <= 0.6
    ls = LS.ray_bisect(f, BOX2, (0.1, 0.5), n_rays=8, tol=1e-4, seed=0)
    ax = [b for b in ls.boundary if abs(b["direction"][0] - 1) < 1e-9]
    assert len(ax) == 1 and abs(ax[0]["x"][0] - 0.6) < 1e-4
    assert any(n["direction"][0] < 0 for n in ls.no_crossing)     # -x ray exits at x0 = 0 and passes
    assert len(ls.boundary) + len(ls.no_crossing) == 8


def test_bool_f_and_anchor_fails():
    ls = LS.ray_bisect(lambda x: bool(x[0] < 0.5), [(0, 1)], (0.1,), n_rays=2, tol=1e-3)
    assert len(ls.boundary) == 1 and abs(ls.boundary[0]["x"][0] - 0.5) < 2e-3
    bad = LS.ray_bisect(lambda x: -1.0, BOX2, (0.5, 0.5))
    assert bad.anchor_fails and bad.boundary == [] and bad.n_evals == 1 and bad.guarantee == "sampled"


def test_nonmonotone_L_shape_flagged():
    # passing set = union of a block around the anchor and a far block on the +x ray: that ray crosses twice
    def f(x):
        a = (x[0] <= 0.3) and (0.4 <= x[1] <= 0.6)
        b = (0.7 <= x[0] <= 0.9) and (0.4 <= x[1] <= 0.6)
        return a or b
    ls = LS.ray_bisect(f, BOX2, (0.2, 0.5), n_rays=4, tol=1e-3, n_check=3)
    assert any(abs(r["direction"][0] - 1) < 1e-9 and "second crossing" in r["kind"] for r in ls.nonmonotone_rays)
    off = LS.ray_bisect(f, BOX2, (0.2, 0.5), n_rays=4, tol=1e-3, n_check=0)
    assert off.nonmonotone_rays == []                             # detection is the interior check only


def test_nonmonotone_exit_passes_but_interior_fails():
    f = lambda x: not (0.4 < x[0] < 0.6)                          # hole on the +x ray; the box exit passes
    ls = LS.ray_bisect(f, [(0, 1)], (0.1,), n_rays=2, tol=1e-3, n_check=3)
    assert any("exit passes" in r["kind"] for r in ls.nonmonotone_rays)


def test_determinism_and_memo():
    calls = []
    def f(x):
        calls.append(tuple(x)); return disc(x)
    a = LS.ray_bisect(f, BOX2, (0.3, 0.4), n_rays=12, tol=1e-3, seed=7)
    n1 = len(calls)
    b = LS.ray_bisect(disc, BOX2, (0.3, 0.4), n_rays=12, tol=1e-3, seed=7)
    c = LS.ray_bisect(disc, BOX2, (0.3, 0.4), n_rays=12, tol=1e-3, seed=8)
    assert a.to_dict() == b.to_dict() and a.to_dict() != c.to_dict()
    assert n1 == a.n_evals == len(set(calls))                     # memoized: no point is evaluated twice


def test_max_evals_truncates():
    ls = LS.ray_bisect(disc, BOX2, (0.3, 0.4), n_rays=24, tol=1e-6, max_evals=30)
    assert ls.truncated and ls.n_evals <= 30


def test_3d_rays_cover_and_unit():
    f = lambda x: 0.3 - float(np.linalg.norm(x - 0.5))
    ls = LS.ray_bisect(f, [(0, 1)] * 3, (0.5, 0.5, 0.5), n_rays=30, tol=1e-3, seed=3)
    assert len(ls.boundary) == 30
    assert all(abs(np.linalg.norm(b["direction"]) - 1) < 1e-9 for b in ls.boundary)
    assert max(abs(f(np.array(b["x"]))) for b in ls.boundary) < 2e-3


def test_inward_only_corner_anchor():
    f = lambda x: 0.5 - float(np.hypot(x[0], x[1]))              # quarter disc at the corner (0, 0)
    ls = LS.ray_bisect(f, BOX2, (0.0, 0.0), n_rays=10, tol=1e-3, seed=2, inward_only=True)
    assert ls.boundary and all(min(b["direction"]) >= 0 for b in ls.boundary)
    assert max(abs(f(np.array(b["x"]))) for b in ls.boundary) < 2e-3
    plain = LS.ray_bisect(f, BOX2, (0.0, 0.0), n_rays=10, tol=1e-3, seed=2)
    assert len(ls.boundary) > len(plain.boundary)                # plain wastes the outward rays
