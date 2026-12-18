"""backends/carry/probe_com.py: the COM set from the probe's reads, on synthetic wrenches (statics, MODEL).  No simulation."""
import numpy as np
import pytest

from world_model.v2.backends.carry import probe_com as PC

G = PC.G


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def make_claws(c_off, M=3.0, split=0.37, sq=(2.0, -1.0), Ml=(0.3, -0.2, 0.1), O=(0.4, 0.1, 0.9), axis=(0.0, 1.0), a=(0.0, 0.0), noise=None, b=0.0):
    """wrenches [F; M] at the two TCPs of a body of mass M whose COM is c_off from the claw midpoint O, translating with horizontal acceleration a.  Any vertical split, squeeze and claw moment Ml of the left
    claw: the arms' total wrench is fixed by the statics (module doc), the rest is internal.  noise: rng for uniform +-b on every component."""
    O = np.asarray(O, float)
    ax = np.array([axis[0], axis[1], 0.0])
    pl, pr = O + 0.15 * ax, O - 0.15 * ax
    acc = np.array([a[0], a[1], G])
    Ftot = M * acc
    Fl = np.array([sq[0], sq[1], 0.0]) + split * Ftot
    Fr = Ftot - Fl
    Mt = np.cross(np.asarray(c_off, float), Ftot)                         # total moment about O
    Ml = np.asarray(Ml, float)
    Mr = Mt - Ml - np.cross(pl - O, Fl) - np.cross(pr - O, Fr)
    ws = [np.r_[Fl, Ml], np.r_[Fr, Mr]]
    if noise is not None:
        ws = [w + noise.uniform(-b, b, 6) for w in ws]
    return [dict(w=w, b=np.full(6, b), p=p) for w, p in zip(ws, (pl, pr))]


def rot_about(v, axis, th):
    c, s = np.cos(th), np.sin(th)
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if axis == "x" else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return R @ np.asarray(v, float)


@pytest.mark.parametrize("split,Ml,sq", [(0.5, (0, 0, 0), (0, 0)), (0.2, (1.0, -0.5, 0.2), (30.0, 5.0)), (0.9, (-3.0, 2.0, 0.0), (-8.0, 12.0))])
def test_internal_force_and_split_cancel(split, Ml, sq):
    claws = make_claws((0.031, -0.047, 0.1), split=split, Ml=Ml, sq=sq)
    r = PC.wrench_com(claws, PC.midpoint(claws))
    assert r["x"] == pytest.approx(0.031, abs=1e-9) and r["y"] == pytest.approx(-0.047, abs=1e-9)
    assert r["Fz"] / G == pytest.approx(3.0)


def test_height_does_not_enter_the_horizontal_com():
    a = PC.wrench_com(make_claws((0.02, 0.03, 0.0)), np.array([0.4, 0.1, 0.9]))
    b = PC.wrench_com(make_claws((0.02, 0.03, 0.4)), np.array([0.4, 0.1, 0.9]))
    assert a["x"] == pytest.approx(b["x"]) and a["y"] == pytest.approx(b["y"])


@pytest.mark.parametrize("seed", range(6))
def test_total_com_interval_contains_truth_under_noise(seed):
    rng = np.random.default_rng(seed)
    b = 0.07
    yaw = float(rng.uniform(-1.0, 1.0))
    d_obj = np.array([rng.uniform(-0.08, 0.08), rng.uniform(-0.1, 0.1)])
    d_world = rz(yaw)[:2, :2] @ d_obj
    M = float(rng.uniform(0.8, 4.0))
    claws = make_claws((d_world[0], d_world[1], 0.05), M=M, axis=(np.cos(yaw + 1.2), np.sin(yaw + 1.2)), noise=rng, b=b)
    t = PC.total_com(claws, yaw_c=yaw)
    assert t["x_iv"][0] <= d_obj[0] <= t["x_iv"][1] and t["y_iv"][0] <= d_obj[1] <= t["y_iv"][1]
    assert t["M_kg"][0] <= M <= t["M_kg"][1]


def test_residual_widens_the_interval_in_claw_axes():
    claws = make_claws((0.0, 0.0, 0.1), axis=(0.0, 1.0))                      # claw axis = world y: lateral = y, fore-aft = x
    t0, t1 = PC.total_com(claws), PC.total_com(claws, eps_lat=0.004, eps_fore=0.011)
    assert t1["y_iv"][1] - t0["y_iv"][1] == pytest.approx(0.004) and t1["x_iv"][1] - t0["x_iv"][1] == pytest.approx(0.011)
    assert t1["y_noise_iv"] == t0["y_noise_iv"]


def test_contents_com_from_the_total():
    """c_c = c_e + k (c_tot - c_e): the contents sit at +0.06 m, the empty crate at the centre; the interval over the mass interval contains it."""
    m_e, m_c, xc = 0.25, 2.0, 0.06
    M = m_e + m_c
    c_tot = m_c * xc / M
    claws = make_claws((c_tot, 0.0, 0.0), M=M)
    t = PC.total_com(claws)
    x_iv, y_iv = PC.contents_xy(t, (M - 0.1, M + 0.1), m_e)
    assert x_iv[0] <= xc <= x_iv[1] and y_iv[0] <= 0.0 <= y_iv[1]
    pt = PC.contents_xy(t, (M, M), m_e)
    assert pt[0][0] == pytest.approx(xc, abs=1e-9) and pt[0][1] == pytest.approx(xc, abs=1e-9)
    assert PC.contents_xy(t, (0.2, 0.9), m_e) is None                          # lower bound at or below the empty crate: nothing learnt
    assert PC.k_interval((0.3, 0.9), 0.25) is not None and PC.k_interval((0.25, 0.9), 0.25) is None


def test_crate_pose_offset_widens_the_contents_box_by_k_minus_one():
    m_e, M = 0.25, 1.25
    t = PC.total_com(make_claws((0.0, 0.0, 0.0), M=M))
    a, b = PC.contents_xy(t, (M, M), m_e), PC.contents_xy(t, (M, M), m_e, e_hw=(0.01, 0.02))
    k = M / (M - m_e)
    assert a[0][0] - b[0][0] == pytest.approx((k - 1) * 0.01) and a[1][0] - b[1][0] == pytest.approx((k - 1) * 0.02)


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("th_deg", [1.0, 2.5])
def test_height_from_tilt_recovers_cz_exactly_and_the_cross_terms_cancel(axis, th_deg):
    th = np.radians(th_deg)
    c0 = np.array([0.045, -0.06, 0.13])                                          # COM offset from O: the height 0.13 above O
    M = 3.2
    r0 = dict(claws=make_claws(c0, M=M))
    c1 = rot_about(c0, axis, th)                                                  # the carried body rotated rigidly about O
    r1 = dict(claws=make_claws(c1, M=M))
    iv = PC.height_tilt(r0, r1, th, axis)
    assert iv[0] - 1e-9 <= 0.13 <= iv[1] + 1e-9 and iv[1] - iv[0] < 1e-9                       # zero noise bound: the interval is the point, exact (no small-angle approximation)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_height_from_tilt_is_exact_with_a_midpoint_tracking_offset(axis):
    """review finding 1: the claws' midpoint is a body-fixed point; a 1 mm tracking offset of it during the tilt must not bias the height (reference script case: delta 1 mm, 2.5 deg, was -22.9 mm)."""
    th = np.radians(2.5)
    c0 = np.array([0.031, -0.047, -0.06])
    M = 3.0
    O = np.array([0.4, 0.1, 0.9])
    r0 = dict(claws=make_claws(c0, M=M, O=O))
    for delta in (np.zeros(3), np.array([0.0, 0.001, 0.0]), np.array([0.001, 0.0, 0.0005]), np.array([-0.002, 0.0015, 0.0])):
        r1 = dict(claws=make_claws(rot_about(c0, axis, th), M=M, O=O + delta))             # the tilted body, its midpoint tracked delta away from the old O
        iv = PC.height_tilt(r0, r1, th, axis, point=True)
        assert iv[0] == pytest.approx(-0.06, abs=1e-9)


def test_height_from_tilt_noise_interval_contains_truth_and_is_wide():
    rng = np.random.default_rng(3)
    th, b = np.radians(2.5), 0.07
    c0 = np.array([0.02, 0.03, 0.09])
    r0 = dict(claws=make_claws(c0, M=3.0, noise=rng, b=b))
    r1 = dict(claws=make_claws(rot_about(c0, "x", th), M=3.0, noise=rng, b=b))
    iv = PC.height_tilt(r0, r1, th, "x")
    assert iv[0] <= 0.09 <= iv[1]
    assert iv[1] - iv[0] > 0.2                                                    # the size problem of module doc 5: the noise bound swamps a 2.5 deg tilt
    assert PC.height_tilt(r0, r1, 0.0, "x") is None


@pytest.mark.parametrize("axis", ["x", "y"])
def test_height_from_accel_recovers_cz(axis):
    c = np.array([0.03, -0.02, 0.11])
    M = 3.0
    ap, am = (0.24, -0.24)
    mk = lambda a: make_claws(c, M=M, a=(a, 0.0) if axis == "x" else (0.0, a))
    iv = PC.height_accel(dict(claws=mk(ap), a=ap), dict(claws=mk(am), a=am), axis)
    assert iv[0] - 1e-9 <= 0.11 <= iv[1] + 1e-9 and iv[1] - iv[0] < 1e-9
    iv2 = PC.height_accel(dict(claws=mk(am), a=am), dict(claws=mk(ap), a=ap), axis)         # swapped reads: the same height
    assert iv2[0] == pytest.approx(iv[0]) and iv2[1] == pytest.approx(iv[1])
    assert PC.height_accel(dict(claws=mk(ap), a=ap), dict(claws=mk(ap), a=ap), axis) is None


def test_contents_height_conversion():
    m_e, M, c_e_z, o_z = 0.25, 2.25, 0.109, 0.07
    z_cont = 0.06
    c_tot_obj = (m_e * c_e_z + (M - m_e) * z_cont) / M
    iv = PC.contents_z((c_tot_obj - o_z - 1e-4, c_tot_obj - o_z + 1e-4), o_z, (M - 0.05, M + 0.05), m_e, c_e_z)
    assert iv[0] <= z_cont <= iv[1] and iv[1] - iv[0] < 0.02


def test_box_clip_and_widths():
    box = PC.com_box((-0.02, 0.5), (0.0, 0.01))
    assert PC.widths(box)[2] == np.inf
    lo, hi = PC.clip_box(box, (-0.09, -0.12, 0.005), (0.09, 0.12, 0.21))
    assert np.allclose(lo, (-0.02, 0.0, 0.005)) and np.allclose(hi, (0.09, 0.01, 0.21))
    assert PC.clip_box(PC.com_box((0.5, 0.6), (0, 0.01)), (-0.09, -0.12, 0.005), (0.09, 0.12, 0.21)) is None
    assert PC.intersect([(0, 2), (1, 3)]) == (1, 2) and PC.intersect([(0, 1), (2, 3)]) is None


def test_tilt_limit_keeps_the_lowest_corner_above_the_support():
    assert PC.tilt_limit(0.05, 0.12) == PC.TILT_MAX_DEG                           # 50 mm of rise: the full 2.5 deg fits
    th = PC.tilt_limit(0.003, 0.12)
    drop = 0.07 * 0 + 0.12 * np.sin(np.radians(th))
    assert 0.0 < th < PC.TILT_MAX_DEG and drop <= 0.003 - PC.CLEAR_MARGIN_M + 1e-9
    assert PC.tilt_limit(0.0005, 0.12) == pytest.approx(0.0, abs=1e-6)


def test_options_match_the_config():
    from world_model.v2.core import config as CF
    assert PC.OPTIONS == CF.WEIGH_COM_OPTIONS and PC.OPTIONS[0] == "prior"
    assert CF.config().weigh_com == "prior"
    with pytest.raises(ValueError):
        with CF.override(weigh_com="nope"):
            CF.config()


def test_yaw_halfwidth_widens_the_object_frame_interval_by_r_yaw_hw():
    claws = make_claws((0.04, -0.05, 0.05), M=2.55, axis=(0.0, 1.0))
    t0 = PC.total_com(claws, 0.0)                                                         # yaw 0: the object axes are the world axes, r is read off the interval
    t1 = PC.total_com(claws, 0.0, yaw_hw=0.05)
    r = float(np.hypot(max(abs(t0["x_iv"][0]), abs(t0["x_iv"][1])), max(abs(t0["y_iv"][0]), abs(t0["y_iv"][1]))))
    assert t1["x_iv"][0] == pytest.approx(t0["x_iv"][0] - 0.05 * r, abs=1e-9) and t1["y_iv"][1] == pytest.approx(t0["y_iv"][1] + 0.05 * r, abs=1e-9)
    assert t1["x_noise_iv"] == t0["x_noise_iv"]                                           # the noise-only interval is not widened


def test_tilt_limit_includes_an_existing_pitch_and_contents_z_the_crate_z_halfwidth():
    th0, th1 = PC.tilt_limit(0.006, 0.12, z_c=0.1), PC.tilt_limit(0.006, 0.12, z_c=0.1, pitch_deg=1.0)
    assert th1 < th0 <= PC.TILT_MAX_DEG                                                    # review 4: the corner is already lower by the pitch
    assert PC.tilt_limit(0.001, 0.12, z_c=0.1) == 0.0 and PC.tilt_limit(0.003, 0.12, z_c=0.1, pitch_deg=1.0) == 0.0
    a = PC.contents_z((-0.05, -0.03), 0.10, (2.4, 2.6), 0.25, 0.109)
    b = PC.contents_z((-0.05, -0.03), 0.10, (2.4, 2.6), 0.25, 0.109, e_hz=0.005)
    k_hi = 2.4 / (2.4 - 0.25)
    assert b[0] < a[0] and b[1] > a[1]
    assert b[1] - a[1] >= (k_hi - 1.0) * 0.005 - 1e-12                                       # review 5: the crate-pose z half-width, as for x and y
