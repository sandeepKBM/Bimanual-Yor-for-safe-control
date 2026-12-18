"""backends/carry/probe_com.py -- where the contents' weight sits, from the joint-torque reads of the claw_guard weighing.  SIMULATION ONLY.  (A2, 2026-12-14)

The admission takes the contents COM anywhere in the box interior (core/worlds/objects.boxed).  This module turns the probe's reads into a smaller COM set; the
admission then judges every row on that set (objects.Measured -> Contents.com_box).  Everything here is pure numpy (no simulation, no probe state); the probe
(probe.ClawGuardProbe) collects the reads and calls it.

Tags.  MODEL = derived below.  MEASURED = from the calibration CALIB.json ("COM", runs/probe_run.py calibrate).  ASSUMED = a number we chose.

1. Statics (MODEL; object hanging free, vertical gravity, no other contact).  Per claw s the arm reads  w_s = (J_s^T)^+ (tau_cmd,s - bias_s) = (F_s, M_s)  at its TCP p_s
   (world axes).  The body equilibrium about the claw midpoint O:  sum_s F_s = (0, 0, M g),  sum_s [M_s + (p_s - O) x F_s] = (c - O) x (0, 0, M g).  The internal force
   (squeeze, any vertical split) cancels in the sum.  So the TOTAL COM (empty crate + contents) offset from O is  (c-O)_x = -Mom_y / Fz,  (c-O)_y = +Mom_x / Fz  and
   the height (c-O)_z does not enter a still, vertically loaded body.
2. Noise (MODEL of the ASSUMED probe.TAU_NOISE = +-0.05 Nm per joint and sample): each wrench component has the bound b_i = TAU_NOISE sum_j |(J^T)^+_ij|; the moment's bound
   adds |r_j| bF_k + |r_k| bF_j for the lever arm r = p_s - O; the COM is a quotient, so its interval is the exact interval quotient (ratio_interval) of [Mom +- bM] and [Fz +- bFz].
   Model residual (friction in the hold, dynamics): a MEASURED half-width EPS_COM_LAT / EPS_COM_FORE [m] of the total COM along / across the claw axis, max over the
   calibration worlds of |noise-free estimate - sim truth| (probe_run calibrate); added to the interval.  Max over n, not a bound.
3. Frame.  The wrench axes are world axes; the admission's object frame (objects.boxed) has its origin at the box centre (xy) and the box bottom (z), rotated by the crate
   yaw yaw_c: d_obj = Rz(-yaw_c) d_world.  The claw midpoint O sits at the box centre xy at the tab height o_z (the Envelope's own model, hpp_static._offsets), so the total
   COM in object xy = d_obj.  A crate-pose offset e (|e| <= e_hw, objects.com_offset_hw of a set world) moves the box centre off O; it enters below.
4. Contents COM from the total.  M c_tot = m_e c_e + m_c c_c, M = m_e + m_c, so  c_c = c_e + k (c_tot - c_e)  with  k = M / m_c = M / (M - m_e)  (decreasing in M).  With the
   probe's mass interval M in [M_lo, M_hi] (M_lo > m_e needed, else the contents mass may be 0 and nothing is learnt: no box):  k in [M_hi/(M_hi-m_e), M_lo/(M_lo-m_e)].
   xy: c_e = (0, 0) (symmetric crate, MODEL; ASSUMED box empty mass and COM as today), so c_c,xy = k d_obj; the interval is the 4-corner product of the k interval and the
   d_obj interval (k and d_obj are treated as independent: conservative).  The crate-pose offset e moves c_e to e: c_c - O = k d - (k-1) e, so the interval is widened by
   (k_hi - 1) e_hw per axis (and the corner shifts of the set world then apply on top: conservative, a double count).
5. Height from a TILT (MODEL).  Tilt the whole carried body by theta about the horizontal world axis through O (both claws rotate rigidly about O; O stays the midpoint).
   The COM offset becomes c' = R(theta) c.  About x:  c'_y = c_y cos th - c_z sin th;  the moment  Mom_x = Fz c'_y.  About y:  c'_x = c_x cos th + c_z sin th,  Mom_y = -Fz c'_x.
   Hence, with the moment read before (Mom0) and after (Momth) the tilt, at the same Fz,
        c_z = (Mom0 cos th - Momth) / (Fz sin th)     (both axes, same form)
   (the unknown c_x, c_y cancel exactly; no small-angle approximation).  The moment of each read is about THAT read's claw midpoint (a body-fixed point of the welded body), so a tracking
   offset of the midpoint during the tilt does not bias c_z (review 12-15: it added Fz d / (Fz sin th) = d / sin th, 23 mm per mm at 2.5 deg).  Interval: numerator +- (|cos th| b0 + bth) (worst-case sum of the two reads' moment bounds) plus the
   residual, denominator Fz in [Fz - bFz, Fz + bFz] sin th (exact quotient).  Size: the height half-width is about (b0 + bth) / (Fz sin th); at 2.5 deg, Fz = 30 N,
   b = 0.5 Nm that is ~0.8 m, so under the ASSUMED noise bound a 2.5 deg tilt does not narrow the height unless the noise bound is much smaller (reported by the experiment).
   Height above O to the object frame: z_obj = c_z + o_z; contents: c_c,z = c_e,z + k (z_obj - c_e,z) (as 4).
6. Height from an ACCELERATION (MODEL).  A pure translation of the body with acceleration a = (a_x, a_y, 0) (no rotation): F = M (a + g e_z) and the moment about O
   (the body's own point; O moves with the body)  Mom = M (c - O) x (a + g e_z):   Mom_x = M (g c_y - c_z a_y),  Mom_y = M (c_z a_x - g c_x).  Two reads with different
   mean accelerations a+ and a- along one axis cancel the static term:   c_z = (Mom_y+ - Mom_y-) / (M (a_x+ - a_x-))  (x axis; y axis: -(Mom_x+ - Mom_x-) / (M (a_y+ - a_y-))).
   M = Fz / g (the vertical force is unchanged by a horizontal acceleration).  The arm links accelerate too: their inertial torque M_aa(q) qdd is subtracted from the read torque
   (the arm's own model, as bias; qdd from the encoder history).  Interval: numerator +- (b+ + b-), denominator exact; plus the residual.  Height half-width about
   (b+ + b-) g / (Fz (a+ - a-)): at a = 0.3 m/s^2 the same order as the tilt (reported by the experiment).
Everything is sampled over the reads of the run (no proof); the set it returns is conditional on the noise bound and on the residuals above.
"""
from __future__ import annotations

import numpy as np

from world_model.v2.core.config import WEIGH_COM_OPTIONS

G = 9.81
OPTIONS = WEIGH_COM_OPTIONS
TILT_MAX_DEG = 2.5          # ASSUMED (user-listed 2026-12-14): largest probe tilt [deg]; under the task's U tilt limit (3 deg)
ACC_MAX = 0.3               # ASSUMED (user-listed 2026-12-14): largest probe acceleration [m/s^2]
TILT_MIN_DEG = 0.5          # ASSUMED: a tilt below this is not run (the clearance leaves no usable signal; the box stays at the xy set)
CLEAR_MARGIN_M = 0.001      # ASSUMED: the lowest box corner stays this far above the support during a tilt [m]


# ------------------------------------------------------------------------------------------------------------- intervals
def cross_bound(r, bF):
    """|bound| of (r x F)_i from per-component force bounds bF (r exact): |r_j| bF_k + |r_k| bF_j."""
    r, bF = np.abs(np.asarray(r, float)), np.asarray(bF, float)
    return np.array([r[1] * bF[2] + r[2] * bF[1], r[2] * bF[0] + r[0] * bF[2], r[0] * bF[1] + r[1] * bF[0]])


def ratio_interval(n_lo, n_hi, d_lo, d_hi):
    """interval of n / d over n in [n_lo, n_hi], d in [d_lo, d_hi], d_lo > 0 (the extremes are at the corners); None when d_lo <= 0."""
    if d_lo <= 0:
        return None
    v = [n_lo / d_lo, n_lo / d_hi, n_hi / d_lo, n_hi / d_hi]
    return min(v), max(v)


def mul_interval(a, b):
    """interval of x y over x in a = (lo, hi), y in b."""
    v = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    return min(v), max(v)


def widen(iv, h):
    """iv grown by h on both sides (h >= 0)."""
    return iv[0] - h, iv[1] + h


def intersect(ivs):
    """intersection of intervals (lo, hi); None when it is empty (the reads contradict each other: the caller falls back to no measurement)."""
    lo, hi = max(i[0] for i in ivs), min(i[1] for i in ivs)
    return (lo, hi) if lo <= hi else None


def axes(pl, pr):
    """(a_hat, f_hat): horizontal unit vectors, a_hat from the right claw to the left claw (the claw axis; + toward the left claw), f_hat = a_hat x z (fore-aft, perpendicular)."""
    a = np.asarray(pl, float) - np.asarray(pr, float)
    a = np.array([a[0], a[1], 0.0])
    a /= np.linalg.norm(a)
    return a, np.cross(a, np.array([0.0, 0.0, 1.0]))


def proj_interval(x_iv, y_iv, u):
    """interval of u_x X + u_y Y over X in x_iv, Y in y_iv (intervals as (lo, hi))."""
    ax = sorted((u[0] * x_iv[0], u[0] * x_iv[1]))
    ay = sorted((u[1] * y_iv[0], u[1] * y_iv[1]))
    return ax[0] + ay[0], ax[1] + ay[1]


# ------------------------------------------------------------------------------------------------------------- wrench
def net_wrench(claws, O):
    """(F (3,), bF (3,), Mom (3,), bMom (3,)): the summed claw wrench and its moment about O (world axes), with the per-component noise bounds.  claws: list of dict(w=(6,) [F; M] at the
    TCP, b=(6,) per-component noise bound, p=(3,) TCP)."""
    F, bF, Mt, bM = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    for c in claws:
        w, b, r = np.asarray(c["w"], float), np.asarray(c["b"], float), np.asarray(c["p"], float) - np.asarray(O, float)
        F += w[:3]
        bF += b[:3]
        Mt += w[3:] + np.cross(r, w[:3])
        bM += b[3:] + cross_bound(r, b[:3])
    return F, bF, Mt, bM


def wrench_com(claws, O):
    """horizontal COM of the carried body from the claws' wrenches (statics, module doc 1-2).  O: reference point (3,).  Returns dict(Fz, Fz_b, Mx, My, Mx_b, My_b, x, y (point, offset of
    the COM from O in world x / y), x_lo, x_hi, y_lo, y_hi (noise-bound interval)).  The bound is the propagated torque-noise bound only; the model residual is added by total_com."""
    F, bF, Mt, bM = net_wrench(claws, O)
    out = dict(Fz=float(F[2]), Fz_b=float(bF[2]), Mx=float(Mt[0]), My=float(Mt[1]), Mx_b=float(bM[0]), My_b=float(bM[1]))
    out["y"] = out["Mx"] / out["Fz"] if out["Fz"] > 0 else None
    out["x"] = -out["My"] / out["Fz"] if out["Fz"] > 0 else None
    d_lo, d_hi = out["Fz"] - out["Fz_b"], out["Fz"] + out["Fz_b"]
    iy = ratio_interval(out["Mx"] - out["Mx_b"], out["Mx"] + out["Mx_b"], d_lo, d_hi)
    ix = ratio_interval(-out["My"] - out["My_b"], -out["My"] + out["My_b"], d_lo, d_hi)
    out["y_lo"], out["y_hi"] = iy if iy else (None, None)
    out["x_lo"], out["x_hi"] = ix if ix else (None, None)
    return out


def midpoint(claws):
    """the claw midpoint O of a read (mean of the TCPs)."""
    return np.mean([np.asarray(c["p"], float) for c in claws], axis=0)


# ------------------------------------------------------------------------------------------------------------- horizontal COM
def rot_xy(x_iv, y_iv, yaw):
    """the interval box (x_iv, y_iv) in world axes seen in the frame rotated by yaw (d_obj = Rz(-yaw) d_world): the bounding interval box."""
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return proj_interval(x_iv, y_iv, (c, s)), proj_interval(x_iv, y_iv, (-s, c))


def total_com(claws, yaw_c=0.0, eps_lat=0.0, eps_fore=0.0, O=None, yaw_hw=0.0):
    """interval of the TOTAL COM offset from the claw midpoint O in the OBJECT frame (module doc 1-3): dict(x_iv, y_iv (object axes, noise bound + residual), x_noise_iv, y_noise_iv
    (noise bound only), Fz, Fz_b, M_kg (mass interval of the vertical read), eps_lat, eps_fore).  None when Fz - Fz_b <= 0.  claws[0] = left, claws[1] = right (the claw axis a_hat = left - right).
    The residual eps (claw axis / across it) is added in world axes before the rotation: world x gets |a_x| eps_lat + |f_x| eps_fore, y likewise.
    yaw_hw [rad]: the crate yaw is known only to +-yaw_hw, so the rotation of the offset into the object frame is off by up to yaw_hw: both object-frame intervals are widened by r yaw_hw,
    r = the largest horizontal offset in the (widened) world interval (MODEL: |R(d) - R(d')| <= |d| |d - d'| for a rotation error d - d')."""
    O = midpoint(claws) if O is None else np.asarray(O, float)
    wc = wrench_com(claws, O)
    if wc["x_lo"] is None:
        return None
    a, f = axes(claws[0]["p"], claws[1]["p"])
    hx, hy = abs(a[0]) * eps_lat + abs(f[0]) * eps_fore, abs(a[1]) * eps_lat + abs(f[1]) * eps_fore
    x_iv, y_iv = (wc["x_lo"], wc["x_hi"]), (wc["y_lo"], wc["y_hi"])
    xw, yw = widen(x_iv, hx), widen(y_iv, hy)
    ry = float(np.hypot(max(abs(xw[0]), abs(xw[1])), max(abs(yw[0]), abs(yw[1])))) * float(yaw_hw)
    (xo, yo), (xn, yn) = rot_xy(xw, yw, yaw_c), rot_xy(x_iv, y_iv, yaw_c)
    xo, yo = widen(xo, ry), widen(yo, ry)
    fz_lo, fz_hi = wc["Fz"] - wc["Fz_b"], wc["Fz"] + wc["Fz_b"]
    return dict(x_iv=xo, y_iv=yo, x_noise_iv=xn, y_noise_iv=yn, Fz=wc["Fz"], Fz_b=wc["Fz_b"], M_kg=(fz_lo / G, fz_hi / G), eps_lat=eps_lat, eps_fore=eps_fore,
                point_world=(wc["x"], wc["y"]), O=O.tolist())


def k_interval(M_iv, m_e):
    """k = M / (M - m_e) over M in M_iv (decreasing in M); None when M_lo <= m_e (the contents mass may be zero: nothing is learnt)."""
    if M_iv[0] - m_e <= 1e-6:
        return None
    return M_iv[1] / (M_iv[1] - m_e), M_iv[0] / (M_iv[0] - m_e)


def contents_from_total(t_iv, k_iv, c_e=0.0, widen_by=0.0):
    """contents COM interval c_c = c_e + k (t - c_e) (module doc 4) from the total's interval t (same frame as c_e), the k interval; widened by `widen_by` (the crate-pose term)."""
    t = (t_iv[0] - c_e, t_iv[1] - c_e)
    lo, hi = mul_interval(k_iv, t)
    return widen((lo + c_e, hi + c_e), widen_by)


def contents_xy(tot, M_iv, m_e, e_hw=(0.0, 0.0)):
    """(x_iv, y_iv) of the CONTENTS COM in the object frame from total_com's result and the probe mass interval M_iv = (M_lo, M_hi) [kg total], empty crate mass m_e (empty COM xy = 0,
    MODEL).  e_hw: crate-pose half-widths (x, y), object axes (0 for a truth world).  None when the contents mass may be zero or tot is None."""
    if tot is None:
        return None
    k = k_interval(M_iv, m_e)
    if k is None:
        return None
    w = k[1] - 1.0
    return contents_from_total(tot["x_iv"], k, 0.0, w * e_hw[0]), contents_from_total(tot["y_iv"], k, 0.0, w * e_hw[1])


# ------------------------------------------------------------------------------------------------------------- height
def height_tilt(read0, readth, theta, axis, eps=0.0, point=False):
    """interval of the TOTAL COM height above O from a tilt of theta [rad, > 0] about the world axis `axis` ("x" or "y") (module doc 5).  read0 / readth: dict(claws=[...]) of the reads before and
    during the tilt (each moment is taken about that read's own claw midpoint, a point fixed in the welded body; both reads give Fz).  eps: MEASURED residual [m] (EPS_COM_Z_TILT).  None when sin(theta) <= 0 or Fz - Fz_b <= 0.
    point=True (diagnostic, calibration): the noise-free point estimate as a degenerate interval (noise bounds dropped, Fz = the mean of the two reads)."""
    if theta <= 0:
        return None
    O = midpoint(read0["claws"])
    F0, bF0, M0, bM0 = net_wrench(read0["claws"], O)
    F1, bF1, M1, bM1 = net_wrench(readth["claws"], midpoint(readth["claws"]))      # the tilted read's OWN claw midpoint (the claws are welded: a body-fixed point; a tracking offset d of it would add Fz d to a moment about the old O)
    i = {"x": 0, "y": 1}[axis]
    c, s = float(np.cos(theta)), float(np.sin(theta))
    n = M0[i] * c - M1[i]
    bn = abs(c) * bM0[i] + bM1[i]
    fz_lo = max(F0[2] - bF0[2], F1[2] - bF1[2])                         # both reads see the same vertical force: the tighter bound is sound
    fz_hi = min(F0[2] + bF0[2], F1[2] + bF1[2])
    if point:
        fz_lo = fz_hi = 0.5 * (F0[2] + F1[2])
        bn = 0.0
    if fz_lo <= 0 or fz_lo > fz_hi:
        return None
    iv = ratio_interval(n - bn, n + bn, fz_lo * s, fz_hi * s)
    return None if iv is None else widen(iv, eps)


def height_accel(plus, minus, axis, eps=0.0, point=False):
    """interval of the TOTAL COM height above O from two reads with different mean horizontal accelerations along the world axis `axis` (module doc 6).  plus / minus: dict(claws=[...], a=mean
    acceleration along the axis [m/s^2], O=claw midpoint of that read).  The moment of each read is about its own midpoint.  None when |a+ - a-| = 0 or Fz - Fz_b <= 0."""
    da = float(plus["a"]) - float(minus["a"])
    if abs(da) < 1e-9:
        return None
    Fp, bFp, Mp, bMp = net_wrench(plus["claws"], midpoint(plus["claws"]))
    Fm, bFm, Mm, bMm = net_wrench(minus["claws"], midpoint(minus["claws"]))
    i = {"x": 1, "y": 0}[axis]                                          # a_x moves Mom_y;  a_y moves Mom_x (with the sign below)
    sg = 1.0 if axis == "x" else -1.0
    fz_lo = max(Fp[2] - bFp[2], Fm[2] - bFm[2])
    fz_hi = min(Fp[2] + bFp[2], Fm[2] + bFm[2])
    if point:
        fz_lo = fz_hi = 0.5 * (Fp[2] + Fm[2])
        bMp = bMm = np.zeros(3)
    if fz_lo <= 0 or fz_lo > fz_hi:
        return None
    n = sg * (Mp[i] - Mm[i]) * (1.0 if da > 0 else -1.0)             # c_z = n / (Fz |da| / g)
    bn = bMp[i] + bMm[i]
    iv = ratio_interval(n - bn, n + bn, fz_lo * abs(da) / G, fz_hi * abs(da) / G)
    return None if iv is None else widen(iv, eps)


def contents_z(z_tot_iv, o_z, M_iv, m_e, c_e_z, e_hz=0.0):
    """contents COM height in the object frame (above the box bottom) from the total's height above O: z_obj = z + o_z, then c_c = c_e + k (z_obj - c_e) (module doc 4-5).  None when the
    contents mass may be zero.  e_hz [m]: the crate-pose z half-width (core com_offset_hw z): the claw midpoint is o_z +- e_hz above the box bottom, so z_obj widens by it, and the crate offset
    widens the contents interval by (k_hi - 1) e_hz as for x and y (review 12-15)."""
    k = k_interval(M_iv, m_e)
    if k is None or z_tot_iv is None:
        return None
    return contents_from_total((z_tot_iv[0] + o_z - e_hz, z_tot_iv[1] + o_z + e_hz), k, c_e_z, (k[1] - 1.0) * e_hz)


# ------------------------------------------------------------------------------------------------------------- the set
def com_box(x_iv, y_iv, z_iv=None):
    """((lo x, y, z), (hi x, y, z)) object frame; z_iv None = no height information (-inf, +inf: the admission clips it to the box interior)."""
    z = (-np.inf, np.inf) if z_iv is None else z_iv
    return (float(x_iv[0]), float(y_iv[0]), float(z[0])), (float(x_iv[1]), float(y_iv[1]), float(z[1]))


def clip_box(box, lo_in, hi_in):
    """box ∩ [lo_in, hi_in] (3-vectors, the interior); None when empty on some axis."""
    lo = np.maximum(np.asarray(box[0], float), np.asarray(lo_in, float))
    hi = np.minimum(np.asarray(box[1], float), np.asarray(hi_in, float))
    return None if np.any(lo > hi) else (lo, hi)


def widths(box):
    """per-axis width [m] of a com_box (inf where unbounded)."""
    return [float(h - l) for l, h in zip(*box)]


def tilt_limit(rise_m, corner_y, theta_max_deg=TILT_MAX_DEG, z_c=0.0, margin=CLEAR_MARGIN_M, pitch_deg=0.0):
    """the largest tilt [deg] <= theta_max_deg about a horizontal axis through O that keeps the lowest box corner above the support (module doc 5; MODEL, rigid box).  The corner at
    horizontal distance |corner_y| from the tilt axis and z_c below O (z_c >= 0, the tab height o_z for the box bottom) drops by  z_c (1 - cos th) + |corner_y| sin th  when the tilt
    swings it down; the rise of the box bottom above the support is rise_m.  pitch_deg (ASSUMED bound on the pitch the hanging box already has about that axis, either sign) is added to the tilt
    angle in the drop (the corner is already that much lower), so the check holds for the tilt toward the low side.  Returns 0 when even the smallest tilt does not fit."""
    th = np.radians(theta_max_deg)
    p = abs(np.radians(pitch_deg))
    drop = lambda t: z_c * (1.0 - np.cos(t + p)) + abs(corner_y) * np.sin(t + p)
    if rise_m - margin >= drop(th):
        return float(theta_max_deg)
    if rise_m - margin < drop(0.0):
        return 0.0
    lo, hi = 0.0, th
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if rise_m - margin >= drop(mid) else (lo, mid)
    return float(np.degrees(lo))
