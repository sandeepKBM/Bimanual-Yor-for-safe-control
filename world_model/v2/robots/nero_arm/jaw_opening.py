"""robots/nero_arm/jaw_opening.py -- STANDALONE (numpy / math only; no repo imports, so the HPP server runs it too): the closed jaw angle of the tab grasp at a claw tilt, exactly the search of
backends/carry/nyu_hold.hold_opening(pitch=) written as a (numba-jitted when numba is installed) loop.  SIMULATION ONLY.

hold_opening's definition (MODEL): the claw pitched by p about the object x axis through the tab centre needs the pad-to-pad gap
    need(z) = target / cos p + 2 |z - z_c| tan |p|                    (target = tab thickness + 2 clearance)
at every depth z in a linspace(z_lo, z_hi, n_z) along the pads, and the jaw angle is the LARGEST theta on the grid k * theta_step (k = 0 .. n - 1, n = ceil(theta_max / theta_step), as np.arange)
whose gap(theta, z) >= need(z) at every z.  gap is nyu_hold's G.jaw_gap_m (a closed form in theta: two straight inner edges rotated about their pivots).  The scan is over the whole grid, so the
result equals hold_opening's by construction (no monotonicity assumed); the loop stops early per theta at the first z that fails.

params (dict, JSON-able; nyu_hold.jaw_params() builds it from the repo constants, the HPP problem carries it):
    pivot_y, pivot_z   JAW_PIVOT_YZ_M            [m]    (MEASURED nyu_gripper)
    inner_angle        JAW_INNER_ANGLE_RAD        [rad]  (MEASURED)
    y160               JAW_INNER_Y160_M           [m]    (MEASURED: y of the open inner edge at z = 0.160)
    z_lo, z_hi, z_c    pad depths [m]: the tab's outer end, the deepest pad point, the pivot of the tilt (the tab centre)
    target             tab thickness + 2 clearance [m]   (clearance ASSUMED 2 mm per side, nyu_gripper.GRASP_CLEARANCE_M)
    theta_step, theta_max   the jaw angle grid [rad]
    n_z                number of z samples (12)
"""
import math

import numpy as np

try:                                            # numba is not in the HPP env: the same loop runs as plain python there (a few ms per call)
    from numba import njit
except ImportError:                             # pragma: no cover
    def njit(*a, **k):
        if len(a) == 1 and callable(a[0]) and not k:
            return a[0]
        return lambda f: f


@njit(cache=False)
def _gap(theta, z, py, pz, p0y, p0z, d0y, d0z):
    """nyu_hold's G.jaw_gap_m(theta, z), the same arithmetic."""
    c, s = math.cos(theta), math.sin(theta)
    px, pzz = c * p0y - s * p0z, s * p0y + c * p0z
    dy, dz = c * d0y - s * d0z, s * d0y + c * d0z
    if abs(dz) < 1e-9:
        return math.nan
    return 2.0 * (py + px + (z - pz - pzz) * dy / dz)


@njit(cache=False)
def _scan(zs, need, py, pz, p0y, p0z, d0y, d0z, n, step):
    """-> the largest grid index k in 0 .. n-1 with gap(k * step, z) >= need(z) for every z; -1 when none."""
    best = -1
    for k in range(n):
        th = k * step
        ok = True
        for i in range(zs.shape[0]):
            if not (_gap(th, zs[i], py, pz, p0y, p0z, d0y, d0z) >= need[i]):
                ok = False
                break
        if ok:
            best = k
    return best


def theta_hold(params, pitch_deg=0.0):
    """the closed jaw angle theta [rad] at the claw tilt `pitch_deg` (sign irrelevant).  Raises RuntimeError when no angle keeps the gap (hold_opening's error)."""
    P = params
    kk = math.tan(float(P["inner_angle"]))
    p0y, p0z = float(P["y160"]) - float(P["pivot_y"]), 0.160 - float(P["pivot_z"])
    nrm = math.hypot(kk, 1.0)
    d0y, d0z = kk / nrm, 1.0 / nrm
    zs = np.linspace(float(P["z_lo"]), float(P["z_hi"]), int(P["n_z"]))
    p = math.radians(abs(float(pitch_deg)))
    need = float(P["target"]) / math.cos(p) + 2.0 * np.abs(zs - float(P["z_c"])) * math.tan(p)
    step = float(P["theta_step"])
    n = int(math.ceil(float(P["theta_max"]) / step))
    k = int(_scan(zs, need, float(P["pivot_y"]), float(P["pivot_z"]), p0y, p0z, d0y, d0z, n, step))
    if k < 0:
        raise RuntimeError(f"no jaw angle keeps the gap >= {need.max() * 1e3:.1f} mm over the pad at pitch {pitch_deg:g} deg")
    return k * step
