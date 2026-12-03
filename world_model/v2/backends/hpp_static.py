"""backends/hpp_static.py -- the static rows (static_admission.admit_static) and the probe's rest-pose rows on an HPP plan's own arm configurations
(USER 2026-11-30: "yes add the probe to HPP runs"; decision rule "Yes, static rows").  SIMULATION ONLY.  MODEL, quasi-static:

  arms     each sample's planned arm joint angles on the envelope's arm model (envelope.Arms: the arm MJCF with the base at the start pose).  The
           torque and payload rows depend on the arm angles only: the base is level and every HPP part holds the lift at 0, as in that model
  object   o = midpoint of the two claw TCPs - thresholds.GRASP_DZ in the same model (thresholds.o_ref's rule: the claws on the symmetric tabs).
           The offsets are o - thresholds.o_ref(world), so the envelope's o0 + offset = o
  yaw      R0 = Rz(crate yaw - base yaw) at the grasp: the crate's axes in the arm model, constant while held (the weld is rigid).  The closed-chain
           path uses the identity here (a pre-existing approximation, not changed)
  support  the destination row at the plan's end: the crate point at thresholds.o_ref(world), carried by the planned crate pose from rest to end

Samples: N_PER_PART per part (carry_cert.N_PER_MOVE), evenly in the part's waypoint index, both ends, the boundary sample shared with the next
part.  Guarantee: sampled over the samples (each row is a proof under MODEL at its sample).

Not covered (independent review 2026-11-30): (a) the caller's crate acceleration bound (runs/hpp_wb_smoke: TOPP-RA, a_admit / sqrt 2 per world
axis) holds for the crate frame origin; the contents COM up to ~0.19 m from it adds alpha r + omega^2 r when the crate turns (about 0.14 m/s^2 at
the base yaw limits of the command box); (b) the crate's rotational inertia (I alpha); (c) the bound is on the planned crate spline, not on the FK of the tracked
joints between knots; (d) it holds at DT samples within planners/hpp_plan.RATIO_TOL; (e) the tracking error; (f) R0 is the grasp value, while the
crate's yaw relative to the base drifts over the parts (measured 11-30: up to 1.2 deg world 3, 6.4 deg world 9; u changed by <= 0.02 there);
(g) configurations between samples (11-30: ~150 samples per plan gave the same u as 6 per part on worlds 3, 9).

Plan data come in as plain arrays (backends/ may not import planners/): per part the runner's 18-column q (runs/hpp_wb_smoke.load_solution: base
x, y, yaw, lift, left 7, right 7) and the crate poses (x, y, z, qx, qy, qz, qw) of the full HPP q.
"""
from __future__ import annotations

import numpy as np

from world_model.v2.backends import payload_envelope as PE
from world_model.v2.backends.carry import carry_cert as CC
from world_model.v2.backends.carry import envelope as E
from world_model.v2.backends.carry import thresholds as TH
from world_model.v2.checks.admit import PathSamples

SIDES = ("left", "right")
SEGS = (("lift", "P1"), ("carry", "P2"), ("place", "P3"))      # admission segment <- HPP part
N_PER_PART = CC.N_PER_MOVE
COL = dict(left=slice(4, 11), right=slice(11, 18), yaw=2)


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_R(q):
    """rotation matrix of a quaternion (x, y, z, w)."""
    x, y, z, w = (float(v) for v in q)
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if not (np.isfinite(n) and n > 1e-9):
        raise ValueError(f"quat_R: quaternion {tuple(q)} has norm {n} (not a rotation)")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_yaw(q):
    R = quat_R(q)
    return float(np.arctan2(R[1, 0], R[0, 0]))


def crate_R0(crate_rest, base_yaw):
    """the crate's axes in the arm model at the grasp: Rz(crate yaw - base yaw)."""
    return rz(quat_yaw(np.asarray(crate_rest, float)[3:7]) - float(base_yaw))


def _cap(qs):
    caps = PE.caps()["pot"]
    q = {k: {s: [float(v) for v in np.asarray(qq, float)[COL[s]]] for s in SIDES} for k, qq in qs.items()}
    return dict(caps, q=q, sides=list(SIDES), planner="hpp")


def _offsets(arms, keys, world):
    o_ref = TH.o_ref(world)
    dz = np.array([0.0, 0.0, TH.GRASP_DZ])
    return {k: 0.5 * (arms.terms[(k, "left")]["p"] + arms.terms[(k, "right")]["p"]) - dz - o_ref for k in keys}


class Backend(PE.EnvelopeBackend):
    """checks.admit.Backend on HPP samples: the envelope with R0 (the crate's axes in the arm model); the Arms of a cap are built once."""

    def __init__(self, world, R0):
        super().__init__(world)
        self.R0 = np.asarray(R0, float)
        self._arms = {}

    def arms(self, cap):
        k = id(cap)
        if k not in self._arms:
            self._arms[k] = (cap, E.Arms(cap))                          # the cap is kept, so its id stays unique
        return self._arms[k][1]

    def make_envelope(self, spec, cap, offs):
        return E.Envelope(spec, self.arms(cap), self.o_ref(), self.R0, list(SIDES), grip_mass=PE.caps()["pot"]["gripper_mass"], offsets=offs)


def end_point(world, crate_rest, crate_end):
    """world position of the crate point at thresholds.o_ref(world) when the crate is at crate_end (it is at o_ref when the crate is at crate_rest)."""
    o = TH.o_ref(world)
    pr, pe = np.asarray(crate_rest, float)[:3], np.asarray(crate_end, float)[:3]
    return pe + quat_R(crate_end[3:7]) @ (quat_R(crate_rest[3:7]).T @ (o - pr))


def path_samples(parts, world, crate_rest, crate_end, base_yaw_grasp, n=N_PER_PART):
    """parts: {"P1": (m, 18), "P2": ..., "P3": ...} -> (PathSamples, Backend).  Keys p0 (the grasp configuration), p1, ...; per_seg lift / carry / place."""
    qs, per_seg, prev, k = {}, {}, None, 0
    for seg, pn in SEGS:
        Q = np.asarray(parts[pn], float)
        idx = np.unique(np.round(np.linspace(0, len(Q) - 1, n + 1)).astype(int))
        keys = []
        for j, i in enumerate(idx):
            if j == 0 and prev is not None:
                keys.append(prev)                                       # shared boundary sample
                continue
            key = f"p{k}"
            k += 1
            qs[key] = Q[i]
            keys.append(key)
        per_seg[seg] = keys
        prev = keys[-1]
    be = Backend(world, crate_R0(crate_rest, base_yaw_grasp))
    cap = _cap(qs)
    arms = be.arms(cap)
    offs = _offsets(arms, list(qs), world)
    cap["tcp"] = {k: {s: arms.terms[(k, s)]["p"].tolist() for s in SIDES} for k in qs}
    disp = end_point(world, crate_rest, crate_end) - TH.o_ref(world)
    return PathSamples(offs, per_seg, cap, disp), be


def rest_envelope(world, q_grasp, R0, spec):
    """the probe's rest-pose Envelope (path key "p0") at the planned grasp arms q_grasp (18 columns); spec as probe._rest_envelope_c (the prior)."""
    be = Backend(world, R0)
    cap = _cap({"p0": q_grasp})
    arms = be.arms(cap)
    return E.Envelope(spec, arms, TH.o_ref(world), be.R0, list(SIDES), grip_mass=PE.caps()["pot"]["gripper_mass"], offsets=_offsets(arms, ["p0"], world))


def admit(task, world, c_lo, c_hi, path, be):
    """the static admission of contents mass [c_lo, c_hi] on the HPP samples (static_admission.admit_static, planner "hpp")."""
    from world_model.v2.backends import static_admission as SA
    from world_model.v2.backends.carry import probe as PR
    spec = PR.interval_spec(task, c_lo, c_hi, world=world)
    end_xy = TH.o_ref(world)[:2] + np.asarray(path.disp, float)[:2]
    return SA.admit_static(task, (round(float(c_lo), 4), round(float(c_hi), 4)), world, spec, path, "hpp", be=be, end_xy=end_xy)


def c_admit_max(task, world, path, be, tol=0.01):
    """largest contents mass c with [c, c] admitted (bisection, as probe._c_admit_max_on: admission is monotone in the mass, MODEL); None if the
    lightest prior member is refused."""
    from world_model.v2.backends.carry import probe as PR
    lo, hi = PR.prior_contents(task)
    adm = lambda c: not admit(task, world, c, c, path, be)["action"].startswith("refuse")
    if not adm(lo):
        return None
    if adm(hi):
        return hi
    a, b = lo, hi
    while b - a > tol:
        c = 0.5 * (a + b)
        a, b = (c, b) if adm(c) else (a, c)
    return a
