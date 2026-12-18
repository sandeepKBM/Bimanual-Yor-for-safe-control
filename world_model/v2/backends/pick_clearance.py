"""backends/pick_clearance.py -- the physics behind the pick planner's clearance rows: min signed distance [m] of the arm + hand geoms of one or two NERO arms vs every other
collidable geom of a scene snapshot.  SIMULATION ONLY, no stepping.

  PickClearance(m, data, arms, target_name, target_box)      one object per plan_pick call; `data` is only READ (qpos copied into a private MjData)
  .measure(qs, target="all" | "no_fingers", target_shift=None, target_vs_static=False)  -> (min distance [m], (geom a, geom b))

measure() returns the EQUIVALENT clearance: the plain hull distance for every row except a same-arm link pair, whose value is distance - margin + clearance_min_m, so that
"value >= clearance_min_m" means "distance >= margin" and every call site keeps its `v >= cmin` test and its slack `v - cmin` (= distance - margin).

Distance = exact distance between the convex hulls of two geoms (robots.nero_arm.clearance._hull_pts + the Numba GJK; negative = penetration depth).  mj_geomDistance is NOT used
(it returned 0.0 for separated mesh / box pairs in this repo, clearance.py).  A plane geom is a floor: distance = lowest hull point - plane z.
Pairs checked (arm = the geoms of the bodies left_arm_* / right_arm_*, moving = the arms named in `arms`):
  moving geom vs every static collidable geom (table, obstacles, the base / lift bodies, the idle arm), except
    * body pairs in the model's <contact><exclude> list and parent-child body pairs (the model's own filters);
  moving geom vs a geom of the SAME arm: every pair of bodies that are not the same body and not parent-child (MuJoCo excludes these pairs from contact, the planner does not;
    STRUCTURAL_SAME_ARM lists the pairs the model keeps closer than the clearance at every sampled configuration; the two jaws of one hand are exempt from each other).
    Required hull distance of such a pair (USER 2026-12-09, option a; exact form 2026-12-10): the pair is admitted iff the hull distance stays > 0 over the whole MEASURED joint-error
    box.  A pair with at most TWO joints between its bodies (joints that move exactly one of them; the relative pose depends on those only) has a precomputed table of its hull distance
    over those joints (MODEL geometry; grid step chosen so the Lipschitz gap sum_j rho_j step_j / 2 is about GRID_GAP_M, recorded per pair); the slack is (table minimum over the error box
    [q_j - e_j, q_j + e_j]) - gap, and the equivalent clearance is slack + CLEARANCE_MIN.  A pair with more joints between its bodies keeps the rho margin sum_j e_j rho_j (rho = the
    config-independent bound motion_bound uses on the distance of the moving body's hull from axis j).  e_j = the MEASURED max tracking error of joint j (nero_track_card; max over n).
    Guarantee type: proof under the MODEL hull geometry for the stated gap, with MEASURED (not bounded) e_j.  A pair with a jaw body keeps CLEARANCE_MIN (jaw vs anything as before).
    No card (or a bad one) -> CLEARANCE_MIN for every same-arm pair (fail closed, recorded);
    * the geoms of the TARGET object (named body / geom in the model, or the geoms inside the analytic target box), which are replaced by the analytic target box;
  moving geom vs the other moving arm;
  moving geom vs the analytic target box: every geom (target="all") or every geom except the gripper jaws of the DRIVEN arms (target="no_fingers": those jaws may touch the object at the grasp; the jaws of an arm that is
    not in `qs` are checked like any other geom);
  target_vs_static=True (the lift): the target box, shifted by target_shift, vs every static geom except its SUPPORTS (static geoms within support_tol_m of the box at the start pose).
Supported geom types: box, mesh, cylinder (clearance._hull_pts), sphere and capsule (circumscribed polytope, MODEL: vertices on the sphere of radius r / cos(0.15 rad));
any other type raises (an obstacle is never silently skipped).
"""
from __future__ import annotations

import json
import os

import numpy as np
import mujoco

from world_model.v2.core.config import config
from world_model.v2.core import results as RES
from world_model.v2.robots.nero_arm import clearance as CL
from world_model.v2.robots.nero_arm import gripper as G
from world_model.v2.robots.nero_arm import nyu_gripper as NG

CLEARANCE_MIN = CL.CLEARANCE_MIN     # ASSUMED 5 mm (robots/nero_arm/clearance.py); re-exported so planners/ reads it through backends/

PEN_TOL_M = 1e-6         # numerical: a jaw-vs-object distance above -PEN_TOL_M is "touching, not penetrating" (hull distances of exactly touching boxes carry ~1e-15 noise; GJK threshold 2e-5)
DMAX_M = 0.10            # MODEL: distances above this are reported as DMAX_M (clearance._DMAX)
_POLY_R_FACTOR = 1.0 / np.cos(0.15)   # MODEL: icosphere (3 subdivisions, max vertex-to-facet angle < 0.15 rad) circumscribed


# MEASURED (600 uniform in-limit configurations of the right arm, seed 1, hull distance): link5-link7 separation max 1.07 mm, flange-link5 and flange-link6 always touching or
# overlapping (max 0.0 mm).  These wrist hulls overlap by construction, so no configuration can show CLEARANCE_MIN between them; every other non-adjacent pair is checked.
STRUCTURAL_SAME_ARM = frozenset({("link5", "link7"), ("flange", "link5"), ("flange", "link6")})   # body names without the "<side>_arm_" prefix

SAME_ARM_RULES = ("track_margin", "clearance_min")
_CARD_CACHE = {}


PHASES = ("all", "transit", "approach", "lift", "lift_pose")        # the leg / pose classes of a pick; "all" = the all-phase e_j_max_rad (the default of a PickClearance)


def _phase_errors(c, e):
    """per-phase e_j of a card JSON c (its per_phase maxima over the n episodes) -> dict(e_phase = {phase: (7,)}, phase_src = {phase: text}).
    transit = TRANSIT; approach = max(APPROACH, CLOSE) (the pre-grasp / grasp poses and the approach leg; the jaws close at the grasp pose); lift = LIFT (the lift leg);
    lift_pose = max(LIFT, HOLD) (the lift pose is where the object is held).  A phase the card has no data for gets the all-phase e_j (conservative), and says so."""
    pp = c.get("per_phase") or {}
    ephr = c.get("e_phase_rad") or {}                                   # explicit per-group boxes (nero_track_card_n59: scaled order-statistic boxes) take precedence over per_phase

    def g(name):
        v = (pp.get(name) or {}).get("max_rad")
        if v is None:
            return None
        v = np.asarray(v, float)
        return v if v.shape == (7,) and np.all(np.isfinite(v)) and np.all(v >= 0.0) else None
    want = dict(transit=("TRANSIT",), approach=("APPROACH", "CLOSE"), lift=("LIFT",), lift_pose=("LIFT", "HOLD"))
    ep, src = {"all": e}, {"all": "e_j_max_rad (all four phases)"}
    for ph, names in want.items():
        v = ephr.get(ph)
        if v is not None and len(v) == 7 and np.all(np.isfinite(np.asarray(v, float))) and np.all(np.asarray(v, float) >= 0.0):
            ng = int(((c.get("groups") or {}).get(ph) or {}).get("n") or 0)
            ep[ph], src[ph] = np.asarray(v, float), (f"e_phase_rad (scaled order-statistic box of this phase group: n = {ng} episodes -> 95% coverage of future episode maxima at confidence {1 - 0.95 ** ng:.3f}; "
                                                      "per motion phase, USER 2026-12-10)")
            continue
        arrs = [g(n) for n in names]
        if any(a is None for a in arrs):
            ep[ph], src[ph] = e, "e_j_max_rad (the card has no per-phase data for " + "+".join(names) + ")"
        else:
            ep[ph], src[ph] = np.max(arrs, axis=0), "per_phase max of " + "+".join(names)
    return dict(e_phase=ep, phase_src=src)


def load_track_card(path=None, arm="left"):
    """the MEASURED joint-tracking-error card (runs/house/pick/nero_track_card.py) -> dict(path, e_j (7,) | None, n, commit, reason, arm, cross_arm).  With `path` None the card of `arm`:
    left = config().nero_track_card; right = config().nero_track_card_right, else right_arm/CARD.json next to the left card; when the right card does not exist the LEFT card is used
    and the record says cross_arm=True (an assumption: the left-arm episodes stand in for the right arm).  e_j = the card's per-joint max over all ticks of |q_j - q_ref_j| [rad]; a missing,
    unreadable or malformed card gives e_j None with the reason (the caller falls back to CLEARANCE_MIN: fail closed).  Cached by (path, mtime)."""
    cross = False
    if path is None:
        path = config().nero_track_card
        if arm == "right":
            rp = str(config().nero_track_card_right) if str(config().nero_track_card_right) not in ("", ".") else os.path.join(os.path.dirname(str(path)), "right_arm", "CARD.json")
            if os.path.exists(rp):
                path = rp
            else:
                cross = True
    path = str(path)
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return dict(path=path, e_j=None, n=None, commit=None, reason="card file missing", arm=arm, cross_arm=cross)
    k = (path, mt)
    if k not in _CARD_CACHE:
        try:
            with open(path) as f:
                c = json.load(f)
            e = np.asarray(c["e_j_max_rad"], float)
            if e.shape != (7,) or not np.all(np.isfinite(e)) or np.any(e < 0.0):
                raise ValueError(f"e_j_max_rad must be 7 finite values >= 0, got {c['e_j_max_rad']!r}")
            _CARD_CACHE[k] = dict(path=path, e_j=e, n=int(c.get("n_episodes", 0)), commit=(c.get("code") or {}).get("commit"), reason="", card_arm=c.get("arm"),
                                  **_phase_errors(c, e))
        except Exception as ex:                                   # malformed: fail closed
            _CARD_CACHE[k] = dict(path=path, e_j=None, n=None, commit=None, reason=f"card unreadable: {type(ex).__name__}: {ex}")
    return dict(_CARD_CACHE[k], arm=arm, cross_arm=cross)


def gate_card(arm):
    """the card whose phase boxes gate the skill's phase entries and the box-exit monitor: the arm's own card (load_track_card), or the one named by env BIMANUAL_PICK_GATE_CARDS = "left=PATH;right=PATH"
    (the card measurement: the plans are selected with a provisional card, the gates and the monitor use the pilot boxes)."""
    spec = config().pick_gate_cards
    for part in [x for x in spec.split(";") if x.strip()]:
        k, _, v = part.partition("=")
        if k.strip() == arm and v.strip():
            return load_track_card(v.strip(), arm=arm)
    return load_track_card(arm=arm)


# ---- exact same-arm distance tables (USER 2026-12-09 option a, exact form): for a same-arm pair with at most TWO joints between its bodies the hull distance is a function of those joints only
GRID_GAP_M = 0.001               # MODEL: target of the table's grid gap [m] (the Lipschitz bound of the distance between a grid node and any point of its cell; the step of each joint is chosen from it)
GRID_STEP_MAX_RAD = 0.01         # MODEL: largest grid step [rad]
GRID_STEP_MIN_RAD = 0.004        # MODEL: smallest grid step [rad] (bounds the table size; the pair's actual gap is then larger and is recorded)
BNB_TOL_M = 0.001                # MODEL: branch-and-bound stops refining a cell when the minimum is known to within this [m] (the pair's gap, as GRID_GAP_M for a table)
BNB_REL = 0.25                   # MODEL: ... and within this fraction of the value itself when that is larger (a 100 mm distance needs no 1 mm bound; the result stays a sound lower bound)
BNB_SETTLE_M = 0.02              # MODEL: the search stops once the minimum is proven above this slack [m] (a leg certificate gains nothing from a tighter value of a 20 mm slack)
BNB_MAX_EVALS = 250              # MODEL: hull-distance evaluations per query; past it the (sound) lower bound found so far is returned, so the result is looser, never unsound
TABLE_EXT_RAD = 0.10             # MODEL: a table extends this far beyond each MJCF joint limit (MuJoCo limits are soft and e_j can exceed the planner's limit margin); a pair whose e_j exceeds it uses branch-and-bound
BNB_BUDGET_EVALS = 40000         # MODEL: branch-and-bound evaluations per PickClearance (one plan); once spent every later query returns the root bound D(centre) - sum_j rho_j e_j (the rho margin), so a plan's cost is bounded and the result stays sound, only looser
_TABLES = {}


def _table_dir():
    d = RES.SAME_ARM_DIST_CACHE
    os.makedirs(d, exist_ok=True)
    return d


def _pair_key(Pg, Ph, m, side, g, h, J, steps):
    """hash of everything the table depends on: both hulls (their own geom frames), the relative pose of the two geoms at fixed probe values of the joints between them, the
    joint ranges and the grid steps."""
    import hashlib
    dat = mujoco.MjData(m)
    adr = [int(m.joint(f"{side}_arm_joint{j + 1}").qposadr[0]) for j in J]
    hh = hashlib.sha1()
    hh.update(np.round(Pg, 9).tobytes())
    hh.update(np.round(Ph, 9).tobytes())
    rng = np.random.default_rng(7)
    for _ in range(4):
        dat.qpos[:] = m.qpos0
        for a in adr:
            dat.qpos[a] = rng.uniform(-1.0, 1.0)
        mujoco.mj_kinematics(m, dat)
        Rg, Rh = dat.geom_xmat[g].reshape(3, 3), dat.geom_xmat[h].reshape(3, 3)
        hh.update(np.round(Rg.T @ Rh, 9).tobytes())
        hh.update(np.round(Rg.T @ (dat.geom_xpos[h] - dat.geom_xpos[g]), 9).tobytes())
    for j in J:
        hh.update(np.round(m.jnt_range[m.joint(f"{side}_arm_joint{j + 1}").id], 9).tobytes())
    hh.update(np.round(np.asarray(steps, float), 12).tobytes())
    hh.update(np.round(np.float64(TABLE_EXT_RAD), 12).tobytes())
    return hh.hexdigest()[:24]


def _build_table(m, side, g, h, J, steps, Pg, Ph):
    """hull distance (depth=False: a touching pair is 0.0, capped at 0.3 m) of geoms g, h on the grid of the joints J (each from its lower limit in `steps`, up to its upper limit and
    one node beyond).  The other joints do not enter: they move both bodies."""
    from world_model.v2.robots.nero_arm.gjk_numba import gjk
    dat = mujoco.MjData(m)
    dat.qpos[:] = m.qpos0
    adr = [int(m.joint(f"{side}_arm_joint{j + 1}").qposadr[0]) for j in J]
    lo = [float(m.jnt_range[m.joint(f"{side}_arm_joint{j + 1}").id][0]) - TABLE_EXT_RAD for j in J]
    hi = [float(m.jnt_range[m.joint(f"{side}_arm_joint{j + 1}").id][1]) + TABLE_EXT_RAD for j in J]
    n = [int(np.ceil((hi[k] - lo[k]) / steps[k])) + 1 for k in range(len(J))]
    tab = np.zeros(n, np.float32)
    Pg = np.ascontiguousarray(Pg, float)
    Ph = np.ascontiguousarray(Ph, float)
    for idx in np.ndindex(*n):
        for k, a in enumerate(adr):
            dat.qpos[a] = lo[k] + idx[k] * steps[k]
        mujoco.mj_kinematics(m, dat)
        Wg = Pg @ dat.geom_xmat[g].reshape(3, 3).T + dat.geom_xpos[g]
        Wh = Ph @ dat.geom_xmat[h].reshape(3, 3).T + dat.geom_xpos[h]
        dd = float(gjk(np.ascontiguousarray(Wg), np.ascontiguousarray(Wh), 1e-10, 60))
        tab[idx] = min(dd, 0.3) if dd > 2e-5 else 0.0
    return tab, lo


_NUT_CACHE = {}


def _theta_to_nut(th):
    """nut position [m] that goes with jaw hinge angle th (nyu_gripper.THETA_POLY inverse), cached."""
    k = round(float(th), 9)
    if k not in _NUT_CACHE:
        _NUT_CACHE[k] = float(G.theta_to_nut(min(float(th), float(np.polyval(np.asarray(NG.THETA_POLY)[::-1], NG.NUT_TRAVEL_M)))))     # the polynomial's own value at full nut travel caps the angle
    return _NUT_CACHE[k]


def jaw_gap_open(z=None):
    """open pad-to-pad gap [m] of the NYU jaws at depth z along the approach axis (default the TCP).  MODEL: gripper.jaw_gap_m."""
    return float(G.jaw_gap_m(0.0, z))


def jaw_gap_closed(z=None):
    """fully closed pad-to-pad gap [m] at depth z (default the TCP).  MODEL: gripper.jaw_gap_m at nyu_gripper.THETA_MAX_RAD."""
    return float(G.jaw_gap_m(NG.THETA_MAX_RAD, z))


def _icosphere_pts(r):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(x, float) / np.linalg.norm(x) for x in v]
    for _ in range(2):
        cache, F = {}, []

        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                V.append((V[i] + V[j]) / np.linalg.norm(V[i] + V[j]))
                cache[k] = len(V) - 1
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            F += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = F
    return np.array(V) * r * _POLY_R_FACTOR


def hull_pts(m, g):
    """collision hull vertices of geom g in its own frame and its radius about the geom origin."""
    t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        P = _icosphere_pts(float(m.geom_size[g][0]))
        return P, float(np.linalg.norm(P, axis=1).max())
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        r, hz = float(m.geom_size[g][0]), float(m.geom_size[g][1])
        S = _icosphere_pts(r)
        P = np.vstack([S + [0, 0, hz], S - [0, 0, hz]])
        return P, float(np.linalg.norm(P, axis=1).max())
    try:
        return CL._hull_pts(m, g)
    except NotImplementedError as e:
        raise NotImplementedError(f"pick clearance: geom {m.geom(g).name or g} type {t} is not supported (box, mesh, cylinder, sphere, capsule)") from e


def box_corners(center, half, yaw):
    """world corners (8, 3) of the box centre / half extents / yaw about z."""
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    K = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * np.asarray(half, float)
    return K @ R.T + np.asarray(center, float)


def pts_dist(Wa, Wb, dmax=DMAX_M, depth=True):
    """distance between the convex hulls of two world point sets (negative = penetration depth); capped at dmax.  depth=False: a touching / penetrating pair returns 0.0
    without the (slow) Minkowski-hull depth."""
    dist = CL._gjk(Wa, Wb)
    if dist > 2e-5:
        return min(dist, dmax)
    if not depth:
        return 0.0
    from scipy.spatial import ConvexHull
    try:
        D = (Wa[:, None, :] - Wb[None, :, :]).reshape(-1, 3)
        H = ConvexHull(D)
        return -float(np.min(-H.equations[:, 3]))
    except Exception:
        return 0.0


def _side_of_body(name):
    return "left" if name.startswith("left_arm") else "right" if name.startswith("right_arm") else None


class _SA:
    """the same-arm rule of one phase: margin / shift / info per pair (rho form), exact tables, branch-and-bound entries."""
    def __init__(self):
        self.margin, self.shift, self.info, self.exact, self.bnb = {}, {}, {}, {}, {}


class PickClearance:
    def __init__(self, m, data, arms, target_name="", target_box=None, target_match_tol_m=0.01, dmax=DMAX_M, support_tol_m=0.005, clearance_min_m=CLEARANCE_MIN,
                 same_arm_rule="track_margin", track_card=None):
        if same_arm_rule not in SAME_ARM_RULES:
            raise ValueError(f"same_arm_rule {same_arm_rule!r}: expected one of {SAME_ARM_RULES}")
        self.m, self.arms, self.dmax = m, tuple(arms), float(dmax)
        self.cmin, self.same_arm_rule = float(clearance_min_m), same_arm_rule
        self.d = mujoco.MjData(m)                       # private copy; `data` is never written
        self.d.qpos[:] = data.qpos
        for sd in self.arms:                            # MODEL: the hand is planned with the jaws fully open (nut 0); the snapshot's own jaw state is not used
            for jn in ("gripper_nut", "gripper_joint1", "gripper_joint2"):
                self.d.qpos[m.joint(f"{sd}_arm_{jn}").qposadr[0]] = 0.0
        if m.nmocap:
            self.d.mocap_pos[:] = data.mocap_pos
            self.d.mocap_quat[:] = data.mocap_quat
        mujoco.mj_kinematics(m, self.d)
        self.qadr = {s: np.array([m.joint(f"{s}_arm_joint{i}").qposadr[0] for i in range(1, 8)]) for s in ("left", "right")}
        self.q0 = {s: self.d.qpos[a].copy() for s, a in self.qadr.items()}      # snapshot arm configurations: an arm not named in measure() / set_q() is back here
        self.target_box = target_box                    # (center, half, yaw) or None
        self.Pt = None if target_box is None else box_corners(*target_box)
        bn = lambda g: m.body(m.geom_bodyid[g]).name or ""
        coll = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
        self.floors = [(g, float(self.d.geom_xpos[g][2])) for g in range(m.ngeom)
                       if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
        self.side = {g: _side_of_body(bn(g)) for g in coll}
        self.moving = [g for g in coll if self.side[g] in self.arms]
        self.is_finger = {g: "finger" in bn(g) for g in self.moving}
        self.target_geoms = self._find_target_geoms(coll, target_name, target_match_tol_m)
        self.static = [g for g in coll if g not in set(self.moving) and g not in self.target_geoms]
        excl = {(int(s) >> 16, int(s) & 0xFFFF) for s in m.exclude_signature}
        self._skip = lambda b1, b2: (min(b1, b2), max(b1, b2)) in excl or m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1 or b1 == b2
        self.hp = {g: hull_pts(m, g) for g in self.moving + self.static}
        self.fingers = [g for g in self.moving if self.is_finger[g]]
        self.jaw_theta = 0.0                            # jaw hinge angle [rad] applied by set_q to every planned arm (0 = open)
        self.jaw_adr = {s_: ([int(m.joint(f"{s_}_arm_gripper_joint{k}").qposadr[0]) for k in (1, 2)], int(m.joint(f"{s_}_arm_gripper_nut").qposadr[0])) for s_ in ("left", "right")}
        self.same_pairs = self._same_arm_pairs()
        self._init_motion_bounds()
        self._init_same_arm_margins(track_card)
        self.Ws = {g: self._world(g) for g in self.static}
        self.cs = np.array([self.d.geom_xpos[g] for g in self.static]).reshape(-1, 3)
        self.rs = np.array([self.hp[g][1] for g in self.static])
        self.supports = set()
        if self.Pt is not None:
            for g in self.static:
                if self.side[g] is None and pts_dist(self.Pt, self.Ws[g], dmax=1.0) < support_tol_m:
                    self.supports.add(g)

    # ------------------------------------------------------------------ same-arm pairs
    def _same_arm_pairs(self):
        """geom pairs of one arm to check against each other: different bodies, not parent-child, not the two jaws of the hand (they meet when the hand is closed by design),
        not a STRUCTURAL_SAME_ARM body pair.  MuJoCo's own contact filter drops all of these, so nothing else checks them."""
        m = self.m
        out = []
        for s_ in self.arms:
            G = [g for g in self.moving if self.side[g] == s_]
            for i, g in enumerate(G):
                for h in G[i + 1:]:
                    b1, b2 = int(m.geom_bodyid[g]), int(m.geom_bodyid[h])
                    if b1 == b2 or m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1:
                        continue
                    if self.is_finger[g] and self.is_finger[h]:
                        continue
                    n1, n2 = m.body(b1).name.split("arm_", 1)[1], m.body(b2).name.split("arm_", 1)[1]
                    if (n1, n2) in STRUCTURAL_SAME_ARM or (n2, n1) in STRUCTURAL_SAME_ARM:
                        continue
                    out.append((g, h))
        return out

    # ------------------------------------------------------------------ motion bounds (MODEL, config independent)
    def _init_motion_bounds(self):
        """rho[side] = (geoms, matrix (n_geom x 7)): rho[g, j] bounds the distance of every hull vertex of geom g from the axis of arm joint j for ANY configuration
        (0 when joint j does not move g).  MODEL: triangle inequality along the kinematic chain of the compiled model: |jnt_pos of joint j| + sum of the body offsets |body_pos|
        from joint j's body down to g's body + the largest vertex distance from g's body origin.  A configuration change dq moves every vertex of g by <= sum_j |dq_j| rho[g, j]
        (a rotation by dq about an axis moves a point by <= |dq| x its distance from the axis)."""
        m = self.m
        self.rho, self.rho_tcp = {}, {}

        def chain_len(b, jb):
            """|jnt_pos| excluded; sum of |body_pos| from body b up to (not including) body jb; None when jb is not an ancestor-or-self of b."""
            tot, c = 0.0, b
            while c != jb:
                if c == 0:
                    return None
                tot += float(np.linalg.norm(m.body_pos[c]))
                c = int(m.body_parentid[c])
            return tot
        for s_ in self.arms:
            jn = [m.joint(f"{s_}_arm_joint{i}") for i in range(1, 8)]
            jb = [int(j.bodyid[0]) for j in jn]
            jp = [float(np.linalg.norm(m.jnt_pos[j.id])) for j in jn]
            G = [g for g in self.moving if self.side[g] == s_]
            R = np.zeros((len(G), 7))
            for gi, g in enumerate(G):
                P, _ = self.hp[g]
                Rg = np.zeros(9)
                mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
                vd = float(np.linalg.norm(P @ Rg.reshape(3, 3).T + m.geom_pos[g], axis=1).max())
                for j in range(7):
                    L = chain_len(int(m.geom_bodyid[g]), jb[j])
                    if L is not None:
                        R[gi, j] = jp[j] + L + vd
            self.rho[s_] = (G, R)
            site = m.site(f"{s_}_arm_ee_grasp")
            tb = int(site.bodyid[0])
            self.rho_tcp[s_] = np.array([(jp[j] + chain_len(tb, jb[j]) + float(np.linalg.norm(site.pos))) if chain_len(tb, jb[j]) is not None else 0.0 for j in range(7)])

    def _init_same_arm_margins(self, track_card=None):
        """per same-arm geom pair (g, h): margin [m] = sum over the joints j that move exactly one of the two bodies of e_j x rho[., j] (MEASURED e_j from the track card x MODEL rho of
        _init_motion_bounds: a rotation error e_j about axis j moves a vertex of the moving body by <= e_j x its distance from the axis; the errors of the joints add).  Joints that move
        both bodies (ancestors of both) change neither's pose relative to the other.  The pair's required hull distance is this margin, NOT clearance_min_m; the pairs that contain a
        jaw body (not a measured joint) and every pair when the rule is "clearance_min" or the card is unusable keep clearance_min_m (fail closed).
        self.same_margin[(g, h)] = margin, self.same_shift[(g, h)] = clearance_min_m - margin (added to a measured distance: the equivalent clearance), self.same_rec = the record."""
        sides = sorted(self.arms)
        cards = {}
        for s_ in sides:                                                       # the card of the arm that is planned (an explicit card applies to every arm)
            cards[s_] = track_card if track_card is not None else (load_track_card(arm=s_) if self.same_arm_rule == "track_margin" else None)
        E, USED, WHY = {}, {}, {}
        for s_ in sides:
            card = cards[s_]
            E[s_] = None if card is None else card.get("e_j")
            if self.same_arm_rule == "clearance_min":
                USED[s_], WHY[s_] = "clearance_min", "same_arm_rule = clearance_min (the 5 mm rule for same-arm pairs, as before 2026-12-09)"
            elif E[s_] is None:
                USED[s_], WHY[s_] = "clearance_min", f"FALLBACK to clearance_min (fail closed): {card['reason'] if card else 'no card'}"
            else:
                USED[s_], WHY[s_] = "track_margin", ""
        card, e, used, why = cards[sides[0]], E[sides[0]], USED[sides[0]], WHY[sides[0]]      # the record's top level = the first planned arm; per_arm has every arm
        gi = {}
        for s_ in self.arms:
            G, R = self.rho[s_]
            for k, g in enumerate(G):
                gi[g] = R[k]
        self.bnb_stats = dict(queries=0, evals=0, hit_cap=0, max_evals=0, time_s=0.0)
        self._bd = mujoco.MjData(self.m)
        self._eff = {}
        self._sa = {}
        for ph in PHASES:                                                      # one rule set per phase: the margin of a leg is built from the e_j of ITS phase
            EP = {s_: (None if E[s_] is None else np.asarray(cards[s_]["e_phase"][ph] if ph != "all" else E[s_], float)) for s_ in sides}
            sa = _SA()
            for g, h in self.same_pairs:
                mg = self.cmin
                sd = self.side[g]
                if USED[sd] == "track_margin" and not (self.is_finger[g] or self.is_finger[h]):
                    e = EP[sd]
                    rg, rh = gi[g], gi[h]
                    excl = (rg > 0) != (rh > 0)
                    mg = float(np.sum(np.asarray(e)[excl] * (rg + rh)[excl]))
                    J = [int(j) for j in np.nonzero(excl)[0]]
                    if 1 <= len(J) <= 2 and float(np.max(np.asarray(e)[J])) <= TABLE_EXT_RAD:      # exact form: the distance table over the joints between the two bodies
                        sa.exact[(g, h)] = self._exact_entry(g, h, J, np.asarray(e)[J], (rg + rh)[J])
                    elif len(J) >= 1 and mg > 0.0:                      # exact form by interval branch-and-bound at query time
                        sa.bnb[(g, h)] = dict(J=J, e=np.asarray(e, float)[J], rho=np.asarray(rg + rh, float)[J])
                sa.margin[(g, h)] = mg
                sa.shift[(g, h)] = self.cmin - mg
                sa.info[frozenset((self.name(g), self.name(h)))] = (g, h, mg)
            self._sa[ph] = sa
        self.phase = "all"
        vals = list(self.same_margin.values())
        gmax = max(self.same_margin, key=self.same_margin.get) if vals else None
        bn = lambda g: self.m.body(self.m.geom_bodyid[g]).name.split("arm_", 1)[-1]
        rho_pairs = sorted({(bn(g), bn(h)): round(1e3 * mg, 2) for (g, h), mg in self.same_margin.items()
                            if (g, h) not in self.exact and (g, h) not in self.bnb and USED[self.side[g]] == "track_margin" and not (self.is_finger[g] or self.is_finger[h]) and mg > 0.0}.items())
        e, used, why, card = E[sides[0]], USED[sides[0]], WHY[sides[0]], cards[sides[0]]      # (the loop above reuses e)
        self.same_rec = dict(rule=used, rule_requested=self.same_arm_rule, why=why, card=None if card is None else card["path"],
                             card_n_episodes=None if card is None else card["n"], card_commit=None if card is None else card["commit"],
                             e_j_max_rad=None if e is None or used != "track_margin" else [float(x) for x in e], clearance_min_m=self.cmin,
                             cross_arm=None if card is None else bool(card.get("cross_arm")), per_arm={s_: dict(rule=USED[s_], why=WHY[s_], card=None if cards[s_] is None else cards[s_]["path"], cross_arm=None if cards[s_] is None else bool(cards[s_].get("cross_arm")),
                                                                   n_episodes=None if cards[s_] is None else cards[s_]["n"], e_j_max_rad=None if E[s_] is None or USED[s_] != "track_margin" else [float(x) for x in E[s_]]) for s_ in sides},
                             phases={ph: {s_: dict(e_j_max_rad=None if E[s_] is None or USED[s_] != "track_margin" else [float(x) for x in cards[s_]["e_phase"][ph]],
                                                   source=None if cards[s_] is None else (cards[s_].get("phase_src") or {}).get(ph)) for s_ in sides} for ph in PHASES},
                             phase_of_leg=dict(transit="TRANSIT", approach="max(APPROACH, CLOSE): pre-grasp, grasp, approach leg", lift="LIFT: lift leg", lift_pose="max(LIFT, HOLD): lift pose"),
                             jaw_pairs_keep_clearance_min=True, n_pairs=len(vals), margin_max_m=max(vals) if vals else None,
                             margin_max_pair=None if gmax is None else (self.name(gmax[0]), self.name(gmax[1])), margin_min_m=min(vals) if vals else None,
                             bnb_pairs=len(self.bnb), bnb_tol_m=BNB_TOL_M, bnb_rel_tol=BNB_REL, bnb_settle_m=BNB_SETTLE_M, bnb_max_evals=BNB_MAX_EVALS, bnb_budget_evals=BNB_BUDGET_EVALS, exact_pairs=len(self.exact), exact_gap_max_m=max((x["gap"] for x in self.exact.values()), default=None),
                             grid=dict(gap_target_m=GRID_GAP_M, step_max_rad=GRID_STEP_MAX_RAD, step_min_rad=GRID_STEP_MIN_RAD, tag="MODEL"),
                             rho_margin_pairs_mm=rho_pairs,
                             guarantee="proof under the MODEL hull geometry, at every checked configuration, IF: (1) the joints stay inside the MJCF range (+ TABLE_EXT_RAD for the tables; MuJoCo "
                                       "limits are soft; a box that leaves a table is refused); (2) the tracking error of joint j stays inside e_j = the MEASURED max over n simulated episodes of that "
                                       "arm's card (a maximum, not a bound; cross_arm = the left card stands in for the right arm, an assumption); (3) the pair has a measured joint between its bodies. "
                                       "A pair with <= 2 joints between its bodies is admitted iff the hull distance minimised over [q_j - e_j, q_j + e_j] (table) minus the grid gap (sum_j rho_j "
                                       "step_j / 2) is > 0; a pair with more joints is admitted when its rho slack (distance - sum_j e_j rho_j) is > 0, else when interval branch-and-bound on the "
                                       "Lipschitz bound (cell lower bound = D(centre) - sum_j rho_j w_j) proves the same minimum > 0 (bnb_tol_m, bnb_max_evals; past the cap the sound lower bound is "
                                       "used).  NOT covered: the STRUCTURAL same-arm pairs (link5|link7, flange|link5, flange|link6: the model keeps them closer than the clearance at every "
                                       "sampled configuration, see STRUCTURAL_SAME_ARM) are exempt; a pair with a jaw body keeps CLEARANCE_MIN (5 mm); rigid pairs (no joint between them) "
                                       "need distance 0.  Legs are certified by the sound sweep (motion bound) in the planner; the transit leg by samples (see its record).")

    # the rule of the current phase (set_phase); "all" = every phase's maximum, the default
    same_margin = property(lambda self: self._sa[self.phase].margin)
    same_shift = property(lambda self: self._sa[self.phase].shift)
    same_info = property(lambda self: self._sa[self.phase].info)
    exact = property(lambda self: self._sa[self.phase].exact)
    bnb = property(lambda self: self._sa[self.phase].bnb)

    def set_phase(self, phase):
        """the leg / pose class the following measure() calls belong to ("all", "transit", "approach", "lift", "lift_pose"): same-arm pairs use the e_j of that phase."""
        if phase not in self._sa:
            raise ValueError(f"phase {phase!r}: expected one of {PHASES}")
        self.phase = phase

    def _exact_entry(self, g, h, J, eJ, rhoJ):
        """the distance table of the pair (g, h) over the joints J between them (loaded from the cache dir, else built and saved) and its grid gap
        gap = sum_j rho_j step_j / 2 (+ 1e-6 for the float32 table): any point of the joint box is within step_j / 2 of a node in every joint, and a rotation by dq about joint j moves a hull
        vertex of the moving body by <= rho_j |dq| (MODEL rho of _init_motion_bounds), so the distance there differs from the node's by <= gap."""
        side = self.side[g]
        n = len(J)
        steps = [float(np.clip(2.0 * (GRID_GAP_M / n) / max(float(r), 1e-9), GRID_STEP_MIN_RAD, GRID_STEP_MAX_RAD)) for r in rhoJ]
        Pg, Ph = self.hp[g][0], self.hp[h][0]
        key = _pair_key(Pg, Ph, self.m, side, g, h, J, steps)
        if key not in _TABLES:
            f = os.path.join(_table_dir(), key + ".npz")
            tab = None
            if os.path.exists(f):
                try:
                    z = np.load(f)
                    tab, lo = z["tab"], [float(x) for x in z["lo"]]
                except Exception:
                    tab = None
            if tab is None:
                tab, lo = _build_table(self.m, side, g, h, J, steps, Pg, Ph)
                tmp = f + f".tmp{os.getpid()}.npz"
                np.savez(tmp, tab=tab, lo=np.asarray(lo))
                os.replace(tmp, f)
            _TABLES[key] = (tab, lo)
        tab, lo = _TABLES[key]
        gap = float(sum(float(r) * st / 2.0 for r, st in zip(rhoJ, steps))) + 1e-6
        return dict(J=J, e=np.asarray(eJ, float), lo=lo, delta=steps, tab=tab, gap=gap, key=key)

    @staticmethod
    def _box_min(ex, q):
        """least table value over the grid nodes of the error box [q_j - e_j, q_j + e_j] of the joints between the two bodies (nodes just outside the box included); -1.0 (refuse) when the
        box leaves the table."""
        sl = []
        for k, j in enumerate(ex["J"]):
            n = ex["tab"].shape[k]
            c = (float(q[j]) - ex["lo"][k]) / ex["delta"][k]
            r = ex["e"][k] / ex["delta"][k]
            i0, i1 = int(np.floor(c - r)), int(np.ceil(c + r))
            if i0 < 0 or i1 > n - 1:                       # the error box leaves the table (joint limit + TABLE_EXT_RAD): not decided -> refuse
                return -1.0
            sl.append(slice(i0, i1 + 1))
        return float(ex["tab"][tuple(sl)].min())

    def _bnb_slack(self, g, h, q, stop_above=np.inf):
        """lower bound [m] of the hull distance of the same-arm pair (g, h) minimised over the error box [q_j - e_j, q_j + e_j] of the joints between the bodies (interval branch-and-bound
        on the Lipschitz bound: a cell of half widths w has D >= D(centre) - sum_j rho_j w_j; the min is within BNB_TOL_M of the returned value unless the BNB_MAX_EVALS cap is hit, and the
        value is a sound lower bound either way).  A cell centre with D <= 0 is a refuting point: that D is returned.  Stops early when the bound exceeds `stop_above` (the pair cannot
        bind).  -> (bound, D at the box centre).  A touching pair counts as 0.0 (no penetration depth), as in the search."""
        import heapq
        import time
        t0 = time.perf_counter()
        b = self.bnb[(g, h)]
        J, e, rho = b["J"], b["e"], b["rho"]
        d = self._bd
        side = self.side[g]
        d.qpos[:] = self.d.qpos
        adr = self.qadr[side]
        d.qpos[adr] = np.asarray(q, float)
        Pg, Ph = self.hp[g][0], self.hp[h][0]
        n_ev = [0]
        qa = [int(adr[j]) for j in J]

        def f(c):
            for k, a in enumerate(qa):
                d.qpos[a] = c[k]
            mujoco.mj_kinematics(self.m, d)
            n_ev[0] += 1
            Wg = Pg @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            Wh = Ph @ d.geom_xmat[h].reshape(3, 3).T + d.geom_xpos[h]
            v = CL._gjk(Wg, Wh)
            return min(v, 1.0) if v > 2e-5 else 0.0

        c0 = np.asarray(q, float)[J]
        w0 = np.asarray(e, float)
        dc = f(c0)
        U = dc
        if self.bnb_stats["evals"] >= BNB_BUDGET_EVALS:                  # budget spent: the root bound only
            self.bnb_stats["budget_out"] = self.bnb_stats.get("budget_out", 0) + 1
            return float(dc - float(rho @ w0)) if dc > 0.0 else float(dc), float(dc)
        heap = [(dc - float(rho @ w0), 0, c0, w0)]
        cnt = 1
        while True:
            lb, _, c, w = heap[0]
            if U <= 0.0 or lb >= U - max(BNB_TOL_M, BNB_REL * U) or lb > stop_above or n_ev[0] >= BNB_MAX_EVALS:
                break
            heapq.heappop(heap)
            k = int(np.argmax(rho * w))
            w2 = w.copy()
            w2[k] = w[k] / 2.0
            for sgn in (-1.0, 1.0):
                c2 = c.copy()
                c2[k] = c[k] + sgn * w2[k]
                v = f(c2)
                U = min(U, v)
                heapq.heappush(heap, (v - float(rho @ w2), cnt, c2, w2.copy()))
                cnt += 1
        out = float(U) if U <= 0.0 else float(min(heap[0][0], U))
        st = self.bnb_stats
        st["queries"] += 1
        st["evals"] += n_ev[0]
        st["max_evals"] = max(st["max_evals"], n_ev[0])
        st["hit_cap"] += int(n_ev[0] >= BNB_MAX_EVALS)
        st["time_s"] += time.perf_counter() - t0
        return out, float(dc)

    def _note_eff(self, g, h, v, margin):
        """remember the effective margin (hull distance at the sampled configuration - slack) behind the equivalent clearance v of an exact pair, for pair_margin()."""
        e_ = self._eff.setdefault(frozenset((self.name(g), self.name(h))), {})
        e_[round(float(v), 9)] = float(margin)
        if len(e_) > 64:
            e_.pop(next(iter(e_)))

    def pair_margin(self, a, b, v=None, phase=None):
        """required hull distance [m] of the same-arm pair of geoms named a, b (as in measure()'s pair), in `phase` (default: the current one), or None when it is not a same-arm pair.  An
        exact (table / branch-and-bound) pair has no fixed margin: with the equivalent clearance `v` that measure() returned for it, the margin is (hull distance at the sampled
        configuration) - (v - clearance_min_m); without `v` the last one."""
        sa = self._sa[phase or self.phase]
        key = frozenset((a, b))
        r = sa.info.get(key)
        if r is None:
            return None
        if (r[0], r[1]) in sa.exact or (r[1], r[0]) in sa.exact or (r[0], r[1]) in sa.bnb or (r[1], r[0]) in sa.bnb:
            d = self._eff.get(key)
            if d:
                if v is not None:
                    if round(float(v), 9) in d:
                        return float(d[round(float(v), 9)])
                else:
                    return float(list(d.values())[-1])
        return float(r[2])

    def same_arm_report(self, configs):
        """binding same-arm pair over the sampled configurations `configs` = [(qs, jaw_theta), ...]: the pair with the least (hull distance - margin).  -> dict(pair, bodies, distance_m,
        margin_m, slack_m, n_configs) | None (no same-arm pair).  Depth is not computed (a touching pair counts as distance 0)."""
        keep, keep_phase = self.jaw_theta, self.phase
        best = None
        for cfg_ in configs:
            qs, th = cfg_[0], cfg_[1]
            self.set_phase(cfg_[2] if len(cfg_) > 2 else keep_phase)
            self.set_jaw(th)
            self.set_q(qs)
            for g, h in self.same_pairs:
                if self.side[g] not in qs:
                    continue
                mg = self.same_margin[(g, h)]
                ex = self.exact.get((g, h))
                if ex is not None:
                    slack = min(self._box_min(ex, qs[self.side[g]]), self.dmax) - ex["gap"]
                    if best is None or slack < best["slack_m"]:
                        dd = pts_dist(self._world(g), self._world(h), 1.0, False)
                        best = dict(pair=(self.name(g), self.name(h)), bodies=(self.m.body(self.m.geom_bodyid[g]).name, self.m.body(self.m.geom_bodyid[h]).name),
                                    distance_m=float(dd), margin_m=float(dd - slack), slack_m=float(slack), exact=True, grid_gap_m=float(ex["gap"]), phase=self.phase)
                    continue
                lb = float(np.linalg.norm(self.d.geom_xpos[g] - self.d.geom_xpos[h]) - self.hp[g][1] - self.hp[h][1])
                if best is not None and lb - mg >= best["slack_m"]:
                    continue
                dd = pts_dist(self._world(g), self._world(h), self.dmax + max(mg, 0.0), False)
                if best is None or dd - mg < best["slack_m"]:
                    sl, ex_ = dd - mg, False
                    if (g, h) in self.bnb and dd > 2e-5 and sl < 0.0:           # exact form where the rho slack is < 0: branch-and-bound minimum over the error box
                        sl, _ = self._bnb_slack(g, h, qs[self.side[g]], stop_above=BNB_SETTLE_M if best is None else min(BNB_SETTLE_M, best["slack_m"]))
                        ex_ = True
                    if best is None or sl < best["slack_m"]:
                        best = dict(pair=(self.name(g), self.name(h)), bodies=(self.m.body(self.m.geom_bodyid[g]).name, self.m.body(self.m.geom_bodyid[h]).name),
                                    distance_m=float(dd), margin_m=float(dd - sl) if ex_ else float(mg), slack_m=float(sl), phase=self.phase, **(dict(exact=True, bnb_tol_m=BNB_TOL_M) if ex_ else {}))
        self.set_jaw(keep)
        self.set_phase(keep_phase)
        if best is not None:
            best["n_configs"] = len(configs)
        return best

    def motion_bound(self, qa, qb, tcp_arm=None):
        """upper bound [m] on how far any checked hull vertex can move between the joint vectors qa and qb (dicts side -> (7,)) along the joint-space straight line, summed over the
        planned arms (two arms: the bound on their RELATIVE motion is the sum of both); tcp_arm: a TCP that carries the target box adds that arm's TCP bound once more."""
        tot = 0.0
        for s_ in self.arms:
            if s_ not in qa:
                continue
            dq = np.abs(np.asarray(qb[s_], float) - np.asarray(qa[s_], float))
            tot += float((self.rho[s_][1] @ dq).max())
        if tcp_arm is not None and tcp_arm in qa:
            tot += float(self.rho_tcp[tcp_arm] @ np.abs(np.asarray(qb[tcp_arm], float) - np.asarray(qa[tcp_arm], float)))
        return tot

    def finger_sweep_radius(self):
        """largest distance [m] of any finger hull vertex from its hinge axis (exact: the hinge is fixed in the finger body); a jaw rotation dtheta moves a vertex <= radius x dtheta."""
        m, r = self.m, 0.0
        for g in self.fingers:
            b = int(m.geom_bodyid[g])
            j = [jj for jj in range(m.njnt) if m.jnt_bodyid[jj] == b][0]
            ax, jp = m.jnt_axis[j], m.jnt_pos[j]
            P, _ = self.hp[g]
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
            Q = P @ Rg.reshape(3, 3).T + m.geom_pos[g] - jp
            r = max(r, float(np.linalg.norm(Q - np.outer(Q @ ax, ax), axis=1).max()))
        return r

    def set_jaw(self, theta):
        """hinge angle [rad] of both jaws of every planned arm from now on (0 = open, nyu_gripper.THETA_MAX_RAD = closed); the nut follows (nyu_gripper.THETA_POLY)."""
        self.jaw_theta = float(theta)

    def _apply_jaw(self, qpos):
        th = self.jaw_theta
        u = 0.0 if th <= 0.0 else _theta_to_nut(th)
        for s_ in self.arms:
            (a1, a2), an = self.jaw_adr[s_]
            qpos[a1] = qpos[a2] = th
            qpos[an] = u

    # ------------------------------------------------------------------
    def name(self, g):
        return self.m.geom(g).name or f"g{g}:{self.m.body(self.m.geom_bodyid[g]).name}"

    def _world(self, g):
        P, _ = self.hp[g]
        return P @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]

    def _find_target_geoms(self, coll, name, tol):
        m = self.m
        out = set()
        if name:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                for g in coll:
                    b = int(m.geom_bodyid[g])
                    while b != 0 and b != bid:
                        b = int(m.body_parentid[b])
                    if b == bid and self.side[g] is None:
                        out.add(g)
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid >= 0 and gid in coll and self.side[gid] is None:
                out.add(gid)
        if not out and self.target_box is not None:                 # geometric match: a non-robot geom wholly inside the target box inflated by tol
            c, h, yaw = self.target_box
            cs, sn = np.cos(yaw), np.sin(yaw)
            R = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
            for g in coll:
                if self.side[g] is not None:
                    continue
                P, _ = hull_pts(m, g)
                W = P @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
                L = (W - c) @ R
                if np.all(np.abs(L) <= np.asarray(h) + tol):
                    out.add(g)
        return out

    def hand_extents(self, side, theta=0.0):
        """(palm_front_rel, tip_rel) [m] along the ee_grasp site's z axis, relative to the site: the front of the palm (largest z of the gripper_base geoms) and the
        fingertips (largest z of the finger geoms) at jaw angle theta (0 = open).  MODEL: read from the compiled collision hulls, not hand-typed."""
        m = self.m
        keep = self.jaw_theta
        self.set_jaw(theta)
        self.set_q({})
        self.jaw_theta = keep
        site = m.site(f"{side}_arm_ee_grasp").id
        p, zt = self.d.site_xpos[site].copy(), self.d.site_xmat[site].reshape(3, 3)[:, 2].copy()
        palm, tip = -np.inf, -np.inf
        for g in self.moving:
            if self.side[g] != side:
                continue
            bn = m.body(m.geom_bodyid[g]).name
            zs = (self._world(g) - p) @ zt
            if bn.endswith("gripper_base"):
                palm = max(palm, float(zs.max()))
            elif "finger" in bn:
                tip = max(tip, float(zs.max()))
        self.set_q({})
        return palm, tip

    def jaw_center_y(self, side, z_rel=0.0):
        """lateral offset [m] of the midpoint between the two jaw pads from the ee_grasp site, along the site's y axis (the closing axis), at depth z_rel along the approach axis,
        jaws open.  MODEL: the inner (pad) surface of each jaw is the extreme y of the convex hull of its collision pieces at that depth (LP over the hull vertices); read from the
        compiled hulls.  A site on the mid-plane gives 0; the compiled NYU jaws sit +1.1 mm off."""
        from scipy.optimize import linprog
        m = self.m
        keep = self.jaw_theta
        self.jaw_theta = 0.0
        self.set_q({})
        self.jaw_theta = keep
        site = m.site(f"{side}_arm_ee_grasp").id
        p, R = self.d.site_xpos[site].copy(), self.d.site_xmat[site].reshape(3, 3).copy()
        ys = {1: [], 2: []}
        for g in self.fingers:
            if self.side[g] != side:
                continue
            k = 1 if m.body(m.geom_bodyid[g]).name.endswith("finger1") else 2
            ys[k].append((self._world(g) - p) @ R)

        def slice_y(L, sign):
            n = len(L)
            r = linprog(sign * L[:, 1], A_eq=np.vstack([np.ones(n), L[:, 2]]), b_eq=[1.0, z_rel], bounds=[(0, None)] * n)
            return r.fun * sign if r.success else None
        a = [v for v in (slice_y(L, +1) for L in ys[1]) if v is not None]     # finger1 sits at +y: its inner surface = the smallest y
        b = [v for v in (slice_y(L, -1) for L in ys[2]) if v is not None]     # finger2 sits at -y: its inner surface = the largest y
        self.set_q({})
        return float(0.5 * (min(a) + max(b)))

    def tcp(self, qs, side):
        """world position (3,) of the ee_grasp site of `side` at joint vectors qs."""
        self.set_q(qs)
        return self.d.site_xpos[self.m.site(f"{side}_arm_ee_grasp").id].copy()

    def finger_target_min(self, qs, target_shift=None, depth=True, per_finger=False, side=None):
        """min SIGNED distance [m] of the gripper jaws vs the analytic target box (negative = penetration depth; depth=True computes it, depth=False returns 0.0 for a touching or
        penetrating pair); DMAX when there is no target.  per_finger=True -> {finger1: d, finger2: d} (min over the planned arms and the finger's collision pieces).
        side: only the jaws of that arm.  Only the jaws of the arms in `qs` (the driven arms) count."""
        if self.Pt is None:
            return {"finger1": self.dmax, "finger2": self.dmax} if per_finger else self.dmax
        self.set_q(qs)
        Pt = self.Pt + (0.0 if target_shift is None else np.asarray(target_shift, float))
        if per_finger:
            out = {"finger1": self.dmax, "finger2": self.dmax}
            for g in [g for g in self.fingers if self.side[g] in qs and (side is None or self.side[g] == side)]:
                k = "finger1" if self.m.body(self.m.geom_bodyid[g]).name.endswith("finger1") else "finger2"
                out[k] = min(out[k], float(pts_dist(self._world(g), Pt, self.dmax, depth)))
            return out
        return float(min([pts_dist(self._world(g), Pt, self.dmax, depth) for g in self.fingers if self.side[g] in qs and (side is None or self.side[g] == side)] or [self.dmax]))

    def set_q(self, qs):
        for s in self.arms:
            self.d.qpos[self.qadr[s]] = qs[s] if s in qs else self.q0[s]
        self._apply_jaw(self.d.qpos)
        mujoco.mj_kinematics(self.m, self.d)

    # ------------------------------------------------------------------
    def measure(self, qs, target="all", target_shift=None, target_vs_static=False, depth=True, fingers_only=False):
        """min signed distance [m] and its geom-name pair at joint vectors qs = {side: q (7,)} (arms not listed stay at their snapshot pose).  depth=False: a touching or
        penetrating pair counts as 0.0 (no penetration depth computed): exact for every positive distance, fast for the pass / fail searches.
        target="none": no moving-vs-target row.  fingers_only=True: only the gripper jaws are the moving geoms (the jaw-closing sweep: the rest of the arm stands still)."""
        self.set_q(qs)
        dmax = self.dmax
        best, pair = dmax, None
        shift = np.zeros(3) if target_shift is None else np.asarray(target_shift, float)
        Pt = None if (self.Pt is None or target == "none") else self.Pt + shift
        mov = self.fingers if fingers_only else self.moving
        Wm = {g: self._world(g) for g in mov}
        for g in mov:                                                          # floor planes
            for gf, zf in self.floors:
                v = float(Wm[g][:, 2].min()) - zf
                if v < best:
                    best, pair = v, (self.name(g), self.name(gf))
        cm = np.array([self.d.geom_xpos[g] for g in mov])
        rm = np.array([self.hp[g][1] for g in mov])
        # moving vs static
        if len(self.static):
            D = np.linalg.norm(cm[:, None, :] - self.cs[None, :, :], axis=2) - rm[:, None] - self.rs[None, :]
            for i, j in zip(*np.nonzero(D < best)):
                g, h = mov[i], self.static[j]
                if self._skip(int(self.m.geom_bodyid[g]), int(self.m.geom_bodyid[h])):
                    continue
                v = pts_dist(Wm[g], self.Ws[h], dmax, depth)
                if v < best:
                    best, pair = v, (self.name(g), self.name(h))
        # a moving geom vs another geom of its own arm (non-adjacent bodies)
        for g, h in self.same_pairs:
            if self.side[g] not in qs:                                         # an arm that is not being moved stands at its snapshot pose: its own pairs are not part of this plan
                continue
            if fingers_only and not (self.is_finger[g] or self.is_finger[h]):
                continue
            ex = self.exact.get((g, h))
            if ex is not None:                                                 # exact form: hull distance minimised over the measured error box, minus the grid gap
                slack = min(self._box_min(ex, qs[self.side[g]]), dmax) - ex["gap"]
                v = slack + self.cmin
                if v < best:
                    dn = pts_dist(self._world(g), self._world(h), 1.0, False)
                    e_ = self._eff.setdefault(frozenset((self.name(g), self.name(h))), {})
                    e_[round(float(v), 9)] = float(dn - slack)
                    if len(e_) > 64:
                        e_.pop(next(iter(e_)))
                    best, pair = v, (self.name(g), self.name(h))
                continue
            sh = self.same_shift[(g, h)]                                       # equivalent clearance = distance + (clearance_min - margin)
            if np.linalg.norm(self.d.geom_xpos[g] - self.d.geom_xpos[h]) - self.hp[g][1] - self.hp[h][1] + sh >= best:
                continue
            v = pts_dist(self._world(g), self._world(h), dmax + max(self.same_margin[(g, h)], 0.0), depth) + sh      # the cap rises with the margin: a far pair is never below `best`
            if v < min(best, self.cmin) and (g, h) in self.bnb and v - sh > 2e-5:   # the rho slack is a lower bound of the exact one: where it is < 0 (rho would refuse) decide with the exact one
                dc = v - sh
                slack, _ = self._bnb_slack(g, h, qs[self.side[g]], stop_above=min(BNB_SETTLE_M, best - self.cmin))
                v = slack + self.cmin
                if v < best:
                    self._note_eff(g, h, v, dc - slack)
            if v < best:
                best, pair = v, (self.name(g), self.name(h))
        # moving arm vs the other moving arm
        if len(self.arms) == 2:
            L = [g for g in mov if self.side[g] == "left"]
            R = [g for g in mov if self.side[g] == "right"]
            for g in L:
                for h in R:
                    if np.linalg.norm(self.d.geom_xpos[g] - self.d.geom_xpos[h]) - self.hp[g][1] - self.hp[h][1] >= best:
                        continue
                    if self._skip(int(self.m.geom_bodyid[g]), int(self.m.geom_bodyid[h])):
                        continue
                    v = pts_dist(Wm[g], Wm[h], dmax, depth)
                    if v < best:
                        best, pair = v, (self.name(g), self.name(h))
        # moving vs the analytic target box
        if Pt is not None:
            tc = Pt.mean(axis=0)
            tr = float(np.linalg.norm(Pt - tc, axis=1).max())
            for i, g in enumerate(mov):
                if target == "no_fingers" and self.is_finger[g] and self.side[g] in qs:        # only the jaws of a DRIVEN arm may touch the object; an idle hand is not exempt
                    continue
                if np.linalg.norm(cm[i] - tc) - rm[i] - tr >= best:
                    continue
                v = pts_dist(Wm[g], Pt, dmax, depth)
                if v < best:
                    best, pair = v, (self.name(g), "target")
            if target_vs_static:
                for j, h in enumerate(self.static):
                    if h in self.supports:
                        continue
                    if np.linalg.norm(self.cs[j] - tc) - self.rs[j] - tr >= best:
                        continue
                    v = pts_dist(Pt, self.Ws[h], dmax, depth)
                    if v < best:
                        best, pair = v, ("target", self.name(h))
        return float(best), pair
