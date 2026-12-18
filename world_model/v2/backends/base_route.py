"""backends/base_route.py -- plan checks of a base route (table-behind D1, 11-09).  PURE: no physics import; the MuJoCo side is a backend
(world_model/v2/backends/base_sweep.py, resolved by default_backend(); the stack core never imports adapters / nero).   SIMULATION ONLY.

A route = 1..MAX_SEGMENTS segments ("line", d metres along the robot's CURRENT +x) | ("turn", deg CCW) about the base rotation centre c (in place).
Internal only (USER 11-17, never from the proposer: the schema accepts line | turn objects only): ("shift", d metres along the robot's CURRENT +y = left, yaw held, holonomic swerve base),
produced by remaining_route / _finish_correction for the sideways end-pose error; speed / acceleration = the box's line limits (the MPC has no separate lateral limit).
Arms hold their joint references during it (ASSUMED A4); the carried object is welded to the claws, so it moves with the base.

  normalize_route(route)            [{"line": d}, ["turn", deg], ("line", d)] -> (("line", d), ("turn", deg), ...)       (raises ValueError)
  route_poses(p0, route)            sampled base poses along the route (1 cm per line step, 2 deg per turn step: ASSUMED A7)
  route_end(p0, route)              nominal end pose (x, y, yaw)
  route_horizon(route, box, gap)    upper bound of the driver's time (core/base_box.route_duration at gap + SEG_TIMEOUT_S, plus the pre-steer rest of a shift or a line, base_stop.PRE_STEER_KINDS)
  check(world, task, wp, geo, backend)        the checks of a planned geometry (a goal planner's route check):
        (a) swept clearance of base, arms, object, mugs vs the world (convex-hull distance) >= backend CLEARANCE_MIN + margin   -> PlanRefused naming segment + geom pair + distance
        (b) table-2 reach: the arm path after the base move is part of the planned geometry (SRS IK + DP in the base frame: the object keeps its base-frame
            offset across the base move; later moves are rotated into the base frame), so reach / joint margins there are the planner's own; reported
            here as info (post-base margin).  TODO: the end-error box corners (MEASURED base card not wired).
        (c) object underside above counter 2 during the advance >= CLEAR_M[kind]   (the planner's existing ASSUMED clearance)
Labels: A7 sweep sampling (ASSUMED), MAX_SEGMENTS 4 / MAX_LINE_M 1.0 / MAX_TURN_DEG 180 (ASSUMED outer ranges, design section 8 A3), GAP_S 0.5 (ASSUMED, smoke gap),
clearance 5 mm = robots/nero_arm/clearance.CLEARANCE_MIN (ASSUMED, read from the backend).  USER 2026-12-15 (STELA-style): base drives are planned at CLEARANCE_MIN only (BASE_DRIVE_RULE); the card path_dev is
still READ (missing / invalid / uncovered key -> refuse, reason missing_card) and recorded in info, but NOT added to the clearance; drift is handled at run time (controllers/base_mpc obstacle rows + monitors base_clearance_low).
"""
from __future__ import annotations

import contextlib
import importlib
import math

import numpy as np

MAX_SEGMENTS = None         # ASSUMED: no cap on the number of route segments (USER 11-24 "assume any number of segments are possible to solve it"); an int restores a cap
CARD_ROUTE_SEGMENTS = 4     # ASSUMED (design A3): the route family the base cards are MEASURED on (1..4 segments; runs/end_error_card.py draws from it)
MAX_LINE_M = 1.0            # ASSUMED (design A3) [m]
MAX_TURN_DEG = 180.0        # ASSUMED (design A3) [deg]
from world_model.v2.core.route import STEP_M, STEP_DEG  # noqa: E402  ASSUMED A7 sweep sampling (defined in route.py)
from world_model.v2.core import base_box as BX  # noqa: E402
from world_model.v2.core import results as RES  # noqa: E402
GAP_S = 0.5                 # ASSUMED: rest after each route segment (smoke gap) [s]
END_CARDS_EXTRA = (RES.BASE_END_ERROR_STAND_CARD, RES.BASE_END_ERROR_SHELF_CARD)      # further cards the LOADED keys are looked up in when END_CARD lacks the key (a missing file = no keys; an existing key is never taken from here)
END_CARD = RES.BASE_END_ERROR_CARD     # MEASURED (sim, runs/end_error_card.py; core/results.py): path_dev per key "arms/<cmd:g>" and "loaded:<task>/<cmd:g>"; None = no card measured (the margins are missing_card); relative paths are read from world_model/v2 (read as JSON: no physics import)


_BACKEND_OVERRIDE = None       # use_backend(): a module with base_sweep's calls (the measured-set backend backends/geom_world); None = the truth backend
REVIEW_BASE_CLEARANCE_M = None # DIAGNOSTIC ONLY (USER 11-23 "Search + review the 5 mm"): set ONLY through review_clearance(); None = the backend CLEARANCE_MIN (ASSUMED 5 mm)


@contextlib.contextmanager
def review_clearance(m):
    """inside the block the base-move sweep clearance is `m` [m] (None = the backend CLEARANCE_MIN); the previous value is restored on exit, also on an exception.
    DIAGNOSTIC ONLY (USER 11-23): `m` is never the adopted value."""
    global REVIEW_BASE_CLEARANCE_M
    old, REVIEW_BASE_CLEARANCE_M = REVIEW_BASE_CLEARANCE_M, (None if m is None else float(m))
    try:
        yield REVIEW_BASE_CLEARANCE_M
    finally:
        REVIEW_BASE_CLEARANCE_M = old


def _base_clr(be):
    """the clearance every base-move sweep row needs before the tracking margin: the backend CLEARANCE_MIN, or the diagnostic review value when set."""
    return float(REVIEW_BASE_CLEARANCE_M) if REVIEW_BASE_CLEARANCE_M is not None else float(getattr(be, "CLEARANCE_MIN", 0.005))


def sweep_threshold(be, margin_m):
    """the ONE whole-route base clearance rule of the plan's base_move row: the swept min distance must be >= _base_clr(be) + the tracking margin (MEASURED card).  -> (threshold_m, clr_m)."""
    clr = _base_clr(be)
    return clr + float(margin_m), clr


BASE_DRIVE_RULE = ("base drive clearance = CLEARANCE_MIN at plan time; drift handled at run time (STELA-style, arXiv 2504.20009): the tube r = d_plan - CLEARANCE_MIN - e_arm limits the planned base speed, "
                   "the base MPC holds the tube with soft rows, base_tube_exit / base_clearance_low stop the run; no plan-time drift bound")      # USER 2026-12-15 ("follow the stela paper way"); the tag every base-drive record carries


def base_drive_threshold(be, map_error_m=0.0):
    """the plan-time clearance rule of every BASE drive (pre-grasp base_move, G0 drive, P2 carry drive, continuation): the swept min distance must be >= _base_clr(be) (CLEARANCE_MIN, ASSUMED 5 mm).
    NO card drift is added (BASE_DRIVE_RULE).  map_error_m (default 0): the set half-width the planning point scene lacks (geom_world.map_error_m; MODEL "set half-width (map error), not drift", coordinator
    12-15), added when the planner works on the point scene of a set.  The fixed-base (arm-only) rule m_move_fixed keeps sweep_threshold(be, arm-track margin).  -> (threshold_m, clr_m)."""
    clr = _base_clr(be)
    return clr + float(map_error_m), clr


def _drive_margin(explicit_m, card_m, card_tag):
    """-> (added_m, tag): the margin ADDED to CLEARANCE_MIN at plan time.  0 unless the caller passes an explicit diagnostic margin; the MEASURED card path_dev (card_m) is recorded in the tag, not added."""
    if explicit_m is not None:
        return float(explicit_m), "explicit margin_m argument of the caller (diagnostic)"
    return 0.0, f"{BASE_DRIVE_RULE}; MEASURED card path_dev recorded, NOT added: {card_m:.4f} m ({card_tag})"


def query_tracking_margin(task, cmds, card_path=None):
    """margin for a model-query path (no route, no command): the LARGEST path_dev.dev_max_m over the valid "loaded:<task>/<cmd:g>" entries of `cmds` (conservative; route coverage NOT judged).
    -> (margin_m, tag, src, cmd); (None, why, None, None) when no command has a valid entry."""
    best, why = None, []
    for x in cmds:
        e, key, src, _note, w = _loaded_entry(x, task, None, card_path)
        if e is None:
            why.append(w)
            continue
        try:
            m, tag = _path_dev_margin(e, key, src)
        except (ValueError, KeyError, TypeError, AttributeError) as ex:
            why.append(f"missing_card: {key} in {src}: {ex.__class__.__name__}")
            continue
        if best is None or m > best[0]:
            best = (m, tag, src, x)
    return best if best else (None, "; ".join(why) or "missing_card: no commands", None, None)


def default_backend():
    """the MuJoCo backend.  Resolved by a lazy import string, as core/registry.py does for its components (the stack core must not import adapters).  use_backend() overrides it
    (M2/M3: one switch for the planner, the compile checks and Rule 1's rows)."""
    if _BACKEND_OVERRIDE is not None:
        return _BACKEND_OVERRIDE
    return importlib.import_module("world_model.v2.backends.base_sweep")




@contextlib.contextmanager
def use_backend(be):
    """inside the block default_backend() answers `be` (e.g. importlib.import_module("world_model.v2.backends.geom_world")); restored on exit."""
    global _BACKEND_OVERRIDE
    old, _BACKEND_OVERRIDE = _BACKEND_OVERRIDE, be
    try:
        yield be
    finally:
        _BACKEND_OVERRIDE = old


def geo_bounds(be, world):
    """the bounds of the scene facts the closed-form rows read (backend.geo_bounds: supports' top / centre / half / yaw intervals, the crate's size / position / yaw intervals).
    A backend without the call (a test double) is DEGENERATE: its point supports and object box with every half-width 0 -- the rows then compute exactly their point numbers."""
    f = getattr(be, "geo_bounds", None)
    if f is not None:
        return f(world)
    sup = be.supports(world)
    out = {}
    for k, v in sup.items():
        out[k] = dict(top=(float(v["top"]), float(v["top"])), centre_hw=(0.0, 0.0), yaw_hw=0.0)
    return dict(supports=out, crate=None, tag="backend without geo_bounds: degenerate (point values)")


def z_under_worst(be, world, off_z, goal_key):
    """M2 (sampled: the corners of the sampled measured set, under MODEL): the crate underside above the goal support during the base move at its WORST end: the crate rests on the LOWEST start support top and
    is lifted by off_z, the goal support is at its HIGHEST top.  = top1 + off_z - top2 for a point world (the truth backend)."""
    gbs = geo_bounds(be, world)["supports"]
    return float(gbs["counter"]["top"][0]) + float(off_z) - float(gbs[goal_key]["top"][1])


def _refuse(msg, **info):
    from world_model.v2.core.types import PlanRefused
    raise PlanRefused(msg, **info)


def _g(cmd):
    """the card-key form of a command (f"{x:g}"); a missing command (None) gives "None": a key no card holds (the caller fails closed)."""
    return f"{cmd:g}" if isinstance(cmd, (int, float)) else str(cmd)


def _card_file(rel_or_path):
    from pathlib import Path
    p = Path(rel_or_path)
    return p if p.is_absolute() else Path(__file__).resolve().parents[1] / p


def _read_card(path):
    from world_model.v2.core.card import read_card
    return read_card(_card_file(path))


def _path_dev_margin(entry, what, src):
    """-> (margin_m, tag) from a card entry's path_dev; ValueError when absent / malformed."""
    pd = entry["path_dev"]
    m = float(pd["dev_max_m"])
    if not (math.isfinite(m) and m >= 0.0):
        raise ValueError(f"path_dev.dev_max_m {m}")
    return m, f"MEASURED {src}: {what} path_dev.dev_max_m (max over n={int(pd['n'])} driven runs, sampled, not a bound; lat + |dyaw| * R(MODEL))"


def pre_tracking_margin(arms, cmd, card_path=None, route=None):
    """margin of a PRE-GRASP base_move at (arms, cmd): the MEASURED path_dev.dev_max_m of key "arms/<cmd:g>" of the end-error card.  With `route` given, the entry must cover it (card_covers: the
    segment count under CARD_SEGMENTS_ANY, the line / turn ranges always; the same rule as card_covers).  -> (margin_m, tag, src); (None, why, src) when the card /
    key / path_dev is missing or malformed or the route is outside its family (the caller refuses with reason missing_card: fail closed)."""
    key = f"{arms}/{_g(cmd)}"
    if not (card_path or END_CARD):
        return None, f"missing_card: no base end-error card measured (core/results.BASE_END_ERROR_CARD is None): {key}", None
    src = str(card_path or END_CARD)
    try:
        e = _read_card(src)["per"][key]
        if e.get("valid", True) is False:                 # the card writer marks a key with errored / refused drives invalid (counts in e["counts"])
            return None, f"missing_card: {key} in {src} is not valid ({e.get('counts')})", src
        note = ""
        if route is not None:
            why, note = card_covers(e["covered"], route)
            if why:
                return None, outside_family_reason(why), src
        m, tag = _path_dev_margin(e, key, src)
        return m, (f"{tag}; {note}" if note else tag), src
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        return None, f"missing_card: no MEASURED path deviation for {key} in {src} ({e.__class__.__name__}: {str(e)[:120]})", src


def outside_family_reason(why):
    """the refusal text of a pre-grasp route outside the measured family of the card entry (used by check_pre)."""
    return f"missing_card: route outside the measured family ({why})"


def covers(covered, route):
    """"" when `route` is inside the measured family `covered` (n_segments_max, line_m_max, turn_deg_max), else the reason.  Same rule as runs/end_error_card.covers
    (tests/fast/test_base_route_margin.py keeps the copies equal)."""
    try:
        if len(route) > int(covered["n_segments_max"]):
            return f"{len(route)} segments > measured max {covered['n_segments_max']}"
        for k, v in route:                                  # `not (x <= max)`: a NaN value or max is refused, never passed
            if k in ("line", "shift") and not abs(float(v)) <= float(covered["line_m_max"]) + 1e-12:
                return f"|line| {abs(float(v)):g} m > measured max {covered['line_m_max']} m"
            if k == "turn" and not abs(float(v)) <= float(covered["turn_deg_max"]) + 1e-12:
                return f"|turn| {abs(float(v)):g} deg > measured max {covered['turn_deg_max']} deg"
    except (KeyError, TypeError, ValueError):
        return "covered malformed"
    return ""


CARD_SEGMENTS_ANY = True    # ASSUMED (USER 11-24 "assume any number of segments are possible to solve it"): a MEASURED loaded base card measured on routes of <= covered.n_segments_max
#                             segments is applied to routes with MORE segments (its line / turn ranges are still checked).  False = fail closed beyond the measured segment count.
CARD_SEGMENTS_TAG = "ASSUMED (USER 11-24): measured on routes of <= {n} segments, applied to this {k}-segment route"


def card_covers(covered, route):
    """covers() under CARD_SEGMENTS_ANY -> (why, note): note = the assumption text when the route has more segments than the card measured (else "")."""
    try:
        n = int(covered["n_segments_max"])
    except (KeyError, TypeError, ValueError):
        return covers(covered, route), ""
    if CARD_SEGMENTS_ANY and len(route) > n:
        why = covers(dict(covered, n_segments_max=len(route)), route)
        return why, ("" if why else CARD_SEGMENTS_TAG.format(n=n, k=len(route)))
    return covers(covered, route), ""


def _loaded_entry(cmd, task, route, card_path=None):
    """the card entry "loaded:<task>/<cmd:g>", valid and covering `route` (card_covers).  An explicit card_path is the only card read; else END_CARD first, then END_CARDS_EXTRA
    (a card or key absent there: the next card).  -> (entry, key, src, note, why); entry None when anything is missing / invalid / uncovered (why = the refusal text, reason
    missing_card)."""
    srcs = [str(card_path)] if card_path else ([str(END_CARD)] if END_CARD else []) + list(END_CARDS_EXTRA)
    key = f"loaded:{task}/{_g(cmd)}"
    if not srcs:
        return None, key, None, "", f"missing_card: no base end-error card measured (core/results.BASE_END_ERROR_CARD is None): {key}"
    first, looked, bad = None, " or ".join(srcs), []
    for src in srcs:
        try:
            card = _read_card(src)
            e = card["per"][key]
        except (OSError, KeyError) as ex:                      # no such card / no such key here: try the next card
            first = first or (None, key, src, "", f"missing_card: no MEASURED path deviation for {key} in {looked} ({ex.__class__.__name__}: {str(ex)[:120]})")
            continue
        except (ValueError, TypeError, AttributeError) as ex:  # a card that cannot be read or parsed does not serve this key; the next card may (2026-12-15: it used to end the lookup here)
            bad.append(f"{src} ({ex.__class__.__name__}: {str(ex)[:120]})")
            continue
        try:
            if not e.get("valid"):
                return None, key, src, "", f"missing_card: {key} invalid in {src} (U kinds {e.get('U_kinds')})"
            why, note = card_covers(e["covered"], route) if route is not None else ("", "")      # route None: the caller has no route (model_query path_clear): the coverage is NOT judged
            if why:
                return None, key, src, "", f"missing_card: route outside the measured family of {key} ({why})"
            return e, key, src, note, ""
        except KeyError as ex:
            first = first or (None, key, src, "", f"missing_card: no MEASURED path deviation for {key} in {looked} ({ex.__class__.__name__}: {str(ex)[:120]})")
        except (ValueError, TypeError, AttributeError) as ex:
            return None, key, src, "", f"missing_card: no MEASURED path deviation for {key} in {src} ({ex.__class__.__name__}: {str(ex)[:120]})"
    if bad:
        f = first or (None, key, srcs[-1], "", f"missing_card: no MEASURED path deviation for {key} in {looked}")
        return f[:4] + (f[4] + f"; unreadable card(s): {'; '.join(bad)}",)
    return first


def carry_tracking_margin(cmd, task, route, card_path=None):
    """margin of a LOADED base_move (the carry, or a continuation of it) of `task` at command `cmd`: path_dev.dev_max_m of key "loaded:<task>/<cmd:g>" of the END card.  The key must be valid and cover
    `route` (card_covers).  -> (margin_m, tag, src); (None, why, src) when anything is missing / invalid / uncovered (the caller fails closed: reason missing_card)."""
    e, key, src, note, why = _loaded_entry(cmd, task, route, card_path)
    if e is None:
        return None, why, src
    try:
        m, tag = _path_dev_margin(e, key, src)
    except (ValueError, KeyError, TypeError, AttributeError) as ex:
        return None, f"missing_card: no MEASURED path deviation for {key} in {src} ({ex.__class__.__name__}: {str(ex)[:120]})", src
    return m, (f"{tag}; {note}" if note else tag), src


def carry_end_error(cmd, task, route, card_path=None):
    """the MEASURED base end-pose error of a LOADED base_move of `task` at command `cmd`, as a world-xy length: the worst corner of the (dx_m, dy_m) box of key "loaded:<task>/<cmd:g>" of the END card
    (hypot of the larger |bound| per axis).  The key must be valid and cover `route` (card_covers).  -> (error_m, tag, src); (None, why, src) when anything is missing / invalid / uncovered
    (the caller refuses, reason missing_card; no zero is assumed)."""
    e, key, src, note, why = _loaded_entry(cmd, task, route, card_path)
    if e is None:
        return None, why, src
    try:
        bx, by = e["box"]["dx_m"], e["box"]["dy_m"]
        err = math.hypot(max(abs(float(bx[0])), abs(float(bx[1]))), max(abs(float(by[0])), abs(float(by[1]))))
        if not math.isfinite(err):
            raise ValueError("non-finite box")
    except (KeyError, TypeError, ValueError, IndexError) as ex:
        return None, f"missing_card: no MEASURED end-pose error box (dx_m, dy_m) for {key} in {src} ({ex.__class__.__name__}: {str(ex)[:120]})", src
    tag = f"MEASURED {src}: {key} end-pose error box (dx_m, dy_m), worst xy corner norm (n={e.get('n')} driven runs, max over n, sampled, not a bound)"
    return err, (f"{tag}; {note}" if note else tag), src


# ---- routes -------------------------------------------------------------------------------------------------------------------------
from world_model.v2.core.route import normalize_route, route_end, route_poses, route_start  # noqa: E402,F401  (the route geometry)



def check_ranges(route):
    """-> list of problems (empty = inside the ASSUMED outer ranges)."""
    errs = []
    if len(route) < 1 or (MAX_SEGMENTS is not None and len(route) > MAX_SEGMENTS):
        errs.append(f"route: {len(route)} segments, need 1..{MAX_SEGMENTS if MAX_SEGMENTS is not None else 'any'}")
    for i, (k, v) in enumerate(route):
        if not math.isfinite(v):
            errs.append(f"route[{i}].{k}: not finite")
        elif k in ("line", "shift") and abs(v) > MAX_LINE_M + 1e-12:
            errs.append(f"route[{i}].line: {v} m outside [-{MAX_LINE_M}, {MAX_LINE_M}] m")
        elif k == "turn" and abs(v) > MAX_TURN_DEG + 1e-12:
            errs.append(f"route[{i}].turn: {v} deg outside [-{MAX_TURN_DEG}, {MAX_TURN_DEG}] deg")
    return errs






from world_model.v2.checks import base_stop as _BS          # pure (no physics): the stop rows own SHIFT_YAW_SCRUB_RAD (one definition) and the mirrored PRE_STEER_MAX_S

SHIFT_YAW_SCRUB_RAD = _BS.SHIFT_YAW_SCRUB_RAD       # MEASURED scratchpad/swerve_shift/b.py, n=4, max over n (not a bound); see base_stop.py
SEG_TIMEOUT_S = _BS.SEG_TIMEOUT_S       # USER 2026-12-14 (one definition in base_stop; = robots/yor_base/swerve.SEG_TIMEOUT_S, checked in tests/sim/test_base_constants.py)
PRE_STEER_MAX_S = 1.0       # ASSUMED s: the driver's pre-steer phase before a shift = the base STANDS STILL while the steer modules turn (= robots/yor_base/drive.PRE_STEER_MAX_S; the stack core cannot import nero: keep equal)


assert PRE_STEER_MAX_S == _BS.PRE_STEER_MAX_S, "PRE_STEER_MAX_S must be equal in base_route and base_stop (and robots/yor_base/drive)"


def route_horizon(route, box, gap=GAP_S):
    """seconds, an UPPER BOUND of what the driver runs (USER 11-22): every segment's reference at the command box (core/base_box.segment_time) plus its wall cap SEG_TIMEOUT_S (the driver ends a segment
    inside the YOR tolerance or at T_seg + SEG_TIMEOUT_S), plus the rest gap after each; a shift or a line also adds the driver's pre-steer REST phase at its MAX (PRE_STEER_MAX_S, no motion), so the timeline is
    never shorter than what the driver runs (fail closed).  route = [(kind, value)] with turns in degrees.  The checker rows stay on the NOMINAL timeline (base_stop.segment_table); this is the horizon of the branch times."""
    r = [(k, math.radians(x) if k == "turn" else float(x)) for k, x in route]
    return float(BX.route_duration(r, box, gap + SEG_TIMEOUT_S) + PRE_STEER_MAX_S * sum(1 for k, _ in route if k in _BS.PRE_STEER_KINDS))


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


# ---- continuation from a landed pose (11-13 F2) -----------------------------------------------------------------------------------------
MIN_LINE_M = 0.005          # ASSUMED m: a continuation line shorter than this is skipped (inside the ROUTE_TOL_M order)
MIN_TURN_DEG = 0.5          # ASSUMED deg: a continuation turn smaller than this is skipped


def continuation_route(p_now, p_end):
    """PURE.  turn -> line -> turn route (normalized) from the base pose p_now = (x, y, yaw) to p_end: face the target (driving backwards when that
    turn is > 90 deg), drive (chunks of <= MAX_LINE_M), turn to p_end's yaw.  [] when already there.  ValueError when it needs more than MAX_SEGMENTS."""
    wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
    x, y, yaw = (float(a) for a in p_now)
    dx, dy = float(p_end[0]) - x, float(p_end[1]) - y
    dist = math.hypot(dx, dy)
    out = []
    if dist >= MIN_LINE_M:
        t1 = wrap(math.atan2(dy, dx) - yaw)
        sign = 1.0
        if abs(t1) > math.pi / 2:
            t1, sign = wrap(t1 + math.pi), -1.0
        if abs(math.degrees(t1)) >= MIN_TURN_DEG:
            out.append(("turn", math.degrees(t1)))
        yaw += t1
        n = int(math.ceil(dist / MAX_LINE_M - 1e-9))
        out += [("line", sign * dist / n)] * n
    t2 = wrap(float(p_end[2]) - yaw)
    if abs(math.degrees(t2)) >= MIN_TURN_DEG:
        out.append(("turn", math.degrees(t2)))
    if MAX_SEGMENTS is not None and len(out) > MAX_SEGMENTS:
        raise ValueError(f"continuation route needs {len(out)} segments (max {MAX_SEGMENTS}): {out}")
    return tuple(out)




def _wrap_pi(a, tie_sign=1.0):
    """a wrapped to [-pi, pi]; a tie at exactly +-pi (within 1e-9) takes the sign tie_sign (the planned turn's sign), so +-180 is well defined."""
    t = (float(a) + math.pi) % (2 * math.pi) - math.pi
    if abs(abs(t) - math.pi) < 1e-9:
        return math.copysign(math.pi, tie_sign if tie_sign else 1.0)
    return t


def _finish_correction(p_from, p_end, tie_sign=1.0):
    """PURE (11-17).  The pieces that bring the base from p_from = (x, y, yaw) to the planned end pose p_end.  USER 11-17 "swerve shift": the forward / back error is a ("line", fwd), the
    sideways error (perpendicular to p_from's heading) a holonomic ("shift", lat) (yaw held, +lat = the base's own left), then the yaw turn (SHORTEST rotation; +-180 takes tie_sign).  No turn-in-place
    for the sideways error.  Pieces below MIN_LINE_M (line, shift) / MIN_TURN_DEG (turn) are dropped.."""
    x, y, yaw = (float(a) for a in p_from)
    ex, ey = float(p_end[0]) - x, float(p_end[1]) - y
    fwd = ex * math.cos(yaw) + ey * math.sin(yaw)
    lat = -ex * math.sin(yaw) + ey * math.cos(yaw)
    out = []
    if abs(fwd) >= MIN_LINE_M:
        out.append(("line", float(fwd)))
    if abs(lat) >= MIN_LINE_M:
        out.append(("shift", float(lat)))
    t = math.degrees(_wrap_pi(float(p_end[2]) - yaw, tie_sign))
    if abs(t) >= MIN_TURN_DEG:
        out.append(("turn", float(t)))
    return tuple(out)


def remaining_route(p0, route, i_seg, p_land):
    """PURE (USER 11-17: resume = FINISH THE PLANNED ROUTE).  The route from the landed pose p_land = (x, y, yaw) of a stop in segment `i_seg` of `route` (planned from the start pose p0):
    the rest of segment i_seg to ITS planned end pose, then segments i_seg+1.. unchanged, then a final correction so that the returned route ends at route_end(p0, route).
      line   signed distance from p_land to the segment's planned end pose, projected on the landed heading (negative = drive back: the stop overshot the end by more than MIN_LINE_M)
      turn   the SHORTEST rotation (USER 11-17) from the landed yaw to the segment's planned end yaw, in degrees; exactly +-180 takes the planned turn's sign
      A landing within MIN_LINE_M (line) / MIN_TURN_DEG (turn) of the segment end, before or PAST it, counts as arrived (the piece is dropped: no reverse drive).
      final correction  (_finish_correction) from the pose the returned route reaches to route_end(p0, route): line + shift (sideways, holonomic, USER 11-17) + shortest turn.
    i_seg >= len(route) (the stop came after the last segment) -> ()."""
    route = normalize_route(route)
    if i_seg >= len(route):
        return ()
    xe, ye, yawe = route_end(p0, route[:i_seg + 1])
    x, y, yaw = (float(a) for a in p_land)
    k, val = route[i_seg]
    sign = 1.0 if float(val) >= 0 else -1.0
    out = []
    if k in ("line", "shift"):
        d = ((xe - x) * math.cos(yaw) + (ye - y) * math.sin(yaw)) if k == "line" else (-(xe - x) * math.sin(yaw) + (ye - y) * math.cos(yaw))
        if abs(d) >= MIN_LINE_M:
            out.append((k, float(d)))
    else:
        t = math.degrees(_wrap_pi(yawe - yaw, sign))
        if abs(t) >= MIN_TURN_DEG:
            out.append(("turn", float(t)))
    res = tuple(out) + tuple(route[i_seg + 1:])
    p_end = route_end(p0, route)
    tie = 1.0
    for kk, vv in reversed(route):
        if kk == "turn" and vv != 0:
            tie = 1.0 if vv > 0 else -1.0
            break
    return res + _finish_correction(route_end(p_land, res), p_end, tie)


def check_continuation(world, geo, prev_name, p_now, route, backend=None, margin_m=None, cmd=None, task=None, card_path=None):
    """sweep clearance (as `check` (a)) of `route` from p_now with the arms at their planned hold pose (end of move `prev_name`).  -> info dict with ok.
    The drive is loaded: the card key "loaded:<task>/<cmd:g>" (carry_tracking_margin) must be valid (read, recorded; its drift is NOT added: BASE_DRIVE_RULE); cmd / task default to geo.info["base"] (what check() stored).  A missing / invalid /
    uncovered key FAILS CLOSED: ok False, reason "missing_card", min_dist_m -1 (the callers read ok and min_dist_m; they do not catch PlanRefused).  margin_m given = explicit override."""
    be = backend or default_backend()
    binfo = (getattr(geo, "info", None) or {}).get("base") or {}
    cmd, task = cmd if cmd is not None else binfo.get("base_cmd"), task or binfo.get("task")
    if margin_m is None:
        card_m, ctag, msrc = carry_tracking_margin(cmd, task, tuple(route), card_path)       # the card is still read: a missing / invalid / uncovered key refuses (fail closed); its drift is NOT added
        if card_m is None:
            return dict(ok=False, reason="missing_card", min_dist_m=-1.0, clearance_min_m=_base_clr(be), worst={}, tracking_margin_tag=ctag, tracking_margin_src=msrc,
                        tag="continuation sweep NOT run: " + ctag)
        margin_m, mtag = _drive_margin(None, card_m, ctag)
    else:
        margin_m, mtag = _drive_margin(margin_m, None, None)
        msrc = None
    i_hold = geo.bounds[prev_name][1]
    off = np.asarray(geo.offs[i_hold], float)
    q_hold = {s: np.asarray(geo.q[s][i_hold], float) for s in geo.q}
    clr = _base_clr(be)
    poses = route_poses(p_now, route)
    if any(k == "shift" for k, _ in route):            # the steer scrub of a shift: sweep both yaw corners too (end-pose yaw error stays: the final turn is the planned one, open loop)
        poses = poses + route_poses(p_now, route, scrub=SHIFT_YAW_SCRUB_RAD) + route_poses(p_now, route, scrub=-SHIFT_YAW_SCRUB_RAD)
    r = be.sweep(world, poses, q_hold=q_hold, obj_off=tuple(float(x) for x in off), clearance_min=clr + margin_m)
    return dict(ok=bool(r["min_dist"] >= clr + margin_m), min_dist_m=float(r["min_dist"]), clearance_min_m=clr, worst=r["worst"], tracking_margin_m=float(margin_m), tracking_margin_tag=mtag,
                tracking_margin_src=msrc, tag="sweep from the LANDED pose; arms at the planned hold pose (an interrupted arm pose can differ: not modelled); margin = " + mtag)


# ---- default plan -------------------------------------------------------------------------------------------------------------------
ROUTE_EPS_M = 1e-6          # m: a computed route piece shorter than this is dropped (float noise only; NOT the continuation threshold MIN_LINE_M: a dropped piece is an end-pose error)
ROUTE_EPS_DEG = 1e-4        # deg: same for a computed turn


def _wrap180(a):
    t = (float(a) + math.pi) % (2 * math.pi) - math.pi
    return math.pi if abs(abs(t) - math.pi) < 1e-6 else t          # +-pi (within 1e-6 rad) -> +pi (the nominal route's "turn 180")


def _lines(dist):
    """signed distance -> greedy chunks of MAX_LINE_M (the remainder last): 1.25 -> (1.0, 0.25)."""
    sg, d, out = (1.0 if dist >= 0 else -1.0), abs(dist), []
    while d > ROUTE_EPS_M:
        c = min(d, MAX_LINE_M)
        out.append(("line", sg * c))
        d -= c
    return out


def _retreat_form(p0, p_end, retreat_m):
    x, y, yaw = (float(a) for a in p0)
    ax, ay = x - retreat_m * math.cos(yaw), y - retreat_m * math.sin(yaw)
    dx, dy = float(p_end[0]) - ax, float(p_end[1]) - ay
    r = [("line", -float(retreat_m))]
    t1 = math.degrees(_wrap180(math.atan2(dy, dx) - yaw))
    yawa = yaw
    if abs(t1) >= ROUTE_EPS_DEG:
        r.append(("turn", t1))
        yawa = yaw + math.radians(t1)
    r += _lines(math.hypot(dx, dy))
    t2 = math.degrees(_wrap180(float(p_end[2]) - yawa))
    if abs(t2) >= ROUTE_EPS_DEG:
        r.append(("turn", t2))
    return tuple((k, round(float(v), 9)) for k, v in r), math.hypot(dx, dy)      # rounded to 1e-9 (m / deg): float noise must not change the nominal route


def route_forms(p0, p_end, retreat_m):
    """PURE.  Candidate routes (line / turn only) from p0 = (x, y, yaw) to p_end, in order: [(form, route)].
      "retreat"       line -retreat_m (the scene's ASSUMED retreat), turn toward the target (forward drive), lines (greedy chunks of MAX_LINE_M), turn to the end yaw.
                      Nominal world: line -0.5, turn 180, line 1.0, line 0.25.
      "retreat_long"  the same with the retreat lengthened (ASSUMED planner choice, <= MAX_LINE_M) until the drive after the turn fits ONE line: keeps the route at 4 segments
                      when the end-pose yaw / lateral correction needs a final turn.
    Pieces below ROUTE_EPS_M / ROUTE_EPS_DEG (float noise) are dropped.  Candidates are NOT range-checked here (check_ranges)."""
    out = []
    r, d = _retreat_form(p0, p_end, retreat_m)
    out.append(("retreat", r))
    rl = float(retreat_m)
    for _ in range(8):
        if d <= MAX_LINE_M - 0.01:
            break
        rl = min(MAX_LINE_M, rl + (d - (MAX_LINE_M - 0.01)))
        r, d = _retreat_form(p0, p_end, rl)
    if rl > retreat_m + 1e-9:
        out.append(("retreat_long", r))
    return out


def default_route_form(task_def, world=None, backend=None, off_xy=(0.0, 0.0), skip=()):
    """-> (form, route, info).  world None: the TaskDef's route R1 (nominal world only; form "taskdef").  With a world: the route is computed from the backend geometry
    (be.start_pose, be.required_end_pose): the first candidate of route_forms that is inside the ASSUMED ranges (MAX_SEGMENTS ...) and not in `skip`.  Collision is NOT judged
    here: the one route collision rule is `check` (the WHOLE route, the planned lifted arms, CLEARANCE_MIN + the MEASURED card margin), run by the caller /
    PlanInputs, which pass a failing form back in `skip`.  None left -> PlanRefused (fail closed), the reason names each form."""
    if world is None:
        return "taskdef", default_route(task_def), {}
    be = backend or default_backend()
    p0 = be.start_pose(world)
    pe = tuple(float(a) for a in be.required_end_pose(world, off_xy))
    why = []
    for form, route in route_forms(p0, pe, be.goal(world)["retreat_m"]):
        if form in skip:                                 # a form the caller found to fail the WHOLE-route check (base_route.check on the planned geometry)
            why.append(f"{form}: refused by the whole-route check")
            continue
        errs = check_ranges(route)
        if errs:
            why.append(f"{form}: {'; '.join(errs)}")
            continue
        return form, route, dict(start_pose=[float(a) for a in p0], required_end_pose=[float(a) for a in pe])
    _refuse("no base route of <= %s segments reaches the required end pose (%.3f, %.3f, %.1f deg) from the start pose: %s"
            % (MAX_SEGMENTS if MAX_SEGMENTS is not None else "any number of", pe[0], pe[1], math.degrees(pe[2]), " | ".join(why)), reason="base_route_form")


def default_route(task_def, world=None, backend=None, off_xy=(0.0, 0.0), skip=()):
    """the default base route.  world None: the TaskDef's first named route (R1, nominal world).  With a world: computed from the geometry (default_route_form)."""
    if world is not None:
        return default_route_form(task_def, world, backend, off_xy, skip)[1]
    if not task_def.routes:
        raise ValueError(f"{task_def.name}: no route in TaskDef.routes")
    return normalize_route(task_def.routes[0][1])


# ---- the checks ---------------------------------------------------------------------------------------------------------------------
def check(world, task, wp, geo, clear_m, backend=None, margin_m=None, card_path=None):
    """geo = the planned geometry (bounds / offs / q / info) of `wp` (arm space, base frame).  clear_m = waypoint_plan.CLEAR_M[kind].  Raises PlanRefused.  -> info dict (stored in geo.info['base'])."""
    be = backend or default_backend()
    if len(wp.base) != 1:
        _refuse(f"{task}: a base plan needs exactly one base_move (found {len(wp.base)})", reason="base_plan")
    after, route, cmd = wp.base[0]
    if cmd is None:
        _refuse(f"{task}: the base_move has no base command (no admission; there is no default command)", reason="base_cmd")
    route = tuple(route)
    errs = check_ranges(route)
    if errs:
        _refuse("; ".join(errs), reason="base_route_range")
    if margin_m is None:
        card_m, card_tag, margin_src = carry_tracking_margin(cmd, task, route, card_path)    # the card is still read: refusal when missing (fail closed); its drift is NOT added
        if card_m is None:
            _refuse(f"{task}: loaded base_move (command {cmd:g}): {card_tag}", reason="missing_card", base_cmd=cmd, card=margin_src)
        margin_m, margin_tag = _drive_margin(None, card_m, card_tag)
    else:
        margin_m, margin_tag = _drive_margin(margin_m, None, None)
        margin_src = None
    sup = be.supports(world)
    gs = "counter2"
    top1, top2 = float(sup["counter"]["top"]), float(sup[gs]["top"])
    if after < 1 or after > len(wp.names):
        _refuse(f"{task}: base_move must come after the first arm move (the object is lifted before the base moves)", reason="base_plan")
    i_hold = geo.bounds[wp.names[after - 1]][1]                       # last sample of the move before the base move
    off = np.asarray(geo.offs[i_hold], float)
    q_hold = {s: np.asarray(geo.q[s][i_hold], float) for s in geo.q}
    z_under2 = top1 + float(off[2]) - top2                            # object underside above counter 2 (flat object: underside = start support top + offset)
    gbs = geo_bounds(be, world)["supports"]
    z_under2_w = z_under_worst(be, world, float(off[2]), gs)          # M2: worst end over the measured set (degenerate for the truth backend: the same number)
    if z_under2_w < clear_m - 1e-9:
        _refuse(f"{task}: during the base move the object underside is {z_under2:.3f} m above counter 2 (top {top2:.3f} m)"
                + ("" if z_under2_w == z_under2 else f", {z_under2_w:.3f} m at the worst end of the measured set (start top {gbs['counter']['top'][0]:.4f}, goal top {gbs[gs]['top'][1]:.4f})")
                + f"; needs >= {clear_m:.3f} m (waypoint_plan.CLEAR_M, ASSUMED)", reason="base_height", z_under=float(z_under2_w), need=float(clear_m))
    p0 = be.start_pose(world)
    poses = route_poses(p0, route)
    clr = _base_clr(be)
    r = be.sweep(world, poses, q_hold=q_hold, obj_off=tuple(float(x) for x in off), clearance_min=clr + margin_m)
    end = route_end(p0, route)
    req = tuple(be.required_end_pose(world)) if hasattr(be, "required_end_pose") else None
    info = dict(end_pose_required=None if req is None else [float(a) for a in req],
                end_pose_error_m=None if req is None else float(math.hypot(end[0] - req[0], end[1] - req[1])),
                end_pose_error_deg=None if req is None else float(math.degrees(_wrap_pi(end[2] - req[2]))),
                route=[list(s) for s in route], base_cmd=float(cmd), box=BX.as_dict(BX.box_of(cmd)), start_pose=[float(a) for a in p0], end_pose=[float(a) for a in end], n_poses=len(poses),
                sweep_min_dist_m=float(r["min_dist"]), sweep_worst=r["worst"], sweep_by_segment=r["by_segment"], clearance_min_m=clr, tracking_margin_m=float(margin_m),
                tracking_margin_tag=margin_tag, tracking_margin_src=margin_src, task=task, z_under_counter2_m=float(z_under2),
                table2_margin_min=float(min(geo.margin[s][i_hold:].min() for s in geo.margin)),
                table2_end_error_box="TODO: not evaluated (no MEASURED base end-error box wired)",
                sampling=dict(step_m=STEP_M, step_deg=STEP_DEG, tag="ASSUMED A7"))
    if z_under2_w != z_under2:                                         # only a measured set differs: truth-backend records keep exactly their keys
        info["z_under_counter2_worst_m"] = float(z_under2_w)
        info["geo_bounds_tag"] = "worst end of the measured set (sampled: the corners of the sampled measured set, under MODEL)"
    if r["min_dist"] < clr + margin_m:
        w = r["worst"]
        k, v = route[w["seg"]]
        _refuse(f"base_move segment {w['seg']} ({k} {v:g}{' m' if k == 'line' else ' deg'}) collides: {w['group']} geom {w['pair'][0]} vs world geom {w['pair'][1]} at "
                f"{r['min_dist'] * 1e3:.1f} mm (need >= {(clr + margin_m) * 1e3:.1f} mm)",
                reason="base_sweep", segment=int(w["seg"]), pair=list(w["pair"]), dist_m=float(r["min_dist"]), pose=list(w["pose"]), info=info)
    return info


def check_pre(world, wp, backend=None, q_arm=None, margin_m=None, claw_frac=1.0, card_path=None):
    """the checks of the base_move BEFORE the grasp (11-20 B3).  world = the PLANNING world (base at the route's end pose); wp.pre_base = ((route, cmd, arms),); q_arm = {side: q} the arm pose
    held during the drive (approach.Approach.q_arm(arms)).  The object stands on counter 1: it does not ride and is an OBSTACLE (sweep load_rides=False); both claws fully open.  The route is
    swept from its start pose (route_start of the end pose) and must stay >= the backend clearance (+ margin) from every world geom and from the object.  Raises PlanRefused
    (reason "base_sweep_pre").  -> info dict."""
    be = backend or default_backend()
    route, cmd, arms = wp.pre_base[0]
    if cmd is None:
        _refuse("pre-grasp base_move has no base command (no admission; there is no default command)", reason="base_cmd")
    route = tuple(route)
    errs = check_ranges(route)
    if errs:
        _refuse("; ".join(errs), reason="base_route_range")
    if margin_m is None:
        card_m, card_tag, margin_src = pre_tracking_margin(arms, cmd, card_path, route)      # the card is still read: refusal when missing (fail closed); its drift is NOT added
        if card_m is None:
            _refuse(f"pre-grasp base_move (arms {arms}, command {cmd:g}): {card_tag}", reason="missing_card", arms=arms, base_cmd=cmd, card=margin_src)
        margin_m, margin_tag = _drive_margin(None, card_m, card_tag)
    else:
        margin_m, margin_tag = _drive_margin(margin_m, None, None)
        margin_src = None
    p_end = tuple(be.start_pose(world))
    p0 = route_start(p_end, route)
    poses = route_poses(p0, route)
    clr = _base_clr(be)
    r = be.sweep(world, poses, q_hold=q_arm, clearance_min=clr + margin_m, load_rides=False, claw_frac=claw_frac)
    info = dict(route=[list(s) for s in route], base_cmd=float(cmd), box=BX.as_dict(BX.box_of(cmd)), arms=arms, claw_frac=float(claw_frac), start_pose=[float(a) for a in p0], end_pose=[float(a) for a in p_end], n_poses=len(poses),
                sweep_min_dist_m=float(r["min_dist"]), sweep_worst=r["worst"], clearance_min_m=clr, tracking_margin_m=float(margin_m),
                tracking_margin_tag=margin_tag, tracking_margin_src=margin_src, object="static obstacle on counter 1", sampling=dict(step_m=STEP_M, step_deg=STEP_DEG, tag="ASSUMED A7"))
    if r["min_dist"] < clr + margin_m:
        w = r["worst"]
        k, v = route[w["seg"]]
        _refuse(f"pre-grasp base_move segment {w['seg']} ({k} {v:g}{' m' if k == 'line' else ' deg'}) collides: {w['group']} geom {w['pair'][0]} vs world geom {w['pair'][1]} at "
                f"{r['min_dist'] * 1e3:.1f} mm (need >= {(clr + margin_m) * 1e3:.1f} mm; arms {arms}, object an obstacle)",
                reason="base_sweep_pre", segment=int(w["seg"]), pair=list(w["pair"]), dist_m=float(r["min_dist"]), pose=list(w["pose"]), info=info)
    return info
