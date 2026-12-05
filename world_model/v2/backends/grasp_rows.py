"""adapters/grasp_rows.py -- rows of the pre-grasp base drive and of the grasp (11-20 plan series B5).  SIMULATION ONLY, CPU, no network.

  pre_base_rows(world, plan, task=None, backend=None)   the base_move BEFORE the grasp: the route swept with the plan's `arms` pose and the crate as a STATIC obstacle (stack/planners/
                                                        base_route.check_pre, the same call the compile makes) + the tip row of the UNLOADED travel (base_tip_model.mass_model(with_object=False)
                                                        at the arm pose, the command's measured acceleration box)
  grasp_rows(world, plan, base_box=None, task=None)     the approach and the hold for EVERY base end pose in the base end-pose error box: the 8 corners of (dx, dy, dyaw) and the nominal pose
                                                        (guarantee "sampled", n = 9, stated in each row; a plan with NO pre-grasp base_move (USER 11-21) does not read the card: nominal pose only, n = 1).  Rows: grasp_approach (arms along q_travel -> q_pre -> q_hold at the shifted base,
                                                        claws open, world geoms; the crate an obstacle on the first leg, the grasp on the last) and grasp_hold (nyu_hold.hold_report at the
                                                        shifted base: a hold pose exists, every clearance >= CLEARANCE_MIN incl. the jaws vs the crate body)
  pre_records(world, plan, base_box=None, task=None)    -> [Rule 1 shaped step records] for the steps `pre_base_move` and `grasp` (step, seg, admitted, rows, guarantee, refusal ...) over Theta_0

Arm path-tracking margin (USER 11-21): grasp_approach requires every leg to clear by CLEARANCE_MIN + the MEASURED arm path deviation (nero/arm_track_card.py, CARD nero/results/arm_track_2026-11-21/CARD.json, per leg,
max over n grasps; the final leg's last sample = the hold at CLEARANCE_MIN).  No card -> grasp_approach FAILS CLOSED with reason "missing_card".  `arm_margin` (explicit dict) is for tests and for the
measurement sweep that produces the card (margins 0).

Base end-pose error box (USER 11-20): MEASURED, per `arms` option and per base command, for the PRE-GRASP base move.  It is read from CARD (runs/end_error_card.py writes it; core/results.BASE_END_ERROR_CARD; None = not measured):
    {"box": {"dx_m": [lo, hi], ...}, "n": int, ..., "per": {"<arms>/<cmd:g>": {"box": {...}, "valid": bool, "U_kinds": [...], "covered": {"n_segments_max", "line_m_max", "turn_deg_max"}, "n": int, ...}}}
    (dx, dy = the measured end position minus the commanded one, world frame; dyaw = measured minus commanded yaw).  With `arms` and `cmd` given the per-key box is used; a key that is absent, invalid
    (a U other than route_unfinished) or does not cover the plan's route (more segments / longer line / larger turn than any measured run) fails closed.  A card without "per" (test fixtures) = its top-level box.
A missing / unreadable / malformed card makes every row FAIL CLOSED with reason "missing_card" (never an admission, never a default box).
Labels (AGENTS.md bounds rule): the box = MEASURED (CARD); the sweeps and the hold report = MODEL (GJK on the compiled scene, nyu_hold.solve); the corner enumeration = sampled (n = 9, the nominal pose + 8 corners; the
clearance is not proven between corners); the unloaded tip row = MODEL point-mass ZMP with the MEASURED acceleration box of the UNLOADED base card (nero/results/base_card_unloaded_2026-11-22/CARD.json,
per `arms`, per command; max over n, sampled).  No card entry = the row is MISSING (fail closed); there is no substitute.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from world_model.v2.checks import rule1 as R1
from world_model.v2.checks.row import Row, missing
from world_model.v2.core import registry as RG
from world_model.v2.core import results as RES
from world_model.v2.core import types as TY
from world_model.v2.core.card import read_card
from world_model.v2.backends import base_route as BR

CARD = RES.BASE_END_ERROR_CARD      # core/results.py: the end-pose error card (None = not measured: load_card reports missing_card)
REASON_MISSING = "missing_card"
N_CORNERS = 9             # documentation only (corners() reports len of its list); sampled enumeration: the nominal pose + the 8 corners of the (dx, dy, dyaw) box
UNLOADED_TAG = "MEASURED: core/results.BASE_UNLOADED_CARD (per arms, per command; max over n runs and stops, sampled)"


# ------------------------------------------------------------------------------------------------------------------------------ the card
def covers(covered, route):
    """"" when `route` is inside the measured family `covered` (n_segments_max, line_m_max, turn_deg_max), else the reason.  Same rule as nero/base/end_error_card.covers (a test keeps the copies equal)."""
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


def _box_of(b):
    box = {k: (float(b[k][0]), float(b[k][1])) for k in ("dx_m", "dy_m", "dyaw_deg")}
    if any(lo > hi or not (math.isfinite(lo) and math.isfinite(hi)) for lo, hi in box.values()):
        raise ValueError("empty or non-finite interval")
    return box


def load_card(path=None, arms=None, cmd=None, route=None):
    """-> (box, card, why).  box = dict(dx_m=(lo, hi), dy_m=(lo, hi), dyaw_deg=(lo, hi)) or None; why = "" when read, else the reason it is missing (the rows then refuse with REASON_MISSING).
    A card with "per" and an `arms` given: the box of key "<arms>/<cmd:g>" (must exist, be valid and, when `route` is given, cover it); otherwise the top-level box."""
    if path is None and CARD is None:
        return None, None, f"{REASON_MISSING}: no base end-pose error card measured (core/results.BASE_END_ERROR_CARD is None); the box is MEASURED (USER 11-20) and not measured yet"
    p = Path(path) if path is not None else Path(CARD)
    try:
        card = read_card(p)
    except (OSError, ValueError) as e:
        return None, None, f"{REASON_MISSING}: base end-pose error card {p} not readable ({e.__class__.__name__}); the box is MEASURED (USER 11-20) and not measured yet"
    try:
        if isinstance(card.get("per"), dict) and arms is not None:
            key = f"{arms}/{cmd:g}"
            e = card["per"].get(key)
            if e is None:
                return None, card, f"{REASON_MISSING}: no box measured for {key}"
            if not e.get("valid"):
                return None, card, f"{REASON_MISSING}: {key} invalid (U kinds {e.get('U_kinds')})"
            if route is not None:
                why, _note = BR.card_covers(e["covered"], route)          # segment count relaxed under BR.CARD_SEGMENTS_ANY (ASSUMED, USER 11-24 "Segments ASSUMED, ranges card"); line / turn bind
                if why:
                    return None, card, BR.outside_family_reason(why)
            return _box_of(e["box"]), card, ""
        return _box_of(card["box"]), card, ""
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as e:
        return None, card, f"{REASON_MISSING}: base end-pose error card {p} malformed ({e!r}); expected box.dx_m / dy_m / dyaw_deg = [lo, hi]"


def corners(box):
    """[(dx, dy, dyaw_deg)]: the nominal pose first, then the 8 corners of the box (duplicates removed)."""
    out = [(0.0, 0.0, 0.0)]
    for c in itertools.product(box["dx_m"], box["dy_m"], box["dyaw_deg"]):
        if c not in out:
            out.append(tuple(float(v) for v in c))
    return out


# ------------------------------------------------------------------------------------------------------------------------------ helpers
def _wp(plan):
    return getattr(plan, "wp", plan)


def _row(row: Row, **extra):
    d = R1.row_to_dict(row)
    d.update(extra)
    return d


def _task(task, world):
    if task is not None:
        return task
    raise ValueError("grasp_rows: task (the full task name, e.g. box_bookcase) is required")


def _fail(name, why, reason, **worst):
    return _row(Row(name, False, margin=None, guarantee="missing" if reason == REASON_MISSING else "refuted", worst=dict(reason=reason, **worst),
                    assumptions=dict(model="MODEL"), why=why))


# ------------------------------------------------------------------------------------------------------------------------------ pre-grasp base drive
def _tip_unloaded(task, q_arm, cmd, arms="tucked", card_path=None):
    from world_model.v2.backends import base_tip_model as BT
    from world_model.v2.checks import base_tip as T
    acc = BT.accels_unloaded(cmd, arms, card_path)
    if acc is None:
        return missing("pre_base_tip_unloaded", f"{REASON_MISSING}: unloaded base card {card_path or RES.BASE_UNLOADED_CARD} has no valid entry for arms={arms} command={cmd:g}")
    mm = BT.mass_model(task, q=q_arm, with_object=False)
    zero = SimpleNamespace(m_lo=0.0, m_hi=0.0, P=np.zeros((1, 3)))                # no load: the object stays on counter 1
    row = T.tip_row(mm, zero, BT.polygons(task), acc, name="pre_base_tip_unloaded")
    row.assumptions = dict(row.assumptions, unloaded_accel=UNLOADED_TAG)
    return row


def pre_base_rows(world, plan, task=None, backend=None, tip=True, unloaded_card_path=None, planner="closed_chain"):
    """rows of the base_move before the grasp (see the module doc).  [] when the plan has no pre-grasp base_move.  A planner refusal (grasp unreachable, route out of range, sweep below
    the clearance) is a FAILING row with the refusal's reason and evidence, never an exception."""
    wp = _wp(plan)
    if wp is None or not wp.pre_base:
        return []
    task = _task(task, world)
    route, cmd, arms = wp.pre_base[0]
    CCP, AP = RG.planner_module(planner), RG.planner_module("approach")       # the caller's planner (name or module) and its approach planner
    rows = []
    try:
        wpl = CCP.planning_world(world, wp)
        inp = CCP.inputs_for_world(task, world, wp)
        ap = AP.approach_for(inp)                                                    # the planner's own approach (claw opening, q_pre, travel); a refusal is evidence below
        q_arm = ap.q_arm(arms)
    except TY.PlanRefused as e:
        return [_fail("pre_base_sweep", f"the planning world / hold pose of the plan: {e}", e.info.get("reason", "plan_refused"), **{k: v for k, v in e.info.items() if k != "reason"})]
    try:
        info = BR.check_pre(wpl, wp, backend, q_arm=q_arm, claw_frac=ap.claw_open)
        mg = float(info["sweep_min_dist_m"]) - (info["clearance_min_m"] + info["tracking_margin_m"])
        rows.append(_row(Row("pre_base_sweep", True, margin=mg, unit="m", guarantee="sampled", n=int(info["n_poses"]), worst=info["sweep_worst"],
                             assumptions=dict(model="MODEL kinematic sweep (convex-hull GJK) of the route with the arms at the plan's `arms` pose, the crate a static obstacle, claws at the approach's opening",
                                              arms=arms, claw_open=ap.claw_open, sampling=info["sampling"], tracking_margin=info["tracking_margin_tag"]))))
    except TY.PlanRefused as e:
        rows.append(_fail("pre_base_sweep", str(e), e.info.get("reason", "base_sweep_pre"), dist_m=e.info.get("dist_m"), pair=e.info.get("pair"), segment=e.info.get("segment")))
    if tip:
        try:
            rows.append(_row(_tip_unloaded(task, q_arm, cmd, arms, unloaded_card_path)))
        except Exception as e:                                                       # a crashed row is missing, never an admission
            rows.append(_row(missing("pre_base_tip_unloaded", f"unloaded tip row crashed: {e!r}"[:300])))
    return rows


# ------------------------------------------------------------------------------------------------------------------------------ grasp
def _hold_report(be, NH, world, grasp, base_pose):
    """nyu_hold.hold_report of a sim world; a SET backend (it has `hold_report`, G2) answers the worst over its members instead (same keyword signature, guarantee sampled).  Truth: NH, unchanged."""
    f = getattr(be, "hold_report", None)
    if callable(f):
        return f(world, grasp=grasp, base_pose=base_pose)
    return NH.hold_report(world, grasp=grasp, base_pose=base_pose)


CAPTURE_MARGIN_M = 0.005     # ASSUMED (raised 11-20, G2): the open claws must clear the crate's tab at every member of the set by this much, so the tab is inside the jaw opening
CAPTURE_TAG = ("ASSUMED 5 mm (G2, raised 11-20): clearance of every claw geom vs the crate (the tab it is to grasp) at full opening, arms at the PLANNED hold, for every member of the set; "
               "MODEL geometry (convex-hull GJK on the member's own compiled scene); sampled over the members (the pose / size corners), not proven between them")


def grasp_capture(be, wpl, grasp, claw_frac=1.0):
    """the `grasp_capture` row (G2).  The claws close at the PLANNED hold, but the crate may sit anywhere in the measured set: for every member of the set (be.members(wpl): the planning point, the
    size corners and the pose corners) the arms are placed at the planned hold q (be.hold_q(wpl, grasp), the point world's), both claws are OPENED fully (claw_frac), the member's crate stands as an
    obstacle and the minimum claw-geom-vs-crate distance is read (base_sweep.sweep, load_rides=False, pairs restricted to claw vs a non-world body).  margin = that minimum - CAPTURE_MARGIN_M (>= 0:
    the tab lies inside the opening with the margin on each side).  Returns None when the backend has no `members` (the truth backend: the crate is where the planner put it)."""
    mf = getattr(be, "members", None)
    if not callable(mf):
        return None
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.robots.nero_arm import clearance as CL
    q = be.hold_q(wpl, grasp)
    worst, wm, n = math.inf, None, 0

    def claw_vs_body(m, g1, g2):                       # keep a claw geom vs a geom of a non-world body (the crate / tabs); everything else is another row's
        return not (CL._is_grip(m, g1) and int(m.geom_bodyid[g2]) != 0)

    for i, mw in enumerate(mf(wpl)):
        r = BSW.sweep(mw, [(0, *BSW.start_pose(mw))], q_hold=q, load_rides=False, claw_frac=claw_frac, clearance_min=CAPTURE_MARGIN_M, skip_pair=claw_vs_body)
        if r["min_dist"] < worst:
            worst, wm = float(r["min_dist"]), dict(member=i, pair=r["worst"].get("pair"), dist_m=float(r["min_dist"]))
        n += 1
    mg = worst - CAPTURE_MARGIN_M
    return _row(Row("grasp_capture", mg >= 0.0, margin=float(mg), unit="m", guarantee="sampled", n=n, worst=wm,
                    assumptions=dict(model=CAPTURE_TAG, capture_margin_m=CAPTURE_MARGIN_M, claw_frac=claw_frac, n_members=n),
                    why="" if mg >= 0.0 else f"member {wm['member']}: {wm['pair']} at {wm['dist_m'] * 1e3:.1f} mm with the claws open (need >= {CAPTURE_MARGIN_M * 1e3:.1f} mm)"))


def _own_tab_pair(m, g1, g2):
    """skip_pair of the final leg: claw of side s vs its own tab only (the planner's rule, planners/approach.own_tab_pair, the one source)."""
    return RG.planner_module("approach").own_tab_pair(m, g1, g2)


def _shifted_sweep(be, wpl, Q, p_nom, ex, load_rides, claw, skip_pair=None, clearance_min=None, pair_margin=None):
    """the arm samples Q = {side: (N, 7)} swept at the base pose p_nom + (ex, ey, eyaw deg); claws at opening fraction `claw`.  load_rides is False for every leg (11-20 plan correction 7: before the
    grasp the crate is a static obstacle; its contact with its own start support is not a pair)."""
    p = (p_nom[0] + ex[0], p_nom[1] + ex[1], p_nom[2] + math.radians(ex[2]))
    N = Q["left"].shape[0]
    qs = [{s: Q[s][i] for s in Q} for i in range(N)]
    return be.sweep(wpl, [(i, *p) for i in range(N)], q_per_pose=qs, load_rides=load_rides, claw_frac=claw,
                    clearance_min=float(getattr(be, "CLEARANCE_MIN", 0.005)) if clearance_min is None else float(clearance_min), skip_pair=skip_pair,
                    **({} if pair_margin is None else dict(pair_margin=pair_margin)))


def grasp_rows(world, plan, base_box=None, task=None, backend=None, card_path=None, arm_track_card_path=None, arm_margin=None, planner="closed_chain"):
    """rows of the approach and the hold for every base pose in the end-pose error box (module doc).  base_box None = read CARD; a missing / malformed card -> rows that FAIL CLOSED with
    reason "missing_card".  [] when the plan has no grasp step."""
    wp = _wp(plan)
    if wp is None or not wp.grasp:
        return []
    task = _task(task, world)
    box_tag = "MEASURED (USER 11-20): core/results.BASE_END_ERROR_CARD (base end-pose error box); the format is ASSUMED"
    if base_box is None and not wp.pre_base:
        # MODEL (USER 11-21): the card is the end-pose error of a DRIVE; no pre-grasp drive -> no drive error, the base pose is the scene pose (sim truth)
        base_box = dict(dx_m=(0.0, 0.0), dy_m=(0.0, 0.0), dyaw_deg=(0.0, 0.0))
        box_tag = "MODEL (USER 11-21): no pre-grasp base move -> nominal base pose only; the route end-pose error card applies only after a drive"
    elif base_box is None:
        key = (wp.pre_base[0][2], wp.pre_base[0][1], tuple(wp.pre_base[0][0]))
        base_box, _card, why = load_card(card_path, *key)
        if base_box is None:
            return [_fail("grasp_approach", why, REASON_MISSING), _fail("grasp_hold", why, REASON_MISSING)]
        try:
            _why, note = BR.card_covers(_card["per"][f"{key[0]}/{key[1]:g}"]["covered"], key[2]) if isinstance(_card.get("per"), dict) else ("", "")
        except (KeyError, TypeError, ValueError):
            note = ""
        if note:
            box_tag = f"{box_tag}; {note}"
    be = backend or BR.default_backend()
    CCP, AP = RG.planner_module(planner), RG.planner_module("approach")       # the caller's planner (name or module) and its approach planner
    from world_model.v2.backends.carry import nyu_hold as NH
    clr = float(getattr(be, "CLEARANCE_MIN", 0.005))
    from world_model.v2.robots.nero_arm import arm_track_card as ATC
    if arm_margin is not None:                                       # explicit scalar margins per leg (tests; the measurement sweep that PRODUCES the card runs with zeros)
        mrg, atc_src, atc_why = dict(arm_margin), "explicit arm_margin (not a card)", ""
        fns = {leg: ATC.const_pair_margin(mrg.get(leg, mrg.get("all", 0.0))) for leg in ATC.LEGS}
    else:
        atc, atc_why = ATC.load(arm_track_card_path)
        fns = {leg: ATC.pair_margin(atc, leg) for leg in ATC.LEGS} if atc is not None else None
        mrg = {leg: fns[leg][1] for leg in ATC.LEGS} if fns is not None else None
        atc_src = str(arm_track_card_path or ATC.ARM_TRACK_CARD)
    try:
        wpl = CCP.planning_world(world, wp)
        inp = CCP.inputs_for_world(task, world, wp)
        ap = AP.approach_for(inp)
    except TY.PlanRefused as e:
        w = {k: v for k, v in e.info.items() if k != "reason"}
        return [_fail("grasp_approach", f"the grasp of the plan at the commanded base pose: {e}", e.info.get("reason", "plan_refused"), **w),
                _fail("grasp_hold", f"the grasp of the plan at the commanded base pose: {e}", e.info.get("reason", "plan_refused"), **w)]
    arms = wp.pre_base[0][2] if wp.pre_base else "tucked"
    p_nom = tuple(be.start_pose(wpl))
    cs = corners(base_box)
    g = wp.grasp[0]
    grasp = TY.GraspSpec(str(g[0]), None if g[1] is None else int(g[1]), float(g[2]))

    def samples(pc):                                                 # the planner's timed leg, thinned to <= JP_STEP_RAD joint steps
        ix = AP._stride_idx(pc.q)
        return {s_: pc.q[s_][ix] for s_ in pc.q}
    legs = {"final": (samples(ap.final), _own_tab_pair)}             # the last leg: only claw-vs-own-tab is exempt
    if ap.to_pre is not None and not (arms == "pregrasp" and wp.pre_base):     # with arms = pregrasp the travel leg ran during the drive (pre_base_sweep)
        legs["to_pre"] = (samples(ap.to_pre), None)
    worst_a, worst_h, fail_a, fail_h = math.inf, math.inf, None, None
    for ex in cs:
        for nm, (Q, skip) in (legs.items() if mrg is not None else ()):
            fn, mx = fns["travel" if nm == "to_pre" else "final"]
            parts = [(Q, fn)]
            if nm == "final" and mx > 0.0 and Q["left"].shape[0] > 1:            # the last sample is the hold: no margin (grasp_hold row + the executor's servo tolerance)
                parts = [({s_: Q[s_][:-1] for s_ in Q}, fn), ({s_: Q[s_][-1:] for s_ in Q}, None)]
            for Qp, pm in parts:
                r = _shifted_sweep(be, wpl, Qp, p_nom, ex, False, ap.claw_open, skip, clearance_min=clr, pair_margin=pm)
                if r["min_dist"] - clr < worst_a:       # min_dist already has each pair's measured arm deviation subtracted (sweep pair_margin)
                    worst_a, wa = r["min_dist"] - clr, dict(corner=list(ex), leg=nm, group=r["worst"]["group"], pair=r["worst"]["pair"], dist_m=float(r["min_dist"]), threshold_m=float(clr),
                                                            arm_margin_m=(0.0 if pm is None else float(pm(r["worst"]["pair"][0]))))
        dp = tuple(float(v) for v in getattr(wpl, "base_dpose", (0.0, 0.0, 0.0)))
        rep = _hold_report(be, NH, world, grasp, (dp[0] + ex[0], dp[1] + ex[1], dp[2] + ex[2]))
        hm = (rep["clear_min_m"] - clr) if (rep["ok"] and rep["clear_min_m"] is not None) else -1.0
        if not rep["ok"]:
            hm = -1.0
        if hm < worst_h:
            worst_h, wh = hm, dict(corner=list(ex), ok=bool(rep["ok"]), clear_min_m=rep["clear_min_m"], pair=rep["pair"], evidence=rep["evidence"])
    box = {k: list(v) for k, v in base_box.items()}
    asm = dict(box=box, box_tag=box_tag, corners=cs, n_corners=len(cs),
               model="MODEL: kinematic sweep (convex-hull GJK) at each corner base pose, claws at the approach's opening (Approach.claw_open); nyu_hold.hold_report re-solved at the shifted base (hold + lift clearance incl. the jaws vs the crate body)",
               clearance_min_m=clr, clearance_tag="ASSUMED 5 mm (nero/clearance.py)", guarantee_note=(f"sampled at n = {len(cs)} base poses (nominal + corners); not proven between corners" if len(cs) > 1 else "n = 1 pose (the nominal scene pose; no drive, no drive error)"))
    asm_a = dict(asm, arm_track=dict(margins_m=mrg, tag="MEASURED " + ("world_model/v2/nero/results/arm_track_2026-11-21 (max over n grasps, see the card)" if arm_margin is None else "n/a: explicit margins"), source=atc_src,
                                     rule="per geom, MEASURED: a pair (arm geom g, world geom) on a leg must clear by CLEARANCE_MIN + per_geom[leg][g].max_m (a geom absent from the card: the card's overall max of the leg); the final leg's last sample (the hold) at CLEARANCE_MIN",
                                     max_margin_m_used=(None if mrg is None else max(mrg.values()))))
    if mrg is None:                                                  # no arm path-tracking card: the approach row fails closed (the hold row does not use it)
        ra = _fail("grasp_approach", atc_why, REASON_MISSING)
        wa = None
    else:
        ra = _row(Row("grasp_approach", worst_a >= 0.0, margin=float(worst_a), unit="m", guarantee="sampled", n=len(cs), worst=wa, assumptions=asm_a,
                      why="" if worst_a >= 0.0 else f"approach leg {wa['leg']} at base error {wa['corner']}: {wa['pair'][0]} vs {wa['pair'][1]} at {(wa['dist_m'] + wa['arm_margin_m']) * 1e3:.1f} mm (need >= {(clr + wa['arm_margin_m']) * 1e3:.1f} mm = {clr * 1e3:.1f} + that geom's arm path deviation {wa['arm_margin_m'] * 1e3:.1f})"))
    rows = [ra,
            _row(Row("grasp_hold", worst_h >= 0.0, margin=float(worst_h), unit="m", guarantee="sampled", n=len(cs), worst=wh, assumptions=asm,
                     why="" if worst_h >= 0.0 else (f"no hold pose at base error {wh['corner']}: {wh['evidence']}" if not wh["ok"] else
                                                    f"hold clearance {wh['clear_min_m'] * 1e3:.1f} mm at base error {wh['corner']} (need >= {clr * 1e3:.1f} mm)")))]
    cap = grasp_capture(be, wpl, grasp)                                              # set backends only (G2); None for the truth backend
    if cap is not None:
        rows.append(cap)
    return rows


# ------------------------------------------------------------------------------------------------------------------------------ Rule 1 shaped records
def _rec(task, ix, seg, rows, base=None, planner="closed_chain"):
    ok = bool(rows) and all(r["ok"] for r in rows)
    ws = [r["guarantee"] for r in rows]
    g = "refuted" if any(x == "refuted" for x in ws) else ("missing" if (not rows or any(x == "missing" for x in ws)) else ("sampled" if "sampled" in ws else "proof"))
    bad = [r for r in rows if not r["ok"]]
    rec = dict(base or {}, task=task, step=ix, seg=seg, rows=rows, admitted=ok, guarantee=g, program=None, planner=planner if isinstance(planner, str) else planner.NAME)
    if not ok:
        rec["refusal"] = "; ".join(f"{r['name']}: {r['why']}" for r in bad) if bad else f"no row evaluated for the {seg} step"
        rec["refusal_tag"] = ("MISSING:" if g == "missing" else "REFUTED:") + ",".join(r["name"] for r in bad)
    return rec


def pre_records(world, plan, base_box=None, task=None, backend=None, card_path=None, theta_0=None, unloaded_card_path=None, arm_track_card_path=None, arm_margin=None,
                planner="closed_chain"):
    """Rule 1 shaped step records of the pre-grasp phase over Theta_0 (the pre-grasp phase happens BEFORE the probe, so the object's contents are the whole prior: the rows here do not depend on them
    except through the unloaded tip row, which has no load).  Steps: index 0 `pre_base_move` (only when the plan has one), then `grasp`: the step indices are the proposer's (steps_of).  Each record: dict(step,
    seg, admitted, rows [row dicts: name, ok, margin, unit, guarantee, n, worst, assumptions, why], guarantee, refusal, refusal_tag, ...).  Never raises for a planner refusal."""
    wp = _wp(plan)
    task = _task(task, world)
    recs = []
    if wp is None or not wp.grasp:
        return recs
    base = dict(theta_0=theta_0)
    ix = 0
    if wp.pre_base:
        recs.append(_rec(task, ix, "pre_base_move", pre_base_rows(world, plan, task, backend, unloaded_card_path=unloaded_card_path, planner=planner), base, planner))
        ix += 1
    recs.append(_rec(task, ix, "grasp", grasp_rows(world, plan, base_box, task, backend, card_path, arm_track_card_path, arm_margin, planner=planner), base, planner))
    return recs
