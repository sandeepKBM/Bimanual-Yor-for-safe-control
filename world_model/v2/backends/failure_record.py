"""backends/failure_record.py -- the typed, code-computed failure record of a plan rejection or a run stop (actor-critic S1, 2026-12-15).  SIMULATION ONLY.

record_from(exc_or_rejection, plan, gw, task)  -> record dict (contract /data/local/ss5772/box_stand_work/actor_critic_contract.md, CONTRACT_VERSION 1)
record_from_run(rec, plan, gw, task)           -> the same dict for a run that did not deliver (stage pre_grasp_rows | admission | run)

Nobody guesses: every number comes from the checker that refused (HPP server failure information, the compile reasons, the admission rows) and carries a tag.
  version, stage, part, kind, summary, plan_field, evidence {name: {value, unit, tag}}, raw (the original reason strings, verbatim), config (18-vector for renders, optional).
An unknown case is kind "other" with the raw text kept.  The functions never raise: an internal error is itself a record (kind "other", evidence.record_error).

The input is duck-typed (no import of proposer/, which sits above backends/): a PlanRejected-like object (.stage, .reasons; its __cause__ chain holds the core.types.PlanRefused with
.info), a PlanRefused, or a dict(stage, reasons).  The HPP failure information rides in PlanRefused.info["refused_info"] (planners/hpp/server.py Refused info, planners/hpp_planner.py).

Tags: SAMPLED = a number from n sampled configurations / poses; MODEL = derived by a checker's formula; MEASURED = read from a measured card; ASSUMED = a number we chose (listed below).
"""
from __future__ import annotations

import json
import re

from world_model.v2.core.types import PlanRefused

VERSION = 1                                  # = CONTRACT_VERSION of actor_critic_contract.md
STAGES = ("schema", "compile", "planner", "pre_grasp_rows", "admission", "run")
KINDS = ("ik_unreachable", "joint_limit", "start_in_collision", "goal_in_collision", "no_path_timeout", "no_path_blocked", "closed_chain_jump", "clearance_below_min", "card_out_of_range",
         "tip_margin", "claw_load", "torque", "tilt", "release_blocked", "stop_during_run", "schema", "other")
PARTS = ("G0", "G1", "G2", "P1", "P2", "P3")
BLOCKED_VALID_FRAC_MAX = 0.95                # ASSUMED (2026-12-15): a no_path whose straight joint line start -> goal is valid on LESS than this fraction of its sampled configs is tagged no_path_blocked, else no_path_timeout
RAW_MAX = 6                                  # ASSUMED: reason strings kept in `raw` (the same cap as the loop's rejected_attempts)
RAW_CHARS = 1500                             # ASSUMED: characters kept per raw reason string
ASSUMPTIONS = (f"BLOCKED_VALID_FRAC_MAX={BLOCKED_VALID_FRAC_MAX} ASSUMED (no_path_blocked vs no_path_timeout)", "straight-line probe: planners/hpp/server.PROBE_N = 101 samples, PROBE_PAIRS_MAX = 6 pairs, ASSUMED",
               f"RAW_MAX={RAW_MAX}, RAW_CHARS={RAW_CHARS} ASSUMED (record size)")
PARTS_PLAN_FIELDS_NOTE = ("no field of this plan is traced to this part: the HPP problem takes the goal pose and goal support the plan states and, for the grasp parts G0..G2, the plan's grasp choices; "
                          "the lift dz and the claw tilt (pitch_deg, solved by HPP) are not in it; P1 only starts from the grasp configuration those choices set")   # MODEL
GRASP_FIELDS_NOTE = ("the plan's grasp choices enter the HPP problem of this part (proposer/compile.grasp_plan_of -> backends/hpp_problem.build_problem(grasp_plan=)): the end of the pre-grasp base_move route "
                     "is guess 0 of the grasp base draws, the others are drawn in hpp_problem.GRASP_BASE_REGION around it (its half-widths, ASSUMED); side = which claw takes which tab; roll_deg = the jaw sign; "
                     "a plan with no pre-grasp base_move leaves the base to HPP; the claw tilt (pitch_deg) is solved by HPP and is not a plan field of this part")   # MODEL


def _ev(value, unit="", tag="MODEL"):
    return dict(value=value, unit=unit, tag=tag)


def _r(x, nd=4):
    return round(float(x), nd) if isinstance(x, (int, float)) and x == x else x


# ------------------------------------------------------------------------------------------------------------------------------ plan helpers
def _steps(plan):
    """[(index, skill, args)] of a plan dict (reply format: steps[i] = {skill, args, why}; a TaskPlan.to_dict step = {call: {skill, args}})."""
    out = []
    for i, st in enumerate((plan or {}).get("steps") or []) if isinstance(plan, dict) else []:
        if not isinstance(st, dict):
            continue
        c = st.get("call") if isinstance(st.get("call"), dict) else st
        out.append((i, c.get("skill"), c.get("args") or {}))
    return out


def _fields_of_part(part, plan):
    """plan field paths a failing HPP part traces to (PARTS_PLAN_FIELDS_NOTE): G0, G1, G2 -> the pre-grasp base_move route (the base pose at the grasp), the grasp side and roll_deg (GRASP_FIELDS_NOTE);
    P2 -> every base_move route, or the move steps of a fixed-base plan; P3 -> the place support + the route; P1 none."""
    st = _steps(plan)
    routes = [f"steps[{i}].args.route" for i, sk, a in st if sk == "base_move"]
    moves = [f"steps[{i}].args" for i, sk, a in st if sk == "move"]
    place = [f"steps[{i}].args.support" for i, sk, a in st if sk == "place"]
    if part == "P2":
        return routes or moves
    if part == "P3":
        return place + routes
    if part in ("G0", "G1", "G2"):                  # the grasp parts: the pre-grasp base pose (route end), the claw-to-tab assignment, the jaw sign (GRASP_FIELDS_NOTE)
        gi = next((i for i, sk, a in st if sk == "grasp"), None)
        pre = [f"steps[{i}].args.route" for i, sk, a in st if sk == "base_move" and "arms" in a and (gi is None or i < gi)]      # the pre-grasp base_move: before the grasp step, with the `arms` argument
        return pre + [f"steps[{i}].args.{k}" for i, sk, a in st if sk == "grasp" for k in ("side", "roll_deg")]
    return []


def _grasp_fields(plan):
    return [f"steps[{i}].args.{k}" for i, sk, a in _steps(plan) if sk == "grasp" for k in ("side", "roll_deg")]


def _clean(name):
    """an HPP geometry name -> robot link / scene part: 'robot/left_arm_gripper_base_0' -> 'left_arm_gripper_base'; 'env/counter_part1_0' -> 'env/counter_part1'; 'crate/obj_6' -> 'crate/obj_6'."""
    n = str(name)
    if n.startswith("robot/"):
        return re.sub(r"_\d+$", "", n[len("robot/"):])
    return n if n.startswith("crate/") else re.sub(r"_\d+$", "", n)


def _pairs(rows):
    """[[a, b, distance]] (HPP names) -> [[robot_link, scene_part, distance_m]] (cleaned, the robot name first; None distance kept)."""
    out = []
    for r in rows or []:
        a, b = str(r[0]), str(r[1])
        d = r[2] if len(r) > 2 else None
        if not a.startswith("robot/") and b.startswith("robot/"):
            a, b = b, a
        out.append([_clean(a), _clean(b), None if d is None else _r(d, 5)])
    return out


def _raw(stage_reasons):
    return [str(x)[:RAW_CHARS] for x in list(stage_reasons or [])][:RAW_MAX]


def _chain_refusal(e):
    seen = set()
    while e is not None and id(e) not in seen:
        if isinstance(e, PlanRefused):
            return e
        seen.add(id(e))
        e = getattr(e, "__cause__", None) or getattr(e, "__context__", None)
    return None


_JUMP = re.compile(r"jumps between waypoints (\d+) and (\d+) \(max arm joint change ([\d.]+) rad vs median spacing ([\d.]+)")
_HPP = re.compile(r"hpp: (\w+) in (\w*): (.*)")
_SOLVE = re.compile(r"solve ([\d.]+) s, budget ([\d.]+) s")


def _ref_from_text(reasons):
    """a PlanRefused rebuilt from the reason strings of a rejection that lost its exception (a saved record, a dict(stage, reasons)); None when they name no planner reason.
    Only what the strings state is rebuilt (reason=, part=, the jump numbers, the server reason and part, solve / budget seconds); no probe data exists in a string."""
    text = " | ".join(reasons)
    rs = re.search(r"\breason=(\w+)", text)
    if not rs:
        return None
    reason = rs.group(1)
    pm = re.search(r"\bpart=(\w+)", text)
    info = dict(reason=reason, part=pm.group(1) if pm else None)
    j = _JUMP.search(text)
    if j:
        info["detail"] = dict(index=int(j.group(1)), max_dq=float(j.group(3)), median=float(j.group(4)))
    h = _HPP.search(text)
    if h:
        info.update(server_reason=h.group(1), part=h.group(2) or info["part"], detail=h.group(3))
        sv = _SOLVE.search(h.group(3))
        if sv:
            info["refused_info"] = dict(solve_s=float(sv.group(1)), budget_s=float(sv.group(2)))
    return PlanRefused(reasons[0] if reasons else reason, **info)


def _unpack(x):
    """-> (stage, reasons, PlanRefused or None)."""
    if isinstance(x, dict):
        reasons = [str(r) for r in x.get("reasons") or []]
        return str(x.get("stage") or "planner"), reasons, _ref_from_text(reasons) if x.get("stage") in ("planner", "compile") else None
    ref = _chain_refusal(x)
    stage = getattr(x, "stage", None)
    reasons = [str(r) for r in (getattr(x, "reasons", None) or [str(x)])]
    if ref is None and stage in ("planner", "compile"):
        ref = _ref_from_text(reasons)
    return str(stage or "planner"), reasons, ref


# ------------------------------------------------------------------------------------------------------------------------------ kind builders
def _joint_margin(ri):
    jm = (ri or {}).get("joint_margin") or {}
    return {s: _r(v[0]) for s, v in jm.items() if isinstance(v, (list, tuple)) and v}


def _collision_evidence(ev, ri, pairs, key="colliding_pairs"):
    if pairs:
        ev[key] = _ev(_pairs(pairs), "[robot link, scene part, distance m; coal distance, negative = penetration, None = not computed]", "SAMPLED")
    jm = _joint_margin(ri)
    if jm:
        ev["joint_margin_rad"] = _ev(jm, "rad", "MODEL")


def _first_pair_text(pairs):
    p = _pairs(pairs[:1])
    if not p:
        return ""
    d = p[0][2]
    return f"{p[0][0]} vs {p[0][1]}" + ("" if d is None else f" ({d:g} m)")


def _no_path(rec, ref, plan):
    info = ref.info
    ri = info.get("refused_info") or {}
    part = info.get("part") or None
    detail = str(info.get("detail") or "")
    ev = rec["evidence"]
    which = ri.get("which")
    if which in ("start", "goal") or re.search(r"(start|goal) config invalid", detail):
        which = which or re.search(r"(start|goal) config invalid", detail).group(1)
        pairs = ri.get("pairs") or []
        jm = _joint_margin(ri)
        if pairs:
            rec["kind"] = f"{which}_in_collision"
            _collision_evidence(ev, ri, pairs)
            rec["summary"] = f"{part}: the {which} configuration of the part is in collision: {_first_pair_text(pairs)}"
        elif jm and min(jm.values()) <= 0.0:
            rec["kind"] = "joint_limit"
            _collision_evidence(ev, ri, [])
            rec["summary"] = f"{part}: the {which} configuration of the part violates a joint limit (smallest margin {min(jm.values())} rad)"
        else:
            rec["kind"] = f"{which}_in_collision"
            rec["summary"] = f"{part}: the {which} configuration of the part is invalid ({str(ri.get('report') or detail)[:120]})"
        return
    probe = ri.get("probe") or {}
    workers = info.get("workers") or []
    n_seeds = max(1, len(workers))
    if "solve_s" in ri:
        ev["solve_s"] = _ev(_r(ri["solve_s"], 1), "s", "MEASURED")
        ev["budget_s"] = _ev(_r(ri.get("budget_s"), 1), "s", "MODEL")
    ev["n_hpp_seeds_tried"] = _ev(n_seeds, "seeds", "MEASURED")
    if probe.get("applicable"):
        vf = float(probe["valid_frac"])
        n = int(probe["n"])
        ev["straight_line_valid_frac"] = _ev(_r(vf), "fraction", "SAMPLED")
        ev["n_samples"] = _ev(n, "configs", "SAMPLED")
        ev["last_valid_index"] = _ev(int(round(float(probe["last_valid_u"]) * (n - 1))), f"of {n} samples on the straight line", "SAMPLED")
        fi = probe.get("first_invalid") or {}
        _collision_evidence(ev, fi, fi.get("pairs") or [])
        if probe.get("pairs"):
            ev["colliding_pair_sample_counts"] = _ev([[_clean(a), _clean(b), c] for a, b, c in probe["pairs"]], "[robot link, scene part, samples in collision]", "SAMPLED")
        blocked = vf < BLOCKED_VALID_FRAC_MAX
        rec["kind"] = "no_path_blocked" if blocked else "no_path_timeout"
        ev["classification"] = _ev(f"straight_line_valid_frac {_r(vf)} {'<' if blocked else '>='} {BLOCKED_VALID_FRAC_MAX}", "", "ASSUMED")
        what = (f"the straight joint line start->goal is valid on {_r(vf)} of {n} samples and first collides at sample {int(round(float(probe['first_invalid_u']) * (n - 1)))}"
                + (f" ({_first_pair_text(fi.get('pairs') or [])})" if fi.get("pairs") else "") + "; the route is probably blocked (sampled heuristic)") if blocked else \
               (f"the straight joint line start->goal is valid on {_r(vf)} of {n} samples, so no blockage is shown; the planner ran out of time (sampled heuristic)")
    else:
        rec["kind"] = "no_path_timeout"
        ev["classification"] = _ev(str(probe.get("why") or "no straight-line probe in this record"), "", "ASSUMED")
        what = "whether the route is blocked is not decided: " + str(probe.get("why") or "no straight-line probe in this record")
    t = f"{_r(ri['solve_s'], 1):g} s of a {_r(ri.get('budget_s'), 1):g} s budget" if "solve_s" in ri and ri.get("budget_s") is not None else "its time budget"
    rec["summary"] = f"{part}: no path found in {t}, {n_seeds} HPP seed(s) tried; {what}"


def _stats_violation(rec, ref):
    ri = ref.info.get("refused_info") or {}
    part = ref.info.get("part")
    bad = ri.get("bad_pairs") or []
    ev = rec["evidence"]
    rec["kind"] = "clearance_below_min"
    ev["colliding_pairs"] = _ev(_pairs([[b[2][0], b[2][1], b[1]] for b in bad if b[2]]), "[robot link, scene part, clearance m; sampled coal distance]", "SAMPLED")
    if bad:
        b = bad[0]
        ev["binding_row"] = _ev(dict(name=f"{part}/{b[0]}_clearance", margin=_r(b[1]), limit=_r(b[3])), "m", "SAMPLED")
        ev["last_valid_index"] = _ev(max(int(b[4]) - 1, -1), f"sample before the worst one (n={ri.get('n_samples')})", "SAMPLED")
        ev["n_samples"] = _ev(ri.get("n_samples"), "waypoints", "SAMPLED")
        rec["summary"] = (f"{part}: the sampled clearance of class '{b[0]}' is {_r(b[1])} m at waypoint {b[4]}, below its need {_r(b[3])} m"
                          + (f" ({_first_pair_text([[b[2][0], b[2][1], b[1]]])})" if b[2] else ""))
    else:
        rec["summary"] = f"{part}: sampled clearance below its need ({str(ref.info.get('detail'))[:120]})"


def _invalid_path(rec, ref):
    ri = ref.info.get("refused_info") or {}
    part = ref.info.get("part")
    ev = rec["evidence"]
    rec["kind"] = "clearance_below_min"
    _collision_evidence(ev, ri, ri.get("pairs") or [])
    if "param_frac" in ri:
        ev["path_fraction_at_failure"] = _ev(_r(ri["param_frac"]), "fraction of the path parameter", "SAMPLED")
        ev["last_valid_index"] = _ev(_r(ri["param"]), "path parameter of the first invalid configuration", "SAMPLED")
    if "index" in ri:
        ev["last_valid_index"] = _ev(int(ri["index"]) - 1, f"of {ri.get('n_samples')} leg configurations", "SAMPLED")
    where = f" at {_r(ri['param_frac'], 3)} of the path" if "param_frac" in ri else (f" at leg config {ri['index']}" if "index" in ri else "")
    rec["summary"] = f"{part}: the planned path is invalid{where}" + (f": {_first_pair_text(ri['pairs'])}" if ri.get("pairs") else f" ({str(ri.get('report') or ref.info.get('detail'))[:120]})")


def _jump(rec, ref):
    ri = ref.info.get("refused_info") or {}
    d = ref.info.get("detail")
    part = ref.info.get("part")
    ev = rec["evidence"]
    rec["kind"] = "closed_chain_jump"
    if ri and "index" in ri:
        k, mx, med, n = int(ri["index"]), ri.get("max_change"), ri.get("median"), ri.get("n_samples")
    elif isinstance(d, dict):
        k, mx, med, n = int(d.get("index", -1)), d.get("max_dq"), d.get("median"), None
    else:
        k = mx = med = n = None
    if k is not None and k >= 0:
        ev["last_valid_index"] = _ev(k, "waypoint index before the jump", "SAMPLED")
        ev["jump_rad"] = _ev(_r(mx, 5), "rad (largest joint change between consecutive waypoints)", "SAMPLED")
        ev["median_spacing_rad"] = _ev(_r(med, 5), "rad", "SAMPLED")
        if n:
            ev["n_samples"] = _ev(int(n), "waypoints", "SAMPLED")
    rec["summary"] = (f"{part}: the planned path jumps between waypoints {k} and {k + 1} (largest joint change {_r(mx, 5)} rad vs median spacing {_r(med, 5)} rad): the closed chain is left" if k is not None and k >= 0
                      else f"{part}: the planned path jumps: the closed chain is left")


def _tilt(rec, ref):
    ri = ref.info.get("refused_info") or {}
    part = ref.info.get("part")
    ev = rec["evidence"]
    rec["kind"] = "tilt"
    if "tilt_deg" in ri:
        ev["binding_row"] = _ev(dict(name=f"{part}/crate_tilt", margin=_r(ri["limit_deg"] - ri["tilt_deg"]), limit=_r(ri["limit_deg"])), "deg", "SAMPLED")
        ev["n_samples"] = _ev(ri.get("n_samples"), "waypoints", "SAMPLED")
        ev["last_valid_index"] = _ev(int(ri.get("index", 0)) - 1, "waypoint before the worst tilt", "SAMPLED")
        rec["summary"] = f"{part}: the planned crate tilt reaches {_r(ri['tilt_deg'])} deg at waypoint {ri.get('index')}, limit {_r(ri['limit_deg'])} deg"
    elif "side" in ri:
        rng = ri.get("range_deg") or [None, None]
        ev["binding_row"] = _ev(dict(name=f"{part}/{ri['side']}_claw_tilt", margin=None, limit=rng), "deg", "SAMPLED")
        ev["claw_tilt_deg"] = _ev([_r(ri.get("tilt_min_deg")), _r(ri.get("tilt_max_deg"))], "deg [min, max over the path]", "SAMPLED")
        rec["summary"] = f"{part}: the {ri['side']} claw tilt over the path is [{_r(ri.get('tilt_min_deg'))}, {_r(ri.get('tilt_max_deg'))}] deg" + \
                         (f", range {rng}" if "grasp_tilt_deg" not in ri else f", the grasp's tilt is {_r(ri['grasp_tilt_deg'])} deg (it must stay constant)")
    else:
        rec["summary"] = f"{part}: a tilt limit is violated ({str(ref.info.get('detail'))[:140]})"


def _release(rec, ref):
    ri = ref.info.get("refused_info") or {}
    bad = ri.get("bad_pairs") or []
    rec["kind"] = "release_blocked"
    if bad:
        rec["evidence"]["colliding_pairs"] = _ev(_pairs([[b[2][0], b[2][1], b[1]] for b in bad if b[2]]), "[robot link, scene part, clearance m]", "SAMPLED")
        b = bad[0]
        rec["evidence"]["binding_row"] = _ev(dict(name=f"P3/release_{b[0]}", margin=_r(b[1]), limit=_r(b[3])), "m", "SAMPLED")
        rec["summary"] = f"P3: the claws cannot open at the placed pose: clearance of class '{b[0]}' is {_r(b[1])} m, need {_r(b[3])} m"
    else:
        rec["summary"] = f"P3: the claws cannot open at the placed pose ({str(ref.info.get('detail'))[:140]})"


def _junction(rec, ref):
    """no_junction: the sampler could not draw a configuration of the named junction; its per-draw failure counts (project / chain / invalid) say which check failed."""
    ri = ref.info.get("refused_info") or {}
    part = ref.info.get("part")
    ji = ri.get("junction_info") or {}
    fails = {"project": 0, "chain": 0, "invalid": 0}

    def walk(x):
        if isinstance(x, dict):
            f = x.get("fails")
            if isinstance(f, dict):
                for k in fails:
                    fails[k] += int(f.get(k, 0) or 0)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(ji)
    tot = sum(fails.values())
    if ji.get("timed_out"):                                    # the grasp sampler ran out of its wall clock (the part budget) before it found a junction: a timeout, not a refutation
        rec["kind"] = "no_path_timeout"
        rec["evidence"]["junction"] = _ev(dict(name=ri.get("junction"), fail_counts=fails, budget_s=ji.get("budget_s"), timed_out=True), "failed draws by check; the sampler stopped at its budget", "SAMPLED")
        rec["summary"] = f"{part}: no valid '{ri.get('junction')}' junction configuration found within the sampler's budget of {ji.get('budget_s')} s ({fails['project']} projection, {fails['chain']} chain, {fails['invalid']} invalid failures)"
        return
    rec["evidence"]["junction"] = _ev(dict(name=ri.get("junction"), fail_counts=fails), "failed draws by check (project = the closed-chain / IK projection did not converge, invalid = the projected config is in collision or at a joint limit)", "SAMPLED")
    if tot and fails["project"] >= fails["invalid"] and fails["project"] >= fails["chain"]:
        rec["kind"] = "ik_unreachable"
        why = "the constraint projection did not converge (the claws cannot be placed on the handles inside the arm's reach)"
    elif tot and fails["invalid"] > fails["project"]:
        rec["kind"] = "goal_in_collision"
        why = "the projected junction configurations were in collision or at a joint limit"
    else:
        rec["kind"] = "other"
        why = "no per-draw failure counts"
    rec["summary"] = f"{part}: no valid '{ri.get('junction')}' junction configuration found ({fails['project']} projection, {fails['chain']} chain, {fails['invalid']} invalid failures): {why}"


def _claw_crate(rec, ref):
    """claw_crate_collision (claw tilt, 2026-12-15): the junction sampler's most frequent failure was the closed claw coming nearer the crate than grasp.tilt.claw_crate_clear_m (class claw_crate)."""
    _junction(rec, ref)
    ri = ref.info.get("refused_info") or {}
    n = [0]

    def walk(x):
        if isinstance(x, dict):
            f = x.get("fails")
            if isinstance(f, dict):
                n[0] += int(f.get("claw_crate", 0) or 0)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(ri.get("junction_info"))
    rec["evidence"]["claw_crate_failed_draws"] = _ev(n[0], "failed draws by the closed-claw-vs-crate clearance", "SAMPLED")
    rec["kind"] = "goal_in_collision"
    rec["summary"] = f"{ref.info.get('part')}: the closed claw is nearer the crate than the claw-crate clearance at the sampled '{ri.get('junction')}' configurations ({n[0]} failed draws)"


def _grasp_unreachable(rec, ref, plan):
    ev = ref.info.get("evidence") or getattr(ref, "evidence", None) or {}
    e = rec["evidence"]
    rec["plan_field"] = _grasp_fields(plan)
    step = ev.get("step")
    g = ev.get("grasp") or {}
    if g:
        e["requested"] = _ev(dict(side=g.get("side"), roll_deg=g.get("roll_deg"), pitch_deg=g.get("pitch_deg")), "grasp (side, roll deg, pitch deg)", "MODEL")
    if step == "ik_joint_limit":
        rec["kind"] = "joint_limit"
        sides = ev.get("sides") or []
        e["joint_over_limit"] = _ev([[s.get("side"), s.get("joint"), _r(s.get("over_rad")), s.get("kind")] for s in sides], "[side, joint (1-based), smallest violation rad, kind]", "SAMPLED")
        s0 = next((s for s in sides if s.get("joint")), None)
        rec["summary"] = ("grasp: no IK solution inside the joint limits for " + ", ".join(str(s.get("side")) for s in sides) + (f"; the best branch of the {s0['side']} arm violates joint {s0['joint']} by {_r(s0['over_rad'])} rad" if s0 else "; no closed-form solution (out of reach)"))
        if s0 is None:
            rec["kind"] = "ik_unreachable"
    elif step in ("clearance_hold", "clearance_lift"):
        rec["kind"] = "clearance_below_min"
        pr = ev.get("pair")
        e["binding_row"] = _ev(dict(name=f"grasp/{step}", margin=_r(ev.get("clear_best_m")), limit=_r(ev.get("clear_min_required_m"))), "m", "SAMPLED")
        if pr:
            e["colliding_pairs"] = _ev([[str(pr[0]), str(pr[1]), _r(ev.get("clear_best_m"), 5)]] if isinstance(pr, (list, tuple)) and len(pr) >= 2 else [], "[robot link, scene part, clearance m]", "SAMPLED")
        rec["summary"] = f"grasp: no hold pose keeps the clearance: best {_r(ev.get('clear_best_m'))} m, need {_r(ev.get('clear_min_required_m'))} m"
    else:
        rec["kind"] = "ik_unreachable"
        rec["summary"] = f"grasp: no hold pose with both claws on the tabs ({str(ref)[:160]})"


_CARD_LINE = re.compile(r"\|line\| ([\d.]+) m > measured max ([\d.]+) m")
_CARD_TURN = re.compile(r"\|turn\| ([\d.]+) deg > measured max ([\d.]+) deg")
_CARD_SEG = re.compile(r"(\d+) segments > measured max (\d+)")


def _card(rec, plan, reasons):
    """missing_card: route outside the measured family -> card_out_of_range, with the requested value, the card's range and the route segment of the plan."""
    text = " | ".join(reasons)
    ev = rec["evidence"]
    for rx, unit, key in ((_CARD_LINE, "m", "line"), (_CARD_TURN, "deg", "turn"), (_CARD_SEG, "segments", "n_segments")):
        m = rx.search(text)
        if not m:
            continue
        req, mx = float(m.group(1)), float(m.group(2))
        rec["kind"] = "card_out_of_range"
        ev["requested"] = _ev(_r(req), unit, "MODEL")
        ev["card_range"] = _ev({f"{key}_max": _r(mx, 6)}, unit, "MEASURED")
        fields = []
        for i, sk, a in _steps(plan):
            if sk != "base_move":
                continue
            route = a.get("route") or []
            if key == "n_segments":
                if len(route) == int(req):
                    fields.append(f"steps[{i}].args.route")
                continue
            for j, seg in enumerate(route):
                if isinstance(seg, dict) and key in seg and abs(abs(float(seg[key])) - req) < 5e-7 + 1e-6 * req:
                    fields.append(f"steps[{i}].args.route[{j}].{key}")
        rec["plan_field"] = fields or [f"steps[{i}].args.route" for i, sk, a in _steps(plan) if sk == "base_move"]
        card = re.search(r"of (\S+?) \(", text)
        rec["summary"] = (f"the base route is outside the measured card{'' if not card else ' ' + card.group(1)}: |{key}| {_r(req)} {unit} > the measured maximum {_r(mx, 6)} {unit}" if key != "n_segments"
                          else f"the base route has {int(req)} segments, the measured card covers at most {int(mx)}")
        return True
    return False


_PLAN_PATH = re.compile(r"((?:steps|recoveries)\[\d+\](?:\.[A-Za-z_]+|\[\d+\])*)")
_STEP_REF = re.compile(r"\bstep (\d+)\b")


def _text_fields(reasons):
    out = []
    for r in reasons:
        for m in _PLAN_PATH.findall(str(r)):
            if m not in out:
                out.append(m)
        for m in _STEP_REF.findall(str(r)):
            p = f"steps[{m}]"
            if p not in out and not any(o.startswith(p) for o in out):
                out.append(p)
    return out


# ------------------------------------------------------------------------------------------------------------------------------ entry points
def record_from(exc_or_rejection, plan=None, gw=None, task=None) -> dict:
    """the typed failure record of a plan rejection (see the module doc).  Never raises."""
    try:
        stage, reasons, ref = _unpack(exc_or_rejection)
    except Exception as e:                                                       # an unreadable input is still a record
        return _fallback("planner", [repr(exc_or_rejection)[:RAW_CHARS]], e)
    rec = dict(version=VERSION, stage=stage if stage in STAGES else {"parse": "schema"}.get(stage, "planner"), part=None, kind="other", summary="", plan_field=[], evidence={}, raw=_raw(reasons))
    try:
        _build(rec, stage, reasons, ref, plan, gw, task)
    except Exception as e:
        rec["kind"] = "other"
        rec["evidence"]["record_error"] = _ev(repr(e)[:300], "", "MODEL")
    _finish(rec, reasons)
    return rec


def _fallback(stage, raw, err):
    rec = dict(version=VERSION, stage=stage, part=None, kind="other", summary=str(raw[0])[:200] if raw else "", plan_field=[], evidence=dict(record_error=_ev(repr(err)[:300], "", "MODEL")), raw=raw)
    return rec


def _finish(rec, reasons):
    if rec["kind"] not in KINDS:
        rec["evidence"]["kind_error"] = _ev(rec["kind"], "", "MODEL")
        rec["kind"] = "other"
    if not rec["summary"]:
        rec["summary"] = (reasons[0] if reasons and reasons[0] else "no reason given")[:200]
    if not rec["plan_field"] and rec["kind"] in ("schema", "other"):
        rec["plan_field"] = _text_fields(reasons)
    rec["summary"] = " ".join(str(rec["summary"]).split())[:600]


def _build(rec, stage, reasons, ref, plan, gw, task):
    if stage in ("parse", "schema") and ref is None:
        rec["kind"] = "schema"
        rec["summary"] = "the reply does not follow the plan format: " + "; ".join(reasons)[:300]
        return
    text = " | ".join(reasons)
    if ref is None:
        if "outside the measured family" in text and _card(rec, plan, reasons):
            return
        rec["plan_field"] = _text_fields(reasons)
        m = re.search(r"\bpart=(G[012]|P[123])\b", text)
        rec["part"] = m.group(1) if m else None
        return
    info = ref.info
    reason = str(info.get("reason") or "")
    part = info.get("part")
    rec["part"] = part if part in PARTS else None
    if reason == "recovery_per_part":                        # compile check (proposer/compile.recovery_part_errors): the steps of one HPP carry part name different recovery skills; a rule of the plan's own form, no geometry
        rr = [r for r in reasons if "reason=recovery_per_part" in str(r)] or [text]
        rec["kind"] = "schema"
        rec["summary"] = rr[0]
        rec["plan_field"] = [f for f in _text_fields(rr) if f.startswith("recoveries[")]       # the recovery fields of those steps
        return
    if reason == "missing_card" or "missing_card" in text:
        if "outside the measured family" in text + str(ref) and _card(rec, plan, reasons + [str(ref)]):
            return
    if reason == "grasp_unreachable" or type(ref).__name__ == "GraspUnreachable":
        _grasp_unreachable(rec, ref, plan)
        return
    if reason == "hpp_waypoint_jump":
        _jump(rec, ref)
        rec["plan_field"] = _fields_of_part(rec["part"], plan)
        return
    if reason == "hpp_timed_clearance":
        rec["kind"] = "clearance_below_min"
        rec["summary"] = f"{part}: the timed path is below its clearance need: {str(info.get('detail'))[:200]}"
        rec["plan_field"] = _fields_of_part(rec["part"], plan)
        return
    if reason == "hpp_no_path":
        sr = info.get("server_reason")
        fn = {"no_path": _no_path, "start_in_collision": _no_path, "goal_in_collision": _no_path, "stats_violation": _stats_violation, "invalid_path": _invalid_path, "discontinuous_path": _jump, "tilt_violation": _tilt, "claw_tilt_violation": _tilt,
              "release_blocked": _release, "no_junction": _junction, "claw_crate_collision": _claw_crate}.get(sr)
        if fn is None:
            rec["summary"] = f"{part}: HPP refused ({sr}): {str(info.get('detail'))[:160]}"
            return
        fn(rec, ref, plan) if fn is _no_path else fn(rec, ref)
        ri = info.get("refused_info") or {}
        cfg = ri.get("config18")
        if cfg:
            rec["config"] = [_r(v, 5) for v in cfg]
        rec["plan_field"] = _fields_of_part(rec["part"], plan)
        if rec["part"] in ("G0", "G1", "G2"):
            rec["evidence"]["plan_field_basis"] = _ev(GRASP_FIELDS_NOTE, "", "MODEL")
        elif rec["part"] == "P1":
            rec["evidence"]["plan_field_basis"] = _ev(PARTS_PLAN_FIELDS_NOTE, "", "MODEL")
        return
    rec["summary"] = f"{reason or 'refused'}: {str(ref)[:200]}"
    rec["plan_field"] = _fields_of_part(rec["part"], plan)


# ------------------------------------------------------------------------------------------------------------------------------ run stops
_ROW_KIND = (("tip", "tip_margin"), ("claw", "claw_load"), ("torque", "torque"), ("tilt", "tilt"), ("spill", "tilt"), ("release", "release_blocked"), ("clear", "clearance_below_min"),
             ("collision", "clearance_below_min"), ("stop", "stop_during_run"))
_ADMISSION = {"static", "base_cmd", "path_rows", "rule1", "cert_mismatch", "lift_unreachable"}


def record_from_run(rec, plan=None, gw=None, task=None) -> dict:
    """the record of a world that did not deliver after the plan was accepted: rec = the world record of runs/carry/geom_loop (outcome, refusal, rows, run).  Stage pre_grasp_rows | admission
    (a refused admission row) or run (the carry ran and stopped or flagged).  The binding row = the failing row with the smallest margin.  Never raises."""
    try:
        ref = rec.get("refusal") or {}
        code = ref.get("code")
        rows = [r for r in (rec.get("rows") or []) if isinstance(r, dict) and r.get("ok") is False]
        rows.sort(key=lambda r: (r.get("margin") is None, r.get("margin") if r.get("margin") is not None else 0.0))
        stage = "pre_grasp_rows" if code in ("pre_grasp_rows", "grasp") else "admission" if code in _ADMISSION else "run"
        out = dict(version=VERSION, stage=stage, part=None, kind="stop_during_run", summary="", plan_field=[], evidence={}, raw=_raw([ref.get("why")] if ref.get("why") else []))
        kind, row = None, rows[0] if rows else None
        if row is not None:
            n = str(row.get("name")).lower()
            kind = next((k for frag, k in _ROW_KIND if frag in n), None)
            out["evidence"]["binding_row"] = _ev(dict(name=row.get("name"), margin=row.get("margin"), limit=0.0), row.get("unit") or "", "SAMPLED" if row.get("guarantee_effective") != "refuted" else "MODEL")
            out["evidence"]["failing_rows"] = _ev([[r.get("name"), r.get("margin")] for r in rows[:6]], "[row, margin]", "SAMPLED")
        if kind is None:
            kind = "stop_during_run" if stage == "run" else "other"
        if code == "lift_unreachable":                                        # backends/lift_reach.check_path on the HPP P1 samples: the planned lift passes within JOINT_MARGIN_MIN of a joint limit
            lr = (rec.get("run") or {}).get("lift_reach") or {}
            kind = "joint_limit"
            out["evidence"]["lift_reach"] = _ev(dict(arm=lr.get("side"), joint=lr.get("joint"), margin_rad=_r(lr.get("margin_min"), 5), sample=lr.get("index"),
                                                     margin_floor_rad=lr.get("margin_floor_rad")), "rad to the nearest joint limit", "SAMPLED")
        out["kind"] = kind
        rf = [f"steps[{i}].args.route" for i, sk, a in _steps(plan) if sk == "base_move"] if kind in ("tip_margin", "torque", "claw_load") else []
        out["plan_field"] = rf if kind != "joint_limit" or code != "lift_unreachable" else _fields_of_part("P1", plan)
        out["evidence"]["refused_by"] = _ev(code, "", "MEASURED")
        out["summary"] = (f"{stage}: " + (f"row {row.get('name')} fails with margin {row.get('margin')} {row.get('unit') or ''}".strip() if row is not None else f"the run stopped ({str(ref.get('why'))[:200]})"))
        _finish(out, [str(ref.get("why") or "")])
        return out
    except Exception as e:
        return _fallback("run", [repr(rec.get("refusal"))[:RAW_CHARS] if isinstance(rec, dict) else ""], e)


# ------------------------------------------------------------------------------------------------------------------------------ prompt form
def prompt_json(rec) -> str:
    """the record as the typed re-ask prompt carries it: JSON without the raw reason strings and the render config, compact, sorted keys."""
    return json.dumps({k: v for k, v in rec.items() if k not in ("raw", "config")}, sort_keys=True, default=str, separators=(",", ":"))
