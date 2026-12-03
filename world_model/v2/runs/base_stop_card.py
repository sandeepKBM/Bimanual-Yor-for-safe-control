"""runs/base_stop_card.py -- MEASURED base-stop card at one card command (port of nero/results/base_stop_card_2026-11-16/measure_base_stop.py to the command-box API).  SIMULATION ONLY,
offline, CPU, no VLM, no network, no hardware.

What it measures.  The CURRENT behind-task plan (USER 2026-12-03: the mock proposer's fixture plan, runs/carry/same_worlds._fixture_behind_plan; box_behind | tray6_behind; no proposer call) is carried in world i of
envs/table_behind/worlds.behind_world via the normal runs/carry/behind_job flow (probe -> Theta -> static -> base command -> carry), with the base driven
by the MPC inside the box of ONE card command x (core/base_box.box_of(x); x in core/base_box.CARD_GRID).  executor.run_segments runs the stored base backup [base_stop, hold] from EVERY branch
point of the base segment (every 0.25 s, counterfactual, from the branch snapshot); a logging backup_runner records, per stop:
  p0, v_cmd (sb._v: the rate-limited body twist command at the branch, where the MPC brake starts), the row model (below), the actual displacement from p0 to the landed pose
  (base_stop_log: T_s, at_rest), extra = actual - row model (positive = overshoot beyond what the stop rows add the extra to), the settle time, achieved peaks, U kinds after the backup
  (viol_all), in_R, and the drift during the stop (sideways displacement perpendicular to the branch heading, yaw change of a line stop; max |.| over the stop + hold steps).
Row model (MODEL; mirrors checks/base_stop.py overshoot_cases / in_route_row / at_rest_row, safety review U5): segs = base_stop.segment_table(route, box_of(x), base_route.GAP_S) of the
plan's own base route (wp.base[0]); at the branch time t: (segment, s, v_ref) = base_stop.stop_state(segs, t) on the NOMINAL timeline; stop distance d0 = v_ref^2 / (2 amax) with amax =
segment amax (line / shift: INSCRIBED * a [m/s^2]; turn: alpha [rad/s^2], core/base_box.segment_limits); in a rest gap or past the end d0 = 0.  So extra covers the difference between the
commanded speed (where the MPC brake starts) and the reference speed the rows use, plus the brake itself.  settle_s = T_s - v_ref / amax (the row's t_decel, at_rest_row).  Recorded for
information only: the old model |v_cmd|^2 / (2 a) at the box a / alpha (d_lin_old_model, extra_*_old).
Aggregate (CARD.json): top-level `commands` (floats) and `per_cmd[f"{x:g}"]` = n, extra_overshoot_m / _rad (max over n of extra, >= 0), settle_s, T_s_max, n_not_at_rest, n_not_in_R,
U_kinds, achieved peaks, extra_lateral_m / extra_yaw_rad (max over n of the drift; omitted when a stop record lacks them: the rows that need them are then MISSING), info fields.
per_cmd = max over both tasks (the card is a property of the base, scoped by command only); by_task = per-task maxima, information only.  Read by backends/rule1_contents.base_stop_card(path, cmd).  "max over n", never a bound.  guarantee: sampled (branch grid 0.25 s).
Leaves out: tracking error of the nominal route before the branch, worlds the admission refuses (no carry), other plans.  noise model: none (deterministic sim).

    PYTHONPATH=. MUJOCO_GL=disable python -m world_model.v2.runs.base_stop_card --task box_behind --world 0 --cmd 0.25 --out DIR      (one DIR/world_<task>_<cmd:g>_<i>.json, atomic; a finished world is skipped)
    ... --aggregate DIR                                                                                         (DIR/CARD.json)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pathlib
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
V2 = HERE.parent
WIN = 10                     # control steps (50 ms) per achieved-acceleration estimate (MEASUREMENT window, not a bound)
TASKS = ("box_behind", "tray6_behind")


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _fname(task, cmd, world_i) -> str:
    return f"world_{task}_{float(cmd):g}_{int(world_i)}.json"


def _atomic_write(path, obj):
    path = pathlib.Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def row_model(segs, t):
    """the stop rows' model at branch time t: -> (kind | None, v_ref, amax, d_model) on the nominal timeline (checks/base_stop.stop_state; d_model = v_ref^2 / (2 amax), m for line / shift, rad for turn)."""
    from world_model.v2.checks import base_stop as BS
    if t is None:
        return None, 0.0, None, 0.0
    sg, _s, v = BS.stop_state(segs, float(t))
    if sg is None or v <= 0.0:
        return (None if sg is None else sg["kind"]), 0.0, (None if sg is None else float(sg["amax"])), 0.0
    return sg["kind"], float(v), float(sg["amax"]), float(v) ** 2 / (2.0 * float(sg["amax"]))


def measure(task, world_i, out, cmd):
    """one world at the forced card command `cmd`.  Measurement, not admission: the command is forced (backends/base_envelope.pick_command is wrapped to return `cmd`; whether the base rows
    pass at it is recorded as `admission_rows_ok`)."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cmd = float(cmd)
    if (out / _fname(task, cmd, world_i)).exists():
        print(f"{task} world {world_i} cmd {cmd:g}: done (skipped)", flush=True)
        return
    os.environ["BIMANUAL_NO_NETWORK"] = "1"
    os.environ.setdefault("BIMANUAL_PLANNER", "closed_chain")
    from world_model.v2.core import base_box as BX
    if f"{cmd:g}" not in [f"{x:g}" for x in BX.CARD_GRID]:
        raise SystemExit(f"--cmd {cmd:g} is not in core/base_box.CARD_GRID {tuple(BX.CARD_GRID)}")
    from world_model.v2.backends import base_envelope as BE
    from world_model.v2.backends import base_route as BR
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.backends.carry import probe as P
    from world_model.v2.runs.carry import behind_job as BJ
    method = P.PROBE_METHOD
    cal = P.load_calib(P.default_calib(method), method)["eps"]
    from world_model.v2.runs.carry import same_worlds as SW
    item = SW._fixture_behind_plan(task)                      # the mock proposer's fixture plan (current behind-task plan), compiled by the same_worlds helper
    jp = dict(item["plan"], probe_method=method)
    prec = item["plan_record"]
    box = BX.box_of(cmd)
    forced = dict(rows_ok=None)
    pick0 = BE.pick_command

    def pick_forced(task, spec, cmds=None, source="measured", wp=None, world=None):
        got, rows = pick0(task, spec, (cmd,), source, wp, world)
        forced["rows_ok"] = got is not None
        return cmd, rows                                 # forced: the base rows are recorded, not obeyed

    stops = []

    def runner(ep, seg, tr, phases):
        if not phases or phases[0][0] != "base_stop":
            ep.run_phases(phases)
            return
        sb = ep.sb
        after, route, c_plan = ep.wp.base[0]
        if abs(float(c_plan) - cmd) > 1e-9:
            raise RuntimeError(f"the carried plan runs at command {c_plan}, not {cmd}")
        segs = _segs(route)
        p0 = np.asarray(sb.pose(), float)
        vc = np.asarray(sb._v, float).copy()
        poses = []
        hook = lambda e: poses.append(np.asarray(e.sb.pose(), float))
        ep.step_hooks.append(hook)
        try:
            ep.run_phases(phases)
        finally:
            ep.step_hooks.remove(hook)
        log = (getattr(ep, "base_stop_log", None) or [{}])[-1]
        p1 = np.asarray(log.get("pose", sb.pose()), float)
        kind, v_ref, amax, d_model = row_model(segs, tr)
        turn = kind == "turn"
        d_lin_model, d_ang_model = (0.0, d_model) if turn else (d_model, 0.0)
        v_lin, w_ang = float(np.linalg.norm(vc[:2])), abs(float(vc[2]))
        d_lin_old, d_ang_old = v_lin ** 2 / (2 * box.a), w_ang ** 2 / (2 * box.alpha)
        d_lin, d_ang = float(np.linalg.norm(p1[:2] - p0[:2])), abs(_wrap(float(p1[2] - p0[2])))
        lat_drift = yaw_drift = 0.0
        if poses:
            P0_ = np.vstack([p0[None, :], np.array(poses)])
            dxy = P0_[:, :2] - p0[None, :2]
            lat_drift = float(np.max(np.abs(-dxy[:, 0] * math.sin(p0[2]) + dxy[:, 1] * math.cos(p0[2]))))
            if w_ang <= 1e-9:                                   # a line stop: any yaw change is drift; a turn stop's yaw is the motion itself (extra_ang)
                yaw_drift = float(max(abs(_wrap(float(y - p0[2]))) for y in P0_[:, 2]))
        acc = alp = 0.0
        if len(poses) > 2 * WIN:
            P_ = np.array(poses)
            dt = WIN * CR.DT
            vv = (P_[WIN:] - P_[:-WIN]) / dt
            vv[:, 2] = np.array([_wrap(x * dt) / dt for x in vv[:, 2]])
            aa = (vv[WIN:] - vv[:-WIN]) / dt
            acc, alp = float(np.max(np.linalg.norm(aa[:, :2], axis=1))), float(np.max(np.abs(aa[:, 2])))
        ok, why = ep.in_R()
        t_decel = 0.0 if not amax else v_ref / amax
        stops.append(dict(task=task, world=world_i, seg=seg, t_branch=(None if tr is None else round(float(tr), 3)), cmd=cmd,
                          caps=dict(v=box.v, a=box.a, w=box.w, alpha=box.alpha), seg_kind=kind, v_ref=v_ref, amax_row=amax,
                          v_cmd=[round(float(x), 5) for x in vc], d_lin_model=d_lin_model, d_ang_model=d_ang_model, d_lin=d_lin, d_ang=d_ang,
                          extra_lin=d_lin - d_lin_model, extra_ang=d_ang - d_ang_model,
                          d_lin_old_model=d_lin_old, d_ang_old_model=d_ang_old, extra_lin_old=d_lin - d_lin_old, extra_ang_old=d_ang - d_ang_old,
                          T_s=log.get("T_s"), at_rest=log.get("at_rest"), settle_s=(None if log.get("T_s") is None else float(log["T_s"]) - t_decel),
                          lat_drift_m=lat_drift, yaw_drift_rad=yaw_drift, acc_peak=acc, alpha_peak=alp,
                          U=sorted({(x.get("kind") if isinstance(x, dict) else str(x)) for x in (ep.track.get("viol_all") or [])}),
                          in_R=bool(ok), R_fail=why))

    def _segs(route):
        from world_model.v2.checks import base_stop as BS
        return BS.segment_table(tuple(route), box, BR.GAP_S)

    orig = CR.CarryEpisode.__init__

    def init(self, *aa, **kw):
        orig(self, *aa, **kw)
        self.backup_runner = runner

    CR.CarryEpisode.__init__ = init
    BE.pick_command = pick_forced
    t0 = time.time()
    try:
        r = BJ.behind_job((task, world_i, float(cal["EPS_LO"]), float(cal["EPS_FREE"]), jp), method=method)
    finally:
        CR.CarryEpisode.__init__ = orig
        BE.pick_command = pick0
    rec = dict(task=task, world=world_i, seed=r.get("seed"), plan_source=dict(spec=prec["spec"], model=prec["model"], plan_id=item["plan_id"], caveats=prec["caveats"]), cmd=cmd,
               leaves_out="a measurement of the base at the forced command x: the admission (base rows, Rule 1) is not obeyed; admission_rows_ok records whether the base rows pass at x",
                box=BX.as_dict(box), outcome=r.get("outcome"), refused_by=r.get("refused_by"), reason=r.get("reason"), refusal_reason=r.get("refusal_reason"), error=r.get("error"), tb=r.get("tb"), M_true=r.get("M_true"),
               base_cmd=r.get("base_cmd"), admission_rows_ok=forced["rows_ok"], any_U=r.get("any_U"), n_stops=len(stops), stops=stops, wall_s=round(time.time() - t0, 1))
    _atomic_write(out / _fname(task, cmd, world_i), rec)
    print(f"{task} world {world_i} cmd {cmd:g}: outcome {rec['outcome']} base_cmd {rec['base_cmd']} stops {len(stops)} {rec['wall_s']} s", flush=True)


def _mx(S, k):
    return max(float(s[k]) for s in S if s.get(k) is not None)


def _stats(SL) -> dict:
    """the per-command fields of the stop records SL (one command; one or both tasks): max over n, never a bound."""
    m = lambda k: _mx(SL, k)
    has_drift = all(s.get("lat_drift_m") is not None and s.get("yaw_drift_rad") is not None for s in SL)
    d = dict(n=len(SL), extra_overshoot_m=max(0.0, m("extra_lin")), extra_overshoot_rad=max(0.0, m("extra_ang")), settle_s=max(0.0, m("settle_s")),
             T_s_max=m("T_s"), n_not_at_rest=sum(1 for s in SL if not s.get("at_rest")), n_not_in_R=sum(1 for s in SL if not s.get("in_R")),
             U_kinds=sorted({u for s in SL for u in s["U"]}), acc_peak_max=m("acc_peak"), alpha_peak_max=m("alpha_peak"),
             v_cmd_max=max(float(np.linalg.norm(s["v_cmd"][:2])) for s in SL), v_ref_max=m("v_ref"),
             extra_overshoot_m_old_model=max(0.0, m("extra_lin_old")), extra_overshoot_rad_old_model=max(0.0, m("extra_ang_old")),
             n_worlds=len({(s.get("task"), s["world"]) for s in SL}), tag="MEASURED", statistic="max over n stops (not a bound)")
    if has_drift:
        d.update(extra_lateral_m=max(0.0, m("lat_drift_m")), extra_yaw_rad=max(0.0, m("yaw_drift_rad")))
    return d


def aggregate_records(recs, src="") -> dict:
    """records (the per-world dicts of measure) -> the card dict.  per_cmd = max over ALL tasks (the card is a property of the base, scoped by command only, USER 11-17); by_task = the
    same fields per task, for information.  Raises ValueError when no stop was recorded."""
    S = [s for r in recs for s in r["stops"]]
    if not S:
        raise ValueError("no stops recorded")
    cmds = sorted({float(s["cmd"]) for s in S})
    per, by_task = {}, {}
    for x in cmds:
        SL = [s for s in S if float(s["cmd"]) == x]
        per[f"{x:g}"] = _stats(SL)
        by_task[f"{x:g}"] = {t: _stats([s for s in SL if s.get("task") == t]) for t in sorted({s.get("task") for s in SL if s.get("task")})}
    return dict(commands=cmds, per_cmd=per, by_task=by_task, n=len(S),
                worlds=[dict(task=r.get("task"), world=r["world"], seed=r.get("seed"), cmd=r.get("cmd"), M_true=r.get("M_true"), outcome=r.get("outcome"), refused_by=r.get("refused_by"),
                             reason=r.get("reason"), refusal_reason=r.get("refusal_reason"), base_cmd=r.get("base_cmd"), admission_rows_ok=r.get("admission_rows_ok"), n_stops=r.get("n_stops"),
                             plan_source=r.get("plan_source")) for r in recs],
                plan=dict(tasks=sorted({r.get("task") for r in recs if r.get("task")}), plan="the mock proposer's fixture plan of each behind task (spec mock:fixture, model mock-fixture; runs/carry/same_worlds._fixture_behind_plan)"),
                tag="MEASURED", statistic="max over n stops (not a bound); guarantee sampled (branch grid 0.25 s)",
                row_model="extra = actual - the stop rows' model (checks/base_stop: v_ref^2 / (2 amax) from the nominal timeline at the branch time); also covers v_cmd vs v_ref (U5)",
                extra_overshoot_rad_definition="max over ALL stops (line stops included: their yaw change enters it); larger = conservative for the turn rows",
                src=src or "world_model/v2/runs/base_stop_card.py: current behind-task fixture plans, carried at the forced card command, MPC base, every 0.25 s branch point of the base segment",
                assumptions=dict(forced_command="a measurement of the base at the forced command x: pick_command is wrapped to return x; the base rows / Rule 1 admission are not obeyed (admission_rows_ok per world)"),
                noise_model="none (sim, deterministic per world); achieved accelerations from second differences of the base pose over 50 ms windows",
                leaves_out="nominal-route tracking error before the branch; worlds the carry refuses (listed in `worlds` with the reason, no stops); other plans; the admission at x is not obeyed (forced command)")


def aggregate(out):
    out = pathlib.Path(out)
    recs = [json.loads(pathlib.Path(f).read_text()) for f in sorted(glob.glob(str(out / "world_*_*.json")))]
    try:
        card = aggregate_records(recs, src=f"{pathlib.Path(__file__).resolve()}: current behind-task fixture plans, forced card command, MPC base, every 0.25 s branch point of the base segment")
    except ValueError as e:
        raise SystemExit(str(e))
    if any("extra_lateral_m" not in v for v in card["per_cmd"].values()):
        print("WARNING: some command has stop records without lat_drift_m / yaw_drift_rad: no extra_lateral_m / extra_yaw_rad for it (the rows that need them are MISSING)")
    _atomic_write(out / "CARD.json", card)
    print(json.dumps({k: v for k, v in card.items() if k not in ("src", "noise_model", "leaves_out", "row_model")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS)
    ap.add_argument("--world", type=int)
    ap.add_argument("--out")
    ap.add_argument("--cmd", type=float, default=None, help="card command (core/base_box.CARD_GRID); required for a run, no default")
    ap.add_argument("--aggregate", metavar="DIR")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.aggregate)
    else:
        if a.task is None or a.world is None or a.out is None or a.cmd is None:
            ap.error("--task, --world, --out and --cmd are required")
        measure(a.task, a.world, a.out, a.cmd)
