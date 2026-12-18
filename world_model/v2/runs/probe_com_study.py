"""runs/probe_com_study.py -- what the claw_guard weighing can say about WHERE the contents' weight sits (phase 1, 2026-12-14).  SIMULATION ONLY.

Question: the admission assumes the WORST contents COM in the prior box.  Can the probe's reads bound the COM (lateral along the claw axis, fore-aft, height), or the per-claw
STATIC load the carry will see, so that the worst-COM assumption could be dropped?  No admission or probe decision logic is changed here: this script runs the production
claw_guard probe (a subclass that ALSO keeps the full 6-D wrench of each claw from the same torque reads) on box_stand worlds whose contents COM and mass are set by hand.

MODEL (static, object hanging free, vertical gravity, no other contact).  Wrench the arms apply to the carried body, from joint torques:  w_s = (J_s^T)^+ (tau_cmd,s - bias_s),
w = (F, M) at the TCP site p_s, world axes.  Equilibrium of the carried body (mass M, COM c) about the claw midpoint O:
    sum_s F_s = (0, 0, M g)                                       the TOTAL weight (the split between the claws is NOT determined by statics)
    sum_s [M_s + (p_s - O) x F_s] = (c - O) x (0, 0, M g) = (+(c-O)_y M g, -(c-O)_x M g, 0)
so the total moment is independent of how the claws share it, and the HORIZONTAL COM follows from the moment rows: (c-O)_x = -M_y / (M g), (c-O)_y = M_x / (M g).  The height
(c-O)_z does not enter (the weight is vertical).  The Fz-only read (split_position) uses only F_s,z: the split of F_z between the claws is statically indeterminate
(each claw may carry a moment M_s; the controller sets the split: LeverCtl lever split of the NOMINAL COM + feedback), so it equals the COM only by accident.

    python -m world_model.v2.runs.probe_com_study run --out DIR --procs 3 [--cases smoke|grid]
    python -m world_model.v2.runs.probe_com_study summary --out DIR
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import time

import numpy as np

G = 9.81
SOL_DIR = pathlib.Path("/data/local/ss5772/box_stand_work/claw_smoke/hpp/box_stand_w02_clean")      # the HPP solution of box_stand world 2 (nominal); geometry only, the contents do not enter the plan
WORLD_I = 2
LIFT_M = 0.03        # ASSUMED: height of the stage-B lift [m] (carry static load at the hold pose; the probe's own cap Z_MAX is 0.020)
T_HOLD_B = 1.0       # ASSUMED: stage-B hold time before reading [s]
MASSES_KG = (0.5, 2.3, 3.5)          # ASSUMED: contents masses of the study [kg] (light = the prior's lower end; the others from the task brief)
BLOCK_STD = (0.04, 0.06, 0.05)       # the sim block (scenes.BoxWorld default contents_half)
BLOCK_SMALL = (0.02, 0.03, 0.05)     # ASSUMED: a smaller block so the COM reaches nearer the walls (the checker's P is the whole interior)
BOX_OUTER = (0.1805, 0.2378, 0.2178)
WALL_T = 0.005


# ------------------------------------------------------------------------------------------------------------- pure helpers
# the pure helpers (statics, intervals) live in backends/carry/probe_com.py since A2; re-exported here (the phase-1 results were produced with the same code)
from world_model.v2.backends.carry.probe_com import axes, cross_bound, proj_interval, ratio_interval, wrench_com      # noqa: E402,F401


def stats(v):
    """n, p50, p95, max of |v| (None entries dropped).  Never read as a bound."""
    a = np.abs(np.array([x for x in v if x is not None], float))
    if a.size == 0:
        return dict(n=0)
    return dict(n=int(a.size), p50=round(float(np.percentile(a, 50)), 5), p95=round(float(np.percentile(a, 95)), 5), max=round(float(a.max()), 5))


def cases(which):
    """the case list.  Each: dict(id, kg, xy [box frame], half, group, noise, seed)."""
    rx, ry = BOX_OUTER[0] / 2 - WALL_T - BLOCK_STD[0], BOX_OUTER[1] / 2 - WALL_T - BLOCK_STD[1]
    sx, sy = BOX_OUTER[0] / 2 - WALL_T - BLOCK_SMALL[0], BOX_OUTER[1] / 2 - WALL_T - BLOCK_SMALL[1]
    pos = []
    for gx in (-rx, 0.0, rx):
        for gy in (-ry, 0.0, ry):
            pos.append(("xy", (gx, gy), BLOCK_STD))
    for hz in (0.02, 0.10):
        for gx, gy in ((0.0, 0.0), (-rx, -ry), (-rx, ry), (rx, -ry), (rx, ry)):
            pos.append(("height", (gx, gy), (BLOCK_STD[0], BLOCK_STD[1], hz)))
    for gx, gy in ((-sx, -sy), (-sx, sy), (sx, -sy), (sx, sy)):
        pos.append(("wide", (gx, gy), BLOCK_SMALL))
    if which == "smoke":
        pos = [pos[4], pos[8]]
        ms, nz = (2.3,), (False,)
    else:
        ms, nz = MASSES_KG, (False, True)
    out = []
    for k, (grp, xy, half) in enumerate(pos):
        for kg in ms:
            for noise in nz:
                cid = f"{grp}_{k:02d}_m{kg}_{'noisy' if noise else 'clean'}"
                out.append(dict(id=cid, group=grp, kg=kg, xy=[round(xy[0], 5), round(xy[1], 5)], half=list(half), noise=noise, seed=int(np.random.SeedSequence([7, k, int(kg * 10)]).generate_state(1)[0])))
    return out


# ------------------------------------------------------------------------------------------------------------- sim part
_CACHE = {}


def _setup():
    """per process: the HPP solution and its timed segments (the plan does not depend on the contents)."""
    if "parts" not in _CACHE:
        from world_model.v2.core import base_box as BX
        from world_model.v2.planners import hpp_plan as HP
        from world_model.v2.planners import hpp_planner as HPL
        from world_model.v2.runs import hpp_wb_smoke as HW
        parts, src = HW.load_solution(SOL_DIR)
        cmd, a_plan = BX.ROUTE_CMD, HPL.A_PLAN_DEFAULT
        segs, _ = HP.segments(parts, HW._limits(cmd), a_plan=a_plan, cmd=cmd)
        _CACHE.update(parts=parts, segs=segs, src=src, cmd=cmd, a_plan=a_plan)
    return _CACHE


def make_study_probe():
    """ClawGuardProbe + the full wrench of each claw from the SAME noisy torque read (same rng draws, same Fz)."""
    import mujoco
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.backends.carry import probe as PR

    class StudyProbe(PR.ClawGuardProbe):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._wbuf = []

        def read(self):
            ep, m, d = self.ep, self.ep.m, self.ep.d
            mujoco.mj_forward(m, d)
            Fz, nb, parts, wr = 0.0, 0.0, {}, {}
            for s in CR.SIDES:
                dofs = ep.dofs[s]
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mujoco.mj_jacSite(m, d, jp, jr, ep.site[s])
                Pinv = np.linalg.pinv(np.vstack([jp[:, dofs], jr[:, dofs]]).T)          # (6, 7): wrench [F; M] at the site from joint torques
                r = self.tau[s] - d.qfrc_bias[dofs]
                if self.noise:
                    r = r + self.rng.uniform(-PR.TAU_NOISE, PR.TAU_NOISE, size=7)
                f, b = float(Pinv[2] @ r), float(np.abs(Pinv[2]).sum()) * PR.TAU_NOISE
                Fz += f
                nb += b
                parts[s] = (f / PR.G, b / PR.G)
                wr[s] = dict(w=Pinv @ r, b=np.abs(Pinv).sum(1) * PR.TAU_NOISE, p=d.site_xpos[ep.site[s]].copy())
            self._buf.append((parts, dict(self._truth_now)))
            self._wbuf.append(wr)
            return Fz / PR.G, nb / PR.G

        def take_wrench(self):
            """mean wrench of the buffered reads, per claw (bound = the max over the reads); clears the buffer."""
            buf, self._wbuf = self._wbuf, []
            if not buf:
                return None
            return [dict(w=np.mean([x[s]["w"] for x in buf], 0), b=np.max([x[s]["b"] for x in buf], 0), p=np.mean([x[s]["p"] for x in buf], 0)) for s in CR.SIDES]

        def _rec_extra(self, rec):
            super()._rec_extra(rec)
            self._wr_last = self.take_wrench()
            rec["_wr"] = self._wr_last          # popped by the caller (numpy, not json)
    return StudyProbe


def _geom_truth(ep, mid_pl, mid_pr):
    """sim truth (diagnostic): total and contents COM relative to the claw midpoint in claw axes (lat, fore, height) [m], masses."""
    m, d = ep.m, ep.d
    a, f = axes(mid_pl, mid_pr)
    O = 0.5 * (np.asarray(mid_pl) + np.asarray(mid_pr))
    ms = {b: float(m.body_mass[b]) for b in ep.carried}
    Mt = sum(ms.values())
    com = sum(ms[b] * d.xipos[b] for b in ms) / Mt
    bc = m.body("contents").id
    cc = d.xipos[bc].copy()
    me = Mt - ms[bc]
    ce = (sum(ms[b] * d.xipos[b] for b in ms if b != bc)) / me
    rel = lambda v: dict(lat=round(float(np.dot(v - O, a)), 5), fore=round(float(np.dot(v - O, f)), 5), h=round(float(v[2] - O[2]), 5))
    return dict(M=Mt, m_empty=me, com_total=rel(com), com_contents=rel(cc), com_empty=rel(ce), com_total_world=com.tolist(), O=O.tolist())


def _pi_true(ep):
    """pi = [m, m c] of the contents in the object frame (envelope convention), from the sim (diagnostic)."""
    m, d = ep.m, ep.d
    R = d.xmat[ep.obj].reshape(3, 3)
    bc = m.body("contents").id
    c = R.T @ (d.xipos[bc] - d.xpos[ep.obj])
    mc = float(m.body_mass[bc])
    return np.r_[mc, mc * c], c


def _claw_est(sd, probe_cls_wr, pl, pr, width_ref, eps_claw):
    """the per-claw reads -> split interval, and the wrench COM estimate in claw axes."""
    from world_model.v2.backends.carry import probe as PR
    out = {}
    e = {s: eps_claw + sd["nb"][s] for s in ("left", "right")}
    out["split"] = PR.split_position(sd["L"]["left"], sd["L"]["right"], e["left"], e["right"], width_ref)
    if probe_cls_wr is not None:
        O = 0.5 * (np.asarray(pl) + np.asarray(pr))
        wc = wrench_com(probe_cls_wr, O)
        a, f = axes(pl, pr)
        if wc["x"] is not None:
            xi, yi = (wc["x_lo"], wc["x_hi"]), (wc["y_lo"], wc["y_hi"])
            lat = float(a[0] * wc["x"] + a[1] * wc["y"])
            fo = float(f[0] * wc["x"] + f[1] * wc["y"])
            out["wrench"] = dict(lat=round(lat, 5), fore=round(fo, 5), Fz_kg=round(wc["Fz"] / G, 4), Mx=round(wc["Mx"], 4), My=round(wc["My"], 4),
                                 lat_iv=None if None in (*xi, *yi) else [round(v, 5) for v in proj_interval(xi, yi, a)],
                                 fore_iv=None if None in (*xi, *yi) else [round(v, 5) for v in proj_interval(xi, yi, f)])
    return out


def model_loads(env, ep, task_bt, m_c):
    """per-claw static Fz [N] of the checker's lever model (MODEL, a = 0): at the TRUE contents COM / at the worst vertex of the prior COM set."""
    from world_model.v2.backends.carry import probe as PR
    OB = PR.OB
    pi, c = _pi_true(ep)
    _, det = env.u("p0", pi, np.zeros(3), "two_lever")
    P_ = PR.interval_spec(task_bt, *PR.prior_contents(task_bt)).contents.P
    worst, wdet = 0.0, None
    for v in OB.Contents(m_c, m_c, P_).pi_vertices():
        _, d2 = env.u("p0", v, np.zeros(3), "two_lever")
        w = max(abs(x) for x in d2["Fz"].values())
        if w > worst:
            worst, wdet = w, d2["Fz"]
    return dict(true_com_Fz_N=det.get("Fz"), c_obj=[round(float(x), 5) for x in c], worst_com_claw_N=round(worst, 3), worst_com_Fz_N=wdet)


def run_case(case):
    """one world: grasp as hpp_carry does (G0-G2, grip check, weld), the claw_guard probe to its end, then the carry's static hold (stage B).  -> record dict."""
    t0 = time.time()
    try:
        return _run_case(case, t0)
    except Exception as e:
        import traceback
        return dict(id=case["id"], case=case, error=repr(e), tb=traceback.format_exc()[-1800:])


def _run_case(case, t0):
    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.backends.carry import probe as PR
    from world_model.v2.backends.strict_claw import install as strict_claw
    from world_model.v2.core import tasks as TK
    from world_model.v2.envs.table_behind.worlds import behind_world
    from world_model.v2.robots.nero_arm.travel_pose import tucked_q
    from world_model.v2.runs.carry import hpp_carry as HC

    S = _setup()
    task = "box_stand"
    td, bt = TK.task(task), TK.fixed_task(task)
    seed_w, w = behind_world(task, WORLD_I, nominal=True)
    w = dataclasses.replace(w, contents_kg=float(case["kg"]), contents_xy=tuple(case["xy"]), contents_half=tuple(case["half"]))
    parts, segs = S["parts"], S["segs"]
    jg = parts["G2"]["q"][-1]
    strict_claw()
    ep = CR.CarryEpisode(w, base=td.base, goal_support=td.goal_support, start="free", hold_q=tucked_q(), claw_open=1.0, m_hat=0.0)
    run = dict(hpp={})
    for sg in segs:
        if sg.meta["part"] in ("G0", "G1", "G2"):
            ep.run_phases(sg.meta["phases"])
        elif sg.meta["part"] == "weld_on":
            missed = HC.close_grasp(ep, {"left": jg[4:11], "right": jg[11:18]}, run)
            if missed:
                return dict(id=case["id"], case=case, refused="grasp_not_reached", detail=str(missed)[:300])
            break
    fq = {sg.meta["part"]: sg.meta.get("full_q") for sg in segs if sg.meta.get("full_q") is not None}
    crate_rest, crate_end = np.asarray(fq["P1"][0][-7:], float), np.asarray(fq["P3"][-1][-7:], float)
    ps, be = HS.path_samples({n: parts[n]["q"] for n in ("P1", "P2", "P3")}, w, crate_rest, crate_end, float(jg[2]))
    cal = PR.load_calib(PR.default_calib("claw_guard"), "claw_guard")["eps"]
    eps_lo, eps_free = float(cal["EPS_LO"]), float(cal["EPS_FREE"])
    e = PR.empty_mass(bt)
    rest = HS.rest_envelope(w, jg, be.R0, PR.interval_spec(bt, *PR.prior_contents(bt)))
    M_true = PR.true_mass(ep)
    plain = bool(case.get("plain"))                       # equivalence check: the production ClawGuardProbe itself (no wrench, no stage B)
    SP = PR.ClawGuardProbe if plain else make_study_probe()
    rec = dict(id=case["id"], case=case, M_true=M_true, m_empty=e, eps_lo=eps_lo, eps_free=eps_free)
    with PR.rest_pose(rest, tag=f"comstudy:{case['id']}:{np.asarray(jg, float).round(9).tobytes().hex()[:16]}"):
        pr = SP(ep, bt, eps_lo, eps_free, rng=np.random.default_rng(case["seed"]), noise=bool(case["noise"]), adaptive=True)
        pr.method = "claw_guard"
        why = pr.run(M_stop=None)
        rec.update(why=why, n_rungs=len(pr.rungs), theta=[round(pr.M_lo, 4), round(pr.M_hi, 4)], eps_claw=pr.eps_claw, probe_time_s=pr.probe_time_s, viol=ep.track["viol"])
        # the last rung (free when why == "free") with its wrench
        last = pr.rungs[-1] if pr.rungs else None
        rungs_out = []
        for r in pr.rungs:
            r2 = {k: v for k, v in r.items() if k != "_wr"}
            rungs_out.append(dict(m_ff=r2["m_ff"], rise_mm=r2["rise_mm"], L=r2["L"], free=r2["free"], claw=r2.get("claw")))
        rec["rungs"] = rungs_out
        if last is not None and last.get("claw"):
            # geometry at the END of the probe (claws back at the start height): the claw midpoint / axes change by <= Z_MAX only
            pl, pr_ = pr._width()
            gt = _geom_truth(ep, pl, pr_)
            rec["truth"] = {k: v for k, v in gt.items() if k not in ("com_total_world", "O")}
            sd = pr._last_sides
            est = _claw_est(sd, last.get("_wr"), pl, pr_, float(np.linalg.norm(np.asarray(pl) - np.asarray(pr_))), pr.eps_claw)
            rec["last"] = dict(free=bool(last["free"]), L=last["claw"]["L"], nb=last["claw"]["nb"], truth_L=last["claw"]["truth"], m_ff=last["m_ff"], **est)
            sp, wr = rec["last"].get("split"), rec["last"].get("wrench")
            tl = gt["com_total"]["lat"]
            if sp and sp.get("offset_lo_m") is not None:
                rec["last"]["split_contains_total_lat"] = bool(sp["offset_lo_m"] - 1e-9 <= tl <= sp["offset_hi_m"] + 1e-9)
                tc = gt["com_contents"]["lat"]
                rec["last"]["split_contains_contents_lat"] = bool(sp["offset_lo_m"] - 1e-9 <= tc <= sp["offset_hi_m"] + 1e-9)
            if wr and wr.get("lat_iv"):
                rec["last"]["wrench_contains_total_lat"] = bool(wr["lat_iv"][0] - 1e-9 <= tl <= wr["lat_iv"][1] + 1e-9)
                rec["last"]["wrench_contains_total_fore"] = bool(wr["fore_iv"][0] - 1e-9 <= gt["com_total"]["fore"] <= wr["fore_iv"][1] + 1e-9)
        # stage B: the carry's static hold, feed-forward = the probe interval centre
        if why == "free" and not plain:
            c_lo, c_hi = pr.M_lo - e, pr.M_hi - e
            if c_lo <= c_hi:
                ep.set_belief(0.5 * (c_lo + c_hi))
                m_nom = ep.m_nom
                ep.ctl.mass = pr.m_ff
                pr._ramp(m_nom, 0.3)
                ep.run_phases([("hold", 0.4)])
                ep.ctl.mass = m_nom
                pr._consume()
                pr._wbuf, pr._buf = [], []
                pr._move(LIFT_M)
                nh = int(round(T_HOLD_B / CR.DT))
                for i in range(nh):
                    ep._step()
                    if i >= nh - PR.N_READ:
                        pr.read()
                wrs = pr.take_wrench()
                sd = pr._consume()
                pl, pr_ = pr._width()
                gt2 = _geom_truth(ep, pl, pr_)
                est2 = _claw_est(sd, wrs, pl, pr_, float(np.linalg.norm(np.asarray(pl) - np.asarray(pr_))), pr.eps_claw)
                ml = model_loads(rest, ep, bt, M_true - e)
                rec["carry"] = dict(m_nom=m_nom, ff_ctr_kg=round(m_nom, 4), lift_m=LIFT_M, L=sd["L"], nb=sd["nb"], truth_L=sd["truth"], truth_com=gt2["com_total"], model=ml, **est2,
                                    rise_mm=round(1e3 * (float(ep.d.xpos[ep.obj][2]) - ep.z0), 2), viol=ep.track["viol"])
                rec["cap_N"] = float(pr.cap_kg * G)
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def _load(out):
    rows = [json.loads(l) for l in open(out / "runs.jsonl") if l.strip()]
    return [r for r in rows if "error" not in r], [r for r in rows if "error" in r]


def _fmt(d):
    return "n=0" if not d.get("n") else f"n={d['n']} p50={d['p50']*1e3:.2f} p95={d['p95']*1e3:.2f} max={d['max']*1e3:.2f} mm"


def _fmtN(d):
    return "n=0" if not d.get("n") else f"n={d['n']} p50={d['p50']:.2f} p95={d['p95']:.2f} max={d['max']:.2f} N"


def summarize(out):
    """SUMMARY.md from runs.jsonl: every error is |estimate - sim truth| over the n listed; p50 / p95 / max over n are measurements, never bounds."""
    ok, bad = _load(out)
    L = [f"# probe_com_study summary ({len(ok)} cases ok, {len(bad)} errors)", ""]
    whys = {}
    for r in ok:
        whys.setdefault(r.get("why", r.get("refused", "?")), []).append(r["id"])
    L += ["## probe end state", *[f"- {k}: {len(v)}" for k, v in sorted(whys.items())], ""]
    free = [r for r in ok if r.get("why") == "free" and r.get("last")]
    L += [f"Free cases used below: {len(free)} (clean {sum(not r['case']['noise'] for r in free)}, noisy {sum(r['case']['noise'] for r in free)}).  "
          "Non-free: " + ", ".join(f"{r['id']}={r.get('why')}" for r in ok if r not in free), ""]

    def block(title, sel):
        rs = [r for r in free if sel(r)]
        T = lambda r: r["truth"]["com_total"]
        Cc = lambda r: r["truth"]["com_contents"]
        sp = [r for r in rs if r["last"].get("split") and r["last"]["split"].get("offset_m") is not None]
        wr = [r for r in rs if r["last"].get("wrench")]
        out_ = [f"### {title} (n_free={len(rs)})"]
        out_.append(f"- Fz-only split_position vs TOTAL lateral COM: error {_fmt(stats([r['last']['split']['offset_m'] - T(r)['lat'] for r in sp]))}; "
                    f"interval contains truth {sum(bool(r['last'].get('split_contains_total_lat')) for r in sp)}/{len(sp)}; "
                    f"vs CONTENTS lateral COM contained {sum(bool(r['last'].get('split_contains_contents_lat')) for r in sp)}/{len(sp)}; "
                    f"interval half-width {_fmt(stats([(r['last']['split']['offset_hi_m'] - r['last']['split']['offset_lo_m']) / 2 for r in sp]))}")
        out_.append(f"- wrench (6-D) lateral COM: error {_fmt(stats([r['last']['wrench']['lat'] - T(r)['lat'] for r in wr]))}; noise-bound interval contains truth "
                    f"{sum(bool(r['last'].get('wrench_contains_total_lat')) for r in wr)}/{len(wr)}; half-width {_fmt(stats([(r['last']['wrench']['lat_iv'][1] - r['last']['wrench']['lat_iv'][0]) / 2 for r in wr if r['last']['wrench'].get('lat_iv')]))}")
        out_.append(f"- wrench fore-aft COM: error {_fmt(stats([r['last']['wrench']['fore'] - T(r)['fore'] for r in wr]))}; contains truth "
                    f"{sum(bool(r['last'].get('wrench_contains_total_fore')) for r in wr)}/{len(wr)}; half-width {_fmt(stats([(r['last']['wrench']['fore_iv'][1] - r['last']['wrench']['fore_iv'][0]) / 2 for r in wr if r['last']['wrench'].get('fore_iv')]))}")
        cl = []
        for r in wr:                              # contents COM from the total: (M c_tot - m_e c_e) / (M - m_e), c_e = 0 (MODEL: the empty crate is symmetric), M = the read total mass
            M, me = r["last"]["wrench"]["Fz_kg"], r["m_empty"]
            if M - me > 0.05:
                cl.append((M * r["last"]["wrench"]["lat"] / (M - me) - Cc(r)["lat"], M * r["last"]["wrench"]["fore"] / (M - me) - Cc(r)["fore"]))
        out_.append(f"- contents COM derived from the wrench total (c_empty = 0 MODEL): lateral error {_fmt(stats([a for a, _ in cl]))}; fore-aft error {_fmt(stats([b for _, b in cl]))}")
        res = [(r["last"]["L"][s] - r["last"]["truth_L"][s]) * G for r in rs for s in ("left", "right")]
        out_.append(f"- per-claw read minus sim-truth load at the last free rung: {_fmtN(stats(res))}")
        return out_

    L += ["## COM observability at the last (free) rung", ""]
    for title, sel in (("all free", lambda r: True), ("clean", lambda r: not r["case"]["noise"]), ("noisy", lambda r: r["case"]["noise"]),
                       ("group xy (sim block, 3x3)", lambda r: r["case"]["group"] == "xy"), ("group height", lambda r: r["case"]["group"] == "height"),
                       ("group wide (small block)", lambda r: r["case"]["group"] == "wide")):
        L += block(title, sel) + [""]
    # does the Fz split follow the COM?  slope of the split offset on the true lateral COM
    sp = [r for r in free if r["last"].get("split") and r["last"]["split"].get("offset_m") is not None]
    if len(sp) > 3:
        x = np.array([r["truth"]["com_total"]["lat"] for r in sp])
        y = np.array([r["last"]["split"]["offset_m"] for r in sp])
        k = float(np.polyfit(x, y, 1)[0])
        L += [f"- slope of the Fz-split offset on the true total lateral COM (1 = follows the COM, 0 = ignores it): {k:.3f} (n={len(sp)})", ""]
    for gname in ("height",):
        hs = {}
        for r in free:
            if r["case"]["group"] in ("height", "xy") and r["last"].get("wrench"):
                hs.setdefault(round(r["case"]["half"][2], 3), []).append(r)
        L += ["- wrench lateral error by block half-height (COM height changes with it; xy/height groups): " + "; ".join(
            f"hz={k}: {_fmt(stats([r['last']['wrench']['lat'] - r['truth']['com_total']['lat'] for r in v]))}" for k, v in sorted(hs.items())), ""]
    # static per-claw load of the carry
    cr = [r for r in free if r.get("carry")]
    L += [f"## per-claw static load of the carry (stage B: lift {LIFT_M} m, feed-forward = probe interval centre), n={len(cr)}", ""]
    e1, e2, e3, e4, e5, cov = [], [], [], [], [], []
    for r in cr:
        c = r["carry"]
        for s in ("left", "right"):
            e1.append((r["last"]["L"][s] - c["truth_L"][s]) * G)
            e2.append((c["L"][s] - c["truth_L"][s]) * G)
            e3.append(c["model"]["true_com_Fz_N"][s] - c["truth_L"][s] * G)
            e5.append(0.5 * r["M_true"] * G - c["truth_L"][s] * G)
            cov.append(c["truth_L"][s] * G <= (r["last"]["L"][s] + r["eps_claw"] + r["last"]["nb"][s]) * G + 1e-9)
        e4.append(c["model"]["worst_com_claw_N"] - max(c["truth_L"].values()) * G)
    L += [f"- probe's last-free read minus carry truth, per claw: {_fmtN(stats(e1))}",
          f"- read at the carry hold minus carry truth, per claw: {_fmtN(stats(e2))}",
          f"- lever model at the TRUE COM minus carry truth, per claw: {_fmtN(stats(e3))}",
          f"- even split (M g / 2) minus carry truth, per claw: {_fmtN(stats(e5))}",
          f"- checker's worst-COM claw load minus carry truth of the worst claw (>0 = over-estimate): {_fmtN(stats(e4))}; signed mean {np.mean(e4) if e4 else float('nan'):.2f} N",
          f"- carry truth per claw <= probe read + EPS_CLAW + noise bound: {sum(cov)}/{len(cov)}", ""]
    L += ["| case | M_true kg | COM lat/fore/h mm (total) | read L,R N | carry truth L,R N | lever@true COM L,R N | worst-COM claw N | cap N |", "|---|---|---|---|---|---|---|---|"]
    for r in cr:
        c, t = r["carry"], r["truth"]["com_total"]
        L.append(f"| {r['id']} | {r['M_true']:.3f} | {1e3*t['lat']:.0f}/{1e3*t['fore']:.0f}/{1e3*t['h']:.0f} | {r['last']['L']['left']*G:.1f},{r['last']['L']['right']*G:.1f} | "
                 f"{c['truth_L']['left']*G:.1f},{c['truth_L']['right']*G:.1f} | {c['model']['true_com_Fz_N']['left']:.1f},{c['model']['true_com_Fz_N']['right']:.1f} | {c['model']['worst_com_claw_N']:.1f} | {r.get('cap_N', float('nan')):.1f} |")
    (out / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:40]))
    return 0


# ------------------------------------------------------------------------------------------------------------- run / summary
def _job(c):
    return run_case(c)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary", "list"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--cases", default="grid", choices=["smoke", "grid"])
    ap.add_argument("--only", default=None, help="substring of the case id")
    ap.add_argument("--plain", action="store_true", help="equivalence check: run the production ClawGuardProbe (runs_plain.jsonl)")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cs = cases(a.cases)
    if a.only:
        cs = [c for c in cs if a.only in c["id"]]
    if a.plain:
        cs = [dict(c, plain=True) for c in cs]
    f = out / ("runs_plain.jsonl" if a.plain else "runs_smoke.jsonl" if a.cases == "smoke" else "runs.jsonl")
    if a.cmd == "list":
        for c in cs:
            print(c["id"], c["kg"], c["xy"], c["half"], c["noise"])
        print(len(cs), "cases")
        return 0
    if a.cmd == "summary":
        return summarize(out)
    done = set()
    if f.exists():
        done = {json.loads(l)["id"] for l in open(f) if l.strip() and "error" not in json.loads(l)}
    todo = [c for c in cs if c["id"] not in done]
    print(f"{len(todo)} of {len(cs)} cases to run ({len(done)} done)", flush=True)
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.procs, maxtasksperchild=2) as pool, open(f, "a") as fh:
        for r in pool.imap_unordered(_job, todo):
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            print(r["id"], r.get("why", r.get("refused", "")), r.get("error", "")[:160], r.get("wall_s"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
