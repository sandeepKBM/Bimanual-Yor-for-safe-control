"""runs/hpp_wb_smoke.py -- H5 smoke: an HPP grasp-mode solution of a box_stand world, timed by planners/hpp_plan, run in the sim through the
executor's ("wb_track", refs, T) phases (the base follows its SE2 reference while both arms track their joint references).  SIMULATION ONLY.

    PYTHONPATH=<worktree root> python -m world_model.v2.runs.hpp_wb_smoke --world 3 --solution-dir <dir with problem.json + workers/*/solution.json>
        [--cmd X] [--a-plan 1.0] [--out result.json]

The episode starts as HPP planned it: arms at travel_pose.TUCKED_Q, claws fully open (the claw state of the HPP approach parts,
backends/hpp_export.py), crate on the counter, welds off.  At the weld-on segment the claws close and the weld goes on at the planned grasp arms (ep.set_hold).
Prints per part: duration, base tracking error (p50 / p95 / max over the steps), arm tracking error (commanded vs measured joints, max), the first
violation of the episode, and in_R at the end.  A smoke: one world, no pass rule.

--probe 1 (USER 2026-11-30 "yes add the probe to HPP runs", decision rule "Yes, static rows"): after the weld-on, with the crate still on the counter,
the probe (backends/carry/probe.make_probe, method PROBE_METHOD, its MEASURED calibration) weighs it, its rest-pose rows on the planned grasp arms
(backends/hpp_static.rest_envelope).  Decision as runs/probe_run: a probe that ends "free" gives the interval; the static rows on the HPP plan's own
samples (backends/hpp_static.admit) admit it or refuse.  Admit: payload feedforward = the interval centre, lift / carry / place re-timed with the crate
acceleration a_plan = min(--a-plan, a_admit / sqrt 2) (MODEL: a per-axis world-frame bound gives at most sqrt 2 times it on a rotated robot-frame axis;
a_admit is a robot-frame per-axis box).  Otherwise refuse: ease off, let go in place, back away.  The episode starts with payload guess 0 (m_hat = 0,
as the probe's calibration runs).  The re-timed path is the same curve (the spline of the part is fixed; only s(t) changes), so the recheck holds.
--contents-kg X: the world with its hidden contents mass replaced (geometry and contents position as drawn).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib

import numpy as np

import world_model.v2.core.base_box as BX


def _box(cmd, task="box_stand", mass_hi_kg=None):
    """the command box of `cmd` (core/base_box.box_of) limited by the measured kinodynamic caps at the planning mass (backends/base_kino_caps.plan_box: the UPPER end of the weighed interval, default the task prior's), + the caps record."""
    from world_model.v2.backends import base_kino_caps as KC
    return KC.plan_box(task, cmd, mass_hi_kg)


def _limits(cmd, task="box_stand", mass_hi_kg=None):
    """(v_max, a_max, w_max, alpha_max) of the plan's command box, the base_limits argument of hpp_plan.segments."""
    b = _box(cmd, task, mass_hi_kg)[0]
    return (b.v, b.a, b.w, b.alpha)


def load_solution(d):
    """the first complete worker solution under d (problem.json + workers/*/solution.json) -> {part: adapter-style part dict}."""
    from world_model.v2.planners import hpp_planner as HPL
    d = pathlib.Path(d)
    P = json.loads((d / "problem.json").read_text())
    for f in sorted(glob.glob(str(d / "workers" / "*" / "solution.json"))) + [str(d / "solution.json")]:
        if not pathlib.Path(f).exists():
            continue
        sol = json.loads(pathlib.Path(f).read_text())
        if all(n in sol.get("parts", {}) for n in ("P1", "P2", "P3")):
            return {n: {**{k: v for k, v in p.items() if k != "waypoints"}, "q": HPL._to_mujoco_order(np.asarray(p["waypoints"], float), P["mapping"]),
                        "hpp_q": np.asarray(p["waypoints"], float)} for n, p in sol["parts"].items()}, f
    raise FileNotFoundError(f"no complete solution under {d}")


def sim_poses(ep):
    """{"crate": (x, y, yaw), "counter": ..., "counter2": ...} of the simulated world (the episode's model at its start): the crate body, the two support geoms (yaw about z from the rotation matrix)."""
    m, d = ep.m, ep.d
    out = {}
    for n, xp, xm in (("crate", d.xpos[ep.obj], d.xmat[ep.obj].reshape(3, 3)),
                      *((n, d.geom_xpos[m.geom(n).id], d.geom_xmat[m.geom(n).id].reshape(3, 3)) for n in ("counter", "counter2"))):
        out[n] = (float(xp[0]), float(xp[1]), float(np.arctan2(xm[1, 0], xm[0, 0])))
    return out


def half_turn_symmetric(m, d, entity, tol_m=2e-3):
    """True when the support `entity` of the sim model (its geom `<entity>` and the geoms `<entity>_part<k>`) maps onto itself under a half turn about the vertical axis through the centre of the
    geom `<entity>`: every geom has an image geom of the same box type and size, at the mirrored centre (same z), with the same axes up to sign.  Decided from the MODEL, never from the task name:
    the TV stand (a slab with its legs) is, a shelf with a back panel and side walls is not.  Any non-box geom -> False (compare the full yaw).  tol_m 2 mm = MODEL: the stand asset's legs mirror to within 1.3 mm (a shelf's back panel is centimetres off)."""
    import mujoco
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, entity)
    if gid < 0:
        return False
    parts = [g for g in range(m.ngeom) if m.geom(g).name == entity or m.geom(g).name.startswith(entity + "_part")]
    if any(int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_BOX) for g in parts):
        return False
    c = d.geom_xpos[gid][:2]
    for g in parts:
        p = d.geom_xpos[g].copy()
        img = np.array([2 * c[0] - p[0], 2 * c[1] - p[1], p[2]])
        Rg = d.geom_xmat[g].reshape(3, 3)
        Ri = np.diag([-1.0, -1.0, 1.0]) @ Rg
        ok = False
        for h in parts:
            if np.allclose(m.geom_size[h], m.geom_size[g], atol=1e-6) and np.linalg.norm(d.geom_xpos[h] - img) <= tol_m \
                    and np.allclose(np.abs(d.geom_xmat[h].reshape(3, 3).T @ Ri), np.eye(3), atol=1e-3):
                ok = True
                break
        if not ok:
            return False
    return True


def plan_record(solution_dir, task, noise=None):
    """the noise level (and error table) the plan's measured geometry was made with: <solution_dir>/plan_meta.json (written at build time by runs/carry/geom_loop.hpp_opts), else the CONFIG.json
    of the run that made it (a parent folder up to 3 levels: <run>/hpp/<name>/ -> <run>/CONFIG.json).  `noise` (--noise) only DECLARES it for a folder that carries no record; a record that
    disagrees with it refuses.  -> dict(noise, err_table (path or None), src).  PlanRefused(err_table_missing) when there is no record and no declaration."""
    from world_model.v2.core.types import PlanRefused
    d = pathlib.Path(solution_dir).resolve()
    rec = None
    for f in [d / "plan_meta.json", *(q / "CONFIG.json" for q in (d.parent, d.parent.parent, d.parent.parent.parent))]:
        if f.exists():
            try:
                j = json.loads(f.read_text())
            except ValueError:
                continue
            if j.get("noise"):
                et = j.get("err_table")
                et = et.get("path") if isinstance(et, dict) else et
                if isinstance(et, str) and et.startswith("{"):                 # CONFIG.json of the 12-14 runs stores the dict as its repr
                    import ast
                    try:
                        et = ast.literal_eval(et).get("path")
                    except (ValueError, SyntaxError):
                        et = None
                rec = dict(noise=str(j["noise"]), err_table=et, src=str(f))
                break
    if rec is not None and noise is not None and noise != rec["noise"]:
        raise PlanRefused(f"solution_world_mismatch: --noise {noise} disagrees with the plan's record {rec['src']} (noise {rec['noise']})", reason="err_table_missing", src=rec["src"])
    if rec is None and noise is None:
        raise PlanRefused(f"solution_world_mismatch: nothing records the noise level of the plan under {d} (no plan_meta.json, no CONFIG.json up 3 levels) and --noise is not given: fail closed", reason="err_table_missing")
    return rec or dict(noise=str(noise), err_table=None, src="--noise (declared)")


def derive_tol(task, noise, err_table=None):
    """per-entity tolerance of solution_world_mismatch, DERIVED from the MEASURED perception error table of the task's scene kind and the plan's noise level (geom_noise_<kind>_*/halfwidth_<noise>.json, or
    the `err_table` path the plan's record names): {entity: dict(m = hypot(max cx err, max cy err) [m], rad = max yaw err [rad], src = path + n)}, entities crate / counter / counter2 (table targets
    '<kind>:<entity>'; "counter" = the start support, "counter2" = the goal support).  Max over the table's n (n = 50 worlds in the stand / shelf studies), MEASURED.  PlanRefused(err_table_missing)
    when the table or an entity / field is absent."""
    from world_model.v2.backends import geom_probe_run as GPR
    from world_model.v2.core import results as R
    from world_model.v2.core.types import PlanRefused
    kind = GPR.scene_kind(task)
    root = {"stand": R.GEOM_NOISE_STAND, "shelf": R.GEOM_NOISE_SHELF}.get(kind)
    path = pathlib.Path(err_table) if err_table else (None if root is None else pathlib.Path(root) / f"halfwidth_{noise}.json")
    if path is None or not path.exists():
        raise PlanRefused(f"solution_world_mismatch: no measured error table for scene kind {kind!r}, noise {noise!r} ({path}): fail closed", reason="err_table_missing", path=str(path))
    errs, ns = GPR.scene_tables(*GPR.err_table_from_study(path), kind)
    out = {}
    for ent in ("crate", "counter", "counter2"):
        e, n = errs.get(ent) or {}, ns.get(ent) or {}
        miss = [f for f in ("cx", "cy", "yaw") if f not in e]
        if miss:
            raise PlanRefused(f"solution_world_mismatch: the error table {path} has no {miss} for {kind}:{ent}: fail closed", reason="err_table_missing", path=str(path), entity=ent)
        out[ent] = dict(m=float(np.hypot(e["cx"], e["cy"])), rad=float(e["yaw"]), src=f"MEASURED {path} {kind}:{ent} max over n={min(int(n[f]) for f in ('cx', 'cy', 'yaw'))}")
    return out


def check_world(solution_dir, ep, task="box_stand", noise=None, tol_m=None, tol_deg=None):
    """refuse (PlanRefused reason solution_world_mismatch) a saved solution planned for another world than the simulated one (planners/hpp_planner.check_solution_world).  Tolerances: derived from the
    measured error table of the noise level the PLAN was made with (plan_record, derive_tol); tol_m / tol_deg (TESTS ONLY) replace them by one number.  The yaw is compared modulo a half turn only for
    the supports whose model geometry is symmetric under it (half_turn_symmetric)."""
    from world_model.v2.planners import hpp_planner as HPL
    if tol_m is not None or tol_deg is not None:
        tol = None
    else:
        rec = plan_record(solution_dir, task, noise)
        print(f"solution_world check: noise {rec['noise']} ({rec['src']})", flush=True)
        tol = derive_tol(task, rec["noise"], rec["err_table"])
    ht = frozenset(n for n in ("counter", "counter2") if half_turn_symmetric(ep.m, ep.d, n))
    r = HPL.check_solution_world(solution_dir, sim_poses(ep), tol=tol, tol_m=tol_m, tol_deg=tol_deg, half_turn=ht)
    print(f"solution_world check: half-turn symmetric {sorted(ht)}; max {1e3 * r['max_pos_m']:.2f} mm, {r['max_yaw_deg']:.3f} deg; " + "; ".join(f"{x['entity']} {1e3 * x['d_pos_m']:.2f}/{1e3 * x['tol_m']:.2f} mm {x['d_yaw_deg']:.3f}/{x['tol_deg']:.3f} deg" for x in r["rows"]), flush=True)
    return r


def _probe(ep, a, w, seed, parts, segs):
    """weigh the crate (it is on the counter, both welds on) and decide.  -> dict(decision "admit" | "refuse", why, Theta, c_admit_max, admission, a_plan,
    segs (the re-timed segments when admitted), ...).  Refuse: the feedforward ramps to 0, the welds open, the claws back away."""
    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.backends.carry import probe as PR
    from world_model.v2.planners import hpp_plan as HP
    task = a.task
    from world_model.v2.core import tasks as TK
    bt = TK.fixed_task(task)
    cal = PR.load_calib(PR.default_calib(PR.PROBE_METHOD, task), PR.PROBE_METHOD)["eps"]
    eps_lo, eps_free = float(cal["EPS_LO"]), float(cal["EPS_FREE"])
    fq = {sg.meta["part"]: sg.meta.get("full_q") for sg in segs if sg.meta.get("full_q") is not None}
    crate_rest, crate_end = np.asarray(fq["P1"][0][-7:], float), np.asarray(fq["P3"][-1][-7:], float)
    jg = parts["G2"]["q"][-1]
    ps, be = HS.path_samples({n: parts[n]["q"] for n in ("P1", "P2", "P3")}, w, crate_rest, crate_end, float(jg[2]))
    e = PR.empty_mass(bt)
    c_lo0, c_hi0 = PR.prior_contents(bt)
    cm = HS.c_admit_max(task, w, ps, be)
    rest = HS.rest_envelope(w, jg, be.R0, PR.interval_spec(bt, c_lo0, c_hi0))
    out = dict(method=PR.PROBE_METHOD, eps=dict(EPS_LO=eps_lo, EPS_FREE=eps_free, src=PR.default_calib(PR.PROBE_METHOD, task)), c_admit_max=cm,
               M_true=PR.true_mass(ep), rule="static rows on the HPP samples (backends/hpp_static), quasi-static; base yaw / crate angular acceleration not covered",
               samples=dict(n_per_part=HS.N_PER_PART, keys=len(ps.offs)), crate_R0_yaw_deg=round(float(np.degrees(np.arctan2(be.R0[1, 0], be.R0[0, 0]))), 3))
    with PR.rest_pose(rest, tag=f"hpp:{a.world}:nominal={a.nominal}:{src_tag(a)}:{np.asarray(jg, float).round(9).tobytes().hex()[:16]}"):
        pr = PR.make_probe(ep, bt, eps_lo, eps_free, rng=np.random.default_rng(seed), noise=True, adaptive=True)
        st0 = HS.admit(task, w, c_lo0, c_hi0, ps, be)
        if not st0["action"].startswith("refuse"):
            why = "no_probe_needed"
            pr.M_lo, pr.M_hi = e + c_lo0, e + c_hi0
        else:
            why = pr.run(M_stop=None if cm is None else e + cm)
    c_lo, c_hi = pr.M_lo - e, pr.M_hi - e
    out.update(why=why, Theta=[round(pr.M_lo, 4), round(pr.M_hi, 4)], theta_sound=bool(pr.M_lo - 1e-9 <= out["M_true"] <= pr.M_hi + 1e-9),
               rungs=len(pr.rungs), rung_records=CR._jsonable(pr.rungs), probe_track=dict(pr.track), guard_events=list(getattr(pr, "guard_events", [])), probe_viol=ep.track["viol"],
               u_read_max=round(float(getattr(pr, "u_read_max", 0.0)), 4))
    st = HS.admit(task, w, c_lo, c_hi, ps, be) if why in ("free", "no_probe_needed") else None
    out["admission"] = None if st is None else dict(action=st["action"], a_admit=st["a_admit"], u_nom=st["u_nom"], contents=[round(c_lo, 4), round(c_hi, 4)])
    print(f"probe: {why}, Theta {out['Theta']} kg (true {out['M_true']:.3f}), c_admit_max {cm}, admission {out['admission']}", flush=True)
    if st is None or st["a_admit"] is None:
        pr._ramp(0.0, 0.5)
        ep.run_phases([("hold", 0.3), ("weld", False), ("retreat", CR.RETREAT, 0.8), ("hold", 0.5)])   # the plain let-go retreat
        out.update(decision="refuse", segs=None)
        return out
    ep.set_belief(0.5 * (c_lo + c_hi))
    m_nom = ep.m_nom
    ep.ctl.mass = pr.m_ff
    pr._ramp(m_nom, 0.3)
    ep.run_phases([("hold", 0.4)])
    ep.ctl.mass = m_nom
    a_new = min(float(a.a_plan), float(st["a_admit"]) / np.sqrt(2.0))
    new, summ = HP.segments(parts, _limits(a.cmd, a.task, a.mass_hi_kg), a_plan=a_new, cmd=a.cmd)
    assert [s.meta["part"] for s in new] == [s.meta["part"] for s in segs], "re-timed segments differ in order"
    out.update(decision="admit", a_plan=a_new, segs=new, timing={k: v for k, v in summ.items()})
    print(f"admitted: payload feedforward {m_nom:.3f} kg, crate a_plan {a_new:.3f} m/s^2", flush=True)
    return out


def src_tag(a):
    return pathlib.Path(a.solution_dir).name


def _video_recorder(ep, a):
    """wrap ep._step so every 1/fps s of sim time one frame is rendered from the room4 cameras named in a.video_cams (fixed lab cameras of
    perception/carry/plan_images, side by side).  Returns a finisher that writes the mp4 and returns dict(path, frames, fps, cams, size)."""
    import imageio
    import mujoco
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.perception.carry import plan_images as PI
    w, h = (int(v) for v in a.video_size.lower().split("x"))
    m = ep.m
    m.vis.global_.offwidth, m.vis.global_.offheight = max(w, m.vis.global_.offwidth), max(h, m.vis.global_.offheight)
    mujoco.mj_forward(m, ep.d)
    cams = {c["label"]: PI._look_free_camera(c["pos"], c["look_at"]) for c in PI.room4_cameras(m, ep.d, ep.world)}
    labels = [c.strip() for c in a.video_cams.split(",") if c.strip()]
    r = mujoco.Renderer(m, h, w)
    every = max(1, int(round(1.0 / (a.video_fps * CR.DT))))
    pathlib.Path(a.video).parent.mkdir(parents=True, exist_ok=True)
    wr = imageio.get_writer(a.video, fps=a.video_fps, codec="libx264", quality=7, macro_block_size=8)
    n = [0]
    step0 = ep._step

    def grab():
        imgs = []
        for lab in labels:
            r.update_scene(ep.d, camera=cams[lab])
            imgs.append(r.render().copy())
        wr.append_data(np.concatenate(imgs, axis=1))
        n[0] += 1

    def step():
        step0()
        if ep.k % every == 0:
            grab()

    ep._step = step
    grab()

    def finish():
        ep._step = step0
        wr.close()
        r.close()
        return dict(path=str(a.video), frames=n[0], fps=a.video_fps, cams=labels, size=[w, h], every_steps=every)
    return finish


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="box_stand", help="a base carry task of the grasp mode (box_stand, box_shelf)")
    ap.add_argument("--world", type=int, default=3)
    ap.add_argument("--nominal", type=int, default=0)
    ap.add_argument("--solution-dir", required=True)
    ap.add_argument("--cmd", type=float, required=True, help="base command x of core/base_box.box_of (no default)")
    ap.add_argument("--a-plan", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--video", default=None, help="mp4 path: render the run from room cameras (CPU rendering: run with MUJOCO_GL unset / osmesa)")
    ap.add_argument("--video-fps", type=int, default=30)
    ap.add_argument("--video-size", default="960x540", help="per camera, WxH")
    ap.add_argument("--video-cams", default="room_left,room_right", help="room4 camera labels (room_front, room_left, room_back, room_right), side by side")
    ap.add_argument("--probe", type=int, default=0, help="1 = weigh the crate after the grasp and admit / refuse on the static rows (USER 2026-11-30)")
    ap.add_argument("--contents-kg", type=float, default=None, help="replace the world's hidden contents mass [kg]")
    ap.add_argument("--mass-hi-kg", type=float, default=None, help="the carried mass the plan's kinodynamic caps are read at [kg] = the UPPER end of the weighed interval (contents + crate); default the task prior's upper end + the empty crate (never the true mass)")
    ap.add_argument("--tube", type=int, default=0, help="1 = the STELA-style tube (USER 2026-12-15): attach the planned-clearance tube to G0 / P2 (backends/tube_clearance; the base speed is limited by v_allow(r(s))), run with the believed scene = this world's MJCF")
    ap.add_argument("--mismatch-tol-m", type=float, default=None, help="TESTS ONLY: one position tolerance [m] for every entity instead of the measured error table")
    ap.add_argument("--mismatch-tol-deg", type=float, default=None, help="TESTS ONLY: one yaw tolerance [deg] instead of the measured error table")
    ap.add_argument("--noise", default=None, help="DECLARES the noise level the plan was made with, for a solution folder that carries no record (plan_meta.json / run CONFIG.json); a record that disagrees refuses. No default")
    ap.add_argument("--stop-after", default=None, help="stop after this part (e.g. G0): the rest of the plan is not run")
    ap.add_argument("--hold-dev", type=int, default=0, help="1 = record, every 0.25 s of each part, the arm geoms' displacement FK(q actual) vs FK(q commanded) (tube_clearance.arm_geom_dev): rec['arm_geom_dev_m'] = dict(max, p50, n)")
    ap.add_argument("--recheck", type=int, default=1, help="1: the timed path's coal recheck (USER 2026-11-29 'yes to 1'); its verdict is printed, the sim runs anyway")
    a = ap.parse_args(argv)
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.core import tasks as TK
    from world_model.v2.envs.table_behind.worlds import behind_world
    from world_model.v2.robots.nero_arm import travel_pose as TP
    from world_model.v2.planners import hpp_plan as HP
    seed, w = behind_world(a.task, a.world, nominal=bool(a.nominal))
    if a.contents_kg is not None:
        from dataclasses import replace
        w = replace(w, contents_kg=float(a.contents_kg))
    parts, src = load_solution(a.solution_dir)
    print(f"solution {src}", flush=True)
    if a.tube:
        from world_model.v2.backends import base_sweep as BSW
        from world_model.v2.planners import tube_attach as TA
        TA.attach_tubes(parts, BSW, w, a.task, _box(a.cmd, a.task, a.mass_hi_kg)[0], 0.0, log=lambda t_: print(t_, flush=True))      # the ONE tube attach, shared with planners/hpp_goal_planner
    segs, summ = HP.segments(parts, _limits(a.cmd, a.task, a.mass_hi_kg), a_plan=a.a_plan, cmd=a.cmd)
    kw = dict(m_hat=0.0) if a.probe else {}
    ep = CR.CarryEpisode(w, base="swerve", goal_support="counter2", start="free", hold_q=TP.tucked_q(), claw_open=1.0, **kw)
    from world_model.v2.core.types import PlanRefused as _PR
    try:
        check_world(a.solution_dir, ep, task=a.task, noise=a.noise, tol_m=a.mismatch_tol_m, tol_deg=a.mismatch_tol_deg)      # refuses solution_world_mismatch before anything runs
    except _PR as e:
        print(f"REFUSED {e.info.get('reason')}: {e}", flush=True)
        if a.out:
            pathlib.Path(a.out).write_text(json.dumps(dict(world=a.world, solution=src, refused=e.info.get("reason"), detail=str(e), rows=e.info.get("rows")), indent=1, default=str))
        return 3
    rc = None
    if a.recheck:
        from world_model.v2.core.types import PlanRefused
        from world_model.v2.planners import hpp_planner as HPL
        d = pathlib.Path(a.solution_dir)
        P = json.loads((d / "problem.json").read_text())
        rj = pathlib.Path(a.out).with_suffix(".recheck.json") if a.out else pathlib.Path(os.environ.get("TMPDIR", ".")) / "hpp_wb_recheck.json"
        try:
            res = HPL.recheck(d / "problem.json", src, HP.recheck_rows(segs, P["mapping"]), rj)
            rc = dict(ok=True, parts={n: dict(ok=v["ok"], n=v["stats"]["n_samples"], min_grown=v["stats"]["min_grown_pair_real_clearance_m"])
                                      for n, v in res["parts"].items()})
        except PlanRefused as e:
            rc = dict(ok=False, reason=e.info.get("reason"), detail=str(e)[:600])
        print(f"recheck {rc}", flush=True)
    out = dict(world=a.world, solution=src, base_cmd=a.cmd, a_plan=a.a_plan, parts={}, recheck=rc, contents_kg=float(w.contents_kg))
    if a.tube:
        from world_model.v2.robots.yor_base import clearance_probe as CP
        ep.set_believed_scene(CP.believed_from_model(ep.m, ep.d))      # believed = truth here (no map error); the card says so
    vid = _video_recorder(ep, a) if a.video else None
    p0 = ep.sb.pose()
    print(f"start base pose {np.round(p0, 4).tolist()} vs planned {np.round(parts[[n for n in HP.ORDER if n in parts][0]]['q'][0, :3], 4).tolist()}", flush=True)
    i_seg = -1
    while i_seg + 1 < len(segs):
        i_seg += 1
        sg = segs[i_seg]
        part = sg.meta["part"]
        if part == "weld_on":
            jg = parts["G2"]["q"][-1]
            ep.run_phases([("claw", 0.0, None)])
            ep.set_hold({"left": jg[4:11], "right": jg[11:18]})
            print("weld on", flush=True)
            if a.probe:
                pres = _probe(ep, a, w, seed, parts, segs)
                out["probe"] = {k: v for k, v in pres.items() if k not in ("segs", "timing")}
                if pres["decision"] != "admit":
                    ok, why = ep.in_R()
                    out["probe"]["refuse_end_in_R"] = [ok, why]
                    print(f"refused after the probe: in_R {ok} {why}", flush=True)
                    break
                segs, summ = pres["segs"], pres["timing"]
            continue
        if part == "release":
            ep.run_phases([("weld", False)])
            continue
        n0 = len(getattr(ep, "base_log", []))
        k0 = ep.k
        qerr, gdev, gwho = [], [], []

        def branch(ep_, t_rel, qerr=qerr, gdev=gdev, gwho=gwho):
            for s in ("left", "right"):
                qerr.append(float(np.abs(ep_.d.qpos[ep_.addr[s]] - ep_._cmd(s, ep_.k * CR.DT)).max()))
            if a.hold_dev:
                from world_model.v2.backends import tube_clearance as TC_
                gv, gn, gnear = TC_.arm_geom_dev(ep_, detail=True)
                gdev.append(gv)
                gwho.append(dict(t_rel=round(float(t_rel), 3), dev_mm=round(1e3 * gv, 2), geom=gn, near_carried_mm=None if gnear is None else round(1e3 * gnear, 1)))
        ep.run_phases(sg.meta["phases"], branch=branch)
        blog = getattr(ep, "base_log", [])
        bl = blog[n0] if len(blog) > n0 else None
        rec = dict(T=sg.t1, steps=ep.k - k0, timing={k: v for k, v in summ[part].items() if k != "limits"},
                   base=bl,
                   arm_err_rad_max_sampled=max(qerr) if qerr else None, viol=ep.track["viol"])
        if gdev:
            rec["arm_geom_dev_m"] = dict(max=float(max(gdev)), p50=float(np.median(gdev)), n=len(gdev), sampled="every 0.25 s of the part", samples=gwho)
        out["parts"][part] = rec
        b = rec["base"]
        print(f"{part}: T {sg.t1:.2f} s, base err p95 {1e3 * b['pos_err_m']['p95']:.1f} mm max {1e3 * b['pos_err_m']['max']:.1f} mm, yaw max "
              f"{b['yaw_err_deg']['max']:.2f} deg; arm |q - q_cmd| max (every 0.25 s) {rec['arm_err_rad_max_sampled']}; first viol {ep.track['viol']}"
              if b else f"{part}: T {sg.t1:.2f} s (still)", flush=True)
        if gdev:
            print(f"{part}: arm geom dev (FK actual vs FK commanded) max {1e3 * rec['arm_geom_dev_m']['max']:.2f} mm p50 {1e3 * rec['arm_geom_dev_m']['p50']:.2f} mm n {len(gdev)}", flush=True)
        if a.stop_after and part == a.stop_after:
            break
        if b and b.get("stop_req"):
            print(f"{part}: STOPPED along the path by {b['stop_req']['kind']} at t = {b['stop_req']['t_s']:.2f} s; the drive ends (U flag)", flush=True)
            out["stopped"] = dict(part=part, **{k: v for k, v in b["stop_req"].items()})
            break
    ep.run_phases([("hold", 0.5)])
    if vid is not None:
        out["video"] = vid()
        print(f"video {out['video']}", flush=True)
    ok, why = ep.in_R()
    out.update(in_R=ok, R_fail=why, viol=ep.track["viol"], viol_all=ep.track["viol_all"])
    if a.tube:
        out["min_clearance_m"] = float(ep.bmon.clear_min_m)             # the believed-clearance monitor's minimum while the base moved (believed = this world's MJCF; truth contact is the base_world_contact flag)
    print(f"end: in_R {ok} {why}; first viol {ep.track['viol']}; viol kinds {sorted(ep.track['viol_all'])}", flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
