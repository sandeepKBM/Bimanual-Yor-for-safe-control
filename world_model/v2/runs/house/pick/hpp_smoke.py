"""runs/house/pick/hpp_smoke.py -- mock pick (offline, no VLM, no hardware) with the whole-body HPP transit and the teleop SHIELD in the loop.  SIMULATION ONLY.

    python -m world_model.v2.runs.house.pick.hpp_smoke --scene h5 --standoff worktop --object pp_bottle
    python -m world_model.v2.runs.house.pick.hpp_smoke --scene office --standoff desk --object pp_crate

Same tick order as runs/house/teleop/web/server.py: the session's whole-body command (base twist, lift rate) -> the shield -> sim.tick; the skill hears what the shield did to it.
Reuses runs/house/pick/smoke.run_one (the mock labeller, the proposals, the success rule); only `sim.tick` is wrapped.  Row = outcome, plan time, base moved, lift, hold, shield interventions.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from world_model.v2.backends.house.teleop import sim as S
from world_model.v2.backends.house.teleop import shield as SH
from world_model.v2.executor.house.pick import session as SE
from world_model.v2.runs.house.pick import smoke as SM


def build_shield(sim):
    """the shield the teleop server builds for task=pick (runs/house/teleop/web/server.py ~lines 114-137)."""
    from world_model.v2.backends.house import arms as AR
    from world_model.v2.core.worlds import pick_placement as PD
    fpm = "live" if AR.arm_desc().kind == "nero" else "fixed"
    cfg = SH.ShieldCfg(footprint=fpm, fallback="brake")
    cfg.fp_wall = dict(x=list(PD.CHASSIS["x"]), y=list(PD.CHASSIS["y"]))
    reach = None
    if sim.occ_source == "true":
        from world_model.v2.backends.house.teleop import reach_over as RO
        reach = RO.ReachOver(sim)
    cfg.d_wall_dock = PD.PICK_D_WALL_DOCK
    sh = SH.Shield(cfg, occ=sim.occ_ctrl, a_hw=sim.a_hw, reach=reach)
    sh.docks = [tuple(sim.rig.info["spawn"])] if sim.pick_layout is None else [(so.x, so.y) for so in sim.pick_layout.standoffs.values()]
    return sh


from world_model.v2.planners.house.pick import nero_plan as NP_


def run(scene, standoff, obj, seed=0, max_s=900.0, shield=True, log=print, scan_lift=0.0, track_sim=False, record_track=False, no_pause=False, hpp_seed=0, cross_margin=True, ff=True, speed_scale=1.0, frame_cb=None):
    t0 = time.time()
    NP_.HPP_SEED = int(hpp_seed)
    from world_model.v2.executor.house.pick import skill as SKm
    SKm.ARM_FF = bool(ff)                                              # arm feed-forward from the path (user 2026-12-10); --no-ff = the old constant reference
    if speed_scale != 1.0:                                             # a slower path clock: the transit speed limits scaled (the cross-track measurement variant)
        SKm.V_JOINT *= speed_scale
        SKm.V_BASE *= speed_scale
        SKm.W_BASE *= speed_scale
        SKm.V_LIFT_PATH *= speed_scale
    from world_model.v2.backends import hpp_pick_problem as HPR_
    HPR_.USE_CROSS_CARD = bool(cross_margin)
    if no_pause:                                                       # the cross-track card measures the UNPAUSED execution: every hold threshold off for this process
        from world_model.v2.executor.house.pick import skill as SK_
        SK_.CROSS_HOLD_M = SK_.WB_HOLD_POS_M = SK_.WB_HOLD_YAW_RAD = SK_.WB_HOLD_LIFT_M = SK_.WB_HOLD_ARM_RAD = 1e9
    sim = S.TeleopSim(scene, with_people=False, task="pick", pick_table="off", seed=seed)
    if standoff:
        sim.teleport_standoff(standoff)
    ps = SE.PickSession(planner="rule", backend="mock", mock_labels=SM.LABELS, seed=seed)
    sh = build_shield(sim) if shield else None
    if sh is not None:
        from world_model.v2.backends import hpp_shield_check as HSC
        ps.path_check = lambda base, _sh=sh: HSC.check_base_path(_sh, base, lag_m=HSC.base_lag_m())
    st = dict(trace=[], lift0=float(sim.lift_h), n_tick=0, n_interv=0, max_norm=0.0, labels={}, lift_max=0.0, base0=None, base_path=0.0, last=None, t_skill0=None, t_skill1=None)
    real_tick = sim.tick

    def tick(cmd):
        sk = ps._skill
        if record_track and sk is not None:
            sk.record_track = True
        wb = sk is not None and sk.state == "TRANSIT" and getattr(sk, "_wbs", None) is not None
        cmd = ps.motion_cmd(cmd)
        safe, info = (sh.filter(sim, cmd) if sh is not None else (cmd, {}))
        if wb:
            ps.note_shield(cmd, safe, info)
            st["n_tick"] += 1
            nrm = float(info.get("intervention_norm", 0.0))
            st["max_norm"] = max(st["max_norm"], nrm)
            if nrm > 1e-3:
                st["n_interv"] += 1
                lab = str(info.get("label", ""))
                st["labels"][lab] = st["labels"].get(lab, 0) + 1
                if len(st["trace"]) < 40:
                    st["trace"].append(dict(t=round(sim.t, 2), cmd=np.round(np.r_[np.asarray(cmd.twist), cmd.lift_v], 3).tolist(), safe=np.round(np.r_[np.asarray(safe.twist), safe.lift_v], 3).tolist(), label=lab))
        o = real_tick(safe)
        if frame_cb is not None:                                          # recorder hook (runs/house/pick/hpp_video.py): read-only, after the tick
            frame_cb(sim, ps, st, info)
        p = np.asarray(sim.ctrl_pose(), float)
        if sk is not None and sk.state not in ("FAILED", "DONE_RELEASED"):
            if st["base0"] is None:
                st["base0"] = p.copy()
                st["last"] = p.copy()
            st["base_path"] += float(np.hypot(*(p[:2] - st["last"][:2])))
            st["last"] = p.copy()
            st["lift_max"] = max(st["lift_max"], float(sim.lift_h))
        return o

    sim.tick = tick
    if track_sim:                                                          # OFFLINE stand-in for a live object track (no GPU / FoundationPose): the plan sees the catalogue box at the scan pose, grown by the MEASURED
        from world_model.v2.perception.house.foundation import obj_tracker as OT   # tracker error (worst-bin MAX, as session.box_growth source "tracker"); the tracker's own pose error is NOT simulated
        ps.box_growth = dict(xy=OT.TRACK_ERR_XY_MAX_BINS[-1], z=OT.TRACK_ERR_Z_M, source="tracker")
    if scan_lift is not None:                                              # the teleop server's NERO default (PickLink scan_lift, USER 2026-12-10): lower the lift, scan, return it
        orig_propose = ps.propose

        def _lift_to(target):
            for _ in range(4000):
                e = target - sim.lift_actual()
                if abs(e) < 0.004:
                    break
                sim.tick(S.Cmd(lift_v=float(np.clip(3.0 * e, -0.06, 0.06))))
            for _ in range(25):
                sim.tick(S.Cmd())

        def propose_low(sim_, *a_, **k_):
            h0 = float(sim.lift_actual())
            _lift_to(float(scan_lift))
            out = orig_propose(sim_, *a_, **k_)
            _lift_to(h0)
            return out
        ps.propose = propose_low
    res = SM.run_one(obj, planner="rule", backend="mock", seed=seed, sim=sim, ps=ps, max_s=max_s, log=log)
    sk = res.get("info", {})
    row = dict(scene=scene, standoff=standoff, object=obj, shield=bool(shield), wall_s=round(time.time() - t0, 1))
    row["outcome"] = ("held" if res.get("success") else (res.get("failure") or (res.get("error") or "").split(":")[0] or res.get("status")))
    row["error"] = res.get("error")
    row["plan_s"] = None if res.get("plan_ms") is None else round(res["plan_ms"] / 1000.0, 1)
    row["base_moved_m"] = None if st["base0"] is None else round(float(np.hypot(*(st["last"][:2] - st["base0"][:2]))), 3)
    row["base_path_m"] = round(st["base_path"], 3)
    row["lift_cm"] = round(100.0 * (st["lift_max"] - st["lift0"]), 1)
    row["hold_s"] = res.get("hold_s")
    row["lifted_max_cm"] = res.get("lifted_max_cm")
    row["shield_interventions"] = dict(ticks_in_transit=st["n_tick"], ticks_altered=st["n_interv"], max_norm=round(st["max_norm"], 3), labels=st["labels"])
    row["timeline"] = res.get("timeline")
    row["wb"] = {k: v for k, v in (sk or {}).items() if k.startswith("wb_") or k in ("base_moved_m", "shield")}
    row["note"] = res.get("note")
    row["shield_trace"] = st["trace"]
    import mujoco
    m, d = sim.m, sim.d
    cons = []
    for i in range(d.ncon):                                              # contacts at the end of the run (diagnosis: what blocks the arm)
        c = d.contact[i]
        n1, n2 = m.geom(c.geom1).name or f"g{c.geom1}", m.geom(c.geom2).name or f"g{c.geom2}"
        b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
        if "arm" in b1 + b2:
            cons.append(f"{b1}:{n1} | {b2}:{n2} dist {c.dist * 1e3:.2f} mm")
    row["end_contacts"] = cons[:12]
    row["track_sim"] = bool(track_sim)
    row["wb_hold_ticks"] = (ps._skill.info.get("wb_hold_ticks") if ps._skill is not None else None)
    if record_track and ps._skill is not None:
        row["track_series"] = ps._skill.track_series
    row["no_pause"] = bool(no_pause)
    row["seed"] = int(seed)
    row["hpp_seed"] = int(hpp_seed)
    row["cross_margin"] = bool(cross_margin)
    row["ff"], row["speed_scale"] = bool(ff), float(speed_scale)
    row["cart_dev_max_m"] = (ps._skill.info.get("cart_dev_max_m") if ps._skill is not None else None)
    ps.close()
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="h5")
    ap.add_argument("--standoff", default="worktop")
    ap.add_argument("--object", default="pp_bottle")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-s", type=float, default=900.0)
    ap.add_argument("--no-shield", action="store_true")
    ap.add_argument("--track-sim", action="store_true", help="plan with the catalogue box + the measured tracker error (offline stand-in for a live track)")
    ap.add_argument("--scan-lift", default="0.0", help="lift [m] the scan is taken at (the server default 0.0), or none")
    ap.add_argument("--record-track", action="store_true", help="per-tick whole-body tracking rows in the output (the cross-track card)")
    ap.add_argument("--no-pause", action="store_true", help="switch the path-clock holds off (the card measures the unpaused execution)")
    ap.add_argument("--hpp-seed", type=int, default=0, help="the HPP planner's random seed (different paths for the same problem)")
    ap.add_argument("--no-cross-margin", action="store_true", help="plan the transit at CLEARANCE_MIN only (the card harness)")
    ap.add_argument("--no-ff", action="store_true", help="old constant arm reference (no feed-forward)")
    ap.add_argument("--speed-scale", type=float, default=1.0, help="scale of the whole-body path speed limits (slower clock)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    from world_model.v2.core.config import override
    with override(arms="nero"):                                            # the teleop's NERO arms (the server's --arms nero)
        row = run(a.scene, a.standoff, a.object, a.seed, a.max_s, not a.no_shield, scan_lift=None if a.scan_lift == "none" else float(a.scan_lift), track_sim=a.track_sim, record_track=a.record_track, no_pause=a.no_pause, hpp_seed=a.hpp_seed, cross_margin=not a.no_cross_margin, ff=not a.no_ff, speed_scale=a.speed_scale)
    print(json.dumps(row, indent=1, default=str), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(row, open(a.out, "w"), indent=1, default=str)
    return row


if __name__ == "__main__":
    main()
