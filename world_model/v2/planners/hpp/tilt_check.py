"""tilt_check.py -- STANDALONE (no repo imports; runs in the HPP env, planners.hpp.HPP_PYTHON): the claw tilt of a grasp-mode problem.json (server.py claw_tilts / tilted_grasps / sample_junction).  SIMULATION ONLY.

    HPP_PYTHON tilt_check.py <abs problem.json> <abs out.json> [tilt deg ...]

1. natural   JG sampled with the claw tilt FREE (the masked grasp): the tilts it came out at (server.claw_tilts), the pivot / off-axis residuals.
2. fixed     for every tilt given: JG re-projected with BOTH claws at that tilt (server.Ctx.projector(tilts=)): the tilts read back, the pivot / off-axis residuals and each claw's world approach
             direction (server.approach_dir).
   in_range = server.tilt_in_range (the exact user range), jg_accepts = the JG acceptance (the inner range [lo + tol, hi - tol]).
3. rejected  the same JG draw with the problem's tilt range narrowed to [hi + 5, hi + 10] deg (the natural tilt is outside): sample_junction must return no config and count the rejections in fails["tilt"].
Writes {"natural": ..., "fixed": {tilt: ...}, "rejected": {...}, "crate_pose": [...], "range_deg": [...]} (the world frame of the crate pose is the problem's; the test compares with nyu_hold's convention)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server as S                                           # noqa: E402

P = json.load(open(sys.argv[1]))
outp = sys.argv[2]
tilts = [float(v) for v in sys.argv[3:]]
cpp = S.rest_crate(P)
P["crate_pose"] = cpp
ctx = S.Ctx(P, "still", None, "start", "Gs")
bq = S.base_q(P["start_base_pose"])
guess = P["grasp"].get("seed_q")
cfg = S.tilt_cfg(P)
q, info = S.sample_junction(P, ctx, "JG", 30_000, bq=bq, tries=40, guess_q=guess)
res = dict(free_crate_raises=None, range_deg=cfg["range_deg"], crate_pose=[float(v) for v in cpp], natural=None, fixed={}, rejected=None)
if q is not None:
    tt = S.claw_tilts(ctx, ctx.cq(q))
    res["natural"] = dict(tries=info["tries"], tilt=tt)
    lo, hi_ = np.array(ctx.d.model().lowerPositionLimit), np.array(ctx.d.model().upperPositionLimit)
    arms = P["mapping"]["left"] + P["mapping"]["right"]
    rng = np.random.default_rng(0)
    for t in tilts:
        row = dict(projected=False, starts=0)
        for trial in range(20):                                      # the straight start can sit in a local trap (symmetric arms); noisy starts (arm_noise_rad) as sample_junction's
            q2 = q.copy()
            if trial:
                for i in arms:
                    q2[i] = float(np.clip(q[i] + rng.normal(0.0, float(P["sampling"]["arm_noise_rad"])), lo[i], hi_[i]))
            row["starts"] = trial + 1
            if ctx.projector(bq, cpp, lock_base=True, tilts={"left": t, "right": t}).apply(q2):
                tr = S.claw_tilts(ctx, ctx.cq(q2))
                row.update(projected=True, tilt=tr, approach={s: [float(v) for v in S.approach_dir(P, ctx, q2, s)] for s in ("left", "right")}, chain_error=ctx.chain_error(q2),
                           in_range=S.tilt_in_range(cfg, tr), jg_accepts=S.tilt_in_range(cfg, tr, inner=True), finger_theta=S.finger_thetas(cfg, tr),
                           arms={s: [float(v) for v in q2[P["mapping"][s]]] for s in ("left", "right")})
                break
        res["fixed"][f"{t:g}"] = row
    try:                                                              # the tilted projection drops crate_level: it must refuse a free crate (review finding 6)
        ctx.projector(bq, cpp, lock_crate=False, tilts={"left": 0.0, "right": 0.0})
        res["free_crate_raises"] = False
    except ValueError:
        res["free_crate_raises"] = True
    P4 = json.loads(json.dumps(P))                                    # the closed-claw vs crate check: an impossible 1 m clearance must reject every JG (fails["claw_crate"]) and the refusal reason is claw_crate_collision
    P4["grasp"]["tilt"]["claw_crate_clear_m"] = 1.0
    ctx4 = S.Ctx(P4, "still", None, "start", "Gs")
    q4, info4 = S.sample_junction(P4, ctx4, "JG", 30_000, bq=bq, tries=10, guess_q=guess)
    res["claw_crate_refusal"] = dict(config_returned=q4 is not None, fails=info4.get("fails"), reason=S.junction_refusal("G1", "x", dict(fails=info4.get("fails"))).reason)
    res["claw_crate_clear_nominal_m"] = S.claw_crate_clear(ctx, S.set_fingers(cfg, q, S.finger_thetas(cfg, tt)))
    hi = float(cfg["range_deg"][1])
    P2 = json.loads(json.dumps(P))
    P2["grasp"]["tilt"]["range_deg"] = [hi + 5.0, hi + 10.0]
    q3, info3 = S.sample_junction(P2, ctx, "JG", 30_000, bq=bq, tries=10, guess_q=guess)
    res["rejected"] = dict(config_returned=q3 is not None, fails=info3.get("fails"))
json.dump(res, open(outp, "w"))
print(json.dumps({k: v for k, v in res.items() if k in ("rejected",)}))
