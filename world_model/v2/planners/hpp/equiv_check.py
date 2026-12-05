"""equiv_check.py -- STANDALONE (runs in the HPP env, planners.hpp.HPP_PYTHON).  SIMULATION ONLY.  The equivalence gate of the collision speed-ups.

    HPP_PYTHON equiv_check.py <exact problem.json> <fast problem.json> <out.json> [--lines N] [--seed S] [--time-n K]

The two problem files are built from the same world, one with grow_mode "exact" (23 pieces per box, BVH robot meshes) and one with "swept" (one Box
with
a swept-sphere radius per obstacle, Convex robot meshes).  For each scene (P1 = still + base locked at the start; P3 = still + base locked at the
goal; P2 = move, base free) it draws random lines q_a -> q_b (q_a valid in the exact scene, q_b random), bisects the line on the EXACT verdict to the
collision boundary, and takes configs at physical offsets around it (1e-7 .. 5 cm of tool-tip-scale motion).  Both scenes judge every config with
Problem.isConfigValid; for each config the coal distances of the pair classes (the server's Stats) are compared too.
near-contact = |min over the classes grown (robot or crate vs a grown obstacle: distance to the REAL box minus grow_m), robot_crate and self of the
exact clearance| < NEAR_M.  The classes real (the crate resting on its support) and floor (the wheels on the floor) sit at about 0 in every
config by construction and are left out of it.
-> out.json: per scene n, n_near, n_valid, mismatches (list), max |d_exact - d_fast| per pair class (both configs separated: max_dd_free; a
penetrating one: max_dd_pen, a depth,
not a clearance), solver-band count, times (p50 / p95 ms) of
isConfigValid on the exact and the fast scene over --time-n valid configs.
FINDING (11-28, both scenes alike): Problem.isConfigValid is STATEFUL.  After a call that returned valid, a config that penetrates a pair by a few mm
(measured: crate vs the real support, 2.5 mm) is reported valid; after a call on a deeply colliding config it is reported invalid, correctly.
So every verdict here is taken right after `reset` (a call on a config that collides deeply: the crate 0.3 m down); the plain sequence
verdicts are counted apart (lag_*).  The reset verdict is also checked against the pure coal distances of the same config (truth_*).
"""
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import server as S                                    # noqa: E402

NEAR_M = 0.01                 # USER 2026-11-28: near-contact = within 1 cm of the collision threshold
# USER 2026-11-28 (test bound, 10 um; coal's GJK tolerance is 1e-6): a verdict flip with |clearance| below it is the solver band, counted apart
BAND_M = 1e-5
OFFSETS_M = (-5e-2, -1e-2, -1e-3, -1e-5, -1e-7, 0.0, 1e-7, 1e-5, 1e-3, 1e-2, 5e-2)   # physical offsets along the line past the boundary


def reset_config(ex, q):
    """a deeply colliding config (the crate 0.3 m below q's): calling isConfigValid on it first makes the next verdict correct."""
    r = q.copy()
    r[-5] -= 0.3                                                   # USER 2026-11-28: the reset move
    return r


def scenes(P):
    bs, bg = S.base_q(P["start_base_pose"]), S.base_q(P["goal"]["base_pose"])
    return [("P1", "still", bs, "start"), ("P3", "still", bg, "goal"), ("P2", "move", None, None)]


def normalise(q, ctx):
    q = q.copy()
    lo, hi = np.array(ctx.d.model().lowerPositionLimit), np.array(ctx.d.model().upperPositionLimit)
    q = np.clip(q, lo, hi)
    for i, j in ((2, 3),):
        n = np.hypot(q[i], q[j])
        if n > 1e-9:
            q[i], q[j] = q[i] / n, q[j] / n
    n = np.linalg.norm(q[-4:])
    q[-4:] = q[-4:] / n if n > 1e-9 else (0, 0, 0, 1)
    return q


def clear_min(st, q):
    """-> (min over the threshold classes of the clearance (grown pairs: real distance - grow_m), dict class -> value); classes capped at PRUNE_M."""
    b = st.clearance([st.ctx.cq(q)])                               # q is FULL; an anchored ctx drops its locked entries
    d = {c: b[c][0] for c in b}
    d["grown"] = d["grown"] - float(st.ctx.P["envs"][st.ctx.env]["grow_m"])
    return min(d[c] for c in ("grown", "robot_crate", "self")), d


def rigid_base(q, P, b):
    """q with the base moved to the planar pose b = (x, y, yaw) and the crate carried rigidly with it (the arms keep their hold joints)."""
    q = q.copy()
    b0 = np.array(P["start_base_pose"])
    d = np.array(b) - b0
    c, sn = np.cos(d[2]), np.sin(d[2])
    cx, cy = q[-7] - b0[0], q[-6] - b0[1]
    q[-7], q[-6] = b0[0] + c * cx - sn * cy + d[0], b0[1] + sn * cx + c * cy + d[1]
    half = 2 * np.arctan2(q[-2], q[-1]) + d[2]
    q[-2], q[-1] = np.sin(half / 2), np.cos(half / 2)
    q[0], q[1], q[2], q[3] = b[0], b[1], np.cos(b[2]), np.sin(b[2])
    return q


def draw_pair(P, ex, rng, scene):
    """q_a (valid in the exact scene).  P1: the start hold config + arm noise; P3: the same with the base at the goal and the crate
    at the goal pose; P2: the base at a random pose between start and goal, the crate rigid with it."""
    q0 = ex.q0
    arms = P["mapping"]["left"] + P["mapping"]["right"]
    lo, hi = np.array(ex.d.model().lowerPositionLimit), np.array(ex.d.model().upperPositionLimit)
    for _ in range(400):
        qa = q0.copy()
        if scene[0] == "P3":
            qa[-7:] = P["goal_crate_pose"]
        if scene[0] == "P2":
            b0, b1 = np.array(P["start_base_pose"]), np.array(P["goal"]["base_pose"])
            s = rng.uniform(0.0, 1.0)
            qa = rigid_base(qa, P, b0 + (b1 - b0) * s + rng.normal(0, 0.1, 3))
            qa[-5] += rng.uniform(0.0, 0.1)                       # crate raised (the chain is not enforced: collision verdicts only)
        for i in arms:
            qa[i] += rng.normal(0, 0.1)
        qa = normalise(qa, ex)
        if ex.valid(qa)[0]:
            break
    else:
        return None
    return qa


def draw_qb(P, ex, rng, scene, qa):
    """a random end point of the line from qa."""
    arms = P["mapping"]["left"] + P["mapping"]["right"]
    lo, hi = np.array(ex.d.model().lowerPositionLimit), np.array(ex.d.model().upperPositionLimit)
    qb = qa.copy()
    for i in arms:
        qb[i] = rng.uniform(max(lo[i], -3.0), min(hi[i], 3.0)) if rng.uniform() < 0.3 else qa[i] + rng.normal(0, 0.5)
    if scene[1] == "move":
        qb[0] += rng.uniform(-0.5, 0.5)
        qb[1] += rng.uniform(-0.5, 0.5)
        yaw = np.arctan2(qa[3], qa[2]) + rng.uniform(-0.5, 0.5)
        qb[2], qb[3] = np.cos(yaw), np.sin(yaw)
    qb[-7:-4] += rng.normal(0, 0.15, 3)
    return normalise(qb, ex)


def check_scene(P, Pf, scene, n_lines, rng, time_n, anchor=False):
    """anchor=False: a locked base held by equal joint bounds; anchor=True: the locked base loaded as an anchor (what the planner uses since
    11-28).  The configs are drawn and normalised in the FULL q of the bounds-lock context `dr` either way; verdicts come from ex / fa."""
    name, env, lock, rest = scene
    dr = S.Ctx(P, env, lock, rest, name, anchor=False)
    ex = S.Ctx(P, env, lock, rest, name, anchor=True) if anchor else dr
    fa = S.Ctx(Pf, env, lock, rest, name, anchor=anchor)
    st_e, st_f = S.Stats(ex), S.Stats(fa)
    rec = dict(scene=name, env=env, anchor=bool(anchor), n=0, n_near=0, n_near_grown=0, n_valid=0, lag_flips_exact=0, lag_flips_fast=0, plain_flips_exact_vs_fast=0,
               truth_flips_exact=0, truth_flips_fast=0, truth_flips_exact_out_of_band=0, truth_flips_fast_out_of_band=0, mismatches=[], solver_band=0,
               pairs_exact=len(ex.gm.collisionPairs),
               pairs_fast=len(fa.gm.collisionPairs), fast_info=fa.fast, max_dd_free={}, max_dd_pen={}, lines=0)
    valid_qs = []
    t0 = time.time()
    for _ in range(n_lines):
        qa = draw_pair(P, dr, rng, scene)
        if qa is None:
            continue
        for _ in range(10):                                  # an INVALID end point: the line crosses the boundary
            qb = draw_qb(P, dr, rng, scene, qa)
            if not ex.valid(qb)[0]:
                break
        L = float(np.linalg.norm(qb - qa))
        if L < 1e-6:
            continue
        if ex.valid(qb)[0]:
            lo_s, hi_s = 1.0, 1.0                      # no boundary on this line: the end point only
        else:
            lo_s, hi_s = 0.0, 1.0
            for _ in range(34):
                mid = 0.5 * (lo_s + hi_s)
                if ex.valid(normalise(qa + mid * (qb - qa), dr))[0]:
                    lo_s = mid
                else:
                    hi_s = mid
        rec["lines"] += 1
        for off in OFFSETS_M:
            s = float(np.clip(0.5 * (lo_s + hi_s) + off / max(L, 1e-9), 0.0, 1.0))
            q = normalise(qa + s * (qb - qa), dr)
            qr = reset_config(ex, q)
            ve0, vf0 = ex.valid(q), fa.valid(q)                    # plain: whatever state the previous call left
            ex.valid(qr)
            fa.valid(qr)
            ve, vf = ex.valid(q), fa.valid(q)                      # after the reset call: the verdicts used
            rec["lag_flips_exact"] += int(ve0[0] != ve[0])
            rec["lag_flips_fast"] += int(vf0[0] != vf[0])
            rec["plain_flips_exact_vs_fast"] += int(ve0[0] != vf0[0])
            dmin, de = clear_min(st_e, q)
            _, df = clear_min(st_f, q)
            rec["n"] += 1
            tr_e = bool(min(de.values()) >= 0.0)                   # pure coal distances: collision iff some class is below 0
            tr_f = bool(min(df.values()) >= 0.0)
            for lab, v, tr, dd in (("exact", ve[0], tr_e, de), ("fast", vf[0], tr_f, df)):
                if v != tr:
                    rec[f"truth_flips_{lab}"] += 1
                    if min(abs(x) for x in dd.values()) > BAND_M:
                        rec[f"truth_flips_{lab}_out_of_band"] += 1
            rec["n_valid"] += int(ve[0])
            near = abs(dmin) < NEAR_M
            rec["n_near"] += int(near)
            rec["n_near_grown"] += int(abs(de["grown"]) < NEAR_M)
            for c in de:
                if de[c] < S.PRUNE_M - 1e-9 or df[c] < S.PRUNE_M - 1e-9:
                    k = "max_dd_free" if de[c] > 0.0 and df[c] > 0.0 else "max_dd_pen"      # both separated | at least one penetrating
                    rec[k][c] = max(rec[k].get(c, 0.0), abs(de[c] - df[c]))
            if ve[0] != vf[0]:
                # the verdict flipped: the solver band when every pair class clearance is within BAND_M of 0 at the boundary class
                in_band = bool(abs(dmin) <= BAND_M)
                rec["solver_band"] += int(in_band)
                rec["max_mismatch_clearance_m"] = max(rec.get("max_mismatch_clearance_m", 0.0), abs(float(dmin)))
                rec["mismatches"].append(dict(exact=bool(ve[0]), fast=bool(vf[0]), min_clearance_m=float(dmin), in_band=in_band,
                                              q=[float(v) for v in q], exact_rep=ve[1][:120],
                                              fast_rep=vf[1][:120]))
            if ve[0] and len(valid_qs) < time_n:
                valid_qs.append(q)
        if rec["n"] >= 10 ** 9:
            break
    rec["check_s"] = time.time() - t0
    for lab, c in (("exact", ex), ("fast", fa)):
        ts = []
        for q in valid_qs:
            t = time.perf_counter()
            c.p.isConfigValid(q)
            ts.append((time.perf_counter() - t) * 1e3)
        rec[f"time_ms_{lab}"] = dict(n=len(ts), p50=float(np.percentile(ts, 50)) if ts else None, p95=float(np.percentile(ts, 95)) if ts else None)
    return rec


def main():
    a = sys.argv
    P, Pf = json.load(open(a[1])), json.load(open(a[2]))
    n_lines = int(a[a.index("--lines") + 1]) if "--lines" in a else 100
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 0
    time_n = int(a[a.index("--time-n") + 1]) if "--time-n" in a else 60
    only = a[a.index("--only") + 1].split(",") if "--only" in a else None
    anchor = bool(int(a[a.index("--anchor") + 1])) if "--anchor" in a else False
    rng = np.random.default_rng(seed)
    out = dict(seed=seed, lines_per_scene=n_lines, offsets_m=list(OFFSETS_M), near_m=NEAR_M, band_m=BAND_M, scenes=[])
    for sc in scenes(P):
        if only and sc[0] not in only:
            continue
        r = check_scene(P, Pf, sc, n_lines, rng, time_n, anchor=anchor)
        out["scenes"].append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "mismatches"}), "mismatches", len(r["mismatches"]), flush=True)
        S._write_sol(out, a[3])
    S._write_sol(out, a[3])


if __name__ == "__main__":
    main()
