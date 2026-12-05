"""Owner gate M4 + M5 (11-20): the crate-size 3x3x3 grid in the mass-model vertex set, and the tilt-measurement worlds drawn from the measured geometry set.  SIMULATION ONLY, no network.
PYTHONPATH=. python -m pytest -q -p no:cacheprovider world_model/v2/adapters/tests/test_set_mass_tilt_gate.py
FULL gate (owner, many cores):  PYTHONPATH=. python -m world_model.v2.adapters.tests.test_set_mass_tilt_gate --worlds 5 --n-random 200 --procs 32 --out DIR

M4 (kind C, guarantee as today: sampled card x contents vertices; now also sampled over the crate-size vertices)
  1. test_truth_backend_unchanged        size_vertices(sim world) = [("truth", world)]; mass_models = [mass_model]; worst_row of one row is that row; spec_from_cell unchanged
  2. test_set_vertices_are_the_corners   size_vertices(GeomWorld) = the 3x3x3 lo/mid/hi grid of sx, sy, sz (27 worlds), each box_outer inside the set
  3. test_set_spec_needs_a_vertex_world  spec_from_cell of a box task on a set world refuses (the crate size would be silently nominal)
  4. test_worst_vertex_vs_random_members per row (base_tip, base_torque) x command: the worst margin over the vertices <= the margin at N_RANDOM random members of G (crate size uniform in
                                         its interval, rng default_rng(SEED)), on sets from N_WORLDS study worlds; the counts and n are printed
  5. test_wrappers_return_the_worst      base_envelope.pick_command / torque_row and base_tip_model.pick_command on a GeomWorld return the worst vertex's row (= the min margin of the per-vertex rows)
M5 (kind D, guarantee MEASURED, sampled, n stated)
  6. test_members_in_set_and_seeds       set_members: n stated, the first 8 are the corners, the rest random, every field inside its interval, geometry fields inside G, same seeds for two plan ids
  7. test_missing_field_refuses          a field without a reading -> GeometryMissing from set_members
  8. test_measure_plan_small_run         measure_plan(world_set=G, n=N_TILT) twice with two plan ids: both records state n, the same seeds and members (labels), members inside G; the carries ran
"""
import argparse
import dataclasses
import glob
import itertools
import json
import os
import sys
import time

import numpy as np
import pytest

from world_model.v2.core import geometry as G
from world_model.v2.backends import geom_world as GW
from world_model.v2.backends.base_tip_model import BASE_TIP_SET_ALLOWANCE_M as BT_ALLOW      # ASSUMED (user 11-20) 2 mm, base_tip set rows only

HERE = os.path.dirname(os.path.abspath(__file__))
_REL = os.path.join("world_model", "v2", "nero", "results", "geom_noise_2026-11-19", "fill_1120b")
_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
_CANDS = [os.path.join(_ROOT, _REL), os.path.join(_ROOT, "..", "m7-probe", _REL), os.path.join(_ROOT, "..", "basestop-1116", _REL),
          "/common/users/ss5772/bimanual/.claude/worktrees/basestop-1116/" + _REL]
STUDY = next((os.path.normpath(c) for c in _CANDS if glob.glob(os.path.join(c, "runs", "*.json"))), None)
pytestmark = pytest.mark.skipif(STUDY is None, reason="scene-study runs/ not found")

TASK, CRATE, START, GOAL = "box_bookcase", "crate", "counter", "bookcase_l1_floor"
F7 = G.FIELDS
CMDS = (0.25, 0.5)             # the base commands the rows are compared at (grid points of core/base_box.CARD_GRID, both usable in the installed acceleration card)
ACC_SOURCE = "measured"      # the installed MPC acceleration card (core/results.BASE_ACCEL_CARD)
N_WORLDS = 5                    # study worlds (sets) in the gate; the owner run uses --worlds
N_RANDOM = 4                    # random members per set in the pytest run (ASSUMED, cost: a build is ~5 s); the owner run uses 200
SEED = 20261120                 # rng seed of the random sizes: default_rng(SEED + world index)
M5_WORLD = 2                    # study world whose planning point compiles the carry plan (checked 11-20: worlds 2 and 3 do; 0, 1, 4 do not: no hold pose / SRS limit)
N_TILT = 2                      # carries of the small M5 run (ASSUMED test size; the production default is tilt_measure.N_PLAN_DEFAULT = 20)
NOISE, SEED_REC = "zed2i_lab", 0
EPS = 1e-9
CELLS = {"prior": (0.5, 5.0), "light": (0.5, 1.0)}      # contents mass boxes [kg] of the rows: the whole prior (all rows fail there: negative margins) and a light cell (positive margins)


def _tables(hw):
    return ({e: {f: v["max"] for f, v in fl.items() if f in F7} for e, fl in hw.items()}, {e: {f: v["n"] for f, v in fl.items() if f in F7} for e, fl in hw.items()})


def _record(w):
    return json.load(open(os.path.join(STUDY, "runs", f"box_bookcase_w{w}_{NOISE}_s{SEED_REC}.json")))


def _set_from(rec, drop=None):
    """GeometrySet exactly as geom_probe_run.run_scene builds it: value +- the noise level's half-width table (max over n of the noise study)."""
    hw = json.load(open(os.path.join(STUDY, f"halfwidth_{rec['noise']}.json")))
    et, nt = _tables(hw)
    g = G.GeometrySet()
    for name, fl in rec["entities"].items():
        g.add_entity(name, "object" if name == CRATE else "support" if name in (START, GOAL) else "obstacle", ("carried",) if name == CRATE else ("goal_support",) if name == GOAL else ())
        for f in F7:
            if drop == (name, f) or f not in fl or f not in et.get(name, {}):
                continue
            g.add_reading(name, f, G.Reading("measure_scene", float(fl[f]["value"]), float(et[name][f]), "sampled", f"study_fill {rec['noise']}", nt[name][f]))
    return g


def _gw(w, drop=None):
    return GW.GeomWorld(_set_from(_record(w), drop=drop), TASK)


# ------------------------------------------------------------------------------------------------------------------------------ the member evaluation (top level: picklable)
def _eval_member(args):
    """(point world pw, crate size) -> {cmd: {"base_tip": margin, "base_torque": margin}} on the single sim world pw with box_outer = size (the truth-backend rows, unchanged code)."""
    pw, size = args
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.backends import contents_specs as CS
    from world_model.v2.backends import base_tip_model as BT
    from world_model.v2.backends import base_envelope as BE
    from world_model.v2.core.worlds import objects as OB
    from world_model.v2.checks import base_tip as BTIP
    from world_model.v2.checks import base_motion as BM
    w = dataclasses.replace(pw, box_outer=tuple(float(x) for x in size))
    ctrs = {k: CS.contents_at(OB.boxed(*c).contents, w) for k, c in CELLS.items()}
    try:
        mm, env = BT.mass_model(TASK, w), BE.BaseEnvelope(TASK, w)
    except NH.GraspUnreachable as e:           # no hold pose on this crate: the row cannot be built (the checkers refuse such a world); reported, never skipped silently
        return dict(error=str(e)[:80])
    out = {}
    for L in CMDS:
        acc = BT.accels(L, ACC_SOURCE)
        out[L] = {f"{row}@{k}": f(ctr) for k, ctr in ctrs.items()
                  for row, f in (("base_tip", lambda c: BTIP.tip_row(mm, c, BT.polygons(TASK), acc).margin), ("base_torque", lambda c: BM.torque_row(env, c, acc).margin))}
    return out


def _map(fn, jobs, procs):
    if procs <= 1:
        return [fn(j) for j in jobs]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=3) as pool:
        return pool.map(fn, jobs, chunksize=1)


def compare(n_worlds, n_random, procs, first=0, last=49):
    """the first n_worlds study worlds (index first..last) whose size vertices ALL have a hold pose; per world: margins at the size vertices and at n_random random sizes ->
    list of dict(world, n_vertices, n_random, n_random_built, per (command, row): worst_vertex, min_random, holds).  Worlds with an unbuildable vertex are recorded in `skipped`
    (the set backend refuses them: GraspUnreachable).  -> (results, skipped)."""
    from world_model.v2.backends import contents_specs as CS
    out, skipped = [], []
    explicit = not isinstance(n_worlds, int)          # a list of study world indices: exactly those (unbuildable ones are skipped and listed)
    for w in (list(n_worlds) if explicit else range(first, last + 1)):
        if not explicit and len(out) >= n_worlds:
            break
        gw = _gw(w)
        sv = CS.size_vertices(gw)
        pw = GW.point_world(gw)
        r0 = _eval_member((pw, tuple(sv[0][1].box_outer)))          # the midpoint first: no hold pose there = skip the world without building the other 26 grid points
        if "error" in r0:
            skipped.append(dict(world=w, unbuildable_vertices=["mid"], n_vertices=len(sv)))
            continue
        rv = [r0] + _map(_eval_member, [(pw, tuple(x.box_outer)) for _, x in sv[1:]], procs)
        bad = [l for (l, _), r in zip(sv, rv) if "error" in r]
        if bad:
            skipped.append(dict(world=w, unbuildable_vertices=bad, n_vertices=len(sv)))
            continue
        b = GW.object_box_bounds(gw)
        rng = np.random.default_rng(SEED + w)
        sizes = [tuple(float(rng.uniform(*b[f])) for f in ("sx", "sy", "sz")) for _ in range(n_random)]
        rr_all = _map(_eval_member, [(pw, s) for s in sizes], procs)
        rr = [r for r in rr_all if "error" not in r]
        rec = dict(world=w, n_vertices=len(sv), n_random=n_random, n_random_built=len(rr), seed=SEED + w, labels=[l for l, _ in sv], rows={})
        for L in CMDS:
            for row in [f"{r_}@{k}" for k in CELLS for r_ in ("base_tip", "base_torque")]:
                wv = min(r[L][row] for r in rv)
                if row.startswith("base_tip"):      # the set's base_tip margin carries the ASSUMED allowance (user 11-20); base_torque none
                    wv -= BT_ALLOW
                mr = min(r[L][row] for r in rr) if rr else float("inf")
                rec["rows"][f"{L}.{row}"] = dict(worst_vertex=wv, min_random=mr, holds=bool(wv <= mr + EPS), violation=max(0.0, float(wv - mr)), vertex_margins=[r[L][row] for r in rv])
        out.append(rec)
    return out, skipped


# ------------------------------------------------------------------------------------------------------------------------------ M4
def test_truth_backend_unchanged():
    from world_model.v2.backends import contents_specs as CS
    from world_model.v2.backends import base_tip_model as BT
    from world_model.v2.checks.row import Row
    w = CS.build_world(TASK)
    assert CS.size_vertices(w) == [("truth", w)] and CS.size_vertices(None) == [("truth", None)]
    mm = BT.mass_model(TASK, w)
    (lab, mm2), = BT.mass_models(TASK, w)
    assert lab == "truth" and np.array_equal(mm.m, mm2.m) and np.array_equal(mm.p, mm2.p)
    r = Row("x", True, 1.0, "m", "sampled")
    assert CS.worst_row([r], ["truth"]) is r
    sp = CS.spec_from_cell(TASK, 0.5, 1.0, world=w)
    assert tuple(sp.contents.P.shape) == (8, 3) and not CS.is_set_world(w)


def test_set_vertices_are_the_corners():
    from world_model.v2.backends import contents_specs as CS
    n_ok = 0
    for w in range(N_WORLDS):
        gw = _gw(w)
        sv = CS.size_vertices(gw)
        b = GW.object_box_bounds(gw)
        sizes = {tuple(x.box_outer) for _, x in sv}
        grid = {tuple(0.5 * sum(b[f]) if k == 1 else b[f][k // 2] for f, k in zip(("sx", "sy", "sz"), ks)) for ks in itertools.product((0, 1, 2), repeat=3)}
        assert sv[0][0] == "mid" and len(sv) == 27
        assert grid <= sizes, w
        assert all(all(b[f][0] - EPS <= s <= b[f][1] + EPS for f, s in zip(("sx", "sy", "sz"), sz)) for sz in sizes)
        mid = tuple(0.5 * sum(b[f]) for f in ("sx", "sy", "sz"))
        assert any(np.allclose(s, mid) for s in sizes)
        n_ok += 1
    print(f"\nsize vertices = 3x3x3 grid lo/mid/hi (sx, sy, sz) = 27 worlds: checked on {n_ok} study worlds (set of zed2i_lab seed 0)")


def test_set_spec_needs_a_vertex_world():
    from world_model.v2.backends import contents_specs as CS
    with pytest.raises(ValueError):
        CS.spec_from_cell(TASK, 0.5, 1.0, world=_gw(0))


def test_worst_vertex_vs_random_members():
    t0 = time.time()
    res, skipped = compare(N_WORLDS, N_RANDOM, procs=4)
    assert len(res) == N_WORLDS, (len(res), skipped)
    n_hold = n_all = 0
    for r in res:
        for k, v in r["rows"].items():
            n_all += 1
            n_hold += v["holds"]
            print(f"world {r['world']} {k:16s} worst vertex {v['worst_vertex']:+.5f}  min over {r['n_random']} random {v['min_random']:+.5f}  holds={v['holds']}  ({r['n_vertices']} vertices)")
    viol = max(v["violation"] for r in res for v in r["rows"].values())
    print(f"M4: largest residual violation (worst vertex - {BT_ALLOW * 1e3:.1f} mm allowance on base_tip rows (ASSUMED user 11-20), minus the worst random member; > 0 = a member is worse) = {viol:.5f}")
    for r in res:
        print(f"M4: world {r['world']} residual violation per row: " + (", ".join(f"{k} {v['violation']:.5f}" for k, v in r["rows"].items() if v["violation"] > 0) or "none"))
    print(f"M4: worst vertex <= the margin at the random members in {n_hold}/{n_all} (world x command x row); n_random = {N_RANDOM} per world (built: {[r['n_random_built'] for r in res]}), "
          f"seed {SEED} + world; worlds {[r['world'] for r in res]}; skipped (a vertex has no hold pose, refused): {skipped}; {time.time() - t0:.0f} s")
    assert n_hold == n_all


def test_wrappers_return_the_worst():
    from world_model.v2.backends import contents_specs as CS
    from world_model.v2.backends import base_tip_model as BT
    from world_model.v2.backends import base_envelope as BE
    from world_model.v2.core.worlds import objects as OB
    gw = _gw(1)           # world 1: every size vertex has a hold pose (world 0 has none at its midpoint)
    sv = CS.size_vertices(gw)
    contents = OB.boxed(*CELLS["light"]).contents
    per = [_eval_member((GW.point_world(gw), x.box_outer)) for _, x in sv]
    shifts = OB.com_shifts(CS.com_offset_hw(gw))       # base_tip set rows: worst over size vertices x the 8 COM corners (G2b, user 11-20); base_torque is unchanged

    def tip_worst(L):
        from world_model.v2.checks import base_tip as BTIP
        acc, vals = BT.accels(L, ACC_SOURCE), []
        for _, w in sv:
            mm0, c0 = BT.mass_model(TASK, w), CS.contents_at(contents, w)
            for _, sh in shifts:
                c = c0 if not np.any(sh) else OB.Contents(c0.m_lo, c0.m_hi, np.asarray(c0.P, float) + sh, dict(c0.labels))
                vals.append(BTIP.tip_row(BT.shift_mass_model(mm0, sh), c, BT.polygons(TASK), acc).margin)
        return min(vals)
    tipw = {L: tip_worst(L) - BT_ALLOW for L in CMDS}
    lvl, rows = BE.pick_command(TASK, type("S", (), {"contents": contents})(), CMDS, ACC_SOURCE, world=gw)
    for L in CMDS:
        for row in ("base_tip", "base_torque"):
            want = tipw[L] if row == "base_tip" else min(p[L][f"{row}@light"] for p in per)      # base_envelope.pick_command: base_tip = base_tip_model's row (size vertices x 8 COM corners, minus the ASSUMED allowance); base_torque = size vertices
            assert rows[L][row].margin == pytest.approx(want, abs=1e-9), (L, row)
            sv_info = rows[L][row].assumptions["size_vertices"]
            assert sv_info["n_vertices"] == len(sv) * (len(shifts) if row == "base_tip" else 1) and rows[L][row].guarantee in ("sampled",)
    tq = BE.torque_row(TASK, contents, CMDS[-1], ACC_SOURCE, world=gw)
    assert tq.margin == pytest.approx(min(p[CMDS[-1]]["base_torque@light"] for p in per), abs=1e-9)
    l2, trows = BT.pick_command(TASK, type("S", (), {"contents": contents})(), CMDS, ACC_SOURCE, world=gw)
    for L in CMDS:
        assert trows[L].margin == pytest.approx(tipw[L], abs=1e-9)
        assert trows[L].assumptions["size_vertices"]["allowance_m"] == BT_ALLOW and "ASSUMED" in trows[L].assumptions["size_vertices"]["allowance_tag"]
    assert (lvl is None) == all(not all(x.ok for x in rows[L].values()) for L in CMDS)
    print(f"\nwrappers on a set world: pick_command {lvl!r} (base_envelope), {l2!r} (base_tip_model); the row margin = the min over {len(sv)} size grid points")


# ------------------------------------------------------------------------------------------------------------------------------ M5
def test_members_in_set_and_seeds():
    from world_model.v2.backends.carry import tilt_measure as TM
    gw = _gw(1)
    cell = (1.0, 1.5)
    n = TM.N_PLAN_DEFAULT
    seeds = TM.plan_seeds(TASK, TM.GEOM_PLAN_ID, cell, n)
    mem = TM.set_members(gw, n, seeds)
    assert len(mem) == n == 20
    assert [m["kind"] for m in mem] == ["corner"] * 8 + ["random"] * 12
    assert len({m["label"] for m in mem[:8]}) == 8
    ents = {e: GW.field_bounds(gw, e) for e in gw.gs.entities}
    for m in mem:
        assert m["in_set"]
        for e, vals in m["vals"].items():
            for f, v in vals.items():
                assert ents[e][f][0] - EPS <= v <= ents[e][f][1] + EPS, (m["label"], e, f)
        bo = m["geom"]["box_outer"]
        assert all(ents[CRATE][f][0] - EPS <= x <= ents[CRATE][f][1] + EPS for f, x in zip(("sx", "sy", "sz"), bo))
        assert ents[CRATE]["cx"][0] - EPS <= m["geom"]["obj_xy"][0] <= ents[CRATE]["cx"][1] + EPS
    # same seeds / members across plan ids (two methods) and across calls
    assert TM.plan_seeds(TASK, TM.GEOM_PLAN_ID, cell, n) == seeds
    mem2 = TM.set_members(gw, n, TM.plan_seeds(TASK, TM.GEOM_PLAN_ID, cell, n))
    assert [m["label"] for m in mem2] == [m["label"] for m in mem] and all(a["geom"] == b["geom"] for a, b in zip(mem, mem2))
    # the corners are the crate-size corners (other fields at the midpoint), the random members vary the other fields too
    b = ents[CRATE]
    assert {tuple(m["vals"][CRATE][f] for f in ("sx", "sy", "sz")) for m in mem[:8]} == {tuple(b[f][k] for f, k in zip(("sx", "sy", "sz"), ks)) for ks in itertools.product((0, 1), repeat=3)}
    assert max(abs(m["vals"][CRATE]["cx"] - 0.5 * sum(b["cx"])) for m in mem[8:]) > 0
    print(f"\nM5 members: n = {n} ({sum(m['kind'] == 'corner' for m in mem)} corners + {sum(m['kind'] == 'random' for m in mem)} random), all fields inside their intervals, seeds {seeds[:3]}...")


def test_members_positive_size_redraw():
    """MODEL: a physical size is > 0.  Widen the counter / crate sz interval below 0: every random member has all sx/sy/sz > 0, the redraw count is recorded and deterministic from the seeds."""
    from world_model.v2.backends.carry import tilt_measure as TM
    gw = _gw(1)
    n = 12
    seeds = TM.plan_seeds(TASK, TM.GEOM_PLAN_ID, (1.0, 1.5), n)
    mem = TM.set_members(gw, n, seeds)
    assert all(v > 0 for m in mem[8:] for e in m["vals"].values() for f, v in e.items() if f in TM.SIZE_FIELDS)
    assert [m["n_rejected"] for m in TM.set_members(gw, n, seeds)] == [m["n_rejected"] for m in mem]
    print(f"\npositive-size redraws per member: {[m['n_rejected'] for m in mem]}")


def test_grasp_unreachable_in_episode_is_refused(monkeypatch):
    """a GraspUnreachable raised inside the plan-episode path (CarryEpisode build) lands in n_refused, not n_errors; a stored error record with the class repr prefix counts too."""
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.backends.carry import tilt_measure as TM
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.core import tasks as TK

    def boom(*a, **k):
        raise NH.GraspUnreachable("grasp_unreachable: no hold pose with >= 5 mm clearance (test)")
    monkeypatch.setattr(CR, "CarryEpisode", boom)
    monkeypatch.setattr(TM, "_plan_world", lambda *a, **k: object())
    cell = (1.0, 1.5)
    r = TM._plan_episode((TASK, "m", None, cell, 0.5, 0, 123, None, False))
    assert r.get("refused") and "error" not in r, r
    other = dict(r)
    other.pop("refused")
    other.update(i=1, error="GraspUnreachable('grasp_unreachable: stored by a worker')")      # a record written by another process: classified by the repr prefix
    err = dict(r, i=2)
    err.pop("refused")
    err["error"] = "ValueError('x')"
    tab = TM.build_table([r, other, err], [TASK], [0.5], 3, dict(planner="closed_chain"))
    lv = next(iter(next(iter(tab["cells"].values()))["levels"].values()))
    assert (lv["n_refused"], lv["n_errors"], lv["n"], lv["n_total"]) == (2, 1, 0, 3), lv


def test_missing_field_refuses():
    from world_model.v2.backends.carry import tilt_measure as TM
    gw = _gw(1, drop=(CRATE, "sz"))
    with pytest.raises(G.GeometryMissing):
        TM.set_members(gw, 4, TM.plan_seeds(TASK, TM.GEOM_PLAN_ID, (1.0, 1.5), 4))


def test_measure_plan_small_run(tmp_path):
    """measure_plan on members of G: n = N_TILT carries per method (two plan ids), same seeds and members.  Plan = the default carry plan of the box_bookcase planning point (closed_chain)."""
    from world_model.v2.backends.carry import tilt_measure as TM
    from world_model.v2.planners import closed_chain as CCP
    gw = _gw(M5_WORLD)
    wp = CCP.default_waypoint(TASK, GW.point_world(gw))          # the plan of the set's planning point (midpoint); world 1's point world does not compile (grasp approach / SRS limit), world 2's does
    wp_note = f"default_waypoint of the planning point of study world {M5_WORLD}"
    cell = (1.0, 1.5)
    recs = []
    for name in ("method_a", "method_b"):
        tab, info = TM.measure_plan(TASK, wp, cell, 0.5, n=N_TILT, procs=1, out_dir=tmp_path / name, plan_id=name, world_set=gw)   # procs=1: spawn workers would read the production END card (loaded key missing_card), not the synthetic fixture
        rows = [json.loads(l) for l in (tmp_path / name / "episodes.jsonl").read_text().splitlines()]
        recs.append((tab, info, rows))
    (ta, ia, ra), (tb, ib, rb) = recs
    for tab, info, rows in recs:
        ws = tab["world_set"]
        assert ws["n"] == info["n"] == N_TILT == len(rows) == len(ws["members"]) == len(ws["seeds"])
        assert ws["all_in_set"] and ws["seed_id"] == TM.GEOM_PLAN_ID and "ASSUMED" in ws["tag_note"] and "MEASURED" in ws["tag_note"]
        assert all(r["member"]["in_set"] for r in rows)
        lv = next(iter(next(iter(tab["cells"].values()))["levels"].values()))
        assert lv["n_total"] == N_TILT
    assert ia["seeds"] == ib["seeds"] and [r["seed"] for r in ra] == [r["seed"] for r in rb]
    assert [r["member"]["label"] for r in ra] == [r["member"]["label"] for r in rb]
    n_ok = sum("error" not in r and not r.get("refused") for r in ra + rb)
    print(f"\nM5 small run: n = {N_TILT} per method, seeds {ia['seeds']}, members {[r['member']['label'] for r in ra]}; plan: {wp_note}; "
          f"episodes without error {n_ok}/{len(ra + rb)}; tilt_max {[r.get('tilt_max') for r in ra]} / {[r.get('tilt_max') for r in rb]}; errors {[r.get('error') for r in ra + rb if 'error' in r]}")
    assert n_ok >= 1, [r.get("error") for r in ra + rb]


# ------------------------------------------------------------------------------------------------------------------------------ owner entry
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("m4", "m5"), default="m4", help="m4: the size-vertex gate; m5: the full tilt measurement of the default plan on members of the set of --world")
    ap.add_argument("--world", type=int, default=M5_WORLD, help="m5: study world whose set (zed2i_lab seed 0) is measured")
    ap.add_argument("--n", type=int, default=20, help="m5: carries (ASSUMED 20 = tilt_measure.N_PLAN_DEFAULT)")
    ap.add_argument("--worlds", default=str(N_WORLDS), help="an int (the first N buildable study worlds) or a comma list of world indices, e.g. 1,2,9,16,19")
    ap.add_argument("--n-random", type=int, default=200)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.mode == "m5":
        from world_model.v2.backends.carry import tilt_measure as TM
        from world_model.v2.planners import closed_chain as CCP
        gw = _gw(a.world)
        wp = CCP.default_waypoint(TASK, GW.point_world(gw))
        tabs = {}
        for name in ("method_a", "method_b"):          # two plan ids = two methods: the worlds / seeds / members are the same (GEOM_PLAN_ID)
            tabs[name] = TM.measure_plan(TASK, wp, (1.0, 1.5), 0.5, n=a.n, procs=a.procs, out_dir=os.path.join(a.out, name), plan_id=name, world_set=gw)
            tab, info = tabs[name]
            lv = next(iter(next(iter(tab["cells"].values()))["levels"].values()))
            print(f"M5 {name}: n = {lv['n_total']} (ok {lv['n']}, errors {lv['n_errors']}, refused/unmeasured {lv['n_refused']} (GraspUnreachable)), tilt max {lv['max']}, p95 {lv['p95']}, members all in set: {tab['world_set']['all_in_set']}, redrawn for size <= 0: {tab['world_set']['n_rejected_nonpositive_size']} draws in {tab['world_set']['n_members_with_rejection']} members, seeds {info['seeds'][:3]}...", flush=True)
        same = tabs["method_a"][1]["seeds"] == tabs["method_b"][1]["seeds"]
        print(f"M5: same seeds across the two methods: {same}; {time.time() - t0:.0f} s", flush=True)
        return 0 if same else 1
    wl = [int(x) for x in a.worlds.split(",")] if "," in a.worlds else int(a.worlds)
    res, skipped = compare(wl, a.n_random, a.procs)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(task=TASK, noise=NOISE, seed_record=SEED_REC, seed=SEED, n_random=a.n_random, commands=list(CMDS), results=res, skipped=skipped, wall_s=round(time.time() - t0),
                   guarantee="sampled: worst margin over the crate-size vertices vs the min over n_random random members of G (not a proof)"),
              open(os.path.join(a.out, "M4_gate.json"), "w"), indent=1)
    n_all = sum(len(r["rows"]) for r in res)
    n_hold = sum(v["holds"] for r in res for v in r["rows"].values())
    print(f"M4 full gate: worst vertex <= the margin at the {a.n_random} random members in {n_hold}/{n_all} (world x command x row), {len(res)} worlds {[r['world'] for r in res]}, built random members {[r['n_random_built'] for r in res]}, skipped {skipped}, seed {SEED}+world, {time.time() - t0:.0f} s", flush=True)
    return 0 if n_hold == n_all else 1


if __name__ == "__main__":
    sys.exit(main())


# 11-21: the carry compile reads the measured `loaded:<task>/<cmd:g>` key of the END card (base_route.carry_tracking_margin); none is valid yet (production refuses missing_card).  SYNTHETIC TEST FIXTURE card
# (stack/tests/synthetic_card.py: margin 0, tagged SYNTHETIC) so this file tests its own logic; it asserts no production card value.  No production fallback.
import pytest  # noqa: E402
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    return synthetic_loaded_card_module
