"""Owner gate M4: the crate-size 3x3x3 grid in the mass-model vertex set.  SIMULATION ONLY, no network.
PYTHONPATH=. python -m pytest -q -p no:cacheprovider world_model/v2/adapters/tests/test_set_mass_tilt_gate.py
FULL gate (owner, many cores):  PYTHONPATH=. python -m world_model.v2.adapters.tests.test_set_mass_tilt_gate --worlds 5 --n-random 200 --procs 32 --out DIR

M4 (kind C, guarantee as today: sampled card x contents vertices; now also sampled over the crate-size vertices)
  1. test_truth_backend_unchanged        size_vertices(sim world) = [("truth", world)]; mass_models = [mass_model]; worst_row of one row is that row; spec_from_cell unchanged
  2. test_set_vertices_are_the_corners   size_vertices(GeomWorld) = the 3x3x3 lo/mid/hi grid of sx, sy, sz (27 worlds), each box_outer inside the set
  3. test_set_spec_needs_a_vertex_world  spec_from_cell of a box task on a set world refuses (the crate size would be silently nominal)
  4. test_worst_vertex_vs_random_members per row (base_tip, base_torque) x command: the worst margin over the vertices <= the margin at N_RANDOM random members of G (crate size uniform in
                                         its interval, rng default_rng(SEED)), on sets from N_WORLDS study worlds; the counts and n are printed
  5. test_wrappers_return_the_worst      base_envelope.pick_command / torque_row and base_tip_model.pick_command on a GeomWorld return the worst vertex's row (= the min margin of the per-vertex rows)
"""
import argparse
import dataclasses
import itertools
import json
import os
import sys
import time

import numpy as np
import pytest

from world_model.v2.core import geometry as G
from world_model.v2.backends import geom_world as GW
from world_model.v2.tests.fast import stand_study as ST
from world_model.v2.backends.base_tip_model import BASE_TIP_SET_ALLOWANCE_M as BT_ALLOW      # ASSUMED (user 11-20) 2 mm, base_tip set rows only

pytestmark = ST.SKIP
TASK, CRATE = ST.TASK, ST.CRATE
F7 = G.FIELDS
CMDS = (0.25, 0.5)             # the base commands the rows are compared at (grid points of core/base_box.CARD_GRID, both usable in the installed acceleration card)
ACC_SOURCE = "measured"      # the installed MPC acceleration card (core/results.BASE_ACCEL_CARD)
N_WORLDS = 5                    # study worlds (sets) in the gate; the owner run uses --worlds
N_RANDOM = 4                    # random members per set in the pytest run (ASSUMED, cost: a build is ~5 s); the owner run uses 200
SEED = 20261120                 # rng seed of the random sizes: default_rng(SEED + world index)
NOISE, SEED_REC = "zed2i_lab", 0
EPS = 1e-9
CELLS = {"prior": (0.5, 5.0), "light": (0.5, 1.0)}      # contents mass boxes [kg] of the rows: the whole prior (all rows fail there: negative margins) and a light cell (positive margins)


def _record(w):
    return next(r for r in ST.RECS if r["world"] == w and r["noise"] == NOISE and r["seed"] == SEED_REC)


def _gw(w, drop=None):
    return ST.gw(_record(w), drop=drop)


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


# ------------------------------------------------------------------------------------------------------------------------------ owner entry
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default=str(N_WORLDS), help="an int (the first N buildable study worlds) or a comma list of world indices, e.g. 1,2,9,16,19")
    ap.add_argument("--n-random", type=int, default=200)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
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
