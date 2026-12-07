"""nero/contents/levelset_maps.py -- level-set sampling (stack/levelset.py) applied to feasibility maps and knob sweeps.  SIMULATION ONLY, CPU, no network, no LLM.

    python -m world_model.v2.legacy.runs.levelset_maps --map static|knob --out DIR

It PICKS VALUES AND FALSIFIES; it is NOT a certificate.  Every result is guarantee = "sampled" with a monotone-along-ray assumption between samples (ASSUMED); the report gives the samples used vs
the grid, the boundary found and the agreement with the grid.  Distances are in box-normalized units.

(a) --map static: static-admission feasibility map over (contents mass c, peak acceleration a) for box_bookcase on the truth backend (no geometry set), one world (default 2), the mock oracle plan
    (stack/proposer/mock.oracle_plan -> compile_plan, as a0).  The loaded / arm-track cards are the SYNTHETIC test fixtures (stack/tests/synthetic_card.py), NOT measured: this map is a
    method demonstration on a fixture, not an admission result.
    f(c, a) = min( U_ADMIT - u_max , a_open - a )   [a_open term only when finite]  where u_max = env.worst(contents [c, c], every path sample, a, PAY.MODE) = the torque_payload row of
    checks/admit.py:admit (lines 91-96 build the same rows at the admitted a) and a_open from checks/open_content (admit.py:78).  `a` enters admit() as `a_nom` (admit.py:72, default A_NOM = 0.5,
    ASSUMED) and as the bisection range of payload.a_max (envelope.py:283, a_cap = 5.0) -- it is an INPUT of the torque row (payload.py:30) and an OUTPUT (a_admit) of the action rule.  The
    support_dest row (admit.py:97-98) does not depend on a and is NOT in f; it is reported per grid mass (`support_ok`).
    Box: c in probe.prior_contents("box") (ASSUMED prior, objects.BOX_CONTENTS_KG), a in (A_MIN = 0.05, 5.0 = payload a_cap).  Grid: 6 x 6.  Level set: anchor = (lightest mass, lowest a), rays reflected inward.
    Reference boundary a_max(c) = env.a_max bisection (tol 1e-3) at fine masses, to say which of the two (grid, level set) is closer to the truth.
(b) --map knob: assumed_sweep's `bind` sweep (BIND_FRAC grid (0.4 .. 0.8) of nero/contents/assumed_sweep.py:71, worker w_bind lines 612-664, summarizer sum_bind line 897) for one held-out world and
    perturbation mode (default crate_only: on world 100 mode `roles` refuses at EVERY value (no boundary), crate_only binds ok up to ~0.9), redone by 1-D bisection from the code's value (adapters/geom_bind.py:25 BIND_FRAC = 0.6).  Same perturbed-reply draws for every value (as w_bind).  f(frac) = ok_rate - OK_MIN
    with OK_MIN = 0.9 (ASSUMED threshold of THIS tool; ok = every entity bound to itself, no refusal).  The pass set along BIND_FRAC can be an interval (a low value binds wrongly, a high value
    refuses), hence the two rays (+, -).  Reference: a fine grid (step 0.05).

TILT AND CARRY ROWS (not run here: each evaluation is a set of simulated carries, minutes): f would be built as
    tilt row    f(a) = u_limit_deg - (the max over n carries of the peak object tilt, deg) at plan acceleration a, from tilt_measure.measure_plan (nero/contents/tilt_measure.py:418; n carries,
                guarantee "MEASURED, sampled (a max over n members, not a bound over G)", lines 455-465), u_limit_deg = tilt_measure.u_limit_deg(task) (line 27); the row it feeds is
                checks/tilt.py:20 tilt_row (sampled, a >= every measured level).  A level-set over (a, c) re-measures the n carries per point; the memo of ray_bisect keeps one measurement per point.
    carry row   f(theta) = the carry's min row margin / U-limit margin over the carries (carry_cert.run / adapters/rule1_contents.run_cell), same sampled guarantee.
Both are stubbed in `tilt_f` / `carry_f` (NotImplementedError).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("BIMANUAL_NO_NETWORK", "1")                       # existing switch: no LLM call can leave this process
os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np  # noqa: E402

from world_model.v2.checks import levelset as LS  # noqa: E402

TASK = "box_bookcase"
SCHEMA = "levelset_maps/1"
A_RANGE = (0.05, 5.0)           # A_MIN (checks/admit.py, ASSUMED) .. the a_cap of envelope.a_max / payload.a_max
N_GRID_STATIC = 6
OK_MIN = 0.9                    # ASSUMED threshold of this tool (knob map): the bind passes when >= 90 % of the perturbed-reply draws bind ok
BIND_BOX = (0.05, 1.0)
BIND_ANCHOR = 0.6               # adapters/geom_bind.BIND_FRAC today
BIND_GRID = (0.4, 0.5, 0.6, 0.7, 0.8)      # assumed_sweep.BIND_GRID


# ------------------------------------------------------------------------------------------------------------------------------ the pure comparison
def compare(f, box, anchor, n_per_dim, *, ls_kwargs=None, ref_points=None, label=""):
    """level set vs grid on the SAME f and box.  -> dict(evals, boundary points, agreement).  ref_points: optional (m, d) points of the true boundary."""
    ls_tol = float((ls_kwargs or {}).get("tol", 1e-3))
    t0 = time.time()
    ls = LS.ray_bisect(f, box, anchor, **(ls_kwargs or {}))
    t_ls = time.time() - t0
    t0 = time.time()
    g = LS.grid_scan(f, box, n_per_dim)
    t_g = time.time() - t0
    gp = LS.grid_boundary_points(g)
    lp = ls.boundary_points()
    out = dict(
        label=label, guarantee=LS.GUARANTEE, note=LS.NOTE, box=[list(b) for b in box], anchor=list(map(float, anchor)),
        evals=dict(level_set=ls.n_evals, grid=g.n_evals, grid_shape=[n_per_dim] * len(box),
                   grid_for_level_set_resolution=(int(np.ceil(1.0 / ls_tol)) + 1) ** len(box)),
        wall_s=dict(level_set=round(t_ls, 2), grid=round(t_g, 2)),
        anchor_fails=ls.anchor_fails, n_rays=ls.n_rays, tol=ls.tol, truncated=ls.truncated,
        n_boundary=len(ls.boundary), n_no_crossing=len(ls.no_crossing), n_nonmonotone_rays=len(ls.nonmonotone_rays),
        level_set_boundary=[dict(x=b["x"], width=b["width"], direction=b["direction"]) for b in ls.boundary],
        no_crossing=ls.no_crossing, nonmonotone_rays=ls.nonmonotone_rays,
        grid_boundary_points=gp.tolist(), grid_values=g.values.tolist(), grid_axes=g.axes,
        max_dist_levelset_to_grid=(LS.boundary_distance(lp, gp, box) if len(lp) and len(gp) else None),
        max_dist_grid_to_levelset=(LS.boundary_distance(gp, lp, box) if len(lp) and len(gp) else None),
        grid_cell_normalized=[1.0 / (n_per_dim - 1)] * len(box),
        n_pass=len(ls.passes), n_fail=len(ls.fails))
    if ref_points is not None and len(ref_points):
        rp = np.asarray(ref_points, float)
        out["ref"] = dict(n_points=len(rp), max_dist_levelset_to_ref=LS.boundary_distance(lp, rp, box) if len(lp) else None,
                          max_dist_grid_to_ref=LS.boundary_distance(gp, rp, box) if len(gp) else None)
    return out


def table(res):
    e = res["evals"]
    rows = [f"### {res['label']}", "", f"guarantee: {res['guarantee']} -- {res['note']}", "",
            "| quantity | value |", "|---|---|",
            f"| evals: level set / grid | {e['level_set']} / {e['grid']} (grid {e['grid_shape']}) |",
            f"| grid evals for the level set's bracket resolution (spacing = tol; not run) | {e['grid_for_level_set_resolution']} |",
            f"| wall s: level set / grid | {res['wall_s']['level_set']} / {res['wall_s']['grid']} |",
            f"| rays / boundary points / no-crossing / non-monotone | {res['n_rays']} / {res['n_boundary']} / {res['n_no_crossing']} / {res['n_nonmonotone_rays']} |",
            f"| tol (normalized) / truncated | {res['tol']} / {res['truncated']} |",
            f"| max dist level set -> grid boundary (normalized) | {res['max_dist_levelset_to_grid']} (grid cell {res['grid_cell_normalized']}) |",
            f"| max dist grid -> level set boundary (normalized) | {res['max_dist_grid_to_levelset']} |"]
    if "ref" in res:
        r = res["ref"]
        rows.append(f"| max dist to the reference boundary: level set / grid | {r['max_dist_levelset_to_ref']} / {r['max_dist_grid_to_ref']} (n_ref {r['n_points']}) |")
    rows += ["", "| # | boundary x | bracket width (norm.) |", "|---|---|---|"]
    rows += [f"| {i} | {[round(v, 4) for v in b['x']]} | {b['width']:.4f} |" for i, b in enumerate(res["level_set_boundary"])]
    return "\n".join(rows)


# ------------------------------------------------------------------------------------------------------------------------------ (a) static admission map
def apply_synthetic_cards(d):
    """SYNTHETIC test fixtures (stack/tests/synthetic_card.py), applied by attribute set as the test fixtures do.  HARNESS ONLY: not measured cards; a result under them is a method demo."""
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    from world_model.v2.backends import base_sweep as BSW
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.backends import base_route as BR
    from world_model.v2.stack.tests import synthetic_card as SC
    from world_model.v2.robots.nero_arm import arm_track_card as ATC
    p = d / "SYNTHETIC_CARD.json"
    p.write_text(json.dumps(SC.synthetic_card()))
    BR.END_CARD = str(p)
    q = d / "SYNTHETIC_ARM_TRACK_CARD.json"
    q.write_text(json.dumps(SC.synthetic_arm_track_card_dict()))
    ATC.ARM_TRACK_CARD = q
    fn = ATC.travel_pair_margin(q)
    BSW.ARM_TRACK_PAIR_MARGIN = fn
    GW.ARM_TRACK_PAIR_MARGIN = fn
    ff = ATC.final_pair_margin(q)
    BSW.ARM_TRACK_FINAL_PAIR_MARGIN = ff
    GW.ARM_TRACK_FINAL_PAIR_MARGIN = ff


class StaticMap:
    """f(c, a) of the module docstring, on the oracle plan of world `world` (truth backend, SYNTHETIC cards)."""

    def __init__(self, work, world=2):
        from world_model.v2.backends import payload_envelope as PE
        from world_model.v2.core import tasks as TK
        from world_model.v2.checks import open_content as OCN
        from world_model.v2.checks import payload as PAY
        from world_model.v2.proposer import compile as PC
        from world_model.v2.proposer import mock as MK
        from world_model.v2.envs.table_behind import worlds as SM
        from world_model.v2.runs.carry import behind_job as BJ
        from world_model.v2.backends.carry import carry_cert as CC
        from world_model.v2.backends.carry import probe as P
        self.PAY, self.OCN, self.P = PAY, OCN, P
        apply_synthetic_cards(pathlib.Path(work) / "synthetic_cards")
        self.task, self.world_idx = TASK, int(world)
        self.bt = BJ.base_task(TASK)
        _, self.w = SM.behind_world(TASK, self.world_idx)
        od = MK.oracle_plan(TASK, self.world_idx)
        self.wp = PC.compile_plan(dict(od, status="ok"), TASK, world=self.w, build=False, cmd=BJ.CHECK_CMD, cmd_pre=BJ.CHECK_CMD).wp
        offs, per_seg, cap, disp = CC._static_path_memo(TASK, self.wp, self.w)
        self.offs, self.per_seg, self.cap, self.keys = offs, per_seg, cap, list(offs)
        self.backend = PE.EnvelopeBackend(self.w)
        self.BJ, self.CC, self.TK = BJ, CC, TK
        self._env = {}
        self.c_box = tuple(P.prior_contents(self.bt))
        self.n_worst = 0

    def env_at(self, c):
        k = round(float(c), 9)
        if k not in self._env:
            spec = self.P.interval_spec(self.bt, k, k, world=self.w)
            self._env[k] = (self.backend.make_envelope(spec, self.cap, self.offs), spec)
        return self._env[k]

    def u_max(self, c, a):
        env, spec = self.env_at(c)
        self.n_worst += 1
        return float(env.worst(spec.contents, self.keys, float(a), self.PAY.MODE)[0])

    def f(self, x):
        c, a = float(x[0]), float(x[1])
        env, spec = self.env_at(c)
        m = self.PAY.U_ADMIT - self.u_max(c, a)
        a_open = self.OCN.a_open_of(spec)
        if np.isfinite(a_open):
            m = min(m, float(a_open) - a)
        return m

    def a_max_ref(self, c):
        """the true boundary in a at mass c: env.a_max bisection (tol 1e-3, a_cap 5.0) and the open-content cap; None if even a = 0 fails."""
        env, spec = self.env_at(c)
        am = self.PAY.a_max(env, spec.contents, self.keys)
        if am is None:
            return None
        return min(float(am), float(self.OCN.a_open_of(spec)))

    def support_ok(self, c):
        """the support_dest row at mass c (not a function of a; NOT part of f): the full static_cell admission of the point interval."""
        st = self.BJ._static(self.task, c, c, self.w, self.wp)
        sd = st["rows"].get("release", {}).get("support_dest", {})
        return dict(c=c, ok=sd.get("ok"), margin_m=sd.get("margin_m"), action=st["action"], a_admit=st["a_admit"])


def run_static(out, world=2, n_per_dim=N_GRID_STATIC, n_rays=10, tol=0.01, n_ref=21, seed=0):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sm = StaticMap(out, world)
    setup_s = time.time() - t0
    box = [sm.c_box, A_RANGE]
    # the reference boundary (these evaluations are NOT charged to either method): a_max(c) at n_ref masses (the boundary where it crosses in a) + c_max(a) by bisection in c at n_ref
    # accelerations (the boundary where it crosses in c: the mass at which even a small a fails)
    t0 = time.time()
    cs = np.linspace(box[0][0], box[0][1], n_ref)
    ref = [(float(c), sm.a_max_ref(c)) for c in cs]
    ref_pts = [(c, a) for c, a in ref if a is not None and A_RANGE[0] < a < A_RANGE[1]]
    ref_c = []
    for a in np.linspace(A_RANGE[0], A_RANGE[1], n_ref):
        lo, hi = box[0]
        if sm.f((lo, a)) < 0 or sm.f((hi, a)) >= 0:
            continue
        while hi - lo > 1e-3:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if sm.f((mid, a)) >= 0 else (lo, mid)
        ref_c.append((0.5 * (lo + hi), float(a)))
    ref_pts += ref_c
    ref_s = time.time() - t0
    anchor = (box[0][0], box[1][0])
    sm.n_worst = 0
    res = compare(sm.f, box, anchor, n_per_dim, ls_kwargs=dict(n_rays=n_rays, tol=tol, seed=seed, inward_only=True, n_check=2), ref_points=ref_pts,
                  label=f"static admission map, {TASK} world {world}, truth backend, SYNTHETIC cards: f(c, a) = min(U_ADMIT - u_max, a_open - a)")
    sm_ok = [sm.support_ok(c) for c in np.linspace(box[0][0], box[0][1], n_per_dim)]
    res.update(schema=SCHEMA, axes=["contents mass c [kg]", "peak acceleration a [m/s^2]"], world=world, cards="SYNTHETIC (stack/tests/synthetic_card.py), NOT measured",
               plan="mock oracle plan (MK.oracle_plan -> compile_plan, L1); NOT an admission of a proposer's plan", setup_s=round(setup_s, 1), ref_s=round(ref_s, 1),
               reference_a_max=ref, reference_c_max=ref_c, support_ok=sm_ok, c_prior_tag="ASSUMED (objects.BOX_CONTENTS_KG)", a_range_tag="A_MIN ASSUMED (admit.py) .. a_cap 5.0 (envelope.a_max)",
               assumptions=dict(monotone_along_ray="ASSUMED", n_check=2, inward_only=True, support_row="not in f; see support_ok"))
    (out / "static_map.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "static_map.md").write_text(table(res) + "\n\nsupport_dest per grid mass: " + json.dumps(sm_ok) + "\n")
    return res


# ------------------------------------------------------------------------------------------------------------------------------ (b) knob: BIND_FRAC
class BindKnob:
    """ok_rate(BIND_FRAC) - OK_MIN for one held-out world and perturbation mode, with the SAME perturbed replies at every value (w_bind's draws)."""

    def __init__(self, world=100, mode="roles", n_draws=20, seed=20261121):
        import importlib

        from world_model.v2.backends import geom_bind as GB
        from world_model.v2.runs.carry import assumed_sweep as AS
        from world_model.v2.runs.carry import geo_box_fixtures as GF
        from world_model.v2.perception.carry import plan_images as PI
        self.GB, self.world, self.mode, self.n_draws = GB, int(world), mode, int(n_draws)
        model = json.loads(pathlib.Path(AS.BOX_MODEL).read_text())
        S = importlib.import_module("world_model.v2.nero.results.geom_noise_2026-11-19.study")
        w, m, d = S._scene(AS.TASK, self.world)
        size = PI.room_size()
        self.views = GB.segmentation_views(m, d, w, size=size)
        self.gm = GB.sim_geom_map(m)
        fx = GF.fixture_from_views(self.world, self.views, self.gm, size)
        fx_ent = {e["name"]: e for e in fx["entities"]}
        self.draws = []
        for dr in range(self.n_draws):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), self.world, dr]))
            ents = []
            for name, e in fx_ent.items():
                pl = AS._pool_of(model, name)
                if name not in AS.BIND_PERTURBED[mode]:
                    ents.append(dict(name=name, kind=e["kind"], roles=e["roles"], boxes={k: list(v) for k, v in e["boxes"].items()}))
                    continue
                if mode.endswith("+missing") and rng.random() < model["missing_entity_rate"].get(name, 0.0):
                    continue
                boxes = {}
                for lab, bx in e["boxes"].items():
                    if mode.endswith("+missing") and rng.random() < pl["missing_view_rate"]:
                        continue
                    nb = AS.perturb_box(bx, pl["errs"][int(rng.integers(len(pl["errs"])))], size)
                    if nb is not None:
                        boxes[lab] = nb
                ents.append(dict(name=name, kind=e["kind"], roles=e["roles"], boxes=boxes))
            self.draws.append(ents)
        self.counts = {}

    def counts_at(self, fr):
        GB = self.GB
        orig = GB.BIND_FRAC
        ok = wrong = refused = 0
        try:
            GB.BIND_FRAC = float(fr)
            for ents in self.draws:
                b = GB.bind_from_views(dict(entities=ents), self.views, self.gm)
                if b.refusal is not None:
                    refused += 1
                # exact = each entity binds its own sim entity, or (USER 11-22) all the true parts of its one assembly (geom_bind.exact_bind)
                elif GB.exact_bind(b, {e["name"] for e in ents}):
                    ok += 1
                else:
                    wrong += 1
        finally:
            GB.BIND_FRAC = orig
        return dict(ok=ok, wrong=wrong, refused=refused)

    def f(self, x):
        fr = round(float(x[0]), 9)
        if fr not in self.counts:
            self.counts[fr] = self.counts_at(fr)
        return self.counts[fr]["ok"] / self.n_draws - OK_MIN


def run_knob(out, world=100, mode="crate_only", n_draws=20, tol=0.01, step=0.05):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    kb = BindKnob(world, mode, n_draws)
    setup_s = time.time() - t0
    box = [BIND_BOX]
    n_ref = int(round((BIND_BOX[1] - BIND_BOX[0]) / step)) + 1
    t0 = time.time()
    ls = LS.ray_bisect(kb.f, box, (BIND_ANCHOR,), n_rays=2, tol=tol, seed=0, n_check=2)
    t_ls = time.time() - t0
    ls_counts = {k: v for k, v in kb.counts.items()}
    n_ls = ls.n_evals
    # the existing grid of assumed_sweep.BIND_GRID (5 values) and the fine reference grid (step 0.05); both on the same draws (values already evaluated are reused: wall is not comparable)
    t0 = time.time()
    g5 = [(fr, kb.f(np.array([fr]))) for fr in BIND_GRID]
    g_ref = LS.grid_scan(kb.f, box, n_ref)
    t_g = time.time() - t0
    gp = LS.grid_boundary_points(g_ref)
    lp = ls.boundary_points()
    res = dict(schema=SCHEMA, label=f"BIND_FRAC knob, held-out world {world}, mode {mode}, {n_draws} draws; f = ok_rate - {OK_MIN} (OK_MIN ASSUMED)", guarantee=LS.GUARANTEE, note=LS.NOTE,
               box=list(BIND_BOX), anchor=BIND_ANCHOR, anchor_fails=ls.anchor_fails, tol=tol, setup_s=round(setup_s, 1),
               evals=dict(level_set=n_ls, grid_existing=len(BIND_GRID), grid_reference=g_ref.n_evals), wall_s=dict(level_set=round(t_ls, 1), grids_incl_reused=round(t_g, 1)),
               level_set_boundary=[dict(x=b["x"][0], x_pass=b["x_pass"][0], x_fail=b["x_fail"][0], width=b["width"], direction=b["direction"][0]) for b in ls.boundary],
               no_crossing=ls.no_crossing, nonmonotone_rays=ls.nonmonotone_rays, n_nonmonotone_rays=len(ls.nonmonotone_rays),
               existing_grid=[dict(frac=fr, margin=m, pass_=bool(m >= 0), counts=kb.counts[round(fr, 9)]) for fr, m in g5],
               reference_grid=[dict(frac=a, margin=float(v), pass_=bool(v >= 0), counts=kb.counts[round(a, 9)]) for a, v in zip(g_ref.axes[0], g_ref.values)],
               reference_boundary=gp[:, 0].tolist(),
               max_dist_levelset_to_reference=(LS.boundary_distance(lp, gp, box) if len(lp) and len(gp) else None),
               max_dist_reference_to_levelset=(LS.boundary_distance(gp, lp, box) if len(lp) and len(gp) else None),
               reference_cell_normalized=1.0 / (n_ref - 1), level_set_counts_at_samples={str(k): v for k, v in sorted(ls_counts.items())},
               assumptions=dict(OK_MIN="ASSUMED (this tool)", draws="same perturbed replies at every value (w_bind's seeds)", FULL_FRAC="0.9 fixed", monotone_along_ray="ASSUMED"))
    (out / "knob_map.json").write_text(json.dumps(res, indent=1, default=float))
    md = [f"### {res['label']}", "", f"guarantee: {LS.GUARANTEE} -- {LS.NOTE}", "",
          f"evals: level set {n_ls} | existing grid {len(BIND_GRID)} | reference grid {g_ref.n_evals}.  level-set boundary (BIND_FRAC, bracket): "
          + ", ".join(f"{b['x'][0]:.4f} (width {b['width']:.4f}, side {'+' if b['direction'][0] > 0 else '-'})" for b in ls.boundary)
          + f"; no crossing: {[round(n['x_exit'][0], 3) for n in ls.no_crossing]}; reference boundaries (linear zero): {[round(float(v), 4) for v in gp[:, 0]]}; "
          f"max dist level set -> reference {res['max_dist_levelset_to_reference']}, reference -> level set {res['max_dist_reference_to_levelset']} (reference cell {res['reference_cell_normalized']:.4f}).",
          "", "| BIND_FRAC | ok | wrong | refused | f |", "|---|---|---|---|---|"]
    md += [f"| {r['frac']:.2f} | {r['counts']['ok']} | {r['counts']['wrong']} | {r['counts']['refused']} | {r['margin']:+.3f} |" for r in res["reference_grid"]]
    (out / "knob_map.md").write_text("\n".join(md) + "\n")
    return res


# ------------------------------------------------------------------------------------------------------------------------------ stubs
def tilt_f(*a, **k):
    raise NotImplementedError("tilt row f(a) = u_limit_deg(task) - max over n carries of the peak object tilt at plan acceleration a: tilt_measure.measure_plan "
                              "(nero/contents/tilt_measure.py:418, guarantee 'MEASURED, sampled'; u_limit_deg line 27) feeding checks/tilt.py:20 tilt_row; each point = n simulated carries (minutes): not run here")


def carry_f(*a, **k):
    raise NotImplementedError("carry row f(theta) = min row margin over the carries of carry_cert.run / adapters/rule1_contents.run_cell (sampled over n carries); each point = simulated carries (minutes): not run here")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--map", choices=("static", "knob"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--world", type=int, default=None, help="static: world index (default 2); knob: held-out world (default 100)")
    ap.add_argument("--rays", type=int, default=10)
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--mode", default="crate_only", choices=("crate_only", "roles", "roles+missing"), help="knob: perturbation mode of assumed_sweep.BIND_MODES")
    ap.add_argument("--n-draws", type=int, default=20)
    a = ap.parse_args(argv)
    if a.map == "static":
        r = run_static(a.out, world=2 if a.world is None else a.world, n_rays=a.rays, tol=a.tol)
    else:
        r = run_knob(a.out, world=100 if a.world is None else a.world, mode=a.mode, n_draws=a.n_draws, tol=a.tol)
    print((pathlib.Path(a.out) / ("static_map.md" if a.map == "static" else "knob_map.md")).read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
