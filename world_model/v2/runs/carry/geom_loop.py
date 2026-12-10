"""nero/contents/geom_loop.py -- step 9 (G1 design sec 3): ONE world of the geometry-mode run.  SIMULATION ONLY.   (G6, 11-20)

run_world_geo(task, i, world_truth, gcfg) -> record dict (NEVER raises: any exception is outcome "error", refused_by "error").

What the model sees: the goal in words, four room photos, its OWN entity names, the sets the robot's probes and model queries established, the check results.  The checker reads only the
measured SET (adapters/geom_world.GeomWorld); the truth world drives the sim (photos, segmentation for the binder, probes' point clouds, the grasp / carry episode) and the scoring.
Call order (every REQUEST charges the planning budget, RequestBudget(plan_budget = 8, USER 11-20); the run-time call-backs have their own RequestBudget(callback_budget = 4)):
  1 photos           plan_images.render_views(room4)                                     [robot software, no request]
  2 geometry request prompt.geo_first_prompt + photos; an unusable reply (invalid / binder refusal / geometry missing) is re-asked with the matching geo_rejection_prompt (charged)
  3 bind             geom_bind.bind_from_views on the privileged segmentation (ASSUMED stand-in): model entity -> sim entity; the binder's evidence shows photo id + pixel box only
  4 probes           geom_probe_run.run_scene(probe_entity=, mapping=binding.targets) on ONE capture of the four lab cameras (noise = gcfg.noise, rng seeded noise_seed) -> readings into the set
  5 queries          model_query.answer on the set (geometry_mode=True); geo_schema.check_caps (rounds / per-round caps)
  6 set world        GeomWorld(gs, task, nominal, entity_geom=binding.entity_geom); compose(strict=True): a field without a reading -> geometry re-ask (charged)
  7 rounds           prompt.geo_round_prompt (charged): the reply is a plan, or "more" (probes / queries, at most MAX_GEO_ROUNDS such rounds)
  8 plan             the round's plan reply is the first plan; every rejection (schema / compile on the set / pre-grasp rows) is re-asked (propose.reask_rejected, charged)
  9 run              probe_select.run_world with check_world = the set and closures built on the SET (static_cell_set, base command on the set, plan compile on the set)
 10 record           outcome + refused_by + rows + requests + queries + call-backs; scoring is NOT here (run3_geo.py writes it after the world)
The backend override (BR.use_backend(adapters.geom_world)) is entered once for steps 5-9 and restored in `finally`.

Bounds (AGENTS.md): every number is ASSUMED unless stated: MAX_PLAN_NOW (1) = how often a "more" reply after MAX_GEO_ROUNDS is answered with "reply with the plan now" before the world refuses.  The error tables are
MEASURED (nero/results/geom_noise_2026-11-19/fill_1120b/halfwidth_<noise>.json, worlds 0..49 = IN-SAMPLE for Run 3).  One capture of the lab cameras per world is reused by every probe (ASSUMED: a static scene).
"""
from __future__ import annotations

import world_model.v2.core.base_box as BX
import contextlib
import dataclasses
import hashlib
import importlib
import json
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = "run3_geo/1"
PHASES = ("pre", "geometry", "binding", "probes", "queries", "set_world", "rounds", "plan", "run")
REFUSAL_CODES = ("geo_reply_invalid", "binding_failed", "geometry_missing", "geometry_degenerate", "err_table_missing", "missing_card", "request_cap", "proposer_error", "oracle_refused", "planner_refused", "grasp_unreachable", "facts_error", "compile", "planner", "pre_grasp_rows", "static",
                 "base_cmd", "path_rows", "rule1", "cert_mismatch", "escalation_refused", "geo_remeasure_not_built", "grown_scene_inconsistent", "search_exhausted", "error")
MAX_PLAN_NOW = 1          # ASSUMED: a "more" reply after MAX_GEO_ROUNDS rounds is answered once with "reply with the plan now" (charged); another "more" refuses the world (proposer_error)
ERR_DIR = Path(__file__).resolve().parents[2] / "nero" / "results" / "geom_noise_2026-11-19" / "fill_1120b"      # MEASURED error tables (n = 160 per field)
NOISES = ("clean", "zed2i_lab")
SOURCE = "measured"
EXACT_TRUTH = None        # TEST-ONLY hook for GeoCfg.exact_readings: (m, d, sim entity name) -> {cx,cy,cz,sx,sy,sz,yaw} of the true scene; None in every real run (the loop source never reads the truth)


def err_table_path(noise):
    return ERR_DIR / f"halfwidth_{noise}.json"


def scene_err_table_path(noise):
    """the MEASURED error table of the tray / pot / box scenes (core/results.GEOM_NOISE_SCENES)."""
    from world_model.v2.core import results as R
    return Path(R.GEOM_NOISE_SCENES) / f"halfwidth_{noise}.json"


@dataclass
class GeoCfg:
    spec: str                                 # "mock:geo" | "mock:geo:<variant>" | "claude:claude-sonnet-5-5:high"
    cache_dir: Path | str
    task: str                                 # a registered carry task (core/tasks.TASKS); no default
    offline: bool = False
    noise: str = "clean"                      # "clean" | "zed2i_lab"
    noise_seed: int = 0                       # Run 3: base 1000 + world (ASSUMED: disjoint from the study seeds 0..3)
    err_table: Path | str | None = None       # None -> err_table_path(noise)
    plan_budget: int = 8                      # USER 11-20
    callback_budget: int = 4                  # USER 11-20 (= propose.CALLBACK_BUDGET_MAX)
    callback_timeout_s: float = 300.0
    request_timeout_s: float | None = None    # per live request (None = the backend's default)
    out_dir: Path | str = "."
    review_base_clearance_m: float | None = None   # DIAGNOSTIC ONLY (USER 11-23 "Search + review the 5 mm"): the base-move sweep clearance in place of CLEARANCE_MIN (5 mm ASSUMED); recorded
    exact_readings: bool = False              # TEST-ONLY (never an env var, not a run3_geo flag): every Reading = the TRUE value, half-width 0, so the measured set is a point at the truth


class _Refuse(Exception):
    def __init__(self, code, why, phase="", **extra):
        super().__init__(why)
        assert code in REFUSAL_CODES, code
        self.code, self.why, self.phase, self.extra = code, str(why), phase, extra


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _grt(g):
    """a guarantee string -> proof | sampled | refuted | missing (the rows carry long texts that START with the type)."""
    s = str(g or "").lower()
    for k in ("proof", "sampled", "refuted", "missing"):
        if s.startswith(k):
            return k
    return str(g)[:80]


def _jsonable(x):
    from world_model.v2.runs.carry import probe_select as PS
    return PS.clean(x)


def _num(v, nd=4):
    return None if v is None or not np.isfinite(float(v)) else round(float(v), nd)


# ====================================================================================================================================================================================
class _Run:
    """the mutable state of one world.  Methods are the phases; they raise _Refuse for a fail-closed end."""

    def __init__(self, task, i, world, g: GeoCfg, rec):
        from world_model.v2.backends import contents_specs as CS
        from world_model.v2.proposer import propose as PP
        self.task, self.i, self.world, self.g, self.rec = task, i, world, g, rec
        self.PP = PP
        self.plan_bud, self.cb_bud = PP.RequestBudget(int(g.plan_budget)), PP.RequestBudget(int(g.callback_budget))     # built HERE, per world (never through Pool args)
        self.log = rec["requests"]["plan"]["log"]
        self.phase = "pre"
        self.be = None
        self.gs = self.gw = self.binding = self.reply = None
        self.readings, self.answers, self.queries_log = [], [], rec["queries"]
        self.rng = np.random.default_rng(int(g.noise_seed))
        self.clouds = None
        self.probed = set()
        self.err_missing = {}                     # (entity, field) -> dict(entity, field, target, reason="err_table_missing", table): a measured field whose target has no error-table entry (never a reading)
        self.rounds_used = 0
        self.nominal = CS.build_world(task)
        self.pre_cache = {}
        self.static_log = []

    # ------------------------------------------------------------------------------------------------------------------------------ requests
    def ask(self, kind, prompt, images=None, system=None):
        """one charged request -> the geo_request dict.  Cap -> _Refuse(request_cap); a backend error / cache miss -> _Refuse(proposer_error); a parse failure is returned (ok False, why 'parse: ...')."""
        res = self.PP.geo_request(prompt, images, self.be, self.plan_bud, system=system)
        self.log.append(dict(i=self.plan_bud.used, kind=kind, wall_s=res.get("wall_s"), ok=bool(res.get("ok")), request_hash=res.get("request_hash"), cached=res.get("cached"),
                             **({} if res.get("ok") else dict(why=str(res.get("why"))[:300]))))
        if not res.get("ok"):
            if res.get("cap"):
                raise _Refuse("request_cap", res["why"], self.phase, which="plan")
            if not str(res.get("why", "")).startswith("parse:"):
                if res.get("plan_refused"):                     # the mock oracle's own planner refused; kind = planner_refused / grasp_unreachable (USER 2026-11-28)
                    raise _Refuse("oracle_refused", res.get("why"), self.phase, kind=res.get("failure_kind"))
                raise _Refuse("proposer_error", res.get("why"), self.phase)
        return res

    # ------------------------------------------------------------------------------------------------------------------------------ steps 1-6
    def start(self):
        from world_model.v2.backends import geom_probe_run as GPR
        from world_model.v2.backends import geom_bind as GB
        from world_model.v2.runs.carry import probe_select as PS
        from world_model.v2.perception.carry import plan_images as PI
        from world_model.v2.runs.carry import box_score as BSC
        g, task, i = self.g, self.task, self.i
        path = Path(g.err_table) if g.err_table else err_table_path(g.noise)
        if not path.exists():
            raise _Refuse("err_table_missing", f"error table {path} does not exist (noise {g.noise})", "pre")
        self.errs, self.ns = GPR.err_table_from_study(path)
        kind = GPR.scene_kind(task)
        if kind is not None:                          # the tray / pot / box scenes: their own MEASURED '<kind>:<target>' tables; the bookcase scenes read only `path` (unchanged)
            spath = scene_err_table_path(g.noise)
            if not spath.exists():
                raise _Refuse("err_table_missing", f"scene error table {spath} does not exist (noise {g.noise}, kind {kind})", "pre")
            se, sn = GPR.err_table_from_study(spath)
            self.errs.update({k: v for k, v in se.items() if k.startswith(kind + ":")})
            self.ns.update({k: v for k, v in sn.items() if k.startswith(kind + ":")})
            self.rec["geometry"]["err_table_scene"] = dict(path=str(spath), sha256=_sha(spath), tag="MEASURED runs/geom_noise_study (code 260b9ff, worlds 0..49: IN-SAMPLE for Run 3)")
        self.errs, self.ns = GPR.scene_tables(self.errs, self.ns, kind)      # '<kind>:<target>' entries of the tray / pot / box scenes (plain keys = the fallback); box_bookcase: unchanged
        self.rec["geometry"]["err_table"] = dict(path=str(path), sha256=_sha(path), tag="MEASURED nero/results/geom_noise_2026-11-19 (worlds 0..49: IN-SAMPLE for Run 3)")
        self.m, self.d = BSC._settled(self.world, task)                              # the TRUE scene, exactly as the photos show it (sim only: photos, segmentation, point clouds)
        pi = PI.render_views(task, i, "room4", Path(g.out_dir) / "photos" / f"w{i:02d}")
        self.paths, self.cams = list(pi.paths), list(pi.cameras)
        if len(self.paths) != 4 or not all(Path(p).exists() for p in self.paths):
            raise _Refuse("error", f"photos: {len(self.paths)} paths, cameras {self.cams}", "pre")
        self.rec["geometry"]["photos"] = dict(cameras=self.cams, paths=self.paths, size=list(pi.size), assumptions=_jsonable(pi.assumptions))
        self.views = GB.segmentation_views(self.m, self.d, self.world)
        self.geom_ent = GB.sim_geom_map(self.m, task)
        self.be = self.PP.make_backend(g.spec, Path(g.cache_dir), g.offline, g.request_timeout_s)
        self.PS = PS

    def geometry_phase(self):
        """steps 2-6: -> sets self.gs / binding / reply / gw (compose(strict) passed)."""
        from world_model.v2.backends import geom_bind as GB
        from world_model.v2.proposer import prompt as PR
        from world_model.v2.proposer import geo_schema as GSC
        task = self.task
        self.phase = "geometry"
        prompt0 = PR.geo_first_prompt(task)
        prompt, kind = prompt0, "geometry"
        prev_sig = None                                                # (missing pairs, measured pairs) of the previous geometry_missing round
        while True:
            self.phase = "geometry"
            res = self.ask(kind, prompt, self.paths)
            text = res.get("text")
            try:
                if not res.get("ok"):
                    raise ValueError(res["why"])
                gs, probes, queries = GSC.validate_geo_reply(res["reply"])
            except ValueError as e:
                self.rec["geometry"].setdefault("invalid_replies", []).append(dict(i=self.plan_bud.used, why=str(e)[:300]))
                prompt, kind = PR.geo_rejection_prompt("invalid_reply", str(e), prompt=prompt0, reply=text), "geo_reask"
                continue
            self.phase = "binding"
            b = GB.bind_from_views(res["reply"], self.views, self.geom_ent)
            if b.refusal is not None:
                self.rec["geometry"].setdefault("binding_refusals", []).append(dict(i=self.plan_bud.used, kind=b.refusal["kind"], kinds=b.refusal["kinds"], items=_jsonable(b.refusal["items"])))
                prompt, kind = PR.geo_rejection_prompt("binding", b.refusal["items"], prompt=prompt0, reply=text), "binding"
                continue
            GB.expand_parts(b, gs)                         # USER 11-22: each sim part of a multi-part entity is its own set entity (label 'n#k'), measured like a single entity
            self.gs, self.binding, self.reply = gs, b, res["reply"]
            self.readings, self.answers = [], []
            self.probed = set()
            self.rec["geometry"].update(reply=_jsonable(res["reply"]), priors=_jsonable({e["name"]: e.get("priors") for e in res["reply"].get("entities", []) if isinstance(e, dict)}),
                                        boxes=_jsonable({e["name"]: e.get("boxes") for e in res["reply"].get("entities", []) if isinstance(e, dict)}),
                                        binding=dict(targets=dict(b.targets), entity_geom=dict(b.entity_geom), report=_jsonable(b.report), summary=_binding_summary(b)))
            self.phase = "probes"
            self.run_probes(probes)
            self.build_gw()
            self.check_degenerate()
            self.phase = "queries"
            self.answer_queries(queries)
            self.phase = "set_world"
            try:
                self.compose_check()
            except Exception as e:
                from world_model.v2.core import geometry as GM
                from world_model.v2.backends import geom_world as GW
                if not isinstance(e, GM.GeometryMissing):
                    raise
                if isinstance(e, GW.BindingMismatch):       # USER 11-22: counter binding refused -> a "binding" rejection (structured), not geometry_missing
                    item = e.refusal_item()
                    self.rec["geometry"].setdefault("binding_refusals", []).append(dict(i=self.plan_bud.used, kind="support_mismatch", kinds=["support_mismatch"], items=_jsonable([item]), why=str(e)[:300]))
                    prompt, kind = PR.geo_rejection_prompt("binding", [item], prompt=prompt0, reply=text), "binding"
                    continue
                miss = self.missing_pairs()
                self.rec["geometry"].setdefault("geometry_missing", []).append(dict(i=self.plan_bud.used, fields=miss, why=str(e)[:200]))
                if not miss:                        # an uncovered scene box: the message names sim geoms, which never go to the model: refuse
                    raise _Refuse("geometry_missing", f"compose(strict): {e}", "set_world", model_visible=False)
                sig = (frozenset(miss), frozenset(self.measured_pairs()))
                if sig == prev_sig:                 # the re-ask added no reading and the missing set is unchanged: the probes re-run on the same stored clouds cannot give these fields, so another re-ask only burns the budget
                    self.note_table_gaps(miss)
                    named = self.missing_named(miss)
                    raise _Refuse("geometry_missing", f"{len(miss)} (entity, field) pairs have no reading and the previous round (a re-ask) added none: {named}"[:560], "set_world",
                                  model_visible=True, missing=[list(m) for m in miss], err_table_missing=[dict(v) for v in self.err_missing.values()], rounds=self.plan_bud.used)
                prev_sig = sig
                prompt, kind = PR.geo_rejection_prompt("geometry_missing", miss, prompt=prompt0, reply=text), "geometry_missing"
                continue
            return

    def missing_pairs(self):
        from world_model.v2.core.geometry import FIELDS
        return [(n, f) for n, e in self.gs.entities.items() for f in FIELDS if e.fields[f].status != "ok"]

    def measured_pairs(self):
        from world_model.v2.core.geometry import FIELDS
        return [(n, f) for n, e in self.gs.entities.items() for f in FIELDS if e.fields[f].status == "ok"]

    def note_table_gaps(self, miss):
        """a missing pair of a BOUND entity whose target has no error-table entry for that field can never get a reading (no half-width is invented), whether or not the probe derives a value for it
        (the pot's crate cylinder: no cx / cy / sx / sy derived, none in its table): recorded as err_table_missing like a probe-time drop (note_err_missing)."""
        items = []
        for n, f in miss:
            t = self.binding.targets.get(n)
            if t is not None and f not in (self.errs.get(t) or {}):
                items.append(dict(entity=n, field=f, target=t, reason="err_table_missing"))
        self.note_err_missing(items)

    def missing_named(self, miss):
        """'entity.field' of each missing pair; a field the error table has no entry for says so (reason err_table_missing, the table)."""
        out = []
        for n, f in miss:
            em = self.err_missing.get((n, f))
            out.append(f"{n}.{f}" + (f" (err_table_missing: target {em['target']!r} not in {em['table']})" if em else ""))
        return out

    def check_degenerate(self):
        """a carried-crate size whose interval reaches 0 refuses the world BY NAME (geometry_degenerate), before any query or spec builds the crate of the lower size (geom_world.require_positive_sizes).
        A missing field is the geometry_missing path's business (re-ask)."""
        from world_model.v2.backends import geom_world as GW
        from world_model.v2.core import geometry as GM
        try:
            GW.require_positive_sizes(self.gw)
        except GM.GeometryDegenerate as e:
            raise _Refuse("geometry_degenerate", str(e), "probes", model_visible=True, fields=[[n, f, round(lo, 6), round(hi, 6)] for n, f, lo, hi in e.items])
        except GM.GeometryMissing:
            pass

    def build_gw(self):
        from world_model.v2.backends import geom_world as GW
        self.gw = GW.GeomWorld(self.gs, self.task, base_world=self.nominal, entity_geom=dict(self.binding.entity_geom))

    def compose_check(self):
        from world_model.v2.backends import geom_world as GW
        try:
            GW.compose(self.gw, strict=True)
            GW._episode(self.gw)                                       # USER 11-23: build the grown episode now, so a settle that moves the robot refuses here with its reason
        except GW.GrownSceneInconsistent as e:
            raise _Refuse("grown_scene_inconsistent", str(e), "set_world", model_visible=False)

    def run_probes(self, probes):
        """the requested probes -> readings into the set (a probe on an entity the binder did not bind, or already measured, gives none).  -> the readings of THIS call (also appended to self.readings)."""
        from world_model.v2.backends import geom_probe_run as GPR
        from world_model.v2.perception.carry import geom_probe as GP
        new = []
        mapping = {e: self.binding.targets.get(e, f"_unbound_{e}") for e in self.gs.entities}      # an unbound entity never falls back to a sim name
        for p in probes:
            ent = p["entity"]
            if ent not in self.binding.targets:
                self.rec["geometry"].setdefault("probe_skipped", []).append(dict(probe=p.get("probe"), entity=ent, why="entity not bound to an object in the photos"))
                continue
            if ent in self.probed:
                self.rec["geometry"].setdefault("probe_skipped", []).append(dict(probe=p.get("probe"), entity=ent, why="already measured"))
                continue
            if self.clouds is None:
                t0 = time.time()
                self.clouds = GP.lab_clouds(self.m, self.d, self.world, noise=self.g.noise, rng=self.rng)       # camera aim reads the TRUE counter top (a few mm of framing; no number reaches the model)
                self.rec["geometry"]["capture_wall_s"] = round(time.time() - t0, 2)
            if self.g.exact_readings:
                out = self._exact_scene(mapping, ent)
            else:
                nomiss = []
                out = GPR.run_scene(self.m, self.d, self.world, self.gs, self.errs, noise=self.g.noise, rng=self.rng, mapping=mapping, n_table=self.ns, clouds=self.clouds, probe_entity=ent, task=self.task, missing=nomiss)
                self.note_err_missing(nomiss)
            self.probed.add(ent)
            parts = self.binding.report.get("parts", {})
            self.probed.update(next(([n] + ls for n, ls in parts.items() if ent == n or ent in ls), [ent]))   # the parts of a multi-part entity are measured by the same probe
            for e, f, r in out:
                row = dict(entity=e, field=f, value=_num(r.value), err=_num(r.err), guarantee=r.guarantee, probe=p.get("probe"))
                new.append(row)
                self.readings.append(dict(row, value_full=float(r.value), err_full=float(r.err), n=r.n))
        self.rec["geometry"]["readings"] = list(self.readings)
        return new

    def note_err_missing(self, items):
        """record (entity, field) readings the probe could not make for want of an error-table entry (backends/geom_probe_run.run_scene `missing`): in the record and, on a refusal, named in it."""
        g = self.rec["geometry"]
        tabs = [g[k]["path"] for k in ("err_table_scene", "err_table") if k in g]
        for it in items:
            key = (it["entity"], it["field"])
            if key not in self.err_missing:
                self.err_missing[key] = dict(it, table=tabs[0] if tabs else None, tables=tabs)
        if self.err_missing:                                          # the key exists only when a field had no entry (records without a gap are byte-identical to the old ones)
            g["err_table_missing"] = [dict(v) for v in self.err_missing.values()]

    def _exact_scene(self, mapping, ent):
        """TEST-ONLY (GeoCfg.exact_readings): run_scene on a scratch copy of the set (which fields / entities a probe would give), then write the TRUE value of each (entity, field) with half-width 0 into the real set."""
        import copy
        from world_model.v2.backends import geom_probe_run as GPR
        from world_model.v2.core import geometry as G
        if EXACT_TRUTH is None:
            raise RuntimeError("exact_readings needs geom_loop.EXACT_TRUTH (a TEST-ONLY hook (m, d, sim_name) -> dict of the 7 true fields) set by the caller; the loop source never reads the truth")
        nomiss = []
        scratch = GPR.run_scene(self.m, self.d, self.world, copy.deepcopy(self.gs), self.errs, noise=self.g.noise, rng=self.rng, mapping=mapping, n_table=self.ns, clouds=self.clouds, probe_entity=ent, task=self.task, missing=nomiss)
        self.note_err_missing(nomiss)
        out = []
        for e, f, r0 in scratch:
            tb = EXACT_TRUTH(self.m, self.d, mapping[e])
            t = float(tb[f])
            if f == "yaw":
                t = (t + np.pi / 4) % (np.pi / 2) - np.pi / 4
            r = G.Reading(probe="exact_truth", value=t, err=0.0, guarantee="proof", noise_model="none (TEST-ONLY exact readings: the true value)", n=None, source="MODEL",
                          note="TEST-ONLY exact_readings: true value, half-width 0 (plumbing test, not a measurement)")
            self.gs.add_reading(e, f, r)
            out.append((e, f, r))
        return out

    def answer_queries(self, queries):
        from world_model.v2.backends import model_query as MQ
        from world_model.v2.proposer import geo_schema as GSC
        if not queries:
            return
        ok, why = GSC.check_caps(self.rounds_used if self.rounds_used else 0, queries, self.plan_bud)
        be = importlib.import_module("world_model.v2.backends.geom_world")
        for q in queries:
            t0 = time.time()
            if not ok:
                a = dict(query=q, status="invalid", why=f"not run: {why}", guarantee=None)
            else:
                a = MQ.answer(q, self.task, be, self.gw, geometry_mode=True)
            self.answers.append(a)
            self.queries_log.append(dict(round=self.rounds_used, query=_jsonable(q), answer=_jsonable(a), wall_s=round(time.time() - t0, 2)))

    # ------------------------------------------------------------------------------------------------------------------------------ step 7
    def rounds(self):
        """-> the geo_request dict whose reply is the first plan (a reply that parsed as a plan candidate; validation happens in the plan phase)."""
        from world_model.v2.proposer import prompt as PR
        from world_model.v2.proposer import geo_schema as GSC
        self.phase = "rounds"
        new_readings = list(self.readings)
        notice, plan_now = "", 0
        system = PR.system(self.task)           # the PLAN FORMAT is in the plan system prompt (geo_system has the geometry contract only); the round prompt says which reply kinds are allowed
        while True:
            prompt = PR.geo_round_prompt(self.task, self.gs, new_readings, self.answers) + notice
            res = self.ask("round", prompt, None, system=system)
            if not res.get("ok"):                                     # not JSON: the plan phase rejects it with the parser's reasons (charged re-ask)
                return res, prompt
            reply = res["reply"]
            if not (isinstance(reply, dict) and ("probes" in reply or "queries" in reply) and "steps" not in reply):
                return res, prompt                                     # a plan candidate
            if self.rounds_used >= GSC.MAX_GEO_ROUNDS:
                if plan_now >= MAX_PLAN_NOW:
                    raise _Refuse("proposer_error", f"the model asked for more geometry after {GSC.MAX_GEO_ROUNDS} rounds and after the 'plan now' re-ask", "rounds")
                plan_now += 1
                notice = (f"\n\nROUND LIMIT: {GSC.MAX_GEO_ROUNDS} rounds of more geometry are used. YOUR PREVIOUS REPLY:\n{res['text']}\nReply now with the plan (plan format of the system prompt).")
                continue
            try:
                probes, queries = self.check_more(reply)
            except ValueError as e:
                notice = f"\n\nYOUR PREVIOUS REPLY:\n{res['text']}\nGEOMETRY ROUND REPLY REJECTED: {e}\nReply again with ONE JSON object: the plan, or a request for more geometry."
                continue
            notice = ""
            self.phase = "probes"
            new_readings = self.run_probes(probes)
            self.build_gw()
            self.phase = "queries"
            self.answer_queries(queries)
            self.rounds_used += 1
            self.phase = "rounds"
            self.rec["geometry"]["rounds_used"] = self.rounds_used

    def check_more(self, reply):
        from world_model.v2.proposer import geo_schema as GSC
        probes = reply.get("probes", []) or []
        queries = reply.get("queries", []) or []
        if not isinstance(probes, list) or not isinstance(queries, list):
            raise ValueError("probes and queries must be lists")
        ids = GSC._probe_ids()
        for k, p in enumerate(probes):
            if not isinstance(p, dict) or p.get("probe") not in ids:
                raise ValueError(f"probes[{k}]: 'probe' must be one of {list(ids)}")
            if p.get("entity") not in self.gs.entities:
                raise ValueError(f"probes[{k}]: entity {p.get('entity')!r} is not an entity of the geometry set")
        return [dict(p) for p in probes], [GSC._check_query(k, q) for k, q in enumerate(queries)]

    # ------------------------------------------------------------------------------------------------------------------------------ step 8
    def geo_check(self, plan):
        """compile on the SET (the backend override must be active) + the pre-grasp rows; raises schema.PlanRejected.  -> CompiledPlan.  The plan carries the MODEL's support names (canonical_plan maps them)."""
        from world_model.v2.backends import grasp_rows as GR
        from world_model.v2.core import geometry as GM
        from world_model.v2.proposer import schema as S
        from world_model.v2.proposer import prompt as PR
        from world_model.v2.proposer import compile as PC
        from world_model.v2.runs.carry import behind_job as BJ
        try:
            cp = PC.compile_plan(PR.canonical_plan(plan, self.gs, self.task), self.task, world=self.gw, cmd=BJ.CHECK_CMD)
        except GM.GeometryMissing:
            raise S.PlanRejected("compile", ["the geometry set lacks a field the checker needs for this plan (fields with status 'missing' or 'contradiction' in GEOMETRY STRUCTURE are unusable)"])
        key = json.dumps(cp.wp.key_data(level=True), default=str)
        if key not in self.pre_cache:
            self.pre_cache[key] = GR.pre_records(self.gw, cp.wp, task=self.task)
        bad = [r for r in self.pre_cache[key] if not r.get("admitted")]
        if bad:
            raise S.PlanRejected("pre_grasp_rows", [str(r.get("refusal"))[:400] for r in bad])
        return cp

    def plan_phase(self, first, first_prompt):
        """the first plan = the round's reply; every rejection re-asked with propose.reask_rejected (charged, no cap but the budget).  -> (plan dict (model names), CompiledPlan, facts)."""
        from world_model.v2.proposer import schema as S
        from world_model.v2.proposer import prompt as PR
        PP = self.PP
        self.phase = "plan"
        facts = PR.geo_facts(self.task, self.gs, self.answers)
        supports = tuple(facts["task"]["supports"])
        system = PR.system(self.task)
        rejected, hist = [], []
        n = 0
        last_ref = None
        d, prec = PP._finish("plan", self.task, self.g.spec, self.be, first.get("request_hash"), dict(cached=first.get("cached"), wall_s=first.get("wall_s")), first.get("wall_s") or 0.0, system,
                             first_prompt, None, first.get("text") or "", supports) if first.get("text") is not None else (dict(status="plan_rejected", stage="schema", reasons=[first.get("why")]), dict(reply_text=""))
        while True:
            n += 1
            accepted, rej, last_ref = None, None, None
            if d.get("status") != "ok":
                rej = dict(stage=d.get("stage"), reasons=list(d.get("reasons") or []))
            else:
                try:
                    accepted = self.geo_check(d)
                except S.PlanRejected as e:
                    rej = dict(stage=e.stage, reasons=list(e.reasons))
                    last_ref = PP._refusal_of(e)               # (kind, reason) when the planner refused (a PlanRefused in the cause chain), else None
            if rej is None:
                self.rec["plan"].update(reasks=len(rejected), rejected_attempts=_jsonable(hist))
                return d, accepted, facts
            hist.append(dict(attempt=n, plan_id=d.get("plan_id"), request_hash=prec.get("request_hash"), stage=rej["stage"], reasons=[str(r)[:300] for r in rej["reasons"]][:6]))
            if str(self.g.spec).endswith(":search") and d.get("status") == "ok":
                self.rec["plan"].update(reasks=len(rejected) + 1, rejected_attempts=_jsonable(hist))
                return self.search_phase(d, facts, supports)
            rejected.append(dict(plan=d, reply=prec.get("reply_text"), **rej))
            if sum(r["reply"] == prec.get("reply_text") for r in rejected) >= PP.MAX_IDENTICAL_REJECTED:
                self.rec["plan"].update(reasks=len(rejected), rejected_attempts=_jsonable(hist))
                if last_ref is not None:                       # USER 11-28: the last rejection was a planner / grasp refusal, so it is not a proposer error
                    raise _Refuse(last_ref[0], last_ref[1], "plan", kind=last_ref[0])
                raise _Refuse("proposer_error", f"the model returned an identical rejected reply {PP.MAX_IDENTICAL_REJECTED} times", "plan")
            t0 = time.time()
            try:
                d, prec = PP.reask_rejected(self.task, rejected, facts, self.g.spec, str(self.g.cache_dir), self.g.offline, budget=self.plan_bud)
            except PP.RequestCapReached as e:
                self.log.append(dict(i=self.plan_bud.used, kind="reask_rejected", wall_s=None, ok=False, why=str(e)[:200]))
                self.rec["plan"].update(reasks=len(rejected), rejected_attempts=_jsonable(hist))
                if last_ref is not None:                       # the cap ended a loop whose last rejection was a planner / grasp refusal: that refusal is the end
                    raise _Refuse(last_ref[0], last_ref[1], "plan", kind=last_ref[0], which="plan")
                raise _Refuse("request_cap", str(e), "plan", which="plan")
            except Exception as e:
                self.log.append(dict(i=self.plan_bud.used, kind="reask_rejected", wall_s=round(time.time() - t0, 2), ok=False, why=f"{type(e).__name__}: {e}"[:300]))
                self.rec["plan"].update(reasks=len(rejected), rejected_attempts=_jsonable(hist))
                from world_model.v2.core.types import PlanRefused
                if isinstance(e, PlanRefused):                 # oracle_refused: the mock oracle's own truth planner found no plan (not a model failure)
                    raise _Refuse("oracle_refused", f"{type(e).__name__}: {e}", "plan", kind=PP.failure_kind(e))
                raise _Refuse("proposer_error", f"{type(e).__name__}: {e}", "plan")
            self.log.append(dict(i=self.plan_bud.used, kind="reask_rejected", wall_s=prec.get("wall_s"), ok=d.get("status") == "ok", request_hash=prec.get("request_hash"), cached=prec.get("cached")))

    # ------------------------------------------------------------------------------------------------------------------------------ step 9
    def search_phase(self, first, facts, supports):
        """mock:geo:search only (USER 11-23): after the oracle's plan is rejected, check the oracle's plan family (proposer/mock.py SEARCH_*, ASSUMED grids) with geo_check on THIS run's
        measured set until one is admitted.  No request is charged (the oracle is not a model).  A grasp-stage rejection drops that pre-grasp offset.  -> (plan dict, CompiledPlan, facts);
        none admitted -> _Refuse("search_exhausted"): no plan found in the searched family (not: no plan exists)."""
        from world_model.v2.proposer import mock as MK
        from world_model.v2.proposer import schema as S
        goal = next((st.get("args", {}).get("support") for st in first.get("steps", []) if st.get("skill") == "place"), None)
        tried = []
        self.rec["plan"]["search"] = dict(grid=dict(premove=[list(p) if not isinstance(p, str) else p for p in MK.SEARCH_PREMOVE], lift_extra_m=list(MK.SEARCH_LIFT_EXTRA_M),
                                                    stop_m=list(MK.SEARCH_STOP_M), max_checks=MK.SEARCH_MAX, tag="ASSUMED search grids"), goal_support=goal, tried=tried)
        for pm in MK.SEARCH_PREMOVE:
            for lift, stop in MK.search_variants():
                if pm == "table" and lift == MK.ORACLE_LIFT_EXTRA_M and stop == 0.0:
                    continue                                                       # = the oracle's own plan, rejected above
                if len(tried) >= MK.SEARCH_MAX:
                    raise _Refuse("search_exhausted", f"no admitted plan in {len(tried)} checks (SEARCH_MAX, ASSUMED); last: {tried[-1]['stage']}: {tried[-1]['why'][:200]}", "plan")
                t0 = time.time()
                knobs = dict(premove=pm if isinstance(pm, str) else list(pm), lift_extra_m=lift, stop_m=stop)
                try:
                    text = json.dumps(MK.oracle_plan(self.task, self.i, goal, premove=pm, lift_extra=lift, stop_m=stop))
                    d = S.validate_reply(text, self.task, supports).to_dict()
                    d.update(task=self.task, plan_id=S.plan_id(d), proposer=dict(spec=self.g.spec, model="mock", reasoning=None, search=knobs))
                except Exception as e:                                             # the truth planner cannot aim this offset (e.g. GraspUnreachable): drop the offset
                    tried.append(dict(knobs, stage="oracle", why=f"{type(e).__name__}: {e}"[:300], wall_s=round(time.time() - t0, 2)))
                    break
                try:
                    cp = self.geo_check(d)
                except S.PlanRejected as e:
                    why = "; ".join(str(r) for r in e.reasons)[:300]
                    tried.append(dict(knobs, stage=e.stage, why=why, wall_s=round(time.time() - t0, 2)))
                    if e.stage == "pre_grasp_rows" or "hold pose" in why:
                        break                                                      # the grasp itself fails: no lift / stop change fixes it
                    continue
                tried.append(dict(knobs, stage="admitted", why="", wall_s=round(time.time() - t0, 2)))
                self.rec["plan"]["search"]["admitted"] = knobs
                return d, cp, facts
        raise _Refuse("search_exhausted", f"no admitted plan in the searched family ({len(tried)} checks)" + (f"; last: {tried[-1]['stage']}: {tried[-1]['why'][:200]}" if tried else ""), "plan")

    def contexts(self, plan_pd, cp, facts):
        """probe_select.Ctx with every closure built on the SET."""
        from world_model.v2.backends import grasp_rows as GR
        from world_model.v2.backends import contents_specs as CS
        from world_model.v2.backends import base_envelope as BE
        from world_model.v2.runs.carry import probe_select as PS
        from world_model.v2.backends.carry import probe as P
        from world_model.v2.backends.carry import carry_cert as CC
        from world_model.v2.backends.carry import carry as CR
        from world_model.v2.runs.carry import behind_job as BJ
        from world_model.v2.runs.carry import same_worlds as SW
        from world_model.v2.core import tasks as TK
        from world_model.v2.proposer import prompt as PR
        from world_model.v2.proposer import escalate as ES
        from world_model.v2.proposer import compile as PC
        SW._init_worker()                                              # strict_claw=True on every CarryEpisode, as the same_worlds runs
        task, gw, g = self.task, self.gw, self.g
        bt = BJ.base_task(task)
        wp0 = cp.wp
        seed = P._seed("e2e", bt, self.i)
        method = P.PROBE_METHOD
        cal = P.load_calib(P.default_calib(method), method)["eps"]
        eps_lo, eps_free = float(cal["EPS_LO"]), float(cal["EPS_FREE"])
        td = TK.task(task)
        # a base task runs on the swerve base towards its goal support; a fixed-base task (td.base == "") on the fixed scene, no base command (probe_select.fixed_job's Ctx: behind=False)
        ep = CR.CarryEpisode(self.world, m_hat=0.0, fric_comp=True, weld_solref=CC.WELD_STIFF, wp=wp0, **(dict(base=td.base, goal_support=td.goal_support) if td.base else {}))
        ep.mark_contents("start")
        slog = self.static_log

        def static(lo, hi, wp):
            st = CC.static_cell(task, PS.round_out(lo, hi), gw, spec=CS.upper_spec(task, lo, hi, gw), wp=wp)
            slog.append(st)
            return st

        def cmax(wp, tol=0.01):
            lo, hi = P.prior_contents(bt)
            refuse = lambda c: CC.static_cell(task, PS.round_out(c, c), gw, spec=CS.upper_spec(task, c, c, gw), wp=wp)["action"].startswith("refuse")
            if refuse(lo):
                return None
            if not refuse(hi):
                return hi
            a, b = lo, hi
            while b - a > tol:
                c = 0.5 * (a + b)
                a, b = (a, c) if refuse(c) else (c, b)
            return a

        def check(pl):
            return self.geo_check(pl)

        def at_cmd(pd, cmd):
            return PC.compile_plan(PR.canonical_plan(pd, self.gs, task), task, world=gw, build=False, cmd=cmd).wp

        def pre_rows(world, wp, t):
            key = json.dumps(wp.key_data(level=True), default=str)
            return self.pre_cache[key] if key in self.pre_cache else GR.pre_records(world, wp, task=t)

        ch = ES.Channel(task, g.spec, str(g.cache_dir), bool(g.offline), budget=self.cb_bud, timeout_s=float(g.callback_timeout_s), facts=facts)
        self.channel = ch
        plan = cp.job_plan("refuse")
        plan["plan_dict"] = plan_pd                                    # the MODEL's form (its own support names); compile paths canonicalise
        plan["proposer"] = dict(spec=g.spec, cache=str(g.cache_dir), offline=bool(g.offline), budget=self.plan_bud, scene_facts=facts, callback=ch)
        ctx = PS.Ctx(task=task, pt=bt, i=self.i, seed=seed, ep=ep, world=self.world, plan=plan, eps_lo=eps_lo, eps_free=eps_free, static=static, cmax=cmax, check=check, method=method, adaptive=True,
                     behind=bool(td.base),
                     **(dict(cmd=lambda lo, hi: BE.pick_command(task, CS.upper_spec(task, lo, hi, gw), None, SOURCE, world=gw),
                             cmd_wp=lambda lo, hi, wp_: BE.pick_command(task, CS.upper_spec(task, lo, hi, gw), None, SOURCE, wp=wp_, world=gw),
                             at_cmd=at_cmd) if td.base else {}),
                     rows_json=BJ._rows_json if td.base else None, pre_rows=pre_rows, check_world=gw)
        return ctx, ep


def _binding_summary(b):
    """what the record keeps of the binding (sim names live in report; this is the short form)."""
    return dict(n_bound=len(b.targets), targets=dict(b.targets), unbound_visible=[x for x in (b.refusal or {}).get("items", [])])


# ====================================================================================================================================================================================
def _rows_of(run, pre_cache, static_log):
    """the admission rows of the record: dict(phase, name, ok, margin, unit, guarantee, n, assumptions) from what the run stored."""
    rows = []

    def add(phase, name, r):
        if not isinstance(r, dict):
            return
        g_row = _grt(r.get("guarantee"))
        rows.append(dict(phase=phase, name=str(name), ok=r.get("ok"), margin=_num(r.get("margin", r.get("margin_m"))), unit=r.get("unit", "m" if "margin_m" in r else None),
                         guarantee=g_row, n=r.get("n", r.get("n_samples")), assumptions=_jsonable(r.get("assumptions") or {}),
                         # D-M3 (11-27): the row's own type is kept above; every row of this loop is judged over a SAMPLED set (readings = error-table max over n worlds) and, where n is set, over n sampled poses
                         guarantee_effective="sampled" if g_row == "proof" else g_row,
                         guarantee_basis="proof-labelled row under MODEL, but over the sampled measured set" + (f" and n={r.get('n', r.get('n_samples'))} sampled poses" if r.get("n", r.get("n_samples")) else "") if g_row == "proof" else None))
    for recs in pre_cache.values():
        for rc in recs:
            for r in rc.get("rows", []):
                add("pre_grasp", f"{rc.get('seg')}/{r.get('name')}", r)
    if static_log:
        st = static_log[-1]
        for seg, rr in (st.get("rows") or {}).items():
            for name, r in rr.items():
                add("static", f"{seg}/{name}", r)
    br = run.get("base_rows") if isinstance(run, dict) else None
    if isinstance(br, dict):
        for cx, rr in br.items():
            for name, r in (rr or {}).items():
                add("base_cmd", f"{cx}/{name}", r)
    att = ((run.get("v2") or {}).get("attempts") or [None])[-1] if isinstance(run, dict) else None
    if att:
        for r in att.get("path_rows") or []:
            add("path", r.get("name"), r)
        for stp in ((att.get("rule1") or {}).get("steps") or []):
            for r in stp.get("rows") or []:
                add("rule1", f"{stp.get('seg')}/{r.get('name')}", r)
    return rows


def _map_run(rec, run, ctx_plan_bud):
    """probe_select's record -> outcome / refused_by / refusal."""
    carried = "carry" in run
    res = run.get("result") or {}
    v2 = run.get("v2") or {}
    blob = json.dumps(run, default=str)
    if carried and res.get("success"):
        rec["outcome"] = "delivered"
        return
    if carried and run.get("outcome") != "escalation_refused":
        rec["outcome"] = "failed"                                  # extension of the schema: the carry ran and the outcome check says not delivered (not a refusal, not an error)
        rec["refusal"] = dict(code=None, why=f"carry ran, outcome {run.get('outcome')}: result {res}", phase="run")
        return
    rb = run.get("refused_by")
    if run.get("outcome") == "escalation_refused" or "geo_remeasure_not_built" in blob:
        code = "geo_remeasure_not_built" if "geo_remeasure_not_built" in blob else "escalation_refused"
    elif v2.get("reask_end") == "request_cap" or ctx_plan_bud.remaining < 0:
        code = "request_cap"
    elif "missing_card" in blob and rb in ("pre_grasp_rows", "grasp"):
        code = "missing_card"
    elif rb in REFUSAL_CODES:
        code = rb
    elif rb in ("pre_grasp_U", "grasp"):
        code = "pre_grasp_rows"
    elif rb == "T3":
        code = "rule1"                                              # contradictory readings stop the run (counted T3 event); the nearest named row family
    else:
        code = "error" if rb is None else str(rb)
    rec["outcome"] = "refused"
    why = (run.get("decision") or {}).get("action") or run.get("refused") or run.get("reason") or run.get("outcome")
    rec["refusal"] = dict(code=code, why=str(why)[:400], phase="run", run_refused_by=rb)
    rec["refused_by"] = code


def run_world_geo(task, i, world_truth, gcfg: GeoCfg) -> dict:
    """one world of the geometry-mode run (see the module doc).  Never raises."""
    from world_model.v2.backends import base_route as BR
    from world_model.v2.proposer import prompt as PR
    t0 = time.time()
    from world_model.v2.proposer.pan import llm as LLM
    from world_model.v2.proposer import propose as PP
    info = LLM.info(gcfg.spec)
    rec = dict(schema=SCHEMA, task=task, world=int(i), outcome="error", refused_by=None, refusal=None, exact_readings=bool(gcfg.exact_readings),
               proposer=dict(spec=gcfg.spec, model=info["model"], reasoning=info["reasoning"], backend=info["backend"], caveats=[c for c in str(info["caveats"]).split("; ") if c],
                             oracle=str(gcfg.spec).endswith((":oracle", ":search")),       # mock:geo:oracle aims its plan from the TRUE world: never a proposer result
                             prompt_version=PR.PROMPT_VERSION, geo_prompt_version=PR.GEO_PROMPT_VERSION),
               requests=dict(plan=dict(max=int(gcfg.plan_budget), used=0, log=[]), callback=dict(max=int(gcfg.callback_budget), used=0, log=[])),
               geometry=dict(noise=gcfg.noise, noise_seed=int(gcfg.noise_seed), prior_contradictions=[], contradictions=[]), queries=[], callbacks=[], rows=[], plan=dict(final=None, plan_key=None, reasks=0),
               run=None, assumptions=assumptions_list() + (["TEST-ONLY exact_readings: every reading is the TRUE value with half-width 0 (MODEL); not a measurement"] if gcfg.exact_readings else []), phases={}, scoring=None, wall_s=None)
    r = None
    from world_model.v2.proposer import mock as MK
    MK.set_current_world(i)                                                      # a mock re-ask through a new object uses THIS world, never the worker's previous world
    clr_stack = contextlib.ExitStack()                                           # restores the review clearance on every exit (finally below)
    clr_stack.enter_context(BR.review_clearance(gcfg.review_base_clearance_m))   # None (the default) = the backend CLEARANCE_MIN
    if gcfg.review_base_clearance_m is not None:
        rec["assumptions"].append(f"DIAGNOSTIC review: base-move sweep clearance {gcfg.review_base_clearance_m * 1e3:g} mm in place of CLEARANCE_MIN (ASSUMED 5 mm); not the adopted value")
    else:
        rec["assumptions"].append("base-move sweep clearance in force: the backend CLEARANCE_MIN (ASSUMED 5 mm); no review value")
    try:
        if BR._BACKEND_OVERRIDE is not None:
            raise RuntimeError("a backend override is active at entry (a previous world leaked it)")
        r = _Run(task, i, world_truth, gcfg, rec)
        _go(r, rec)
    except _Refuse as e:
        rec.update(outcome="refused", refused_by=e.code, refusal=dict(code=e.code, why=f"{task} w{i:02d}: {e.why}"[:600], phase=e.phase, **e.extra))
    except PP.RequestCapReached as e:                              # backstop (the loops convert it)
        rec.update(outcome="refused", refused_by="request_cap", refusal=dict(code="request_cap", why=f"{task} w{i:02d}: {e}"[:300], phase=getattr(r, "phase", "")))
    except Exception as e:
        rec.update(outcome="error", refused_by="error", refusal=dict(code="error", why=f"{task} w{i:02d}: {e!r}"[:400], phase=getattr(r, "phase", ""), tb=traceback.format_exc()[-1500:]))
    finally:
        clr_stack.close()
        leaked = BR._BACKEND_OVERRIDE is not None
        if leaked:
            BR._BACKEND_OVERRIDE = None
            rec.update(outcome="error", refused_by="error", refusal=dict(code="error", why="BR._BACKEND_OVERRIDE was not None after the world (restored here)", phase="exit"))
        rec["backend_override_after"] = None
        if r is not None:
            rec["requests"]["plan"]["used"] = r.plan_bud.used
            rec["requests"]["callback"]["used"] = r.cb_bud.used
            rec["geometry"]["prior_contradictions"] = _jsonable(r.gs.prior_contradictions) if r.gs is not None else []
            rec["geometry"]["contradictions"] = _jsonable(r.gs.contradictions) if r.gs is not None else []
            if r.gs is not None:
                rec["geometry"]["set"] = _jsonable(r.gs.to_json())
            if r.gw is not None:
                try:
                    rec["geometry"]["set_key"] = r.gw.key()
                except Exception as ex:
                    rec["geometry"]["set_key"] = f"error: {ex!r}"[:100]
            ch = getattr(r, "channel", None)
            if ch is not None:
                try:
                    rec["callbacks"] = _jsonable(ch.record())
                    rec["requests"]["callback"]["log"] = [dict(id=c.get("id"), status=c.get("status"), latency_s=c.get("latency_s"), request_hash=c.get("request_hash")) for c in rec["callbacks"]]
                except Exception as ex:
                    rec["callbacks"] = [dict(error=repr(ex)[:200])]
            run = rec.get("run")
            rec["rows"] = _rows_of(run if isinstance(run, dict) else {}, r.pre_cache, r.static_log)
        rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def _go(r: _Run, rec):
    """the phases in order; fills rec."""
    from world_model.v2.backends import base_route as BR
    from world_model.v2.proposer import prompt as PR
    t = {}
    t0 = time.time()
    r.start()
    t["pre_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    r.geometry_phase()
    t["geometry_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    be = importlib.import_module("world_model.v2.backends.geom_world")
    with BR.use_backend(be):                                       # steps 5-9: ONE override, restored on exit (also on an exception)
        first, first_prompt = r.rounds()
        t["rounds_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        pd, cp, facts = r.plan_phase(first, first_prompt)
        t["plan_s"] = round(time.time() - t0, 1)
        rec["plan"].update(final=_jsonable(pd), plan_key=getattr(cp, "plan_id", None), compiled_wp=_jsonable(cp.wp.key_data(level=True)))
        t0 = time.time()
        r.phase = "run"
        ctx, ep = r.contexts(pd, cp, facts)
        from world_model.v2.runs.carry import probe_select as PS
        run = PS.run_world(ctx)
        t["run_s"] = round(time.time() - t0, 1)
    rec["phases"] = t
    rec["run"] = _jsonable(run)
    n_log = len(rec["requests"]["plan"]["log"])
    extra = r.plan_bud.used - n_log
    if extra > 0:
        rec["requests"]["plan"]["log"].append(dict(i=r.plan_bud.used, kind="run_reasks", n=extra, ok=True, note="Rule 2 / T2 / T4 re-asks made inside probe_select (detail in run.v2.reasks)"))
    _map_run(rec, run, r.plan_bud)


def assumptions_list():
    from world_model.v2.backends import geom_bind as GB
    from world_model.v2.proposer import geo_schema as GSC
    return ["geometry set under noise 'clean' (GeoCfg default) is a NEAR-POINT: half-width values 5.4e-6..7.0e-3 m, median 5.7e-5 m over the 85 field statistics of fill_1120b/halfwidth_clean.json (MEASURED); a pass there does not test an uncertain world (ASSUMED zero sensing noise)",
            f"BIND_FRAC={GB.BIND_FRAC} ASSUMED", f"FULL_FRAC={GB.FULL_FRAC} ASSUMED", f"MIN_VIS_PX={GB.MIN_VIS_PX} ASSUMED",
            f"MAX_QUERIES_PER_ROUND={GSC.MAX_QUERIES_PER_ROUND} ASSUMED", f"MAX_GEO_ROUNDS={GSC.MAX_GEO_ROUNDS} ASSUMED", f"MAX_PLAN_NOW={MAX_PLAN_NOW} ASSUMED",
            "segmentation = privileged sim segmentation (ASSUMED stand-in for the robot's segmenter)",
            "error tables MEASURED over worlds 0..49 (noise draws of other seeds): in-sample for Run 3",
            "one capture of the four lab cameras per world, reused by every probe (ASSUMED: static scene)",
            "camera aim reads the true counter top (a few mm of framing); no number reaches the model",
            "round / plan requests use the plan system prompt (plan format); geometry requests use geo_system",
            "the round's plan reply is the first plan (no separate plan request)",
            "weld keeps the crate offset rigid (MODEL, G2b)", "set = measured intervals; the world is never shrunk to model sensing"]
