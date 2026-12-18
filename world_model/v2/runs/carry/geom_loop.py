"""runs/carry/geom_loop.py -- step 9 (G1 design sec 3): ONE world of the geometry-mode run.  SIMULATION ONLY.   (G6, 11-20)

run_world_geo(task, i, world_truth, gcfg) -> record dict (NEVER raises: any exception is outcome "error", refused_by "error").

What the model sees: the goal in words, four room photos, its OWN entity names, the sets the robot's probes and model queries established, the check results.  The checker reads only the
measured SET (backends/geom_world.GeomWorld); the truth world drives the sim (photos, segmentation for the binder, probes' point clouds, the grasp / carry episode) and the scoring.
Call order (every REQUEST charges the planning budget, RequestBudget(plan_budget = 8, USER 11-20); the run-time call-backs have their own RequestBudget(callback_budget = 4)):
  1 photos           plan_images.render_views(room4)                                     [robot software, no request]
  2 geometry request prompt.geo_first_prompt + photos; an unusable reply (invalid / binder refusal / geometry missing) is re-asked with the matching geo_rejection_prompt (charged)
  3 bind             geom_bind.bind_from_views on the privileged segmentation (ASSUMED stand-in): model entity -> sim entity; the binder's evidence shows photo id + pixel box only
  4 probes           geom_probe_run.run_scene(probe_entity=, mapping=binding.targets) on ONE capture of the four lab cameras (noise = gcfg.noise, rng seeded noise_seed) -> readings into the set
  5 queries          model_query.answer on the set (geometry_mode=True); geo_schema.check_caps (rounds / per-round caps)
  6 set world        GeomWorld(gs, task, nominal, entity_geom=binding.entity_geom); compose(strict=True): a field without a reading -> geometry re-ask (charged)
  7 rounds           prompt.geo_round_prompt (charged): the reply is a plan, or "more" (probes / queries, at most MAX_GEO_ROUNDS such rounds)
  8 plan             the round's plan reply is the first plan; every rejection (schema / compile on the set / pre-grasp rows) is re-asked (propose.reask_rejected, charged)
  9 run              runs/carry/hpp_carry.run_world (USER 2026-12-09 "HPP only"): the plan of step 8 was planned by HPP on the set's planning point world (proposer/compile.build_hpp); base-card rows, the static rows on
                     the HPP samples (backends/hpp_static), the timed recheck, the recovery programs (planners/hpp_recovery), then the plan runs through executor.run_segments.  probe_select.run_world (Rule 1 / 2 / 4,
                     escalation) is NOT on this path: hpp_static.ROWS_NOT_COVERED lists the rows that have no HPP counterpart yet.  The weigh probe IS on it (hpp_carry step 2b).
 10 record           outcome + refused_by + rows + requests + queries + call-backs; scoring is NOT here (run3_geo.py writes it after the world)
The backend override (BR.use_backend(adapters.geom_world)) is entered once for steps 5-9 and restored in `finally`.

Bounds (AGENTS.md): every number is ASSUMED unless stated: MAX_PLAN_NOW (1) = how often a "more" reply after MAX_GEO_ROUNDS is answered with "reply with the plan now" before the world refuses.  The error tables are
MEASURED (nero/results/geom_noise_2026-11-19/fill_1120b/halfwidth_<noise>.json, worlds 0..49 = IN-SAMPLE for Run 3).  One capture of the lab cameras per world is reused by every probe (ASSUMED: a static scene).
"""
from __future__ import annotations

import world_model.v2.core.base_box as BX
from world_model.v2.core.config import config
import contextlib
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
                 "base_cmd", "path_rows", "rule1", "cert_mismatch", "escalation_refused", "geo_remeasure_not_built", "grown_scene_inconsistent", "search_exhausted", "error",
                 "render_failed", "hpp_timed_clearance", "claw_tilt_violation", "hpp_error", "hpp_recovery_not_covered", "hpp_closed_chain", "hpp_obj_tilt", "hpp_joint_limit", "hpp_planned_path", "grasp_not_reached", "planner_defect", "lift_unreachable")
from world_model.v2.core.config import FEEDBACK_MODES            # text | typed | typed_images | critic: the one list (core/config.py)
REACH_KINDS = ("ik_unreachable", "joint_limit", "start_in_collision", "goal_in_collision", "no_path_timeout", "no_path_blocked")   # failure-record kinds that a reach map speaks to: computed once per world on the first such rejection
REACH_GRID = dict(dx_m=(-0.2, 0.2), dy_m=(-0.2, 0.2), dyaw_deg=(0.0, 0.0), dxy_m=0.2, dyaw_step_deg=15.0)    # ASSUMED (raised 2026-12-15): 3 x 3 cells, no yaw sweep, for the critic's reach map; bounds the cost (a cell = one hold solve, 1 to 25 s, cached on disk) in place of reach_map.GRID_DEFAULT (75 cells)
IMAGE_NOTE = "Attached: renders of the measured scene model with the robot at the failing configuration (top, front, and a side view through the slot when the scene has one); red = the colliding links, the note on each image gives the clearances."
IMAGE_NOTE_PLANNED = "Attached: renders of the measured scene model with the robot at the plan's grasp base pose, the arms at the hold pose solved there (the record has no failing configuration, so this is the plan's pose, not a failing one; top, front, and a side view through the slot when the scene has one); red = the colliding links, the note on each image gives the clearances."
MAX_PLAN_NOW = 1          # ASSUMED: a "more" reply after MAX_GEO_ROUNDS rounds is answered once with "reply with the plan now" (charged); another "more" refuses the world (proposer_error)
NOISES = ("clean", "zed2i_lab")
SOURCE = "measured"
EXACT_TRUTH = None        # TEST-ONLY hook for GeoCfg.exact_readings: (m, d, sim entity name) -> {cx,cy,cz,sx,sy,sz,yaw} of the true scene; None in every real run (the loop source never reads the truth)


def scene_kind(task):
    from world_model.v2.backends import geom_probe_run as GPR
    return GPR.scene_kind(task)


def err_table_path(noise, kind):
    """the MEASURED error table of a scene kind (geom_probe_run.scene_kind): the stand scene and the shelf scene each have their own study, the tray / pot / box scenes share one."""
    from world_model.v2.core import results as R
    return Path({"stand": R.GEOM_NOISE_STAND, "shelf": R.GEOM_NOISE_SHELF}.get(kind, R.GEOM_NOISE_SCENES)) / f"halfwidth_{noise}.json"


@dataclass
class GeoCfg:
    spec: str                                 # "mock:geo" | "mock:geo:<variant>" | "claude:claude-sonnet-5-5:high"
    cache_dir: Path | str
    task: str                                 # a registered carry task (core/tasks.TASKS); no default
    offline: bool = False
    noise: str = "clean"                      # "clean" | "zed2i_lab"
    noise_seed: int = 0                       # Run 3: base 1000 + world (ASSUMED: disjoint from the study seeds 0..3)
    err_table: Path | str | None = None       # None -> err_table_path(noise, scene kind)
    plan_budget: int = 8                      # USER 11-20
    callback_budget: int = 4                  # USER 11-20 (= propose.CALLBACK_BUDGET_MAX)
    callback_timeout_s: float = 300.0
    request_timeout_s: float | None = None    # per live request (None = the backend's default)
    out_dir: Path | str = "."
    review_base_clearance_m: float | None = None   # DIAGNOSTIC ONLY (USER 11-23 "Search + review the 5 mm"): the base-move sweep clearance in place of CLEARANCE_MIN (5 mm ASSUMED); recorded
    hpp_dir: Path | str | None = None         # where the HPP problems and their solution cache go (None -> <out_dir>/hpp); one folder per world: <hpp_dir>/<task>_w<ii>_<noise>.  The cache key is the problem's content, so a rerun on the same worlds is a cache hit
    hpp_timeout_s: float | None = None        # override of the HPP solve timeout (None = planners/hpp_planner.run's own: the sum of the part budgets + the shortcut caps + 600 s)
    feedback: str | None = None               # text | typed | typed_images | critic: what the actor gets after a rejection.  None -> core/config.config().feedback (the one setting; BIMANUAL_FEEDBACK), resolved in __post_init__.
                                              # text = the checker's reason strings (today's loop, byte-identical); typed = the failure record (backends/failure_record.py); typed_images = the record + the failure renders attached to the re-ask;
                                              # critic = the record -> a second model's validated advice (proposer/critic.py; actor-critic plan S4)
    critic_spec: str | None = None            # the critic's model spec (proposer/pan/llm.py string, or "mock:critic:<variant>"); None -> config().critic_spec; required with feedback == "critic"; its cache is <cache_dir>_critic (never the actor's)
    critic_budget: int | None = None          # None -> config().critic_budget (USER 2026-12-15 "8 actor + 8 critic": critic requests per world, each what-if round is one, counted apart from plan_budget)
    replay_advice: bool | None = None         # evaluation only: replay each advised edit through geo_check and record the verdict (None -> config().critic_replay); never shown to the actor, never charged
    exact_readings: bool = False              # TEST-ONLY (never an env var, not a run3_geo flag): every Reading = the TRUE value, half-width 0, so the measured set is a point at the truth

    def __post_init__(self):
        c = config()
        self.feedback = c.feedback if self.feedback is None else self.feedback
        self.critic_spec = c.critic_spec if self.critic_spec is None else self.critic_spec
        self.critic_budget = int(c.critic_budget if self.critic_budget is None else self.critic_budget)
        self.replay_advice = c.critic_replay if self.replay_advice is None else bool(self.replay_advice)


PLANNER_DEFECT = "planner_defect"      # refusal code of a defect of the planner itself (the HPP branch: part gap, missing tilt, problem/solution key mismatch): the world ends with it, the critic is not asked
CRITIC_STOP = "critic_stop:"      # refused_by of a world the critic's stop rule ended: "critic_stop:<rule>", rule = repeated_plan | stalled | critic_budget (the planner's own code is kept as refusal.last_planner_code)


class _Refuse(Exception):
    def __init__(self, code, why, phase="", **extra):
        super().__init__(why)
        assert code in REFUSAL_CODES or code.startswith(CRITIC_STOP), code
        self.code, self.why, self.phase, self.extra = code, str(why), phase, extra


def image_note(record):
    """the note that goes with the failure renders: IMAGE_NOTE when the record has a failing configuration (the robot is drawn there), else IMAGE_NOTE_PLANNED (the robot is drawn at the plan's grasp base pose)."""
    return IMAGE_NOTE if isinstance(record, dict) and record.get("config") is not None else IMAGE_NOTE_PLANNED


def _last_rejection(rej, ref, reason, code, why, stop_rule=None, **extra):
    """the refusal of a plan loop that ended on a rejected plan: it carries the cause of the LAST rejection.  A planner / grasp refusal (ref) or a checker reason that is a refusal code of its own
    (reason=missing_card ...) gives the code; else `code`, with the rejection's text after `why`.
    stop_rule (the critic's stop rule that ended the loop): the world is refused with code "critic_stop:<rule>", whatever the planner said; the planner's own code is kept as extra["last_planner_code"]."""
    e = _last_rejection_planner(rej, ref, reason, code, why, **extra)
    if stop_rule is None:
        return e
    planner_code = ref[0] if ref is not None else (reason if reason in REFUSAL_CODES else None)       # the planner's / checker's own code of the last rejection; None when the rejection carried none (a schema or compile reason)
    return _Refuse(CRITIC_STOP + stop_rule, e.why, "plan", **dict(e.extra, last_planner_code=planner_code, stop_rule=stop_rule))


def _last_rejection_planner(rej, ref, reason, code, why, **extra):
    if ref is not None:
        return _Refuse(ref[0], ref[1], "plan", kind=ref[0], planner_reason=reason, **extra)
    text = "; ".join(str(r) for r in rej["reasons"] if not str(r).startswith("reason="))
    if reason in REFUSAL_CODES:
        return _Refuse(reason, text, "plan", planner_reason=reason, **extra)
    return _Refuse(code, f"{why}; the last rejection ({rej['stage']}): {text}", "plan", planner_reason=reason, **extra)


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
    from world_model.v2.core.results import clean
    return clean(x)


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
        if g.feedback not in FEEDBACK_MODES:
            raise ValueError(f"feedback {g.feedback!r} not in {FEEDBACK_MODES}")
        if g.feedback == "critic" and not g.critic_spec:
            raise ValueError("feedback 'critic' needs critic_spec")
        self.critic_bud = PP.RequestBudget(int(g.critic_budget))     # the critic's own requests (actor-critic plan S4); untouched unless feedback == "critic"
        self.critic_be = None
        self.fail_records = []                                       # [{"plan_id", "record"}] of the rejected attempts of this world (critic mode)
        self.margins = []                                            # binding_margin() of each of them (stall rule)
        self._digest, self._reach, self._reach_failed = None, None, False
        self._replay_left_s = None                                   # set inside replay_advice: the HPP time left for the replays of one attempt
        self.overlays = {}                                           # attempt -> [{label, lines}]: the text drawn on that attempt's renders (numbers the critic may quote)     # per-world caches: scene digest, reach map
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
        t_req = time.time()
        res = self.PP.geo_request(prompt, images, self.be, self.plan_bud, system=system)
        self.log.append(dict(i=self.plan_bud.used, kind=kind, wall_s=res.get("wall_s"), ok=bool(res.get("ok")), request_hash=res.get("request_hash"), cached=res.get("cached"),
                             t_start_unix=round(t_req, 1), cli=self.PP.cli_summary(res.get("cli")),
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
        from world_model.v2.perception.carry import plan_images as PI
        from world_model.v2.runs.carry import box_score as BSC
        g, task, i = self.g, self.task, self.i
        kind = GPR.scene_kind(task)
        path = Path(g.err_table) if g.err_table else err_table_path(g.noise, kind)
        if not path.exists():
            raise _Refuse("err_table_missing", f"error table {path} does not exist (noise {g.noise}, kind {kind})", "pre")
        self.errs, self.ns = GPR.scene_tables(*GPR.err_table_from_study(path), kind)
        self.rec["geometry"]["err_table"] = dict(path=str(path), sha256=_sha(path), kind=kind, tag="MEASURED runs/geom_noise_study (worlds 0..49: IN-SAMPLE)")
        self.err_path = path                                                          # recorded beside the HPP problem (hpp_opts): the noise level the plan's geometry was measured with
        self.m, self.d = BSC._settled(self.world, task)                              # the TRUE scene, exactly as the photos show it (sim only: photos, segmentation, point clouds)
        pi = PI.render_views(task, i, "room4", Path(g.out_dir) / "photos" / f"w{i:02d}")
        self.paths, self.cams = list(pi.paths), list(pi.cameras)
        if len(self.paths) != 4 or not all(Path(p).exists() for p in self.paths):
            raise _Refuse("error", f"photos: {len(self.paths)} paths, cameras {self.cams}", "pre")
        self.rec["geometry"]["photos"] = dict(cameras=self.cams, paths=self.paths, size=list(pi.size), assumptions=_jsonable(pi.assumptions))
        self.views = GB.segmentation_views(self.m, self.d, self.world)
        self.geom_ent = GB.sim_geom_map(self.m, task)
        self.be = self.PP.make_backend(g.spec, Path(g.cache_dir), g.offline, g.request_timeout_s)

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
                from world_model.v2.core import geometry as GM
                try:
                    out = GPR.run_scene(self.m, self.d, self.world, self.gs, self.errs, noise=self.g.noise, rng=self.rng, mapping=mapping, n_table=self.ns, clouds=self.clouds, probe_entity=ent, task=self.task, missing=nomiss)
                except GM.GeometryMissing as e:                          # the scene cannot be measured as built (e.g. the shelf model, C12): a named refusal, not an "error"
                    raise _Refuse("geometry_missing", f"probe of {ent!r}: {e}", "probes")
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
        tabs = [g["err_table"]["path"]] if "err_table" in g else []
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
            t = float(tb["cz"]) + float(tb["sz"]) / 2 if f == G.TOP else float(tb[f])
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
        """compile on the SET (the backend override must be active; HPP plans it, proposer/compile.build_hpp); raises schema.PlanRejected.  -> CompiledPlan.  The plan carries the MODEL's support names (canonical_plan maps them)."""
        from world_model.v2.core import geometry as GM
        from world_model.v2.proposer import schema as S
        from world_model.v2.proposer import prompt as PR
        from world_model.v2.proposer import compile as PC
        try:
            cp = PC.compile_plan(PR.canonical_plan(plan, self.gs, self.task), self.task, world=self.gw, cmd=BX.ROUTE_CMD, hpp=self.hpp_opts())
        except GM.GeometryMissing:
            raise S.PlanRejected("compile", ["the geometry set lacks a field the checker needs for this plan (fields with status 'missing' or 'contradiction' in GEOMETRY STRUCTURE are unusable)"])
        if cp.hpp is None:                       # a plan HPP did not plan has no run path (set-mode compile always sets it)
            raise S.PlanRejected("planner", ["the compiled plan carries no HPP plan (a set-world compile plans with HPP: proposer/compile.build_hpp)", "reason=hpp_error"])
        return cp

    def hpp_opts(self):
        """options of the HPP solve of this world: its own folder under the HPP dir (problem.json + the solution cache keyed by the problem's content), the optional timeout override."""
        base = Path(self.g.hpp_dir) if self.g.hpp_dir else Path(self.g.out_dir) / "hpp"
        d = dict(out_dir=str(base / f"{self.task}_w{self.i:02d}_{self.g.noise}"))
        try:                                                                  # plan_meta.json beside the problem (not part of the solution-cache key): which noise level / error table the plan's measured geometry has
            Path(d["out_dir"]).mkdir(parents=True, exist_ok=True)
            (Path(d["out_dir"]) / "plan_meta.json").write_text(json.dumps(dict(task=self.task, world=int(self.i), noise=self.g.noise, noise_seed=int(self.g.noise_seed),
                                                                              err_table=str(getattr(self, "err_path", "") or "") or None), indent=1))
        except OSError:
            pass
        if getattr(self, "_replay_left_s", None) is not None:                 # inside replay_advice: what is left of the attempt's shared HPP budget
            d["timeout_s"] = float(self._replay_left_s)
        elif self.g.hpp_timeout_s is not None:
            d["timeout_s"] = float(self.g.hpp_timeout_s)
        return d

    def hpp_budget_s(self):
        """the per-world HPP budget [s]: GeoCfg.hpp_timeout_s, else planners/hpp_planner.run's own default (sum of the part budgets + 3 shortcut passes + 600 s, backends/hpp_problem BUDGET_S / SHORTCUT_S)."""
        if self.g.hpp_timeout_s is not None:
            return float(self.g.hpp_timeout_s)
        from world_model.v2.backends import hpp_problem as HPR
        return float(sum(HPR.BUDGET_S.values()) + 3 * HPR.SHORTCUT_S + 600.0)

    def plan_phase(self, first, first_prompt):
        """the first plan = the round's reply; every rejection re-asked with propose.reask_rejected (charged, no cap but the budget).  -> (plan dict (model names), CompiledPlan, facts)."""
        from world_model.v2.proposer import schema as S
        from world_model.v2.proposer import prompt as PR
        from world_model.v2.backends import failure_record as FR
        PP = self.PP
        self.phase = "plan"
        facts = PR.geo_facts(self.task, self.gs, self.answers)
        supports = tuple(facts["task"]["supports"])
        system = PR.system(self.task)
        rejected, hist = [], []
        n = 0
        last_ref, last_reason = None, None
        d, prec = PP._finish("plan", self.task, self.g.spec, self.be, first.get("request_hash"), dict(cached=first.get("cached"), wall_s=first.get("wall_s")), first.get("wall_s") or 0.0, system,
                             first_prompt, None, first.get("text") or "", supports) if first.get("text") is not None else (dict(status="plan_rejected", stage="schema", reasons=[first.get("why")]), dict(reply_text=""))
        while True:
            n += 1
            accepted, rej, last_ref, last_reason, frec = None, None, None, None, None
            if d.get("status") != "ok":
                rej = dict(stage=d.get("stage"), reasons=list(d.get("reasons") or []))
                frec = FR.record_from(rej, None, self.gw, self.task)
            else:
                try:
                    accepted = self.geo_check(d)
                except S.PlanRejected as e:
                    rej = dict(stage=e.stage, reasons=list(e.reasons))
                    last_ref = PP._refusal_of(e)               # (kind, reason) when the planner refused (a PlanRefused in the cause chain), else None
                    last_reason = _planner_reason(e.reasons)   # the planner's own name for it (reason=hpp_no_path | hpp_error | missing_card | hpp_unsupported_scene ...), kept in the refusal record
                    frec = FR.record_from(e, d, self.gw, self.task)      # the typed failure record (S1): stored with every rejected attempt; the re-ask carries it when config().feedback == "typed"
            if rej is None:
                self.rec["plan"].update(reasks=len(rejected), rejected_attempts=_jsonable(hist))
                return d, accepted, facts
            hist.append(dict(attempt=n, plan_id=d.get("plan_id"), request_hash=prec.get("request_hash"), stage=rej["stage"], reasons=[str(r)[:300] for r in rej["reasons"]][:6], record=frec))
            if last_reason == PLANNER_DEFECT or (last_ref is not None and last_ref[0] == PLANNER_DEFECT):     # our planner's bug (part gap, missing tilt, problem/solution key mismatch), not the plan's: no critic round, no re-ask
                self.rec["plan"].update(reasks=len(rejected), rejected_attempts=_jsonable(hist))
                raise _last_rejection(rej, last_ref, last_reason, PLANNER_DEFECT, "; ".join(str(r) for r in rej["reasons"] if not str(r).startswith("reason="))[:600] or "planner defect")
            if str(self.g.spec).endswith(":search") and d.get("status") == "ok":
                self.rec["plan"].update(reasks=len(rejected) + 1, rejected_attempts=_jsonable(hist))
                return self.search_phase(d, facts, supports)
            rejected.append(dict(plan=d, reply=prec.get("reply_text"), record=frec, **rej))
            if sum(r["reply"] == prec.get("reply_text") for r in rejected) >= PP.MAX_IDENTICAL_REJECTED:
                self.rec["plan"].update(reasks=len(rejected), rejected_attempts=_jsonable(hist))
                raise _last_rejection(rej, last_ref, last_reason, "proposer_error", f"the model returned an identical rejected reply {PP.MAX_IDENTICAL_REJECTED} times")
            kw = {}
            if self.g.feedback == "typed_images" and d.get("status") == "ok":     # the record is in the prompt (config().feedback); the renders of the failing configuration ride on the re-ask
                try:
                    imgs = self.failure_images(frec, d, n, strict=True)
                except _Refuse:
                    self.rec["plan"].update(reasks=len(rejected), rejected_attempts=_jsonable(hist))
                    raise
                if imgs:
                    kw.update(images=imgs, image_note=image_note(frec))
            if self.g.feedback == "critic" and self.plan_bud.remaining >= 1:     # failure record -> critic (what-ifs) -> validated advice -> the actor's re-ask (prefix); the stop rules end the loop here.  No actor request left: no critic step (the re-ask ends in request_cap)
                prefix, stop = self.critic_step(d, rej, last_ref, last_reason, hist, facts, frec)
                if stop:
                    self.rec["plan"].update(reasks=len(rejected), rejected_attempts=_jsonable(hist))
                    raise _last_rejection(rej, last_ref, last_reason, stop["code"], stop["why"], stop_rule=stop["rule"] if stop["code"] == "proposer_error" else None, **stop.get("extra", {}))
                if prefix:
                    kw["prefix"] = prefix
            t0 = time.time()
            try:
                d, prec = PP.reask_rejected(self.task, rejected, facts, self.g.spec, str(self.g.cache_dir), self.g.offline, budget=self.plan_bud, **kw)
            except PP.RequestCapReached as e:
                self.log.append(dict(i=self.plan_bud.used, kind="reask_rejected", wall_s=None, ok=False, why=str(e)[:200]))
                self.rec["plan"].update(reasks=len(rejected), rejected_attempts=_jsonable(hist))
                raise _last_rejection(rej, last_ref, last_reason, "request_cap", str(e), which="plan")
            except Exception as e:
                self.log.append(dict(i=self.plan_bud.used, kind="reask_rejected", wall_s=round(time.time() - t0, 2), ok=False, why=f"{type(e).__name__}: {e}"[:300]))
                self.rec["plan"].update(reasks=len(rejected), rejected_attempts=_jsonable(hist))
                from world_model.v2.core.types import PlanRefused
                if isinstance(e, PlanRefused):                 # oracle_refused: the mock oracle's own truth planner found no plan (not a model failure)
                    raise _Refuse("oracle_refused", f"{type(e).__name__}: {e}", "plan", kind=PP.failure_kind(e), planner_reason=e.info.get("reason"))
                raise _Refuse("proposer_error", f"{type(e).__name__}: {e}", "plan")
            self.log.append(dict(i=self.plan_bud.used, kind="reask_rejected", wall_s=prec.get("wall_s"), ok=d.get("status") == "ok", request_hash=prec.get("request_hash"), cached=prec.get("cached")))

    # ------------------------------------------------------------------------------------------------------------------------------ step 9
    # ------------------------------------------------------------------------------------------------------------------------------ step 8b (feedback == "critic")
    def failure_record(self, d, rej, last_ref, last_reason, record=None):
        """the typed failure record of a rejection (backends/failure_record.py, contract: stage, part, kind, summary, plan_field, evidence, raw, config).  plan_phase builds it once per rejected attempt (`record`);
        when it is not given it is built here from the rejection (never raises: FR.record_from turns an internal error into a record of kind "other")."""
        if record:
            return record
        from world_model.v2.backends import failure_record as FR
        return _jsonable(FR.record_from(dict(stage=rej["stage"], reasons=list(rej["reasons"])), d if d.get("status") == "ok" else None, self.gw, self.task))

    def failure_images(self, record, d, attempt, strict=False):
        """the renders of the failing configuration (perception/carry/failure_views.render_failure: top, front, side_slot) -> [path].  [] when the render fails (the error is kept in rec["failure_images_errors"], never raised)
        unless strict (typed_images: the images ARE the feedback mode): then a render error refuses the world, _Refuse("render_failed")."""
        out = Path(self.g.out_dir) / "failure_views" / f"w{self.i:02d}" / f"a{attempt}"
        try:
            from world_model.v2.perception.carry import failure_views as FV
            views = FV.render_failure(self.task, self.gw, record, d, out)
            self.overlays[attempt] = [dict(label=v.get("label"), lines=list(v.get("overlay") or [])) for v in views]
            return [str(v["path"]) for v in views]
        except Exception as e:
            self.rec.setdefault("failure_images_errors", []).append(dict(attempt=attempt, why=f"{type(e).__name__}: {e}"[:300]))
            if strict:
                raise _Refuse("render_failed", f"typed_images: the render of the failing configuration (attempt {attempt}) failed: {type(e).__name__}: {e}"[:400], "plan", attempt=attempt)
            return []

    def scene_digest_once(self):
        """backends/scene_digest.scene_digest of the measured set, once per world (None + an error note when it fails)."""
        if self._digest is None:
            try:
                from world_model.v2.backends import scene_digest as SD
                self._digest = _jsonable(SD.scene_digest(self.task, self.gw))
            except Exception as e:
                self._digest = dict(error=f"{type(e).__name__}: {e}"[:300])
        return self._digest

    def reach_map_once(self, record, d, attempt=None):
        """backends/reach_map.reach_map on REACH_GRID: the GRID is computed ONCE per world, on the first rejection whose record is a reach / hold / no_path kind (or a G0..G2 part), and kept; for every later
        attempt the plan star (plan_cell) and the picture are recomputed for THAT attempt's plan (reach_map.with_plan; the cells are not solved again).  The map's wall cap is reach_map.REACH_CAP_S (cells not
        done are `unknown`).  None before the first such rejection or when it fails (the error is kept in rec["critic"]["reach_map_error"])."""
        if self._reach_failed:
            return None
        from world_model.v2.backends import reach_map as RM
        od = Path(self.g.out_dir) / "critic_views" / f"w{self.i:02d}"
        if self._reach is None:
            if record.get("kind") not in REACH_KINDS and record.get("part") not in ("G0", "G1", "G2"):
                return None
            try:
                t0 = time.time()
                self._reach = _jsonable(RM.reach_map(self.task, self.gw, d, grid=REACH_GRID, out_dir=od))
                self.rec["critic"]["reach_map_wall_s"] = round(time.time() - t0, 1)
            except Exception as e:
                self._reach_failed = True
                self.rec["critic"]["reach_map_error"] = f"{type(e).__name__}: {e}"[:300]
            return self._reach
        if attempt is None:
            return self._reach
        try:
            return _jsonable(RM.with_plan(self._reach, self.task, self.gw, d, out_dir=od, tag=f"a{attempt}"))
        except Exception as e:                                                  # keep the grid, drop the star: a star of ANOTHER plan would mislead
            self.rec["critic"]["reach_map_error"] = f"with_plan (attempt {attempt}): {type(e).__name__}: {e}"[:300]
            return dict(self._reach, plan_cell=None, image=None)

    def critic_extras(self, record, d, attempt):
        """-> (image paths, reach map, errors) of this attempt for the critic: the failure renders (failure_images) and the reach map (reach_map_once; its heat map is attached too).  A failure of either is logged, never raised."""
        images = self.failure_images(record, d, attempt)
        err = [e["why"] for e in self.rec.get("failure_images_errors", []) if e["attempt"] == attempt]
        reach = self.reach_map_once(record, d, attempt)
        if isinstance(reach, dict) and reach.get("image"):
            images.append(str(reach["image"]))
        if self.rec["critic"].get("reach_map_error"):
            err.append("reach_map: " + self.rec["critic"]["reach_map_error"])
        return images, reach, err

    def what_if(self, q):
        """one what-if query of the critic -> the answer dict (read-only, on the measured set; backends/model_query.answer: status ok | refused | invalid, verdict, evidence, guarantee sampled | refuted).
        The four queries are base_shift {dx, dy (m), dyaw (deg)}, roll_flip {}, lead_arm {arm}, approach_from {dir}."""
        from world_model.v2.backends import model_query as MQ
        from world_model.v2.proposer import geo_schema as GSC
        name = q["query"]
        if name not in GSC.QUERY_SKILLS:
            return dict(query=name, status="invalid", why=f"the what-if tool {name!r} is not built in this checkout (geo_schema.QUERY_SKILLS has {list(GSC.QUERY_SKILLS)})", guarantee=None)
        be = importlib.import_module("world_model.v2.backends.geom_world")
        ans = MQ.answer(dict(query=name, args=q["args"]), self.task, be, self.gw, geometry_mode=True)
        return dict(ans, query=name, args=dict(q["args"]))                      # contract: "query" is the name; the arguments ride beside it

    def critic_backend(self):
        from world_model.v2.proposer import critic as CR
        if self.critic_be is None:
            cache = Path(self.g.cache_dir)
            self.critic_be = CR.make_backend(self.g.critic_spec, cache.parent / (cache.name + "_critic"), self.g.offline, self.g.request_timeout_s)
        return self.critic_be

    def critic_step(self, d, rej, last_ref, last_reason, hist, facts, record=None):
        """one rejected attempt in critic mode -> (prefix for the actor's re-ask | None, stop | None).  stop = dict(code, why, extra): the loop ends with that refusal.
        Order: record -> stop rules (repeated plan id, 2 rejections without a gain in the binding margin, critic budget) -> digest -> critic (what-if rounds) -> validated advice.
        An attempt without a valid plan (a parse / schema rejection) has nothing to advise on: the actor gets the record only.  Invalid advice is dropped and logged: record only."""
        from world_model.v2.proposer import critic as CR
        cs = self.rec["critic"]
        attempt = len(hist)
        plan_id = d.get("plan_id")
        record = self.failure_record(d, rej, last_ref, last_reason, record)
        earlier = [dict(h) for h in self.fail_records]
        self.fail_records.append(dict(plan_id=plan_id, record=record))
        self.margins.append(CR.binding_margin(record))
        ent = dict(attempt=attempt, plan_id=plan_id, stage=rej["stage"], record_kind=record.get("kind"), binding=self.margins[-1])
        cs["attempts"].append(ent)
        self.rec["requests"]["critic"] = dict(max=self.critic_bud.max, used=self.critic_bud.used)
        rule = None
        if CR.repeated_plan(plan_id, [h["plan_id"] for h in earlier]):
            rule = ("repeated_plan", "proposer_error", f"the actor wrote plan {plan_id} again (already rejected)", {})
        elif CR.stalled(self.margins):
            m = self.margins[-1]
            rule = ("stalled", "proposer_error", f"{CR.STALL_ROUNDS} rejections in a row without a gain in the binding margin (row {m['name']}, margin {m['margin']:.4g})", {})
        elif d.get("status") == "ok" and self.critic_bud.remaining < 1:
            rule = ("critic_budget", "request_cap", f"critic request cap reached: {self.critic_bud.used} of {self.critic_bud.max} requests used", dict(which="critic"))
        if rule:
            cs["stop"] = dict(rule=rule[0], why=rule[2], attempt=attempt)
            ent["skipped"] = f"stop rule {rule[0]}"
            return None, dict(code=rule[1], why=rule[2], extra=rule[3], rule=rule[0])
        if d.get("status") != "ok":
            ent["skipped"] = f"no valid plan (stage {rej['stage']}): the actor gets the record only"
            return CR.actor_block(record, None), None
        t0 = time.time()
        images, reach, err = self.critic_extras(record, d, attempt)
        if err:
            ent["extras_errors"] = err
        supports = tuple(facts["task"]["supports"])
        digest = CR.build_digest(task=self.task, constraints=dict(goal=facts["task"]["instruction"], plan_format=facts["vocabulary"],
                                                                  rules="the checkers and the motion planner admit or refuse; only the step arguments of the plan can change"),
                                 plan=d, records=[record], history=_jsonable(earlier), scene_digest=dict(model=self.scene_digest_once(), facts=dict(task=facts["task"], robot=facts["robot"], geometry=facts["geometry"])),
                                 reach_map=reach, images=images, render_overlays=self.overlays.get(attempt, []))
        res = CR.advise(backend=self.critic_backend(), budget=self.critic_bud, spec=self.g.critic_spec, digest=digest, plan=d, task=self.task, supports=supports,
                        what_if_fn=self.what_if, images=images)
        ent.update(digest_sha=res["digest_sha"], end=res["end"], validation=res["validation"], rounds=res["rounds"], what_ifs=res["what_ifs"], advice=res["advice"], requests=res["requests"],
                   critic_wall_s=res["wall_s"], images=images, wall_s=round(time.time() - t0, 2))
        cs["info"] = dict(spec=res["spec"], model=res["model"], reasoning=res["reasoning"], backend=res["backend"], caveats=res["caveats"], prompt_version=res["prompt_version"])
        self.rec["requests"]["critic"] = dict(max=self.critic_bud.max, used=self.critic_bud.used)
        cs["budget"] = self.critic_bud.record()
        if self.g.replay_advice and res["advice"] and res["advice"].get("edits"):
            ent["replay"] = self.replay_advice(d, record, res["advice"])                 # evaluation only: after the actor's prompt is decided, nothing below reads it
        return CR.actor_block(record, res["advice"], d), None

    def replay_advice(self, d, record, advice):
        """EVALUATION ONLY (advice accuracy, plan S6): each advised edit alone, then all together when there are several (at most critic.MAX_REPLAYS sets), applied to the rejected plan `d` and run through
        geo_check (compile + HPP; a content-keyed HPP cache hit when the actor later writes the same plan).  -> [dict(mode single|all, fields, admitted, stage, kind, binding, improved, wall_s, error)];
        improved = the replay is admitted, or fails at a later stage / with a larger margin on the same row than the rejection it answers (critic.record_improved).  Recorded only: the actor never sees it."""
        from world_model.v2.backends import failure_record as FR
        from world_model.v2.proposer import critic as CR
        from world_model.v2.proposer import critic_schema as CS
        from world_model.v2.proposer import schema as S
        edits = advice["edits"]
        sets = [([e], "single") for e in edits] + ([(list(edits), "all")] if len(edits) > 1 else [])
        out = []
        budget, t_start = self.hpp_budget_s(), time.monotonic()      # ONE HPP budget for all the replays of this attempt (the per-world budget, not one per replay)
        try:
            for es, mode in sets[:CR.MAX_REPLAYS]:
                t0 = time.time()
                ent = dict(mode=mode, fields=[e["field"] for e in es], admitted=None, stage=None, kind=None, binding=None, improved=None, error=None)
                left = budget - (time.monotonic() - t_start)
                self._replay_left_s = max(left, 1.0)
                d2, err = CS.apply_edits(d, es)
                if err:
                    ent["error"] = err[:300]
                elif left <= 0:
                    ent.update(unknown=True, error=f"not replayed: the HPP budget of {budget:g} s shared by the replays of this attempt is used up (unknown, time cap)")
                else:
                    try:
                        self.geo_check(d2)
                        ent.update(admitted=True, improved=True)
                    except S.PlanRejected as e:
                        if any("timeout" in str(r).lower() for r in e.reasons):           # the planner ran out of time: neither admitted nor refused
                            ent.update(admitted=None, unknown=True, stage=e.stage, error="unknown (time cap): " + "; ".join(str(r) for r in e.reasons)[:200])
                        else:
                            fr = _jsonable(FR.record_from(e, d2, self.gw, self.task))
                            ent.update(admitted=False, stage=e.stage, kind=fr.get("kind"), binding=CR.binding_margin(fr), improved=CR.record_improved(record, fr))
                    except Exception as e:
                        ent["error"] = f"{type(e).__name__}: {e}"[:300]
                ent["wall_s"] = round(time.time() - t0, 1)
                out.append(ent)
        finally:
            self._replay_left_s = None
        return out

    def search_phase(self, first, facts, supports):
        """mock:geo:search only (USER 11-23): after the oracle's plan is rejected, check the oracle's plan family (proposer/mock.py SEARCH_*, ASSUMED grids) with geo_check on THIS run's
        measured set until one is admitted.  No request is charged (the oracle is not a model).  A grasp-stage rejection drops that pre-grasp offset.  -> (plan dict, CompiledPlan, facts);
        none admitted -> _Refuse("search_exhausted"): no plan found in the searched family (not: no plan exists)."""
        from world_model.v2.proposer import mock as MK
        from world_model.v2.proposer import schema as S
        goal = next((st.get("args", {}).get("support") for st in first.get("steps", []) if st.get("skill") == "place"), None)
        tried = []
        self.rec["plan"]["search"] = dict(grid=dict(premove=[list(p) if not isinstance(p, str) else p for p in MK.SEARCH_PREMOVE], lift_extra_m=list(MK.SEARCH_LIFT_EXTRA_M),
                                                    max_checks=MK.SEARCH_MAX, tag="ASSUMED search grids"), goal_support=goal, tried=tried)
        for pm in MK.SEARCH_PREMOVE:
            for lift in MK.search_variants():
                if pm == "table" and lift == MK.ORACLE_LIFT_EXTRA_M:
                    continue                                                       # = the oracle's own plan, rejected above
                if len(tried) >= MK.SEARCH_MAX:
                    raise _Refuse("search_exhausted", f"no admitted plan in {len(tried)} checks (SEARCH_MAX, ASSUMED); last: {tried[-1]['stage']}: {tried[-1]['why'][:200]}", "plan")
                t0 = time.time()
                knobs = dict(premove=pm if isinstance(pm, str) else list(pm), lift_extra_m=lift)
                try:
                    text = json.dumps(MK.oracle_plan(self.task, self.i, goal, premove=pm, lift_extra=lift))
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
                        break                                                      # the grasp itself fails: no lift change fixes it
                    continue
                tried.append(dict(knobs, stage="admitted", why="", wall_s=round(time.time() - t0, 2)))
                self.rec["plan"]["search"]["admitted"] = knobs
                return d, cp, facts
        raise _Refuse("search_exhausted", f"no admitted plan in the searched family ({len(tried)} checks)" + (f"; last: {tried[-1]['stage']}: {tried[-1]['why'][:200]}" if tried else ""), "plan")

    def run_hpp(self, plan_pd, cp):
        """step 9: the HPP carry of this world (runs/carry/hpp_carry.run_world).  -> the run record `_map_run` reads."""
        from world_model.v2.core import tasks as TK
        from world_model.v2.runs.carry import hpp_carry as HC
        return HC.run_world(self.task, self.i, self.world, self.gw, cp, td=TK.task(self.task), static_log=self.static_log, plan_probes=HC.probe_ids(plan_pd))


def _planner_reason(reasons):
    """the `reason=<name>` a compile rejection of stage "planner" carries (proposer/compile: f"reason={e.info.get('reason')}"); None when it has none."""
    for r in reasons or ():
        if str(r).startswith("reason="):
            return str(r)[len("reason="):]
    return None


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
    """the run record (runs/carry/hpp_carry.py) -> outcome / refused_by / refusal."""
    carried = "carry" in run
    res = run.get("result") or {}
    v2 = run.get("v2") or {}
    blob = json.dumps(run, default=str)
    unsafe = bool(res.get("unsafe") or run.get("any_U"))
    if carried and res.get("success") and not unsafe:
        rec["outcome"] = "delivered"
        return
    if carried and res.get("success"):                              # on the goal, but a safety flag fired on the way: not a delivery
        kinds = sorted({k for s in (run.get("carry") or {}).get("segments", []) for k in ((s.get("nominal") or {}).get("viol_all") or {})})
        rec["outcome"] = "failed"
        rec["refusal"] = dict(code=None, why=f"the object is on the goal, but a safety flag fired: {', '.join(kinds) or run.get('pre_grasp_viol') or 'see any_U'}", phase="run")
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
    why = run.get("refused") or (run.get("decision") or {}).get("action") or run.get("reason") or run.get("outcome")
    rec["refusal"] = dict(code=code, why=str(why)[:400], phase="run", run_refused_by=rb)
    rec["refused_by"] = code


def run_world_geo(task, i, world_truth, gcfg: GeoCfg) -> dict:
    """one world (see _run_world_geo).  The world runs with config().feedback = gcfg.feedback (the actor's prompt reads the setting), so the GeoCfg and the setting cannot disagree; restored after."""
    from world_model.v2.core.config import override
    with override(feedback=gcfg.feedback):
        return _run_world_geo(task, i, world_truth, gcfg)


def _run_world_geo(task, i, world_truth, gcfg: GeoCfg) -> dict:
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
                             prompt_version=PR.PROMPT_VERSION, geo_prompt_version=PR.GEO_PROMPT_VERSION,
                             feedback=gcfg.feedback),                          # text | typed | typed_images | critic: what a re-ask after a rejection carries (core/config.py)
               requests=dict(plan=dict(max=int(gcfg.plan_budget), used=0, log=[]), callback=dict(max=int(gcfg.callback_budget), used=0, log=[])),
               geometry=dict(noise=gcfg.noise, noise_seed=int(gcfg.noise_seed), prior_contradictions=[], contradictions=[]), queries=[], callbacks=[], rows=[], plan=dict(final=None, plan_key=None, reasks=0),
               run=None, assumptions=assumptions_list() + (["TEST-ONLY exact_readings: every reading is the TRUE value with half-width 0 (MODEL); not a measurement"] if gcfg.exact_readings else []), phases={}, scoring=None, wall_s=None)
    if gcfg.feedback != "text":                                                   # a text run's record is unchanged: no key of the actor-critic setting
        rec["feedback"] = gcfg.feedback
    if gcfg.feedback == "critic":
        rec["critic"] = dict(spec=gcfg.critic_spec, budget=dict(max=int(gcfg.critic_budget), used=0), attempts=[], stop=None, info=None)
        rec["requests"]["critic"] = dict(max=int(gcfg.critic_budget), used=0)
        rec["assumptions"].append("critic loop: MAX_WHAT_IF_ROUNDS, STALL_ROUNDS, STALL_GAIN_FRAC and the validator's MAX_* are ASSUMED (proposer/critic.py, proposer/critic_schema.py); the critic is advisory, the checkers admit")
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
            if gcfg.feedback == "critic":
                rec["requests"]["critic"]["used"] = r.critic_bud.used
                rec["critic"]["budget"] = r.critic_bud.record()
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
            if isinstance(run, dict) and run.get("hpp"):
                rec["hpp"] = _jsonable(run["hpp"])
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
        rec["plan"].update(final=_jsonable(pd), plan_key=getattr(cp, "plan_id", None), compiled_wp=_jsonable(cp.wp.key_data(level=True)), planner=_jsonable(cp.planner))
        t0 = time.time()
        r.phase = "run"
        run = r.run_hpp(pd, cp)
        t["run_s"] = round(time.time() - t0, 1)
    rec["phases"] = t
    rec["run"] = _jsonable(run)
    n_log = len(rec["requests"]["plan"]["log"])
    extra = r.plan_bud.used - n_log
    if extra > 0:
        rec["requests"]["plan"]["log"].append(dict(i=r.plan_bud.used, kind="run_reasks", n=extra, ok=True, note="re-asks made after the plan loop"))
    _map_run(rec, run, r.plan_bud)
    if rec.get("outcome") != "delivered" and isinstance(rec.get("refusal"), dict):     # a run stop / refused row: a stage run (pre_grasp_rows | admission) failure record, nothing re-plans on it yet
        from world_model.v2.backends import failure_record as FR
        rows = _rows_of(run if isinstance(run, dict) else {}, r.pre_cache, r.static_log)
        rec["refusal"]["record"] = _jsonable(FR.record_from_run(dict(rec, rows=rows), pd, r.gw, r.task))


def assumptions_list():
    from world_model.v2.backends import geom_bind as GB
    from world_model.v2.proposer import geo_schema as GSC
    return ["geometry set under noise 'clean' (GeoCfg default) is a NEAR-POINT; a pass there does not test an uncertain world (ASSUMED zero sensing noise)",
            f"BIND_FRAC={GB.BIND_FRAC} ASSUMED", f"FULL_FRAC={GB.FULL_FRAC} ASSUMED", f"MIN_VIS_PX={GB.MIN_VIS_PX} ASSUMED",
            f"MAX_QUERIES_PER_ROUND={GSC.MAX_QUERIES_PER_ROUND} ASSUMED", f"MAX_GEO_ROUNDS={GSC.MAX_GEO_ROUNDS} ASSUMED", f"MAX_PLAN_NOW={MAX_PLAN_NOW} ASSUMED",
            "segmentation = privileged sim segmentation (ASSUMED stand-in for the robot's segmenter)",
            "error tables MEASURED over worlds 0..49 (noise draws of other seeds): in-sample for Run 3",
            "one capture of the four lab cameras per world, reused by every probe (ASSUMED: static scene)",
            "camera aim reads the true counter top (a few mm of framing); no number reaches the model",
            "round / plan requests use the plan system prompt (plan format); geometry requests use geo_system",
            "the round's plan reply is the first plan (no separate plan request)",
            "weld keeps the crate offset rigid (MODEL, G2b)", "set = measured intervals; the world is never shrunk to model sensing"]
