"""stack/proposer/mock.py -- scripted proposer replies for tests and dry runs (NOT a model).  SIMULATION ONLY.   (11-05)

Schema v3 (USER 11-22): every plan reply the MockProposer / MockCallback sends is the v3 form (failure_modes mapped one-to-one from the v2 phenomena, to_v3); fixture_plan / fixture_plan_v2 stay v2
(other callers read their `phenomena` as a plan dict), fixture_plan_v3 is the v3 form.  Probe choices are unchanged.

spec "mock:<kind>":
  fixture        the legacy hand-written plan of the task (carry.PLANS shapes: tray / pot lift 5 cm, 10 cm toward the robot, place; box lift 18 cm, 20 cm, place on the
                 shelf) written as a proposer reply, belief = the task's sanity ranges (wide), recovery = set_down on every motion step, fallback = let_go
  malformed      prose around a broken JSON object
  unknown_skill  the fixture plan with one step "teleport"
  Schema v2 variants (11-09):
  omit_ph1       the fixture plan that does not name PH1 and runs no probe (PH1 sits on its fallback)
  wrong_skill    the fixture plan that claims `weigh` measures PH2 (a skill that does not measure it)
  new_phenomenon the fixture plan plus a phenomenon "NEW" (named, unmeasurable)
  numeric        the fixture plan plus a numeric contents belief and a `covers` range (v1 fields): rejected in v2
  pregrasp       grasp tasks (schema.GRASP_TASKS) only: the fixture plan (which starts with grasp: side same, roll null, pitch 0) with a pre-grasp base_move (arms = pregrasp, route line -0.05
                 then +0.05: no net displacement, so the carry route of the fixture still reaches the goal) in front of it; recovery = hold on the new step
  (box_bookcase is a grasp task, 11-20: its fixture starts with the grasp step, recoveries: hold on the grasp)
  t2_reask       first reply = the omit_ph1 plan (no probe, PH1 on its fallback: the checker refuses it on the whole prior -> Rule 2 T2); the Rule 2 re-ask ("RULE 2 RE-ASK") is
                 answered with the fixture plan (PH1 -> weigh), which the checker then admits or refuses on the weigh's reading
A T4 re-ask ("RULE 2 RE-ASK (T4)", Rule 1 refusal, 11-16) is answered DETERMINISTICALLY from the request text: the previous plan (the "YOUR PREVIOUS PLAN (JSON)" block) with (a) the first
recovery of every refused step (step_index of "RULE 1 REFUSALS") moved to the next skill of hold -> retrace -> set_down -> hold, and (b) when a refused row's knobs name the
placement, the "move" step's dx shifted by +0.01 m.  Not a model: it exercises the loop offline; the same request gives the same reply, a new request (a changed plan) a changed one.
A Rule 2 re-ask ("RULE 2 RE-ASK") is answered with the fixture plan.
  Geometry mode over a measured set (G3, 11-20), spec "mock:geo" or "mock:geo:<variant>" (GEO_VARIANTS), world index from the images' "w<ii>" directory (default 2):
  ok                     geometry reply = the fixture of the world (stack/proposer/fixtures/geo_boxes/w<ii>.json; w02_hand.json for world 2): entity names, kinds, roles, priors that cover the
                         true boxes, one 2D box per photo, a measure_box request per entity; the round prompt (GEO_ROUND_MARK) is answered with the fixture plan placed on the model's own goal
                         support name (read from the prompt; canonical_plan maps it)
  reading_outside_prior  as ok, but the crate sx prior is [0.10, 0.12] m (the true size is above it): the reading lands outside the prior
  contents_outside_B     as ok, but a plain plan request (no RULE 2 RE-ASK, no REJECTED PLAN) is answered with the omit_ph1 plan (PH1 on its fallback: the checker refuses it on the whole prior
                         -> Rule 2 T2); the re-ask and every rejection re-ask get the fixture plan.  (v2 plans carry no contents belief; this is the v2 form of "belief excludes the weighed contents".)
  invalid_always         every reply is {"entities": "none"}: it parses, fails geo_schema.validate_geo_reply and schema.validate
  queries                as ok, but the first round prompt (no MODEL QUERY ANSWERS yet) is answered with two model queries (arm_room, reach_room at the crate prior midpoint); the next with the plan
Fixture file format: {"world": ii, "entities": [{"name", "kind", "roles", "priors" {cx..yaw: [lo, hi]}, "boxes" {room_front: [u0, v0, u1, v1], ...}}]}; "priors" optional (WIDE, ASSUMED, mock),
"kind"/"roles" optional (defaults by name, _DEFAULT_KIND_ROLES); "entities" may also be {name: boxes}.  Mock replies are NOT a model: the boxes are not tied to what a model would see.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from world_model.v2.proposer.house.lang.backend import Backend
from world_model.v2.core import tasks as TK
from world_model.v2.proposer import schema as S

KINDS = ("fixture", "malformed", "unknown_skill", "omit_ph1", "wrong_skill", "new_phenomenon", "numeric", "t2_reask", "pregrasp", "geo")
GEO_VARIANTS = ("ok", "reading_outside_prior", "contents_outside_B", "invalid_always", "queries", "oracle", "search")

# mock:geo:oracle (11-20): the geometry replies of `ok`, but the PLAN is aimed from the TRUE world (the mock only; a result carries "oracle": true so it is never read as a proposer result).
# MEASURED /common/users/ss5772/downloads/bimanual/2026-11-20_grasp_alternatives/02_per_world_json/w<ii>.json (n = 50 worlds, sim, sampled; ASSUMED search grid 5 cm x 5 deg): per world the first
# feasible cell of the base grid (smallest |dx|+|dy|, then |dyaw|), (dx m, dy m, dyaw deg) in the world frame = the pre-grasp base offset (base_dpose).  Worlds not listed compile with the default grasp.
ORACLE_PREMOVE = {}   # override: {world: (dx, dy, dyaw)} merged over the task's YAML table (mock.oracle_premove in envs/<task>/task.yaml; held-out sweeps set it); empty = the YAML table alone
ORACLE_LIFT_EXTRA_M = 0.02    # ASSUMED (mock only): added to the truth planner's default lift dz so the base-move clearance row passes at the worst end of the measured set (world 2: needs > 0.037 m, default 0.030 m)
ORACLE_PRE_ARMS = "tucked"    # only the tucked-arm end-error card is valid now (the pregrasp card is invalid: wheel_liftoff)

# mock:geo:search (USER 11-23 "Search + review the 5 mm"): the oracle's plan family, searched by runs/carry/geom_loop._Run.search_phase on the run's own measured set (no request charged).
# Every grid is ASSUMED (a search grid, not a bound).  A world the search does not admit is "no plan found in this family", not "no plan exists".
SEARCH_PREMOVE = ("table", (0.0, 0.0, 5.0), (0.0, 0.0, -5.0), (0.0, 0.05, 0.0), (0.0, -0.05, 0.0), (0.05, 0.0, 0.0), (-0.05, 0.0, 0.0),
                  (0.0, 0.0, 10.0), (0.0, 0.0, -10.0), (0.0, 0.0, 15.0), (0.0, 0.0, -15.0))   # ASSUMED: pre-grasp base offset (dx m, dy m, dyaw deg); "table" = oracle_premove(task).get(world)
SEARCH_LIFT_EXTRA_M = (0.02, 0.01, 0.0, 0.03)            # ASSUMED: added to the truth planner's default lift dz (0.02 = ORACLE_LIFT_EXTRA_M)
SEARCH_STOP_M = (0.0, -0.01, 0.01, -0.02, 0.02, -0.03, 0.03)   # ASSUMED: change of the carry route's last line (+ = the base stops closer); the arm insert changes by the opposite amount
SEARCH_MAX = 60                                         # ASSUMED: plan checks per world


def search_variants():
    """(lift_extra_m, stop_m) in search order: the oracle's own first, then by distance from it."""
    v = [(lx, st) for lx in SEARCH_LIFT_EXTRA_M for st in SEARCH_STOP_M]
    return sorted(v, key=lambda t: (abs(t[0] - ORACLE_LIFT_EXTRA_M) / 0.01 + abs(t[1]) / 0.01, SEARCH_LIFT_EXTRA_M.index(t[0]), SEARCH_STOP_M.index(t[1])))


def _motion(task):
    """(steps, recoveries) of the fixture plan: the legacy carry.PLANS shapes (ASSUMED, user-confirmed 11-02); table-behind: lift, the known-good route R1, place on counter 2."""
    from world_model.v2.core import tasks as TK
    t = TK.task(task)
    if t.grasp and t.base and t.routes:                              # grasp + base-route task: the default plan of the task (its first route + insert_m; ASSUMED): the MOCK's fixture, never shown to the proposer
        steps = [dict(skill="grasp", args=dict(side="same", roll_deg=None, pitch_deg=0.0), why="close both claws on the crate tabs"),      # 11-20 (B2): the bookcase plan starts with the grasp
                 dict(skill="lift", args=dict(dz=0.03), why="raise the crate off counter 1"),
                 dict(skill="base_move", args=dict(route=[{k: v} for k, v in t.routes[0][1]]), why="route RB: back, turn, drive into the opening"),
                 dict(skill="move", args=dict(dx=-float(t.insert_m), dy=0.0, dz=0.0), why="push the crate the last 5 cm into the compartment (world -x after the turn)"),
                 dict(skill="place", args=dict(support=t.goal_support), why="lower it onto the plinth"),
                 dict(skill="release", args={}, why="let go")]
        rec = {"0": [dict(skill="hold", args={})], "1": [dict(skill="set_down", args={})], "2": [dict(skill="retrace", args={})], "3": [dict(skill="retrace", args={})],
               "4": [dict(skill="hold", args={})]}
        if t.insert_m <= 0:                                  # no arm insert (box_bookcase_v2): the plan has no move step; its recovery is dropped, later ones shift down
            j = next(i for i, st in enumerate(steps) if st["skill"] == "move")
            steps.pop(j)
            rec = {str(int(k) - (1 if int(k) > j else 0)): v for k, v in rec.items() if int(k) != j}
        return steps, rec
    if t.base:                                # route R1 = tasks.py TaskDef.routes, ASSUMED
        steps = [dict(skill="lift", args=dict(dz=0.05), why="raise the object clear of counter 1"),
                 dict(skill="base_move", args=dict(route=[{k: v} for k, v in t.routes[0][1]]), why="route R1: back, turn around, forward to counter 2"),
                 dict(skill="place", args=dict(support=t.goal_support), why="lower it onto counter 2"),
                 dict(skill="release", args={}, why="let go")]
        return steps, {"0": [dict(skill="set_down", args={})], "1": [dict(skill="retrace", args={})], "2": [dict(skill="hold", args={})]}
    if t.kind == "box":
        steps = [dict(skill="lift", args=dict(dz=0.18), why="raise the crate clear of the counter and above the shelf lip"),
                 dict(skill="move", args=dict(dx=-0.20, dy=0.0, dz=0.0), why="carry it over the shelf"),
                 dict(skill="place", args=dict(support=t.goal_support), why="lower it onto the shelf"),
                 dict(skill="release", args={}, why="let go")]
    else:
        steps = [dict(skill="lift", args=dict(dz=0.05), why="raise the object off the counter"),
                 dict(skill="move", args=dict(dx=-0.10, dy=0.0, dz=0.0), why="carry it to the goal"),
                 dict(skill="place", args=dict(support=t.goal_support), why="set it down"),
                 dict(skill="release", args={}, why="let go")]
    return steps, {str(i): [dict(skill="set_down", args={})] for i in range(3)}


def fixture_plan_v2(task, variant="fixture", goal_support=None):
    """schema v2 reply: one phenomenon entry per catalog phenomenon of the object kind (PH1 -> weigh, the others unmeasurable), probes [weigh], the fixture motion."""
    from world_model.v2.proposer.skills import catalog as CAT
    k = CAT.kind_of(task)
    ph = []
    for pid, p in sorted(CAT.PHENOMENA.items()):
        if k not in p.objects:
            continue
        if pid == "PH1" and variant != "omit_ph1":
            ph.append(dict(id=pid, why="the hidden contents add mass the arms must carry", handle=dict(measure="weigh")))
        elif pid == "PH1":
            continue
        else:
            ph.append(dict(id=pid, why=f"{p.name} can change the carry", handle=dict(unmeasurable="no measuring skill lists this phenomenon")))
    probes = [] if variant == "omit_ph1" else [dict(skill="weigh")]
    if variant == "wrong_skill":
        for e in ph:
            if e["id"] == "PH2":
                e["handle"] = dict(measure="weigh")
    if variant == "new_phenomenon":
        ph.append(dict(id="NEW", name="contents shift", why="the contents may move during the carry", handle=dict(unmeasurable="no skill watches the contents move")))
    steps, rec = _motion(task)
    if goal_support:                           # geometry mode: the place step names the support the MODEL called its goal support (canonical_plan maps it back)
        for st in steps:
            if st["skill"] == "place":
                st["args"] = dict(st["args"], support=goal_support)
    if variant == "pregrasp":
        if task not in S.GRASP_TASKS:
            raise ValueError(f"mock variant pregrasp: {task!r} is not a grasp task {S.GRASP_TASKS}")
        pre = [dict(skill="base_move", args=dict(route=[dict(line=-0.05), dict(line=0.05)], arms="pregrasp"), why="drive 5 cm back and forward with the arms at the pre-grasp pose")]
        steps = pre + steps
        rec = {"0": [dict(skill="hold", args={})], **{str(int(k) + 1): v for k, v in rec.items()}}
    d = dict(phenomena=ph, probes=probes, steps=steps, recoveries=rec, fallback=[dict(skill="let_go", args={})])
    if variant == "numeric":
        d["belief"] = {"contents_kg": [0.5, 5.0]}
        d["recoveries"]["0"][0]["covers"] = {"contents_kg": [0.5, 2.0]}
    return d


# --- schema v3 (USER 11-22): the mock replies carry failure_modes, mapped one-to-one from the v2 phenomena of the fixtures (probe choices unchanged).
# kind of the failure a phenomenon causes (ASSUMED mapping, mock only; from the checker rows of skills/catalog.PHENOMENA[ph].rows); an id not listed -> "no_row" with the phenomenon's name
PH_KIND = {"PH1": "arm_torque", "PH2": "object_tilt", "PH3": "object_tilt", "PH4": "open_content", "PH6": "open_content", "PH7": "open_content"}


def to_v3(d):
    """a v2 reply dict -> the v3 reply dict: each phenomenon entry becomes one failure mode (id f1.., steps "all", depends_on [PH id], same why; handle measure -> probe, unmeasurable ->
    accept with the same reason); NEW -> kind no_row with its name.  Every other key is copied as it is (probes, steps, recoveries, fallback, a numeric variant's belief)."""
    from world_model.v2.proposer.skills import catalog as CAT
    out = {k: v for k, v in d.items() if k != "phenomena"}
    fms = []
    for i, ph in enumerate(d["phenomena"]):
        pid, h = ph["id"], ph["handle"]
        e = dict(id=f"f{i + 1}", kind=PH_KIND.get(pid, "no_row"), steps="all", why=ph["why"], depends_on=[pid],
                 handle=dict(probe=h["measure"]) if "measure" in h else dict(accept=h["unmeasurable"]))
        if pid == CAT.NEW:
            e["name"] = ph["name"]
        elif e["kind"] == "no_row":
            e["name"] = CAT.PHENOMENA[pid].name
        fms.append(e)
    return dict(failure_modes=fms, **out)


def fixture_plan_v3(task, variant="fixture", goal_support=None):
    """schema v3 reply: to_v3(fixture_plan_v2(...))."""
    return to_v3(fixture_plan_v2(task, variant, goal_support))


def _v3(d):
    """what the mock sends: a v2 dict is converted to v3, anything else (a v3 plan from a T4 re-ask, a geometry reply) is kept."""
    return to_v3(d) if isinstance(d, dict) and "phenomena" in d else d


def _dump(d):
    return json.dumps(_v3(d))


T4_MARK = "RULE 2 RE-ASK (T4)"
RECOVERY_CYCLE = ("hold", "retrace", "set_down")
T4_DX_SHIFT_M = 0.01                      # ASSUMED (mock only): placement shift per T4 re-ask


def t4_reply(task, text):
    """the deterministic T4 reply (see the module doc): the previous plan with the refused steps' first recovery rotated and, for placement knobs, the move dx shifted."""
    m = re.search(r"YOUR PREVIOUS PLAN \(JSON\):\n(\{.*?\})\n\n", text, re.S)
    d = json.loads(m.group(1)) if m else fixture_plan_v2(task)
    rr = re.search(r"RULE 1 REFUSALS[^\n]*\n(\[.*?\])\n", text, re.S)
    refs = json.loads(rr.group(1)) if rr else []
    for ix in sorted({r["step_index"] for r in refs if r.get("step_index") is not None}):
        lst = d.get("recoveries", {}).get(str(ix))
        if lst:
            cur = lst[0]["skill"]
            nxt = RECOVERY_CYCLE[(RECOVERY_CYCLE.index(cur) + 1) % len(RECOVERY_CYCLE)] if cur in RECOVERY_CYCLE else RECOVERY_CYCLE[0]
            lst[0] = dict(skill=nxt, args={})
    if any(any("placement" in k for k in r.get("knobs", [])) for r in refs):
        for st in d.get("steps", []):
            if st.get("skill") == "move" and "dx" in st.get("args", {}):
                st["args"]["dx"] = round(float(st["args"]["dx"]) + T4_DX_SHIFT_M, 4)
    return d


def fixture_plan(task):
    """the fixture plan as the reply dict (schema v2).  Same motion shapes as carry.PLANS (ASSUMED, user-confirmed 11-02)."""
    return fixture_plan_v2(task)


# --- geometry mode (BIMANUAL_GEOM_PROBE=1, 11-19): deterministic reply to the geometry first prompt: wide priors (ASSUMED, mock) + a measure_box request per entity.
GEO_MARK = "GEOMETRY SCHEMA:"
GEO_ROUND = "GEOMETRY ROUND:"             # = prompt.GEO_ROUND_MARK (mock.py does not import prompt.py: kept equal by test_geo_prompts)
GEO_REJECT = "GEOMETRY REPLY REJECTED"    # = prompt.GEO_REJECT_MARK


def geo_reply(task):
    """the mock's geometry reply: crate / counter / bookcase boards with WIDE priors, no 2D boxes, one measure_box request each.  Not a model."""
    wide = {"cx": [-3.0, 3.0], "cy": [-3.0, 3.0], "cz": [0.0, 2.0], "sx": [0.05, 2.0], "sy": [0.05, 2.0], "sz": [0.01, 2.0], "yaw": [-1.6, 1.6]}
    why = {k: "mock: wide guess" for k in wide}
    ents = [("crate", "object", ["carried"]), ("counter", "support", []), ("bookcase_lower_floor", "support", ["goal_support"]),
            ("bookcase_mid_board", "obstacle", []), ("bookcase_top_board", "obstacle", [])]
    return dict(entities=[dict(name=n, kind=k, roles=r, priors=dict(wide), why=dict(why), boxes={}) for n, k, r in ents],
                probes=[dict(probe="measure_box", entity=n) for n, _, _ in ents], why="mock geometry reply")


# --- geometry mode over a measured set (G3, 11-20): fixtures + variants (see the module doc)
FIXTURE_DIR = None   # override: one folder for every task (held-out sweeps / tests set it); None = the task's YAML mock.fixture_dir, else proposer/fixtures/geo_boxes_<task>
_WIDE = {"cx": [-3.0, 3.0], "cy": [-3.0, 3.0], "cz": [0.0, 2.0], "sx": [0.05, 2.0], "sy": [0.05, 2.0], "sz": [0.01, 2.0], "yaw": [-1.6, 1.6]}      # ASSUMED (mock): a prior that covers any scene
_DEFAULT_KIND_ROLES = {"crate": ("object", ["carried"]), "counter": ("support", []), "bookcase_l1_floor": ("support", ["goal_support"]),
                       "lower_compartment_floor": ("support", ["goal_support"])}            # name -> (kind, roles); every other name: ("obstacle", [])
HAND_WORLD = 2


def _norm_fixture(d):
    ents = d.get("entities", d.get("boxes"))
    if isinstance(ents, dict):
        ents = [dict(name=k, boxes=v) for k, v in ents.items()]
    out = []
    for e in ents or []:
        kind, roles = _DEFAULT_KIND_ROLES.get(e["name"], ("obstacle", []))
        out.append(dict(name=e["name"], kind=e.get("kind", kind), roles=list(e.get("roles", roles)), priors={k: list(v) for k, v in (e.get("priors") or _WIDE).items()},
                        boxes={c: [int(x) for x in b] for c, b in (e.get("boxes") or {}).items()}))
    if not out:
        raise ValueError("geometry fixture has no entities")
    return out




TASK_FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures"   # default folder of a task: proposer/fixtures/geo_boxes_<task>/ (a task whose YAML mock.fixture_dir is set uses that path under world_model/v2)


def fixture_dir(task):
    """the fixture folder of `task`: FIXTURE_DIR when set, else the task's YAML mock.fixture_dir (under world_model/v2), else TASK_FIXTURE_ROOT/geo_boxes_<task>/."""
    if FIXTURE_DIR is not None:
        return Path(FIXTURE_DIR)
    from world_model.v2.core import tasks as TK
    rel = TK.task(task).mock_fixture_dir()
    return Path(__file__).resolve().parents[1] / rel if rel else TASK_FIXTURE_ROOT / f"geo_boxes_{task}"


def oracle_premove(task):
    """-> {world: (dx, dy, dyaw)} pre-grasp offsets of `task`'s oracle: the task's YAML table (mock.oracle_premove; {} when none) with the ORACLE_PREMOVE override merged over it."""
    from world_model.v2.core import tasks as TK
    return {**TK.task(task).oracle_premove(), **ORACLE_PREMOVE}


def load_geo_fixture(task, world_i, hand_first=False):
    """the entity list of world `world_i`: fixtures/geo_boxes/w<ii>.json when present, else (world 2 only) the hand fixture w02_hand.json; hand_first=True (G3 tests) tries the hand fixture first for world 2
    (its priors are the TRUE box +-0.12 m: a test fixture only, it must not serve the truth-leak checks).  FileNotFoundError otherwise (the mock never invents boxes)."""
    fdir = fixture_dir(task)
    own = fdir / f"w{int(world_i):02d}.json"
    hand = fdir / "w02_hand.json"
    order = (hand, own) if (hand_first and int(world_i) == HAND_WORLD) else (own,) + ((hand,) if int(world_i) == HAND_WORLD else ())
    for f in order:
        if f.exists():
            return _norm_fixture(json.loads(f.read_text()))
    raise FileNotFoundError(f"no geometry fixture for task {task} world {world_i}: {fdir}/w{int(world_i):02d}.json")


def _world_of(images):
    """the world index of a photo path: the LAST path component w<N> (the run's photos/w<NN>/ folder), so a parent folder such as /data/w2_test/ is never taken.  None = no image names one."""
    for p in images or []:
        hits = [int(mm.group(1)) for mm in re.finditer(r"(?:^|/)w(\d+)(?=/|_|\.|$)", str(p))]
        if hits:
            return hits[-1]
    return None


def set_current_world(world_i):
    """the world the run is on now (geom_loop.run_world_geo calls it at the start of every world): a later request through a NEW mock object (a re-ask) uses this world, never the
    previous world of the same worker process.  None = no world."""
    _ORACLE_STATE["world"] = None if world_i is None else int(world_i)


def geo_reply_fixture(ents, variant="ok"):
    """the geometry reply of a fixture entity list (+ variant reading_outside_prior)."""
    es = []
    for e in ents:
        pri = {k: list(v) for k, v in e["priors"].items()}
        if variant == "reading_outside_prior" and e["name"] == "crate":
            pri["sx"] = [0.10, 0.12]                       # ASSUMED (mock): below the true crate size (world 2: 0.204 m)
        es.append(dict(name=e["name"], kind=e["kind"], roles=list(e["roles"]), priors=pri, why={k: "mock: fixture guess" for k in pri}, boxes=dict(e["boxes"])))
    return dict(entities=es, probes=[dict(probe="measure_box", entity=e["name"]) for e in ents], why="mock geometry reply (fixture)")


_ORACLE_MEMO = {}
_ORACLE_STATE = {"world": None}


def task_lift_extra(task):
    """extra lift of the task's oracle plan: TaskDef.lift_extra_m, else the mock default ORACLE_LIFT_EXTRA_M."""
    from world_model.v2.core import tasks as TK
    v = TK.task(task).lift_extra_m
    return ORACLE_LIFT_EXTRA_M if v is None else float(v)


def _oracle_clearance():
    """the base clearance the oracle's route checks use (backend CLEARANCE_MIN or the diagnostic REVIEW override): part of the memo key."""
    import importlib
    from world_model.v2.backends import base_route as BR
    return BR._base_clr(importlib.import_module("world_model.v2.backends.base_sweep"))


def oracle_plan(task, world_i, goal_support=None, premove="table", lift_extra=None, stop_m=0.0):
    """memoised per (task, world, goal support, knobs): the truth planning costs seconds.  The defaults = the mock:geo:oracle plan."""
    lift_extra = task_lift_extra(task) if lift_extra is None else lift_extra
    k = (task, int(world_i), goal_support, None if premove is None else (premove if isinstance(premove, str) else tuple(premove)), float(lift_extra), float(stop_m), _oracle_clearance())
    if k not in _ORACLE_MEMO:
        _ORACLE_MEMO[k] = json.dumps(_oracle_plan(task, world_i, goal_support, premove=premove, lift_extra=lift_extra, stop_m=stop_m))
    return json.loads(_ORACLE_MEMO[k])


def _oracle_plan(task, world_i, goal_support=None, premove="table", lift_extra=None, stop_m=0.0):
    """the fixture plan of `task` re-aimed from the TRUE world `world_i` (mock only): an optional tucked-arm pre-grasp base_move (ORACLE_PREMOVE), the lift ORACLE_LIFT_M, and the carry's
    move step set so that the object reference ends exactly at the true goal after the carry route.  Truth backend only (adapters.base_sweep via a lazy import, as the stack core must not
    import physics).  Knobs (mock:geo:search): premove "table" = oracle_premove(task).get(world), None or (dx, dy, dyaw) = that offset; lift_extra = added to the default lift dz;
    stop_m = added to the carry route's last line (the base stops stop_m further along it) and taken off the arm insert along the same heading, so the object's goal is unchanged.
    -> the reply dict (oracle=True in its meta key is added by the caller)."""
    import dataclasses
    import importlib
    import math
    import numpy as np
    from world_model.v2.backends import base_route as BR
    lift_extra = task_lift_extra(task) if lift_extra is None else lift_extra
    be = importlib.import_module("world_model.v2.backends.base_sweep")
    smoke = importlib.import_module("world_model.v2.envs.table_behind.worlds")
    w0 = smoke.behind_world(task, int(world_i))[1]
    off = oracle_premove(task).get(int(world_i)) if premove == "table" else (None if premove is None or not any(abs(float(v)) > 1e-12 for v in premove) else tuple(premove))
    wp = dataclasses.replace(w0, base_dpose=tuple(float(v) for v in off)) if off else w0
    d = fixture_plan_v2(task, "fixture", goal_support)
    steps = d["steps"]
    if not any(st["skill"] == "base_move" for st in steps):                       # a fixed-base task: nothing to re-aim (no base route); the oracle's plan is the fixture plan
        return d
    carry = next(st for st in steps if st["skill"] == "base_move")
    from world_model.v2.planners import closed_chain as CCP
    p0 = be.start_pose(wp)
    with BR.use_backend(be):                                                       # the loop runs under the SET backend: the oracle plans on the truth backend
        try:                                                                           # the TRUTH planner's default plan of this world at the oracle's lift (lift dz, base route, insert delta), its route
            dwp = CCP.default_waypoint(task, wp, lift_extra_m=float(lift_extra))      # chosen by the WHOLE-route check (the planner's one route rule): the oracle copies its aim
        except CCP.PlanRefused as e:
            if (getattr(e, "info", None) or {}).get("reason") in ("base_route_form", "grasp_unreachable"):   # no route passes the whole-route check, or no hold pose: the oracle has no plan (fail closed)
                raise
            _form, dwp = CCP.default_waypoint_form(task, wp, lift_extra_m=float(lift_extra))   # another row refused (e.g. the joint limit): the first form in range; the planner refuses it with its reason
    route = BR.normalize_route(dwp.base[0][1])
    carry["args"] = dict(route=[dict({k: round(float(v), 4)}) for k, v in route])
    route = BR.normalize_route(carry["args"]["route"])
    head = None
    if stop_m:
        k = max(j for j, (kind, v) in enumerate(route) if kind == "line" and v > 0)              # the drive onto the goal support
        head = BR.route_end(p0, route[:k])[2] if k else p0[2]
        route = list(route[:k]) + [("line", route[k][1] + float(stop_m))] + list(route[k + 1:])
        carry["args"] = dict(route=[dict({kk: round(float(v), 4)}) for kk, v in route])
        route = BR.normalize_route(carry["args"]["route"])
    pe = BR.route_end(p0, route)
    ins_names = [n for n in dwp.names if "insert" in n]                                # a task with insert_m = 0 has no insert step: the arm moves by zero
    ins = np.asarray(dwp.deltas[dwp.names.index(ins_names[0])], float) if ins_names else np.zeros(3)
    dw = BR.rot(pe[2] - p0[2]) @ ins[:2]                                           # compile: arm delta d = rot(dyaw)^T dw (move args are world-frame)
    if head is not None:
        dw = dw - float(stop_m) * np.array([math.cos(head), math.sin(head)])     # the base came stop_m closer along its heading: the arm inserts that much less
    for st in steps:
        if st["skill"] == "move":                                                      # (absent from a plan without insert)
            st["args"] = dict(dx=round(float(dw[0]), 4), dy=round(float(dw[1]), 4), dz=0.0)
        if st["skill"] == "lift":
            st["args"] = dict(dz=round(float(dwp.deltas[0][2]), 4))                 # lift_extra is already in dwp's lift
    if off:
        c0 = be.start_pose(w0)
        dx, dy, dyaw = (float(v) for v in off)
        rt = []
        if abs(dx) + abs(dy) > 1e-9:
            phi = math.degrees(math.atan2(dy, dx)) - math.degrees(c0[2])           # heading change from the start yaw to the drive direction
            phi = (phi + 180.0) % 360.0 - 180.0
            rt = [dict(turn=round(phi, 4)), dict(line=round(math.hypot(dx, dy), 4))]
            back = (dyaw - phi + 180.0) % 360.0 - 180.0
        else:
            back = dyaw
        if abs(back) > 1e-9:
            rt.append(dict(turn=round(back, 4)))
        steps.insert(0, dict(skill="base_move", args=dict(route=rt, arms=ORACLE_PRE_ARMS), why="mock oracle: pre-grasp base offset from the true world's grasp table"))
        d["recoveries"] = {"0": [dict(skill="hold", args={})], **{str(int(k) + 1): v for k, v in d["recoveries"].items()}}
    return d


def _goal_name(text):
    mm = re.search(r'(?:"goal_support": "|GOAL SUPPORT NAME: )([^"\n)]+)', text)
    return mm.group(1) if mm else None


class MockProposer(Backend):
    name = "mock-proposer"

    def __init__(self, kind="fixture"):
        base, _, variant = kind.partition(":")
        if base not in KINDS or (variant and base != "geo") or (base == "geo" and (variant or "ok") not in GEO_VARIANTS):
            raise ValueError(f"unknown mock kind {kind!r}; have {KINDS}, geo variants {GEO_VARIANTS}")
        self.kind, self.variant, self.model = base, (variant or "ok") if base == "geo" else None, f"mock-{kind.replace(':', '-')}"
        self.calls = 0
        self._wi = None
        self._fix = None                                   # geo: the fixture entity list of the world seen in the first geometry request

    def _ask_geo(self, text, images, task):
        v = self.variant
        if v == "invalid_always":
            return json.dumps({"entities": "none"})
        if GEO_MARK in text or GEO_REJECT in text:
            wi = _world_of(images)
            if wi is None and images:                               # photos that name no world: fail loud, never the hand world's fixture
                raise ValueError(f"mock geometry request: no w<N> folder in the photo paths {list(images)[:2]}")
            self._fix = load_geo_fixture(task, HAND_WORLD if wi is None else wi)
            self._wi = HAND_WORLD if wi is None else wi
            _ORACLE_STATE["world"] = self._wi                   # later requests may come through a NEW backend object (re-asks): the world of the last geometry request of this process
            return json.dumps(geo_reply_fixture(self._fix, v))
        goal = _goal_name(text) or TK.task(task).goal_support
        if v in ("oracle", "search") and (self._wi if self._wi is not None else _ORACLE_STATE["world"]) is not None:
            return _dump(oracle_plan(task, self._wi if self._wi is not None else _ORACLE_STATE["world"], goal))
        if GEO_ROUND in text:
            if v == "queries" and "MODEL QUERY ANSWERS" not in text:
                fix = self._fix or load_geo_fixture(task, HAND_WORLD)
                cr = next(e for e in fix if e["name"] == "crate")
                pose = [round(0.5 * sum(cr["priors"][k]), 4) for k in ("cx", "cy")] + [0.0]
                return json.dumps(dict(probes=[], queries=[dict(skill="arm_room", args=dict(object_pose=pose)), dict(skill="reach_room", args=dict(object_pose=pose))], why="mock: two model queries"))
            return _dump(fixture_plan_v2(task, "omit_ph1" if v == "contents_outside_B" else "fixture", goal))
        if T4_MARK in text:
            return _dump(t4_reply(task, text))
        if "NEW MEASUREMENT" in text or "RULE 2 RE-ASK" in text or "REJECTED PLAN" in text:
            return _dump(fixture_plan_v2(task, "fixture", goal))
        return _dump(fixture_plan_v2(task, "omit_ph1" if v == "contents_outside_B" else "fixture", goal))

    def ask(self, text, images=(), system=None, max_new_tokens=512, temperature=0.0, n=1):
        self.calls += 1
        m = re.search(r"TASK_ID: (\w+)", text)
        task = m.group(1)
        if self.kind == "geo":
            return dict(texts=[self._ask_geo(text, images, task)] * n, seconds=0.0, wall_s=0.0, cached=False, backend=self.name, **(dict(oracle=True) if self.variant in ("oracle", "search") else {}))
        if GEO_MARK in text:
            reply = json.dumps(geo_reply(task))
        elif T4_MARK in text:
            reply = _dump(t4_reply(task, text))
        elif "NEW MEASUREMENT" in text or "RULE 2 RE-ASK" in text:
            reply = _dump(fixture_plan(task))
        elif self.kind == "t2_reask":
            reply = _dump(fixture_plan_v2(task, "omit_ph1"))
        elif self.kind == "malformed":
            reply = "Sure, here is my plan: {\"belief\": {\"contents_kg\": [0, 5]}, \"steps\": [ lift the thing"
        elif self.kind == "pregrasp":
            reply = _dump(fixture_plan_v2(task, "pregrasp"))
        elif self.kind in ("omit_ph1", "wrong_skill", "new_phenomenon", "numeric"):
            reply = _dump(fixture_plan_v2(task, self.kind))
        elif self.kind == "unknown_skill":
            d = fixture_plan(task)
            d["steps"][1] = dict(skill="teleport", args=dict(x=0.0), why="faster")
            reply = _dump(d)
        else:
            reply = _dump(fixture_plan(task))
        return dict(texts=[reply] * n, seconds=0.0, wall_s=0.0, cached=False, backend=self.name)


# --- run-time call-back mock (D3, 11-20): a fixed valid plan; the reported latency is a test parameter (no sleep).  Not a model.
class MockCallback(Backend):
    """spec "mock:callback" or "mock:callback:<latency_s>".  Reply = the fixture plan of the task; wall_s = latency_s (CachedVLM stores it, a replay returns it)."""
    name = "mock-callback"

    def __init__(self, latency_s=0.0):
        self.model, self.latency_s = "mock-callback", float(latency_s)
        self.calls = 0

    def ask(self, text, images=(), system=None, max_new_tokens=512, temperature=0.0, n=1):
        self.calls += 1
        task = re.search(r"TASK_ID: (\w+)", text).group(1)
        reply = _dump(fixture_plan(task))
        return dict(texts=[reply] * n, seconds=self.latency_s, wall_s=self.latency_s, cached=False, backend=self.name)


# --- Rule 4 target proposals (the trap of adapters/rule4_contents.run_trap and nero/contents/runtime_rules)
# the proposer's recovery skill (schema.RECOVERY_SKILLS) -> the Rule 4 target kind it is read as (rule4_contents.make_target)
SKILL_TARGET = {"set_down": "set_down_start", "retrace": "hold_lower", "hold": "hold_here", "let_go": "let_go"}


class MockTargetProposer:
    """scripted target proposals (NOT a model).  The recovery skills come from the mock proposer's fixture reply (fixture_plan: its
    `recoveries` = set_down on every motion step); skill -> target kind is SKILL_TARGET; the state (rule4_contents.CarryState) builds the target.
    allow_set_down=True : round 0 = [hold, retrace] (in-air), round 1 = the fixture's skill (set_down), later rounds nothing new
    allow_set_down=False: round 0 = [hold, retrace], round 1 = [let_go], then only repeats -> the loop must fail  (every proposed target is non-set-down)"""

    def __init__(self, task, allow_set_down=True):
        self.task, self.allow = task, bool(allow_set_down)
        fx = fixture_plan(task)
        self.fixture_skills = sorted({r["skill"] for v in fx["recoveries"].values() for r in v})
        self.calls = []

    def __call__(self, state, theta_t, failing_rows):
        rnd = len(self.calls)
        self.calls.append([r.name if hasattr(r, "name") else str(r) for r in failing_rows][:6])
        if rnd == 0:
            skills = ["hold", "retrace"]
        elif rnd == 1:
            skills = [s for s in self.fixture_skills if s == "set_down"] if self.allow else ["let_go"]
        else:
            skills = ["hold"] if not self.allow else []
        return [state.target(SKILL_TARGET[s]) for s in skills]
