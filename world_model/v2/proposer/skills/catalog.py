"""proposer/skills/catalog.py -- the phenomenon catalog, the measuring-skill entries, the fallback table and the LLM-facing cards.  SIMULATION ONLY.   (11-09)

Pure data + a few pure functions; imports only stack.types / stack.tasks / the two unified check modules for their constants (no nero, no adapters).
Build spec: docs/status/probe_selection_build_spec_2026-11-09.md (steps 1-2, 4).  The 11-08 ruling: the LLM names phenomena, skills supply every number.

  PHENOMENA   PH1..PH8 (design page ids).  PH4 slosh, PH5 hidden loose item, PH6 visible loose item are OUT OF SCOPE (ruling 11-09 Q1 = option c): no built skill measures them,
              no row covers them; they are kept OUT of PHI(task) (TaskDef.phenomena) and stated as a limit in every result (OUT_OF_SCOPE).
  SKILLS      SkillEntry per measuring skill.  Only status "built" (today: `weigh`, PH1) gets a card and can be selected.  Design entries are listed for the record.
  FALLBACK    what the checker assumes for a phenomenon no skill measured.  Every entry is already in code (no new assumption); status "approved" | "out_of_scope".
  cards(task) what the prompt shows: phenomenon cards (the object's kind) + the built measuring-skill cards (never a contents range).
  SkillCard / CARDS / skill_cards(task, kinds) (11-20, USER: first principles): mechanism, inputs, changes, limits (tagged, sourced), cannot, for every step, recovery,
              measuring probe, geometry probe and model query; numbers are read from proposer/robot_facts.py (see the section 'skill cards' at the end).

Every number is a `stack.types.Bound` with its tag (MEASURED / MODEL / ASSUMED) and src (AGENTS.md bounds rule).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from world_model.v2.core import tasks as TK
from world_model.v2.checks import payload as PAY
from world_model.v2.checks import probe_rung as PRG
from world_model.v2.core.types import Bound

INF = math.inf
NEW = "NEW"                       # the id an LLM gives to a phenomenon outside the catalog
OUT_OF_SCOPE = ("PH4", "PH5", "PH6")
OUT_OF_SCOPE_NOTE = ("OUT OF SCOPE (ruling 11-09 Q1, option c): PH4 liquid slosh, PH5 hidden loose item and PH6 visible loose item are not measured by any built skill and not "
                     "covered by any checker row; they are not in PHI(task), so a result says nothing about them.")


# ----------------------------------------------------------------------------------------------------------------------- phenomena
@dataclass(frozen=True)
class Phenomenon:
    id: str
    name: str
    sentence: str                  # shown to the LLM (a physical effect, no number)
    theta_fields: tuple            # names of the hidden-parameter fields it lives in (generic names; adapters map them to a universe's own theta)
    rows: tuple                    # checker rows (registry CHECKERS names) that bind on it
    objects: tuple                 # task kinds it can occur in ("box" | "tray" | "pot")
    in_scope: bool = True


PHENOMENA = {p.id: p for p in (
    Phenomenon("PH1", "total hidden mass", "The hidden contents add mass: the arms carry more than the empty object weighs.",
               ("contents_mass_kg",), ("payload", "payload_rest", "support", "probe_rung"), ("box", "tray", "pot")),
    Phenomenon("PH2", "horizontal centre of mass", "The contents sit off-centre, so the load is uneven between the two arms and puts a torque on the object about its grasp axis.",
               ("contents_com_xy",), ("payload", "support", "tilt"), ("box", "tray", "pot")),
    Phenomenon("PH3", "centre-of-mass height", "How high the contents sit changes how strongly accelerations and tilts load the grasp and can overturn the object.",
               ("contents_com_z",), ("tilt", "dynamic"), ("box", "tray", "pot")),
    Phenomenon("PH4", "liquid slosh", "Liquid in the mugs moves when the tray accelerates or tilts; the surface rises on one side.",
               ("liquid_slosh",), ("open_content",), ("tray",), in_scope=False),
    Phenomenon("PH5", "hidden loose item", "A loose, unseen item inside the object can slide or roll when the object moves.",
               ("loose_item_hidden",), (), ("box", "pot"), in_scope=False),
    Phenomenon("PH6", "visible loose item", "A loose, visible item (a mug, a capsule) rests on the object by friction only and can slide off.",
               ("loose_item_visible",), ("open_content",), ("tray",), in_scope=False),
    Phenomenon("PH7", "per-mug fill", "Each mug has its own unknown fill, so the mugs differ in weight and in how much can spill.",
               ("fill_each_kg",), ("open_content", "tilt"), ("tray",)),
    Phenomenon("PH8", "loose lid", "The lid rests on the pot by friction only and can slide off when the pot is accelerated or tilted.",
               ("lid_mu_scale",), ("dynamic",), ("pot",)),
)}


# ----------------------------------------------------------------------------------------------------------------------- skills
@dataclass(frozen=True)
class SkillEntry:
    id: str
    status: str                    # "built" | "design"
    measures: tuple                # phenomenon ids
    theta_fields: tuple            # the fields a reading intersects (and only these)
    output: str                    # "interval" | "lower_bound" | "presence" | "monitor_event"  (a skill may return the first two; the weigh does)
    range: Bound | None            # what the skill can read (robot fact)
    noise: dict                    # {"read": Bound, "residual": Bound, "propagation": str}
    guarantee: str
    preconditions: tuple           # skill ids that must run earlier, or state facts ("fact:...")
    own_limits: tuple              # ((row name, Bound), ...) checked by the checker on the current Theta_t BEFORE the skill runs
    needs_checker: bool
    one_sided: bool
    tracker: str
    cost: str
    calib: str
    code: str                      # "module:attr", resolved through stack.registry (MEASURE)
    card: dict = field(default_factory=dict)   # what the LLM sees (no contents prior, no hidden truth)


_CALIB = "world_model/v2/nero/results/probe_calib_poslift_2026-11-09/CALIB.json"      # the poslift method's file: WEIGH.noise below documents it; the cards show weigh_residuals(task) (the file the probe reads)
_WEIGH_TRACKER = "carry.LeverCtl (FL-MPC, pre-11-07): the poslift calibration was run under it (design D8); the numbers are conditional on it"

_EPS_LO = Bound(0.0, 0.0766, "MEASURED", f"{_CALIB} eps.EPS_LO: max over n = 20 worlds per task, noise-free reads; lower-bound residual after lift-off", "kg")
_EPS_FREE = Bound(0.0, 0.0316, "MEASURED", f"{_CALIB} eps.EPS_FREE: max over n = 20 worlds per task, noise-free reads; residual of a free interval", "kg")

WEIGH = SkillEntry(
    id="weigh", status="built", measures=("PH1",), theta_fields=("contents_mass_kg",), output="interval",
    range=Bound(0.0, 6.0, "MODEL", "2 x per-arm payload 3.0 kg (robots/nero_arm/config.py MANUAL['payload_kg'], datasheet); the per-rung admission row (checks/probe_rung) decides what a rung may push", "kg"),
    noise=dict(
        read=Bound(0.0, 0.05, "ASSUMED", "backends/carry/probe.py TAU_NOISE: uniform +-0.05 Nm per joint and sample (the NERO torque read itself is an open hardware fact)", "Nm"),
        residual=_EPS_LO, residual_free=_EPS_FREE,
        propagation="worst case of the per-sample torque noise through the arm Jacobian into the mass bound (MODEL, probe.py); added to the measured residuals"),
    guarantee="sampled: the interval is sound for the calibration worlds (n = 20 per task, uniform on the full prior); the model of the read is MODEL, the read noise ASSUMED",
    preconditions=("fact:object_grasped_on_start_support",),
    own_limits=(("rung_utilisation", Bound(-INF, PAY.U_ADMIT, "MODEL", "checks/payload.py U_ADMIT: the rated joint-torque / payload limits themselves, at the rest pose with the pushed mass", "ratio")),
                ("rung_overshoot_kg", Bound(-INF, PRG.O_MAX, "ASSUMED", "checks/probe_rung.py O_MAX: largest push above the current lower bound", "kg"))),
    needs_checker=True, one_sided=False, tracker=_WEIGH_TRACKER,
    cost="a few seconds of simulated time at the start pose, before any motion toward the goal",
    calib=_CALIB, code="world_model.v2.backends.skills_contents:Weigh",
    card=dict(id="weigh"))              # the LLM-facing five-field card is CARDS["weigh"] (skill_cards); this field only names it

DESIGN = (
    SkillEntry(id="hold_moment", status="design", measures=("PH2",), theta_fields=("contents_com_xy",), output="interval", range=None,
               noise=dict(read=None, residual=None, propagation="not built"), guarantee="missing", preconditions=("weigh",), own_limits=(),
               needs_checker=True, one_sided=False, tracker="", cost="not built", calib="", code=""),
    SkillEntry(id="shake_listen", status="design", measures=("PH5",), theta_fields=("loose_item_hidden",), output="presence", range=None,
               noise=dict(read=None, residual=None, propagation="not built"), guarantee="missing", preconditions=(), own_limits=(),
               needs_checker=True, one_sided=True, tracker="", cost="not built", calib="", code=""),
    SkillEntry(id="watch_item", status="design", measures=("PH6", "PH8"), theta_fields=("loose_item_visible", "lid_mu_scale"), output="monitor_event", range=None,
               noise=dict(read=None, residual=None, propagation="not built"), guarantee="missing", preconditions=(), own_limits=(),
               needs_checker=False, one_sided=False, tracker="", cost="not built (runtime monitor)", calib="", code=""),
)
SKILLS = {s.id: s for s in (WEIGH,) + DESIGN}


def built():
    """the skills an LLM may select."""
    return {k: s for k, s in SKILLS.items() if s.status == "built"}


def skill_for(phenomenon_id):
    """ids of the BUILT skills that measure `phenomenon_id`."""
    return [k for k, s in built().items() if phenomenon_id in s.measures]


# ----------------------------------------------------------------------------------------------------------------------- fallbacks
@dataclass(frozen=True)
class Fallback:
    kind: str                      # "prior_box" | "interior" | "fill_max" | "lid_row" | "none"
    what: str                      # the set or row the checker uses
    tag: str                       # MEASURED | MODEL | ASSUMED
    src: str
    status: str                    # "approved" (already in code) | "out_of_scope" (ruling 11-09 Q1 c)


_INT = Fallback("interior", "the contents prism P: the container interior (the COM may be anywhere inside)", "MODEL", "backends/carry/probe.py interval_spec (container interior)", "approved")
_PRIOR = Fallback("prior_box", "the task's contents prior box, tasks.prior_box(task)", "ASSUMED", "core/tasks.py TaskDef.prior (one copy; user-approved 11-02)", "approved")
_OOS = Fallback("none", "no assumption and no row: out of scope (stated as a limit in the result)", "ASSUMED", "ruling 11-09 Q1 option c", "out_of_scope")


def _fb_table():
    t = {}
    for kind in ("box", "tray", "pot"):
        t[(kind, "PH1")] = _PRIOR
        t[(kind, "PH2")] = _INT
        t[(kind, "PH3")] = _INT
    t[("tray", "PH7")] = Fallback("fill_max", "each mug anywhere in [0, fill_max]; the total capped at min(fill_max, total fill hi)", "MODEL", "backends/carry/probe.py interval_spec; objects.CUP fill_max_kg", "approved")
    t[("pot", "PH8")] = Fallback("lid_row", "the lid-slide row with mu_lid = 0.5 x the dry value", "ASSUMED", "existing lid-slide row (mu_lid 0.5 ASSUMED)", "approved")
    for kind, ids in (("box", ("PH5",)), ("tray", ("PH4", "PH6")), ("pot", ("PH5",))):
        for i in ids:
            t[(kind, i)] = _OOS
    return t


FALLBACK = _fb_table()


def fallback(task, phenomenon_id):
    """Fallback for (task, phenomenon); the key is the task's KIND (behind tasks use their base object's kind).  None = none defined."""
    return FALLBACK.get((TK.task(task).kind, phenomenon_id))


# ----------------------------------------------------------------------------------------------------------------------- per task
def phi(task):
    """PHI(task): the checker's own coverage list (TaskDef.phenomena)."""
    return tuple(TK.task(task).phenomena)


def kind_of(task):
    return TK.task(task).kind


def order_errors(probes, selected=None):
    """probe order vs the skills' preconditions: a skill id in `preconditions` must appear EARLIER in `probes`.  -> list of reasons (never reorders or repairs).
    Unknown or design skills are the caller's error (schema); state facts ("fact:...") are checked by the executor, not here."""
    errs, seen = [], []
    for i, sid in enumerate(probes):
        s = SKILLS.get(sid)
        if s is not None:
            for pre in s.preconditions:
                if pre.startswith("fact:"):
                    continue
                if pre not in seen:
                    errs.append(f"probes[{i}]: skill {sid!r} needs {pre!r} to run before it" + ("" if pre in probes else f" ({pre!r} is not in probes)"))
        seen.append(sid)
    return errs


# ----------------------------------------------------------------------------------------------------------------------- cards (LLM-facing)
def phenomenon_card(p):
    return dict(id=p.id, name=p.name, what=p.sentence)


def cards(task):
    """what the prompt shows for `task`: one card per phenomenon that can occur in the task's object kind (in-scope or not: the model may name any), one per BUILT measuring skill
    (skill_cards kind "probe", the five-field format).  Deterministic (sorted by id).  Holds no contents prior, no sanity range, no hidden truth."""
    k = kind_of(task)
    return dict(phenomena=[phenomenon_card(p) for _, p in sorted(PHENOMENA.items()) if k in p.objects],
                skills=skill_cards(task, ("probe",)))


# ----------------------------------------------------------------------------------------------------------------------- coverage (checks/coverage.py is pure: it gets the catalog's data here)
def coverage(task, run=None, theta0=None, phi_override=None, fallbacks=None, mode="enforce", named=None, new_names=None):
    """checks.coverage.check on PHI(task) (override: tests) with this catalog's fallbacks (override {phi: Fallback}) and built skills."""
    from world_model.v2.checks import coverage as COV
    fb = (lambda p: fallbacks.get(p)) if fallbacks is not None else (lambda p: fallback(task, p))
    return COV.check(task, run, theta0, phi=phi(task) if phi_override is None else tuple(phi_override), fallback=fb,
                     measures=lambda p: next((s for s, e in built().items() if p in e.measures), "-"), mode=mode, named=named, new_names=new_names, out_of_scope=OUT_OF_SCOPE_NOTE)


# ----------------------------------------------------------------------------------------------------------------------- audit helpers (tests)
def all_bounds():
    """(owner, Bound) for every number in the catalog."""
    out = []
    for s in SKILLS.values():
        if s.range is not None:
            out.append((f"{s.id}.range", s.range))
        for k in ("read", "residual", "residual_free"):
            if s.noise.get(k) is not None:
                out.append((f"{s.id}.noise.{k}", s.noise[k]))
        out += [(f"{s.id}.own_limits.{n}", b) for n, b in s.own_limits]
    return out




# ----------------------------------------------------------------------------------------------------------------------- skill cards (USER 11-20: first principles)
# One SkillCard per skill the proposer can call or query.  Five fields: mechanism (how it works physically), inputs (arguments, units, ranges), changes (the ROBOT'S OWN state it
# changes), limits (physical limits: value, unit, tag MEASURED / MODEL / ASSUMED / DATASHEET, source), cannot.  No example and no advice (tests/sim/test_skill_cards_gate.py).
# Every number is a {placeholder} or a limit entry read from proposer/robot_facts.py through proposer/skills/robot_card.py (this file holds none); the three catalog bounds
# (weigh range, residuals, own limits) are the Bound objects above, with their own tag and src.
from world_model.v2.proposer.skills import robot_card as RC          # noqa: E402

GEOM_NOISE_TABLE = "nero/results/geom_noise_2026-11-19/"          # MEASURED once the study is done; sampled guarantee
GEOM_CAMERAS = ("room_front", "room_left", "room_back", "room_right")   # MODEL names of the four lab-fixed room cameras (USER 11-19)
GEOM_GUARANTEE = "sampled"
CARD_FIELDS = ("mechanism", "inputs", "changes", "limits", "cannot")
CARD_KINDS = ("step", "recovery", "probe", "geometry_probe", "model_query")


@dataclass(frozen=True)
class SkillCard:
    id: str
    kind: str                      # one of CARD_KINDS
    mechanism: str                 # str.format placeholders = robot_facts names
    inputs: tuple                  # of dict(name, type, unit, range)
    changes: str
    limits: tuple                  # of a robot_facts name (str) or a literal dict(name, value, unit, tag, src)
    cannot: tuple
    offered: bool = True           # False: written for a skill that is not a plan step / query yet; never shown
    tasks: tuple | None = None     # None = every task; else the task ids that see it

    def render(self, facts, task=None):
        """task: read by the limit entries that depend on it (`takes_task`: the weigh residuals of the task's calibration file); None = the probe method's default file."""
        lim = lambda e: RC.limit(e, facts) if isinstance(e, str) else ((e(facts, task) if getattr(e, "takes_task", False) else e(facts)) if callable(e) else dict(RC.fmt(e, facts)))
        return dict(id=self.id, kind=self.kind, mechanism=RC.fmt(self.mechanism, facts), inputs=RC.fmt(list(self.inputs), facts), changes=RC.fmt(self.changes, facts),
                    limits=[lim(e) for e in self.limits], cannot=RC.fmt(list(self.cannot), facts))


def _lit(name, bound, unit=None):
    """a limit entry from a catalog Bound: value [lo, hi], or just hi for an upper limit (lo = -inf: the name says "at_most")."""
    v = bound.hi if bound.lo == -INF else [bound.lo, bound.hi]
    return dict(name=name, value=v, unit=unit or bound.unit, tag=bound.tag, src=bound.src)


def weigh_residuals(task=None):
    """(EPS_LO, EPS_FREE) of the weigh as tagged Bounds, from the CALIB the probe itself reads for `task` (proposer/robot_facts.weigh_residuals through core/registry FACTS: stack/ imports no
    adapter).  The module constants _EPS_LO / _EPS_FREE are the 11-09 poslift file's and are not shown to the proposer (2026-12-15 review: the shelf card showed 0.0766 / 0.0316 where its own
    file says otherwise).  Raises when the file or its eps is missing."""
    from world_model.v2.core import registry as RG
    r = RG.get("facts", "weigh_residuals")(task)
    return tuple(Bound(0.0, r[k]["value"], r[k]["tag"], r[k]["src"], r[k]["unit"]) for k in ("EPS_LO", "EPS_FREE"))


def _weigh_residual(i, name):
    """a limit entry of the weigh card: weigh_residuals(task)[i] (0 = lower bound, 1 = free interval); skill_cards passes the task."""
    def entry(facts, task=None):
        return _lit(name, weigh_residuals(task)[i])
    entry.takes_task = True
    return entry


def _weigh_range(facts):
    """WEIGH.range (0 .. 2 x the per-arm payload), computed from the payload fact (the Bound's own text copies the number)."""
    pay = facts["arm_payload_kg_per_arm"]
    return dict(name="weigh_mass_range", value=[0.0, 2 * pay["value"]], unit="kg", tag="MODEL", src="2 x arm_payload_kg_per_arm (" + pay["src"] + "); proposer/skills/catalog.py:WEIGH.range")


_ARM_PLAN = ("arm_joint_speed_deg_s", "arm_plan_joint_accel_limit_rad_s2", "arm_joint_torque_limit_Nm", "arm_payload_kg_per_arm")
_PATH_MECH = ("Both arms move the object, held by both claws, along one straight line in the world frame while it keeps its orientation. The planner puts both claw poses on that "
              "line, solves the joint angles of each 7-joint arm analytically at every path point (one free arm angle per point, chosen together with the solution branch to stay "
              "away from the joint ranges and to keep the joint path continuous), times the path so that the joint speeds stay within the datasheet speeds and the joint accelerations "
              "within the planning limit, and the arm controller tracks the resulting joint trajectory with joint torques. A step the planner cannot build inside the joint ranges, or "
              "whose object path hits a modelled scene object, is refused with the reason.")

_RECOVERY_TAIL = "The recovery runs from the commanded state inside the step it belongs to."


def _rec(id_, mech, changes, limits, cannot):
    return SkillCard(id_, "recovery", mech, (dict(name="(none)", type="no arguments", unit="-", range="args is the empty object"),), changes, tuple(limits), tuple(cannot))


CARDS = {c.id: c for c in (
    SkillCard("lift", "step", _PATH_MECH + " The object path of a lift is a straight rise.",
              (dict(name="dz", type="number", unit="m", range="{step_lift_dz_m}"),),
              "The joint positions of both arms: both claws rise by dz and the object rises with them, level. The claws stay closed on the object. The base pose is unchanged.",
              _ARM_PLAN + ("step_lift_dz_m", "step_min_motion_m"),
              ("rotate the object", "rise by a different amount on each arm", "go through a modelled scene object", "sense the load: the motion is planned, not force-controlled")),
    SkillCard("move", "step", _PATH_MECH,
              (dict(name="dx", type="number", unit="m", range="{step_move_dx_m}"), dict(name="dy", type="number", unit="m", range="{step_move_dy_m}"),
               dict(name="dz", type="number", unit="m", range="{step_move_dz_m}")),
              "The joint positions of both arms: both claws translate by (dx, dy, dz) in the world frame and the object translates with them, level. The claws stay closed on the object. "
              "The base pose is unchanged.",
              _ARM_PLAN + ("step_move_dx_m", "step_move_dy_m", "step_move_dz_m", "step_min_motion_m", "step_min_height_above_start_support_m"),
              ("rotate the object", "follow a curved path: one move is one straight line", "move horizontally while the object underside is closer to its start support than the limit above, "
               "or go below the start support", "go through a modelled scene object")),
    SkillCard("place", "step", _PATH_MECH + " The descent length is the height of the object underside above the top of the named support, computed from the support heights of the scene facts; the "
              "object centre has to be over the named support's extent.",
              (dict(name="support", type="string", unit="-", range="one of the support names in the scene facts"),),
              "The joint positions of both arms: both claws descend vertically by the computed height, the object descends with them, level, and ends at the support top height. The claws "
              "stay closed on the object, which is still held.",
              _ARM_PLAN + ("step_min_motion_m",),
              ("sense contact: the descent ends at the computed height, not on a force reading", "lower onto a support the object centre is not over", "release the object (release does)")),
    SkillCard("release", "step", "Both claws release the object (in the simulation the rigid weld between each claw and the object is switched off; on the robot the jaws open), and the object is then carried by whatever it rests on. After the release, each claw moves outward "
              "away from the object (the left claw toward +y, the right claw toward -y) with its orientation fixed, by the retreat distance below or less where the arm joint ranges "
              "do not allow it, and the arms hold still.",
              (dict(name="(none)", type="no arguments", unit="-", range="args is the empty object"),),
              "What is held (nothing: both claws have released the object). The joint positions of both arms change by the small outward retreat of each claw.",
              ("release_retreat_m", "claw_jaw_gap_open_m", "arm_joint_speed_deg_s"),
              ("catch or support the object: after the release nothing but its support holds it", "take the object back: nothing in a plan grasps it again", "be undone")),
    SkillCard("base_move", "step", "The whole robot drives along a route of line and turn segments: a line moves along the robot's current +x axis (negative = backwards), a turn rotates in place about "
              "the base rotation centre. Each of the four wheel modules is steered by a position servo and driven by a velocity servo. For every segment the controller follows a trapezoidal "
              "speed profile (accelerate, cruise, decelerate to rest, then a rest gap of {base_route_rest_gap_s} s) with feed-forward from the profile and feedback on the pose error; "
              "the steer targets are slew-limited and the twist command is reduced while a module's steer angle is far from its target. The arm joints hold their reference positions "
              "while the base moves, so the arms turn and move with the base and the object, held by both claws, rides on the robot. The base command box (speed, acceleration, yaw rate and yaw acceleration limits) "
              "is chosen by the checker's stability admission (a zero-moment-point test against the wheel polygon) from the measured card, not by the plan.",
              (dict(name="route", type="list of segments", unit="-", range="1..{base_route_max_segments} segments; each segment is an object with exactly one key, line (m) or turn (deg)"),
               dict(name="line", type="number", unit="m", range="[-{base_route_max_line_m}, {base_route_max_line_m}]"),
               dict(name="turn", type="number", unit="deg, counter-clockwise", range="[-{base_route_max_turn_deg}, {base_route_max_turn_deg}]")),
              "The base pose (x, y, yaw in the world frame) and, through it, the world pose of both arms and of the held object. The arm joint positions, the claw opening and what is held "
              "do not change.",
              ("base_command_box", "base_yor_max_vel", "base_yor_max_accel", "base_steer_rate_max_rad_s", "base_measured_peak_accel_by_cmd",
               "base_route_max_segments", "base_route_max_line_m", "base_route_max_turn_deg", "base_route_rest_gap_s", "step_min_height_above_start_support_m"),
              ("end exactly on the commanded pose: the base ends with a non-zero pose error", "drive sideways: a route has line and turn segments only", "choose its speed or acceleration",
               "move an arm joint while it drives", "go through a modelled counter or table: the planner refuses a route that sweeps the base, arms or object into one")),
    SkillCard("grasp", "step", "Both arms bring the claws, open, to the two tabs of the object and close the jaws on them. The joint path runs from the current arm pose to the pre-grasp pose "
              "(the hold pose backed off by the stand-off below along each claw's approach axis, claws fully open) and from there straight along the approach axis to the planned hold pose, at which each "
              "claw centre point is on its tab; then the nut of each claw's lead screw is driven until the jaws close on the tab (the nut force is the actuator limit; the closing time is below). "
              "In the simulation the closed claw is a rigid weld. side same puts the left claw on the +y tab and the right claw on the -y tab; swap exchanges them. roll_deg turns a claw "
              "about its approach axis (null = the solver chooses, 0 or 180). The tilt of the claws about the object's x axis is not an argument: the planner solves it (claw tips down up to {claw_tilt_down_deg} deg, up up to {claw_tilt_up_deg} deg). "
              "The base does not move during the grasp, and the object stands on its start support throughout it.",
              (dict(name="side", type="string", unit="-", range="same | swap"), dict(name="roll_deg", type="number or null", unit="deg", range="null | 0 | 180")),
              "The joint positions of both arms (they move to the hold pose), the opening of both claws (closed on the tabs), and what is held (the object).",
              ("claw_nut_force_N", "claw_jaw_gap_open_m", "claw_jaw_gap_closed_m", "claw_handle_thickness_m", "claw_grasp_clearance_per_side_m", "arm_joint_speed_deg_s",
               "claw_tilt_down_deg", "claw_tilt_up_deg"),
              ("set the squeeze force: the nut force is the actuator limit and the squeeze force of the real claw is unknown", "grasp a tab thicker than the closed jaw gap", "grasp without a hold pose "
               "inside the joint ranges and clear of the world: the planner refuses", "move the base or the object")),
    # ---- recoveries
    _rec("hold", "The arms decelerate to rest with constant deceleration over {recovery_stop_time_s} s and then keep holding the object at the state where they stopped. " + _RECOVERY_TAIL,
         "The joint positions of both arms (stopped where they were reached; no further motion), the claws stay closed, the object stays held; the base stops if it was driving.",
         ("recovery_stop_time_s", "arm_joint_torque_limit_Nm"),
         ("bring the object to a support: the object stays where it is, in the air if it was in the air", "continue the plan")),
    _rec("retrace", "After the stop of {recovery_stop_time_s} s, the arms go back along the planned joint path of this step in reverse, from rest to rest, at the recovery object acceleration, to the "
         "start of this step, and keep holding. For a base_move step the base route is driven in reverse. " + _RECOVERY_TAIL,
         "The joint positions of both arms (back to the start of this step; for a base_move the base pose back to the route start), the claws stay closed, the object stays held.",
         ("recovery_stop_time_s", "recovery_object_accel_m_s2", "arm_joint_speed_deg_s"),
         ("go back past the start of this step", "put the object down: it is still held at the end")),
    _rec("set_down", "After the stop of {recovery_stop_time_s} s, the arms retrace this step and all earlier steps in reverse, from rest to rest, at the recovery object acceleration, to the start of "
         "the first step, where the object stands on its start support; both claws release the object (weld off in the simulation) and each retreats outward by the retreat distance below. After a base_move the object is not near "
         "its start support: set_down then continues the remaining plan steps forward, down onto the goal support, releases the object there and retreats from the goal. " + _RECOVERY_TAIL,
         "The joint positions of both arms (back to the start pose, or forward to the goal pose after a base move), what is held (nothing: both claws have released the object).",
         ("recovery_stop_time_s", "recovery_object_accel_m_s2", "release_retreat_m", "arm_joint_speed_deg_s"),
         ("keep the object held", "act as a re-grasp: the object stays where it was set down")),
    _rec("let_go", "After the stop of {recovery_stop_time_s} s and a short hold, both claws release the object where they are (weld off in the simulation) and each retreats outward by the retreat distance below. The object is released "
         "where it is. " + _RECOVERY_TAIL,
         "What is held (nothing: both claws have released the object); the joint positions of both arms change by the small outward retreat.",
         ("recovery_stop_time_s", "release_retreat_m"),
         ("catch the object: released in the air it falls", "be used on a base_move step: the checker refuses it there")),
    # ---- measuring probe
    SkillCard("weigh", "probe", "Measures phenomenon PH1 (total hidden mass) only. Starting with both claws closed on the object, which rests on its start support, the two claws rise together in height "
              "steps of at most {probe_height_step_m} m; a step is shortened when the load limits leave less headroom, and the probe stops when a step would be shorter than "
              "{probe_height_step_min_m} m. At each height the arms hold still for {probe_hold_per_step_s} s while the joint torques are read; each joint reading carries noise of up to "
              "{probe_torque_noise_Nm} Nm. From the torques and the arm Jacobian the vertical load on each claw is computed (load = e_z . (J^T)^+ (torque - bias) / g). While the support still "
              "carries part of the weight the read load grows with each step; when consecutive steps no longer change it the object hangs free and the read load is its total weight. The "
              "result is an interval on the hidden contents' mass: the read load plus or minus a calibrated residual and the worst-case propagation of the torque noise, or only a lower bound "
              "when a larger rise would exceed the arms' limits or the height cap.",
              (dict(name="(none)", type="no arguments", unit="-", range="listed as {{\"skill\": \"weigh\"}} in probes and named as the handle of a phenomenon"),),
              "The joint positions of both arms: both claws rise by at most {probe_height_cap_m} m during the probe and are moved back to the start height before it ends. The claws stay "
              "closed and the object stays held.",
              ("probe_height_step_m", "probe_height_step_min_m", "probe_height_cap_m", "probe_hold_per_step_s", "probe_torque_noise_Nm", "arm_payload_kg_per_arm", "arm_joint_torque_limit_Nm",
               _weigh_range, _weigh_residual(0, "weigh_residual_lower_bound"), _weigh_residual(1, "weigh_residual_free_interval"),
               _lit("weigh_row_rung_utilisation_at_most", WEIGH.own_limits[0][1]), _lit("weigh_row_rung_overshoot_at_most", WEIGH.own_limits[1][1])),
              ("give the position or the height of the contents, or how they are split between the arms: it reads the vertical load only",
               "separate the contents' mass from the object's mass: the empty object mass is a number in the scene facts",
               "run a push that exceeds an arm's joint-torque limit or the claw payload limit: the checker skips the probe then",
               "read more finely than the calibrated residual")),
    # ---- geometry probes (geometry mode)
    SkillCard("measure_box", "geometry_probe", "Four depth cameras fixed in the room ({room_cameras}) look at the entity you name; the robot does not move. Each depth image is back-projected into 3D "
              "points with a pinhole model, and the pixels of the robot itself are dropped. The entity's points are selected with the 2D box you gave per photo (in the simulation the selection "
              "is the simulator's own segmentation). An upright oriented box is fitted to them: the footprint (sx, sy, yaw) is the minimum-area rectangle of the points in a thin band below "
              "the top, the top height is a high percentile of the point heights, and the bottom is the support's top height when it is known, otherwise the lowest visible point. The result "
              "lists, per field cx, cy, cz, sx, sy, sz, yaw, a value, an error half-width from the error table and an observed flag.",
              (dict(name="probe", type="string", unit="-", range="measure_box"), dict(name="entity", type="string", unit="-", range="a name from your entities list"),
               dict(name="boxes", type="[u0, v0, u1, v1] per photo", unit="pixels", range="inside the photo; given in the entity")),
              "Nothing: the joints, the claws and the base keep their state; the cameras are fixed in the room and the readings are added to the geometry structure.",
              ("room_cameras", dict(name="segmentation", value="the simulator's own segmentation", unit="-", tag="ASSUMED", src="perception/carry/geom_probe.py:SEGMENTATION"),
               dict(name="reading_guarantee", value=GEOM_GUARANTEE, unit="-", tag="MEASURED", src=GEOM_NOISE_TABLE + " (the error table; sampled over the noise study's worlds)")),
              ("give an error half-width that is not in the error table: a field with no entry there gets no reading", "see the bottom of an entity that stands on a support, unless the support top is "
               "known", "give the yaw of a footprint that is nearly square", "see inside the object", "give more than a bound on a face that only one camera sees")),
    SkillCard("measure_support", "geometry_probe", "The same four room cameras and the same fitting pipeline as measure_box, applied to a support entity (a counter top): "
              "the depth points of the support are selected with your 2D boxes and the fit reads its top surface height and its extent. The result lists, per field, a value, an error "
              "half-width from the error table and an observed flag; a face that only one camera sees gives a one-sided bound on that face.",
              (dict(name="probe", type="string", unit="-", range="measure_support"), dict(name="entity", type="string", unit="-", range="a name from your entities list"),
               dict(name="boxes", type="[u0, v0, u1, v1] per photo", unit="pixels", range="inside the photo; given in the entity")),
              "Nothing: the joints, the claws and the base keep their state; the readings are added to the geometry structure.",
              ("room_cameras", dict(name="segmentation", value="the simulator's own segmentation", unit="-", tag="ASSUMED", src="perception/carry/geom_probe.py:SEGMENTATION"),
               dict(name="reading_guarantee", value=GEOM_GUARANTEE, unit="-", tag="MEASURED", src=GEOM_NOISE_TABLE + " (the error table; sampled over the noise study's worlds)")),
              ("give an error half-width that is not in the error table: a field with no entry there gets no reading", "see a surface hidden under an object", "see inside the support")),
    # ---- model queries (the checker's own model; no motion)
    SkillCard("arm_room", "model_query", "Answers come from the checker's model (the robot's compiled kinematics and collision geometry), not from a measurement. For the object held at the pose "
              "you name, the model solves both arms' joint angles with the claws on the object's tabs and tests the joint ranges and the clearance between the arms, the tables and the floor, "
              "over the geometry sets that the probes established.",
              (dict(name="query", type="string", unit="-", range="arm_room"), dict(name="object_pose", type="object {{x, y, z, yaw}}", unit="m, m, m, rad", range="world frame"),),
              "Nothing: it is a computation; no joint, claw or base state changes.",
              (dict(name="answer_source", value="the checker's model; guarantee sampled over the measured set", unit="-", tag="MODEL", src="proposer/skills/catalog.py:GEOM_GUARANTEE"),),
              ("answer for a field that has no probe reading: the query fails closed", "give a measurement")),
    SkillCard("path_clear", "model_query", "Answers come from the checker's model (the robot's compiled geometry), not from a measurement. The model sweeps the base and the carried object along "
              "the waypoints you name and tests the swept volume against the entities that the probes established.",
              (dict(name="query", type="string", unit="-", range="path_clear"), dict(name="waypoints", type="list of {{x, y, yaw}}", unit="m, m, rad", range="world frame"),),
              "Nothing: it is a computation; no joint, claw or base state changes.",
              (dict(name="answer_source", value="the checker's model; guarantee sampled over the measured set", unit="-", tag="MODEL", src="proposer/skills/catalog.py:GEOM_GUARANTEE"),),
              ("answer for a field that has no probe reading: the query fails closed", "give a measurement")),
    SkillCard("reach_room", "model_query", "Answers come from the checker's model (the planner's analytic arm kinematics), not from a measurement. For each robot axis (forward, back, left, right, "
              "one at a time) the model reports the largest offset of the object from the grasp pose at which both arms have a pose inside their joint ranges, scanned outward in fixed steps.",
              (dict(name="height", type="number", unit="m", range="object height above its grasp height"),),
              "Nothing: it is a computation; no joint, claw or base state changes.",
              (dict(name="answer_source", value="the checker's model; guarantee sampled over the measured set", unit="-", tag="MODEL", src="proposer/skills/catalog.py:GEOM_GUARANTEE"),),
              ("check combined offsets or the continuity of the joint path", "give a measurement"), offered=False),
    SkillCard("grasp_room", "model_query", "Answers come from the checker's model (the hold-pose solver on the compiled model), not from a measurement. For the crate geometry the probes established, "
              "the model tests whether both claws have a hold pose inside the joint ranges, within the grasp tolerance of the tabs and clear of the world.",
              (dict(name="(none)", type="no arguments", unit="-", range="uses the crate entity"),),
              "Nothing: it is a computation; no joint, claw or base state changes.",
              (dict(name="answer_source", value="the checker's model; guarantee sampled over the measured set", unit="-", tag="MODEL", src="proposer/skills/catalog.py:GEOM_GUARANTEE"),),
              ("answer for a field that has no probe reading: the query fails closed", "give a measurement"), offered=False),
)}


_ARMS_INPUT = dict(name="arms", type="string", unit="-", range="pregrasp | tucked; given on the base_move before the grasp step only")
_ARMS_MECH = (" On the base_move before the grasp step the route is driven with the object standing on counter 1: it does not move with the base and the sweep treats it as an obstacle, "
              "and the argument arms sets the arm pose held during the drive: pregrasp = both arms at the pre-grasp pose of the planned grasp (the hold pose backed off by the stand-off along "
              "the approach axis, claws fully open); tucked = both arms at one fixed folded pose with the claws inside the base footprint. The arms move to that pose before the base starts "
              "and the grasp step then starts from it. After the base_move the pose of the base is the commanded end pose.")
_ARMS_CHANGES = " For the base_move before the grasp step the arm joint positions first go to the arms pose, with the claws open."


def _base_move_with_arms(c):
    """the base_move card of a grasp task: the same card + the `arms` input and the pre-grasp mechanism (the object stands on its support)."""
    import dataclasses
    return dataclasses.replace(c, mechanism=c.mechanism + _ARMS_MECH, inputs=c.inputs + (_ARMS_INPUT,), changes=c.changes + _ARMS_CHANGES)


def skill_cards(task, kinds=None, facts=None):
    """-> list of rendered card dicts (id, kind, mechanism, inputs, changes, limits, cannot) of the OFFERED cards of `kinds` (default: all kinds) for `task`.  base_move is offered for the
    table-behind tasks only (tasks.BASE_TASKS).  Order = CARDS order.  Numbers come from `facts` (default: robot_card.load_facts(), proposer/robot_facts.py)."""
    facts = facts if facts is not None else RC.load_facts()
    out = []
    for c in CARDS.values():
        if not c.offered or (kinds is not None and c.kind not in kinds):
            continue
        if c.id == "base_move" and task not in TK.BASE_TASKS:
            continue
        if c.id == "grasp" and task not in TK.GRASP_TASKS:
            continue
        if c.tasks is not None and task not in c.tasks:
            continue
        if c.id == "base_move" and task in TK.GRASP_TASKS:
            c = _base_move_with_arms(c)
        out.append(c.render(facts, task))
    return out


def geometry_cards(task=None, facts=None):
    """the geometry probe cards and the model-query cards of the geometry prompt, in the five-field format.  Deterministic; no scene number."""
    return skill_cards(task, ("geometry_probe", "model_query"), facts)
