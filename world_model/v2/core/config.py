"""core/config.py -- the one reader of the run settings (restructure step B.1).  SIMULATION ONLY; no network, no hardware.

Code reads a setting as `config().<field>` (per-step code: `setting("<field>")`, same value); it never reads a `BIMANUAL_*` environment variable itself
(`tests/fast/test_env_reads.py` fails on one outside this file).  The environment stays the way a parent passes settings to
a child process (sweeps, gates and run scripts start workers), so `config()` reads it on every call: a value set before a call
is seen by that call, as before.  Tests and scripts set values with `override(plan_cache=...)` (a context manager
that sets the variables and restores them).  No new `BIMANUAL_*` name: a new setting is a new field here.

Each field keeps its variable name, its default and its parse rule exactly as the readers had them; the tag says where the
default comes from (USER ruling, ASSUMED choice, MEASURED, MODEL).
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from pathlib import Path

from world_model.v2.core import results as RES

V2 = Path(__file__).resolve().parents[1]                     # world_model/v2


def _on1(s: str) -> bool:            # "1" -> True, anything else -> False
    return s == "1"


def _not0(s: str) -> bool:           # anything but "0" -> True
    return s != "0"


def _truthy(s: str) -> bool:         # house/teleop/fastpath.py rule: "", 0, false, no, off -> False
    return s.strip().lower() not in ("", "0", "false", "no", "off")


def _opt_str(s: str):                # unset or "" -> None
    return s or None


def _unit_interval(name, s):
    v = float(s)
    if not 0.0 < v <= 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {s!r}")
    return v


def _one_of(name, s, allowed):
    if s not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {s!r}")
    return s


FEEDBACK_MODES = ("text", "typed", "typed_images", "critic")


def _feedback(s: str) -> str:        # text | typed | typed_images | critic
    if s not in FEEDBACK_MODES:
        raise ValueError(f"feedback must be one of {FEEDBACK_MODES}, got {s!r}")
    return s


WEIGH_COM_OPTIONS = ("prior", "xy", "xy_rungs", "xy_tilt", "xy_accel")      # the contents-COM sets the admission can use after the weighing (backends/carry/probe_com.py)


def _weigh_com(s: str) -> str:       # a name of WEIGH_COM_OPTIONS; anything else is refused (a typo must not silently mean "prior")
    if s not in WEIGH_COM_OPTIONS:
        raise ValueError(f"weigh_com {s!r} not in {WEIGH_COM_OPTIONS}")
    return s


def _f(env, default, parse=str, tag="ASSUMED", note=""):
    """a field: env = its variable; default = the raw string used when the variable is unset (None = unset); parse = str -> value."""
    return field(default=None, metadata=dict(env=env, raw_default=default, parse=parse, tag=tag, note=note))


@dataclass(frozen=True)
class Config:
    # --- run selection
    planner: str = _f("BIMANUAL_PLANNER", "hpp", lambda s: s or "hpp", "USER",
                      "hpp (the only carry planner, USER 2026-12-09); the deleted closed_chain / scripted are refused with the commit that last ran them (carry.resolve_planner); a task HPP cannot plan is refused (PlanRefused)")
    tube_error_model: str = _f("BIMANUAL_TUBE_ERROR_MODEL", "card", lambda s: _one_of("tube_error_model", s, ("card", "regression")), "USER",
                               "the tube's tracking-error model e(v): card = the MEASURED card envelope (default, USER 2026-12-15 'card numbers'); regression = the fitted drift regression (core/results.base_drift_model_file), used ONLY when named here: a results file's existence never switches the model")
    hpp_drift_grow: str = _f("BIMANUAL_HPP_DRIFT_GROW", "horizontal", lambda s: _one_of("hpp_drift_grow", s, ("horizontal", "isotropic")), "USER",
                             "how HPP's base-drive env is grown by the drift bound e(level): horizontal = the user's ruling 2026-12-15 'Sideways grow' (local x, y of a vertical box); isotropic = every axis (what the tube's x >= e |n_h| needs by construction; "
                             "hpp_scene._export_env states both)")
    arm_scale_g1: float = _f("BIMANUAL_ARM_SCALE_G1", "0.35", lambda s: _unit_interval("arm_scale_g1", s), "USER",
                             "USER 12-15 \"0.35\" (reach, part G1): TOPP-RA's arm joint velocity AND acceleration limits x this; the other parts x 1.0.  MEASURED max arm deviation 12.91 mm over n = 11 worlds at 0.35 against the 15.45 mm margin "
                             "(arm_track_parts_2026-12-15, core/results.ARM_SPEED_CARD); NOT the card's proposed 0.4 (14.81 mm)")
    probe: str = _f("BIMANUAL_PROBE", "claw_guard", str, "USER", "probe method; claw_guard = USER 11-13; poslift = 11-09..11-13 runs")
    weigh_com: str = _f("BIMANUAL_WEIGH_COM", "prior", _weigh_com, "ASSUMED",
                        "contents-COM set of the admission after the claw_guard weighing: prior (the box interior, as before; the default until the user decides) | xy | xy_rungs | xy_tilt | xy_accel (A2, 2026-12-14)")
    flmpc_impl: str | None = _f("BIMANUAL_FLMPC_IMPL", None, str, "ASSUMED", "FL-MPC implementation 'py' | 'rt'; None = unset (controllers.qp_safety.impl reads it as 'py')")
    coffee_variant: str = _f("BIMANUAL_COFFEE_VARIANT", "known", str, "ASSUMED", "coffee-tray variant")
    pick_veto_mode: str = _f("BIMANUAL_PICK_VETO_MODE", "rule", str, "ASSUMED", "house pick planner veto mode")
    nero_track_card: Path = _f("BIMANUAL_NERO_TRACK_CARD", RES.NERO_TRACK_CARD, Path, "MEASURED",
                               "NERO pick-skill joint tracking card (runs/house/pick/nero_track_card.py): per-joint max |q - q_ref|; sets the same-arm link margin of the pick planner (USER 2026-12-09, option a); a missing card = the 5 mm rule (fail closed)")
    nero_track_card_right: Path = _f("BIMANUAL_NERO_TRACK_CARD_RIGHT", "", Path, "MEASURED",
                                     "joint tracking card of the RIGHT arm (same script, --arm right); empty = right_arm/CARD.json next to nero_track_card; missing = the left card stands in for the right arm (recorded as cross_arm, an assumption)")
    pick_entry_gates: bool = _f("BIMANUAL_PICK_ENTRY_GATES", "1", lambda s: s != "0", "ASSUMED", "NERO pick skill: per-joint phase-entry gates from the arm's own track card (0 = the scalar tolerances only)")
    pick_gate_cards: str = _f("BIMANUAL_PICK_GATE_CARDS", "", str, "ASSUMED", "card measurement only: 'left=PATH;right=PATH' = the cards whose phase boxes gate the phase entries and the box-exit monitor (the plans are then selected with nero_track_card)")
    # --- services and paths
    vlm_svc: Path = _f("BIMANUAL_VLM_SVC", "/common/users/ss5772/bimanual_data/vlm/svc", Path, "ASSUMED", "VLM file-queue service dir")
    no_network: bool = _f("BIMANUAL_NO_NETWORK", "0", _on1, "ASSUMED", "1 = proposers never call a live model")
    plan_cache: Path = _f("BIMANUAL_PLAN_CACHE", str(V2 / "planners" / "plan_cache"), Path, "ASSUMED", "planner and hold-pose cache dir")
    mu_eff_file: str = _f("BIMANUAL_MU_EFF_FILE", "", str, "ASSUMED", "tray_rep reach: effective-friction table file ('' = built-in)")
    gate_out: str | None = _f("BIMANUAL_GATE_OUT", None, _opt_str, "ASSUMED", "where slow gates write their records (None = nowhere)")
    # --- house teleop, grasp and filter tuning
    arms: str = _f("BIMANUAL_ARMS", "piper", lambda s: s or "piper", "ASSUMED",
                   "house teleop / pick robot arms: piper (default, the 6-DoF Piper of the SafeTeleop robot) | nero (NERO 7-DoF + NYU gripper); rows in backends/house/arms.py")
    teleop_fast: bool = _f("BIMANUAL_TELEOP_FAST", "0", _truthy, "ASSUMED", "house teleop fast path")
    teleop_split: bool = _f("BIMANUAL_TELEOP_SPLIT", "0", _truthy, "ASSUMED", "mj_step1 / controller / mj_step2 split")
    grasp_look: bool = _f("BIMANUAL_GRASP_LOOK", "1", _on1, "ASSUMED", "house grasp assist: look step")
    grasp_fuse: bool = _f("BIMANUAL_GRASP_FUSE", "1", _on1, "ASSUMED", "house grasp assist: fuse step")
    grasp_fast: bool = _f("BIMANUAL_GRASP_FAST", "1", _on1, "ASSUMED", "house grasp assist: fast gains and bounds")
    grasp_place: bool = _f("BIMANUAL_GRASP_PLACE", "1", _on1, "ASSUMED", "house grasp assist: place on release")
    fric_ff: bool = _f("BIMANUAL_FRIC_FF", "1", _on1, "ASSUMED", "house grasp ctl: friction feed-forward")
    pick_speed_scale: float = _f("BIMANUAL_PICK_SPEED_SCALE", "1.0", float, "ASSUMED",
                                 "NERO pick skill: scale of the leg / transit reference speeds (executor/house/pick/skill.py SPEED_SCALE; the nero_track_card speed levels); 1.0 = the skill's own values")
    fric_e0: float = _f("BIMANUAL_FRIC_E0", "0.01", float, "ASSUMED", "house grasp ctl: friction smoothing speed [rad/s]")
    fric_comp: float = _f("BIMANUAL_FRIC_COMP", "1.0", float, "ASSUMED", "house grasp ctl: friction compensation gain")
    jint_ki: float = _f("BIMANUAL_JINT_KI", "0.0", float, "ASSUMED", "house grasp ctl: joint integral gain")
    proprio_only: bool = _f("BIMANUAL_PROPRIO_ONLY", "0", _on1, "ASSUMED", "tray position from hand FK, not the tray body")
    proprio_operator: bool = _f("BIMANUAL_PROPRIO_OPERATOR", "0", _on1, "ASSUMED", "house teleop operator uses proprioception")
    align_cue: str = _f("BIMANUAL_ALIGN_CUE", "", str, "ASSUMED", "house teleop alignment cue ('cam' or '')")
    gpusense: bool = _f("BIMANUAL_GPUSENSE", "0", _on1, "ASSUMED", "house GPU sensing (off = bit-identical CPU paths)")
    f5_eps_a: float = _f("BIMANUAL_F5_EPS_A", "0.08", float, "MEASURED", "tray_rep filter eps_a; 0.08 = VAL calibration (tray_rep/sets README)")
    fl_residual: bool = _f("BIMANUAL_FL_RESIDUAL", "1", _not0, "ASSUMED", "nero/fl_log.py residual logging")
    geom_probe: bool = _f("BIMANUAL_GEOM_PROBE", "", _on1, "ASSUMED", "proposer prompt: geometry probe section")
    feedback: str = _f("BIMANUAL_FEEDBACK", "text", _feedback, "ASSUMED",
                       "what the re-ask after a rejected plan carries (actor-critic, 2026-12-15): text = the raw reason strings (today's prompt, byte-identical); typed = the code-computed failure record "
                       "(backends/failure_record.py) JSON + summary; typed_images = typed + the failure renders attached to the re-ask; critic = typed + a second model's validated advice (proposer/critic.py)")
    critic_spec: str | None = _f("BIMANUAL_CRITIC_SPEC", "", _opt_str, "ASSUMED", "the critic's model spec (proposer/pan/llm.py string or mock:critic:<variant>); read with feedback = critic")
    critic_budget: int = _f("BIMANUAL_CRITIC_BUDGET", "8", int, "USER 2026-12-15", "critic requests per world (USER 2026-12-15: '8 actor + 8 critic'), counted apart from the actor's 8")
    critic_replay: bool = _f("BIMANUAL_CRITIC_REPLAY", "0", _on1, "ASSUMED", "evaluation only: replay each advised edit of the critic through the checkers (geom_loop._Run.replay_advice); the result is recorded, never shown to the actor")
    proposer_schema: str = _f("BIMANUAL_PROPOSER_SCHEMA", "v3", str, "ASSUMED", "proposer reply schema: v3 (motion skills, default; old runs replay) | v4 (target states, proposer/schema_v4.py)")


FIELDS = {f.name: f for f in fields(Config)}
ENV_OF = {name: f.metadata["env"] for name, f in FIELDS.items()}


def _value(f):
    md = f.metadata
    raw = os.environ.get(md["env"])
    if raw is None:
        raw = md["raw_default"]
        if raw is None:
            return None
    return md["parse"](raw)


_ENVS = tuple(f.metadata["env"] for f in FIELDS.values())
_BUILT: dict = {}                        # raw environment values -> the Config built from them (a few entries per process)


def config() -> Config:
    """The settings now (environment read on every call; see the module docstring).  The Config built for the same raw values is
    reused, so a call costs one read of each variable."""
    key = tuple(map(os.environ.get, _ENVS))
    c = _BUILT.get(key)
    if c is None:
        c = Config(**{name: _value(f) for name, f in FIELDS.items()})
        _BUILT[key] = c
    return c


def setting(name: str):
    """One setting, the same value as config().<name>, reading only its own variable (about 2 us; for code that runs every step)."""
    return _value(FIELDS[name])


@contextmanager
def override(**values):
    """Set settings for the block (and for child processes started in it): override(plan_cache=...).
    A value of None unsets the variable.  bool -> "1"/"0"; Path and numbers -> str."""
    saved = {}
    try:
        for name, v in values.items():
            env = ENV_OF[name]                                  # KeyError on an unknown setting
            saved[env] = os.environ.get(env)
            if v is None:
                os.environ.pop(env, None)
            else:
                os.environ[env] = ("1" if v else "0") if isinstance(v, bool) else str(v)
        yield config()
    finally:
        for env, old in saved.items():
            if old is None:
                os.environ.pop(env, None)
            else:
                os.environ[env] = old


def is_set(name: str) -> bool:
    """True when the variable of setting `name` is in the environment (even as "")."""
    return ENV_OF[name] in os.environ


@contextmanager
def cleared():
    """Remove every BIMANUAL_* variable for the block; restore them after."""
    saved = {k: v for k, v in os.environ.items() if k.startswith("BIMANUAL")}
    for k in saved:
        del os.environ[k]
    try:
        yield
    finally:
        for k in [k for k in os.environ if k.startswith("BIMANUAL")]:
            del os.environ[k]
        os.environ.update(saved)


def env_snapshot() -> list:
    """sorted (name, value) of every BIMANUAL_* variable set now: the record a run or a cache key keeps."""
    return sorted((k, v) for k, v in os.environ.items() if k.startswith("BIMANUAL"))
