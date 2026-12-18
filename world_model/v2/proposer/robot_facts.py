"""proposer/robot_facts.py -- every robot number the proposer's robot and skill cards state, read from its source at call time.  SIMULATION ONLY.   (11-20, plan series A1)

    FACTS = [(name, getter, unit, tag, "file:NAME"), ...]      file = path relative to world_model/v2, NAME = the constant (or function / MJCF joint) the getter reads
    facts() -> {name: dict(value, unit, tag, src)}

Why this module exists (USER 11-20): the prompt's robot and skill text is written from first principles and never carries a hand-copied number.  Each getter below reads the
module constant (or compiles the MJCF) when facts() is called, so a changed source value shows up in the prompt and a changed value without its tag is caught by the gate
(tests/fast/test_robot_facts_gate.py).  The stack core (proposer/skills/robot_card.py) imports no physics: it reaches this adapter by a lazy import string.

Tags (AGENTS.md bounds rule): MEASURED / MODEL / ASSUMED as written in the source next to each constant.  DATASHEET = the NERO manual's own table (robots/nero_arm/config.py MANUAL,
marked OFFICIAL there; "test results in a controlled test environment"; not our measurement).  Arm joint ranges are MODEL: read from the compiled MJCF.
"""
from __future__ import annotations

import json
import pathlib

V2 = pathlib.Path(__file__).resolve().parents[1]                 # world_model/v2
ARM_MJCF = "assets_nero/nero_arm_nyugrip.xml"                     # relative to the repository root


def _cfg():
    from world_model.v2.robots.nero_arm import config as C
    return C


def _nyu():
    from world_model.v2.robots.nero_arm import nyu_gripper as N
    return N


def _grip():
    from world_model.v2.robots.nero_arm import gripper as G
    return G


def _timing():
    from world_model.v2.planners import path_timing as PT
    return PT


def _wp():
    from world_model.v2.planners import waypoint_plan as WP
    return WP


def _br():
    from world_model.v2.backends import base_route as BR
    return BR


def _probe():
    from world_model.v2.backends.carry import probe as P
    return P


def _swerve():
    from world_model.v2.robots.yor_base import swerve as SW
    return SW


def _hpp_scene():
    from world_model.v2.backends import hpp_scene as HS
    return HS


def _schema():
    from world_model.v2.proposer import schema as S
    return S


def _compile():
    from world_model.v2.proposer import compile as PC
    return PC


def _types():
    from world_model.v2.core import types as TY
    return TY


_RANGES_MEMO = {}


def _arm_ranges():
    """joint ranges [rad] of the left arm's 7 joints, read from the compiled MJCF (the model the simulation and the planner use)."""
    import mujoco
    C = _cfg()
    key = (str(C.ARM_NYUGRIP_OUT), pathlib.Path(C.ARM_NYUGRIP_OUT).stat().st_mtime_ns)
    if key not in _RANGES_MEMO:
        m = mujoco.MjModel.from_xml_path(str(C.ARM_NYUGRIP_OUT))
        _RANGES_MEMO[key] = [[round(float(x), 7) for x in m.jnt_range[m.joint(f"joint{i}").id]] for i in range(1, C.N_ARM + 1)]
    return [list(r) for r in _RANGES_MEMO[key]]


def _arm_range(i):
    return lambda: _arm_ranges()[i - 1]


BASE_COMMAND_BOX_RULE = (            # MODEL: the admission's procedure (backends/base_envelope.pick_command), stated as the card text
    "The base command box (speed, acceleration, yaw rate, yaw acceleration) is picked by the checker's admission from the measured card of achieved against commanded base "
    "motion; the proposer gives no speed.")


def _base_card():
    from world_model.v2.core import results as RS
    if RS.BASE_ACCEL_CARD is None:
        return {}                                                        # not measured: no peaks to state
    return json.loads(pathlib.Path(RS.BASE_ACCEL_CARD).read_text())["commands"]


def _base_peaks():
    return {k: dict(n=v["n"], **{kind: dict(a_lin_m_s2=j["a_lin"], alpha_rad_s2=j["alpha"], w_rad_s=j["w"]) for kind, j in v["joint"].items()})
            for k, v in _base_card().items() if v.get("usable")}


def _step_range(skill, arg):
    return lambda: list(_schema().STEP_SKILLS[skill][arg])


def _cameras():
    from world_model.v2.proposer.skills import catalog as CAT
    return list(CAT.GEOM_CAMERAS)


def _limits(attr):
    return lambda: getattr(_swerve().Limits(), attr)


DATASHEET = "DATASHEET"

FACTS = [
    # ---- arms (7 joints each; two arms)
    *[(f"arm_joint{i}_range_rad", _arm_range(i), "rad", "MODEL", f"{ARM_MJCF}:joint{i}") for i in range(1, 8)],
    ("arm_joint_speed_deg_s", lambda: list(_cfg().MANUAL["joint_speed_deg_s"]), "deg/s", DATASHEET, "robots/nero_arm/config.py:MANUAL"),
    ("arm_payload_kg_per_arm", lambda: _cfg().MANUAL["payload_kg"], "kg", DATASHEET, "robots/nero_arm/config.py:MANUAL"),
    ("arm_reach_m", lambda: _cfg().MANUAL["reach_m"], "m", DATASHEET, "robots/nero_arm/config.py:MANUAL"),
    ("arm_joint_torque_limit_Nm", lambda: [round(float(x), 2) for x in _cfg().tau_limit()], "Nm", "MODEL", "robots/nero_arm/config.py:TAU_MJCF_NM"),
    ("arm_plan_joint_accel_limit_rad_s2", lambda: _timing().QDD_MAX, "rad/s^2", "ASSUMED", "planners/path_timing.py:QDD_MAX"),
    ("arm_plan_accel_ramp_s", lambda: _timing().RAMP_T_S, "s", "ASSUMED", "planners/path_timing.py:RAMP_T_S"),
    # ---- claws (the NYU gripper, one per arm)
    ("claw_nut_force_N", lambda: _cfg().NUT_FORCE_N, "N", "MODEL", "robots/nero_arm/config.py:NUT_FORCE_N"),
    ("claw_nut_travel_m", lambda: _nyu().NUT_TRAVEL_M, "m", "MODEL", "robots/nero_arm/nyu_gripper.py:NUT_TRAVEL_M"),
    ("claw_jaw_angle_max_rad", lambda: _nyu().THETA_MAX_RAD, "rad", "MODEL", "robots/nero_arm/nyu_gripper.py:THETA_MAX_RAD"),
    ("claw_jaw_gap_open_m", lambda: round(float(_grip().jaw_gap_m(0.0)), 4), "m", "MODEL", "robots/nero_arm/gripper.py:jaw_gap_m"),
    ("claw_jaw_gap_closed_m", lambda: round(float(_grip().jaw_gap_m(_nyu().THETA_MAX_RAD)), 4), "m", "MODEL", "robots/nero_arm/gripper.py:jaw_gap_m"),
    ("claw_jaw_tip_depth_m", lambda: _nyu().JAW_TIP_Z_OPEN_M, "m", "MEASURED", "robots/nero_arm/nyu_gripper.py:JAW_TIP_Z_OPEN_M"),
    ("claw_tcp_fraction", lambda: _nyu().TCP_FRAC, "-", "ASSUMED", "robots/nero_arm/nyu_gripper.py:TCP_FRAC"),
    ("claw_handle_thickness_m", lambda: _cfg().HANDLE_T, "m", "ASSUMED", "core/worlds/pan.py:HANDLE_T"),
    ("claw_grasp_clearance_per_side_m", lambda: _nyu().GRASP_CLEARANCE_M, "m", "ASSUMED", "robots/nero_arm/nyu_gripper.py:GRASP_CLEARANCE_M"),
    # ---- swerve base (four steered, driven wheel modules)
    ("base_command_box", lambda: BASE_COMMAND_BOX_RULE, "-", "MODEL", "proposer/robot_facts.py:BASE_COMMAND_BOX_RULE"),
    ("base_steer_rate_max_rad_s", _limits("steer_rate_max"), "rad/s", "ASSUMED", "robots/yor_base/swerve.py:steer_rate_max"),
    ("base_yor_max_vel", lambda: [float(x) for x in _swerve().YOR_MAX_VEL], "m/s, m/s, rad/s", "MEASURED", "robots/yor_base/swerve.py:YOR_MAX_VEL"),
    ("base_yor_max_accel", lambda: [float(x) for x in _swerve().YOR_MAX_ACCEL], "m/s^2, m/s^2, rad/s^2", "MEASURED", "robots/yor_base/swerve.py:YOR_MAX_ACCEL"),
    ("base_measured_peak_accel_by_cmd", _base_peaks, "m/s^2, rad/s^2, rad/s", "MEASURED", "core/results.py:BASE_ACCEL_CARD"),
    # ---- base route format
    ("base_route_max_segments", lambda: "any" if _br().MAX_SEGMENTS is None else _br().MAX_SEGMENTS, "- (\"any\" = no cap, USER 11-24)", "ASSUMED", "backends/base_route.py:MAX_SEGMENTS"),
    ("base_route_max_line_m", lambda: _br().MAX_LINE_M, "m", "ASSUMED", "backends/base_route.py:MAX_LINE_M"),
    ("base_route_max_turn_deg", lambda: _br().MAX_TURN_DEG, "deg", "ASSUMED", "backends/base_route.py:MAX_TURN_DEG"),
    ("base_route_rest_gap_s", lambda: _br().GAP_S, "s", "ASSUMED", "backends/base_route.py:GAP_S"),
    ("base_segment_pos_tol_m", lambda: _swerve().POS_TOL_M, "m", "MEASURED", "robots/yor_base/swerve.py:POS_TOL_M"),
    ("base_segment_theta_tol_rad", lambda: _swerve().THETA_TOL_RAD, "rad", "MEASURED", "robots/yor_base/swerve.py:THETA_TOL_RAD"),
    ("base_segment_timeout_s", lambda: _swerve().SEG_TIMEOUT_S, "s", "ASSUMED", "robots/yor_base/swerve.py:SEG_TIMEOUT_S"),
    # ---- arm-step ranges and planner / recovery constants
    ("step_lift_dz_m", _step_range("lift", "dz"), "m", "ASSUMED", "proposer/schema.py:STEP_SKILLS"),
    ("step_move_dx_m", _step_range("move", "dx"), "m", "ASSUMED", "proposer/schema.py:STEP_SKILLS"),
    ("step_move_dy_m", _step_range("move", "dy"), "m", "ASSUMED", "proposer/schema.py:STEP_SKILLS"),
    ("step_move_dz_m", _step_range("move", "dz"), "m", "ASSUMED", "proposer/schema.py:STEP_SKILLS"),
    ("step_min_motion_m", lambda: _compile().MIN_MOVE_M, "m", "ASSUMED", "proposer/compile.py:MIN_MOVE_M"),
    ("step_min_height_above_start_support_m", lambda: dict(_wp().CLEAR_M), "m", "ASSUMED", "planners/waypoint_plan.py:CLEAR_M"),
    ("claw_tilt_down_deg", lambda: _hpp_scene().TILT_DOWN_MAX_DEG, "deg", "ASSUMED", "backends/hpp_scene.py:TILT_DOWN_MAX_DEG"),
    ("claw_tilt_up_deg", lambda: _hpp_scene().TILT_UP_MAX_DEG, "deg", "ASSUMED", "backends/hpp_scene.py:TILT_UP_MAX_DEG"),
    ("recovery_stop_time_s", lambda: _types().STOP_T_S, "s", "ASSUMED", "core/types.py:STOP_T_S"),
    ("recovery_object_accel_m_s2", lambda: _carry().A_BACKUP, "m/s^2", "ASSUMED", "backends/carry/carry.py:A_BACKUP"),
    ("release_retreat_m", lambda: _carry().RETREAT, "m", "ASSUMED", "backends/carry/carry.py:RETREAT"),
    # ---- weigh probe (claw_guard; backends/carry/probe.py)
    ("probe_torque_noise_Nm", lambda: _probe().TAU_NOISE, "Nm", "ASSUMED", "backends/carry/probe.py:TAU_NOISE"),
    ("probe_height_step_m", lambda: _probe().DZ, "m", "ASSUMED", "backends/carry/probe.py:DZ"),
    ("probe_height_cap_m", lambda: _probe().Z_MAX, "m", "ASSUMED", "backends/carry/probe.py:Z_MAX"),
    ("probe_height_step_min_m", lambda: _probe().DZ_MIN, "m", "ASSUMED", "backends/carry/probe.py:DZ_MIN"),
    ("probe_hold_per_step_s", lambda: _probe().T_HOLD_POSLIFT, "s", "ASSUMED", "backends/carry/probe.py:T_HOLD_POSLIFT"),
    # ---- geometry probes
    ("room_cameras", _cameras, "names", "MODEL", "proposer/skills/catalog.py:GEOM_CAMERAS"),
]


def _carry():
    from world_model.v2.backends.carry import carry as CR
    return CR


def facts():
    """-> {name: dict(value, unit, tag, src)}, every value read from its source now."""
    return {n: dict(value=g(), unit=u, tag=t, src=s) for n, g, u, t, s in FACTS}


def weigh_residuals(task=None):
    """{"EPS_LO", "EPS_FREE": dict(value, unit, tag, src)} of the weigh for `task` (the proposer/skills/catalog weigh card reads it through core/registry FACTS "weigh_residuals"): the `eps` of the
    CALIB the probe itself reads (backends/carry/probe.default_calib(PROBE_METHOD, task): claw_guard -> claw_calib_file(task), the task's own file when it has one; hpp_carry gives the probe the same
    eps).  Raises when the file or its eps is missing (no stand-in)."""
    P = _probe()
    f = P.default_calib(P.PROBE_METHOD, task)
    c = P.load_calib(f, P.PROBE_METHOD)
    pt = (c.get("per_task") or {}).get(P._base_key(task) if task is not None else None) or {}
    n = pt.get("n", c.get("n_per_task"))
    what = f"max over n = {n} worlds" + (f" of {P._base_key(task)}" if pt else " per task") + ", noise-free reads"
    return {"EPS_LO": dict(value=float(c["eps"]["EPS_LO"]), unit="kg", tag="MEASURED", src=f"{f} eps.EPS_LO: {what}; lower-bound residual after lift-off"),
            "EPS_FREE": dict(value=float(c["eps"]["EPS_FREE"]), unit="kg", tag="MEASURED", src=f"{f} eps.EPS_FREE: {what}; residual of a free interval")}
