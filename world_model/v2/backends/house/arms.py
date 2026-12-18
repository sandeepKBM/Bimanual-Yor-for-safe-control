"""arms.py -- the arm description of the house teleop robot (SIMULATION ONLY): one table per arm kind, "piper" | "nero".

The robot is the YOR body with two arms.  `piper` = the 6-DoF Piper arms of scenes/yor_robot_derived.mjcf (today's SafeTeleop robot; every value
below is today's literal, with its file:line).  `nero` = the 7-DoF AgileX NERO arms with the NYU gripper (robots/nero_arm; its values are READ from
robots/nero_arm/config.py, the MODEL gripper functions of robots/nero_arm/gripper.py and the MJCF the builder writes, never copied).
Which one a run uses: `core.config.config().arms` (default "piper"); `arm_desc()` returns its row, `desc_of(m)` the row of a compiled model.

Code that needs a joint name, the number of joints, a finger actuator, a hold or READY pose, a jaw opening, a payload, a torque box, a gripper force
or a number of physics substeps takes it from the row.  The controllers (layer below backends) never import this file: the scene builder puts the row
on the rig (`rig.arm`) and the controllers read it from there (`getattr(C, "arm", None)`; None = the legacy Piper code path).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import mujoco

from world_model.v2.core.config import config

SIDES = ("left", "right")


@dataclass(frozen=True)
class ArmDesc:
    kind: str                    # "piper" | "nero"
    nv: int                      # arm joints per arm
    finger_joints: tuple         # per-side joint suffixes of the gripper (after "<side>_arm_")
    finger_acts: tuple           # per-side gripper actuator suffixes
    finger_sign: tuple           # sign of the ctrl / qpos of each gripper actuator for an opening magnitude `a`
    hold_finger: float           # gripper opening at the tray hold: Piper = per-finger slide [m], NERO = opening fraction (1 = open)
    finger_open: float           # fully open: Piper = per-finger slide [m], NERO = fraction
    jaw_open_m: float            # inner jaw opening at full open [m]
    payload_kg: float            # per-arm payload used for a dynamic lift (after the derate)
    tau_limit: object            # per-joint torque box [Nm] (nv,); None = FL-MPC's own scalar default (_sc.TAU_MAX)
    gripper_force_n: float       # gripper actuator force limit [N]
    substeps: int                # physics steps per 5 ms control step (torque held)
    wrist_cam: str               # camera name after "<side>_arm_"
    pad_geoms: tuple             # geom names after "<side>_arm_" that touch the grasped object (the friction / pick rig)
    cup_tray_xy: tuple           # cup centre in the tray frame at the hold [m]: the spot >= 5 mm from both arms
    tags: dict = field(default_factory=dict, compare=False)     # value name -> MEASURED / MODEL / ASSUMED / USER, and its source

    def joints(self, side):
        return [f"{side}_arm_joint{i}" for i in range(1, self.nv + 1)]

    def finger_joint_names(self, side):
        return [f"{side}_arm_{s}" for s in self.finger_joints]

    def finger_act_names(self, side):
        return [f"{side}_arm_{s}" for s in self.finger_acts]

    def hand_body(self, side):
        return f"{side}_arm_gripper_base"

    def ee_site(self, side):
        return f"{side}_arm_ee_grasp"

    def wrist_cam_name(self, side):
        return f"{side}_arm_{self.wrist_cam}"

    def addrs(self, m, side):
        """(qpos addresses (nv,), dof addresses (nv,)) of the arm joints."""
        ids = [m.joint(n).id for n in self.joints(side)]
        return np.array([m.jnt_qposadr[i] for i in ids]), np.array([m.jnt_dofadr[i] for i in ids])

    def joint_range(self, m, side):
        return np.array([m.jnt_range[m.joint(n).id] for n in self.joints(side)])

    def set_fingers(self, m, d, side, amount):
        """gripper qpos (and, with the actuator, its target) at opening `amount` (Piper: per-finger slide [m]; NERO: opening fraction)."""
        if self.kind == "nero":
            from world_model.v2.robots.nero_arm import gripper as G
            G.set_opening(m, d, side, amount)
            return
        for jn, an, sg in zip(self.finger_joint_names(side), self.finger_act_names(side), self.finger_sign):
            d.qpos[m.jnt_qposadr[m.joint(jn).id]] = sg * amount

    def set_finger_ctrl(self, m, d, side, amount):
        if self.kind == "nero":
            from world_model.v2.robots.nero_arm import gripper as G
            d.ctrl[m.actuator(self.finger_act_names(side)[0]).id] = G.open_frac_to_ctrl(amount)
            return
        for an, sg in zip(self.finger_act_names(side), self.finger_sign):
            d.ctrl[m.actuator(an).id] = sg * amount

    def pairs(self, m):
        """arm-arm barrier function (model, data, ego_dofs, int_dofs) -> pairs for FLMPC.step; None = sim_common.all_pair_barriers (Piper keypoints)."""
        if self.kind == "piper":
            return None
        from world_model.v2.nero import adapters as NA
        pb = NA.PairBarriers(m)
        return lambda _m, d, _ld, _rd: pb(d)

    def flmpc_kw(self):
        """extra FLMPC constructor arguments of the arm (Piper: none = the old call)."""
        if self.kind == "piper":
            return {}
        # both NERO arms track with the same weights (USER 2026-12-10, "everywhere okay"; the values are a tuning choice, ASSUMED: the left (ego) arm's FL_KW): FLMPC's default "interaction" arm
        # (the right one) has W_POS 600 / W_VEL 8 against the ego arm's 3000 / 15, which made the right arm lag ~1.7x more at the same joint speed (bisected 2026-12-10: the same reference replayed, only
        # these two weights changed).
        return dict(NV=self.nv, tau_max_vec=np.asarray(self.tau_limit, float), W_POS_INT=3000.0, W_VEL_INT=15.0)

    def disable_servos(self, m):
        """zero the arm position servos (torque via qfrc_applied); the gripper actuators stay."""
        for side in SIDES:
            for i in range(1, self.nv + 1):
                a = m.actuator(f"{side}_arm_joint{i}_pos").id
                m.actuator_gainprm[a, :] = 0.0
                m.actuator_biasprm[a, :] = 0.0


# ---------------------------------------------------------------------------------------------------------------- piper (today's literals)
# Each value = the literal the code carried before this table; file:line of the checkout this table was written against (65ca8a1).
PIPER = ArmDesc(
    kind="piper",
    nv=6,                                              # backends/house/build.py:225-226 LEFT_J / RIGHT_J = joint1..6
    finger_joints=("joint7", "joint8"),                # backends/house/teleop/scene.py:443-444, build.py:360-361
    finger_acts=("joint7_pos", "joint8_pos"),          # backends/house/teleop/scene.py:494-495, build.py:412
    finger_sign=(1.0, -1.0),                           # same lines: joint7 = +fin, joint8 = -fin
    hold_finger=0.0175,                                # backends/house/teleop/scene.py:441 fin; build.py:330 finger=0.0175 [m]
    finger_open=0.035,                                 # backends/house/pick/props.py:110 FINGER_OPEN [m]
    jaw_open_m=0.070,                                  # checks/house/pick/assign.py:29 GRIPPER_OPEN_M (YOR/robot/arm/arm.py:12)
    payload_kg=0.75,                                   # checks/house/pick/assign.py:33-35 SINGLE_MAX_KG = 1.5 rated x 0.5 derate
    tau_limit=None,                                    # controllers/flmpc/_sc.py:10 TAU_MAX = 100 (scalar default of FLMPC)
    gripper_force_n=20.0,                              # checks/house/pick/assign.py:30 FINGER_FORCE_N (scenes/yor_robot_derived.mjcf:86)
    substeps=1,                                        # backends/house/teleop/sim.py:390 one mj_step per 5 ms control step
    wrist_cam="egocentric",                            # backends/house/teleop/web/render_proc.py:26, grasp/wrist.py:27
    pad_geoms=("link7_pad", "link8_pad"),              # backends/house/teleop/scene.py:344
    cup_tray_xy=(-0.045, 0.0),                         # backends/house/teleop/scene.py:50 CUP_TRAY_XY (Piper hold pose: only x in [-0.07, -0.02] is clear of both arms)
    tags=dict(nv="MODEL scenes/yor_robot_derived.mjcf", jaw_open_m="MEASURED YOR/robot/arm/arm.py:12",
              payload_kg="ASSUMED (1.5 kg rated recalled from the vendor datasheet x 0.5 derate), checks/house/pick/assign.py",
              tau_limit="MODEL YOR MJCF forcerange +-100", gripper_force_n="MODEL YOR MJCF finger forcerange +-20",
              substeps="MODEL (5 ms physics, Piper teleop)"),
)


# ---------------------------------------------------------------------------------------------------------------- nero (read from robots/nero_arm)
def _nero() -> ArmDesc:
    from world_model.v2.robots.nero_arm import config as C
    from world_model.v2.robots.nero_arm import gripper as G
    from world_model.v2.checks.house.pick import assign as A
    return ArmDesc(
        kind="nero",
        nv=C.N_ARM,                                                   # MODEL robots/nero_arm/config.py N_ARM
        finger_joints=("gripper_joint1", "gripper_joint2"),           # nyu_gripper.gripper_body_xml: two jaw hinges, driven by the nut through the joint equality
        finger_acts=("gripper_pos",),                                 # nyu_gripper.actuator_xml: ONE position actuator on the nut slide
        finger_sign=(1.0,),
        hold_finger=_nero_hold_opening(),                             # opening FRACTION at the hold (1 = open)
        finger_open=G.OPEN_FRAC,
        jaw_open_m=float(G.jaw_gap_m(0.0)),                           # MODEL robots/nero_arm/gripper.py jaw_gap_m(open pose)
        payload_kg=float(C.MANUAL["payload_kg"]) * A.PAYLOAD_DERATE,  # datasheet payload x the derate the Piper rule uses (the derate is ASSUMED, assign.py)
        tau_limit=C.tau_limit(),                                      # robots/nero_arm/config.py tau_limit(): MJCF forcerange (USER 11-05)
        gripper_force_n=float(C.claw_default()),                      # robots/nero_arm/config.py claw_default() = NUT_FORCE_N (MODEL, a nut force, not a jaw force)
        substeps=int(C.substeps_default()),                           # robots/nero_arm/config.py substeps_default()
        wrist_cam="wrist_rgb",                                        # nyu_gripper.d435i_body_xml
        pad_geoms=tuple(f"finger{k}_col{i}" for k in (1, 2) for i in range(5)),   # nyu_gripper N_JAW_PIECES = 5 collision pieces per jaw
        cup_tray_xy=(0.0, 0.0),                                       # USER 2026-12-09 ("approved for all of those"): tray centre; set_hold's cup_arm_clear_m there = +36 mm (the Piper spot -0.045 would sit -8.8 mm inside the NERO arm)
        tags=dict(nv="MODEL robots/nero_arm/config.py", jaw_open_m="MODEL gripper.jaw_gap_m(0)",
                  payload_kg="MANUAL payload 3 kg (datasheet) x PAYLOAD_DERATE 0.5 (ASSUMED, checks/house/pick/assign.py)",
                  tau_limit="USER 11-05 config.tau_limit()", gripper_force_n="MODEL config.claw_default() (nut force)",
                  substeps="MODEL config.substeps_default()", hold_finger="ASSUMED nero/ik.py FINGER_OPEN"),
    )


def _nero_hold_opening() -> float:
    from world_model.v2.nero import ik as NIK                       # the main NERO hold-pose module (FINGER_OPEN = 0.35, an opening fraction)
    return float(NIK.FINGER_OPEN)


_CACHE: dict = {}


def arm_desc(kind: str | None = None) -> ArmDesc:
    """the row of `kind` (default: config().arms)."""
    k = (config().arms if kind is None else kind)
    if k == "piper":
        return PIPER
    if k == "nero":
        if "nero" not in _CACHE:
            _CACHE["nero"] = _nero()
        return _CACHE["nero"]
    raise ValueError(f"arms={k!r}: expected 'piper' or 'nero'")


def desc_of(m) -> ArmDesc:
    """the row of a compiled model: NERO when it has the NYU gripper nut joint, else Piper."""
    try:
        m.joint("left_arm_gripper_nut")
        return arm_desc("nero")
    except KeyError:
        return PIPER


# ---------------------------------------------------------------------------------------------------------------- scene pieces
def robot_spec(arm: ArmDesc):
    """MjSpec of the robot (YOR body + arms) for the teleop scene (root hung under a mocap body by the caller; lift joints patched by the caller)."""
    from world_model.v2.backends.house import build as B
    if arm.kind == "piper":
        return mujoco.MjSpec.from_string(B.YOR_MJCF.read_text())
    from world_model.v2.robots.nero_arm import build_variant as BV
    # fixed base: the teleop base is the kinematic mocap root (teleop/base.py), no wheels are simulated.  arm_arm_collide=False: patch_collision below does the bits
    return mujoco.MjSpec.from_string(BV.variant_xml(lift=False, gravcomp=False, arm_arm_collide=False))


def patch_collision(arm: ArmDesc, spec):
    """arm / house collision bits on a spec (the same bit scheme for both arms)."""
    if arm.kind == "piper":
        import sim_common as sc
        sc._patch_real_collision_geoms(spec)
    else:
        from world_model.v2.nero import adapters as NA
        NA.patch_collision(spec)


_IKM: dict = {}


def ik_model(arm: ArmDesc):
    """robot-only kinematic model (robot frame) for the pick IK: Piper = the canonical scene (build._ik_model), NERO = the variant compiled alone."""
    from world_model.v2.backends.house import build as B
    if arm.kind == "piper":
        return B._ik_model()
    if "nero" not in _IKM:
        from world_model.v2.robots.nero_arm import build_variant as BV
        _IKM["nero"] = mujoco.MjSpec.from_string(BV.variant_xml(lift=False, gravcomp=False, arm_arm_collide=False)).compile()
    return _IKM["nero"]


def apply_pick_limits(arm: ArmDesc) -> None:
    """the pick assignment rule's jaw opening, per-arm payload and gripper force from the arm row (no-op for Piper: the rule's module values ARE the Piper row)."""
    from world_model.v2.checks.house.pick import assign as A
    if arm.kind == "piper":
        A.reset_limits()                       # the Piper literals (a no-op unless a nero scene set other limits earlier in this process)
        return
    A.set_limits(arm.jaw_open_m, arm.payload_kg, arm.gripper_force_n)


def wrist_cam(arm: ArmDesc, side: str) -> str:
    return arm.wrist_cam_name(side)


# ---------------------------------------------------------------------------------------------------------------- NERO hold / ready poses (SRS analytic IK)
def _target_T(hand, approach, jaw):
    """world pose of the ee_grasp site: z = approach, y = finger-closing axis (the NYU jaws close along gripper_base y), x = y x z."""
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(jaw, float)
    y = y - (y @ z) * z
    y = y / np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    T[:3, 3] = hand
    return T


def nero_candidates(m, d, side, hand_w, approach_w, jaw_w, n_sol=24, psi_step_deg=3.0):
    """in-limit SRS solutions [(q (7,), errs)] for the ee_grasp site at `hand_w` (world), widest joint margin first, kept when > 0.08 rad apart.
    The arm base pose is read from `d` (the mocap root of the teleop rig at its spawn pose)."""
    from world_model.v2.robots.nero_arm import srs_ik as SRS
    arm = SRS.SRSArm(m, side)
    arm.d.qpos[:] = d.qpos
    arm.d.mocap_pos[:] = d.mocap_pos
    arm.d.mocap_quat[:] = d.mocap_quat
    mujoco.mj_kinematics(m, arm.d)
    arm.refresh_base(arm.d)
    T = _target_T(hand_w, approach_w, jaw_w)
    c = [s for s, ex in SRS.enumerate_solutions(arm, T, psi_step_deg=psi_step_deg, jaw_symmetric=True) if ex == 0.0]
    c.sort(key=lambda s: -s.margin)
    sols = []
    for s in c:
        if all(np.abs(s.q - o[0]).max() > 0.08 for o in sols):
            sols.append((np.asarray(s.q, float), dict(margin=float(s.margin))))
        if len(sols) >= n_sol:
            break
    return sols


def nero_solve_near(m, d, side, hand_w, approach_w, jaw_w, seed):
    """the in-limit SRS solution closest to `seed` -> q (7,) or None."""
    from world_model.v2.robots.nero_arm import srs_ik as SRS
    arm = SRS.SRSArm(m, side)
    arm.d.qpos[:] = d.qpos
    arm.d.mocap_pos[:] = d.mocap_pos
    arm.d.mocap_quat[:] = d.mocap_quat
    mujoco.mj_kinematics(m, arm.d)
    arm.refresh_base(arm.d)
    res = SRS.solve_pose(arm, _target_T(hand_w, approach_w, jaw_w), seed=np.asarray(seed, float), jaw_symmetric=True)
    return np.asarray(res.q, float) if isinstance(res, SRS.IKSolution) else None


def min_h_fn(arm: ArmDesc, m):
    """d -> min arm-arm barrier h of the model (NERO proxy spheres); None for Piper."""
    if arm.kind == "piper":
        return None
    from world_model.v2.nero import adapters as NA
    return NA.PairBarriers(m).min_h
