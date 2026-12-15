"""backends/base_tip_model.py -- inputs of checks/base_tip for the table-behind tasks, read from the compiled swerve scene.  SIMULATION ONLY.

  mass_model(task)        MODEL: robot bodies (the base's free-joint tree, arms at the hold pose) as point masses at their COMs + the EMPTY
                          object from the ObjectSpec (empty_mass, empty_com), all in the base frame B (rotation centre on the floor, x forward).
                          The contents (mugs + fill, the box block) are NOT in it: the check adds them per contents vertex.
  polygons()              MODEL: inner wheel contact rectangle per segment kind.  Contact point = steer pivot +- off * axle direction (both
                          wheel reversals), steer = 0 / pi for lines, the in-place-turn tangent angle for turns.
  accels(cmd, source)     "command": core/base_box.box_of(cmd) (ASSUMED caps).  "measured": joint achieved peaks of the MPC base card (MEASURED, core/results.BASE_ACCEL_CARD).
  true_contents(task, w)  the contents of one sim world as a point set (for comparing the row with a sim run).
"""
from __future__ import annotations

import dataclasses
import functools
import json
import types
from pathlib import Path

import numpy as np
import mujoco

from world_model.v2.backends import contents_specs as CS
from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.backends.carry import carry as CA
from world_model.v2.core.worlds import objects as OB
from world_model.v2.robots.yor_base import swerve as SW
from world_model.v2.core import base_box as BX
from world_model.v2.core import results as R
from world_model.v2.core import tasks as TK
from world_model.v2.core.card import read_card
from world_model.v2.checks.base_tip import Accel, MassModel, Polygon

KINDS = ("line", "turn")
BASE_TIP_SET_ALLOWANCE_M = 0.002    # ASSUMED (user 11-20): covers the measured max gap 1.704 mm, M4 n=200 x 8 worlds; subtracted from the SET base_tip margin (vertex minimum) only, never from the truth backend
BASE_TIP_SET_ALLOWANCE_TAG = "ASSUMED (user 11-20): 2 mm covers the measured max gap 1.704 mm (worst vertex above the worst random member), M4 n=200 x 8 worlds; guarantee stays sampled"


def set_tip_row(rows, labels):
    """the base_tip row of a crate-size SET: worst_row over the vertices, minus BASE_TIP_SET_ALLOWANCE_M (the margin jumps ~1 mm along the size line, no grid bounds it)."""
    return CS.worst_row(rows, labels, allowance=BASE_TIP_SET_ALLOWANCE_M, allowance_tag=BASE_TIP_SET_ALLOWANCE_TAG)


def _kind(task):
    return TK.task(task).kind


def _episode(world, q=None):
    """q (11-20 B5): {side: q (7,)} arm pose to build the episode at (no hold solve: the grasp need not be reachable at the scene pose); None = the hold pose of the world."""
    with BS.use_swerve_scene(second_table=True, base="swerve"):
        return CA.CarryEpisode(world) if q is None else CA.CarryEpisode(world, hold_q=q, start="free")


@dataclasses.dataclass(frozen=True)
class HeldPose:
    """one configuration of a plan while the base carries the object (backends/hpp_static.held_poses).  key: its name in the rows; q {side: (7,)} the planned arm joints;
    R (3, 3) the object's axes relative to the base (= its world axes when the base stands at the XML pose, heading 0)."""
    key: str
    q: dict
    R: np.ndarray


def held_scenes(world, poses):
    """[(key, scene)] the swerve scene of the sim world `world` at each HeldPose; scene has .m and .d like an episode.  The base stays at the XML pose (the rows use base-frame quantities only), the arms are
    at pose.q and the object hangs in the claws: its reference point is the midpoint of the two claw TCPs minus the tab height world.grasp_z along the object's z axis (MODEL: rigid weld, symmetric tabs).
    No hold solve: the object need not be reachable from the XML base pose.  Raises ValueError when the world moves the base off the XML pose (base_dpose): the rows take the XML base frame."""
    if np.any(np.asarray(getattr(world, "base_dpose", None) or (0.0, 0.0, 0.0), float)):
        raise ValueError(f"held_scenes: the world's base is off the XML pose (base_dpose {world.base_dpose}): the base frame of the rows would be wrong")
    from world_model.v2.nero import adapters as A
    sides = ("left", "right")
    with BS.use_swerve_scene(second_table=True, base="swerve"):
        ep = CA.CarryEpisode(world, hold_q=poses[0].q, start="free", claw_open=CA.HOLD_FINGER)
    m, out = ep.m, []
    ob = m.body("obj").id
    j = int(m.body_jntadr[ob])
    if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("held_scenes: the object has no free joint")
    a = int(m.jnt_qposadr[j])
    for p in poses:
        d = mujoco.MjData(m)
        d.qpos[:] = ep.d.qpos
        for s in sides:
            d.qpos[A.arm_addrs(m, s)[0]] = np.asarray(p.q[s], float)
        mujoco.mj_kinematics(m, d)
        R = np.asarray(p.R, float)
        mid = 0.5 * sum(d.site_xpos[m.site(f"{s}_arm_ee_grasp").id] for s in sides)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.ravel())
        d.qpos[a:a + 3] = mid - R @ np.array([0.0, 0.0, float(world.grasp_z)])
        d.qpos[a + 3:a + 7] = quat
        mujoco.mj_forward(m, d)
        out.append((p.key, types.SimpleNamespace(m=m, d=d)))
    return out


def _frame(m, d):
    """(R0 world->B rotation (B axes in world), origin in world) of the base frame at the XML pose; and the SwerveBase."""
    sb = SW.SwerveBase(m, d)
    c, fz = BS.base_geometry()
    yaw = sb._yaw0
    R0 = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    return R0, np.array([c[0], c[1], fz]), sb


def _build(task: str, world, q=None, with_object=True, scene=None):
    """scene: one of held_scenes(world, poses) (a planned configuration); None = the hold pose of the world, or the arms at q."""
    w = CS.build_world(task) if world is None else world
    ep = _episode(w, q) if scene is None else scene
    m, d = ep.m, ep.d
    mujoco.mj_forward(m, d)
    R0, o, sb = _frame(m, d)
    toB = lambda p: R0.T @ (np.asarray(p) - o)
    root = m.body_rootid[m.body("base").id]
    bodies = [b for b in range(1, m.nbody) if m.body_rootid[b] == root and m.body_mass[b] > 0]
    ms = [float(m.body_mass[b]) for b in bodies]
    ps = [toB(d.xipos[b]) for b in bodies]
    ob = m.body("obj").id
    Ro = R0.T @ d.xmat[ob].reshape(3, 3)
    po = toB(d.site_xpos[m.site("obj_ref").id])
    spec = CS.spec_from_cell(task, *TK.prior_box(task), world=w)      # contents from the PRIOR box; the empty object / crate size from the world
    if with_object:
        ms.append(float(spec.empty_mass))
        ps.append(Ro @ np.asarray(spec.empty_com, float) + po)
        labels = dict(mass_model=f"MODEL: {len(bodies)} robot bodies of the base tree at {'the hold pose' if scene is None else 'a planned carry configuration'} (scene of task {task}) + the empty object from the "
                                 f"ObjectSpec ({spec.empty_mass} kg); contents per vertex", robot_mass=round(sum(ms[:-1]), 3))
    else:                                                          # 11-20 B5: the unloaded travel before the grasp: the object stands on counter 1, it is not on the robot
        labels = dict(mass_model=f"MODEL: {len(bodies)} robot bodies of the base tree at the arm pose {'given' if q is not None else 'of the hold'} (scene of task {task}); no object (it stays on counter 1)",
                      robot_mass=round(sum(ms), 3), unloaded=True)
    return MassModel(np.array(ms), np.array(ps), Ro, po, labels), sb


@functools.lru_cache(maxsize=8)
def _model_cached(task: str):
    return _build(task, None)


def mass_model(task: str, world=None, q=None, with_object=True, scene=None) -> MassModel:
    """task: a table-behind task (tray6_behind | box_behind) or its fixed-base twin; world None = the task's default world.
    q (11-20 B5, default None): {side: q (7,)} the arm pose of the model (None = the hold pose of the world).  with_object=False: the UNLOADED travel (the pre-grasp drive: the object stays on its
    support) = the robot bodies only; the model has no object mass, `MassModel.obj_*` is still the object frame (unused by a zero contents).
    scene: one of held_scenes(world, poses): the robot and the object at a planned carry configuration."""
    if CS.is_set_world(world):
        raise ValueError("mass_model of a set world: use mass_models(task, world) (one MassModel per crate-size vertex, M4)")
    if scene is not None:
        return _build(task, world, scene=scene)[0]
    if q is None and with_object:
        return _model_cached(task)[0] if world is None else _build(task, world)[0]
    return _build(task, world, q, with_object)[0]


def mass_models(task: str, world=None):
    """[(label, MassModel)] one per crate-size vertex (contents_specs.size_vertices).  Truth backend: [("truth", mass_model(task, world))] = today's model, the same object."""
    return [(l, mass_model(task, w)) for l, w in CS.size_vertices(world)]


def shift_mass_model(mm: MassModel, shift) -> MassModel:
    """G2b: the model with the EMPTY object's COM (the last row of `mm`, with_object=True) moved by `shift` (object frame): the object sits `shift` from where the claws expect it.  The robot rows
    are unchanged.  A zero shift returns `mm` itself (truth runs unchanged).  The ZMP of a fixed acceleration box is affine in the point positions, so the worst over the corners of a COM box is exact."""
    shift = np.asarray(shift, float).reshape(3)
    if not np.any(shift):
        return mm
    p = np.array(mm.p, float)
    p[-1] = p[-1] + np.asarray(mm.obj_R, float) @ shift
    return MassModel(np.array(mm.m), p, mm.obj_R, mm.obj_p, dict(mm.labels, com_shift=[round(float(v), 6) for v in shift]))


def polygons(task: str = "box_behind") -> dict:
    sb = _model_cached(task)[1]
    out = {}
    for kind in KINDS:
        pts = []
        for i in range(4):
            rx, ry = sb.r[i]
            th = 0.0 if kind == "line" else float(np.arctan2(rx, -ry))     # turn: wheel rolls along the tangent of the pivot circle
            ax = np.array([-np.sin(th), np.cos(th)])                       # axle direction at this steer angle
            pts.append([np.array([rx, ry]) + s * sb.off[i] * ax for s in (1.0, -1.0)])     # both reversals (steer th / th + pi)
        x_hi = min(min(p[0] for p in pp) for pp, (rx, _) in zip(pts, sb.r) if rx > 0)
        x_lo = max(max(p[0] for p in pp) for pp, (rx, _) in zip(pts, sb.r) if rx < 0)
        y_hi = min(min(p[1] for p in pp) for pp, (_, ry) in zip(pts, sb.r) if ry > 0)
        y_lo = max(max(p[1] for p in pp) for pp, (_, ry) in zip(pts, sb.r) if ry < 0)
        out[kind] = Polygon(float(x_lo), float(x_hi), float(y_lo), float(y_hi))
    return out


@functools.lru_cache(maxsize=1)
def card():
    """the BASE_ACCEL_CARD json (core/results.py): per command of core/base_box.CARD_GRID the joint achieved base acceleration peaks per segment kind."""
    if R.BASE_ACCEL_CARD is None:
        return {}
    try:
        c = read_card(R.BASE_ACCEL_CARD)
    except (OSError, ValueError):
        return {}
    return c if isinstance(c, dict) else {}


def card_commands() -> tuple:
    """the commands of the card, sorted; no card -> core/base_box.CARD_GRID (every row then MISSING: refuse)."""
    c = card().get("commands") or {}
    return tuple(sorted(float(x) for x in c)) if c else tuple(BX.CARD_GRID)


def usable_commands() -> tuple:
    """the card commands whose entry is usable (PREREG pass rule of the card), sorted; no card -> ()."""
    from world_model.v2.core.card import usable_commands as _usable
    return _usable(card())


def accels(cmd: float, source: str = "measured"):
    """dict(line=Accel, turn=Accel) at command `cmd`, or None (source "measured": card entry missing, not usable, or a value not finite -> the caller's row is MISSING).
    "command": both kinds carry the whole command box (a, alpha, w): the MPC commands all three at once (joint rows), ASSUMED caps.
    "measured": the joint achieved peaks of the card entry per kind (MEASURED, max over the entry's n runs)."""
    if source == "command":
        b = BX.box_of(cmd)
        src = f"core/base_box.box_of({cmd:g}) (ASSUMED caps)"
        return {k: Accel(a_lin=b.a, alpha=b.alpha, w=b.w, source="command", src=src) for k in KINDS}
    c = card()
    e = c.get("commands", {}).get(f"{cmd:g}")
    if not isinstance(e, dict) or e.get("usable") is not True:
        return None
    try:
        n = int(e["n"])
        out = {}
        for k in KINDS:
            j = e["joint"][k]
            a_lin, alpha, w = float(j["a_lin"]), float(j["alpha"]), float(j["w"])
            if not all(np.isfinite(x) for x in (a_lin, alpha, w)):
                return None
            out[k] = Accel(a_lin=a_lin, alpha=alpha, w=w, source="measured", n=n,
                           src=f"MEASURED {Path(R.BASE_ACCEL_CARD).parent.name}: max over n={n} MPC G0 runs at command {cmd:g} ({c.get('filter', 'filter not stated')})")
        return out
    except (KeyError, TypeError, ValueError):
        return None


def unloaded_card(path=None):
    """json of the UNLOADED base card (per arms / per command) or None (no card path, missing, unreadable).  Not cached: tests write tmp cards."""
    path = path or R.BASE_UNLOADED_CARD
    if path is None:
        return None
    try:
        c = read_card(path)
        return c if isinstance(c, dict) else None
    except (OSError, ValueError):
        return None


def _unloaded_entry(cmd, arms, path=None):
    c = unloaded_card(path)
    try:
        return c, c["arms"][arms]["per_cmd"][f"{cmd:g}"]
    except (KeyError, TypeError):
        return c, None


def accels_unloaded(cmd: float, arms: str, path=None):
    """MEASURED acceleration box of the UNLOADED base (arms = "tucked" | "pregrasp"; max over the card's runs and stops at command `cmd`) -> dict(line=Accel, turn=Accel) like accels(), or None when the card
    has no valid entry (no card path, missing file, arms / command absent, a_lin or alpha not finite and > 0): the caller's row is then MISSING, never a substitute.
    Both kinds get the joint box (a_lin, alpha, w) (joint rows, USER 2026-12-03); an entry without w takes w = box_of(cmd).w, the commanded yaw-rate cap."""
    c, e = _unloaded_entry(cmd, arms, path)
    if e is None or e.get("valid", True) is False:      # an entry with errored / refused drives is no measurement
        return None
    try:
        a_lin, alpha = float(e["a_lin"]), float(e["alpha"])
        n, ns = int(e["n"]), int(e.get("n_stops", 0))
        w = float(e["w"]) if "w" in e else None
    except (KeyError, TypeError, ValueError):
        return None
    if not (np.isfinite(a_lin) and np.isfinite(alpha) and a_lin > 0.0 and alpha > 0.0) or (w is not None and not (np.isfinite(w) and w > 0.0)):
        return None
    nm = Path(path or R.BASE_UNLOADED_CARD).name
    src = f"MEASURED {nm} arms={arms}: max over n={n} runs + {ns} stops ({c.get('filter', 'filter not stated')})"
    if w is None:
        w, src = BX.box_of(cmd).w, src + "; w = command"
    return dict(line=Accel(a_lin=a_lin, alpha=alpha, w=w, source="measured", src=src, n=n),
                turn=Accel(a_lin=a_lin, alpha=alpha, w=w, source="measured", src=src, n=n))


def pick_command(task: str, spec, cmds=None, source: str = "measured", world=None):
    """admission's base command for a table-behind task: the highest command whose tip row passes on spec.contents (Theta_t); None = refuse.  cmds None = the card's commands.
    A command without a box (accels None) has a MISSING row.
    Set world (GeomWorld): the row must pass at every crate-size vertex (contents_specs.size_vertices, M4); the worst vertex is the command's row."""
    cmds = tuple(card_commands() if cmds is None else cmds)
    acc = {x: accels(x, source) for x in cmds}
    from world_model.v2.checks import base_tip as T
    if CS.is_set_world(world):
        sv = CS.size_vertices(world)
        shifts = OB.com_shifts(CS.com_offset_hw(world))                  # G2b: x the corners of the crate-pose COM box (one corner, zero shift, when the set has no pose half-width)
        per, labs = [], []
        for l, w in sv:
            mm0, c0 = mass_model(task, w), CS.contents_at(spec.contents, w)      # the robot is built once per size vertex; only the object's COM moves with the corner
            for cl, sh in shifts:
                cont = c0 if not np.any(sh) else OB.Contents(c0.m_lo, c0.m_hi, np.asarray(c0.P, float) + sh, dict(c0.labels))
                per.append(T.pick_command(shift_mass_model(mm0, sh), cont, polygons(task), acc))
                labs.append(l if len(shifts) == 1 else f"{l}|{cl}")
        rows = {x: set_tip_row([p[1][x] for p in per], labs) for x in cmds}
        return max((x for x in cmds if rows[x].ok), key=cmds.index, default=None), rows
    return T.pick_command(mass_model(task, world), spec.contents, polygons(task), acc)


def true_contents(task: str, world):
    """the contents of `world` as a one-point Contents (true mass, true COM in the object frame): sim truth, for comparisons only."""
    from world_model.v2.backends.scenes import contents as SC
    ep = _episode(world)
    t = SC.object_truth(ep.m, ep.d)
    return OB.Contents(t["contents_mass"], t["contents_mass"], np.asarray(t["contents_com"], float)[None, :], labels=dict(m="sim truth", P="sim truth"))
