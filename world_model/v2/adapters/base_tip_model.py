"""adapters/base_tip_model.py -- inputs of stack/checks/base_tip for the table-behind tasks, read from the compiled swerve scene.  SIMULATION ONLY.

  mass_model(task)        MODEL: robot bodies (the base's free-joint tree, arms at the hold pose) as point masses at their COMs + the EMPTY
                          object from the ObjectSpec (empty_mass, empty_com), all in the base frame B (rotation centre on the floor, x forward).
                          The contents (mugs + fill, the box block) are NOT in it: the check adds them per contents vertex.
  polygons()              MODEL: inner wheel contact rectangle per segment kind.  Contact point = steer pivot +- off * axle direction (both
                          wheel reversals), steer = 0 / pi for lines, the in-place-turn tangent angle for turns.
  accels(level, source)   "command": robots/yor_base/swerve.LEVELS (ASSUMED caps).  "measured": achieved peaks of the base card (MEASURED, CARD file).
  true_contents(task, w)  the contents of one sim world as a point set (for comparing the row with a sim run).
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import mujoco

from world_model.v2.adapters import contents_specs as CS
from world_model.v2.nero.base import scene as BS
from world_model.v2.robots.yor_base import swerve as SW
from world_model.v2.nero.contents import carry as CA
from world_model.v2.nero.contents import objects as OB
from world_model.v2.stack import tasks as TK
from world_model.v2.stack.checks.base_tip import Accel, MassModel, Polygon

CARD = Path(__file__).resolve().parents[1] / "nero/results/base_card_G0c_2026-11-22/CARD.json"
UNLOADED_CARD = Path(__file__).resolve().parents[1] / "nero/results/base_card_unloaded_2026-11-22/CARD.json"      # written by nero/base/end_error_card.py (owner installs it)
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


def _frame(m, d):
    """(R0 world->B rotation (B axes in world), origin in world) of the base frame at the XML pose; and the SwerveBase."""
    sb = SW.SwerveBase(m, d)
    c, fz = BS.base_geometry()
    yaw = sb._yaw0
    R0 = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    return R0, np.array([c[0], c[1], fz]), sb


def _build(task: str, world, q=None, with_object=True):
    w = CS.build_world(task) if world is None else world
    ep = _episode(w, q)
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
        labels = dict(mass_model=f"MODEL: {len(bodies)} robot bodies of the base tree at the hold pose (scene of task {task}) + the empty object from the "
                                 f"ObjectSpec ({spec.empty_mass} kg); contents per vertex", robot_mass=round(sum(ms[:-1]), 3))
    else:                                                          # 11-20 B5: the unloaded travel before the grasp: the object stands on counter 1, it is not on the robot
        labels = dict(mass_model=f"MODEL: {len(bodies)} robot bodies of the base tree at the arm pose {'given' if q is not None else 'of the hold'} (scene of task {task}); no object (it stays on counter 1)",
                      robot_mass=round(sum(ms), 3), unloaded=True)
    return MassModel(np.array(ms), np.array(ps), Ro, po, labels), sb


@functools.lru_cache(maxsize=8)
def _model_cached(task: str):
    return _build(task, None)


def mass_model(task: str, world=None, q=None, with_object=True) -> MassModel:
    """task: a table-behind task (tray6_behind | box_behind) or its fixed-base twin; world None = the task's default world.
    q (11-20 B5, default None): {side: q (7,)} the arm pose of the model (None = the hold pose of the world).  with_object=False: the UNLOADED travel (the pre-grasp drive: the object stays on its
    support) = the robot bodies only; the model has no object mass, `MassModel.obj_*` is still the object frame (unused by a zero contents)."""
    if CS.is_set_world(world):
        raise ValueError("mass_model of a set world: use mass_models(task, world) (one MassModel per crate-size vertex, M4)")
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
    return json.loads(CARD.read_text())


def accels(level: str, source: str = "measured") -> dict:
    from world_model.v2.envs.table_behind import base_episode as SM
    v, a, w, al = SM.LEVELS[level]
    if source == "command":
        src = f"robots/yor_base/swerve.LEVELS[{level}] (ASSUMED caps)"
        return dict(line=Accel(a_lin=a, source="command", src=src), turn=Accel(alpha=al, w=w, source="command", src=src))
    c = card()["levels"][level]
    src = f"MEASURED {CARD.name}: max over n={c['n']} G0 runs ({c['filter']})"
    return dict(line=Accel(a_lin=c["a_lin"], source="measured", src=src, n=c["n"]),
                turn=Accel(alpha=c["alpha"], w=w, source="measured", src=src + "; w = command", n=c["n"]))


def unloaded_card(path=None):
    """json of the UNLOADED base card (nero/base/end_error_card.py, per arms / per level) or None (missing / unreadable).  Not cached: tests write tmp cards."""
    try:
        c = json.loads(Path(path or UNLOADED_CARD).read_text())
        return c if isinstance(c, dict) else None
    except (OSError, ValueError):
        return None


def _unloaded_entry(level, arms, path=None):
    c = unloaded_card(path)
    try:
        return c, c["arms"][arms]["per_level"][level]
    except (KeyError, TypeError):
        return c, None


def accels_unloaded(level: str, arms: str, path=None):
    """MEASURED acceleration box of the UNLOADED base (arms = "tucked" | "pregrasp"; max over the card's runs and stops at `level`) -> dict(line=Accel, turn=Accel) like accels(), or None when the card
    has no valid entry (missing file, arms / level absent, a_lin or alpha not finite and > 0): the caller's row is then MISSING, never a substitute."""
    from world_model.v2.envs.table_behind import base_episode as SM
    c, e = _unloaded_entry(level, arms, path)
    if e is None:
        return None
    try:
        a_lin, alpha = float(e["a_lin"]), float(e["alpha"])
        n, ns = int(e["n"]), int(e.get("n_stops", 0))
    except (KeyError, TypeError, ValueError):
        return None
    if not (np.isfinite(a_lin) and np.isfinite(alpha) and a_lin > 0.0 and alpha > 0.0):
        return None
    nm = Path(path or UNLOADED_CARD).name
    src = f"MEASURED {nm} arms={arms}: max over n={n} runs + {ns} stops ({c.get('filter', 'filter not stated')})"
    return dict(line=Accel(a_lin=a_lin, source="measured", src=src, n=n),
                turn=Accel(alpha=alpha, w=SM.LEVELS[level][2], source="measured", src=src + "; w = command", n=n))


def unloaded_stop_card(level: str, arms: str, path=None):
    """the unloaded stop fields of `arms` at `level` through rule1_contents.base_stop_card (same validation as the loaded stop card) or None.  No row consumes it yet (pre-grasp stop row deferred)."""
    from world_model.v2.adapters import rule1_contents as RC
    c = unloaded_card(path)
    try:
        a = c["arms"][arms]
        return RC.base_stop_card(card=dict(levels=a["levels"], per_level=a["per_level"], src=c.get("src"), n=sum(int(v.get("n_stops", 0)) for v in a["per_level"].values())), level=level)
    except (KeyError, TypeError, AttributeError, ValueError):
        return None


def pick_level(task: str, spec, levels=("L1", "L2", "L3"), source: str = "measured", world=None):
    """admission's base level for a table-behind task: the highest level whose tip row passes on spec.contents (Theta_t); None = refuse.
    Set world (GeomWorld): the row must pass at every crate-size vertex (contents_specs.size_vertices, M4); the worst vertex is the level's row."""
    from world_model.v2.stack.checks import base_tip as T
    if CS.is_set_world(world):
        sv = CS.size_vertices(world)
        shifts = OB.com_shifts(CS.com_offset_hw(world))                  # G2b: x the corners of the crate-pose COM box (one corner, zero shift, when the set has no pose half-width)
        per, labs = [], []
        for l, w in sv:
            mm0, c0 = mass_model(task, w), CS.contents_at(spec.contents, w)      # the robot is built once per size vertex; only the object's COM moves with the corner
            for cl, sh in shifts:
                cont = c0 if not np.any(sh) else OB.Contents(c0.m_lo, c0.m_hi, np.asarray(c0.P, float) + sh, dict(c0.labels))
                per.append(T.pick_level(shift_mass_model(mm0, sh), cont, polygons(task), {L: accels(L, source) for L in levels}))
                labs.append(l if len(shifts) == 1 else f"{l}|{cl}")
        rows = {L: set_tip_row([p[1][L] for p in per], labs) for L in levels}
        return max((L for L in levels if rows[L].ok), key=levels.index, default=None), rows
    return T.pick_level(mass_model(task, world), spec.contents, polygons(task), {L: accels(L, source) for L in levels})


def true_contents(task: str, world):
    """the contents of `world` as a one-point Contents (true mass, true COM in the object frame): sim truth, for comparisons only."""
    from world_model.v2.nero.contents import scenes as SC
    ep = _episode(world)
    t = SC.object_truth(ep.m, ep.d)
    return OB.Contents(t["contents_mass"], t["contents_mass"], np.asarray(t["contents_com"], float)[None, :], labels=dict(m="sim truth", P="sim truth"))
