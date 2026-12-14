"""backends/carry/carry_cert.py -- static admission of an HPP carry plan per contents cell, and the worlds and seeds of the carry tasks.  SIMULATION ONLY.

The robot's belief about the hidden contents is a CELL: a contents-mass interval x the full COM set (placement unknown).
  tray{n}   n mugs visible (ASSUMED), fill per mug in TRAY_FILL_CELLS, mugs anywhere inside the rim
  box       contents mass in [0.5, 1.0], ..., [4.5, 5.0] kg, COM anywhere in the interior
STATIC rows (exact under MODEL at each path sample; corner checks over the cell's contents vertices x the acceleration box; guarantee `sampled`):
  torque_payload   ARM-SIDE envelope u* (joint torque, arm vertical load vs the payload rating) of the COMMANDED lever split (carry.LeverCtl) at the plan's path samples, <= U_ADMIT
  support_dest     the total COM over the destination support (object footprint x support top) for every vertex
  open_content     tray: planned peak acceleration <= the quasi-static spill limit at the fullest fill of the cell
Action (ASSUMED rule, user-confirmed 11-02): two arms at a_nom; else two arms slowed to a*; else refuse.  No claw rows (USER 11-02).

    python -m world_model.v2.backends.carry.carry_cert --tasks box_stand --cmd 0.1 --hpp-dir DIR        (the static rows of the default world, per cell)
"""
from __future__ import annotations

import argparse

import numpy as np

from world_model.v2.robots.nero_arm import config as C
from world_model.v2.core import tasks as TK
from world_model.v2.core import registry as RG
from world_model.v2.backends.carry import carry as CR
from world_model.v2.core.worlds import objects as OB
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.backends.carry import thresholds as TH

TRAY_FILL_CELLS = ((0.0, 0.05), (0.05, 0.125), (0.125, 0.25))   # kg per mug, ASSUMED cell split
BOX_CELLS = tuple((float(round(a, 2)), float(round(a + 0.5, 2))) for a in np.arange(0.5, 5.0, 0.5))
POT_CELLS = ((0.02, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 1.25), (1.25, 1.5))   # ASSUMED cell split of the THETA mass box 0.02..1.5 kg (kg of puck)
N_PER_MOVE = 6
A_MIN = 0.05                                            # m/s^2, ASSUMED: slower than this = refuse (the task stalls)


def plan_key(task):
    """which carry.PLANS entry / support applies: "tray" (tray2/4/6) | "pot" | "box"."""
    return "tray" if task.startswith("tray") else ("pot" if task == "pot" else "box")


def world_default(task):
    """the default world of a task (the static admission's)."""
    k = plan_key(task)
    return SC.TrayWorld(n_cups=int(task[4:])) if k == "tray" else (SC.PotWorld() if k == "pot" else SC.BoxWorld())


def hpp_path(task, world, cmd, out_dir=None, a_plan=None, timeout_s=None):
    """the HPP plan of `task` in the SIM world `world` (the task's own goal: planners/hpp_planner.HPPPlanner.plan) and its static-row samples -> (PathSamples, Backend, BimanualPlan) for static_cell(..., hpp=(ps, be)).
    cmd: the base command (core/base_box.CARD_GRID; no default).  Raises PlanRefused with the planner's name (hpp_no_path | missing_card | hpp_error | ...); a scene the HPP export does not cover yet is a
    PlanRefused(reason="hpp_unsupported_scene"), never a bare exception."""
    import types

    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.core.types import PlanRefused, SkillCall
    HPL = RG.planner_module("hpp")                                  # planners/hpp_planner (backends/ may not import planners/: the registry names it)
    args = dict(cmd=cmd, task=task, **({} if out_dir is None else dict(out_dir=str(out_dir))), **({} if a_plan is None else dict(a_plan=a_plan)), **({} if timeout_s is None else dict(timeout_s=timeout_s)))
    try:
        plan = HPL.HPPPlanner().plan(world, SkillCall("carry_task", args), types.SimpleNamespace(episode=types.SimpleNamespace(world=world)))
    except PlanRefused:
        raise
    except (ValueError, KeyError, NotImplementedError, AttributeError) as e:
        raise PlanRefused(f"hpp: the problem of task {task!r} could not be built ({type(e).__name__}: {str(e)[:300]})", reason="hpp_unsupported_scene", detail=repr(e)[:600]) from e
    sol = HPL.run(plan.provenance["problem"])                       # the cache of the solve just made (planners/hpp_planner.run)
    ps, be = HS.plan_samples(sol, world, plan.segments)
    return ps, be, plan


def cells(task):
    if task == "pot":
        return [(c, ) for c in POT_CELLS]
    return [(f, ) for f in TRAY_FILL_CELLS] if task.startswith("tray") else [(c, ) for c in BOX_CELLS]


def cell_spec(task, cell, world=None):
    if task == "pot":
        return SC.pot_spec(*cell)
    if task.startswith("tray"):
        n = int(task[4:])
        sp = OB.coffee_tray(n)
        lo, hi = cell
        sp.contents = OB.Contents(n * (OB.CUP["empty"] + lo), n * (OB.CUP["empty"] + hi), sp.contents.P, sp.contents.labels)
        D, H = OB.CUP["D"], OB.CUP["H"]
        h_fill = SC.CUP_BOT + hi / (SC.WATER * np.pi * SC.CUP_RIN ** 2)          # fullest fill of the cell (scenes.py geometry)
        sp.open_limits = [OB.OpenLimit("cup_spill", OB.cup_spill_limit(D, H, h_fill), "a_max = g 2 (H - h) / D, fullest fill of the cell")]
        return sp
    if world is not None and getattr(world, "box_outer", None) is None:
        raise ValueError(f"task {task!r}: world {type(world).__name__} has no box_outer (the box spec needs the drawn crate; no nominal stand-in)")
    sp = OB.boxed(*cell, outer=None if world is None else world.box_outer)      # world None = the nominal crate (task default scene)
    return sp


def support_row(task, spec, contents, world, disp=None):
    """total COM over the destination support for every contents vertex (linear in pi -> exact).  disp: object displacement start -> goal [m] (default: sum of PLANS)."""
    from world_model.v2.core import tasks as TK
    td = TK.TASKS.get(task)
    o_ref = TH.o_ref(world)                        # 11-19: the run world's object reference point (the nominal one at the nominal world)
    if td is not None and td.base:                 # table-behind task (11-09): the goal support (counter2) of the swerve scene; dest = the goal xy (MODEL: scene.place_pose_xy)
        from world_model.v2.backends import base_route as BR
        be = BR.default_backend()
        sup = be.supports(world)[td.goal_support]
        dest = np.array([*be.goal(world)["goal_xy"], o_ref[2]], float)
        geo = be.support_geo(world, td.goal_support)                     # the ORIENTED goal support (its yaw) and the object's goal yaw
        from world_model.v2.checks import support as SUP
        r = SUP.support_row(td, dest[:2], sup["x"], sup["y"], spec.empty_mass, spec.empty_com, contents, geo=geo)
        # the yawed support is checked as its own rectangle (its axis-aligned bounding box overstated the margin: safety-math review 2026-12-03)
        return dict(ok=bool(r.ok), margin_m=None if r.margin is None else round(float(r.margin), 4), worst=r.worst, support=sup, oriented_geo=geo,
                    guarantee="proof under MODEL (checks/support.support_row on the oriented support; rigid object on a flat support: at rest iff "
                              "the total COM is over the contact rectangle; placement at the nominal destination, placement error NOT covered)")
    else:
        yaw = float(getattr(world, "obj_yaw", 0.0) or 0.0)
        tops = SC.support_tops(world)
        sup = tops["shelf"] if plan_key(task) == "box" else tops["counter"]
        dest = o_ref + (sum(np.asarray(dl, float) for _, dl in CR.plan_moves(plan_key(task))) if disp is None else np.asarray(disp, float))
    disc = None
    if task == "pot":     # MODEL: the pot's contact is its bottom disc, radius R + t (pan/scene.py:102, cylinder geom "pan_bottom")
        r_c = SC.PS.ASSUMED["pan_radius"] + SC.PS.ASSUMED["pan_wall_t"]
        hx = hy = r_c       # bounding square of the disc; the disc test below is the binding one
        disc = r_c
    else:
        hx, hy = (OB.TRAY["lx"] / 2, OB.TRAY["ly"] / 2) if task.startswith("tray") else ((world.box_outer[0] / 2, world.box_outer[1] / 2) if hasattr(world, "box_outer") else (OB.BOX["lx"] / 2, OB.BOX["ly"] / 2))
    x0, x1 = max(dest[0] - hx, sup["x"][0]), min(dest[0] + hx, sup["x"][1])
    y0, y1 = max(dest[1] - hy, sup["y"][0]), min(dest[1] + hy, sup["y"][1])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    worst, worst_v = np.inf, None
    for pi in contents.pi_vertices():
        M = spec.empty_mass + pi[0]
        off = (spec.empty_mass * spec.empty_com[:2] + pi[1:3]) / M      # object frame: turns with the object (USER 2026-12-02 "rotate with the content's COM")
        c = dest[:2] + R @ off
        # contact = support top ∩ object footprint: the support faces in the world, the object faces in the object's own frame (= the old
        # axis-aligned intersection at yaw 0)
        marg = min(c[0] - sup["x"][0], sup["x"][1] - c[0], c[1] - sup["y"][0], sup["y"][1] - c[1], hx - abs(off[0]), hy - abs(off[1]))
        if disc is not None:    # COM over (disc ∩ support top).  The test ||M (c - dest)|| <= disc M is convex in pi, so its worst case over the contents polytope is at a vertex: exact
            marg = min(marg, disc - float(np.linalg.norm(c - dest[:2])))
        if marg < worst or marg != marg:
            worst, worst_v = marg, dict(m=round(float(pi[0]), 3), c=(pi[1:4] / max(pi[0], 1e-9)).round(4).tolist())
    return dict(ok=bool(worst >= 0.0), margin_m=round(float(worst), 4), worst=worst_v, support=sup, region=[[x0, x1], [y0, y1]],
                **({} if disc is None else dict(disc=dict(centre=[round(float(v), 4) for v in dest[:2]], radius=round(float(disc), 4)))),
                guarantee="proof under MODEL (rigid object on a flat support: at rest iff the total COM is over the contact "
                          "rectangle (pot: bottom disc); placement at the nominal destination, placement error NOT covered)")


def static_cell(task, cell, world, spec=None, hpp=None):
    """Arm-side rows of an HPP plan (no claw rows), on the contents interval of `spec` (default: the cell's).
    hpp: (PathSamples, Backend) of the plan (hpp_static.plan_samples; hpp_path below makes one).  `world` is a SIM world (the planning point world of a set).
    Rows covered / not covered: hpp_static.ROWS_COVERED / ROWS_NOT_COVERED."""
    if hpp is None:
        raise ValueError("static_cell needs the plan's samples: static_cell(..., hpp=(PathSamples, Backend)) from backends/hpp_static.plan_samples (an HPP plan is made per world, runs/carry/geom_loop)")
    from world_model.v2.backends import hpp_static as HS
    spec = cell_spec(task, cell, world) if spec is None else spec
    ps, be = hpp
    out = HS.admit(task, world, spec.contents.m_lo, spec.contents.m_hi, ps, be)
    out["hpp"] = dict(rows_covered=list(HS.ROWS_COVERED), rows_not_covered=list(HS.ROWS_NOT_COVERED))
    return out


def sample_pot_world(cell, rng):
    """THETA draws (pan/theta.py): mass uniform on the cell (ASSUMED box), (c_r, c_phi) uniform (MODEL: uniform over the C_R disc), lid_mu_scale uniform (ASSUMED);
    handle length fixed (POT_HANDLE_LEN ASSUMED).  dx, dy, yaw and mu_scale (start-pose / global friction) are NOT sampled (mu_scale stays 1.0)."""
    from world_model.v2.checks.pan.theta import THETA, world_from_theta
    th = dict(dx=0.0, dy=0.0, yaw_deg=0.0, mu_scale=1.0, handle_len=SC.POT_HANDLE_LEN, mass=float(rng.uniform(*cell)),
              c_r=float(rng.uniform(*THETA["c_r"][:2])), c_phi=float(rng.uniform(*THETA["c_phi"][:2])),
              lid_mu_scale=float(rng.uniform(*THETA["lid_mu_scale"][:2])))
    wd = world_from_theta(th)
    return SC.PotWorld(handle_len=wd["handle_len"], puck_kg=wd["hidden_mass"], puck_uw=tuple(wd["placement"]), lid_mu_scale=wd["perturb"]["lid_mu_scale"])


def sample_world(task, cell, rng, world=None):
    if task == "pot":
        return sample_pot_world(cell, rng)
    if task.startswith("tray"):
        n = int(task[4:])
        w = SC.sample_tray_world(n, rng, fill_max=cell[1])
        f = rng.uniform(cell[0], cell[1], n)
        w.fills_kg = [float(x) for x in f]
        return w
    b0 = SC.BoxWorld() if world is None else world                    # world: the crate whose interior the contents must lie in (drawn geometry); None = the nominal crate
    hx = b0.box_outer[0] / 2 - b0.wall_t - 0.04
    hy = b0.box_outer[1] / 2 - b0.wall_t - 0.06
    return SC.BoxWorld(contents_kg=float(rng.uniform(*cell)), contents_xy=(float(rng.uniform(-hx, hx)), float(rng.uniform(-hy, hy))))


def _trial(args):
    task, cell, i, seed, a, m_hat, fc, *rest = args
    ws = rest[0] if rest else None
    rng = np.random.default_rng(seed)
    w = sample_world(task, cell, rng)
    try:
        r = CR.world_trial(w, f"{task}_{cell[0]}_{i}", a_plan=a, m_hat=m_hat, fric_comp=fc, weld_solref=ws)
    except Exception as e:                                  # a crash is reported, never silently dropped
        r = dict(tag=f"{task}_{cell[0]}_{i}", error=repr(e), theta=CR._theta(w), segments=[])
    r["cell"], r["seed"] = list(cell), seed
    return task, tuple(cell), r


WELD_STIFF = C.WELD_STIFF    # weld solref [s, dampratio]: 4 ms (>= 2 x the 1 ms physics step); MuJoCo default 0.02 s bends 2-3 deg (11-03: one source, config)


TASK_ID = TK.seed_ids()          # task name -> TaskDef.seed_id (seeds the world draws); a mutable copy: envs/coffee adds its own


def cell_seed(task, cell, i):
    """world seed fixed by (task, cell, index) -- NOT by which cells a rule admits -- so two rules sample the same worlds in a cell."""
    return int(np.random.SeedSequence([TASK_ID[task], int(round(1000 * cell[0])), int(round(1000 * cell[1])), i]).generate_state(1)[0])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", required=True, help="comma list of task names")
    ap.add_argument("--cmd", type=float, required=True, help="the base command the plan is made at (core/base_box.CARD_GRID)")
    ap.add_argument("--hpp-dir", required=True, help="the HPP problem / cache directory")
    a = ap.parse_args(argv)
    for task in a.tasks.split(","):
        world0 = world_default(task)
        ps, be, _plan = hpp_path(task, world0, a.cmd, out_dir=a.hpp_dir)
        for (cell,) in cells(task):
            st = static_cell(task, cell, world0, hpp=(ps, be))
            print(task, cell, st["action"], st["a_admit"], "u_nom", st["u_nom"], flush=True)


if __name__ == "__main__":
    main()
