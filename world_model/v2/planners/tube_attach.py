"""planners/tube_attach.py -- THE one place that attaches the tube to the base-drive parts of a solution (G0 hold bug 2026-12-15: run3_geo refused where hpp_wb_smoke ran, because the two call sites passed different arguments).

planners/hpp_goal_planner.plan_goals (run3_geo) and runs/hpp_wb_smoke --tube 1 both call attach_tubes; neither calls hpp_plan.attach_tube itself.
"""
from __future__ import annotations

import importlib

import numpy as np


def attach_tubes(sol, backend, world, task, box, load_margin=0.0, parts=None, log=None):
    """attach the tube to the base-drive parts of `sol`: the scene `world` the distances are measured in (run3_geo: the set's GROWN sim world, geom_world.grown_world; the smoke runner: the true world), the plan's command box `box` (core/base_box.CommandBox),
    `load_margin` (geom_world.load_margin on a set, else 0: the crate pose spread, subtracted on the pairs with the crate); NO map-error scalar (USER 2026-12-15 "Both"),
    the MEASURED travel deviation e_arm (tube_clearance.arm_deviation), the MEASURED hold error e_hold (tube_clearance.arm_hold: G0 only, P2's planned arms are not still), the run's lever and arm levers
    (tube_clearance.run_geometry) and the error model (tube_clearance.error_model).  -> {part: tube dict}.  log(str) gets one line per part."""
    TC = importlib.import_module("world_model.v2.backends.tube_clearance")
    BX = importlib.import_module("world_model.v2.core.base_box")
    HP = importlib.import_module("world_model.v2.planners.hpp_plan")
    e_arm, _ = TC.arm_deviation()
    clr = float(getattr(backend, "CLEARANCE_MIN", 0.005))
    fn = TC.make_clearance_fn(backend, world, task, load_margin, vertical=(clr + float(e_arm), HP.H_FLOOR))      # the second separating direction u = e_z (base_sweep vertical_ref), valid for any horizontal drift
    out = {}
    for tn in (HP.TUBE_PARTS if parts is None else parts):
        if tn not in sol:
            continue
        geo = TC.run_geometry(backend, world, task, tn, sol[tn])
        e_hold, _ = TC.arm_hold(tn)
        if log:
            log(f"{tn}: run lever rho = {geo['rho']:.3f} m (card R {geo['rho_card']:.3f} m, geometry {geo['rho_geo']:.3f} m); arm levers {np.round(geo['arm_lever'], 3).tolist()}; "
                f"load_margin {1e3 * float(load_margin):.1f} mm, e_arm (travel) {1e3 * e_arm:.2f} mm, e_hold {'none' if e_hold is None else f'{1e3 * e_hold:.2f} mm'}")
        out.update(HP.attach_tube(sol, fn, e_arm, TC.error_model(task, tn, rho=geo["rho"], path_xyyaw=np.asarray(sol[tn]["q"], float)[:, :3], box=BX.as_dict(box)), clr,
                                  0.0, parts=(tn,), rho=geo["rho"], arm_lever=geo["arm_lever"], e_hold=e_hold))
    return out
