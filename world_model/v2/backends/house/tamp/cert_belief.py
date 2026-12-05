"""backends/house/tamp/cert_belief.py -- the belief the plan-time certifiers (tamp/plan_cert, tamp/spec_cert) evaluate a trajectory against.  SIMULATION ONLY.
plan_cert re-exports every name.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from world_model.v2.checks.house.tamp import people_pred as PP
from world_model.v2.backends.house.tamp.world import World, runtime_belief_at

TIGHT_BY_CONSTRUCTION = ("rest_speed", "hw_slew")


def world_people(world: World):
    """[(c, v_hat)] of the world's current people belief (world.bel_people), [] if none."""
    b = world.bel_people
    if b is None or not len(b.people):
        return []
    vel = b.people_vel if len(b.people_vel) == len(b.people) else tuple(np.zeros(2) for _ in b.people)
    return [(np.asarray(c, float)[:2], np.asarray(v, float)[:2]) for c, v in zip(b.people, vel)]


def plan_belief(world: World, pose, holding: bool, item: str | None = None, people=None, t: float = 0.0, gk=None):
    """the belief the plan-time certifier uses for a trajectory that starts at map pose `pose`, `t` s after the people observation: the world's payload/wall belief (no
    people) + the people (default: world.bel_people) predicted by tamp.people_pred.pred_people, person_model "pred".  e_v / a_p are read from `gk` (default world.gk)."""
    g = world.gk if gk is None else gk
    bel = runtime_belief_at(world, pose, holding, item, people=False).with_(e_v=float(g.e_v), a_p=float(g.a_p))
    return PP.pred_people(bel, t, world_people(world) if people is None else people)


def _plan_gk(gk):
    return gk if getattr(gk, "runtime_rows", "all") == "all" else dataclasses.replace(gk, runtime_rows="all")
