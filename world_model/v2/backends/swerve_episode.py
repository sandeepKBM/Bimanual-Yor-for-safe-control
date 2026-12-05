"""backends/swerve_episode.py -- the carry episode in the two-table swerve-base scene: the physics the base sweep (adapters/base_sweep) and the
geometry backend (adapters/geom_world) run on, and the episode of the base runs (envs/table_behind/base_episode).  SIMULATION ONLY.
"""
from __future__ import annotations

from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.backends.carry import carry as CA


def make_ep(world, base="swerve", second_table=True, strict_claw=True, hold_q=None):
    """strict_claw=True (default since 11-09): the per-claw payload row |Fz| > (3 kg - gripper) g is in U, as in same_worlds (both methods)."""
    with BS.use_swerve_scene(second_table=second_table, base=base):
        ep = CA.CarryEpisode(world, strict_claw=strict_claw, hold_q=hold_q)
    ep.set_belief(float(ep.truth0["contents_mass"]))          # the payload feed-forward uses the TRUE contents mass (smoke of the base, not of the belief)
    return ep
