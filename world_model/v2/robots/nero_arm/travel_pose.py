"""robots/nero_arm/travel_pose.py -- the arm pose held while the base drives without an object.  SIMULATION ONLY."""
from __future__ import annotations

import numpy as np

from world_model.v2.core.types import SIDES

# ASSUMED (owner 11-20): ONE named arm pose, "tucked": claws inside the base footprint (the wheel-module bounding box x +-0.156 m, y -0.416..-0.003 m in the scene's base frame, MODEL).
# Chosen by random search (rng seed 0, 150000 joint samples per arm inside 85% of the MJCF ranges): the claw bodies inside the footprint with a 0.04 m inset, then the candidate pair with
# the largest self clearance (arm-arm, arm-base, arm-floor/counter by robots/nero_arm/clearance.report + nyu_hold._base_clear) and joint margin >= 0.6 rad: 10.2 mm min clearance (> CLEARANCE_MIN 5 mm),
# joint-limit margin 0.62 rad; sweep clearance of the arms and open claws vs every world geom at the scene start pose on drawn worlds: see the tests.
TUCKED_Q = {"left": (1.548, 0.999, 1.7797, -0.3576, 1.5744, 0.2767, -0.9538),
            "right": (-1.5885, 1.0509, 0.4118, 0.2135, 0.0892, 0.3107, -0.2492)}


def tucked_q():
    return {s: np.asarray(TUCKED_Q[s], float) for s in SIDES}
