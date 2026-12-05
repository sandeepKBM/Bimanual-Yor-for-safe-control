"""core/worlds/base_scene.py -- physics-free constants and helpers of the two-table / bookcase contents scene on the swerve base (SIMULATION ONLY).

The scene is the contents scene (core/worlds/contents.py) with a SECOND table + counter BEHIND the robot: the 180-deg point mirror of the first one
about the rotation centre of the base, here about the mid-point of the base route (retreat RETREAT_M, turn 180 deg in place, advance ADVANCE_M), so
that at the end of the route the place pose of the tray relative to the robot equals the pick pose.  The bookcase variant (task box_bookcase)
replaces table 2 / counter 2.  The MjSpec builder, and the helpers that read the compiled swerve model (base_geometry, mirror_centre,
bookcase_geometry, place_pose_xy, support_tops_behind), are backends/scenes/base_scene.py.
"""
from __future__ import annotations

import numpy as np

from world_model.v2.core import tasks as _TK


# Base route pick -> place (ASSUMED): at the pick pose the arms' shoulder links (z ~ 0.8, 0.13 m in front of the base centre) touch the counter corner, so the base cannot turn
# there (seen 11-09: the turn stalls at yaw ~0.4 rad against the counter).  Route: drive back RETREAT_M (-x), turn 180 deg in place, drive forward ADVANCE_M (now -x).
RETREAT_M = 0.50       # ASSUMED m: elbows (link3/4, z ~ counter height) sweep ~0.45-0.5 m from the base centre; 0.30 stalled against the counters at yaw ~1.0-1.45 rad (11-09)
ADVANCE_M = 0.50       # ASSUMED m: the same clearance from counter 2 at the turn


def mirror(p_xy, centre):
    """180-deg point mirror about the rotation centre: robot-local position after the in-place turn."""
    return 2 * np.asarray(centre, float) - np.asarray(p_xy, float)



# ---- bookcase variant (task box_bookcase, USER 11-16).  Existing counter2 scene above is untouched; a BoxWorld(bookcase=True) gets a 2-level bookcase INSTEAD OF table2 / counter2.
# Sizes: USER-approved defaults 11-16 ("go ahead with the bookcase sizes you proposed as long as you know a solution is possible"), all ASSUMED.
BC_INNER_W = 1.10      # ASSUMED m: inner width of the compartments (y).  USER range 0.55-0.70 is INFEASIBLE for any insertion deeper than ~0.04 m: at the hold pose the wrists / elbows of the two arms
                       # stand at |dy| = 0.44-0.52 m from the box centre (links 3-7, MODEL, measured on the compiled scene 11-16), at x from -0.35 to +0.02 m of the tab line, so the arms must fit
                       # between the side boards: half width >= 0.52 + 0.005 clearance (CLEARANCE_MIN) -> 1.10 here (0.60 gave -50 mm: right gripper base vs bookcase_side_left).
BC_INNER_H = 0.35      # ASSUMED m (range 0.30-0.40): inner height of each level
BC_FLOOR_W = 0.30      # ASSUMED m (= the pick counter width; 0.40 gave -13 mm: left finger vs the floor board): width (y) of the l1 floor board, centred; None = full inner width.  A full-width floor is INFEASIBLE with the two-sided tab grasp: at the hold pose arm links 3-5
                       # dip to 0.06-0.07 m BELOW the tab line / support top at |dy| 0.25-0.50 m (MODEL, compiled scene 11-16; the pick counter is only 0.30 wide for the same reason), so once the
                       # links are inside the compartment they hit the floor (-10 mm at the route end, worse at the place).  So the floor is a central board and the side voids hold the arms.
BC_PLINTH_H = 0.15     # ASSUMED m: the compartment floor board (bookcase_l1_base) top is this far BELOW the counter top; the goal support bookcase_l1_floor is a BC_FLOOR_W wide plinth (bookcase_plinth) on it.
                       # Arm links dip 0.06-0.07 m below the support top (MODEL), so 0.15 leaves >= 0.08 m; raise in 0.05 steps (max 0.25) if arm_world to the base floor < 20 mm.
BC_DEPTH = 0.45        # ASSUMED m (range 0.35-0.45): inner depth (x), opening to back board
BC_T = 0.02            # ASSUMED m: board / side / back thickness
BC_GAP_M = -0.25       # ASSUMED m: after the base route the box FRONT face (-x, 0.10 m ahead of the obj origin) stands this far in front of the opening plane (negative = INSIDE: the base route
                       # itself drives the box 0.25 m into the compartment, the arms 0.05 m more)
BC_INSERT_M = _TK.BOOKCASE_INSERT_M    # ASSUMED m: the arm's straight insert move (base frame +x after the turn).  USER range 0.10-0.20 is INFEASIBLE for the arms: SRS IK scan 11-16, the hold pose reaches
                       # 0.05 m (joint margin 0.032 rad) but not 0.07-0.095 (left/right arm outside a joint limit).  Final: front face 0.30 m inside the opening, box centre 0.20 m inside, back face 0.10 m inside, 0.15 m to the back board (depth 0.45).
BC_RETREAT_M = _TK.BOOKCASE_RETREAT_M    # derived from the TaskDef route (core/tasks.py: the one source)
BC_ADVANCE_M = sum(_TK.BOOKCASE_ADVANCE_SEGS_M)    # derived: the sum of the route segments after the 180 turn
BC_SUPPORT = "bookcase_l1"            # TaskDef.goal_support
BC_DIM_NAMES = dict(inner_w="BC_INNER_W", inner_h="BC_INNER_H", floor_w="BC_FLOOR_W", plinth_h="BC_PLINTH_H", depth="BC_DEPTH", gap_m="BC_GAP_M", insert_m="BC_INSERT_M")
GOAL_GEOMS = {"counter2": "counter2", "bookcase_l1": "bookcase_l1_floor"}      # goal_support name -> its MuJoCo geom


def goal_geom(goal_support):
    return GOAL_GEOMS[goal_support]


def bc_dim(world, name):
    """the bookcase dimension `name` (a key of BC_DIM_NAMES) of `world`: its own value in world.bc_dims when it has one, else the module constant (read at call time)."""
    d = dict(getattr(world, "bc_dims", ()) or ())
    bad = [k for k in d if k not in BC_DIM_NAMES]
    if bad:
        raise KeyError(f"bc_dims: unknown name {bad}; have {sorted(BC_DIM_NAMES)}")
    return d[name] if name in d else globals()[BC_DIM_NAMES[name]]


def is_bookcase(world):
    return bool(getattr(world, "bookcase", False))

