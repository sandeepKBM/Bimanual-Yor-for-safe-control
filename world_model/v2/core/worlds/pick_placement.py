"""core/worlds/pick_placement.py -- where the pick props stand when there is NO added pick table (`--pick-table off`).  Physics-free data (no MuJoCo import).

Each scene has FURNITURE SURFACES (a body of the scene MJCF, named by its exact body name), a prop table (prop -> surface + offset on it) and a tray slot
(the stowed tray + cup of task="pick").  The surface heights and extents are NOT stored here: `backends/house/pick/placement.py` reads them from the loaded
MJCF (MODEL: top = mode of downward-ray hits on the body; extent = the cells of that flat top).  What is stored here is a choice:

  Surface.side   ASSUMED  which side of the furniture the robot stands on ("S" robot at smaller y facing +y, "N", "W" smaller x facing +x, "E")
  Surface.u      ASSUMED  where along that edge the robot stands: world x (S/N) or world y (W/E) of the BASE ORIGIN [m]
  Slot.fwd/lat   ASSUMED  the object centre in the STAND-OFF frame of its surface: fwd = metres ahead of the base origin, lat = metres to the robot's left.
                          The numbers keep the robot-frame layout of the pick table (backends/house/pick/props.py PROPS pos: reach-checked in pick/ik.py)
                          and move a prop by at most a few cm where house clutter (cups, bowls, a monitor, a plant) sits on the surface.
  STANDOFF_CLEAR ASSUMED  chassis front to furniture edge at the stand-off [m]

The stand-off pose is derived: near edge of the flat top (from the MJCF) minus (CHASSIS_FRONT + STANDOFF_CLEAR) along the facing direction, `u` along the edge.
CHASSIS is MODEL: x/y extent of the YOR geoms whose bottom is below 0.6 m, in the base frame (measured on the compiled model, spawn pose; the arms are above 0.68 m).
Every number tagged ASSUMED goes to the user before a result rests on it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

CHASSIS = dict(x=(-0.295, 0.295), y=(-0.506, 0.086))     # MODEL: base-frame box of the YOR geoms with bottom < 0.6 m (compiled model, spawn pose; centre line y = -0.21)
CHASSIS_FRONT = CHASSIS["x"][1]
PICK_D_WALL_DOCK = 0.01           # ASSUMED: shield wall buffer near a pick stand-off [m] (ShieldCfg.d_wall_dock is 0.03; the legacy pick-table spawn has the chassis 0.015 m from the table edge)
STANDOFF_CLEAR = 0.045            # ASSUMED: chassis front to the furniture edge [m] (shield dock buffer d_wall_dock 0.03 + 0.015)
SETTLE_GAP = 0.0005               # [m] prop bottom above the surface when placed (the legacy pick-table value)
REF_TABLE_TOP = 0.68              # the pick table top; the lift of a stand-off keeps the hands as high above the surface as they are above that table
LIFT_RULE_MAX = 0.416             # teleop.scene.H_MAX (lift stroke)
YAW_OF_SIDE = {"S": math.pi / 2, "N": -math.pi / 2, "W": 0.0, "E": math.pi}
TRAY_FOOTPRINT = (0.20, 0.30)     # tray plate (fwd, lat) extent when stowed (30 x 20 cm plate, yaw + 90 deg: the long side lateral)


@dataclass(frozen=True)
class Surface:
    name: str
    body: str                      # exact MJCF body name of the furniture whose geoms form the top
    side: str                      # ASSUMED  "S" | "N" | "W" | "E"
    u: float                       # ASSUMED  base-origin coordinate along the edge (world x for S/N, world y for W/E)


@dataclass(frozen=True)
class Slot:
    surface: str
    fwd: float                     # ASSUMED  object centre ahead of the stand-off base origin [m]
    lat: float                     # ASSUMED  object centre to the robot's left [m]


H5_SURFACES = (
    Surface("worktop", "countertop_6f83bf98a0d31e0a17ac0680f34b5822_1_1_6", "S", 8.27),     # MODEL-tested: least lateral shift that clears every house object by PICK_D_WALL_DOCK at the hold pose (test_pick_wall_shield / placement tests).  ASSUMED; was 8.20: at 8.20 the right finger sat 2.2 cm INSIDE a house wine bottle (xy 8.52, 4.37) at the hold pose.  8.27 is the first 1 cm step with the right hull >= PICK_D_WALL_DOCK (1.4 cm) from it (left hull 10 cm)
    Surface("worktop_w", "countertop_6f83bf98a0d31e0a17ac0680f34b5822_1_1_6", "S", 7.40),     # USER 2026-12-10 ("Approved those stuff").  same counter, 0.87 m west: the one clear patch the basket fits.  ASSUMED; was 7.25: with the READY pose of 2026-12-09 (y_half 0.30, tool tilted forward) the right finger sat 2.1 cm INSIDE the houseplant there.  # MODEL-tested: hold pose at the stand-off, shield arm clearance 0.022 m (>= PICK_D_WALL_DOCK 0.01), hull distance to every non-prop house geom 0.051 m (>= 0.03), joint error 0.0005 rad, no chassis overlap; passed test_standoff_dock_holds_with_the_furniture_top_under_the_arms[worktop_w], test_arms_hold_their_reference_after_teleport_standoff[worktop_w]
    Surface("dining", "diningtable_15d4d7c88896632c7f36ae642a41eb46_1_1_7", "E", 0.65),
    Surface("chest", "chestofdrawers_225f54a370e2dcb9eac1e8f4d57329b1_1_1_7", "E", 2.25),
)
OFFICE_SURFACES = (
    Surface("worktop", "counter__Countertop_I_10x2_countertop_i_10x2", "S", 22.7),
    Surface("desk", "desk_1__Desk_204_1_DeskMesh", "S", 4.0),
)

# The slots keep the robot-frame layout of the pick table where the surface allows it (bottle 0.52/-0.64, mug 0.40/+0.30, cube 0.55/+0.28, crate and basket 0.55/-0.21).
# Where house clutter or the furniture outline forbids it, the offset moved by the smallest amount the search in the scratch tool found (<= 5 cm), or the prop went to another surface.
PLACEMENT = {
    "h5": dict(
        surfaces=H5_SURFACES,
        props={
            "pp_bottle": Slot("worktop", 0.52, -0.57),       # ASSUMED; was -0.64 with the stand-off at u = 8.20: +0.07 keeps its WORLD position (at -0.64 it would stand 7 cm further east, x 8.91, off the flat top)
            "pp_cube": Slot("worktop", 0.55, 0.21),       # USER 2026-12-09 ("move and see"): kept at lat 0.21 to test perception and pick.  ASSUMED; was 0.28 (world x 7.92).  With the stand-off 7 cm east the mock perception no longer proposes the cube at lat 0.24-0.28 (world 7.99-8.03, 14 cm from a pepper shaker and a vase); at 0.21 (world 8.06) it does
            "pp_basket": Slot("worktop_w", 0.63, -0.06),     # USER 2026-12-10 ("Approved those stuff"); was -0.21 with u 7.25: +0.15 keeps its WORLD position (7.46, 4.59; checked equal at 1e-5 m).  # MODEL-tested: world xy equal; basket pick refused with the same NO_GRASP_FIT at u 7.25 and 7.40; the basket set replaces the crate; no other counter/dining/chest patch holds 22 x 34 cm clear of the house clutter (63 cm ahead: 8 cm beyond the table layout)
            "pp_mug": Slot("dining", 0.40, 0.31),            # the dining top is an octagon with a bowl and a remote on it: only a small prop fits
            "pp_crate": Slot("chest", 0.54, -0.22),
        },
        tray=Slot("worktop", 0.81, 1.55),                    # ASSUMED; was 1.48, +0.07 keeps its world position; stowed tray + cup 1.5 m west of the counter stand-off, out of the arms' reach (as the pick-table tray at 0.80 / +0.22)
    ),
    "office": dict(
        surfaces=OFFICE_SURFACES,
        props={
            "pp_bottle": Slot("worktop", 0.52, -0.64),
            "pp_mug": Slot("worktop", 0.40, 0.30),
            "pp_cube": Slot("worktop", 0.55, 0.28),
            "pp_crate": Slot("desk", 0.55, -0.20),
            "pp_basket": Slot("desk", 0.55, -0.20),          # shares the crate's slot (the sets never hold both)
        },
        tray=Slot("worktop", 0.81, 0.22),
    ),
}


def surfaces_of(scene: str) -> dict:
    return {s.name: s for s in PLACEMENT[scene]["surfaces"]}


def facing(side: str):
    """-> (yaw, fwd unit (x, y), left unit (x, y)) of a robot standing on `side` of the furniture and facing it."""
    yaw = YAW_OF_SIDE[side]
    c, s = math.cos(yaw), math.sin(yaw)
    return yaw, (c, s), (-s, c)


def slot_world(base_xy, yaw, slot: Slot):
    """world xy of a slot for a stand-off base origin `base_xy` facing `yaw`."""
    c, s = math.cos(yaw), math.sin(yaw)
    return (base_xy[0] + c * slot.fwd - s * slot.lat, base_xy[1] + s * slot.fwd + c * slot.lat)
