"""core/worlds/pan.py -- physics-free spec of the pan / pot scene: parameters (PanParams, ASSUMED), pan geometry, covered-pot constants.
No mujoco: geoms are dicts with type "box" / "cylinder"; the builder (backends/scenes/pan.py) maps them to MuJoCo.
Every value not taken from a real spec is listed in ASSUMED below (one place).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.81

# vessel handle / tab thickness [m] (11-03 USER-approved): 0.020 ASSUMED: at the TCP (40 % of pivot-to-tip) the
# fully closed NYU jaws leave an inner gap of 22.2 mm (gripper.jaw_gap_m), so a 14 mm bar + 2 x 2 mm clearance (18 mm) cannot be straddled; 20 mm + 4 mm = 24 mm can.
# robots/nero_arm/config.HANDLE_T is this value.
HANDLE_T = 0.020

ASSUMED = dict(                        # EVERYTHING here is an assumption (no real spec); change only here / via the dataclass
    pla_density=1240.0,                # kg/m^3, solid PLA (100% infill); a real print with infill is lighter
    pan_radius=0.09,                   # m, inner radius of the wall (18 cm pan)
    pan_wall_h=0.04, pan_wall_t=0.0025, pan_bottom_t=0.0025, pan_wall_segments=24,
    handle_len=0.13, handle_w=0.024, handle_t=HANDLE_T,   # m; cross-section 24 x 14 mm (claw stroke 100 mm, so fits)
    handle_dir_deg=90.0,               # handle points along +y (towards the left arm, which approaches along -y)
    handle_grasp_frac=0.6,             # pinch point at 60% of the handle length from the wall
    pan_mu=0.6,                        # PLA vs pad/table sliding friction (MuJoCo uses max(geom1, geom2))
    pan_centre_xy=(0.38, -0.30),       # robot-local; chosen by a reach sweep (left claw on the handle, rest + lifted, no arm-table contact)
    table_top_z=0.76,                  # m (same as democ); the stove pad raises the pan so the claw's lower half clears the table
    table_half=(0.30, 0.45, 0.01), table_centre_xy=(0.50, -0.21), table_mu=0.8,
    stove_half=(0.12, 0.12, 0.03),     # 6 cm stove/hob block under the pan's start position (where set-down recoveries go)
    plate_centre_xy=(0.40, -0.02), plate_radius=0.08, plate_h=0.012,
    food_n=8, food_radius=0.012, food_mass=0.02, food_mu=0.5, food_spread=0.045,   # 8 x 20 g = 160 g nominal
    spatula_centre_xy=(0.40, -0.56), spatula_handle=(0.20, 0.022, 0.008), spatula_blade=(0.08, 0.06, 0.002),
    spatula_rest=(0.03, 0.012, 0.04),  # two narrow knife-rest blocks (x len, y width, height) so the claw fingers straddle the handle
)



@dataclass
class PanParams:
    pla_density: float = ASSUMED["pla_density"]
    pan_radius: float = ASSUMED["pan_radius"]
    pan_wall_h: float = ASSUMED["pan_wall_h"]
    pan_wall_t: float = ASSUMED["pan_wall_t"]
    pan_bottom_t: float = ASSUMED["pan_bottom_t"]
    pan_wall_segments: int = ASSUMED["pan_wall_segments"]
    handle_len: float = ASSUMED["handle_len"]
    handle_w: float = ASSUMED["handle_w"]
    handle_t: float = ASSUMED["handle_t"]
    handle_dir_deg: float = ASSUMED["handle_dir_deg"]
    handle_grasp_frac: float = ASSUMED["handle_grasp_frac"]
    handle2_len: float = 0.0           # 11-01 pot variant (USER: two side handles): second handle opposite the first; 0 = none (pan)
    handle2_grasp_frac: float = 0.7    # ASSUMED: right pinch point at 70 % of handle2 from the wall (past the stove edge, reach)
    pan_mu: float = ASSUMED["pan_mu"]
    pan_centre_xy: tuple = ASSUMED["pan_centre_xy"]
    table_top_z: float = ASSUMED["table_top_z"]
    table_half: tuple = ASSUMED["table_half"]
    table_centre_xy: tuple = ASSUMED["table_centre_xy"]
    table_mu: float = ASSUMED["table_mu"]
    stove_half: tuple = ASSUMED["stove_half"]
    plate_centre_xy: tuple = ASSUMED["plate_centre_xy"]
    plate_radius: float = ASSUMED["plate_radius"]
    plate_h: float = ASSUMED["plate_h"]
    food_n: int = ASSUMED["food_n"]
    food_radius: float = ASSUMED["food_radius"]
    food_mass: float = ASSUMED["food_mass"]
    food_mu: float = ASSUMED["food_mu"]
    food_spread: float = ASSUMED["food_spread"]
    food_seed: int = 0
    spatula_centre_xy: tuple = ASSUMED["spatula_centre_xy"]
    spatula_handle: tuple = ASSUMED["spatula_handle"]
    spatula_blade: tuple = ASSUMED["spatula_blade"]
    spatula_rest: tuple = ASSUMED["spatula_rest"]
    with_spatula: bool = True          # covered-pan scene (covered.py) turns these off
    with_plate: bool = True
    gravcomp: bool = False             # never gravity-compensate the held object (claims doc, 10-26)
    tau_preset: str | None = None

    def pan_base_z(self):
        """z of the pan bottom's underside when resting on the stove pad."""
        return self.table_top_z + 2 * self.stove_half[2]

    def handle_axis(self):
        a = np.radians(self.handle_dir_deg)
        return np.array([np.cos(a), np.sin(a), 0.0])



def _axis_angle_z(th):
    """quaternion (w, x, y, z) of a rotation by th about +z (the formula of mujoco.mju_axisAngle2Quat for the axis [0, 0, 1])."""
    s = math.sin(th * 0.5)
    return np.array([math.cos(th * 0.5), 0.0 * s, 0.0 * s, 1.0 * s])


def _pan_local(p: PanParams):
    """Pan geometry in the pan body frame (origin = centre of the bottom underside). Returns list of geom dicts + grasp point."""
    R, t, h, tb = p.pan_radius, p.pan_wall_t, p.pan_wall_h, p.pan_bottom_t
    geoms = [dict(name="pan_bottom", type="cylinder", size=[R + t, tb / 2, 0], pos=[0, 0, tb / 2],
                  quat=[1, 0, 0, 0])]
    n = p.pan_wall_segments
    seg_len = 2 * (R + t / 2) * np.tan(np.pi / n) + 1e-4          # chord length so segments meet (tiny overlap)
    for i in range(n):
        th = 2 * np.pi * i / n
        c = np.array([np.cos(th), np.sin(th)]) * (R + t / 2)
        q = _axis_angle_z(th)
        geoms.append(dict(name=f"pan_wall{i}", type="box", size=[t / 2, seg_len / 2, h / 2],
                          pos=[c[0], c[1], tb + h / 2], quat=q))
    ax = p.handle_axis()
    yaw = np.radians(p.handle_dir_deg)
    q = _axis_angle_z(yaw)
    hc = ax * (R + t + p.handle_len / 2)
    hz = tb + h - p.handle_t / 2                                    # handle top flush with the rim
    geoms.append(dict(name="pan_handle", type="box", size=[p.handle_len / 2, p.handle_w / 2, p.handle_t / 2],
                      pos=[hc[0], hc[1], hz], quat=q))
    grasp = ax * (R + t + p.handle_grasp_frac * p.handle_len) + np.array([0, 0, hz])
    if p.handle2_len > 0:                                           # pot: same cross-section, pointing the other way
        hc2 = -ax * (R + t + p.handle2_len / 2)
        geoms.append(dict(name="pan_handle2", type="box", size=[p.handle2_len / 2, p.handle_w / 2, p.handle_t / 2],
                          pos=[hc2[0], hc2[1], hz], quat=q))
    return geoms, grasp


def handle2_local(p):
    """pinch point on the second handle (pot variant) in the pan body frame."""
    R, t, h, tb = p.pan_radius, p.pan_wall_t, p.pan_wall_h, p.pan_bottom_t
    return -p.handle_axis() * (R + t + p.handle2_grasp_frac * p.handle2_len) + np.array([0, 0, tb + h - p.handle_t / 2])


ASSUMED_COVERED = dict(                   # every value is an assumption (no real spec yet)
    lid_t=0.0025, lid_tab=(0.008, 0.004, 0.006), lid_knob=(0.012, 0.015),   # m; tab (half x, half y, height), knob (r, h)
    puck_r=0.025, puck_h=0.02, puck_mu=0.8,
    hidden_mass=0.20,                      # kg, a normal hidden load
    overload_mass=0.60,                    # kg, the overload case (placed far-centre)
    placements={                           # (u, w) in the pan frame [m]; pan inner radius 0.09, puck radius 0.025
        "none": None,
        "near_handle": (0.05, 0.0),
        "far_centre": (-0.05, 0.0),
        "far_left": (-0.04, 0.045),
        "far_right": (-0.04, -0.045),
        "overload": (-0.05, 0.0),
    },
    counter_centre_xy=(0.56, -0.02), counter_half=(0.12, 0.10), # on-the-way counter, top at stove height; at (0.40,-0.02) it blocked the handle grasp (reach check 10-28)
)
