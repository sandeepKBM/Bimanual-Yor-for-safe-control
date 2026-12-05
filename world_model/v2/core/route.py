"""core/route.py -- base-route geometry (pure: math and numpy, no physics).  SIMULATION ONLY.

A route is a sequence of segments ("line", m) | ("turn", deg) | ("shift", m) ("shift" = the executor's internal holonomic sideways
move along the base's own +y).  The planner (planners/base_route.py), the driver (robots/yor_base/drive.py) and the sweeps read
routes through these functions.  `route_end` (math) and `nominal_end` (numpy) give the same end pose by two code paths; each keeps
its callers' recorded numbers.
"""
from __future__ import annotations

import math

import numpy as np

STEP_M = 0.01               # ASSUMED A7: sweep sampling along a line [m]
STEP_DEG = 2.0              # ASSUMED A7: sweep sampling in a turn [deg]


def normalize_route(route):
    """-> tuple of ("line", float) | ("turn", float).  Accepts {"line": d} / {"turn": deg} objects and ("line", d) / ["turn", deg] pairs.  Ranges are NOT checked here."""
    out = []
    for s in route:
        if isinstance(s, dict):
            if len(s) != 1:
                raise ValueError(f"route segment must have exactly one key (line | turn): {s!r}")
            (k, v), = s.items()
        else:
            k, v = s
        if k not in ("line", "turn", "shift"):
            raise ValueError(f"route segment kind {k!r}; have line | turn")
        if k == "shift" and isinstance(s, dict):
            raise ValueError("route segment kind 'shift' is internal (the executor's sideways correction); not accepted as an object")
        out.append((str(k), float(v)))
    return tuple(out)


def route_to_segments(route):
    """[["line", d_m] | ["turn", deg], ...] -> [("line", d_m) | ("turn", rad), ...]; validated."""
    out = []
    for seg in route:
        kind, a = seg[0], float(seg[1])
        if kind in ("line", "shift"):                       # "shift" (11-17, internal: the executor's holonomic sideways correction) = a line at rel_heading +pi/2
            out.append((str(kind), a))
        elif kind == "turn":
            out.append(("turn", float(np.radians(a))))
        else:
            raise ValueError(f"route segment must be line, shift or turn, got {kind!r}")
    return out


def nominal_end(p0, route):
    """nominal end pose (x, y, yaw) of `route` from the base pose p0 = (x, y, yaw): lines along the current heading, turns add to it."""
    x, y, yaw = float(p0[0]), float(p0[1]), float(p0[2])
    for kind, a in route_to_segments(route):
        if kind == "line":
            x, y = x + a * np.cos(yaw), y + a * np.sin(yaw)
        elif kind == "shift":                                # +a = along the base's own +y (left)
            x, y = x - a * np.sin(yaw), y + a * np.cos(yaw)
        else:
            yaw += a
    return np.array([x, y, yaw])


def route_end(p0, route):
    x, y, yaw = (float(a) for a in p0)
    for k, v in route:
        if k == "line":
            x, y = x + v * math.cos(yaw), y + v * math.sin(yaw)
        elif k == "shift":                                  # internal (USER 11-17): sideways along the base's own +y (left), yaw held
            x, y = x - v * math.sin(yaw), y + v * math.cos(yaw)
        else:
            yaw += math.radians(v)
    return (x, y, yaw)


def route_start(p_end, route):
    """PURE.  the start pose (x, y, yaw) of `route` given its nominal end pose (inverse of route_end)."""
    x, y, yaw = (float(a) for a in p_end)
    for k, v in reversed(tuple(route)):
        if k == "line":
            x, y = x - v * math.cos(yaw), y - v * math.sin(yaw)
        elif k == "shift":
            x, y = x + v * math.sin(yaw), y - v * math.cos(yaw)
        else:
            yaw -= math.radians(v)
    return (x, y, yaw)


def route_poses(p0, route, step_m=STEP_M, step_deg=STEP_DEG, scrub=0.0):
    """-> [(seg index, x, y, yaw)]: the start pose (seg 0) and every sample; a segment's last sample is its exact end.
    scrub (rad, default 0): yaw corner of a shift piece (the steer scrub, SHIFT_YAW_SCRUB_RAD): the yaw ramps by `scrub` over each shift and the offset is kept by the later pieces (open-loop turns)."""
    x, y, yaw = (float(a) for a in p0)
    out = [(0, x, y, yaw)]
    for i, (k, v) in enumerate(route):
        if k in ("line", "shift"):
            ux, uy = (math.cos(yaw), math.sin(yaw)) if k == "line" else (-math.sin(yaw), math.cos(yaw))
            n = max(1, int(math.ceil(abs(v) / step_m - 1e-9)))
            sc = scrub if k == "shift" else 0.0
            for f in np.linspace(0.0, 1.0, n + 1)[1:]:
                out.append((i, x + f * v * ux, y + f * v * uy, yaw + f * sc))
            x, y, yaw = x + v * ux, y + v * uy, yaw + sc
        else:
            n = max(1, int(math.ceil(abs(v) / step_deg - 1e-9)))
            for f in np.linspace(0.0, 1.0, n + 1)[1:]:
                out.append((i, x, y, yaw + f * math.radians(v)))
            yaw += math.radians(v)
    return out


def turn_line_turn(c0, cell):
    """the route that moves a base at pose c0 = (x, y, yaw) by the world-frame offset `cell` = (dx m, dy m, dyaw deg): turn to the drive
    direction, line, turn to the final yaw (as stack/proposer/mock._oracle_plan)."""
    dx, dy, dyaw = (float(v) for v in cell)
    rt = []
    if abs(dx) + abs(dy) > 1e-9:
        phi = math.degrees(math.atan2(dy, dx)) - math.degrees(c0[2])
        phi = (phi + 180.0) % 360.0 - 180.0
        rt = [("turn", round(phi, 4)), ("line", round(math.hypot(dx, dy), 4))]
        back = (dyaw - phi + 180.0) % 360.0 - 180.0
    else:
        back = dyaw
    if abs(back) > 1e-9:
        rt.append(("turn", round(back, 4)))
    return tuple(rt)
