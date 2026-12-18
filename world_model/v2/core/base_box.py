"""core/base_box.py -- the command box of the YOR swerve base and the timing of a route at it (physics-free; every layer may import it).

The base MPC (controllers/base_mpc.py) drives every route inside one command box: speed v [m/s], planar acceleration a [m/s^2], yaw rate w [rad/s],
yaw acceleration alpha [rad/s^2].  Admission picks the box (backends/base_envelope.pick_command: the largest usable command of the MEASURED
achieved-vs-commanded card whose achieved peaks pass the joint rows).  The speed levels L1-L3 are removed (USER 2026-12-03 "Delete; git keeps it").

  CARD_GRID                          the commands x the MPC cards measure
  box_of(x)                          the card's box at command x: v = a = x, w = alpha = min(2x, YAW_CAP)        (grid shape USER 2026-12-03)
  segment_time(kind, amount, box)    duration of one segment's reference (the MPC's trapezoid): line / shift at INSCRIBED v, INSCRIBED a; turn at w, alpha
  route_duration(route, box, gap)    sum of segment_time + gap per segment (the nominal timeline of the driver, the stop rows and the route checks)
  trap(dist, vmax, amax)             (T, f(t) -> (s, v)) of the rest-to-rest trapezoid / triangle profile
  as_dict(box) / from_dict(d)        the JSON form {"v", "a", "w", "alpha", "src"} carried by plans, records and the executor
"""
from __future__ import annotations

import math
from dataclasses import dataclass

K = 8                                   # MODEL: sides of the polygon inscribed in the planar norm disc (the MPC's |a_xy|, |v_xy| rows)
INSCRIBED = math.cos(math.pi / K)       # MODEL: the line reference runs at INSCRIBED v / INSCRIBED a, inside the polygon in every direction
YAW_CAP = 1.57                          # MEASURED (read from the) YOR source: teleop yaw rate preset 1.57 rad/s (joystick.py:52-56); the grid's cap on w and alpha is USER 2026-12-03 (accepted)
CARD_GRID = (0.1, 0.15, 0.25, 0.35, 0.5, 0.7, 1.0)    # USER 2026-12-03 (accepted): the command grid of the MPC cards (runs/base_accel_card.py); old L1 / L2 / L3 = 0.25 / 0.5 / 1.0
TUBE_LOW_GRID = (0.025, 0.05, 0.075)    # ASSUMED (USER 2026-12-15): the loaded speeds below ROUTE_CMD whose tracking error e(v) the tube reads when a card for them exists (core/results.BASE_END_ERROR_LOWSPEED_CARDS; not measured yet)
MODULE_OFFSETS_M = ((0.1048, 0.1556), (-0.1048, 0.1556), (0.1048, -0.1556), (-0.1048, -0.1556))   # MODEL: the 4 swerve module pivots in the robot frame (x, y) [m] from the MJCF of robots/yor_base (front_left, back_left, front_right, back_right), relative to the pivot centre; tests/fast/test_stela_tube.py checks them against the model
ROUTE_CMD = 0.1                         # USER 2026-12-04 ("Always 0.1"): every loaded base route is checked at this command (ROUTE_CMD), and the
                                        # admitted carry command is capped at it (backends/base_envelope.pick_command): a route checked at 0.1 is not driven faster


@dataclass(frozen=True)
class CommandBox:
    """the admitted command box: speed v [m/s], acceleration a [m/s^2], yaw rate w [rad/s], yaw acceleration alpha [rad/s^2]."""
    v: float
    a: float
    w: float
    alpha: float
    src: str = ""

    def __post_init__(self):
        for k in ("v", "a", "w", "alpha"):
            x = float(getattr(self, k))
            if not (math.isfinite(x) and x > 0.0):
                raise ValueError(f"CommandBox.{k} = {x}: must be finite and > 0 (a refused bound is never a box)")


def box_of(x: float, src: str | None = None) -> CommandBox:
    """the card's command box at command x (grid shape USER 2026-12-03, accepted: v = a = x, w = alpha = min(2x, YAW_CAP))."""
    x = float(x)
    return CommandBox(v=x, a=x, w=min(2.0 * x, YAW_CAP), alpha=min(2.0 * x, YAW_CAP), src=src if src is not None else f"card command x={x:g}")


def as_dict(box: CommandBox) -> dict:
    return dict(v=float(box.v), a=float(box.a), w=float(box.w), alpha=float(box.alpha), src=box.src)


def from_dict(d) -> CommandBox:
    """a CommandBox from its JSON form (or a CommandBox).  A legacy speed level is refused."""
    if isinstance(d, CommandBox):
        return d
    if isinstance(d, str):
        raise ValueError(f"speed levels are removed (USER 2026-12-03); got {d!r}: pass a command box")
    return CommandBox(v=float(d["v"]), a=float(d["a"]), w=float(d["w"]), alpha=float(d["alpha"]), src=str(d.get("src", "")))


def trap(dist, vmax, amax):
    """(T, f(t) -> (s, v)) of the rest-to-rest trapezoid / triangle profile for a signed distance."""
    D = abs(float(dist))
    sg = 1.0 if dist >= 0 else -1.0
    if D == 0.0:
        return 0.0, lambda t: (0.0, 0.0)
    if D >= vmax * vmax / amax:
        t1 = vmax / amax
        T = 2 * t1 + (D - vmax * t1) / vmax
    else:
        t1 = math.sqrt(D / amax)
        vmax = amax * t1
        T = 2 * t1

    def f(t):
        t = min(max(t, 0.0), T)
        if t < t1:
            return sg * 0.5 * amax * t * t, sg * amax * t
        if t > T - t1:
            r = T - t
            return sg * (D - 0.5 * amax * r * r), sg * amax * r
        return sg * (0.5 * amax * t1 * t1 + vmax * (t - t1)), sg * vmax

    return T, f


def segment_limits(kind: str, box: CommandBox):
    """(vmax, amax) of the reference of one segment kind: line / shift at INSCRIBED v, INSCRIBED a (planar rows are the inscribed polygon); turn at w, alpha."""
    if kind in ("line", "shift"):
        return INSCRIBED * box.v, INSCRIBED * box.a
    if kind == "turn":
        return box.w, box.alpha
    raise ValueError(f"segment kind {kind!r}")


def segment_time(kind: str, amount: float, box: CommandBox) -> float:
    """duration [s] of the reference of one segment (amount: m for line / shift, rad for turn)."""
    return trap(amount, *segment_limits(kind, box))[0]


def route_duration(route, box: CommandBox, gap: float) -> float:
    """route = [(kind, amount)] in segment units (m / rad); sum of segment_time + gap."""
    return sum(segment_time(k, a, box) + gap for k, a in route)
