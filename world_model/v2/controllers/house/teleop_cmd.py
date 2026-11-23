"""The teleop command and its rates (house teleop baseline, SIMULATION ONLY).  The operators, the shields and house/teleop/sim.py share
these; sim.py re-exports them under its old names."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DT = 0.005
N_SUB = 4
TICK = DT * N_SUB                 # 20 ms teleop / shield rate


@dataclass
class Cmd:
    twist: np.ndarray = field(default_factory=lambda: np.zeros(3))      # body twist target (vx, vy, wz)
    lift_v: float = 0.0                                                 # lift velocity target [m/s]
    jog: np.ndarray = field(default_factory=lambda: np.zeros(6))        # tray-frame twist in the base frame (v3, w3)
    grasp: bool = False
    release: bool = False
