"""core/contracts.py -- the base classes the sim code implements (restructure step B.2).  Pure python; no physics import.

Each class names the methods its implementations already share; a harness may call only these.  A new implementation
subclasses the base and gets an import-time error for a missing method instead of a failure deep in a run.
`tests/fast/test_contracts.py` checks that every listed implementation subclasses its base.

  Episode     one simulated run of a task (MuJoCo model + data at a fixed DT): carry (`CarryEpisode`) and pan (`Episode`).
  BaseDriver  turns a base route into wheel commands, one control step at a time (`robots/yor_base/drive.BaseDriver`).
  Controller  a torque law: `tau(d)` once per physics step (carry `TwoCtl`/`LeverCtl`/`CoopImpCtl`, house `Ctl` family).
  MPC         the FL-MPC: `step(model, data, ...)` once per control period plans the arm accelerations (`FLMPC`, `FLMPCBasic`).
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class Episode(ABC):
    """One simulated run: `m` (MjModel), `d` (MjData) and the arm sides (`"left"`, `"right"`)."""

    @abstractmethod
    def snapshot(self):
        """-> an opaque record of the full sim and controller state (restore() takes it back)."""

    @abstractmethod
    def restore(self, sn):
        """set the sim and controller state from a snapshot() record."""

    @abstractmethod
    def reset_track(self):
        """start a new monitor window: the 'worst over the window' values restart from now."""

    @abstractmethod
    def tcp(self, s):
        """world position of claw s's tool centre point."""

    @abstractmethod
    def weld(self, s, on):
        """attach (on=True) or release claw s's rigid weld to the object."""

    @abstractmethod
    def claw_wrench(self, s, *args, **kwargs):
        """(force world [N], torque about the TCP world [Nm]) that claw s applies to the object."""

    @abstractmethod
    def in_R(self, *args, **kwargs):
        """the run's state is inside the task's recovery set R (task-specific definition)."""


class BaseDriver(ABC):
    """Drives a base route ([("line", m) | ("turn", deg) | ("shift", m), ...]) one control step at a time."""

    @abstractmethod
    def reset(self):
        """stop and clear any route."""

    @abstractmethod
    def start_route(self, route, *args, **kwargs):
        """begin driving `route`."""

    @abstractmethod
    def finished(self):
        """the route has been driven to its end (or aborted)."""

    @abstractmethod
    def abort(self):
        """stop the base now; the rest of the route is dropped."""


class Controller(ABC):
    """A torque law: `tau(d)` reads the state from MjData d and returns the joint torques for this step."""

    @abstractmethod
    def tau(self, d):
        """joint torques for the present step."""


class MPC(ABC):
    """The FL-MPC: `step(model, data, ...)` once per control period plans the arm accelerations and returns the command."""

    @abstractmethod
    def step(self, model, data, *args, **kwargs):
        """one control period."""
