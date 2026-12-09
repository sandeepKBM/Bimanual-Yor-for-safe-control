"""CLOSE judges the SETTLED finger gap: real finger joints lag their slewed targets, so the gap read at the instant the
targets reach 0 is not the final gap.  Mocked sim (no MuJoCo), the fakes of test_state_machine."""
import numpy as np

from world_model.v2.executor.house.pick import skill as SK
from world_model.v2.tests.fast.test_state_machine import FakeHS, FakeSim, make_wp, run

LAG = 0.25      # per-tick first-order lag: per-finger ramp lag 0.8 mm * (1 - LAG) / LAG = 2.4 mm, gap about 4.8 mm when the targets hit 0


class LagSim(FakeSim):
    """fingers follow ctrl with a first-order lag (the pick video: gap 4.3 mm when the targets reached 0, 2.8 mm a tick later)."""

    def phys(self):
        self.d.qpos[self.ctl.lq], self.d.qpos[self.ctl.rq] = self.ctl.ref
        for s in ("left", "right"):
            m = self.m
            a7 = m.actuator(f"{s}_arm_joint7_pos").id
            j7, j8 = m.joint(f"{s}_arm_joint7").id, m.joint(f"{s}_arm_joint8").id
            q = self.d.qpos[j7] + LAG * (self.d.ctrl[a7] - self.d.qpos[j7])
            q = max(q, self.obj_width / 2)
            self.d.qpos[j7], self.d.qpos[j8] = q, -q
        self.t += SK.TICK


def _skill(sim, arm):
    sk = SK.PickSkill(sim, make_wp("single", (arm,)))
    for s in SK.SIDES:                       # fingers start open, like the real jaws at the end of TRANSIT
        m = sim.m
        j7, j8 = m.joint(f"{s}_arm_joint7").id, m.joint(f"{s}_arm_joint8").id
        sim.d.qpos[j7], sim.d.qpos[j8] = sk.fq[s], -sk.fq[s]
    return sk


def test_lagging_fingers_closing_on_nothing_is_no_grasp_not_slip(monkeypatch):
    monkeypatch.setattr(SK, "HandServo", FakeHS)
    sim = LagSim(obj_width=0.0)
    sk = _skill(sim, "right")
    states = run(sim, sk)
    assert "LIFT" not in states, states
    assert states[-1] == "FAILED" and sk.fail[0] == "NO_GRASP", (states, sk.fail)


def test_lagging_fingers_on_an_object_still_hold(monkeypatch):
    monkeypatch.setattr(SK, "HandServo", FakeHS)
    sim = LagSim(obj_width=0.05)
    sk = _skill(sim, "left")
    states = run(sim, sk)
    assert states == ["TRANSIT", "APPROACH", "CLOSE", "LIFT", "HOLD"], (states, sk.fail)
    assert 0.045 < sk.gap_closed < 0.056
