"""PickLink with a FAKE tracker: tracker off = nothing changes; a live track moves the box and resets the growth to the tracker error; a lost track falls back to the odometry growth;
a moved object makes the scan stale; a contact alone no longer stales a tracked object."""
import numpy as np

from world_model.v2.backends.house.teleop.web import pick_link as PL
from world_model.v2.perception.house.foundation import obj_tracker as OT
from world_model.v2.tests.fast.test_pick_link import FakePS, FakeSim, tick


class TPS(FakePS):
    def __init__(self):
        super().__init__()
        self.boxes = []

    def set_box_pose(self, oid, c_world, dyaw):
        self.boxes.append((oid, np.asarray(c_world, float).copy(), float(dyaw)))
        return oid in (1, 2)

    def propose(self, sim, blocking=True, timeout=120.0):
        r = super().propose(sim, blocking, timeout)
        self.props[1].update(feasible=True, mode="single")          # both objects selectable
        return r


class FakeTracker:
    def __init__(self):
        self.serial, self.state, self.tracks, self.submits = 1, "tracking", {}, 0
        self.closed = False

    def submit(self, sim):
        self.submits += 1
        return True

    def poll(self):
        return dict(serial=self.serial, state=self.state, tracks=dict(self.tracks))

    def fps(self):
        return dict(wall_hz=3.0, sim_hz=20.0)

    def close(self):
        self.closed = True


def res(oid, seq, disp=(0.0, 0.0, 0.0), ok=True, score=0.9, t=0.0, lost_n=0, cam_dpos=0.0, behind=0.9):
    c0 = np.array([1.0, 1.0, 0.5])
    return dict(id=oid, seq=seq, ok=ok, score=score, disp=np.array(disp, float), c0=c0, c_world=c0 + np.array(disp, float), dyaw=0.1, t=t, mode="track", lost_n=lost_n, fit=0.9, behind=behind, cam_dpos=cam_dpos, cam_drot=1.0)


def make(monkeypatch, tracker=True):
    monkeypatch.setattr(OT, "SCORE_MIN", 0.5)
    monkeypatch.setattr(OT, "TRACK_ERR_XY_BINS", ((0.02, 2.0, 0.003), (float("inf"), float("inf"), 0.009)))
    monkeypatch.setattr(OT, "TRACK_ERR_Z_M", 0.002)
    monkeypatch.setattr(OT, "MOVED_M", 0.015)
    monkeypatch.setattr(OT, "MOVED_N", 2)
    monkeypatch.setattr(OT, "LOST_N", 2)
    ps, sim, tr = TPS(), FakeSim(), FakeTracker() if tracker else None
    sim.t = 0.0
    link = PL.PickLink(ps, tracker=tr)
    link.enqueue_propose()
    tick(link, sim)
    tr and setattr(tr, "serial", ps.scan_serial)
    return link, ps, sim, tr


def move_then_rest(link, sim, dx=0.5):
    """the base moves at t = 0.1, the head is at rest from t = 0.6 on; returns with sim.t = 1.0."""
    sim.p[0] += dx
    sim.t = 0.1
    tick(link, sim)
    sim.t = 1.0


def test_tracker_off_is_unchanged(monkeypatch):
    link, ps, sim, tr = make(monkeypatch, tracker=False)
    t = link.telemetry(sim.pose(), sim.lift_actual(), "ACTIVE", True)
    assert "track" not in t and not link.is_stale(sim.pose())
    sim.p[0] += 0.05
    assert link.is_stale(sim.pose())


def test_live_track_moves_the_box_and_resets_the_growth_to_the_error_of_its_camera_distance(monkeypatch):
    link, ps, sim, tr = make(monkeypatch)
    move_then_rest(link, sim)                                    # the base moved 0.5 m: the odometry growth alone would make the scan stale
    tr.tracks = {1: res(1, 1, (0.002, 0.0, 0.0), t=1.0, cam_dpos=0.01), 2: res(2, 1, (0.0, 0.001, 0.0), t=1.0, cam_dpos=0.01)}
    tick(link, sim)
    assert [b[0] for b in ps.boxes] == [1, 2] and np.allclose(ps.boxes[0][1], [1.002, 1.0, 0.5])
    assert tr.submits >= 1
    g = link.growth(sim.pose(), obj_id=1)
    assert g["source"] == "tracker" and g["xy"] == 0.003 and g["z"] == 0.001           # camera 1 cm from the reference view: the near-bin error (the odometry growth after 0.5 m is far larger)
    assert link.stale_reason(sim.pose()) is None                 # 3 mm <= the 5 mm the pick absorbs
    t = link.telemetry(sim.pose(), sim.lift_actual(), "ACTIVE", True)
    assert t["track"]["objects"]["1"]["live"] and t["track"]["fps"]["wall_hz"] == 3.0 and not t["stale"] and t["track"]["at_rest"]
    tr.tracks = {1: res(1, 2, (0.002, 0.0, 0.0), t=1.05, cam_dpos=0.2), 2: res(2, 2, t=1.05, cam_dpos=0.2)}      # the camera is 20 cm from the scan view: the far-bin error (9 mm) is over the 5 mm
    sim.t = 1.05
    tick(link, sim)
    assert link.growth(sim.pose(), obj_id=1)["xy"] == 0.009 and "pose error" in link.stale_reason(sim.pose())
    link2, ps2, sim2, tr2 = make(monkeypatch)                    # the base has not moved: the odometry growth (1 mm) is smaller than the tracker error (3 mm), and is kept
    sim2.t = 1.0
    tr2.tracks = {1: res(1, 1, t=1.0), 2: res(2, 1, t=1.0)}
    tick(link2, sim2)
    assert link2.growth(sim2.pose(), obj_id=1)["xy"] == 0.001


def test_lost_after_live_at_rest_is_stale_and_a_reacquired_track_clears_it(monkeypatch):
    link, ps, sim, tr = make(monkeypatch)
    sim.t = 1.0
    tr.tracks = {1: res(1, 1, t=1.0), 2: res(2, 1, t=1.0)}
    tick(link, sim)
    assert link.stale_reason(sim.pose()) is None
    tr.tracks = {1: res(1, 2, ok=False, score=0.1, t=1.1, lost_n=1), 2: res(2, 2, t=1.1)}
    sim.t = 1.1
    tick(link, sim)
    assert not link._track_live(1) and link.stale_reason(sim.pose()) is None       # one lost frame: not yet
    tr.tracks = {1: res(1, 3, ok=False, score=0.1, t=1.2, lost_n=2), 2: res(2, 3, t=1.2)}
    sim.t = 1.2
    tick(link, sim)
    assert "no longer tracked" in link.stale_reason(sim.pose())
    tr.tracks = {1: res(1, 4, t=1.3), 2: res(2, 4, t=1.3)}
    sim.t = 1.3
    tick(link, sim)
    assert link.stale_reason(sim.pose()) is None
    tr.tracks = {1: res(1, 5, score=0.3, t=1.4), 2: res(2, 5, t=1.4)}      # a low score is not a track either
    sim.t = 1.4
    tick(link, sim)
    assert not link._track_live(1)
    tr.tracks = {1: res(1, 6, t=1.5), 2: res(2, 6, t=1.5)}
    sim.t = 2.9                                                   # older than TRACK_FRESH_S
    tick(link, sim)
    assert not link._track_live(1, sim.t)


def test_lost_by_occlusion_is_not_a_reason_but_lost_with_the_background_visible_is(monkeypatch):
    link, ps, sim, tr = make(monkeypatch)
    sim.t = 1.0
    tr.tracks = {1: res(1, 1, t=1.0), 2: res(2, 1, t=1.0)}
    tick(link, sim)
    tr.tracks = {1: res(1, 2, ok=False, score=0.1, t=1.1, lost_n=5, behind=0.0), 2: res(2, 2, t=1.1)}      # something in front of where it was (a hand): occlusion
    sim.t = 1.1
    tick(link, sim)
    assert not link._lost and link.stale_reason(sim.pose()) is None and not link._track_live(1)
    tr.tracks = {1: res(1, 3, ok=False, score=0.1, t=1.2, lost_n=6, behind=0.9), 2: res(2, 3, t=1.2)}      # the support plane / wall is where it was: gone
    sim.t = 1.2
    tick(link, sim)
    assert link._lost.get(1) and "no longer tracked" in link.stale_reason(sim.pose())


def test_lost_while_the_head_moves_is_not_a_reason(monkeypatch):
    link, ps, sim, tr = make(monkeypatch)
    sim.t = 1.0
    tr.tracks = {1: res(1, 1, t=1.0), 2: res(2, 1, t=1.0)}
    tick(link, sim)
    sim.p[1] += 0.02
    sim.t = 1.05
    tick(link, sim)
    tr.tracks = {1: res(1, 2, ok=False, score=0.1, t=1.06, lost_n=5), 2: res(2, 2, t=1.06)}
    tick(link, sim)
    assert not link._lost


def test_moved_object_makes_the_scan_stale_after_n_results_at_rest(monkeypatch):
    link, ps, sim, tr = make(monkeypatch)
    sim.t = 1.0
    tr.tracks = {1: res(1, 1, (0.03, 0.0, 0.0), t=1.0), 2: res(2, 1, t=1.0)}
    tick(link, sim)
    assert link.stale_reason(sim.pose()) is None                  # one result above MOVED_M is not enough (MOVED_N = 2)
    tr.tracks = {1: res(1, 2, (0.03, 0.0, 0.0), t=1.05), 2: res(2, 2, t=1.05)}
    sim.t = 1.05
    tick(link, sim)
    why = link.stale_reason(sim.pose())
    assert why is not None and "moved" in why and "30 mm" in why
    assert ps.boxes and np.allclose(ps.boxes[-2][1], [1.03, 1.0, 0.5])      # the box still follows
    link.enqueue_select(2)
    tick(link, sim)
    assert link.last_reject.startswith("stale")
    link.enqueue_propose()                                                # a rescan clears it
    tick(link, sim)
    tr.serial, tr.tracks = ps.scan_serial, {}                      # TrackFeed.on_scan drops the old tracks
    tick(link, sim)
    assert link.stale_reason(sim.pose()) is None and not link._moved


def test_a_displacement_seen_only_while_the_head_moves_is_not_a_move(monkeypatch):
    link, ps, sim, tr = make(monkeypatch)
    sim.t = 1.0
    for k in range(4):
        sim.p[1] += 0.01
        sim.t += 0.05
        tr.tracks = {1: res(1, k + 1, (0.03, 0.0, 0.0), t=sim.t), 2: res(2, k + 1, t=sim.t)}
        tick(link, sim)
    assert not link._moved and link._moved_n.get(1, 0) == 0


def test_contact_does_not_stale_a_tracked_object_but_a_skill_does(monkeypatch):
    link, ps, sim, tr = make(monkeypatch)
    sim.t = 1.0
    tr.tracks = {1: res(1, 1, t=1.0), 2: res(2, 1, t=1.0)}
    tick(link, sim)
    link._touched = True                                          # contact only (what _track sets from a robot-prop contact)
    assert link.stale_reason(sim.pose()) is None
    link._touched_skill = True                                    # a pick skill ran
    assert "moved" in link.stale_reason(sim.pose())


def test_nothing_is_applied_while_a_pick_runs(monkeypatch):
    link, ps, sim, tr = make(monkeypatch)
    ps.status = "executing"
    tr.tracks = {1: res(1, 1, t=0.0)}
    tick(link, sim)
    assert ps.boxes == [] and tr.submits == 0
    link.close()
    assert tr.closed
