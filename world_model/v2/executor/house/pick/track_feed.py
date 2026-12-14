"""pick/track_feed.py -- threaded live object tracking for the teleop pick.  SIMULATION ONLY; offline (sim-rendered images, a local FoundationPose server).

    feed = TrackFeed(FPConfig(gpu=<the GPU the caller holds a lock on>))
    session.on_scan = feed.on_scan                # the scan's frames + proposals -> onboarding (worker)
    link = PickLink(session, ..., tracker=feed)   # PickLink calls feed.submit(sim) each tick and feed.poll() for the tracked poses

Threads.  ONE worker thread owns everything GPU / EGL: the FoundationPose client (server process on the given GPU), a private head-camera renderer (planners/house/pick/propose.EgoCam,
same camera, depth-noise model and robot self-filter as the scan) and the ObjTracker.  The sim thread only (a) copies the physics state into a hand-off slot when the worker is free
(submit(): one mj_copyData, nothing else; a tick never waits), (b) reads results (poll()).  Frames that arrive while the worker is busy are not queued: the worker always takes the NEWEST
state, so the tracker runs at the rate it can, not at the tick rate.  Onboarding (tens of seconds per object) goes first; until it is done poll() reports no tracks.

The camera pose of a frame = the base pose + lift the SIM gives (`sim.pose()`, truth in the teleop sim: the server has no estimator), through the known head mount (fp_render.head_cam_base).
So the tracker error card excludes the base-pose estimate error; box_error.py's own growth keeps covering that when no track is live.
`eval_truth` (optional callable sim -> dict) is evaluated on the sim thread at submit time and carried to the result for the evaluator; the tracker never reads it.
"""
from __future__ import annotations

import collections
import queue
import threading
import time

import mujoco
import numpy as np

from world_model.v2.perception.house.foundation import obj_tracker as OT
from world_model.v2.perception.house.foundation.pose_fp import Client, FPConfig


class _SnapSim:
    """what EgoCam.snapshot reads off a sim: d, pose(), lift_actual()."""

    def __init__(self, m):
        self.d = mujoco.MjData(m)
        self._base = np.zeros(3)
        self._lift = 0.0
        self.t = 0.0
        self.truth = None

    def pose(self):
        return self._base

    def lift_actual(self):
        return self._lift


class TrackFeed:
    def __init__(self, fp: FPConfig, cfg: OT.TrackCfg | None = None, W=640, H=360, eval_truth=None, log=None, client=None):
        self.fp, self.cfg, self.W, self.H, self.eval_truth = fp, cfg or OT.TrackCfg(), W, H, eval_truth
        self.log = log or (lambda *a: None)
        self._client_arg = client                     # tests: an injected fake client
        self._lock = threading.Lock()
        self._slot = None                             # _SnapSim, created on attach()
        self._pending = False
        self._wake = threading.Event()
        self._onb: queue.Queue = queue.Queue(maxsize=1)      # latest-wins scan pack
        self._stop = threading.Event()
        self._thr = None
        self.ready = threading.Event()                # FoundationPose server warm + renderer built
        self.error = None
        self.serial = None                            # scan serial the tracks belong to
        self.state = "idle"                           # idle | onboarding | tracking
        self._latest: dict = {}                       # id -> newest result dict
        self.onboard_info: dict = {}
        self.history = collections.deque(maxlen=5000)      # every result (for the evaluator)
        self.frames_done = 0
        self.frames_submitted = 0
        self.frames_dropped = 0
        self._t_wall = collections.deque(maxlen=60)   # wall time of the last completed frames
        self._t_sim = collections.deque(maxlen=60)
        self._m = None
        self._robot_geom = None

    # ------------------------------------------------------------------ lifecycle
    def attach(self, sim):
        """bind to the sim's model and start the worker (idempotent).  Sim thread."""
        if self._thr is not None:
            return self
        self._m, self._robot_geom = sim.m, np.array(sim.robot_geom, bool)
        self._slot = _SnapSim(self._m)
        self._thr = threading.Thread(target=self._main, name="objtrack", daemon=True)
        self._thr.start()
        return self

    def wait_ready(self, timeout=600.0):
        if not self.ready.wait(timeout):
            raise TimeoutError("object tracker never became ready")
        if self.error is not None:
            raise RuntimeError(f"object tracker failed to start: {self.error!r}")

    def close(self):
        self._stop.set()
        self._wake.set()
        try:
            self._onb.put_nowait(None)
        except queue.Full:
            pass
        if self._thr is not None:
            self._thr.join(timeout=60)
        self._thr = None

    # ------------------------------------------------------------------ any thread: scan hook
    def on_scan(self, pack):
        """PickSession worker: a scan committed -> drop the old tracks, onboard the new objects."""
        with self._lock:
            self.serial, self.state, self._latest = pack["serial"], "onboarding", {}
        try:
            self._onb.get_nowait()
        except queue.Empty:
            pass
        self._onb.put(pack)
        self._wake.set()

    # ------------------------------------------------------------------ sim thread
    def submit(self, sim):
        """hand the worker the newest physics state if it is free (never blocks, never renders).  -> True if a frame was handed over."""
        if self.state != "tracking" or self._thr is None:
            return False
        with self._lock:
            if self._pending:
                self.frames_dropped += 1
                return False
            mujoco.mj_copyData(self._slot.d, self._m, sim.d)
            self._slot._base = np.array(sim.pose(), float)
            self._slot._lift = float(sim.lift_actual())
            self._slot.t = float(sim.t)
            self._slot.truth = None if self.eval_truth is None else self.eval_truth(sim)
            self._pending = True
            self.frames_submitted += 1
        self._wake.set()
        return True

    def poll(self):
        """-> dict(serial, state, tracks={id: newest result}).  A result is replaced by a newer one; the caller compares result['t'] / ['seq'] to see what is new."""
        with self._lock:
            return dict(serial=self.serial, state=self.state, tracks=dict(self._latest))

    def fps(self):
        """completed frames per second of WALL time and per second of SIM time over the last <= 60 frames (None until two frames)."""
        w, s = list(self._t_wall), list(self._t_sim)
        if len(w) < 2:
            return None
        return dict(wall_hz=(len(w) - 1) / max(w[-1] - w[0], 1e-9), sim_hz=(len(s) - 1) / max(s[-1] - s[0], 1e-9) if s[-1] > s[0] else None)

    # ------------------------------------------------------------------ worker
    def _main(self):
        cam = client = None
        try:
            from world_model.v2.planners.house.pick import propose as PR

            class _S:
                pass
            s = _S()
            s.m, s.robot_geom = self._m, self._robot_geom
            cam = PR.EgoCam(s, self.W, self.H)
            client = self._client_arg or Client(sizes=[f"{self.W}x{self.H}"], maxwh=(self.W, self.H), cfg=self.fp, warmup_iters=3)
            client.warmup()
            tracker = OT.ObjTracker(client, self.cfg)
        except BaseException as e:      # noqa: BLE001 -- surfaced by wait_ready()
            self.error = e
            self.ready.set()
            self._cleanup(cam, client)
            return
        self.ready.set()
        seq = 0
        try:
            while not self._stop.is_set():
                self._wake.wait(0.5)
                self._wake.clear()
                try:
                    pack = self._onb.get_nowait()
                except queue.Empty:
                    pack = False
                if pack is None:
                    break
                if pack:
                    t0 = time.perf_counter()
                    with self._lock:
                        self._pending = False
                    try:
                        info = tracker.onboard(pack)
                    except BaseException as e:      # noqa: BLE001
                        info = dict(error=repr(e)[:200])
                        self.log(f"onboarding failed: {e!r}")
                    with self._lock:
                        if self.serial == pack["serial"]:
                            self.onboard_info = dict(info=info, serial=pack["serial"], wall_s=time.perf_counter() - t0)
                            self.state = "tracking" if tracker.objs else "idle"
                    continue
                with self._lock:
                    take = self._pending and self.state == "tracking"
                if not take:
                    continue
                with self._lock:                                          # copy the slot into the camera's private data under the lock (the sim thread writes the slot under it too)
                    org, R, base, lift = cam.snapshot(self._slot)
                    t_sim, truth = self._slot.t, self._slot.truth
                    self._pending = False
                t0 = time.perf_counter()
                fr = cam.render((org, R, base, lift), seed=int(t_sim * 1000) % (1 << 30))
                frame = dict(rgb=fr["rgb"], depth=fr["depth"], K=fr["K"], T_cw=OT.T_cam_in_world_cv(org, R), t=t_sim, truth=truth)
                t_render = time.perf_counter() - t0
                res = tracker.process(frame)
                seq += 1
                now = time.perf_counter()
                with self._lock:
                    if self.serial == tracker.serial:
                        for r in res:
                            r.update(seq=seq, render_ms=1e3 * t_render, wall_done=now)
                            self._latest[r["id"]] = r
                            self.history.append(r)
                    self.frames_done += 1
                    self._t_wall.append(now)
                    self._t_sim.append(t_sim)
        finally:
            self._cleanup(cam, client)

    def _cleanup(self, cam, client):
        for fn in (getattr(cam, "close", None), getattr(client, "close", None) if self._client_arg is None else None):
            try:
                if fn is not None:
                    fn()
            except Exception:      # noqa: BLE001
                pass
