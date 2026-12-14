"""teleop/web/pick_link.py -- bridge between the browser teleop and house/pick PickSession (PROTOCOL_BETA.md section 2).  SIMULATION ONLY.

Threading: websocket handlers only call enqueue_*() (thread-safe queue).  Everything that touches the PickSession runs on the SIM THREAD:
    pre_tick(sim, enabled, latched, watchdog, ep_state, ready)   drain the queue, cancel-on-stop guard, cache the status
    interlock(cmd)                                               zero base twist / lift / jog while a skill runs (returns a COPY)
    step(sim)                                                    ps.step(sim) -- once per tick, before sim.tick()
    telemetry(pose, lift_h, ep_state, enabled)                   JSON-safe dict for the `pick` key
    on_disconnect()                                              cancel a running skill (client gone)
"""
from __future__ import annotations

import dataclasses
import math
import queue

import numpy as np

from world_model.v2.backends.house.teleop.web import box_error as BE
from world_model.v2.perception.house.foundation import obj_tracker as OT

FRAME = (640, 360)                 # head camera pixels (boxes are in these)
# The fixed STALE_POS_M 0.02 / STALE_YAW_DEG 1.0 / STALE_LIFT_M 0.01 (ASSUMED, user-approved 2026-11-12; see git history) are gone from the decision:
# USER 2026-12-09 ("everything should"): staleness = accumulated pose-estimate error > what the pick absorbs, or the object may have moved -- backends/house/teleop/web/box_error.py.
SCAN_LIFT_M = 0.0                  # USER 2026-12-10 ("Approved those stuff").  Default for the NERO pick (server --pick-scan-lift auto), PickLink(scan_lift=...).  Lowest lift of the sweep at the h5 worktop
                                   # stand-off (stand-off lift 0.257 m, NERO hands held) that saw the cube and the bottle in full: lift 0.0 -> narrow sides 5.4 / 4.5 cm, 0.1 -> 5.1 / 4.4 cm (true 5.0 / 4.8);
                                   # at 0.257 -> 1.1 / 2.5 cm (the held hands cover the props), 0.4 -> 3.6 / 4.3 cm.  See the 12-09 report for the other stand-offs.
SCAN_LIFT_TOL_M = 0.005            # USER 2026-12-10 ("Approved those stuff"): the lift counts as arrived within this of its target
SCAN_STALL_DLIFT_M = 0.0002        # USER 2026-12-10 ("Approved those stuff"): the lift moved less than this in a tick while commanded ...
SCAN_STALL_TICKS = 150             # USER 2026-12-10 ("Approved those stuff"): ... for this many ticks (3 s of sim time) = stalled
SCAN_LIFT_VMAX = 0.06              # [m/s] the shield's own lift clamp (teleop/sim.py LIFT_V_MAX 0.12, shield clamps to 0.06)
REST_S = 0.5                       # USER 2026-12-10 ("Approved those stuff"): the head counts as at rest this long [sim s] after the base / lift last moved (moved / lost decisions are taken at rest only)
REST_EPS = (1e-4, 1e-3, 1e-4)      # USER 2026-12-10 ("Approved those stuff"): per-tick base xy [m], base yaw [rad] and lift [m] change above which the head counts as moving
TRACK_FRESH_S = 1.0                # USER 2026-12-10 ("Approved those stuff"): a tracked pose older than this [sim s] is a lost track (the box falls back to the odometry growth)
RUNNING = ("planning", "ready", "executing", "cancelling", "recovering")        # `ready` = plan done, skill not yet instantiated
INTERLOCK = ("planning", "ready", "executing", "cancelling", "recovering")      # statuses that zero the operator's motion (PROTOCOL 2; `ready` too: the skill starts in this tick's ps.step and expects a still base)
SELECTABLE = ("idle", "failed")                                   # select is refused while an object is held (holding / done: release first) or a pick runs
HELD = ("holding", "done")
FAIL_HELP = {                                                     # skill / planner fail code -> (what happened, what to do), operator-readable
    "UNREACHABLE": ("The arm cannot reach the object.", "Move the base closer, rescan and select again."),
    "COLLISION": ("The arm path is blocked.", "Move the base to clear the way, rescan and select again."),
    "NO_GRASP": ("The jaws closed on nothing.", "Rescan and select again."),
    "SLIP": ("The object slipped out of the grip.", "Rescan and select again."),
    "TIMEOUT": ("The arm did not reach its goal in time.", "Rescan and select again; move the base closer if it repeats."),
    "CANCELLED": ("The pick was cancelled.", "Rescan and select again."),
    "PLAN_ERROR": ("The planner failed.", "Rescan and select again."),
    "NO_GRASP_FIT": ("No grasp fits this object.", "Select another object."),
    "PAYLOAD": ("The object is too heavy for the arm.", "Select another object."),
    "INFEASIBLE": ("This object cannot be picked.", "Select another object."),
    "UNAVAILABLE": ("The object is no longer in the scan.", "Rescan and select again."),
}


def fail_help(error):
    """`error` is the session string 'CODE: message' (or None) -> {code, message, action} or None; an unknown code gets a generic text."""
    if not error:
        return None
    code = str(error).split(":", 1)[0].strip()
    msg, act = FAIL_HELP.get(code, ("The pick failed.", "Rescan and select again."))
    return dict(code=code, message=msg, action=act)
PROP_KEYS = ("id", "label", "box2d", "mode", "arm", "feasible", "why")
NERO_PROP_KEYS = ("check", "refusal")             # arms=nero: feasible is None until the planner ran ("unchecked"), then True / False with the refusal code and reason


def zero_cmd(cmd, motion_only=True):
    """copy of `cmd` with base twist, lift velocity and tray jog zeroed (and grasp/release too when motion_only is False).  Never mutates `cmd`."""
    kw = dict(twist=np.zeros_like(np.asarray(cmd.twist, float)), lift_v=0.0, jog=np.zeros_like(np.asarray(cmd.jog, float)))
    if not motion_only:
        kw.update(grasp=False, release=False)
    return dataclasses.replace(cmd, **kw)


def clean(o):
    """recursively JSON-safe: numpy -> python, non-finite floats -> None, tuples -> lists."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    return o


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class PickLink:
    def __init__(self, session, reach=None, path=None, scan_lift=None, tracker=None):
        self.ps = session
        self.tracker = tracker           # executor/house/pick/track_feed.TrackFeed or None (default: nothing below the `tracker` lines runs).  USER 2026-12-09 "everything should": track every proposed object after the scan
        self._trk = {}                   # id -> newest accepted track dict(c_world, dyaw, score, t, disp, seq) of the CURRENT scan
        self._trk_seq = {}               # id -> last result seq looked at
        self._moved = {}                 # id -> displacement [m] once the tracked centroid left its scan pose by more than OT.MOVED_M (sticky until the next scan)
        self.scan_lift = None if scan_lift is None else float(scan_lift)   # None = scan at the lift the operator has (default).  Else: lower the lift to this value, scan, return it (see _scan_step)
        self._scan = None                # None | dict(phase=down|scan|up, back=<lift to return to>)
        self.scan_note = ""               # why the scan lift sequence deviated (stall), shown in the telemetry
        self._lift = 0.0                 # sim.lift_actual() as of this tick
        self.reach = reach               # reach_query.ReachQuery or None (read-only "can I pick it from here?" planner on a copy of the sim)
        self.path = path                 # path_query.PathQuery or None (read-only "is the path to <surface> clear?" route check on a copy of the shield grid)
        self.q: queue.Queue = queue.Queue()
        self.last_reject = ""
        self.snap_pose = None            # (x, y, yaw, lift) of the snapshot behind the proposals on screen (the session reports it)
        self.status = "idle"             # cached on the sim thread
        # state-estimate bookkeeping (box_error.py): base path integrated every tick, its value at the scan request, whether the scan may be out of date because something was touched
        self._prev_xy = None             # last base pose (x, y, yaw) seen by _track
        self._odo = [0.0, 0.0]           # path length [m], rotation [rad] since the link was built
        self._req_odo = (0.0, 0.0)       # _odo when the running / last scan was requested
        self._scan_odo = (0.0, 0.0)      # _odo at the scan behind the boxes on screen
        self._seen_serial = None
        self._seen_pose = None           # proposals_pose() last seen (a change = a new scan committed)
        self._touched = False            # the robot touched a prop (or a pick skill ran) since the scan: the boxes may be wrong
        self._now = 0.0                  # sim time of the last pre_tick (track freshness)
        self._prev_state = None          # (x, y, yaw, lift) of the previous tick
        self._last_move_t = -1e9         # sim time the base / lift last moved
        self._moved_n = {}               # id -> consecutive at-rest results with the tracked centroid more than OT.MOVED_M from its scan pose
        self._lost = {}                  # id -> True while an object that had a live track has lost it at rest (it may have moved)
        self._had_live = set()
        self._touched_skill = False      # ... a pick skill ran (the contact-only case is superseded by a live track of the object)
        self._loc_cfg = None             # LocCfg of sim.loc when the sim runs the PoseEstimator, else None (box_error then uses LocCfg() defaults)
        self._pose_source = "truth: LocCfg() defaults model"
        self._prop_geoms = None

    # ------------------------------------------------------------------ any thread
    def enqueue_propose(self):
        self.q.put(("propose", None))

    def enqueue_select(self, obj_id):
        self.q.put(("select", obj_id))

    def enqueue_cancel(self):
        self.q.put(("cancel", None))

    def enqueue_reach(self, job):
        """read-only reach query (pick_reach): the sim thread snapshots the sim, a worker plans on the copy.  Never selects or moves anything."""
        self.q.put(("reach", job))

    def enqueue_path(self, job):
        """read-only path query (path_query): the sim thread snapshots the shield grid, a worker checks the route on the copy.  Never moves or selects anything."""
        self.q.put(("path", job))

    # ------------------------------------------------------------------ sim thread
    def _status(self):
        try:
            return str(self.ps.state().get("status", "idle"))
        except Exception:      # noqa: BLE001
            return "idle"

    def running(self):
        return self.status in RUNNING

    # ------------------------------------------------------------------ state estimate (USER 2026-12-09, "everything should"): see box_error.py
    def _track(self, sim):
        """integrate the base path (every tick), notice a new scan, notice contact with a prop (sim thread)."""
        pf = getattr(sim, "pose", None)
        if pf is not None:
            p = np.asarray(pf(), float)
            if self._prev_xy is not None:
                self._odo[0] += float(math.hypot(p[0] - self._prev_xy[0], p[1] - self._prev_xy[1]))
                self._odo[1] += abs(_wrap(float(p[2]) - self._prev_xy[2]))
            self._prev_xy = (float(p[0]), float(p[1]), float(p[2]))
        loc = getattr(sim, "loc", None)
        if loc is not None:
            self._loc_cfg, self._pose_source = loc.cfg, "estimator: sim.loc (its LocCfg)"
        self._sync_scan()
        if self.status in ("executing", "holding", "done", "recovering", "cancelling"):
            self._touched = self._touched_skill = True       # a pick skill ran since the scan: the object was handled (a planner refusal, status failed without a skill, is not a touch)
        elif self.status not in RUNNING and getattr(sim, "d", None) is not None and getattr(sim, "robot_geom", None) is not None and self._contacts_prop(sim):
            self._touched = True

    def _note_motion(self, sim):
        """sim thread: remember when the base / lift last moved (the tracker's error depends on it)."""
        if self.tracker is None:
            return
        pf, lf = getattr(sim, "pose", None), getattr(sim, "lift_actual", None)
        if pf is None or lf is None:
            return
        p = np.asarray(pf(), float)
        st = (float(p[0]), float(p[1]), float(p[2]), float(lf()))
        if self._prev_state is not None:
            q = self._prev_state
            if math.hypot(st[0] - q[0], st[1] - q[1]) > REST_EPS[0] or abs(_wrap(st[2] - q[2])) > REST_EPS[1] or abs(st[3] - q[3]) > REST_EPS[2]:
                self._last_move_t = self._now
        self._prev_state = st

    def _at_rest(self, t=None):
        """the head has not moved for REST_S sim seconds before `t` (default now)."""
        t = self._now if t is None else t
        return (t - self._last_move_t) > REST_S

    def _tracks(self, sim):
        """sim thread: hand the tracker the newest sim state, apply its newest poses (box follows the tracked pose; growth = the tracker error; displacement > MOVED_M = moved).
        Nothing is applied while a pick runs or an object is held (the planner has read the boxes; a box must not change under a plan)."""
        tr = self.tracker
        if tr is None or self.snap_pose is None or self.status not in SELECTABLE:
            return
        if self._scan is None:
            tr.submit(sim)
        pl = tr.poll()
        if pl["serial"] != getattr(self.ps, "scan_serial", None):
            return
        for oid, r in pl["tracks"].items():
            if r["seq"] <= self._trk_seq.get(oid, -1):
                continue
            self._trk_seq[oid] = r["seq"]
            rest = self._at_rest(float(r["t"]))
            if not (r["ok"] and r["score"] >= OT.SCORE_MIN):
                self._trk.pop(oid, None)                              # a lost frame ends the live track: the odometry growth applies again
                b = r.get("behind")
                if oid in self._had_live and rest and int(r.get("lost_n") or 0) >= OT.LOST_N and b is not None and b == b and b >= OT.BEHIND_MIN:
                    self._lost[oid] = True                            # seen before, the camera now sees what is behind where it was, head still: it moved (an occluded object -- observed depth in front -- is not this)
                continue
            if self.ps.set_box_pose(oid, r["c_world"], r["dyaw"]):
                self._trk[oid] = dict(c_world=r["c_world"], dyaw=r["dyaw"], score=r["score"], t=float(r["t"]), disp=np.asarray(r["disp"], float), seq=r["seq"], rest=rest, cam_dpos=r.get("cam_dpos"), cam_drot=r.get("cam_drot"))
                self._had_live.add(oid)
                self._lost.pop(oid, None)
                dd = float(np.linalg.norm(r["disp"]))
                if rest and dd > OT.MOVED_M:                          # moved only when seen so at rest, OT.MOVED_N results in a row (the head's own motion makes the tracked pose wander)
                    self._moved_n[oid] = self._moved_n.get(oid, 0) + 1
                    if self._moved_n[oid] >= OT.MOVED_N and oid not in self._moved:
                        self._moved[oid] = dd
                elif rest:
                    self._moved_n[oid] = 0

    def _sync_scan(self):
        pose = self.ps.proposals_pose()
        ser = getattr(self.ps, "scan_serial", None)            # a rescan from the very same pose gives the same pose tuple: the serial tells it apart
        if pose != self._seen_pose or ser != self._seen_serial:
            self._seen_pose, self._seen_serial = pose, ser
            if pose is not None:
                self._scan_odo = self._req_odo               # a new scan committed: its snapshot was taken at the request
                self._touched = self._touched_skill = False
                self._trk, self._trk_seq, self._moved = {}, {}, {}
                self._moved_n, self._lost, self._had_live = {}, {}, set()

    def _contacts_prop(self, sim):
        """MODEL of a contact detector: any sim contact between a robot geom and a prop (freejoint body pp_*) geom."""
        import mujoco
        m, d = sim.m, sim.d
        if self._prop_geoms is None:
            pb = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("pp_")}
            self._prop_geoms = np.array([int(m.geom_bodyid[g]) in pb for g in range(m.ngeom)])
        rg = np.asarray(sim.robot_geom, bool)
        for i in range(int(d.ncon)):
            g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
            if (rg[g1] and self._prop_geoms[g2]) or (rg[g2] and self._prop_geoms[g1]):
                return True
        return False

    def growth(self, pose, rng=None, obj_id=None):
        """per-side box growth now (box_error.growth) -- None before the first scan.  d / th = path since the scan, never less than the straight-line displacement from the scan pose.
        With a live track of `obj_id` the growth is the smaller of the odometry growth and the tracker's own error for that camera distance (OT.TRACK_ERR_XY_BINS, MEASURED): the box is where the tracker sees the object."""
        if self.snap_pose is None:
            return None
        x, y, yaw, _ = self.snap_pose
        d = max(self._odo[0] - self._scan_odo[0], math.hypot(pose[0] - x, pose[1] - y))
        th = max(self._odo[1] - self._scan_odo[1], abs(_wrap(float(pose[2]) - yaw)))
        if rng is None:
            rs = [math.hypot(float(p["centroid"][0]), float(p["centroid"][1])) for p in self.ps.proposals_raw() if p.get("centroid") is not None] if hasattr(self.ps, "proposals_raw") else []
            rng = max(rs) if rs else 1.0
        g = BE.growth(self._loc_cfg, d, th, rng)
        if obj_id is not None and self._track_live(obj_id):
            t = self._trk[obj_id]
            g = dict(g, xy=min(g["xy"], OT.track_err_xy(t.get("cam_dpos"), t.get("cam_drot"))), z=min(g["z"], OT.TRACK_ERR_Z_M), source="tracker")      # the better of the two estimates (never staler than without a tracker)
        return g

    def _track_live(self, obj_id, now=None):
        """a good (score >= OT.SCORE_MIN) tracked pose of `obj_id` for the current scan that is not older than TRACK_FRESH_S sim seconds."""
        t = self._trk.get(obj_id)
        if t is None:
            return False
        return now is None or (now - t["t"]) <= TRACK_FRESH_S

    def _cands(self):
        """ids of the proposals a pick may still be asked for (everything not refused)."""
        return [p["id"] for p in self.ps.proposals() if p.get("feasible") is not False]

    def stale_reason(self, pose, lift_h=None):
        """None = the boxes are usable; else why not.  `lift_h` is accepted for the old signature and ignored (a lift change is not a reason).
        With a tracker: an object whose tracked centroid left its scan pose by more than OT.MOVED_M makes the scan stale (it moved); an object with a live track is judged by the tracker's
        error, and a mere contact with it no longer counts (the track observes where it is); every other object by the odometry growth and the touched flag, as without a tracker."""
        if self.snap_pose is None:
            return "no scan pose" if self.ps.proposals() else None
        if self.tracker is None:
            return BE.stale_reason(self.growth(pose), self._touched)
        if self._moved:
            oid, dd = next(iter(self._moved.items()))
            return f"object moved ({dd * 1e3:.0f} mm from the scan pose, tracked) -- object {oid}"
        if self._lost:
            return f"object {next(iter(self._lost))} no longer tracked (seen before, lost with the head at rest: it may have moved)"
        ids = self._cands()
        if not ids:
            return BE.stale_reason(self.growth(pose), self._touched)
        now = self._now
        for oid in ids:
            live = self._track_live(oid, now)
            r = BE.stale_reason(self.growth(pose, obj_id=oid), self._touched_skill if live else self._touched)
            if r is not None:
                return r
        return None

    def is_stale(self, pose, lift_h=None):
        return self.stale_reason(pose, lift_h) is not None

    def _reject(self, why):
        self.last_reject = why

    def _gate(self, enabled, ep_state, ready):
        """rejection reason shared by scan and select (not ready / episode not ACTIVE / not armed), or None."""
        if not ready:
            return "not ready"
        if ep_state is not None and ep_state != "ACTIVE":
            return f"episode not active ({ep_state})"
        if not enabled:
            return "not armed"
        return None

    def _propose(self, sim, enabled, ep_state, ready):
        why = self._gate(enabled, ep_state, ready)
        if why is None and self.running():
            why = f"pick busy ({self.status})"
        if why is None and (self.ps.propose_busy() or self._scan is not None):
            why = "scan already running"
        if why is not None:
            return self._reject(why)
        if self.scan_lift is not None and abs(sim.lift_actual() - self.scan_lift) > SCAN_LIFT_TOL_M:
            self._lift = float(sim.lift_actual())
            self.scan_note = ""
            self._scan = dict(phase="down", back=self._lift)        # lift first; the scan itself starts in _scan_step once it arrived
        else:
            self._req_odo = tuple(self._odo)
            self.ps.propose(sim, blocking=False)
        self.last_reject = ""

    def _scan_step(self, sim, enabled):
        """scan-lift sequence on the sim thread: down to scan_lift -> scan -> back to the lift the operator had.  The staleness rule is NOT touched: the scan records the lift it ran at
        (snap_pose[3]), so after the return the boxes are stale by the lift rule unless scan_lift is the operator's lift."""
        sc = self._scan
        if sc is None:
            return
        prev = self._lift
        self._lift = float(sim.lift_actual())
        moving = sc["phase"] in ("down", "up")
        sc["still"] = sc.get("still", 0) + 1 if moving and abs(self._lift - prev) < SCAN_STALL_DLIFT_M else 0
        stalled = sc["still"] >= SCAN_STALL_TICKS             # the lift cannot go on (a hand on the furniture, the shield): scan where it is / stay where it is
        if stalled:
            sc["still"] = 0
            self.scan_note = f"lift stalled at {self._lift:.3f} m going {sc['phase']} (target {self.scan_lift if sc['phase'] == 'down' else sc['back']:.3f})"
        if not enabled and sc["phase"] in ("down", "scan"):
            sc["phase"] = "up"                                    # disarmed: go back, no scan
        if sc["phase"] == "down" and (abs(self._lift - self.scan_lift) <= SCAN_LIFT_TOL_M or stalled):
            self._req_odo = tuple(self._odo)
            self.ps.propose(sim, blocking=False)
            sc["phase"] = "scan"
        elif sc["phase"] == "scan" and not self.ps.propose_busy():
            if not self.ps.proposals() and not sc.get("fb"):
                sc["fb"] = True                                   # the low scan saw nothing (h5 dining: the mug is hidden below the table edge): go back and scan at the operator's lift
                self.scan_note = f"scan at lift {self._lift:.3f} m found no object: rescanned at {sc['back']:.3f} m"
            sc["phase"] = "up"
        elif sc["phase"] == "up" and (abs(self._lift - sc["back"]) <= SCAN_LIFT_TOL_M or stalled):
            if sc.get("fb") and not sc.get("fb_done"):
                sc["fb_done"] = True
                self._req_odo = tuple(self._odo)
                self.ps.propose(sim, blocking=False)
                sc["phase"] = "scan"
            else:
                self._scan = None

    def _select(self, sim, obj_id, enabled, ep_state, ready):
        """accept/reject rules of PROTOCOL 2; the reason of a rejection goes to last_reject."""
        why = self._gate(enabled, ep_state, ready)
        if why is not None:
            return self._reject(why)
        if self.status in HELD:
            return self._reject("object held: cancel to release it first")
        if self.status not in SELECTABLE:
            return self._reject(f"pick busy ({self.status})")
        if self._scan is not None:
            return self._reject("scan running")
        prop = next((p for p in self.ps.proposals() if p.get("id") == obj_id), None)
        if prop is None:
            return self._reject(f"no proposal {obj_id}")
        if prop.get("feasible") is False or "feasible" not in prop:
            return self._reject(f"infeasible: {prop.get('why', '')}")
        why = self.stale_reason(sim.pose())
        if why is not None:
            return self._reject(f"stale proposals: scan again ({why})")
        g = self.growth(sim.pose(), obj_id=obj_id)
        self.ps.box_growth = None if g is None else dict(xy=g["xy"], z=g["z"])   # the planner plans against the grown box at the scan's world pose (session._plan_nero)
        if not self.ps.request_with_snapshot(sim, obj_id):
            return self._reject("session refused (previous plan still finishing, try again)")
        self.last_reject = ""

    def pre_tick(self, sim, enabled, latched=False, watchdog=False, ep_state=None, ready=True):
        self.status = self._status()                          # fresh before the select rules look at it
        self.snap_pose = self.ps.proposals_pose()
        self._now = float(getattr(sim, "t", 0.0))
        self._note_motion(sim)
        self._track(sim)
        self._tracks(sim)
        self._scan_step(sim, bool(enabled))
        while True:
            try:
                kind, arg = self.q.get_nowait()
            except queue.Empty:
                break
            if kind == "propose":
                self._propose(sim, bool(enabled), ep_state, ready)
            elif kind == "select":
                self._select(sim, arg, bool(enabled), ep_state, ready)
            elif kind == "cancel":
                self.ps.cancel()
            elif kind == "reach" and self.reach is not None:
                self.reach.submit(sim, arg)
            elif kind == "path" and self.path is not None:
                self.path.submit(sim, arg)
        self.snap_pose = self.ps.proposals_pose()
        self.status = self._status()
        if self.running() and self.status not in ("cancelling", "recovering") and (not enabled or latched or watchdog):
            self.ps.cancel()                                  # Esc / disarm / watchdog: release + retreat
            self.status = self._status()

    def reset(self):
        """episode reset / rebuild: proposals, selection, stale flag, skill, plan generation, interlock and status back to idle."""
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.ps.reset()
        self.snap_pose, self.last_reject, self.status = None, "", "idle"
        self._scan = None
        self.scan_note = ""
        self._touched, self._seen_pose, self._seen_serial, self._scan_odo, self._req_odo = False, None, None, (0.0, 0.0), tuple(self._odo)
        self._touched_skill = False
        self._trk, self._trk_seq, self._moved = {}, {}, {}
        self._moved_n, self._lost, self._had_live = {}, {}, set()

    def on_disconnect(self):
        if self.running() and self.status not in ("cancelling", "recovering"):
            self.ps.cancel()
            self.status = self._status()

    def interlock(self, cmd):
        if self._scan is not None:                              # the scan-lift sequence drives the lift; the operator's base / lift / jog motion is zeroed meanwhile
            sc = self._scan
            tgt = self.scan_lift if sc["phase"] == "down" else sc["back"] if sc["phase"] == "up" else self._lift
            err = tgt - self._lift
            v = 0.0 if abs(err) <= SCAN_LIFT_TOL_M else float(np.sign(err)) * min(SCAN_LIFT_VMAX, max(0.015, 1.5 * abs(err)))
            return dataclasses.replace(zero_cmd(cmd), lift_v=v)
        return zero_cmd(cmd) if self.status in INTERLOCK else cmd

    def step(self, sim):
        self.ps.step(sim)
        self.status = self._status()

    def telemetry(self, pose, lift_h, ep_state=None, enabled=True):
        st = self.ps.state()
        self.snap_pose = self.ps.proposals_pose()
        self._sync_scan()                             # read AFTER the proposals, in the same call: pre_tick caches it once per tick, so a scan that committed later in that tick showed boxes with snap_pose None (stale=True for one tick)
        props = [{k: p.get(k) for k in PROP_KEYS + tuple(k for k in NERO_PROP_KEYS if k in p)} for p in st.get("proposals", [])]
        why = self.stale_reason(pose, lift_h)
        stale = why is not None
        g = self.growth(pose)
        track = None if self.tracker is None else self._track_telemetry()
        ready = bool((ep_state is None or ep_state == "ACTIVE") and enabled and st.get("status") in SELECTABLE and self._scan is None
                     and any(p["feasible"] is not False for p in props) and not stale)
        return clean(dict(status=st.get("status"), selected=st.get("selected"), error=st.get("error"), error_help=fail_help(st.get("error")) if st.get("status") == "failed" else None,
                          scanning=bool(self.ps.propose_busy()) or self._scan is not None, skill=st.get("skill"), proposals=props,
                          frame=list(FRAME), snap_pose=None if self.snap_pose is None else list(self.snap_pose), stale=stale, stale_reason=why, ready_to_pick=ready,
                          growth=None if g is None else dict(xy_mm=round(g["xy"] * 1e3, 2), z_mm=round(g["z"] * 1e3, 2), path_m=round(g["d"], 3), rot_rad=round(g["th"], 4), absorb_mm=BE.ABSORB_M * 1e3,
                                                               pose_source=self._pose_source),
                          last_reject=self.last_reject, scan_note=self.scan_note, backend=st.get("backend"), planner=st.get("planner"), **({} if track is None else dict(track=track))))

    def _track_telemetry(self):
        """JSON-safe tracker summary for the HUD / evaluators: state, rates, per-object live flag, score, displacement from the scan pose, moved flag."""
        pl = self.tracker.poll()
        fps = self.tracker.fps() if hasattr(self.tracker, "fps") else None
        objs = {}
        for oid, r in pl["tracks"].items():
            t = self._trk.get(oid)
            objs[str(oid)] = dict(live=bool(t is not None and self._track_live(oid, self._now)), ok=bool(r["ok"]), score=r.get("score"), mode=r.get("mode"), lost_n=r.get("lost_n"),
                                  disp_mm=None if r.get("disp") is None else [round(float(v) * 1e3, 1) for v in r["disp"]], moved=oid in self._moved,
                                  err_mm=dict(xy=None if t is None else round(OT.track_err_xy(t.get("cam_dpos"), t.get("cam_drot")) * 1e3, 2), z=round(OT.TRACK_ERR_Z_M * 1e3, 2)),
                                  lost=oid in self._lost, fit=r.get("fit"))
        return dict(state=pl["state"], serial=pl["serial"], fps=fps, objects=objs, at_rest=self._at_rest(), score_min=OT.SCORE_MIN, fit_min=OT.FIT_MIN, moved_mm=OT.MOVED_M * 1e3)

    def close(self):
        if self.tracker is not None:
            try:
                self.tracker.close()
            except Exception:      # noqa: BLE001
                pass
        if self.reach is not None:
            self.reach.close()
        if self.path is not None:
            self.path.close()
        try:
            self.ps.close()
        except Exception:      # noqa: BLE001
            pass
