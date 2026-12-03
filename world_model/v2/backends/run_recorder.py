"""backends/run_recorder.py -- Foxglove run recorder: one MCAP file per sim run (SIMULATION ONLY, offline file, no network).

HOW TO OPEN (free open-source Foxglove Studio / Lichtblick): "Open local file(s)" -> pick the .mcap.  Nothing is uploaded or served.
  - 3D panel : /tf (every body of the model, world -> body) and /scene (boxes: world geoms in "world", carried-body geoms frame-locked to their body);
               add /base/pose_driven and /base/path_planned (PoseInFrame) when the base is a swerve base.
  - Plot panel: /joints/torque.left[0..6], .right[0..6] (actuator force, Nm), /claw/force.left, .right (gripper actuator force, N),
               /base/speed_acc (speed, acc, and the command box limits as fields).
  - Log panel : /events (foxglove.Log: U flags from ep.track["viol_all"] on first sight, plus anything the caller passes to `event`).
  - Raw Messages panel: /meta (task, world, seed, git rev, plan, assumptions, missing_topics, per-topic message counts).

TOPICS (log time = sim time d.time, in ns from sim t=0; schemas are JSON; foxglove.* names are the well-known ones):
  /tf foxglove.FrameTransform | /scene foxglove.SceneUpdate | /base/pose_driven, /base/path_planned foxglove.PoseInFrame |
  /joints/torque, /base/speed_acc, /claw/force plain JSON | /events foxglove.Log | /meta plain JSON.
A topic with no data is NOT written; it is listed in /meta "missing_topics" with the reason.  Nothing is invented or interpolated.

USE (opt-in; a run that does not call attach() is unchanged):
    rec = attach(ep, "run.mcap", every=EVERY_STEPS, meta=dict(task=..., world=..., seed=..., plan=[...]))
    ... run the episode ...   rec.event("verdict", row="spill", ok=True)   rec.close()
The recorder is a read-only step hook (`ep.step_hooks`, called after each control step).  It never writes to ep.m / ep.d and never calls mj_forward.

Episode fields read (duck-typed; any missing one only drops its topic): ep.m, ep.d (MuJoCo), ep.track (viol_all / viol), ep.carried (body ids of the
carried object), ep.sb (SwerveBase: pose()), ep.driver.pf (MPCFollower: box, p0, f, t, T, kind, dir, c0), ep.tau_lim (per-joint limit [Nm]).
speed / acceleration are finite differences of the RECORDED base poses (sample spacing = every * control dt), not the monitor's 0.05 s window.
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from mcap.writer import Writer

EVERY_STEPS = 5           # record every K control steps; control dt = 5 ms, so K = 5 -> 40 Hz (inside the 20-50 Hz target)
ASSUMPTIONS = "SIMULATION; recorded values, no bounds implied"
SIDES = ("left", "right")
LOG_LEVEL = dict(debug=1, info=2, warning=3, error=4)
_EPS_POSE = 1e-9          # a body is re-sent to /tf only when its pose changed by more than this (the first sample sends every body)

_TS = {"type": "object", "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}}
_V3 = {"type": "object", "properties": {k: {"type": "number"} for k in "xyz"}}
_Q = {"type": "object", "properties": {k: {"type": "number"} for k in "xyzw"}}
_POSE = {"type": "object", "properties": {"position": _V3, "orientation": _Q}}
_COL = {"type": "object", "properties": {k: {"type": "number"} for k in "rgba"}}
_NUMS = {"type": "array", "items": {"type": "number"}}

SCHEMAS = {
    "foxglove.FrameTransform": {"type": "object", "properties": {
        "timestamp": _TS, "parent_frame_id": {"type": "string"}, "child_frame_id": {"type": "string"}, "translation": _V3, "rotation": _Q}},
    "foxglove.PoseInFrame": {"type": "object", "properties": {"timestamp": _TS, "frame_id": {"type": "string"}, "pose": _POSE}},
    "foxglove.SceneUpdate": {"type": "object", "properties": {
        "deletions": {"type": "array", "items": {"type": "object"}},
        "entities": {"type": "array", "items": {"type": "object", "properties": {
            "timestamp": _TS, "frame_id": {"type": "string"}, "id": {"type": "string"}, "lifetime": _TS, "frame_locked": {"type": "boolean"},
            "metadata": {"type": "array", "items": {"type": "object"}},
            **{k: {"type": "array", "items": {"type": "object"}} for k in ("arrows", "spheres", "cylinders", "lines", "triangles", "texts", "models")},
            "cubes": {"type": "array", "items": {"type": "object", "properties": {"pose": _POSE, "size": _V3, "color": _COL}}}}}}}},
    "foxglove.Log": {"type": "object", "properties": {
        "timestamp": _TS, "level": {"type": "integer"}, "message": {"type": "string"}, "name": {"type": "string"},
        "file": {"type": "string"}, "line": {"type": "integer"}}},
    "bimanual.JointTorque": {"type": "object", "properties": {"t": {"type": "number"}, "left": _NUMS, "right": _NUMS, "limit": _NUMS}},
    "bimanual.BaseSpeedAcc": {"type": "object", "properties": {k: {"type": "number"} for k in (
        "t", "speed", "acc", "yaw_rate", "v_max", "a_max", "w_max", "alpha_max")}},
    "bimanual.ClawForce": {"type": "object", "properties": {"t": {"type": "number"}, "left": {"type": "number"}, "right": {"type": "number"}}},
    "bimanual.Meta": {"type": "object"},
}
TOPICS = {   # topic -> schema name (the topics that can appear, in the order /meta lists them)
    "/tf": "foxglove.FrameTransform", "/scene": "foxglove.SceneUpdate", "/base/pose_driven": "foxglove.PoseInFrame",
    "/base/path_planned": "foxglove.PoseInFrame", "/joints/torque": "bimanual.JointTorque", "/base/speed_acc": "bimanual.BaseSpeedAcc",
    "/claw/force": "bimanual.ClawForce", "/events": "foxglove.Log", "/meta": "bimanual.Meta"}
DATA_TOPICS = tuple(t for t in TOPICS if t not in ("/events", "/meta"))    # /events is empty when nothing happened (that is a result, not missing data)


def _ts(t_s):
    ns = max(0, int(round(float(t_s) * 1e9)))
    return {"sec": ns // 10**9, "nsec": ns % 10**9}


def _v3(a):
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _quat_wxyz_to_xyzw(q):
    return {"x": float(q[1]), "y": float(q[2]), "z": float(q[3]), "w": float(q[0])}


def _yaw_quat(yaw):
    return {"x": 0.0, "y": 0.0, "z": math.sin(0.5 * yaw), "w": math.cos(0.5 * yaw)}


def _git_rev():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


class RunRecorder:
    def __init__(self, ep, path, every=EVERY_STEPS, meta=None):
        self.ep, self.every, self.meta_in = ep, int(every), dict(meta or {})
        if self.every < 1:
            raise ValueError("every must be >= 1")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "wb")
        self._w = Writer(self._fh)
        self._w.start(profile="", library="bimanual run_recorder")
        self._schema, self._chan = {}, {}
        self.counts = {t: 0 for t in TOPICS}
        self.reasons = {}                        # topic -> why it is missing
        self._last_ns = {}                       # per channel, to keep log times non-decreasing
        self.n_calls, self.n_samples, self.t_first, self.t_last = 0, 0, None, None
        self._seen_viol = {}
        self._tf_prev = {}
        self._prev_pose = None                   # (t, x, y, yaw, speed) of the previous base sample
        self._closed = False
        m = ep.m
        self._bodies = [(i, m.body(i).name or f"body{i}") for i in range(1, m.nbody)]
        self._act = self._find_actuators(m)
        self._scene_done = False
        ep.step_hooks.append(self)

    # ---------------- writer plumbing ----------------
    def _channel(self, topic):
        if topic not in self._chan:
            sname = TOPICS[topic]
            if sname not in self._schema:
                self._schema[sname] = self._w.register_schema(name=sname, encoding="jsonschema", data=json.dumps(SCHEMAS[sname]).encode())
            self._chan[topic] = self._w.register_channel(topic=topic, message_encoding="json", schema_id=self._schema[sname])
        return self._chan[topic]

    def _write(self, topic, t_s, msg):
        ns = max(0, int(round(float(t_s) * 1e9)))
        ns = max(ns, self._last_ns.get(topic, 0))
        self._last_ns[topic] = ns
        self._w.add_message(self._channel(topic), log_time=ns, publish_time=ns, data=json.dumps(msg, separators=(",", ":")).encode())
        self.counts[topic] += 1

    @staticmethod
    def _find_actuators(m):
        arm = {s: [] for s in SIDES}
        claw = {}
        for i in range(m.nu):
            n = m.actuator(i).name
            for s in SIDES:
                if n.startswith(f"{s}_arm_joint"):
                    arm[s].append(i)
                elif n.startswith(f"{s}_arm_gripper"):
                    claw[s] = i
        return dict(arm=arm, claw=claw)

    # ---------------- the hook ----------------
    def __call__(self, ep):
        if self._closed:
            return
        self._events_from_track(ep)
        i = self.n_calls
        self.n_calls += 1
        if i % self.every:
            return
        t = float(ep.d.time)
        self.t_first = t if self.t_first is None else self.t_first
        self.t_last = t
        self.n_samples += 1
        self._tf(ep, t)
        if not self._scene_done:
            self._scene(ep, t)
        self._torque(ep, t)
        self._claw(ep, t)
        self._base(ep, t)

    def _tf(self, ep, t):
        d = ep.d
        for i, name in self._bodies:
            p, q = d.xpos[i], d.xquat[i]
            key = np.concatenate([p, q])
            prev = self._tf_prev.get(i)
            if prev is not None and float(np.abs(key - prev).max()) <= _EPS_POSE:
                continue
            self._tf_prev[i] = key.copy()
            self._write("/tf", t, dict(timestamp=_ts(t), parent_frame_id="world", child_frame_id=name, translation=_v3(p), rotation=_quat_wxyz_to_xyzw(q)))

    def _scene(self, ep, t):
        """boxes only (mjGEOM_BOX): world geoms in the world frame; geoms of the carried bodies frame-locked to their body (they move with /tf)."""
        m, d = ep.m, ep.d
        carried = set(int(b) for b in (getattr(ep, "carried", None) or ()))
        ents = []

        def cube(g, local):
            if local:
                pos, quat = m.geom_pos[g], m.geom_quat[g]
            else:
                pos, quat = d.geom_xpos[g], Rot_to_quat(d.geom_xmat[g])
            rgba = m.geom_rgba[g]
            return dict(pose=dict(position=_v3(pos), orientation=_quat_wxyz_to_xyzw(quat)), size=_v3(2.0 * m.geom_size[g]),
                        color=dict(r=float(rgba[0]), g=float(rgba[1]), b=float(rgba[2]), a=float(rgba[3]) if rgba[3] > 0 else 1.0))

        for b, name, local in [(0, "world", False)] + [(b, m.body(b).name or f"body{b}", True) for b in sorted(carried)]:
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                    gname = m.geom(g).name or f"geom{g}"
                    ents.append(dict(timestamp=_ts(t), frame_id=name, id=f"{name}/{gname}", lifetime=_ts(0), frame_locked=bool(local), metadata=[],
                                     arrows=[], spheres=[], cylinders=[], lines=[], triangles=[], texts=[], models=[], cubes=[cube(g, local)]))
        self._scene_done = True
        if ents:
            self._write("/scene", t, dict(deletions=[], entities=ents))
        else:
            self.reasons["/scene"] = "no box geoms in the world body or the carried bodies"

    def _torque(self, ep, t):
        arm = self._act["arm"]
        if not all(arm[s] for s in SIDES):
            return
        msg = dict(t=t, **{s: [float(ep.d.actuator_force[i]) for i in arm[s]] for s in SIDES})
        lim = getattr(ep, "tau_lim", None)
        if lim is not None:
            msg["limit"] = [float(x) for x in np.atleast_1d(lim)]
        self._write("/joints/torque", t, msg)

    def _claw(self, ep, t):
        c = self._act["claw"]
        if len(c) == len(SIDES):
            self._write("/claw/force", t, dict(t=t, **{s: float(ep.d.actuator_force[c[s]]) for s in SIDES}))

    def _base(self, ep, t):
        sb = getattr(ep, "sb", None)
        if sb is None:
            return
        x, y, yaw = (float(v) for v in sb.pose())
        self._write("/base/pose_driven", t, dict(timestamp=_ts(t), frame_id="world", pose=dict(position=dict(x=x, y=y, z=0.0), orientation=_yaw_quat(yaw))))
        speed = acc = wz = None
        if self._prev_pose is not None and t > self._prev_pose[0]:
            dt = t - self._prev_pose[0]
            speed = math.hypot(x - self._prev_pose[1], y - self._prev_pose[2]) / dt
            dyaw = math.atan2(math.sin(yaw - self._prev_pose[3]), math.cos(yaw - self._prev_pose[3]))
            wz = dyaw / dt
            acc = (speed - self._prev_pose[4]) / dt if self._prev_pose[4] is not None else None
        self._prev_pose = (t, x, y, yaw, speed)
        if speed is not None:
            msg = dict(t=t, speed=speed, yaw_rate=wz)
            if acc is not None:
                msg["acc"] = acc
            lim = getattr(getattr(getattr(ep, "driver", None), "pf", None), "box", None)      # the command box of the follower (core/base_box.CommandBox: v, a, w, alpha)
            for k, a in (("v_max", "v"), ("a_max", "a"), ("w_max", "w"), ("alpha_max", "alpha")):
                if lim is not None and hasattr(lim, a):
                    msg[k] = float(getattr(lim, a))
            self._write("/base/speed_acc", t, msg)
        pf = getattr(getattr(ep, "driver", None), "pf", None)
        if pf is not None and getattr(pf, "kind", None) in ("line", "turn"):
            s, _ = pf.f(min(float(pf.t), float(pf.T)))           # planned profile position at the follower's own clock (read-only)
            if pf.kind == "line":
                px, py, pyaw = pf.p0[0] + s * pf.dir[0], pf.p0[1] + s * pf.dir[1], float(pf.p0[2])
            else:
                px, py, pyaw = float(pf.c0[0]), float(pf.c0[1]), float(pf.p0[2] + s)
            self._write("/base/path_planned", t, dict(timestamp=_ts(t), frame_id="world",
                                                      pose=dict(position=dict(x=float(px), y=float(py), z=0.0), orientation=_yaw_quat(pyaw))))

    # ---------------- events ----------------
    def _events_from_track(self, ep):
        tr = getattr(ep, "track", None)
        va = tr.get("viol_all") if isinstance(tr, dict) else None
        if not isinstance(va, dict):
            return
        for k in [k for k in self._seen_viol if k not in va]:
            del self._seen_viol[k]                              # reset_track happened: a kind can be reported again
        for kind, rec in va.items():
            n = int(rec.get("n", 1)) if isinstance(rec, dict) else 1
            if kind not in self._seen_viol or n < self._seen_viol[kind]:
                first = rec.get("first") if isinstance(rec, dict) else None
                self.event(f"viol:{kind}", level="error", **({"first": first} if first else {}))
            self._seen_viol[kind] = n

    def event(self, kind, *, level="info", t=None, **fields):
        """a row verdict, refusal or flag: written to /events as foxglove.Log (message = kind + JSON fields); t defaults to the current sim time."""
        t = float(self.ep.d.time) if t is None else float(t)
        text = kind + (" " + json.dumps(_jsonable(fields), sort_keys=True) if fields else "")
        self._write("/events", t, dict(timestamp=_ts(t), level=LOG_LEVEL[level], message=text, name=kind, file="", line=0))

    # ---------------- finish ----------------
    def close(self):
        """write /meta and finalise the file; returns the meta dict.  Safe to call twice."""
        if self._closed:
            return self.meta
        self._closed = True
        try:
            self.ep.step_hooks.remove(self)
        except ValueError:
            pass
        ep = self.ep
        missing = {}
        for tp in DATA_TOPICS:
            if self.counts[tp] == 0:
                missing[tp] = self.reasons.get(tp) or self._why_missing(tp)
        tr = getattr(ep, "track", None)
        va = tr.get("viol_all") if isinstance(tr, dict) else None
        self.meta = dict(
            task=self.meta_in.pop("task", getattr(ep, "task", None)), world=self.meta_in.pop("world", type(getattr(ep, "world", None)).__name__),
            seed=self.meta_in.pop("seed", None), git_rev=_git_rev(), plan=_jsonable(self.meta_in.pop("plan", None)),
            every_steps=self.every, n_control_steps=self.n_calls, n_samples=self.n_samples, t_first_s=self.t_first, t_last_s=self.t_last,
            viol_all=_jsonable({k: dict(n=v.get("n"), t_first=v.get("t_first")) for k, v in va.items()}) if isinstance(va, dict) else None,
            missing_topics=missing, message_counts=dict(self.counts),
            speed_acc_note="speed/acc/yaw_rate = finite differences of the recorded base poses (spacing every*dt)",
            assumptions=ASSUMPTIONS, mcap_profile="", extra=_jsonable(self.meta_in))
        self.counts["/meta"] += 1       # counted before the write so the meta's own counts are final; the message below is that one
        self.meta["message_counts"] = dict(self.counts)
        self._write_meta_raw()
        self._w.finish()
        self._fh.close()
        return self.meta

    def _write_meta_raw(self):
        ns = max(0, int(round((self.t_first or 0.0) * 1e9)))
        self._w.add_message(self._channel("/meta"), log_time=ns, publish_time=ns, data=json.dumps(_jsonable(self.meta), separators=(",", ":")).encode())

    def _why_missing(self, tp):
        if self.n_samples == 0:
            return "no control step was recorded"
        if tp in ("/base/pose_driven", "/base/speed_acc", "/base/path_planned"):
            if getattr(self.ep, "sb", None) is None:
                return "episode has no swerve base (ep.sb is None; fixed-base scene)"
            if tp == "/base/speed_acc":
                return "base pose seen at fewer than two samples"
            return "no planned path: no active route follower (ep.driver.pf) at any sample"
        if tp == "/joints/torque":
            return "no actuators named <side>_arm_joint* on both sides"
        if tp == "/claw/force":
            return "no actuators named <side>_arm_gripper* on both sides"
        return "no data"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def Rot_to_quat(R9):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R9, float).reshape(9))
    return q


def attach(ep, path, every=EVERY_STEPS, meta=None):
    """append a RunRecorder to ep.step_hooks and return it; call .close() when the run is over."""
    return RunRecorder(ep, path, every=every, meta=meta)
