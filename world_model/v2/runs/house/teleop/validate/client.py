"""asyncio WebSocket client of the validation harness (no browser).  Loopback only, SIMULATION ONLY.

Keeps the latest hello / tel, a cumulative SIM clock (sum of the positive steps of tel.t, so it survives episode resets), a 50 Hz input
pump (keyboard message every 20 ms from the `held` key set, plus a gamepad message while `pad` is set), input-to-ack latency samples
(from tel.ack.kbd), ping round trips and the number of video frames received.  Waits are on SIM time with a wall-clock guard."""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque

import aiohttp

PUMP_DT = 0.02


class Recorder:
    """collects (sim_clock, tel) at every tel with a new sim time while attached."""

    def __init__(self, client):
        self.c, self.rows = client, []

    def __enter__(self):
        self.c._recs.append(self)
        return self

    def __exit__(self, *a):
        if self in self.c._recs:
            self.c._recs.remove(self)

    def series(self, fn):
        """(sim_times, values) of fn(tel) for the rows where fn returns a number."""
        ts, vs = [], []
        for t, d in self.rows:
            try:
                v = fn(d)
            except Exception:      # noqa: BLE001
                v = None
            if v is not None:
                ts.append(t)
                vs.append(float(v))
        return ts, vs

    def window(self, t0, t1):
        return [(t, d) for t, d in self.rows if t0 <= t <= t1]


class Client:
    def __init__(self, port, token="smoke123", wall_factor=12.0):
        self.port, self.token, self.wall_factor = int(port), token, float(wall_factor)
        self.ses = self.ws = None
        self.hello, self.tel, self.ready = None, {}, False
        self.sim_clock, self._last_t = 0.0, None
        self.n_resets, self._was_ready = 0, False
        self.n_tel, self.n_frames = 0, 0
        self.frame_times = deque(maxlen=20000)
        self.held, self.pad = set(), None
        self.sent_kbd = self.sent_pad = 0
        self._pending = {}                                  # kbd seq -> wall send time
        self.lat = deque(maxlen=20000)                      # (wall, ms): input -> first tel whose ack.kbd >= seq
        self.rtts = deque(maxlen=5000)                      # (wall, ms)
        self.errors, self.other = [], []
        self.closed, self.disconnects = False, 0
        self._recs = []
        self._evt = asyncio.Event()
        self._ping_id, self._pings = 0, {}
        self._rx = self._pump_task = None
        self.tel_wall = deque(maxlen=20000)                 # wall time of each tel message

    # ---------------------------------------------------------------- connection
    async def open(self, ready_timeout=300.0):
        self.ses = aiohttp.ClientSession()
        self.ws = await self.ses.ws_connect(f"http://127.0.0.1:{self.port}/ws?token={self.token}", max_msg_size=1 << 24,
                                            headers={"Origin": f"http://localhost:{self.port}"})
        self.closed = False
        self._rx = asyncio.ensure_future(self._rx_loop())
        self._pump_task = asyncio.ensure_future(self._pump())
        t0 = time.time()
        while not self.ready:
            if time.time() - t0 > ready_timeout:
                raise TimeoutError(f"sim not ready after {ready_timeout:.0f} s")
            await asyncio.sleep(0.2)
        return time.time() - t0

    async def close(self):
        self.closed = True
        for t in (self._pump_task, self._rx):
            if t is not None:
                t.cancel()
        try:
            if self.ws is not None:
                await self.ws.close()
            if self.ses is not None:
                await self.ses.close()
        except Exception:      # noqa: BLE001
            pass

    async def _rx_loop(self):
        try:
            async for m in self.ws:
                if m.type == aiohttp.WSMsgType.BINARY:
                    self.n_frames += 1
                    self.frame_times.append(time.time())
                elif m.type == aiohttp.WSMsgType.TEXT:
                    try:
                        d = json.loads(m.data)
                    except ValueError:
                        self.errors.append("bad json from server")
                        continue
                    ty = d.get("type")
                    if ty == "tel":
                        self._on_tel(d)
                    elif ty == "hello":
                        self.hello = d
                    elif ty == "pong":
                        f = self._pings.pop(d.get("id"), None)
                        if f is not None and not f.done():
                            f.set_result(time.time())
                    else:
                        self.other.append(d)
                        if ty in ("error", "bye"):
                            self.errors.append(f"{ty}: {d.get('why') or d.get('msg') or d}")
                elif m.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED):
                    break
        finally:
            if not self.closed:
                self.disconnects += 1
            self.closed = True
            self._evt.set()

    def _on_tel(self, d):
        now = time.time()
        self.n_tel += 1
        self.tel_wall.append(now)
        if not d.get("ready"):
            if self._was_ready:
                self.n_resets += 1
            self._was_ready, self.ready, self._last_t = False, False, None
            if d.get("error"):
                self.errors.append(f"tel error: {d['error']}")
        else:
            t = float(d["t"])
            if self._last_t is not None and t > self._last_t:
                self.sim_clock += t - self._last_t
            new = self._last_t is None or t != self._last_t
            self._last_t = t
            self.tel, self.ready, self._was_ready = d, True, True
            if new:
                for r in self._recs:
                    r.rows.append((self.sim_clock, d))
            ack = (d.get("ack") or {}).get("kbd", -1)
            for s in [s for s in self._pending if s <= ack]:
                self.lat.append((now, (now - self._pending.pop(s)) * 1e3))
        self._evt.set()

    # ---------------------------------------------------------------- input
    async def _pump(self):
        try:
            while not self.closed:
                self.sent_kbd += 1
                seq = self.sent_kbd
                if seq % 4 == 0:
                    self._pending[seq] = time.time()
                    if len(self._pending) > 400:
                        for s in sorted(self._pending)[:200]:
                            self._pending.pop(s, None)
                await self.ws.send_str(json.dumps(dict(type="input", src="kbd", seq=seq, keys=sorted(self.held), focus=True)))
                if self.pad is not None:
                    self.sent_pad += 1
                    await self.ws.send_str(json.dumps(dict(type="input", src="pad", seq=self.sent_pad, **self.pad)))
                await asyncio.sleep(PUMP_DT)
        except (asyncio.CancelledError, ConnectionError, RuntimeError):
            pass

    async def _msgs(self, n):
        target = self.sent_kbd + n
        while self.sent_kbd < target and not self.closed:
            await asyncio.sleep(0.005)

    async def tap(self, key, down_msgs=3):
        """press-release of one key (a KBD_EVENTS key fires on the down edge); other held keys stay held."""
        self.held.add(key)
        await self._msgs(down_msgs)
        self.held.discard(key)
        await self._msgs(2)

    def set_pad(self, vx=0.0, vy=0.0, wz=0.0, lb=True, buttons=None):
        """gamepad 'standard' mapping, LB (deadman) held.  vx/vy/wz are stick fractions in [-1, 1] in REP-103 sign (+vx forward, +vy left,
        +wz CCW); inputs.PAD_BASE maps right stick Y -> vx, right stick X -> vy, left stick X -> wz, all with sign -1."""
        b = [0.0] * 17
        b[4] = 1.0 if lb else 0.0
        for i, v in (buttons or {}).items():
            b[i] = float(v)
        self.pad = dict(connected=True, mapping="standard", axes=[-float(wz), 0.0, -float(vy), -float(vx)], buttons=b)

    async def clear_pad(self):
        if self.pad is not None:
            self.pad = dict(connected=False, mapping="standard", axes=[0, 0, 0, 0], buttons=[0.0] * 17)
            await self._msgs(3)
            self.pad = None

    async def ping(self, timeout=5.0):
        """round trip in ms (None on timeout)."""
        self._ping_id += 1
        pid = self._ping_id
        fut = asyncio.get_event_loop().create_future()
        self._pings[pid] = fut
        t0 = time.time()
        await self.ws.send_str(json.dumps(dict(type="ping", id=pid)))
        try:
            t1 = await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            self._pings.pop(pid, None)
            return None
        ms = (t1 - t0) * 1e3
        self.rtts.append((time.time(), ms))
        return ms

    async def send_json(self, d):
        await self.ws.send_str(json.dumps(d))

    # ---------------------------------------------------------------- waiting (sim time, wall guard)
    def _guard(self, sim_s, wall_s):
        return wall_s if wall_s is not None else max(30.0, sim_s * self.wall_factor + 20.0)

    async def wait_for(self, pred, sim_timeout=10.0, wall_timeout=None):
        """poll pred(self) on every telemetry message until true; False on sim-time or wall-time timeout."""
        s0, w0 = self.sim_clock, time.time()
        wg = self._guard(sim_timeout, wall_timeout)
        while True:
            try:
                if self.ready and pred(self):
                    return True
            except (KeyError, TypeError, IndexError):
                pass
            if self.sim_clock - s0 > sim_timeout or time.time() - w0 > wg or self.closed:
                return False
            self._evt.clear()
            try:
                await asyncio.wait_for(self._evt.wait(), 1.0)
            except asyncio.TimeoutError:
                pass

    async def sleep_sim(self, dur):
        """wait until the sim clock advanced by dur (wall guard); returns the sim time actually elapsed."""
        s0 = self.sim_clock
        await self.wait_for(lambda c: c.sim_clock - s0 >= dur, sim_timeout=dur + 5.0, wall_timeout=self._guard(dur, None))
        return self.sim_clock - s0

    async def send_keys(self, held, dur):
        self.held = set(held)
        return await self.sleep_sim(dur)

    async def release(self, dur=0.0):
        self.held = set()
        if dur > 0:
            await self.sleep_sim(dur)

    # ---------------------------------------------------------------- episode helpers
    async def fresh(self, arm=True, ready_timeout=300.0, force=False):
        """Backspace -> new episode (rebuild), wait until ready again, optionally arm (Enter) and wait for the episode to be ACTIVE.
        Skips the rebuild when the episode is still untouched (IDLE, disarmed, sim time < 30 s) unless force."""
        self.held = set()
        untouched = (self.episode().get("state") == "IDLE" and not self.tel.get("enabled") and not self.tel.get("latched")
                     and float(self.tel.get("t", 1e9)) < 30.0)
        if force or not untouched:
            n0 = self.n_resets
            await self.tap("Backspace")
            await self.wait_for(lambda c: c.n_resets > n0, sim_timeout=1e9, wall_timeout=15.0)
            w0 = time.time()
            while not self.ready and time.time() - w0 < ready_timeout:
                await asyncio.sleep(0.2)
        await self.sleep_sim(0.3)
        if arm:
            await self.arm()
        return self.ready

    async def arm(self):
        await self.tap("Enter")
        has_ep = bool(self.hello and self.hello.get("episode"))
        return await self.wait_for(lambda c: c.tel.get("enabled") and (not has_ep or (c.tel.get("episode") or {}).get("state") == "ACTIVE"),
                                   sim_timeout=3.0, wall_timeout=30.0)

    # ---------------------------------------------------------------- pick
    async def pick_propose(self):
        await self.send_json(dict(type="pick_propose"))

    async def pick_select(self, obj_id):
        await self.send_json(dict(type="pick_select", id=obj_id))

    async def pick_cancel(self):
        await self.send_json(dict(type="pick_cancel"))

    # ---------------------------------------------------------------- telemetry accessors
    def pick(self):
        return self.tel.get("pick") or {}

    def episode(self):
        return self.tel.get("episode") or {}

    def viz(self, ch=None, which="req"):
        v = self.tel.get("viz") or {}
        if ch is None:
            return max((max(x.get("req", 0.0), x.get("perm", 0.0)) for x in v.values()), default=0.0)
        return float((v.get(ch) or {}).get(which, 0.0))
