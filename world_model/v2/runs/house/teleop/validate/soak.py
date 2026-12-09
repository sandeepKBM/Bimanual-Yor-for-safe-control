"""SafeTeleop soak: a scripted representative operator session against a RUNNING loopback server (carry task), measuring per window and overall
the rendered FPS, streamed FPS, state update frequency, RTF, input-to-ack latency, ping round trip, render time, controller tick time and the
server process RSS (memory growth).  SIMULATION ONLY (127.0.0.1).

  python -m world_model.v2.runs.house.teleop.validate.soak --port 8855 --out DIR --minutes 10 --server-pid PID [--server-log FILE]

Definitions (all wall-clock, measured at this client): rendered FPS = tel.render_fps (server's own render rate); streamed FPS = binary video frames
received per second; state update frequency = tel messages per second; RTF = tel.rtf (sim s per wall s); ack latency = send time of a keyboard
message -> arrival of the first tel whose ack.kbd >= its seq (includes the <= 50 ms tel cadence); ping = type 'ping' -> 'pong'; render ms / tick ms
= tel.render_ms / tel.tick_ms (server rolling means); RSS = VmRSS of the server process plus all its descendants (/proc).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from world_model.v2.runs.house.teleop.validate import checks as K
from world_model.v2.runs.house.teleop.validate.client import Client

SERIES = ("render_fps", "streamed_fps", "tel_hz", "rtf", "render_ms", "tick_ms")


# ------------------------------------------------------------------------------------------------------------------ /proc helpers
def read_rss_kb(pid):
    try:
        for ln in Path(f"/proc/{pid}/status").read_text().splitlines():
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def descendants(pid):
    """pids of all descendants of pid (scan /proc/*/stat for ppid)."""
    kids = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                st = (d / "stat").read_text()
                ppid = int(st[st.rindex(")") + 2:].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            kids.setdefault(ppid, []).append(int(d.name))
    out, stack = [], [pid]
    while stack:
        for k in kids.get(stack.pop(), []):
            out.append(k)
            stack.append(k)
    return out


def rss_sample(pid):
    """{main_mb, children_mb, total_mb, n_children} or None if the server is gone."""
    m = read_rss_kb(pid)
    if m is None:
        return None
    ch = [read_rss_kb(p) or 0 for p in descendants(pid)]
    return dict(main_mb=m / 1024.0, children_mb=sum(ch) / 1024.0, total_mb=(m + sum(ch)) / 1024.0, n_children=len(ch))


# ------------------------------------------------------------------------------------------------------------------ aggregation (pure)
def window_record(idx, t0, t1, per_s, lat_ms, ping_ms, rss):
    """one 10 s window: per-second series -> p50/p95/max; latency raw samples -> p50/p95/max; RSS at the window end."""
    rec = dict(window=idx, t_start_s=round(t0, 1), t_end_s=round(t1, 1))
    for k in SERIES:
        s = K.stats([r.get(k) for r in per_s])
        rec[k] = dict(p50=s["p50"], p95=s["p95"], max=s["max"], min=s["min"], n=s["n"])
    for k, xs in (("ack_latency_ms", lat_ms), ("ping_ms", ping_ms)):
        s = K.stats(xs)
        rec[k] = dict(p50=s["p50"], p95=s["p95"], max=s["max"], n=s["n"])
    rec["rss"] = rss
    return rec


def overall(windows, all_per_s, all_lat, all_ping, rss_series, counts):
    out = dict(overall=True, duration_s=round(windows[-1]["t_end_s"], 1) if windows else 0.0, counts=counts)
    for k in SERIES:
        s = K.stats([r.get(k) for r in all_per_s])
        out[k] = dict(p50=s["p50"], p95=s["p95"], max=s["max"], min=s["min"], n=s["n"])
    for k, xs in (("ack_latency_ms", all_lat), ("ping_ms", all_ping)):
        s = K.stats(xs)
        out[k] = dict(p50=s["p50"], p95=s["p95"], max=s["max"], n=s["n"])
    ts = [t for t, _ in rss_series]
    for key in ("total_mb", "main_mb", "children_mb"):
        ys = [r[key] for _, r in rss_series]
        out[f"rss_{key}"] = dict(first=ys[0] if ys else None, last=ys[-1] if ys else None, max=max(ys) if ys else None,
                                 slope_mb_per_min=K.slope_per_min(ts, ys))
    return out


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def summary_md(ov, windows):
    L = ["# SafeTeleop soak summary", "", f"duration {ov['duration_s']} s, windows {len(windows)}", "",
         f"counts: {json.dumps(ov['counts'])}", "", "| metric | p50 | p95 | max | n |", "|---|---|---|---|---|"]
    for k in SERIES + ("ack_latency_ms", "ping_ms"):
        v = ov[k]
        L.append(f"| {k} | {fmt(v['p50'])} | {fmt(v['p95'])} | {fmt(v['max'])} | {v['n']} |")
    L += ["", "| RSS | first MB | last MB | max MB | slope MB/min |", "|---|---|---|---|---|"]
    for key in ("total_mb", "main_mb", "children_mb"):
        v = ov[f"rss_{key}"]
        L.append(f"| {key} | {fmt(v['first'], 1)} | {fmt(v['last'], 1)} | {fmt(v['max'], 1)} | {fmt(v['slope_mb_per_min'], 2)} |")
    L += ["", "Windows (render_fps p50 / streamed_fps p50 / tel_hz p50 / rtf p50 / ack p95 ms / ping p95 ms / RSS total MB):", ""]
    for w in windows:
        L.append(f"- w{w['window']} [{w['t_start_s']}-{w['t_end_s']} s]: {fmt(w['render_fps']['p50'], 1)} / {fmt(w['streamed_fps']['p50'], 1)} / {fmt(w['tel_hz']['p50'], 1)} / "
                 f"{fmt(w['rtf']['p50'])} / {fmt(w['ack_latency_ms']['p95'], 0)} / {fmt(w['ping_ms']['p95'], 0)} / {fmt((w['rss'] or {}).get('total_mb'), 0)}")
    L += ["", "RSS slope is a least-squares fit over the samples (every 5 s); a short run cannot separate growth from start-up allocation."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------------------------ operator script
class Soak:
    def __init__(self, a):
        self.a = a
        self.c = None
        self.stop = False
        self.disconnects = 0
        self.resets = 0
        self.cycles = 0
        self.script_errors = 0
        self.steps_done = 0

    async def connect(self):
        self.c = Client(self.a.port, self.a.token, wall_factor=12.0)
        await self.c.open(ready_timeout=self.a.ready_timeout)

    async def ensure_armed(self):
        c = self.c
        if c.episode().get("state") == "OUTCOME":
            await self.reset()
        elif not c.tel.get("enabled"):
            await c.tap("Enter")
            await asyncio.sleep(0.3)

    async def reset(self):
        c = self.c
        n0 = c.n_resets
        c.held = set()
        await c.tap("Backspace")
        w0 = time.time()
        while c.n_resets == n0 and time.time() - w0 < 15:
            await asyncio.sleep(0.1)
        while not c.ready and time.time() - w0 < self.a.ready_timeout:
            await asyncio.sleep(0.2)
        self.resets += 1
        await asyncio.sleep(0.5)
        await c.tap("Enter")

    async def hold(self, keys, dur):
        c = self.c
        c.held = set(keys)
        end = time.time() + dur
        while time.time() < end and not self.stop and not c.closed:
            await asyncio.sleep(0.05)
        c.held = set()

    async def cycle(self):
        c = self.c
        cams = len((c.hello or {}).get("cameras") or [1])
        for name, keys, dur in (("drive", ["KeyW"], 4.0), ("turn", ["KeyQ"], 3.0), ("reverse", ["KeyS"], 4.0), ("turn_back", ["KeyE"], 3.0),
                                ("lift_up", ["KeyR"], 2.0), ("lift_down", ["KeyF"], 2.0), ("tray_x", ["ArrowUp"], 2.0), ("tray_x_back", ["ArrowDown"], 2.0),
                                ("tray_z", ["PageUp"], 1.5), ("tray_z_back", ["PageDown"], 1.5)):
            if self.stop or c.closed:
                return
            await self.ensure_armed()
            await self.hold(keys, dur)
            self.steps_done += 1
        for _ in range(2):                                     # ghost off / on
            await c.tap("KeyO")
            await asyncio.sleep(1.5)
        for _ in range(cams):                                  # one full camera cycle
            await c.tap("KeyC")
            await asyncio.sleep(1.2)
        await c.tap("Escape")                                  # e-stop + re-arm
        await asyncio.sleep(1.5)
        await c.tap("Enter")
        await asyncio.sleep(0.5)
        await self.hold([], 3.0)
        self.cycles += 1

    async def operator(self):
        last_reset = time.time()
        while not self.stop:
            try:
                if self.c.closed:
                    await asyncio.sleep(0.5)
                    continue
                await self.cycle()
                if time.time() - last_reset > self.a.reset_every_min * 60:
                    await self.reset()
                    last_reset = time.time()
            except asyncio.CancelledError:
                raise
            except Exception:      # noqa: BLE001
                self.script_errors += 1
                await asyncio.sleep(1.0)

    async def pinger(self):
        while not self.stop:
            if not self.c.closed:
                try:
                    await self.c.ping()
                except Exception:      # noqa: BLE001
                    pass
            await asyncio.sleep(1.0)

    async def watch(self):
        """reconnect when the socket drops (counted)."""
        while not self.stop:
            if self.c.closed and not self.stop:
                self.disconnects += 1
                try:
                    await self.connect()
                except Exception:      # noqa: BLE001
                    await asyncio.sleep(2.0)
            await asyncio.sleep(0.5)


async def run(a):
    s = Soak(a)
    await s.connect()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jl = open(out / "soak.jsonl", "w")
    tasks = [asyncio.ensure_future(f()) for f in (s.operator, s.pinger, s.watch)]
    t_start = time.time()
    total = a.minutes * 60.0
    per_s, all_per_s, windows, all_lat, all_ping, rss_series = [], [], [], [], [], []
    prev = dict(id=id(s.c), frames=s.c.n_frames, tel=s.c.n_tel)
    win_idx, win_t0, last_rss = 0, 0.0, 0.0
    w_lat0, w_png0 = 0, 0
    try:
        while time.time() - t_start < total:
            await asyncio.sleep(1.0)
            c = s.c
            if id(c) != prev["id"]:
                prev = dict(id=id(c), frames=c.n_frames, tel=c.n_tel)
            d = c.tel or {}
            row = dict(render_fps=d.get("render_fps"), rtf=d.get("rtf"), render_ms=d.get("render_ms"), tick_ms=d.get("tick_ms"),
                       streamed_fps=float(c.n_frames - prev["frames"]), tel_hz=float(c.n_tel - prev["tel"]))
            prev["frames"], prev["tel"] = c.n_frames, c.n_tel
            per_s.append(row)
            all_per_s.append(row)
            now = time.time() - t_start
            if a.server_pid and now - last_rss >= 5.0:
                last_rss = now
                r = rss_sample(a.server_pid)
                if r is not None:
                    rss_series.append((now, r))
            if now - win_t0 >= a.window_s:
                lat = [ms for w, ms in list(c.lat) if w >= t_start + win_t0]
                png = [ms for w, ms in list(c.rtts) if w >= t_start + win_t0]
                all_lat += lat
                all_ping += png
                rec = window_record(win_idx, win_t0, now, per_s, lat, png, rss_series[-1][1] if rss_series else None)
                windows.append(rec)
                jl.write(json.dumps(rec) + "\n")
                jl.flush()
                print(f"[soak] w{win_idx} {now:5.0f}s render_fps {rec['render_fps']['p50']} streamed {rec['streamed_fps']['p50']} tel_hz {rec['tel_hz']['p50']} "
                      f"rtf {rec['rtf']['p50']} ack_p95 {rec['ack_latency_ms']['p95']} ping_p95 {rec['ping_ms']['p95']} rss {(rec['rss'] or {}).get('total_mb')}", flush=True)
                per_s, win_idx, win_t0 = [], win_idx + 1, now
    finally:
        s.stop = True
        for t in tasks:
            t.cancel()
        await asyncio.sleep(0.1)
    tb = None
    if a.server_log:
        try:
            tb = Path(a.server_log).read_text().count("Traceback (most recent call last)")
        except OSError:
            tb = None
    counts = dict(disconnects=s.disconnects, client_errors=len(s.c.errors), server_tracebacks=tb, script_errors=s.script_errors,
                  cycles=s.cycles, steps=s.steps_done, episode_resets=s.resets, windows=len(windows),
                  server_alive=(read_rss_kb(a.server_pid) is not None) if a.server_pid else None, first_errors=s.c.errors[:5])
    ov = overall(windows, all_per_s, all_lat, all_ping, rss_series, counts)
    jl.write(json.dumps(ov) + "\n")
    jl.close()
    (out / "soak_summary.md").write_text(summary_md(ov, windows))
    await s.c.close()
    print(summary_md(ov, windows), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--token", default="smoke123")
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument("--server-pid", type=int, default=None, help="server PID: RSS of it and its descendants (render process) is sampled from /proc")
    ap.add_argument("--server-log", default=None, help="server log file: Tracebacks are counted at the end")
    ap.add_argument("--reset-every-min", type=float, default=3.0)
    ap.add_argument("--ready-timeout", type=float, default=300.0)
    a = ap.parse_args(argv)
    if not 8850 <= a.port <= 8899:
        sys.exit("port must be in 8850-8899")
    return asyncio.run(run(a))


if __name__ == "__main__":
    sys.exit(main())
