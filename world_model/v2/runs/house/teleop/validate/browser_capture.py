"""Headless-Chrome CDP driver for SafeTeleop screenshots and screencast recordings (SIMULATION ONLY, localhost only).

Chrome loads ONLY http://localhost:<port>/?token=... of a server the caller started.  No playwright: raw CDP over aiohttp.
All input is SCRIPTED (a corner caption says so).  Ready signal: app.js globals `hello` (server hello received),
`tel.ready === true` (sim built) and `nframes > 0` (a JPEG frame was drawn), read through Runtime.evaluate.

CLI:  python -m world_model.v2.runs.house.teleop.validate.browser_capture --port P --token T --out DIR
          [--shots] [--record carry|pick] [--size 1600x1000] [--chrome-port 9300] [--fps 20] [--max-s 240]
Step language (list of dicts, see run_script):
  {"do":"key","code":"KeyW","action":"down|up|tap"}   {"do":"hold","code":"KeyW","s":2.0}   {"do":"wait","s":1}  (wall s)
  {"do":"wait_sim","s":2}  (sim s, tel.t)   {"do":"wait_until","expr":"tel.t>5","timeout":60}
  {"do":"scan"}  {"do":"click_box","label":"mug"}  {"do":"click","selector":"#pick_cancel"}
  {"do":"shot","name":"x"}  {"do":"rec","action":"start|stop","name":"x"}  {"do":"call","fn":callable(cap)}  (python only)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import aiohttp

CHROME = "/usr/bin/google-chrome"
CAPTION = "scripted input (headless-browser capture, simulation only)"

# ---------------------------------------------------------------- pure helpers (unit-tested)
_SPECIAL = {"Enter": ("Enter", 13), "Escape": ("Escape", 27), "Backspace": ("Backspace", 8), "Space": (" ", 32),
            "Slash": ("/", 191), "ArrowUp": ("ArrowUp", 38), "ArrowDown": ("ArrowDown", 40), "ArrowLeft": ("ArrowLeft", 37),
            "ArrowRight": ("ArrowRight", 39), "PageUp": ("PageUp", 33), "PageDown": ("PageDown", 34)}


def key_params(code: str):
    """KeyboardEvent.code -> (key, windowsVirtualKeyCode).  app.js reads e.code; CDP derives `code` from `code` we pass."""
    if code in _SPECIAL:
        return _SPECIAL[code]
    if code.startswith("Key") and len(code) == 4:
        c = code[3]
        return c.lower(), ord(c)
    if code.startswith("Digit") and len(code) == 6:
        return code[5], ord(code[5])
    raise ValueError(f"unknown key code {code!r}")


def key_event(code: str, down: bool):
    key, vk = key_params(code)
    ev = {"type": "keyDown" if down else "keyUp", "code": code, "key": key, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk}
    if down and len(key) == 1:
        ev["text"] = key          # printable keys need `text` or Chrome dispatches rawKeyDown without a keypress; harmless for app.js
    return ev


def parse_size(s: str):
    w, h = s.lower().split("x")
    return int(w), int(h)


def box_click_point(box2d, frame, rect):
    """centre of a proposal box (camera-image px `box2d`, image size `frame`=[W,H]) in page px, given the overlay canvas
    rect {left,top,width,height} (what app.js hitBox() uses: scale to displayed size, offset by the canvas)."""
    sx, sy = rect["width"] / frame[0], rect["height"] / frame[1]
    return rect["left"] + 0.5 * (box2d[0] + box2d[2]) * sx, rect["top"] + 0.5 * (box2d[1] + box2d[3]) * sy


def frame_schedule(stamps, fps, t_end=None):
    """Fixed-fps resampling of timestamped frames: for each output tick the index of the latest frame with stamp <= tick
    (the first frame before it exists).  Duplicates a frame when the screencast was idle, drops when it was faster.
    Returns (indices, n_dup, n_drop)."""
    if not stamps:
        return [], 0, 0
    t0 = stamps[0]
    t1 = stamps[-1] if t_end is None else max(t_end, stamps[-1])
    n = int(math.floor((t1 - t0) * fps)) + 1
    idx, j = [], 0
    for k in range(n):
        t = t0 + k / fps
        while j + 1 < len(stamps) and stamps[j + 1] <= t + 1e-9:
            j += 1
        idx.append(j)
    used = len(set(idx))
    return idx, n - used, len(stamps) - used


def heading_cmd(pose, goal, turn_tol=0.35, stop_dist=0.35):
    """one step of the drive loop: pose=[x,y,yaw], goal=[x,y] (world).  Returns the set of key codes to hold (+vx forward, +wz = Q = CCW)."""
    dx, dy = goal[0] - pose[0], goal[1] - pose[1]
    if math.hypot(dx, dy) < stop_dist:
        return set()
    err = (math.atan2(dy, dx) - pose[2] + math.pi) % (2 * math.pi) - math.pi
    keys = set()
    if abs(err) > turn_tol:
        keys.add("KeyQ" if err > 0 else "KeyE")
    elif abs(err) > 0.08:
        keys |= {"KeyW", "KeyQ" if err > 0 else "KeyE"}
    else:
        keys.add("KeyW")
    return keys


# ---------------------------------------------------------------- CDP client
class CDP:
    def __init__(self, ws):
        self.ws, self.n, self.pending, self.handlers = ws, 0, {}, {}
        self.reader = asyncio.ensure_future(self._read())

    async def _read(self):
        async for m in self.ws:
            if m.type != aiohttp.WSMsgType.TEXT:
                continue
            d = json.loads(m.data)
            if "id" in d:
                f = self.pending.pop(d["id"], None)
                if f and not f.done():
                    f.set_result(d)
            elif d.get("method") in self.handlers:
                self.handlers[d["method"]](d["params"])

    async def send(self, method, **params):
        self.n += 1
        f = asyncio.get_event_loop().create_future()
        self.pending[self.n] = f
        await self.ws.send_str(json.dumps({"id": self.n, "method": method, "params": params}))
        d = await asyncio.wait_for(f, 60)
        if "error" in d:
            raise RuntimeError(f"{method}: {d['error']}")
        return d["result"]


class Capture:
    def __init__(self, cdp, out, size, fps=20, log=print):
        self.cdp, self.out, self.size, self.fps, self.log = cdp, out, size, fps, log
        self.frames = None          # list of (stamp, jpeg bytes) while recording
        self.rec_name = None
        self.files = []
        cdp.handlers["Page.screencastFrame"] = self._on_frame

    # -- evaluate / telemetry
    async def ev(self, expr):
        r = await self.cdp.send("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError(f"JS: {r['exceptionDetails'].get('exception', {}).get('description', r['exceptionDetails'])}")
        return r["result"].get("value")

    async def tel(self, path="tel"):
        return await self.ev(f"JSON.parse(JSON.stringify({path}))")

    async def wait_ready(self, timeout=180):
        t0 = time.time()
        while time.time() - t0 < timeout:
            ok = await self.ev("typeof hello!=='undefined' && hello!==null && typeof tel!=='undefined' && tel.ready===true && nframes>0")
            if ok:
                return True
            await asyncio.sleep(0.5)
        raise TimeoutError("page never became ready (server building the sim? error banner: %s)" % await self.ev("banner.textContent"))

    async def caption(self):
        js = ("(()=>{let d=document.getElementById('cap_scripted');if(!d){d=document.createElement('div');d.id='cap_scripted';"
              "d.style.cssText='position:fixed;right:6px;bottom:6px;z-index:9999;background:#000a;color:#fc6;font:12px monospace;padding:2px 6px;border-radius:3px;pointer-events:none';"
              f"document.body.appendChild(d);}}d.textContent={json.dumps(CAPTION)};}})()")
        await self.ev(js)

    # -- input
    async def key(self, code, action="tap", hold=0.05):
        if action in ("down", "tap"):
            await self.cdp.send("Input.dispatchKeyEvent", **key_event(code, True))
        if action == "tap":
            await asyncio.sleep(hold)
        if action in ("up", "tap"):
            await self.cdp.send("Input.dispatchKeyEvent", **key_event(code, False))

    async def hold(self, code, s):
        await self.key(code, "down")
        await asyncio.sleep(s)
        await self.key(code, "up")

    async def click_xy(self, x, y):
        for t in ("mouseMoved", "mousePressed", "mouseReleased"):
            await self.cdp.send("Input.dispatchMouseEvent", type=t, x=x, y=y, button="left" if t != "mouseMoved" else "none",
                                clickCount=0 if t == "mouseMoved" else 1, buttons=0 if t == "mouseReleased" else 1)
            await asyncio.sleep(0.03)

    async def click_sel(self, sel):
        r = await self.ev(f"(()=>{{const e=document.querySelector({json.dumps(sel)});if(!e)return null;const b=e.getBoundingClientRect();return [b.left+b.width/2,b.top+b.height/2,e.disabled===true]}})()")
        if not r:
            raise RuntimeError(f"no element {sel}")
        await self.click_xy(r[0], r[1])
        return not r[2]

    async def click_box(self, label=None, box_id=None):
        P = await self.tel("tel.pick")
        if not P:
            raise RuntimeError("no pick telemetry")
        props = [p for p in P.get("proposals", []) if p.get("feasible") and p.get("box2d") and
                 ((label is not None and label.lower() in str(p.get("label", "")).lower()) or (box_id is not None and p.get("id") == box_id))]
        if not props:
            raise RuntimeError(f"no feasible box labelled {label!r}/{box_id!r}")
        rect = await self.ev("(()=>{const b=ov.getBoundingClientRect();return {left:b.left,top:b.top,width:b.width,height:b.height}})()".replace("ov.", "ovCv."))
        x, y = box_click_point(props[0]["box2d"], P.get("frame") or [640, 360], rect)
        await self.click_xy(x, y)
        return props[0]["id"]

    # -- waits
    async def wait_until(self, expr, timeout=60, poll=0.2):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if await self.ev(f"(()=>{{try{{return !!({expr})}}catch(e){{return false}}}})()"):
                return True
            await asyncio.sleep(poll)
        return False

    async def wait_sim(self, s, timeout=None):
        t = await self.ev("tel.t")
        return await self.wait_until(f"tel.t>={t + s}", timeout or max(30, 30 * s))

    # -- screenshots / recording
    async def shot(self, name):
        await self.caption()
        r = await self.cdp.send("Page.captureScreenshot", format="png")
        p = os.path.join(self.out, name + ".png")
        with open(p, "wb") as f:
            f.write(base64.b64decode(r["data"]))
        self.files.append(p)
        self.log(f"shot {p} {os.path.getsize(p)} B")
        return p

    def _on_frame(self, params):
        if self.frames is not None:
            self.frames.append((params["metadata"]["timestamp"], base64.b64decode(params["data"])))
        asyncio.ensure_future(self.cdp.send("Page.screencastFrameAck", sessionId=params["sessionId"]))

    async def rec_start(self, name):
        await self.caption()
        self.frames, self.rec_name = [], name
        w, h = self.size
        await self.cdp.send("Page.startScreencast", format="jpeg", quality=80, maxWidth=w, maxHeight=h, everyNthFrame=1)
        self.rec_t0 = time.time()

    async def rec_stop(self):
        await self.cdp.send("Page.stopScreencast")
        frames, self.frames = self.frames or [], None
        t_end_wall = time.time()
        return write_video(frames, os.path.join(self.out, self.rec_name), self.fps, self.log, t_end_wall - self.rec_t0, self.files)


def write_video(frames, base, fps, log, wall_dur, files):
    """frames [(stamp,jpeg)] -> <base>.mp4 at fixed fps (duplicate/drop by stamp) + <base>_frames.json (raw timing)."""
    import cv2
    import numpy as np
    if not frames:
        log("no frames recorded")
        return None
    stamps = [s for s, _ in frames]
    idx, ndup, ndrop = frame_schedule(stamps, fps, stamps[0] + wall_dur)
    first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
    h, w = first.shape[:2]
    raw = base + "_raw.mp4"
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    cache = {}
    for i in idx:
        if i not in cache:
            cache = {i: cv2.resize(cv2.imdecode(np.frombuffer(frames[i][1], np.uint8), cv2.IMREAD_COLOR), (w, h))}
        vw.write(cache[i])
    vw.release()
    final = base + ".mp4"
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", final])
        if r.returncode == 0:
            os.remove(raw)
        else:
            os.replace(raw, final)
    else:
        os.replace(raw, final)
    with open(base + "_frames.json", "w") as f:
        json.dump(dict(fps=fps, n_screencast=len(frames), n_out=len(idx), n_duplicated=ndup, n_dropped=ndrop, wall_s=round(wall_dur, 2),
                       stamps=[round(s - stamps[0], 4) for s in stamps]), f)
    files += [final, base + "_frames.json"]
    log(f"video {final} {os.path.getsize(final)} B  screencast frames {len(frames)} -> {len(idx)} @ {fps} fps (dup {ndup}, drop {ndrop})")
    return final


# ---------------------------------------------------------------- script runner
async def run_script(cap: Capture, steps):
    for s in steps:
        d = s["do"]
        if d == "key":
            await cap.key(s["code"], s.get("action", "tap"))
        elif d == "hold":
            await cap.hold(s["code"], s["s"])
        elif d == "wait":
            await asyncio.sleep(s["s"])
        elif d == "wait_sim":
            await cap.wait_sim(s["s"])
        elif d == "wait_until":
            ok = await cap.wait_until(s["expr"], s.get("timeout", 60))
            if not ok:
                cap.log(f"wait_until timed out: {s['expr']}")
        elif d == "scan":
            await cap.click_sel("#pick_scan")
        elif d == "click_box":
            await cap.click_box(label=s.get("label"), box_id=s.get("id"))
        elif d == "click":
            await cap.click_sel(s["selector"])
        elif d == "shot":
            await cap.shot(s["name"])
        elif d == "rec":
            await (cap.rec_start(s["name"]) if s["action"] == "start" else cap.rec_stop())
        elif d == "call":
            await s["fn"](cap)
        else:
            raise ValueError(f"unknown step {d!r}")


# ---------------------------------------------------------------- built-in captures
async def drive_to_goal(cap, timeout_s=120, want_interv=True):
    """drive loop on tel.pose vs tel.episode.goal until within 0.35 m, the episode leaves ACTIVE or timeout (wall).  Returns max interv_now seen."""
    held, t0, peak = set(), time.time(), 0.0
    try:
        while time.time() - t0 < timeout_s:
            t = await cap.tel("({pose:tel.pose,ep:tel.episode,iv:tel.interv_now})")
            ep = t.get("ep") or {}
            if ep.get("state") != "ACTIVE" or not ep.get("goal") or not t.get("pose"):
                break
            peak = max(peak, t.get("iv") or 0.0)
            want = heading_cmd(t["pose"], ep["goal"])
            if not want:
                break
            for k in held - want:
                await cap.key(k, "up")
            for k in want - held:
                await cap.key(k, "down")
            held = want
            await asyncio.sleep(0.15)
    finally:
        for k in held:
            await cap.key(k, "up")
    return peak


async def shots(cap, task):
    await cap.shot("01_start_card_idle")
    await cap.key("Slash"); await asyncio.sleep(0.6)
    await cap.shot("02_controls_panel_open")
    await cap.key("Slash"); await asyncio.sleep(0.3)
    await cap.key("Enter"); await cap.wait_until("tel.episode && tel.episode.state==='ACTIVE'", 30)
    if task == "carry":
        # drive straight at the nearest obstacle: forward until the shield intervenes (interv_now) or 20 s wall
        await cap.key("KeyW", "down")
        hit = await cap.wait_until("tel.interv_now>0.05", 25)
        await asyncio.sleep(0.5)
        await cap.shot("03_active_driving_ghost_shield" + ("" if hit else "_no_intervention_seen"))
        await cap.key("KeyW", "up")
    else:
        await cap.hold("KeyW", 1.0)
        await cap.shot("03_active_driving_ghost")
    for i in range(5):                                 # each camera view (C cycles ego, chase, top, wrist_l, wrist_r)
        await cap.key("KeyC"); await asyncio.sleep(1.5)
        cam = await cap.ev("tel.cam")
        await cap.shot(f"04_camera_{i + 1}_{cam}")
    if task == "pick":
        await cap.wait_until("tel.cam==='ego'", 5)
        await cap.click_sel("#pick_scan")
        await cap.wait_until("tel.pick && !tel.pick.scanning && tel.pick.proposals && tel.pick.proposals.length>0", 90)
        await asyncio.sleep(0.5)
        await cap.shot("05_pick_scanned_boxes")
        # error_help: select a feasible box and wait for a failure message (best effort; may succeed instead)
        try:
            await cap.click_box(label="")
        except Exception as e:                          # noqa: BLE001
            cap.log(f"pick select skipped: {e}")
        ok = await cap.wait_until("tel.pick && tel.pick.error_help && tel.pick.error_help.message", 120)
        await cap.shot("06_pick_error_help" if ok else "06_pick_no_failure_seen")
    await cap.key("KeyK"); await cap.wait_until("tel.episode && tel.episode.state==='OUTCOME'", 20)
    await asyncio.sleep(0.8)
    await cap.shot("07_outcome_card")


async def record_carry(cap, max_s):
    await cap.rec_start("carry")
    try:
        await cap.key("Enter"); await cap.wait_until("tel.episode && tel.episode.state==='ACTIVE'", 30)
        await drive_to_goal(cap, max_s)
        await cap.wait_until("tel.episode && tel.episode.state==='OUTCOME'", 15)
        if (await cap.tel("tel.episode.state")) != "OUTCOME":
            await cap.key("KeyK"); await cap.wait_until("tel.episode && tel.episode.state==='OUTCOME'", 15)
        await asyncio.sleep(2.0)
    finally:
        await cap.rec_stop()


async def record_pick(cap, max_s):
    await cap.rec_start("pick")
    t0 = time.time()
    try:
        await cap.key("Enter"); await cap.wait_until("tel.episode && tel.episode.state==='ACTIVE'", 30)
        await cap.click_sel("#pick_scan")
        await cap.wait_until("tel.pick && !tel.pick.scanning && tel.pick.proposals && tel.pick.proposals.length>0", 90)
        await asyncio.sleep(0.5)
        await cap.hold("KeyS", 0.4)                              # nudge back -> boxes go stale
        await asyncio.sleep(0.8)
        await cap.click_sel("#pick_scan")
        await asyncio.sleep(1.0)
        await cap.wait_until("tel.pick && !tel.pick.scanning && !tel.pick.stale && tel.pick.proposals && tel.pick.proposals.length>0", 90)
        for attempt in range(3):
            if time.time() - t0 > max_s:
                break
            try:
                await cap.click_box(label="mug")
            except Exception:                                   # noqa: BLE001  (no mug box: take any feasible one)
                await cap.click_box(label="")
            ok = await cap.wait_until("tel.pick && ['holding','done','failed'].includes(tel.pick.status)", max(10, max_s - (time.time() - t0)))
            st = await cap.ev("tel.pick.status")
            cap.log(f"pick attempt {attempt + 1}: {st if ok else 'timeout'}")
            if st in ("holding", "done") or not ok:
                break
            await cap.click_sel("#pick_scan")                    # failed: rescan and retry
            await asyncio.sleep(1.0)
            await cap.wait_until("tel.pick && !tel.pick.scanning && !tel.pick.stale && tel.pick.proposals.length>0", 90)
        await cap.key("KeyK"); await cap.wait_until("tel.episode && tel.episode.state==='OUTCOME'", 20)
        await asyncio.sleep(2.0)
    finally:
        await cap.rec_stop()


# ---------------------------------------------------------------- chrome + main
def _http_json(url, timeout=2):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


async def amain(a):
    os.makedirs(a.out, exist_ok=True)
    size = parse_size(a.size)
    # chrome's SingletonSocket lives in the user-data-dir (AF_UNIX path limit ~107 chars): a deep scratchpad path fails, so use a short base dir
    base = a.udd_base or next((d for d in ("/freespace/local/ss5772", "/data/local/ss5772", "/tmp/claude") if os.path.isdir(d) and os.access(d, os.W_OK)), None)
    udd = tempfile.mkdtemp(prefix="cdp_udd_", dir=base)
    cmd = [CHROME, "--headless=new", "--no-first-run", "--no-default-browser-check", f"--remote-debugging-port={a.chrome_port}",
           f"--user-data-dir={udd}", f"--window-size={size[0]},{size[1]}", "--disable-gpu", "--disable-extensions", "--mute-audio",
           "--remote-allow-origins=*", "about:blank"] + (["--no-sandbox"] if a.no_sandbox else [])
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ, TMPDIR=udd))   # TMPDIR short too: the singleton socket dir is made there
    try:
        ws_url = None
        for _ in range(60):
            try:
                tabs = [t for t in _http_json(f"http://127.0.0.1:{a.chrome_port}/json") if t.get("type") == "page"]
                if tabs:
                    ws_url = tabs[0]["webSocketDebuggerUrl"]
                    break
            except Exception:                                   # noqa: BLE001
                pass
            if proc.poll() is not None:
                raise RuntimeError(f"chrome exited {proc.returncode} (try --no-sandbox)")
            await asyncio.sleep(0.5)
        if not ws_url:
            raise RuntimeError("chrome devtools not reachable")
        async with aiohttp.ClientSession() as sess, sess.ws_connect(ws_url, max_msg_size=64 << 20) as ws:
            cdp = CDP(ws)
            cap = Capture(cdp, a.out, size, a.fps)
            await cdp.send("Page.enable"); await cdp.send("Runtime.enable")
            await cdp.send("Emulation.setDeviceMetricsOverride", width=size[0], height=size[1], deviceScaleFactor=1, mobile=False)
            await cdp.send("Emulation.setFocusEmulationEnabled", enabled=True)
            await cdp.send("Page.navigate", url=f"http://localhost:{a.port}/?token={a.token}")
            await cap.wait_ready(a.ready_timeout)
            task = await cap.ev("hello.task || tel.task")
            cap.log(f"ready: task={task} cam={await cap.ev('tel.cam')} pick={'yes' if await cap.ev('!!(hello&&hello.pick)') else 'no'}")
            await cap.caption()
            if a.shots:
                await shots(cap, task)
                await cap.key("Backspace"); await asyncio.sleep(2)   # reset episode for the next capture
                await cap.wait_ready(a.ready_timeout)
            if a.record:
                await (record_carry if a.record == "carry" else record_pick)(cap, a.max_s)
            cdp.reader.cancel()
            return cap.files
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(udd, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shots", action="store_true")
    ap.add_argument("--record", choices=["carry", "pick"])
    ap.add_argument("--size", default="1600x1000")
    ap.add_argument("--chrome-port", type=int, default=9300)
    ap.add_argument("--fps", type=float, default=20.0, help="output video fps")
    ap.add_argument("--max-s", type=float, default=240.0, help="wall-clock cap of the recorded run")
    ap.add_argument("--ready-timeout", type=float, default=180.0)
    ap.add_argument("--udd-base", default=None, help="parent dir of the temp --user-data-dir (short path; default /freespace/local/ss5772 or /tmp/claude)")
    ap.add_argument("--no-sandbox", action="store_true", help="pass --no-sandbox to chrome (needed in some containers)")
    a = ap.parse_args(argv)
    if not (a.shots or a.record):
        ap.error("give --shots and/or --record")
    files = asyncio.get_event_loop().run_until_complete(amain(a))
    print("files:", *files, sep="\n  ")


if __name__ == "__main__":
    main()
