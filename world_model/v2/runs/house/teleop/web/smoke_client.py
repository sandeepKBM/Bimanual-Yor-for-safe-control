"""scripted aiohttp WebSocket client for the smoke test (no browser).  python -m world_model.v2.runs.house.teleop.web.smoke_client --out DIR"""
import argparse, asyncio, json, time
import aiohttp


async def main(a):
    t0 = time.time()
    tel = {}; frames = []; seq = 0; sent = {}; lat = []; first = None; log = []
    async with aiohttp.ClientSession() as ses:
        async with ses.ws_connect(f"http://127.0.0.1:{a.port}/ws?token={a.token}", max_msg_size=1 << 24, headers={"Origin": f"http://localhost:{a.port}"}) as ws:
            async def rx():
                nonlocal tel
                async for m in ws:
                    if m.type == aiohttp.WSMsgType.BINARY:
                        frames.append((time.time(), m.data[1:]))
                    elif m.type == aiohttp.WSMsgType.TEXT:
                        d = json.loads(m.data)
                        if d["type"] == "tel":
                            tel = d
                            ack = d.get("ack", {}).get("kbd", -1)
                            if ack in sent:
                                lat.append((time.time() - sent.pop(ack)) * 1e3)
            r = asyncio.ensure_future(rx())
            async def send(keys, focus=True):
                nonlocal seq
                seq += 1; sent[seq] = time.time()
                await ws.send_str(json.dumps(dict(type="input", src="kbd", seq=seq, keys=keys, focus=focus)))
            async def enter_and_wait(timeout=3.0):
                """press Enter, then wait until telemetry `enabled` changes (the tick can be ~200 ms at RTF 0.1) or `timeout` s pass.  -> waited seconds (printed by the caller)"""
                prev = tel.get("enabled")
                await send(["Enter"]); await send([])
                t1 = time.time()
                while time.time() - t1 < timeout and tel.get("enabled") == prev:
                    await send([]); await asyncio.sleep(0.05)
                return time.time() - t1
            async def hold(keys, dur):
                end = time.time() + dur
                while time.time() < end:
                    await send(keys); await asyncio.sleep(0.02)
            while not tel.get("ready"):
                await asyncio.sleep(0.2)
                if time.time() - t0 > 240: raise SystemExit("sim never ready")
            print("ready after", round(time.time() - t0, 1), "s", flush=True)
            await hold([], 1.0)
            if a.assist:                                   # assisted friction grasp via the page's button path (a 120 ms KeyG tap), then place via KeyH
                async def tap(code):
                    await send([code]); await asyncio.sleep(0.12); await send([])
                w = await enter_and_wait()
                print("armed:", tel["enabled"], f"(waited {w:.2f} s)", "assist panel telemetry:", tel.get("assist"), "can_grasp", tel.get("can_grasp"), flush=True)
                await tap("KeyG")
                t1 = time.time(); seen = []
                while time.time() - t1 < a.assist_timeout:
                    await send([]); await asyncio.sleep(0.1)
                    st = (tel.get("assist") or {}).get("state")
                    if not seen or seen[-1] != st: seen.append(st); print(f"  t={tel['t']} wall+{time.time()-t1:.0f}s assist state -> {st}", flush=True)
                    if st in ("HOLD", "FAILED"): break
                print("grasp result:", (tel.get("assist") or {}), "grasped", tel.get("grasped"), "beads_out", tel.get("beads_out"), flush=True)
                if a.place and (tel.get("assist") or {}).get("state") == "HOLD":
                    await hold(["KeyR"], 1.6)                  # lift up ~0.10 m
                    await send([]); await asyncio.sleep(0.5)
                    await tap("KeyH")
                    t1 = time.time(); seen = []
                    while time.time() - t1 < a.assist_timeout:
                        await send([]); await asyncio.sleep(0.1)
                        st = (tel.get("assist") or {}).get("state")
                        if not seen or seen[-1] != st: seen.append(st); print(f"  t={tel['t']} wall+{time.time()-t1:.0f}s place state -> {st}", flush=True)
                        if st == "IDLE" and (tel.get("assist") or {}).get("place") is not None: break
                    print("place result:", (tel.get("assist") or {}), "beads_out", tel.get("beads_out"), flush=True)
                r.cancel()
                if frames:
                    open(f"{a.out}/frame.jpg", "wb").write(frames[-1][1])
                return
            if a.pick:                                     # pick guidance scenario (server: --task pick --pick-backend mock): arm, scan, select first feasible non-stale, wait for the result
                async def wait_for(pred, timeout, what):
                    t1 = time.time()
                    while time.time() - t1 < timeout:
                        await send([]); await asyncio.sleep(0.1)
                        if pred(): return True
                    print(f"TIMEOUT waiting for {what}", flush=True); return False
                tl = []
                def mark(msg): tl.append((round(time.time() - t0, 1), msg)); print(f"  [{tl[-1][0]:6.1f}s] {msg}", flush=True)
                print("episode before arming:", tel.get("episode"), "pick:", {k: (tel.get("pick") or {}).get(k) for k in ("status", "backend", "planner")}, flush=True)
                w = await enter_and_wait()
                mark(f"armed={tel['enabled']} (waited {w:.2f} s) episode={(tel.get('episode') or {}).get('state')}")
                await ws.send_str(json.dumps(dict(type="pick_propose")))
                if not await wait_for(lambda: (tel.get("pick") or {}).get("proposals"), a.pick_timeout, "proposals"): r.cancel(); return
                pk = tel["pick"]
                mark("proposals: " + "; ".join(f"#{p['id']} {p['label']} {p['mode']}/{p['arm']} feasible={p['feasible']} {p['why']}" for p in pk["proposals"]))
                await hold([], 0.5)
                if not await wait_for(lambda: not tel["pick"]["scanning"] and tel["pick"]["snap_pose"] is not None, a.pick_timeout, "scan committed and finished (a scan-lift scan also returns the lift)"): r.cancel(); return
                await send([]); await asyncio.sleep(0.3)
                pk = tel["pick"]                               # re-read AFTER the scan committed (a telemetry taken earlier is not the state behind the boxes)
                # arms=nero: feasible is None ("unchecked") until select runs the planner (on-demand feasibility): select the named / first proposal unless it is already refused
                cand = [p for p in pk["proposals"] if p["feasible"] is not False and (a.pick_label is None or p["label"] == a.pick_label)]
                mark(f"stale={pk['stale']} ready_to_pick={pk['ready_to_pick']} snap_pose={pk['snap_pose']} lift_h={tel['lift_h']} stale_reason={pk.get('stale_reason')!r} growth={pk.get('growth')}")
                if not cand or pk["stale"]:
                    why = "stale proposals (the staleness rule is not loosened)" if pk["stale"] else "no proposal with feasible != False" + (f" and label {a.pick_label!r}" if a.pick_label else "")
                    print(f"OUTCOME: NOT_SELECTED  {why}; proposals:", [(p["id"], p["label"], p["feasible"], p.get("refusal"), p["why"]) for p in pk["proposals"]], "last_reject:", pk["last_reject"], flush=True); r.cancel(); return
                tgt = cand[0]; pk0 = dict(pk)
                await ws.send_str(json.dumps(dict(type="pick_select", id=tgt["id"])))
                mark(f"pick_select {tgt['id']} ({tgt['label']}) feasible={tgt['feasible']}")
                seen = []; p0 = tel["pose"][:]; t_hold = [None, None]; iv = dict(n=0, max=0.0); tsel = tel["t"]; tmp = [0.0]
                def prog():
                    st = tel["pick"]["status"]
                    if st != "idle" or len(seen) > 0:
                        iv["n"] += tel.get("interv_now", 0.0) > 0.0; iv["max"] = max(iv["max"], tel.get("interv_now", 0.0))
                    if not seen or seen[-1] != st: seen.append(st); mark(f"status -> {st} sim_t={tel['t']} skill={(tel['pick'].get('skill') or {}).get('state')} lift_h={tel['lift_h']} last_reject={tel['pick']['last_reject']!r}")
                    if st == "holding" and t_hold[0] is None: t_hold[0] = tel["t"]
                    if st == "holding": t_hold[1] = tel["t"]
                    return st in ("holding", "done", "failed") or (st == "idle" and len(seen) > 1)
                ok = await wait_for(prog, a.pick_timeout, "holding/done/failed")
                if ok and tel["pick"]["status"] == "holding":
                    await hold([], 3.0); prog()                  # keep watching the hold for a few seconds of wall time
                await send(["KeyW"]); await send([])
                pk = tel["pick"]
                code = (pk.get("error") or pk.get("last_reject") or "")
                outcome = "TIMEOUT" if not ok else "HELD" if pk["status"] == "holding" else ("REFUSED/FAILED " + str(code)) if pk["status"] == "failed" else f"ENDED {pk['status']}"
                print("final pick:", {k: pk.get(k) for k in ("status", "selected", "error", "error_help", "last_reject")}, "episode:", tel.get("episode"), flush=True)
                print("skill:", pk.get("skill"), "proposal after select:", [(p["id"], p["feasible"], p.get("check"), p.get("refusal")) for p in pk["proposals"]], flush=True)
                print("timeline:", seen, "base moved during pick:", [round(x - y, 3) for x, y in zip(tel["pose"], p0)], flush=True)
                print(f"OUTCOME: {outcome}  target={tgt['label']}  lift_h={tel['lift_h']} m  hold_sim_s={None if t_hold[0] is None else round(t_hold[1] - t_hold[0], 2)}  sim_s_since_select={round(tel['t'] - tsel, 1)}  grasped={tel.get('grasped')}  box_growth_at_pick={(pk0.get('growth') or {})}  shield_interv_ticks={iv['n']} max_interv_now={round(iv['max'], 3)} interv_frac={tel.get('interv_frac')}", flush=True)
                print("shield:", {k: tel.get(k) for k in ("interv_frac", "wall_clr", "enabled")}, "pose", [round(x, 3) for x in tel["pose"]], flush=True)
                r.cancel()
                return
            if a.tuck:                                     # tuck / camera / footprint scenario (live footprint server): arm, drive, N (tuck), C (cycle cameras), M (carry)
                async def tap(code, dur=0.12):
                    await send([code]); await asyncio.sleep(dur); await send([])
                print("hello-time telemetry fields:", {k: tel.get(k) for k in ("cam", "tuck", "people", "fp_mode", "fp_w", "fp_l", "fp_ms", "tray_off", "render_ms")}, flush=True)
                await send(["Enter"]); await send([]); await asyncio.sleep(0.2)
                p0 = tel["pose"][:]
                await hold(["KeyW"], 2.0)
                print("drive 2 s: pose delta", [round(x - y, 3) for x, y in zip(tel["pose"], p0)], "fp_w", tel["fp_w"], flush=True)
                await tap("KeyN")
                seen = []; t1 = time.time()
                while time.time() - t1 < a.tuck_timeout:
                    await send([]); await asyncio.sleep(0.1)
                    if not seen or seen[-1] != tel["tuck"]: seen.append(tel["tuck"]); print(f"  tuck state -> {tel['tuck']}  tray_off {tel['tray_off']} fp_w {tel['fp_w']} fp_l {tel['fp_l']} beads_out {tel['beads_out']}", flush=True)
                    if tel["tuck"] == "tucked": break
                await hold([], 1.0)
                print("tucked: fp_w", tel["fp_w"], "beads_out", tel["beads_out"], "cup", tel["cup_state"], "tilt", tel["cup_tilt"], flush=True)
                cams = []
                for i in range(5):
                    tf = len(frames)
                    cams.append(tel["cam"])
                    await asyncio.sleep(1.0)
                    if len(frames) > tf:
                        open(f"{a.out}/frame_{tel['cam']}.jpg", "wb").write(frames[-1][1])
                    await tap("KeyC")
                    await asyncio.sleep(0.3)
                print("cameras cycled:", cams, flush=True)
                await tap("KeyM")
                t1 = time.time(); seen = []
                while time.time() - t1 < a.tuck_timeout:
                    await send([]); await asyncio.sleep(0.1)
                    if not seen or seen[-1] != tel["tuck"]: seen.append(tel["tuck"]); print(f"  carry state -> {tel['tuck']}", flush=True)
                    if tel["tuck"] == "carry": break
                await hold([], 0.5)
                r.cancel()
                ft = [f[0] for f in frames]
                print("frames", len(frames), "fps", round((len(ft) - 1) / (ft[-1] - ft[0]), 1) if len(ft) > 2 else None)
                print("final tel:", {k: tel.get(k) for k in ("rtf", "tick_ms", "render_fps", "render_ms", "beads_out", "cup_state", "fp_mode", "fp_w", "fp_ms", "tuck", "cam", "people", "impl")})
                return
            if a.episode:
                print("episode before arming:", tel.get("episode"), flush=True)
            p0 = tel["pose"][:]; log.append(("disarmed hold W", None))
            await hold(["KeyW"], 1.0)
            print("disarmed + W: pose moved", [round(x - y, 3) for x, y in zip(tel["pose"], p0)], "enabled", tel["enabled"], flush=True)
            w = await enter_and_wait()
            print("armed:", tel["enabled"], f"(waited {w:.2f} s)", flush=True)
            if a.episode:
                print("episode after arming:", tel.get("episode"), flush=True)
            p0 = tel["pose"][:]; ta = tel["t"]; tw = time.time()
            await hold(["KeyW"], 3.0)
            print("drive 3 s wall: pose delta", [round(x - y, 3) for x, y in zip(tel["pose"], p0)], "speed", tel["speed"], "sim dt", round(tel["t"] - ta, 2), "rtf", tel["rtf"], flush=True)
            await send([]); await hold([], 0.8)
            print("after release: speed", tel["speed"], flush=True)
            await hold(["ArrowUp", "KeyT"], 1.5)
            print("tray jog: cmd", tel["cmd_twist"], "tick_ms", tel["tick_ms"], flush=True)
            # watchdog: hold W then go silent
            await hold(["KeyW"], 1.0)
            ps = tel["pose"][:]
            await asyncio.sleep(0.6)    # > 250 ms silent
            print("silent 0.6 s: watchdog", tel["watchdog"], "cmd", tel["cmd_twist"], "safe", tel["safe_twist"], flush=True)
            await asyncio.sleep(1.0)
            print("later: speed", tel["speed"], "pose delta since silence", [round(x - y, 3) for x, y in zip(tel["pose"], ps)], flush=True)
            await hold(["Escape"], 0.1); await hold([], 0.3)
            print("Esc latched:", tel["latched"], "enabled", tel["enabled"], flush=True)
            w = await enter_and_wait()
            print("Enter re-armed:", tel["enabled"], f"(waited {w:.2f} s)", flush=True)
            r.cancel()
    ft = [f[0] for f in frames]
    print("frames", len(frames), "fps", round((len(ft) - 1) / (ft[-1] - ft[0]), 1) if len(ft) > 2 else None)
    print("ack latency ms: median", round(sorted(lat)[len(lat)//2], 1), "p95", round(sorted(lat)[int(len(lat)*.95)], 1), "n", len(lat))
    print("final tel:", {k: tel[k] for k in ("rtf", "tick_ms", "render_fps", "beads_out", "cup_state", "wall_clr", "interv_frac", "impl")})
    open(f"{a.out}/frame.jpg", "wb").write(frames[-1][1])
    import cv2, numpy as np
    img = cv2.imdecode(np.frombuffer(frames[-1][1], np.uint8), 1); cv2.imwrite(f"{a.out}/frame.png", img); print("png", img.shape)

ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8765); ap.add_argument("--token", default="smoke123"); ap.add_argument("--out", required=True)
ap.add_argument("--assist", action="store_true", help="assisted friction-grasp scenario (server: --task coffee --grasp-mode friction --spawn-at cafe_counter_pick; --task carry has no counter)")
ap.add_argument("--tuck", action="store_true", help="tuck / camera-cycle / live-footprint scenario"); ap.add_argument("--tuck-timeout", type=float, default=60.0)
ap.add_argument("--pick", action="store_true", help="pick guidance scenario (server: --task pick --pick-backend mock)"); ap.add_argument("--pick-timeout", type=float, default=120.0); ap.add_argument("--pick-label", default=None, help="select the proposal with this label (default: the first feasible one)")
ap.add_argument("--episode", action="store_true", help="default scenario: also print tel.episode before / after arming")
ap.add_argument("--place", action="store_true"); ap.add_argument("--assist-timeout", type=float, default=240.0)
asyncio.run(main(ap.parse_args()))
