"""The 20 SafeTeleop validation scenarios (+ 7b magnitude checks).  SIMULATION ONLY (loopback server, scripted operator).

Every scenario is `async def sNN(c: Client, cfg: dict) -> Result | list[Result]`.  Pass criteria are written as `Result.check(what, value, expect,
ok)` rows and come from OBSERVABLE telemetry (tel.*, hello.*) only, never from server internals.  Numeric thresholds are ASSUMED display / test
choices of this harness (not safety bounds); each is the `expect` text of its check row.  Waits are on SIM time.

Groups (one server each, see run_validation.py):  carry (--task carry), pick (--task pick), pick_basket (--task pick --pick-props basket).
"""
from __future__ import annotations

import math
import re
import time
import traceback

from world_model.v2.runs.house.teleop.validate import checks as K
from world_model.v2.runs.house.teleop.validate.checks import Result
from world_model.v2.runs.house.teleop.validate.client import Client, Recorder

CH = ("base_t", "base_r", "lift", "arm_l", "arm_r", "tray")
RUNNING = ("planning", "ready", "executing", "cancelling", "recovering")   # statuses with the operator interlock (b4318e7 added recovering)


# ------------------------------------------------------------------------------------------------------------------ small telemetry helpers
def vmax(d):
    """largest requested / permitted magnitude over all viz channels of one tel."""
    return max((max(x.get("req", 0.0), x.get("perm", 0.0)) for x in (d.get("viz") or {}).values()), default=0.0)


def vch(d, ch, which="req"):
    return float(((d.get("viz") or {}).get(ch) or {}).get(which, 0.0))


def twist_gap(d):
    a, b = d.get("cmd_twist") or [0, 0, 0], d.get("safe_twist") or [0, 0, 0]
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def twist_norm(x):
    return math.sqrt(sum(v * v for v in (x or [0, 0, 0])))


def parse_ghost(text):
    """'vx +0.50  vy +0.00  wz -0.10' -> {vx, vy, wz} (None if unparsable)."""
    m = re.findall(r"(vx|vy|wz)\s*([+-]?\d+\.?\d*)", text or "")
    return {k: float(v) for k, v in m} or None


def dist(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def plateau(rec, fn, t1, width=0.5):
    """mean of fn over the sim-time window [t1 - width, t1] of the recording."""
    v = [fn(d) for t, d in rec.rows if t1 - width <= t <= t1]
    return mean(v)


class Edge:
    """call-once-per-new-sim-time debounce so duplicate telemetry messages do not count twice."""

    def __init__(self):
        self.t = None

    def new(self, d):
        t = d.get("t")
        if t == self.t:
            return False
        self.t = t
        return True


def R(sid, name, task="carry"):
    return Result(sid, name, task)


# ------------------------------------------------------------------------------------------------------------------ carry helpers
async def drive_into_obstacle(c, per_attempt=12.0, order=(("KeyS",), ("KeyA",), ("KeyD",), ("KeyW",))):
    """hold each direction in turn until the shield clearly intervenes (interv_now > 0.15 and |cmd - safe| > 0.05 on 3 consecutive new ticks).
    Returns (keys or None, [attempt dicts])."""
    tried = []
    for keys in order:
        c.held = set(keys)
        s0, n_hit, e = c.sim_clock, 0, Edge()

        def pred(cl):
            nonlocal n_hit
            d = cl.tel
            if e.new(d):
                n_hit = n_hit + 1 if (d.get("interv_now", 0.0) > 0.15 and twist_gap(d) > 0.05) else 0
            return n_hit >= 3
        ok = await c.wait_for(pred, sim_timeout=per_attempt)
        tried.append(dict(keys=list(keys), hit=bool(ok), sim_s=round(c.sim_clock - s0, 2), wall_clr=c.tel.get("wall_clr"), pose=c.tel.get("pose")))
        if ok:
            return keys, tried
        await c.release(1.0)
    return None, tried


OPPOSITE = {"KeyW": "KeyS", "KeyS": "KeyW", "KeyA": "KeyD", "KeyD": "KeyA"}


# ------------------------------------------------------------------------------------------------------------------ carry scenarios
async def s01(c, cfg):
    r = R("1", "safe teleop without intervention")
    await c.fresh()
    p0 = list(c.tel["pose"])
    with Recorder(c) as rec:
        t0 = c.sim_clock
        await c.send_keys(["KeyW"], 3.2)
        p1 = list(c.tel["pose"])
        await c.release(1.0)
    win = [d for t, d in rec.rows if t0 + 1.0 <= t <= t0 + 3.2]
    iv = [d.get("interv_now", 0.0) for d in win]
    gap = [twist_gap(d) for d in win]
    r.check("base moved while W held 3.2 s (m)", round(dist(p0, p1), 2), ">= 0.5", dist(p0, p1) >= 0.5)
    r.check("mean interv_now, window 1.0-3.2 s", mean(iv), "< 0.02", bool(iv) and mean(iv) < 0.02)
    r.check("max interv_now, window 1.0-3.2 s", max(iv, default=None), "< 0.10", bool(iv) and max(iv) < 0.10)
    r.check("max |cmd_twist - safe_twist|, window 1.0-3.2 s", max(gap, default=None), "< 0.05", bool(gap) and max(gap) < 0.05)
    r.check("no shield fallback label", sorted({d.get("shield_label") for d in win}), "none of brake_fallback/escape_fallback",
            not any(d.get("shield_label") in ("brake_fallback", "escape_fallback") for d in win))
    r.metric("min_wall_clr", min((d["wall_clr"] for d in win if d.get("wall_clr") is not None), default=None))
    r.metric("window_samples", len(win))
    r.metric("series_t_interv_clr_label", [(round(t - t0, 2), d.get("interv_now"), d.get("wall_clr"), d.get("shield_label")) for t, d in rec.rows if t0 <= t <= t0 + 4.0][::6])
    r.note("interv_now has a start-up transient (cmd ramp vs filter), so the window starts 1.0 s after the first key and ends at 3.2 s, before the wall about 2 m ahead of the start pose (h5 carry scene) triggers the shield")
    return r


async def s02(c, cfg):
    r = R("2", "safety-filter intervention")
    await c.fresh()
    with Recorder(c) as rec:
        keys, tried = await drive_into_obstacle(c, per_attempt=cfg.get("attempt_sim_s", 15.0))
        await c.release(0.5)
    r.metric("attempts", tried)
    iv = [d.get("interv_now", 0.0) for _, d in rec.rows]
    gap = [twist_gap(d) for _, d in rec.rows]
    r.check("shield telemetry flag", c.tel.get("shield"), "True", c.tel.get("shield") is True)
    r.check("a direction produced interv_now > 0.15 with |cmd - safe| > 0.05 (3 ticks)", keys and list(keys), "found", keys is not None)
    r.check("max interv_now", max(iv, default=None), "> 0.15", bool(iv) and max(iv) > 0.15)
    r.check("max |cmd_twist - safe_twist|", max(gap, default=None), "> 0.05", bool(gap) and max(gap) > 0.05)
    r.metric("min_wall_clr", min((d["wall_clr"] for _, d in rec.rows if d.get("wall_clr") is not None), default=None))
    return r


async def s03(c, cfg):
    r = R("3", "recovery after intervention")
    await c.fresh()
    keys, tried = await drive_into_obstacle(c, per_attempt=cfg.get("attempt_sim_s", 15.0))
    r.metric("attempts", tried)
    if keys is None:
        r.check("intervention reached first", None, "found", False)
        return r
    k = list(keys)[0]
    with Recorder(c) as rec:
        t0 = c.sim_clock
        await c.release(0.0)
        ok = await c.wait_for(lambda cl: cl.tel.get("interv_now", 1.0) < 0.02, sim_timeout=3.0)
        t_rel = c.sim_clock - t0
        await c.release(2.0)
        # with the operator's command at zero the shield still limits the braking (cup rows): a small interv_now while the base
        # slows is the filter working, not a failed recovery.  The 'no intervention' rule applies once the base has stopped.
        after = [(t, d) for t, d in rec.rows if t >= t0 + t_rel]
        iv_brake = [d.get("interv_now", 0.0) for t, d in after if d.get("speed", 0.0) >= 0.02]
        iv_after = [d.get("interv_now", 0.0) for t, d in after if d.get("speed", 1.0) < 0.02]
        p0 = list(c.tel["pose"])
        c.held = {OPPOSITE[k]}
        t1 = c.sim_clock
        await c.sleep_sim(2.5)
        p1 = list(c.tel["pose"])
        sp = max((d.get("speed", 0.0) for t, d in rec.rows if t >= t1), default=0.0)
        iv_move = [d.get("interv_now", 0.0) for t, d in rec.rows if t >= t1 + 1.0]
        await c.release(0.5)
    r.check("interv_now back below 0.02 after release (sim s)", round(t_rel, 2) if ok else None, "<= 3.0", ok)
    # interv_now = |(cmd_twist - safe_twist) / V_STICK| (shield.py filter).  With the command at zero it is the shield's own braking
    # output, so the recovery test is: it settles to ~0, not a cap on the ramp itself.  The cup-jerk rows (|a_k - a_k-1| <= J_MAX dt,
    # one-step QP, no look-ahead) make the braking overshoot zero and ring once before settling; that settled overshoot is known
    # shield behaviour (user ruling 2026-11-24: "settled overshoot") and is bounded in base speed, ASSUMED 0.05 m/s.
    iv_all = [d.get("interv_now", 0.0) for t, d in after]
    sp_rel = [d.get("speed", 0.0) for t, d in rec.rows if t0 <= t < t1]        # the 2 s hold only, before the drive-away
    first_low = next((i for i, v in enumerate(sp_rel) if v < 0.02), None)
    overshoot = max(sp_rel[first_low:]) if first_low is not None else None
    r.metric("interv_now max while braking after release (informational)", max(iv_brake, default=None))
    r.metric("interv_now after release, every 5th row (sim s, interv_now, speed)", [(round(t - t0, 2), d.get("interv_now"), round(d.get("speed", 0.0), 3)) for t, d in after[::5]])
    r.metric("first 1 s after the release, every row (sim s, interv_now, speed, shield_label, cmd_twist, safe_twist)",
             [(round(t - t0, 2), d.get("interv_now"), round(d.get("speed", 0.0), 3), d.get("shield_label"), d.get("cmd_twist"), d.get("safe_twist"))
              for t, d in rec.rows if t0 <= t <= t0 + 1.0])
    r.check("base stops within 2 s of the release (samples with speed < 0.02 m/s)", len(iv_after), ">= 5", len(iv_after) >= 5)
    r.check("interv_now settled at the end of the 2 s hold (max of the last 5 rows)", max(iv_all[-5:], default=None), "< 0.005", len(iv_all) >= 5 and max(iv_all[-5:]) < 0.005)
    r.check("settled overshoot: max base speed after it first fell below 0.02 m/s (m/s)", None if overshoot is None else round(overshoot, 3),
            "<= 0.05 (ASSUMED, user ruling 2026-11-24)", overshoot is not None and overshoot <= 0.05)
    r.check(f"motion resumes with {OPPOSITE[k]} (displacement m / peak speed m/s)", [round(dist(p0, p1), 2), round(sp, 2)], "disp >= 0.15 and speed >= 0.15",
            dist(p0, p1) >= 0.15 and sp >= 0.15)
    r.check("interv_now mean while moving away", mean(iv_move), "< 0.05", bool(iv_move) and mean(iv_move) < 0.05)
    return r


async def s04(c, cfg):
    r = R("4", "requested vs permitted visualization")
    await c.fresh()
    with Recorder(c) as rec:
        t0 = c.sim_clock
        await c.send_keys(["KeyW"], 3.0)
        t_free = c.sim_clock
        await c.release(1.0)
        keys, tried = await drive_into_obstacle(c, per_attempt=cfg.get("attempt_sim_s", 15.0))
        t_hit = c.sim_clock
        if keys is not None:
            await c.sleep_sim(1.0)
        await c.release(0.5)
    free = [d for t, d in rec.rows if t0 + 1.5 <= t <= t_free]
    d_free = [max(abs(vch(d, ch, "req") - vch(d, ch, "perm")) for ch in CH) for d in free]
    r.check("free drive: max over channels of |req - perm| (after 1.5 s)", max(d_free, default=None), "< 0.05", bool(d_free) and max(d_free) < 0.05)
    r.check("free drive: some channel requested > 0.1", max((vch(d, "base_t") for d in free), default=None), "> 0.1", bool(free) and max(vch(d, "base_t") for d in free) > 0.1)
    hit = [d for t, d in rec.rows if t >= t_hit - 1.0 and d.get("interv_now", 0.0) > 0.1]
    gaps = [max(vch(d, ch, "req") - vch(d, ch, "perm") for ch in CH) for d in hit]
    r.check("intervening: samples with interv_now > 0.1", len(hit), ">= 3", len(hit) >= 3)
    r.check("intervening: max over channels of (req - perm)", max(gaps, default=None), "> 0.05", bool(gaps) and max(gaps) > 0.05)
    # requested >= permitted holds only while the operator pushes into the obstacle.  After a release both rollouts start from the
    # current velocity; zero command vs the shield's limited braking can make the permitted displacement the larger one.
    cmd_n = lambda d: math.hypot(*(list(d.get("cmd_twist") or [0.0, 0.0])[:2]))
    pushing = [d for d in hit if cmd_n(d) > 0.05]
    released = [d for d in hit if cmd_n(d) <= 0.05]
    r.check("intervening while commanding (|cmd_twist| > 0.05): samples", len(pushing), ">= 3", len(pushing) >= 3)
    r.check("intervening while commanding: req >= perm - 0.02 on base_t", min((vch(d, "base_t", "req") - vch(d, "base_t", "perm") for d in pushing), default=None),
            ">= -0.02", bool(pushing) and min(vch(d, "base_t", "req") - vch(d, "base_t", "perm") for d in pushing) >= -0.02)
    r.metric("after release: min (req - perm) on base_t (informational)", min((vch(d, "base_t", "req") - vch(d, "base_t", "perm") for d in released), default=None))
    r.metric("attempts", tried)
    return r


async def s05(c, cfg):
    r = R("5", "base translation and rotation ghost / viz")
    await c.fresh()
    idle_txt = (c.tel.get("ghost") or {}).get("requested")
    r.check("ghost telemetry on at start", (c.tel.get("ghost") or {}).get("on"), "True", (c.tel.get("ghost") or {}).get("on") is True)
    seg = {}
    for name, key in (("W", "KeyW"), ("Q", "KeyQ"), ("E", "KeyE")):
        with Recorder(c) as rec:
            await c.send_keys([key], 2.0)
            await c.release(2.0)
        seg[name] = rec
    gW = [parse_ghost((d.get("ghost") or {}).get("requested")) or {} for _, d in seg["W"].rows]
    gQ = [parse_ghost((d.get("ghost") or {}).get("requested")) or {} for _, d in seg["Q"].rows]
    gE = [parse_ghost((d.get("ghost") or {}).get("requested")) or {} for _, d in seg["E"].rows]
    r.check("W: ghost.requested vx max", max((g.get("vx", 0.0) for g in gW), default=None), "> 0.05", bool(gW) and max(g.get("vx", 0.0) for g in gW) > 0.05)
    r.check("W: viz.base_t.req max / viz.base_r.req max", [max(vch(d, "base_t") for _, d in seg["W"].rows), max(vch(d, "base_r") for _, d in seg["W"].rows)],
            "base_t > 0.1 and base_r < 0.05",
            max(vch(d, "base_t") for _, d in seg["W"].rows) > 0.1 and max(vch(d, "base_r") for _, d in seg["W"].rows) < 0.05)
    r.check("Q: ghost.requested wz max (CCW +)", max((g.get("wz", 0.0) for g in gQ), default=None), "> 0.05", bool(gQ) and max(g.get("wz", 0.0) for g in gQ) > 0.05)
    r.check("Q: viz.base_r.req max / viz.base_t.req max", [max(vch(d, "base_r") for _, d in seg["Q"].rows), max(vch(d, "base_t") for _, d in seg["Q"].rows)],
            "base_r > 0.1 and base_t < 0.1",
            max(vch(d, "base_r") for _, d in seg["Q"].rows) > 0.1 and max(vch(d, "base_t") for _, d in seg["Q"].rows) < 0.1)
    r.check("E: ghost.requested wz min (CW -)", min((g.get("wz", 0.0) for g in gE), default=None), "< -0.05", bool(gE) and min(g.get("wz", 0.0) for g in gE) < -0.05)
    r.check("E: viz.base_r.req max", max(vch(d, "base_r") for _, d in seg["E"].rows), "> 0.1", max(vch(d, "base_r") for _, d in seg["E"].rows) > 0.1)
    r.check("idle ghost.requested text differs from the W text", [idle_txt, (c.tel.get("ghost") or {}).get("requested")], "idle text has vx +0.00",
            bool(idle_txt) and (parse_ghost(idle_txt) or {}).get("vx", 1.0) == 0.0)
    return r


async def s06(c, cfg):
    r = R("6", "arm / tray and lift viz")
    await c.fresh()
    plan = (("ArrowUp", ("arm_l", "arm_r", "tray")), ("ArrowLeft", ("arm_l", "arm_r", "tray")), ("PageUp", ("arm_l", "arm_r", "tray")),
            ("KeyT", ("arm_l", "arm_r", "tray")), ("KeyR", ("lift",)), ("KeyF", ("lift",)))
    for key, chans in plan:
        with Recorder(c) as rec:
            await c.send_keys([key], 1.5)
            await c.release(1.5)
        peak = {ch: max((vch(d, ch, "req") for _, d in rec.rows), default=0.0) for ch in CH}
        r.check(f"{key}: max viz req over {'/'.join(chans)}", {k: round(v, 3) for k, v in peak.items()}, "> 0.02 in one of the expected channels",
                max(peak[ch] for ch in chans) > 0.02)
        r.metric(f"peak_{key}", {k: round(v, 3) for k, v in peak.items()})
    return r


async def s07(c, cfg):
    r = R("7", "release response: smooth decay")
    await c.fresh()
    with Recorder(c) as rec:
        await c.send_keys(["KeyW"], 3.0)
        t_rel = c.sim_clock
        await c.release(3.0)
    for which in ("req", "perm"):
        ts, vs = K.dedupe_time(*rec.series(lambda d, w=which: vch(d, "base_t", w)))
        pre = [v for t, v in zip(ts, vs) if t_rel - 0.5 <= t <= t_rel]
        post = [(t, v) for t, v in zip(ts, vs) if t >= t_rel]
        pt, pv = [t for t, _ in post], [v for _, v in post]
        gt, gv = K.resample(pt, pv, 0.1) if len(pt) > 2 else (pt, pv)
        n_up, worst_up = K.violations(gv, "down", 0.01)       # rises after release
        rel_drop = K.max_relative_drop(gv)
        t_lo = K.first_time_below(gt, gv, 0.02)
        r.check(f"{which}: plateau before release", mean(pre), "> 0.2", bool(pre) and mean(pre) > 0.2)
        r.check(f"{which}: rises after release (count of steps > 0.01 up, 0.1 s grid)", n_up, "0", n_up == 0)
        r.check(f"{which}: largest relative drop per 0.1 s (a snap to 0 is 1.0, first-order tau 0.2 s is 0.39)", rel_drop, "< 0.7", rel_drop < 0.7)
        r.check(f"{which}: falls to <= 0.02 within (sim s after release)", t_lo, "<= 2.5", t_lo is not None and t_lo <= 2.5)
        r.metric(f"{which}_series_0.1s", [round(v, 3) for v in gv[:30]])
    return r


async def s07b(c, cfg):
    """graded magnitude: gamepad stick levels / ramps / dither / repeatability on viz.base_r (in-place rotation, no travel) and base_t (short W)."""
    r = R("7b", "motion magnitude with graded input (pad)")
    await c.fresh()
    # --- staircase up / down on wz (rotation in place)
    levels = [0.2, 0.4, 0.6, 0.8, 1.0]
    hold = 2.0
    up, down = [], []
    with Recorder(c) as rec:
        src_seen = set()
        for lv in levels:
            c.set_pad(wz=lv)
            await c.sleep_sim(hold)
            up.append(plateau(rec, lambda d: vch(d, "base_r"), c.sim_clock))
            src_seen.add(c.tel.get("src"))
        for lv in reversed(levels):
            c.set_pad(wz=lv)
            await c.sleep_sim(hold)
            down.append(plateau(rec, lambda d: vch(d, "base_r"), c.sim_clock))
        c.set_pad(wz=0.0)
        await c.sleep_sim(1.0)
    r.check("active input source while the pad drives", sorted(map(str, src_seen)), "contains pad", "pad" in src_seen)
    r.check("stair up: plateau viz.base_r.req at stick 0.2..1.0", up, "strictly increasing (gap >= 0.02)", all(v is not None for v in up) and K.strictly_increasing(up, 0.02))
    r.check("stair down: plateau viz.base_r.req at stick 1.0..0.2", down, "strictly decreasing (gap >= 0.02)",
            all(v is not None for v in down) and K.strictly_increasing(list(reversed(down)), 0.02))
    r.check("same stick level up vs down (max |diff|)", max(abs(a - b) for a, b in zip(up, reversed(down))) if all(v is not None for v in up + down) else None,
            "< 0.05", all(v is not None for v in up + down) and max(abs(a - b) for a, b in zip(up, reversed(down))) < 0.05)
    # --- continuous ramps
    async def ramp(lo, hi, dur, step=0.25):
        n = int(dur / step)
        with Recorder(c) as rr:
            for i in range(n + 1):
                c.set_pad(wz=lo + (hi - lo) * i / n)
                await c.sleep_sim(step)
        ts, vs = K.dedupe_time(*rr.series(lambda d: vch(d, "base_r")))
        return K.resample(ts, vs, 0.25) if len(ts) > 2 else (ts, vs)
    gt, gv = await ramp(0.1, 1.0, 8.0)
    nv, wv = K.violations(gv, "up", 0.02)
    r.check("ramp up 0.1 -> 1.0 over 8 s: net rise of viz", (gv[-1] - gv[0]) if gv else None, "> 0.25", bool(gv) and gv[-1] - gv[0] > 0.25)
    r.check("ramp up: steps that fall by > 0.02 (0.25 s grid)", nv, "<= 1", nv <= 1)
    r.check("ramp up: largest step per 0.25 s", K.max_step(gv), "< 0.15 (continuous, no jumps)", bool(gv) and K.max_step(gv) < 0.15)
    r.metric("ramp_up_viz", [round(v, 3) for v in gv[::2]])
    gt, gv = await ramp(1.0, 0.1, 8.0)
    nv, wv = K.violations(gv, "down", 0.02)
    r.check("ramp down 1.0 -> 0.1 over 8 s: net fall of viz", (gv[0] - gv[-1]) if gv else None, "> 0.25", bool(gv) and gv[0] - gv[-1] > 0.25)
    r.check("ramp down: steps that rise by > 0.02", nv, "<= 1", nv <= 1)
    r.check("ramp down: largest step per 0.25 s", K.max_step(gv), "< 0.15", bool(gv) and K.max_step(gv) < 0.15)
    r.metric("ramp_down_viz", [round(v, 3) for v in gv[::2]])
    c.set_pad(wz=0.0)
    await c.sleep_sim(2.0)
    # --- dither: stick 0.5 +- 0.05 alternating every 0.04 s vs a constant 0.5
    async def seg(dither):
        with Recorder(c) as rr:
            n = int(4.0 / 0.04)
            for i in range(n):
                c.set_pad(wz=0.5 + (0.05 if (dither and i % 2) else (-0.05 if dither else 0.0)))
                await c.sleep_sim(0.04)
        t_end = c.sim_clock
        vs = [vch(d, "base_r") for t, d in rr.rows if t >= t_end - 2.5]
        return K.stats(vs)
    st_c, st_d = await seg(False), await seg(True)
    c.set_pad(wz=0.0)
    await c.sleep_sim(2.0)
    r.check("constant 0.5 stick: std of viz over 2.5 s", st_c["std"], "< 0.02", st_c["std"] is not None and st_c["std"] < 0.02)
    r.check("dither 0.5 +- 0.05 at 12 Hz: std of viz over 2.5 s", st_d["std"], "< 0.03", st_d["std"] is not None and st_d["std"] < 0.03)
    r.metric("dither_mean_vs_const", [None if st_d["mean"] is None else round(st_d["mean"], 3), None if st_c["mean"] is None else round(st_c["mean"], 3)])
    # --- repeatability
    plat = []
    for _ in range(2):
        with Recorder(c) as rr:
            c.set_pad(wz=0.6)
            await c.sleep_sim(2.5)
            plat.append(plateau(rr, lambda d: vch(d, "base_r"), c.sim_clock))
            c.set_pad(wz=0.0)
            await c.sleep_sim(3.0)
    r.check("same stick (0.6) twice: plateau viz", plat, "|diff| <= 0.02", None not in plat and abs(plat[0] - plat[1]) <= 0.02)
    # --- translation staircase on base_t (short forward drive)
    tl, tv = [0.3, 0.6, 0.9], []
    with Recorder(c) as rr:
        for lv in tl:
            c.set_pad(vx=lv)
            await c.sleep_sim(1.5)
            tv.append(plateau(rr, lambda d: vch(d, "base_t"), c.sim_clock, 0.3))
        c.set_pad(vx=0.0)
    r.check("translation stair: viz.base_t.req at stick 0.3 / 0.6 / 0.9", tv, "strictly increasing (gap >= 0.02)", None not in tv and K.strictly_increasing(tv, 0.02))
    await c.release(2.0)
    await c.clear_pad()
    # --- preset (digit keys) changes the magnitude too
    pl = []
    for key in ("Digit1", "Digit3"):
        await c.tap(key)
        with Recorder(c) as rr:
            c.set_pad(wz=0.8)
            await c.sleep_sim(2.0)
            pl.append(plateau(rr, lambda d: vch(d, "base_r"), c.sim_clock))
            c.set_pad(wz=0.0)
            await c.sleep_sim(2.0)
    await c.clear_pad()
    await c.tap("Digit2")
    r.check("speed preset slow (1) vs fast (3), same stick 0.8: plateau viz", pl, "fast > slow + 0.05", None not in pl and pl[1] > pl[0] + 0.05)
    return r


async def s08(c, cfg):
    r = R("8", "ghost toggle (O)")
    await c.fresh()
    with Recorder(c) as rec:
        c.held = {"KeyQ"}
        await c.sleep_sim(1.5)
        on0 = [vmax(d) for _, d in rec.rows]
        r.check("ghost on: viz max while Q held", max(on0, default=None), "> 0.1", bool(on0) and max(on0) > 0.1)
        r.check("ghost on: tel.ghost.on", (c.tel.get("ghost") or {}).get("on"), "True", (c.tel.get("ghost") or {}).get("on") is True)
        await c.tap("KeyO")
        t_off = c.sim_clock
        await c.sleep_sim(1.5)
        t_off_end = c.sim_clock
    off = [(d, vmax(d)) for t, d in rec.rows if t_off + 0.3 <= t <= t_off_end]
    r.check("ghost off (Q still held): viz max over 1.2 s", max((v for _, v in off), default=None), "< 0.005", bool(off) and max(v for _, v in off) < 0.005)
    r.check("ghost off: tel.ghost.on", (c.tel.get("ghost") or {}).get("on"), "False", (c.tel.get("ghost") or {}).get("on") is False)
    with Recorder(c) as rec2:
        await c.tap("KeyO")
        t_on = c.sim_clock
        await c.sleep_sim(1.5)
    on1 = [vmax(d) for t, d in rec2.rows if t >= t_on + 0.5]
    r.check("ghost back on: viz max (after 0.5 s)", max(on1, default=None), "> 0.1", bool(on1) and max(on1) > 0.1)
    r.check("ghost back on: tel.ghost.on", (c.tel.get("ghost") or {}).get("on"), "True", (c.tel.get("ghost") or {}).get("on") is True)
    await c.release(0.5)
    return r


async def s09(c, cfg):
    r = R("9", "shield toggle (V)")
    await c.fresh()
    s0 = c.tel.get("shield")
    await c.tap("KeyV")
    ok1 = await c.wait_for(lambda cl: cl.tel.get("shield") == (not s0), sim_timeout=2.0)
    r.check("V flips tel.shield", [s0, c.tel.get("shield")], "flipped", ok1)
    await c.sleep_sim(0.5)
    await c.tap("KeyV")
    ok2 = await c.wait_for(lambda cl: cl.tel.get("shield") == s0, sim_timeout=2.0)
    r.check("second V restores tel.shield", [s0, c.tel.get("shield")], "restored", ok2)
    r.check("shield was on at start (server --shield)", s0, "True", s0 is True)
    return r


async def s10(c, cfg):
    r = R("10", "emergency stop (Esc) and re-arm (Enter)")
    await c.fresh()
    with Recorder(c) as rec:
        await c.send_keys(["KeyW"], 2.5)
        pre = [vmax(d) for t, d in rec.rows if t >= c.sim_clock - 0.5]
        n0 = len(rec.rows)
        await c.tap("Escape")
        await c.sleep_sim(1.0)
    r.check("viz max just before Esc", mean(pre), "> 0.2", bool(pre) and mean(pre) > 0.2)
    rows = rec.rows[n0 - 1:]
    idx = next((i for i, (_, d) in enumerate(rows) if d.get("latched")), None)
    r.check("tel.latched becomes True", idx is not None, "True", idx is not None)
    if idx is not None:
        lat = rows[idx:]
        zero = lambda d: twist_norm(d.get("cmd_twist")) < 1e-3 and vmax(d) < 0.005
        iz = next((i for i, (_, d) in enumerate(lat) if zero(d)), None)
        r.metric("rows_press_to_latched", idx)
        r.metric("rows_latched_to_cmd_and_viz_zero", iz)
        r.metric("latched_rows_sim_dt_cmd_safe_viz", [(round(t - lat[0][0], 3), round(twist_norm(d.get("cmd_twist")), 3), round(twist_norm(d.get("safe_twist")), 3), round(vmax(d), 3)) for t, d in lat[:40:2]])
        r.check("rows from key press to latched flag", idx, "<= 8", idx <= 8)
        r.check("rows from latched flag to cmd_twist and viz both zero", iz, "<= 3", iz is not None and iz <= 3)
        if iz is not None:
            after = [d for _, d in lat[iz:]]
            r.check("after that, W still held for 1 s: max |cmd_twist| / max viz", [max(twist_norm(d.get("cmd_twist")) for d in after), max(vmax(d) for d in after)],
                    "< 0.001 / 0.005 (viz snaps, no decay tail)", all(zero(d) for d in after))
        st = [(t - lat[0][0], twist_norm(d.get("safe_twist"))) for t, d in lat]
        sv = [v for _, v in st]
        n_up, worst = K.violations(sv, "down", 0.05)
        t_lo = K.first_time_below([t for t, _ in st], sv, 0.01)
        r.check("safe_twist after latch: braking ramp is monotone (steps up by > 0.05)", n_up, "0", n_up == 0)
        r.check("safe_twist after latch: reaches < 0.01 within (sim s from the latched row)", t_lo, "<= 1.5", t_lo is not None and t_lo <= 1.5)
        r.note("server fact: cmd_twist and viz are zero from the 2nd latched row, but safe_twist (the shield output) brakes along a decel ramp (~0.7 s from 0.54 m/s), it does not snap to 0")
        r.check("enabled False while latched", lat[0][1].get("enabled"), "False", lat[0][1].get("enabled") is False)
    await c.release(0.5)
    p0 = list(c.tel["pose"])
    await c.tap("Enter")
    ok = await c.wait_for(lambda cl: cl.tel.get("latched") is False and cl.tel.get("enabled") is True, sim_timeout=3.0)
    r.check("Enter clears latch and re-arms", [c.tel.get("latched"), c.tel.get("enabled")], "[False, True]", ok)
    with Recorder(c) as rec2:
        await c.send_keys(["KeyW"], 2.0)
    p1 = list(c.tel["pose"])
    r.check("after re-arm: base moves again (m) / viz max", [round(dist(p0, p1), 2), max((vmax(d) for _, d in rec2.rows), default=0.0)], "disp >= 0.2 and viz > 0.1",
            dist(p0, p1) >= 0.2 and max((vmax(d) for _, d in rec2.rows), default=0.0) > 0.1)
    await c.release(0.5)
    return r


async def s11(c, cfg):
    r = R("11", "episode reset (Backspace)")
    await c.fresh()
    p0 = list(c.tel["pose"])
    await c.send_keys(["KeyW"], 2.5)
    p1 = list(c.tel["pose"])
    r.check("before reset: moved (m), episode state, viz max", [round(dist(p0, p1), 2), c.episode().get("state"), round(vmax(c.tel), 3)],
            "disp >= 0.3, ACTIVE, viz > 0.1", dist(p0, p1) >= 0.3 and c.episode().get("state") == "ACTIVE" and vmax(c.tel) > 0.1)
    n0 = c.n_resets
    await c.fresh(arm=False, force=True)
    await c.sleep_sim(0.5)
    t = c.tel
    r.check("reset observed (ready went False -> True)", c.n_resets - n0, ">= 1", c.n_resets > n0)
    r.check("episode state after reset", c.episode().get("state"), "IDLE", c.episode().get("state") == "IDLE")
    r.check("pose back at the start (m)", round(dist(t["pose"], p0), 3), "<= 0.05", dist(t["pose"], p0) <= 0.05)
    r.check("viz max after reset", vmax(t), "< 0.005", vmax(t) < 0.005)
    g = t.get("ghost") or {}
    r.check("ghost cleared: shown False and gap 0", [g.get("shown"), g.get("gap")], "shown False, 'ghost 0 cm / 0 deg'", g.get("shown") is False and str(g.get("gap", "")).startswith("ghost 0 cm"))
    r.check("disarmed after reset", t.get("enabled"), "False", t.get("enabled") is False)
    r.check("outcome cleared", c.episode().get("outcome"), "None", c.episode().get("outcome") is None)
    return r


async def s12(c, cfg):
    r = R("12", "camera switching")
    await c.fresh()
    cams = list(c.hello.get("cameras") or [])
    r.check("hello.cameras", cams, ">= 2 cameras", len(cams) >= 2)
    start = c.tel.get("cam")
    c.held = {"KeyQ"}
    await c.sleep_sim(2.5)
    with Recorder(c) as rec:
        await c.sleep_sim(0.8)
    base = mean(vch(d, "base_r") for _, d in rec.rows)
    seen, devs = [start], []
    for i in range(len(cams)):
        want = cams[(cams.index(start) + i + 1) % len(cams)] if start in cams else None
        await c.tap("KeyC")
        ok = await c.wait_for(lambda cl, w=want: cl.tel.get("cam") == w, sim_timeout=2.0)
        with Recorder(c) as rr:
            await c.sleep_sim(0.6)
        m = mean(vch(d, "base_r") for _, d in rr.rows)
        devs.append(None if (m is None or base is None) else abs(m - base))
        seen.append(c.tel.get("cam"))
        if not ok:
            r.note(f"camera did not become {want}")
    await c.release(0.5)
    r.check("C cycles through every camera in hello.cameras order and returns to the start", seen, f"{cams} cycled", seen[:-1] == [cams[(cams.index(start) + i) % len(cams)] for i in range(len(cams))] and seen[-1] == start if start in cams else False)
    r.check("viz.base_r.req during Q: max deviation from the pre-switch plateau", max((d for d in devs if d is not None), default=None), "<= 0.03",
            bool(devs) and None not in devs and max(devs) <= 0.03)
    r.metric("plateau_before_switch", base)
    r.metric("cams_seen", seen)
    return r


async def s20(c, cfg):
    r = R("20", "end-to-end transport to the episode goal")
    await c.fresh()
    goal = c.episode().get("goal")
    r.check("episode goal published", goal, "[x, y]", bool(goal))
    if not goal:
        return r
    budget = cfg.get("transport_sim_s", 240.0)
    s0, e = c.sim_clock, Edge()
    d_goal = None
    while c.ready and c.episode().get("state") == "ACTIVE" and c.sim_clock - s0 < budget and not c.closed:
        x, y, yaw = c.tel["pose"]
        dx, dy = goal[0] - x, goal[1] - y
        cs, sn = math.cos(yaw), math.sin(yaw)
        xb, yb = cs * dx + sn * dy, -sn * dx + cs * dy
        d_goal, brg = math.hypot(dx, dy), math.atan2(yb, xb)
        keys = []
        if d_goal < 0.15:
            keys = []
        elif d_goal < 0.7:
            if xb > 0.06: keys.append("KeyW")
            elif xb < -0.06: keys.append("KeyS")
            if yb > 0.06: keys.append("KeyA")
            elif yb < -0.06: keys.append("KeyD")
        else:
            if brg > 0.25: keys.append("KeyQ")
            elif brg < -0.25: keys.append("KeyE")
            if abs(brg) < 0.7: keys.append("KeyW")
        c.held = set(keys)
        await c.sleep_sim(0.15)
    await c.release(1.0)
    ep = c.episode()
    out = ep.get("outcome") or {}
    d_end = dist(c.tel["pose"], goal)
    r.metric("sim_s_used", round(c.sim_clock - s0, 1))
    r.metric("dist_to_goal_m", round(d_end, 3))
    r.metric("outcome", out)
    r.check("episode outcome result", [ep.get("state"), out.get("result"), out.get("reason")], "OUTCOME / success", ep.get("state") == "OUTCOME" and out.get("result") == "success")
    r.check("cup state", c.tel.get("cup_state"), "ok", c.tel.get("cup_state") == "ok")
    if not (ep.get("state") == "OUTCOME" and out.get("result") == "success"):
        r.note(f"goal not reached within {budget:.0f} s sim: distance {d_end:.2f} m")
    return r


# ------------------------------------------------------------------------------------------------------------------ pick helpers
async def scan(c, timeout=90.0):
    """pick_propose and wait for fresh proposals; returns (ok, wall_s, sim_s)."""
    s0, w0 = c.sim_clock, time.time()
    c.held = set()
    await c.pick_propose()
    await c.wait_for(lambda cl: cl.pick().get("scanning") is True, sim_timeout=5.0, wall_timeout=20.0)
    ok = await c.wait_for(lambda cl: cl.pick().get("scanning") is False and bool(cl.pick().get("proposals")) and not cl.pick().get("stale"), sim_timeout=timeout)
    return ok, time.time() - w0, c.sim_clock - s0


def feasible(c):
    ps = [p for p in c.pick().get("proposals") or [] if p.get("feasible")]
    ps.sort(key=lambda p: (0 if "mug" in str(p.get("label", "")).lower() else 1, p.get("id", 0)))
    return ps


def skill_state(d):
    return (d.get("pick") or {}).get("skill", {}) and (d["pick"]["skill"] or {}).get("state")


async def s13(c, cfg):
    r = R("13", "scanning: proposals and boxes", "pick")
    await c.fresh()
    r.check("hello.pick", c.hello.get("pick"), "dict(planner, backend)", bool(c.hello.get("pick")))
    r.check("status before scan", c.pick().get("status"), "idle", c.pick().get("status") == "idle")
    ok, wall_s, sim_s = await scan(c)
    ps = c.pick().get("proposals") or []
    fw, fh = (c.pick().get("frame") or [640, 360])
    r.check("proposals appeared after pick_propose", len(ps), ">= 1", ok and len(ps) >= 1)
    r.metric("scan_wall_s", round(wall_s, 1))
    r.metric("scan_sim_s", round(sim_s, 2))

    def good_box(b):
        return isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b) and 0 <= b[0] < b[2] <= fw + 1 and 0 <= b[1] < b[3] <= fh + 1
    r.check("every proposal has box2d [x0,y0,x1,y1] inside the frame", [p.get("box2d") for p in ps], f"4 numbers, x0<x1<={fw}, y0<y1<={fh}", bool(ps) and all(good_box(p.get("box2d")) for p in ps))
    r.check("frame", c.pick().get("frame"), "[640, 360]", c.pick().get("frame") == [640, 360])
    r.check("proposals carry label / feasible / id", [(p.get("id"), p.get("label"), p.get("feasible")) for p in ps], "all present", bool(ps) and all(p.get("label") is not None and p.get("feasible") is not None and p.get("id") is not None for p in ps))
    r.check("fresh scan is not stale; snap_pose set", [c.pick().get("stale"), c.pick().get("snap_pose")], "stale False, snap_pose present", c.pick().get("stale") is False and bool(c.pick().get("snap_pose")))
    r.check("ready_to_pick", c.pick().get("ready_to_pick"), "True", c.pick().get("ready_to_pick") is True)
    r.metric("proposals", [(p.get("id"), p.get("label"), p.get("mode"), p.get("arm"), p.get("feasible"), p.get("why")) for p in ps])
    return r


async def s14_17(c, cfg):
    r14 = R("14", "feasible selection -> holding -> episode success", "pick")
    r17 = R("17", "successful assisted grasp (phase timings)", "pick")
    await c.fresh()
    ok, _, _ = await scan(c)
    cand = feasible(c)
    if not (ok and cand):
        r14.check("a feasible proposal exists", [(p.get("id"), p.get("feasible")) for p in c.pick().get("proposals") or []], ">= 1 feasible", False)
        return [r14, r17]
    tgt = cand[0]
    timeline, last = [], [None]
    with Recorder(c) as rec:
        t_sel = c.sim_clock
        w_sel = time.time()
        await c.pick_select(tgt["id"])
        started = await c.wait_for(lambda cl: cl.pick().get("status") in RUNNING or cl.pick().get("status") in ("holding", "done", "failed"), sim_timeout=10.0)
        done = await c.wait_for(lambda cl: cl.pick().get("status") in ("holding", "done", "failed"), sim_timeout=cfg.get("pick_sim_s", 300.0))
        await c.wait_for(lambda cl: cl.episode().get("state") == "OUTCOME", sim_timeout=5.0, wall_timeout=30.0)
    for t, d in rec.rows:
        key = ((d.get("pick") or {}).get("status"), skill_state(d))
        if key != last[0]:
            timeline.append((round(t - t_sel, 2), key[0], key[1]))
            last[0] = key
    pk, ep = c.pick(), c.episode()
    out = ep.get("outcome") or {}
    statuses = [s for _, s, _ in timeline]
    r14.check(f"select {tgt.get('label')} id={tgt.get('id')}: leaves idle within 10 s sim", started, "True", started)
    r14.check("status sequence reaches executing", statuses, "contains executing", "executing" in statuses)
    r14.check("final pick status", pk.get("status"), "holding or done", pk.get("status") in ("holding", "done"))
    r14.check("episode outcome", [ep.get("state"), out.get("result")], "OUTCOME / success", ep.get("state") == "OUTCOME" and out.get("result") == "success")
    r14.metric("timeline_sim_s_status_skill", timeline)
    r14.metric("episode_outcome", out)
    r17.check("grasp completed without error", [pk.get("status"), pk.get("error")], "holding/done, no error", pk.get("status") in ("holding", "done") and not pk.get("error"))
    r17.check("telemetry shows at least two distinct statuses (phase timings recorded)", statuses, ">= 2 distinct", len(set(statuses)) >= 2)
    t_exec = next((t for t, s, _ in timeline if s == "executing"), None)
    t_hold = next((t for t, s, _ in timeline if s in ("holding", "done")), None)
    r17.metric("t_plan_sim_s (select -> executing)", t_exec)
    r17.metric("t_execute_sim_s (executing -> holding)", None if t_exec is None or t_hold is None else round(t_hold - t_exec, 2))
    r17.metric("t_total_sim_s", t_hold)
    r17.metric("wall_s", round(time.time() - w_sel, 1))
    r17.metric("timeline_sim_s_status_skill", timeline)
    r17.metric("grasped_flag", c.tel.get("grasped"))
    r17.note("same run as scenario 14; timings are sim seconds from the select message; the skill uses the server's pick/skill.py (weld grasp)")
    return [r14, r17]


async def s15(c, cfg):
    r = R("15", "infeasible / unavailable selection is refused with a reason", "pick")
    await c.fresh()
    ok, _, _ = await scan(c)
    ps = c.pick().get("proposals") or []
    inf = [p for p in ps if not p.get("feasible")]
    r.metric("proposals", [(p.get("id"), p.get("label"), p.get("feasible"), p.get("why")) for p in ps])
    r.metric("infeasible_proposals_in_this_prop_set", len(inf))
    r.check("scan produced proposals", len(ps), ">= 1", ok and len(ps) >= 1)
    if inf:
        await c.pick_select(inf[0]["id"])
        got = await c.wait_for(lambda cl: "infeasible" in str(cl.pick().get("last_reject", "")).lower(), sim_timeout=3.0, wall_timeout=30.0)
        r.check(f"select infeasible id={inf[0]['id']}: pick.last_reject", c.pick().get("last_reject"), "contains 'infeasible' + reason", got and len(str(c.pick().get("last_reject"))) > len("infeasible: "))
        await c.sleep_sim(1.0)
        r.check("status stays idle after the refused select", c.pick().get("status"), "idle", c.pick().get("status") == "idle")
    else:
        r.note("this prop set yields no infeasible proposal; only the vanished-id refusal is exercised")
    bad = 999
    await c.pick_select(bad)
    got = await c.wait_for(lambda cl: f"{bad}" in str(cl.pick().get("last_reject", "")), sim_timeout=3.0, wall_timeout=30.0)
    r.check("select an id that is not in the scan (999): pick.last_reject", c.pick().get("last_reject"), "names the id (no proposal 999)", got)
    await c.sleep_sim(1.0)
    r.check("status stays idle", [c.pick().get("status"), c.pick().get("error")], "idle, no error", c.pick().get("status") == "idle" and not c.pick().get("error"))
    r.check("episode still ACTIVE (refusal is not terminal)", c.episode().get("state"), "ACTIVE", c.episode().get("state") == "ACTIVE")
    return r


async def s16(c, cfg):
    r = R("16", "stale invalidation and rescan", "pick")
    await c.fresh()
    ok, _, _ = await scan(c)
    r.check("fresh scan: stale False", [ok, c.pick().get("stale")], "True, False", ok and c.pick().get("stale") is False)
    snap0 = c.pick().get("snap_pose")
    await c.send_keys(["KeyS"], 0.8)
    await c.release(0.0)
    await c.wait_for(lambda cl: cl.tel.get("speed", 1.0) < 0.02, sim_timeout=10.0)
    st = await c.wait_for(lambda cl: cl.pick().get("stale") is True, sim_timeout=2.0)
    r.check("after the base moved: stale", [c.pick().get("stale"), round(dist(c.tel["pose"], snap0), 3) if snap0 else None], "True; moved > 0.02 m", st)
    r.check("ready_to_pick False while stale", c.pick().get("ready_to_pick"), "False", c.pick().get("ready_to_pick") is False)
    cand = feasible(c)
    if cand:
        await c.pick_select(cand[0]["id"])
        got = await c.wait_for(lambda cl: "stale" in str(cl.pick().get("last_reject", "")).lower(), sim_timeout=3.0, wall_timeout=30.0)
        r.check("select on a stale box: pick.last_reject", c.pick().get("last_reject"), "contains 'stale'", got)
        r.check("status stays idle", c.pick().get("status"), "idle", c.pick().get("status") == "idle")
    else:
        r.check("a feasible proposal to try", 0, ">= 1", False)
    ok2, _, _ = await scan(c)
    snap1 = c.pick().get("snap_pose")
    r.check("rescan: stale False", [ok2, c.pick().get("stale")], "True, False", ok2 and c.pick().get("stale") is False)
    r.check("rescan: snap_pose at the current base pose (m)", round(dist(c.tel["pose"], snap1), 3) if snap1 else None, "<= 0.05", bool(snap1) and dist(c.tel["pose"], snap1) <= 0.05)
    r.check("rescan: snap_pose moved from the first one (m)", round(dist(snap0, snap1), 3) if snap0 and snap1 else None, "> 0.02", bool(snap0 and snap1) and dist(snap0, snap1) > 0.02)
    r.check("rescan: ready_to_pick", c.pick().get("ready_to_pick"), "True", c.pick().get("ready_to_pick") is True)
    return r


async def s18(c, cfg):
    r = R("18", "grasp failure and retry (nudge then pick)", "pick")
    await c.fresh()
    await scan(c)
    await c.send_keys(["KeyS"], 0.8)                      # the demo_client sequence: nudge, stop, rescan
    await c.release(0.0)
    await c.wait_for(lambda cl: cl.tel.get("speed", 1.0) < 0.02, sim_timeout=10.0)
    ok, _, _ = await scan(c)
    cand = feasible(c)
    if not (ok and cand):
        r.check("rescan with a feasible proposal", [ok, len(cand)], "True, >= 1", False)
        return r
    tgt = cand[0]
    attempts, retry_accepted = [], None
    for a in range(cfg.get("max_attempts", 3)):
        t0 = c.sim_clock
        await c.pick_select(tgt["id"])
        started = await c.wait_for(lambda cl: cl.pick().get("status") in RUNNING + ("holding", "done", "failed"), sim_timeout=10.0)
        if a > 0:
            # a fast planning failure goes failed -> planning -> failed between two telemetry rows, so the status alone cannot show
            # acceptance.  pick_link clears last_reject on an accepted select and sets it on a refused one.
            await c.sleep_sim(1.0)
            retry_accepted = bool(started) and not c.pick().get("last_reject")
        end = await c.wait_for(lambda cl: cl.pick().get("status") in ("holding", "done", "failed"), sim_timeout=cfg.get("pick_sim_s", 300.0))
        pk = c.pick()
        attempts.append(dict(attempt=a + 1, status=pk.get("status"), error=pk.get("error"), error_help=pk.get("error_help"), last_reject=pk.get("last_reject"),
                             sim_s=round(c.sim_clock - t0, 1)))
        if pk.get("status") != "failed":
            break
        await c.sleep_sim(1.0)
    r.metric("attempts", attempts)
    first = attempts[0] if attempts else {}
    failed_first = first.get("status") == "failed"
    h = first.get("error_help") or {}
    r.check("failure reproduced", "yes" if failed_first else "no", "informational: the nudge no longer forces a miss at HEAD; a forced failure needs a perturbation not available over the WebSocket", failed_first)
    if failed_first:
        r.check("attempt 1 error_help has code, message, action", h, "all three present", bool(h.get("code") and h.get("message") and h.get("action")))
        r.check("retry (select again after the failure) accepted", retry_accepted, "True", retry_accepted is True)
    r.metric("final_status", attempts[-1].get("status") if attempts else None)
    r.metric("error_codes", [(a_["attempt"], (a_["error"] or "").split(":")[0]) for a_ in attempts])
    if not failed_first:
        r.note("failure reproduced: no. Attempt 1 held, so failure reporting and retry were not exercised here (not a harness fault; the owner checks retry in a real-sim run)")
    r.note("pass does not require the retry to succeed; see metrics.attempts for every attempt's error / error_help")
    return r


async def s19(c, cfg):
    r = R("19", "pick cancellation and interlock", "pick")
    await c.fresh()
    ok, _, _ = await scan(c)
    cand = feasible(c)
    if not (ok and cand):
        r.check("scan with a feasible proposal", [ok, len(cand)], "True, >= 1", False)
        return r
    await c.pick_select(cand[0]["id"])
    running = await c.wait_for(lambda cl: cl.pick().get("status") in RUNNING, sim_timeout=15.0)
    r.check("pick reached a running status", c.pick().get("status"), "one of planning/ready/executing", running)
    p0 = list(c.tel["pose"])
    e = Edge()
    n, worst, ctrl, left_early = 0, 0.0, [], False
    with Recorder(c) as rec:
        c.held = {"KeyW", "KeyQ"}
        s0 = c.sim_clock
        while c.sim_clock - s0 < 1.5 and c.ready and not c.closed:
            await c.sleep_sim(0.1)
            if c.pick().get("status") not in RUNNING:
                left_early = True
                break
    for _, d in rec.rows:
        if (d.get("pick") or {}).get("status") in RUNNING:
            n += 1
            worst = max(worst, twist_norm(d.get("cmd_twist")))
    moved = dist(p0, c.tel["pose"])
    r.check("telemetry rows while running with W+Q held", n, ">= 3", n >= 3)
    r.check("operator base command while a pick runs: max |cmd_twist|", worst, "< 0.001", n >= 3 and worst < 1e-3)
    r.check("base displacement while W held during the pick (m)", round(moved, 3), "< 0.05", moved < 0.05)
    if left_early:
        r.note("pick left the running states before the 1.5 s interlock window ended")
    c.held = set()
    await c.pick_cancel()
    t_c = c.sim_clock
    saw_c = await c.wait_for(lambda cl: cl.pick().get("status") in ("cancelling", "idle", "failed"), sim_timeout=10.0)
    done = await c.wait_for(lambda cl: cl.pick().get("status") in ("idle", "failed", "holding", "done"), sim_timeout=cfg.get("cancel_sim_s", 120.0))
    pk = c.pick()
    code = str(pk.get("error") or "").split(":")[0]
    r.check("after pick_cancel: status", [pk.get("status"), code], "idle (or failed with CANCELLED)", done and (pk.get("status") == "idle" or (pk.get("status") == "failed" and code == "CANCELLED")))
    r.metric("cancel_to_idle_sim_s", round(c.sim_clock - t_c, 1))
    r.check("episode not ended by the cancel", c.episode().get("state"), "ACTIVE", c.episode().get("state") == "ACTIVE")
    await c.sleep_sim(0.5)
    p1 = list(c.tel["pose"])
    with Recorder(c) as rec2:
        await c.send_keys(["KeyS"], 1.5)
    p2 = list(c.tel["pose"])
    sp = max((d.get("speed", 0.0) for _, d in rec2.rows), default=0.0)
    r.check("manual drive works again after the cancel: displacement (m) / peak speed", [round(dist(p1, p2), 2), round(sp, 2)], "disp >= 0.1 and speed >= 0.1", dist(p1, p2) >= 0.1 and sp >= 0.1)
    await c.release(0.5)
    return r


# ------------------------------------------------------------------------------------------------------------------ registry
GROUPS = {
    "carry": dict(args=["--task", "carry", "--people", "off"],
                  items=[(("1",), s01), (("2",), s02), (("3",), s03), (("4",), s04), (("5",), s05), (("6",), s06), (("7",), s07), (("7b",), s07b),
                         (("8",), s08), (("9",), s09), (("10",), s10), (("11",), s11), (("12",), s12), (("20",), s20)]),
    "pick": dict(args=["--task", "pick", "--people", "off", "--pick-backend", "mock"],
                 items=[(("13",), s13), (("14", "17"), s14_17), (("16",), s16), (("18",), s18), (("19",), s19)]),
    "pick_basket": dict(args=["--task", "pick", "--people", "off", "--pick-backend", "mock", "--pick-props", "basket"], items=[(("15",), s15)]),
}


def all_ids():
    return [i for g in GROUPS.values() for ids, _ in g["items"] for i in ids]


def failed_result(ids, task, exc_text):
    out = []
    for i in ids:
        r = Result(i, f"scenario {i} (aborted)", task)
        r.check("scenario ran to completion", exc_text, "no exception", False)
        out.append(r)
    return out


async def run_one(c, ids, fn, cfg, task):
    """run one scenario function, never raising; returns a list of Result."""
    try:
        res = await fn(c, cfg)
    except Exception:      # noqa: BLE001
        return failed_result(ids, task, traceback.format_exc()[-600:])
    return list(res) if isinstance(res, (list, tuple)) else [res]
