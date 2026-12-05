"""checks/base_bound.py -- the base acceleration bound a_max = min over the constraint rows (Part C, USER 2026-12-03 "Build base MPC").

Pure (numbers in, numbers out; no physics import).  The caller passes one inverse per row and per world vertex: a callable
f(w, alpha) -> {"line": a_lin_max, "alpha": alpha_max at that w, "w": w_max at that alpha} (checks/base_motion a_torque / a_claw_dynamic /
a_open_content_base, checks/base_tip a_tip_box; each is exact under its row's MODEL at the row's own vertex set, shrunk by BACKOFF so the row passes).

  line:  a_lin = min(cap.a, min over inverses of f(0, 0)["line"])
  turn:  the rows' alpha bound falls as w grows, and alpha(w), w is jointly admissible (each inverse is read at the fixed w).  w is chosen on a grid of
         N_W points in (0, w_hi], w_hi = min(cap.w, min over inverses of f(0, 0)["w"]), to minimise the time of a reference turn of `turn_rad`
         (trapezoid: T = turn/w + w/alpha when turn >= w^2/alpha, else 2 sqrt(turn/alpha)); alpha = min(cap.alpha, min over inverses of f(w, 0)["alpha"]).
  v:     no row depends on the speed: v = cap.v.
Any -inf (a row refuses at zero acceleration) or a non-positive line / turn bound: ok False (refuse).  NaN anywhere: ok False.
Guarantee: "proof" under each row's MODEL at its vertex set for the box returned (the inverses are closed-form); the achieved acceleration of the
base under a command is NOT covered here (the achieved-vs-commanded card is).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

N_W = 64          # MODEL: grid of the turn-rate choice (a finer grid only changes which admissible pair is taken, never admissibility)


@dataclass(frozen=True)
class Caps:
    """speed / acceleration caps of the base (the YOR caps, swerve.YOR_MAX_VEL / YOR_MAX_ACCEL: MEASURED from the YOR source; using them as caps ASSUMED)."""
    v: float
    a: float
    w: float
    alpha: float
    src: str = ""


@dataclass
class BaseBound:
    ok: bool
    a_lin: float
    alpha: float
    w: float
    v: float
    binding: dict = field(default_factory=dict)
    why: str = ""
    guarantee: str = "proof (rows at this COMMAND box, each under its MODEL, line and turn segments separately); not an admission: the rows need the ACHIEVED acceleration (the card)"
    assumptions: dict = field(default_factory=dict)
    rows: dict = field(default_factory=dict)       # the UNCAPPED row bounds: line, w_hi (alpha = 0), alpha at the chosen w.  The rows limit the ACHIEVED
                                                   # acceleration (the card's peaks are compared with these); the caps limit only the command.


def _bad(x):
    return x != x or x == -math.inf


def _turn_time(turn, w, alpha):
    if w <= 0.0 or alpha <= 0.0:
        return math.inf
    return turn / w + w / alpha if turn >= w * w / alpha else 2.0 * math.sqrt(turn / alpha)


def bound(inverses: dict, cap: Caps, turn_rad: float = math.pi) -> BaseBound:
    """inverses: {label: f(w, alpha) -> dict(line, alpha, w)} (label = row name and world vertex).  Returns the admissible command box."""
    asm = dict(caps=dict(v=cap.v, a=cap.a, w=cap.w, alpha=cap.alpha, src=cap.src), n_w=N_W, turn_rad=turn_rad,
               turn_choice="w on a grid of N_W points in (0, w_hi], alpha = the rows' alpha at that w; minimise the reference turn time (ASSUMED rule)",
               model="each inverse is exact under its row's MODEL at that row's vertex set (base_motion / base_tip)")
    if not inverses:
        return BaseBound(False, 0.0, 0.0, 0.0, 0.0, why="no row inverses given (a missing row is no bound)", guarantee="missing", assumptions=asm)
    z = {k: f(0.0, 0.0, 0.0) for k, f in inverses.items()}
    for k, b in z.items():
        for comp in ("line", "alpha", "w"):
            if _bad(float(b[comp])):
                return BaseBound(False, 0.0, 0.0, 0.0, 0.0, binding={comp: k}, why=f"{k}: {comp} bound {b[comp]} (refused at zero acceleration or NaN)", assumptions=asm)
    r_lin = min(float(b["line"]) for b in z.values())
    r_w = min(float(b["w"]) for b in z.values())
    a_lin, b_lin = cap.a, "cap"
    for k, b in z.items():
        if float(b["line"]) < a_lin:
            a_lin, b_lin = float(b["line"]), k
    w_hi, b_w = cap.w, "cap"
    for k, b in z.items():
        if float(b["w"]) < w_hi:
            w_hi, b_w = float(b["w"]), k
    best = (math.inf, 0.0, 0.0, None)
    if w_hi > 0.0:
        for i in range(1, N_W + 1):
            w = w_hi * i / N_W
            al, b_al = cap.alpha, "cap"
            for k, f in inverses.items():
                x = float(f(w, 0.0, 0.0)["alpha"])
                if x != x:
                    return BaseBound(False, 0.0, 0.0, 0.0, 0.0, binding=dict(alpha=k), why=f"{k}: alpha bound NaN at w={w}", assumptions=asm)
                if x < al:
                    al, b_al = x, k
            T = _turn_time(turn_rad, w, al)
            if T < best[0]:
                best = (T, w, al, b_al)
    T, w, al, b_al = best
    # JOINT (USER 2026-12-03; review 12-03 joint U1): the MPC commands |a_xy|, |alpha| and |w| at once.  Shrink the three by one common factor s (ASSUMED
    # rule: uniform scale) until every inverse admits them together: line(w, alpha) >= a_lin and alpha(w, a_lin) >= alpha and w(alpha, a_lin) >= w.
    def joint_ok(sc):
        for f in inverses.values():
            e = f(sc * w, sc * al, sc * a_lin)
            if not (float(e["line"]) >= sc * a_lin and float(e["alpha"]) >= sc * al and float(e["w"]) >= sc * w):
                return False
        return True
    scale = 1.0
    if a_lin > 0.0 and w > 0.0 and al > 0.0 and not joint_ok(1.0):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if joint_ok(mid) else (lo, mid)
        scale = lo
        a_lin, w, al = scale * a_lin, scale * w, scale * al
        T = _turn_time(turn_rad, w, al)
    asm["joint_scale"] = dict(value=scale, rule="the separate-kind box times one common factor, the largest that every row admits jointly (ASSUMED rule)")
    ok = a_lin > 0.0 and w > 0.0 and al > 0.0 and math.isfinite(T)
    why = "" if ok else f"no admissible box: a_lin {a_lin:.4g} ({b_lin}), w_hi {w_hi:.4g} ({b_w}), alpha {al:.4g} ({b_al})"
    r_al = min(float(f(w, 0.0, 0.0)["alpha"]) for f in inverses.values()) if w > 0.0 else -math.inf
    return BaseBound(bool(ok), float(a_lin), float(al), float(w), float(cap.v), binding=dict(line=b_lin, w=b_w, alpha=b_al), why=why,
                     assumptions=dict(asm, turn_time_s=T), rows=dict(line=r_lin, w_hi=r_w, alpha_at_w=r_al))
