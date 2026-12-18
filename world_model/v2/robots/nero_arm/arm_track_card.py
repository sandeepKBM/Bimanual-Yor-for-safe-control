"""robots/nero_arm/arm_track_card.py -- reader of the MEASURED arm path-tracking deviation card (11-21).  JSON only: no physics import (the planner may read the margin through a backend).

CARD = nero/results/arm_track_2026-11-21/CARD.json, written by `python -m world_model.v2.runs.carry.assumed_sweep grasp_settle ...` (summary -> CARD.json) and installed by the owner.
    {"schema": "arm_track/1", "tag": "MEASURED world_model/v2/nero/results/arm_track_2026-11-21", "arm_dev": {"max_m", "p50", "p95", "n", "statistic": "max over n",
     "by_leg": {"travel": {"max_m", "p50", "p95", "n"}, "final": {...}}, "by_side": {...},
     "per_geom": {"travel": {"<full arm geom name>": {"max_m", "p95_m", "n", "statistic": "max over n"}, ...}, "final": {...}}}, ...}
arm_dev = per executed grasp, the max over the jpath steps of the approach and over the arm collision geoms of the max displacement of the geom's hull points between FK(q actual) and
FK(q planned) (MODEL: mj_kinematics, base pose = the actual one).  The margin is the max over n (n stated in the card), never a bound proof.
A missing / unreadable / malformed card -> margin None + the reason (rows fail closed with reason "missing_card").
"""
from __future__ import annotations

import json
from pathlib import Path

ARM_TRACK_CARD = Path(__file__).resolve().parents[2] / "nero" / "results/arm_track_2026-11-21/CARD.json"
REASON_MISSING = "missing_card"
LEGS = ("travel", "final")


def load(path=None):
    """-> (card, why).  card = dict or None; why = "" when read."""
    p = Path(path) if path is not None else ARM_TRACK_CARD
    try:
        c = json.loads(p.read_text())
        ad = c["arm_dev"]
        float(ad["max_m"])
        if not (float(ad["max_m"]) >= 0.0) or int(ad["n"]) < 1:
            raise ValueError("max_m < 0 or n < 1")
        for leg, e in (ad.get("by_leg") or {}).items():
            float(e["max_m"])
        for leg, g in (ad.get("per_geom") or {}).items():
            for name, e in g.items():
                if not float(e["max_m"]) >= 0.0:
                    raise ValueError(f"per_geom {leg}/{name} max_m < 0")
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f"{REASON_MISSING}: arm path-tracking card {p} not readable / malformed ({e.__class__.__name__}: {e}); the deviation is MEASURED (USER 11-21) and not installed yet"
    return c, ""


def margins(card):
    """-> dict(travel=m, final=m, all=m): the per-leg margin [m] (a leg the card lacks falls back to the overall max over n)."""
    ad = card["arm_dev"]
    allm = float(ad["max_m"])
    bl = ad.get("by_leg") or {}
    out = {leg: float(bl[leg]["max_m"]) if leg in bl else allm for leg in LEGS}
    out["all"] = allm
    return out


ARM_PREFIXES = ("left_arm", "right_arm")


def pair_margin(card, leg):
    """-> (fn, mx): fn(geom_name) = the MEASURED deviation [m] of that ARM geom on `leg` (card arm_dev.per_geom[leg][name].max_m; a geom the card lacks, or a leg without per_geom, uses the card's overall max for the
    leg; a non-arm geom 0.0); mx = the largest value fn can return.  The pair (arm geom g, world geom) must clear by CLEARANCE_MIN + fn(g)."""
    ad = card["arm_dev"]
    allm = margins(card)[leg]
    pg = (ad.get("per_geom") or {}).get(leg) or {}
    tab = {k: float(v["max_m"]) for k, v in pg.items()}
    fn = lambda name: (tab.get(name, allm) if str(name).startswith(ARM_PREFIXES) else 0.0)
    return fn, max([allm] + list(tab.values()))


def const_pair_margin(m):
    """a scalar margin as a pair function (tests; explicit margins)."""
    return (lambda name: float(m) if str(name).startswith(ARM_PREFIXES) else 0.0), float(m)


def travel_pair_margin(path=None):
    """planner side (the backend attribute ARM_TRACK_PAIR_MARGIN): the travel-leg pair function, None when the card is absent."""
    c, _ = load(path)
    return None if c is None else pair_margin(c, "travel")[0]


def final_pair_margin(path=None):
    """planner side (the backend attribute ARM_TRACK_FINAL_PAIR_MARGIN): the FINAL-leg pair function pair_margin(card, "final")[0], None when the card is absent."""
    c, _ = load(path)
    return None if c is None else pair_margin(c, "final")[0]


# ---- the arm HOLD card (2026-12-15): the arm tracker's deviation where the planned arms are STILL (G0 unloaded); the file path is core/results.ARM_HOLD_CARD (the caller passes it) ------------------------------------
def hold_margin(part, path):
    """-> (e_hold_m, why): the MEASURED arm hold deviation of `part` (G0): the card's max over n runs of the max over the sampled instants (every 0.25 s) of the arm collision geoms' hull-point displacement between
    FK(q actual) and FK(q commanded) while the commanded arms do not move (runs/arm_hold_card.py builds the card from runs/hpp_wb_smoke --hold-dev 1).  (None, reason) when the card or the part is missing: the caller
    keeps the travel deviation (fail closed = the larger number)."""
    p = Path(path)
    try:
        c = json.loads(p.read_text())
        e = c["by_part"][part]
        v = float(e["max_m"])
        if not (v >= 0.0) or int(e["n_runs"]) < 1:
            raise ValueError("max_m < 0 or n_runs < 1")
        return v, ""
    except (OSError, ValueError, KeyError, TypeError) as ex:
        return None, f"{REASON_MISSING}: arm hold card {p}: {ex.__class__.__name__}: {ex}"


# ---- the arm SPEED-SCALE card (2026-12-15): per HPP part the largest arm speed scale k (x the TOPP-RA arm joint velocity and acceleration limits) whose MEASURED deviation stays within the margin HPP used ---------------
def speed_scale(part, path):
    """-> (k, why): the card's proposed arm speed scale of `part` (card by_part[part]["scale"], 0 < k <= 1; MEASURED max over n worlds at that scale <= the card's margin_m).  (None, reason) when the card, the part or its
    scale is missing / malformed (the caller keeps k = 1 and must treat the part as unlimited-and-unmeasured, i.e. fail closed where it relies on the margin).  A part for which NO scale passed carries scale null in the card -> (None, reason)."""
    p = Path(path)
    try:
        c = json.loads(p.read_text())
        e = c["by_part"][part]
        k = e["scale"]
        if k is None:
            return None, f"{REASON_MISSING}: arm speed card {p}: no scale passes for {part} ({e.get('why', '')})"
        k = float(k)
        if not (0.0 < k <= 1.0) or int(e["n"]) < 1 or not (float(e["max_dev_m_at_scale"]) <= float(c["margin_m"]) + 1e-12):
            raise ValueError("scale outside (0, 1], n < 1, or the measured max exceeds the card's margin")
        return k, ""
    except (OSError, ValueError, KeyError, TypeError) as ex:
        return None, f"{REASON_MISSING}: arm speed card {p}: {ex.__class__.__name__}: {ex}"


def crate_travel(path, part=None):
    """-> (crate_travel_m, why): the MEASURED crate-corner deviation from the planned crate pose on the carry parts P1 / P2 / P3 (card key crate_travel_m = max over n worlds of the per-world max over every control step;
    runs/arm_track_parts --crate 1).  With `part` (P1 / P2 / P3): that part's max over n worlds.  (None, reason) when the card, the key or the part is missing / malformed: the caller must not assume the crate is covered."""
    p = Path(path)
    try:
        c = json.loads(p.read_text())
        if part is None:
            v = float(c["crate_travel_m"])
            n = int(c["crate"]["n"])
        else:
            e = c["crate"]["by_part"][part]
            v, n = float(e["max"]), int(e["n"])
        if not (v >= 0.0) or n < 1:
            raise ValueError("value < 0 or n < 1")
        return v, ""
    except (OSError, ValueError, KeyError, TypeError) as ex:
        return None, f"{REASON_MISSING}: arm card {p} crate_travel{'' if part is None else ' ' + part}: {ex.__class__.__name__}: {ex}"
