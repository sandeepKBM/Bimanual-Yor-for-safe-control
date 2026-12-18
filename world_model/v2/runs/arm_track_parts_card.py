"""runs/arm_track_parts_card.py -- build the arm speed-scale card (core/results.ARM_SPEED_CARD) from runs/arm_track_parts outputs.  SIMULATION ONLY.

  python -m world_model.v2.runs.arm_track_parts_card --out <CARD.json> <run.json> [<run.json> ...] [--margin-m 0.01545] [--note "..."] [--crate-runs <crate run.json> ...]

Each run.json = one (world, scale) run of runs/arm_track_parts (parts[<part>]["summary"]["dev_max_m"] = the max over the control steps of the arm deviation).  Per (part, scale): the per-run maxima over the worlds ->
p50 / p95 / max over n (statistic "max over n worlds of the per-run max over every control step"), and where the largest sits (geom, time, distance to the nearest static geom and to the crate).  Per part the PROPOSED scale = the largest
scale whose max over n is <= the margin (default: the arm-track card's travel deviation, robots/nero_arm/arm_track_card.margins); null + why when none passes.  Scales are compared only over the SAME worlds (a scale with fewer worlds than
the scale 1 set is flagged in `worlds_missing`, and cannot be proposed).  Never a bound: sim truth, n worlds, max over n.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

PARTS = ("G0", "G1", "G2", "P1", "P2", "P3")


def stats(v):
    a = np.asarray(v, float)
    return dict(n=int(a.size), p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)), max=float(a.max()))


def build(runs, margin_m, note=""):
    """runs: list of run dicts (arm_track_parts output) -> card dict."""
    by = {}                                                  # (part, scale) -> {world_key: summary}
    worlds = {}
    for r in runs:
        if r.get("refused"):
            continue
        wk = f"{'nom' if r.get('nominal') else 'dr'}{r['world']}"
        sc = float(r["scale"])
        worlds.setdefault(sc, set()).add(wk)
        for part, rec in (r.get("parts") or {}).items():
            if rec.get("summary"):
                by.setdefault((part, sc), {})[wk] = rec["summary"]
    scales = sorted({sc for _, sc in by}, reverse=True)
    all_w = set().union(*worlds.values()) if worlds else set()
    out = {}
    for part in PARTS:
        tab, prop, why = {}, None, ""
        for sc in scales:
            d = by.get((part, sc))
            if not d:
                continue
            mx = {w: s["dev_max_m"] for w, s in d.items()}
            wmax = max(mx, key=mx.get)
            st = stats(list(mx.values()))
            am = d[wmax].get("at_max") or {}
            tab[f"{sc:g}"] = dict(**st, worst_world=wmax, worst_geom=d[wmax]["geom_at_max"], worst_t_s=d[wmax]["t_at_max"], worst_d_static_mm=am.get("d_static_mm"), worst_static_geom=am.get("static_geom"),
                                  worst_d_crate_mm=am.get("d_crate_mm"), worst_ref_vel_max=d[wmax]["ref_vel_max"], worst_qerr_rad=d[wmax]["qerr_max_rad"], tau_ratio_max=max(s["tau_ratio_max"] for s in d.values()),
                                  worlds_missing=sorted(all_w - set(d)), per_world_max_m=mx)
        for sc in scales:                                    # the largest passing scale over a complete world set
            e = tab.get(f"{sc:g}")
            if e and not e["worlds_missing"] and e["max"] <= margin_m:
                prop = sc
                break
        if prop is None:
            why = "no measured scale has max over n <= margin" if tab else "no data"
        out[part] = dict(scale=prop, n=(tab[f"{prop:g}"]["n"] if prop is not None else (max(e["n"] for e in tab.values()) if tab else 0)),
                         max_dev_m_at_scale=(tab[f"{prop:g}"]["max"] if prop is not None else None), why=why, by_scale=tab)
    return dict(schema="arm_speed/1", tag="MEASURED (sim truth, no sensor noise): runs/arm_track_parts, every control step, tube off, plan's own box (cmd 0.1)", margin_m=float(margin_m),
                margin_source="robots/nero_arm/arm_track_card.margins(card)['travel'] (max over n = 53): the arm deviation HPP's tube / margin used", statistic="max over n worlds of the per-run max over every control step",
                scale_definition="arm joint velocity limit and acceleration limit of TOPP-RA both x scale (planners/path_timing.vlim(), QDD_MAX); the planner is not wired to this card", by_part=out,
                what_it_leaves_out="sim truth (no encoder noise); one task (box_stand), n worlds of one box; tube off (G0 / P2 base speed is the plan's own box); one control stack (FL-MPC basic + friction compensation)",
                note=note)


CRATE_PARTS = ("P1", "P2", "P3")


def crate_section(runs, margin_m):
    """-> dict for card["crate"]: per carry part the p50 / p95 / max over the worlds of the per-world max (over every control step) of the crate-corner deviation from the planned crate pose
    (backends/arm_dev_sampler.crate_dev), where the largest sits, and `crate_travel_m` = the max over the worlds and the parts P1 / P2 / P3 (statistic "max over n worlds").  `p2_within_margin` = the pre-registered question
    (PREREG_ADDENDUM_crate.md): max over n worlds in P2 <= margin."""
    by, worlds = {}, set()
    for r in runs:
        if r.get("refused"):
            continue
        wk = f"{'nom' if r.get('nominal') else 'dr'}{r['world']}"
        for part, rec in (r.get("parts") or {}).items():
            if part in CRATE_PARTS and rec.get("crate"):
                by.setdefault(part, {})[wk] = rec["crate"]
                worlds.add(wk)
    out = {}
    for part in CRATE_PARTS:
        d = by.get(part)
        if not d:
            continue
        mx = {w: c["dev_max_m"] for w, c in d.items()}
        wmax = max(mx, key=mx.get)
        c = d[wmax]
        out[part] = dict(**stats(list(mx.values())), pooled_step_p50_of_world_p50=float(np.median([x["dev_p50_m"] for x in d.values()])), worst_world=wmax, worst_t_s=c["t_at_max"], worst_geom=c["geom_at_max"],
                         worst_corner=c["corner_at_max"], worst_side=c["side_at_max"], worst_trans_mm=1e3 * c["trans_at_max_m"], worst_rot_axis_deg=c["rot_axis_deg_at_max"], worst_rot_perp_deg=c["rot_perp_deg_at_max"],
                         worst_arm_dev_mm_same_step=1e3 * c["arm_dev_at_max_m"], dev_at_part_start_max_m=max(x["dev_at_t0_m"] for x in d.values()), per_world_max_m=mx)
    tr = max((e["max"] for e in out.values()), default=None)
    n = max((e["n"] for e in out.values()), default=0)
    return dict(by_part=out, crate_travel_m=tr, n=n, statistic="max over n worlds of the per-world max over every control step and over the crate geoms' hull points (box: 8 corners), parts P1 / P2 / P3",
                margin_m=float(margin_m), p2_within_margin=(None if "P2" not in out else bool(out["P2"]["max"] <= margin_m)), worlds=sorted(worlds),
                definition="distance of each crate hull point from the planned crate pose = FK(commanded arm, actual base pose) o the weld's relative pose (m.eq_data at weld-on); the larger of the left / right weld's plan; sim truth; "
                           "the grasp offset itself (rel at weld-on) is not in it")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin-m", type=float, default=None)
    ap.add_argument("--note", default="")
    ap.add_argument("--crate-runs", nargs="*", default=[], help="run.json files of runs/arm_track_parts --crate 1: adds card['crate'] and card['crate_travel_m']")
    ap.add_argument("files", nargs="*")
    a = ap.parse_args(argv)
    m = a.margin_m
    if m is None:
        from world_model.v2.robots.nero_arm import arm_track_card as ATC
        card, why = ATC.load()
        if card is None:
            raise SystemExit(why)
        m = float(ATC.margins(card)["travel"])
    runs = [json.loads(pathlib.Path(f).read_text()) for f in a.files]
    p = pathlib.Path(a.out)
    if not runs and p.exists():                                  # only the crate section: keep the arm card as it is
        c = json.loads(p.read_text())
    else:
        c = build(runs, m, a.note)
    if a.crate_runs:
        cr = crate_section([json.loads(pathlib.Path(f).read_text()) for f in a.crate_runs], m)
        c["crate"] = cr
        c["crate_travel_m"] = cr["crate_travel_m"]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(c, indent=1))
    for part, e in c["by_part"].items():
        print(part, "scale", e["scale"], {k: (round(1e3 * v["p50"], 1), round(1e3 * v["p95"], 1), round(1e3 * v["max"], 1), v["n"]) for k, v in e["by_scale"].items()})


if __name__ == "__main__":
    main()
