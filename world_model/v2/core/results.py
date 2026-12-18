"""core/results.py -- the registry of dated result paths that code reads (the dated-path guard tests/fast/dated_paths.py exempts this file).  Paths are absolute."""
import math

import numpy as np

# MEASURED in sim (runs/base_accel_card.py, base MPC, PREREG.md there): per command x of core/base_box.CARD_GRID, the joint achieved base acceleration peaks per segment
# kind and the usable flag.  backends/base_tip_model.accels(cmd, "measured") reads it.
BASE_ACCEL_CARD = "/common/users/ss5772/bimanual_data/results/base_accel_card_2026-12-03d/CARD.json"     # MEASURED: round tyres + MPC (PREREG there); 0.1-0.5 usable, 0.7 and 1 not
# MEASURED in sim (runs/end_error_card.py, base MPC, code ac7106d, PREREG.md and MANIFEST.sha256 there; USER 2026-12-04 "Do a"): the unloaded base card per arms pose and
# the route end-error card, keys <arms>/<cmd:g> and loaded:<task>/<cmd:g>.  The stop overshoot is not measured yet: None = no card (the rows that read it give
# MISSING, never a substitute).  The per-level cards under nero/results/ measured the removed PathFollower and are not read.
BASE_UNLOADED_CARD = "/common/users/ss5772/bimanual_data/results/base_end_error_2026-12-03/CARD_unloaded.json"
BASE_STOP_CARD = None
BASE_END_ERROR_CARD = "/common/users/ss5772/bimanual_data/results/base_end_error_2026-12-03/CARD_end_error.json"
# the loaded keys of the furniture task (loaded:box_stand/<cmd:g>), same protocol, PREREG.md there; read through backends/base_route.END_CARDS_EXTRA.
# Measured with the segment limit and settle wait of robots/yor_base/swerve.py today (code 2945e08d: SEG_TIMEOUT_S 6 s, SETTLE_MAX_S 4 s).
BASE_END_ERROR_STAND_CARD = "/common/users/ss5772/bimanual_data/results/base_end_error_stand_t6s4_2026-12-14/CARD_end_error.json"
# the loaded keys of box_shelf (loaded:box_shelf/<cmd:g>): its own card, same protocol and swerve limits as the stand card (SEG_TIMEOUT_S 6 s, SETTLE_MAX_S 4 s), PREREG.md there.  The card exists (v2, 2026-12-15).
# A missing or unreadable file = no keys for this card = missing_card (fail closed); box_shelf never reads the stand card (its keys are "loaded:box_stand/..").
BASE_END_ERROR_SHELF_CARD = "/common/users/ss5772/bimanual_data/results/base_end_error_shelf_t6s4_v2_2026-12-15/CARD_end_error.json"

# low-speed loaded levels (core/base_box.TUBE_LOW_GRID) of the tube's e(v), per task: HELD 2026-12-15 (the user may replace per-level cards by a data-driven drift model); the files do not exist, a missing file = no keys =
# those levels are not available (fail closed), tube_clearance.card_levels skips them.  Folder names reserved by the coordinator: base_end_error_lowspeed_<task>_2026-12-15.
# the arm HOLD card (G0: the arm tracker's deviation while the planned arms are still): built by runs/arm_hold_card.py from runs/hpp_wb_smoke --hold-dev 1; read by tube_clearance.arm_hold
ARM_HOLD_CARD = "/common/users/ss5772/bimanual_data/results/arm_hold_2026-12-15/CARD.json"
# the arm SPEED-SCALE card (2026-12-15, "Measure + limit"): per HPP part the largest arm speed scale (x the TOPP-RA joint velocity and acceleration limits) whose MEASURED arm deviation (max over n worlds, every control step) stays
# within the margin HPP used; built by runs/arm_track_parts_card.py from runs/arm_track_parts outputs.  Read by robots/nero_arm/arm_track_card.speed_scale; NOT used by the planner yet (the owner of planners/hpp_plan wires it).
ARM_SPEED_CARD = "/common/users/ss5772/bimanual_data/results/arm_track_parts_2026-12-15/CARD.json"


def base_end_error_lowspeed_card(task):
    return f"/common/users/ss5772/bimanual_data/results/base_end_error_lowspeed_{task}_2026-12-15/CARD_end_error.json"


# the fitted base-drift regression (backends/base_drift_model; data: data/base_drift_data.py, folder base_drift_data_2026-12-15): the file exists only once it is fitted.  When it exists,
# backends/tube_clearance.error_model returns its e(v) for the carry parts, else the card envelope.  Written by `python -m world_model.v2.data.base_drift_data fit`.
BASE_DRIFT_DIR = "/common/users/ss5772/bimanual_data/results/base_drift_data_2026-12-15"
# the HPP solutions the TRACK drives of data/base_drift_data.py use (box_stand drawn worlds 0..4, complete G0-G2 / P1-P3, not re-planned): <dir>/box_stand_w0<k>_clean/solution.json
BASE_DRIFT_PLANS = "/common/users/ss5772/bimanual_data/results/box_stand_pipeline_v2_2026-12-14/drawn/hpp"


def base_drift_model_file():
    return f"{BASE_DRIFT_DIR}/MODEL.json"


# the tube-ON carry-like drift data (data/base_drift_tubeon.py): HPP plans of box_stand worlds run through hpp_wb_smoke with the tube rows on.  PLAN_ROOTS = (hpp folder, nominal scene?): each holds box_stand_w<kk>_clean/solution.json
BASE_DRIFT_TUBEON_DIR = "/common/users/ss5772/bimanual_data/results/base_drift_data_tubeon_2026-12-15"
BASE_DRIFT_TUBEON_PLAN_ROOTS = (       # plan set "grown" (erratum 2, kept as it was): the 12-15 solutions after the G0 fix (wp-stela-1215 @ 9f7e094e), nominal scene + drawn worlds 0-9; each folder has plan_meta.json
    (BASE_DRIFT_TUBEON_DIR + "/plans_grown/nom0", True),
) + tuple((BASE_DRIFT_TUBEON_DIR + f"/plans_grown/dr{k}", False) for k in range(10))
BASE_DRIFT_TUBEON_PLAN_ROOTS_S6 = (    # plan set "grown_s6" (erratum 3): round 9 plans after the sideways grow (wp-stela-1215 @ 39dbf643), the 8 of 11 worlds HPP solved (drawn 4, 5, 6: no_junction in G1); copied from box_stand_work/tmp/g0fix/s6/hpp_*
    (BASE_DRIFT_TUBEON_DIR + "/plans_grown_s6/nom", True),
) + tuple((BASE_DRIFT_TUBEON_DIR + f"/plans_grown_s6/dr{k}", False) for k in (0, 1, 2, 3, 7, 8, 9))
BASE_DRIFT_TUBEON_PLAN_SETS = {"grown": BASE_DRIFT_TUBEON_PLAN_ROOTS, "grown_s6": BASE_DRIFT_TUBEON_PLAN_ROOTS_S6}


# the Koopman predictor of the base (runs/koopman_eval.py output folder; model.npz), fitted on the tube-off drives of BASE_DRIFT_DIR
BASE_KOOPMAN_MODEL = "/common/users/ss5772/bimanual_data/results/base_koopman_2026-12-15/model.npz"


def base_kino_caps_file():
    """the kinodynamic caps by mass (backends/base_kino_caps; written by `data/base_drift_data caps`): the planner limits a, w, alpha of the base box by them when the file exists."""
    return f"{BASE_DRIFT_DIR}/KINO_CAPS.json"



# the restructure golden store runs/goldens.py checks against by default (OSMesa; README.txt there names the commit, and per smoke the cause and ruling of each change).
GOLDEN_STORE = "/common/users/ss5772/bimanual_data/results/restructure_goldens_2026-12-05_optc"

# MEASURED in sim (runs/geom_noise_study.py, code 260b9ff, worlds 0..49, clean seed 0 + zed2i_lab seeds 0-3, README.md there): the error tables of the tray / pot / box scenes,
# keys "<kind>:<target>" (crate, pan_table, counter, and shelf / counter2 / table2_top where the scene has them).
GEOM_NOISE_SCENES = "/common/users/ss5772/bimanual_data/results/geom_noise_scenes_2026-12-07"
# the same study for the furniture scene (box_stand), keys "stand:<target>" (crate, counter, counter2).
GEOM_NOISE_STAND = "/common/users/ss5772/bimanual_data/results/geom_noise_stand_2026-12-14"
# the same study for the shelf scene (box_shelf; the entity is board 2 of the shelf, C12 of backends/geom_probe_run.py), keys "shelf:<target>" (crate, counter, counter2).
GEOM_NOISE_SHELF = "/common/users/ss5772/bimanual_data/results/geom_noise_shelf_top3_2026-12-15"

# the stored HPP solution of the nominal box_stand world, seed 0, all six parts (problem.json + solution.json, read-only): tests/fast/test_hpp_registered.py, tests/sim/test_hpp_recovery_sim.py
HPP_SOLUTION_STAND = "/common/users/ss5772/bimanual_data/results/hpp_box_stand_2026-12-14/nominal_s0"
# the HPP solution of the official box_stand pipeline run's nominal world 2 (read-only): tests/sim/test_weigh_com_sim.py (the A2 prior-identity golden was produced on it).
OFFICIAL_STAND_NOMINAL_W02_HPP = "/common/users/ss5772/bimanual_data/results/box_stand_pipeline_v2_2026-12-14/nominal/hpp/box_stand_w02_clean"
PROBE_CALIB_CLAW_GUARD = "/common/users/ss5772/bimanual_data/results/probe_calib_claw_guard_2026-12-14/CALIB.json"   # MEASURED n=20/task: box_stand, pot (code 0bd5450e); PREREG.md and README.md next to it
# further claw_guard calibration files, each measured in its own folder (the 2026-12-14 folder is not modified).  A file serves exactly the tasks named in its own
# top-level `per_task` (backends/carry/probe.claw_calib_file); a task listed in none of them reads PROBE_CALIB_CLAW_GUARD.  A missing file serves no task, so its tasks then find no
# entry in PROBE_CALIB_CLAW_GUARD and are refused (fail closed).  probe_calib_claw_guard_shelf_2026-12-15: the shelf task, MEASURED n=20 (PREREG.md and README.md there).
PROBE_CALIB_CLAW_GUARD_EXTRA = ("/common/users/ss5772/bimanual_data/results/probe_calib_claw_guard_shelf_2026-12-15/CALIB.json",)
# the n=20 calibration of the A2 contents-COM residuals (CALIB "COM": EPS_COM_*, EPS_LEVER_N, EPS_COM_Z_*) on the frozen commit 79c229d7 (read-only; runs/weigh_com_ab.py reads it through PL_CLAW_CALIB; may not exist yet)
PROBE_CALIB_CLAW_GUARD_COM2 = "/common/users/ss5772/bimanual_data/results/probe_calib_claw_guard_com2_2026-12-15/CALIB.json"
# the official box_stand pipeline run 2 (read-only): the six saved HPP plans runs/weigh_com_ab.py reuses (nominal/hpp/box_stand_w02_clean, drawn/hpp/box_stand_w0N_clean)
OFFICIAL_STAND_PIPELINE = "/common/users/ss5772/bimanual_data/results/box_stand_pipeline_v2_2026-12-14"
# the base end-error card that run used (the problem's move margin; the registry's BASE_END_ERROR_STAND_CARD is newer and changes the HPP problem key: the saved plan would be re-solved)
BASE_END_ERROR_STAND_CARD_RUN2 = "/common/users/ss5772/bimanual_data/results/base_end_error_stand_2026-12-14/CARD_end_error.json"
# the output folder of the weigh_com A/B (runs/weigh_com_ab.py)
WEIGH_COM_AB_OUT = "/common/users/ss5772/bimanual_data/results/weigh_com_ab_2026-12-15"

# MEASURED in sim (runs/house/pick/cross_track_card.py, HPP-planned whole-body transits executed by the PickSkill with the path-clock holds OFF): the cross-track error of the executed motion against the planned
# path.  backends/hpp_pick_problem validates the transit at CLEARANCE_MIN + its cross_m max; executor/house/pick/skill takes its backstop pause thresholds from it.
HPP_CROSS_TRACK_CARD = "/common/users/ss5772/bimanual_data/results/hpp_cross_track_card_2026-12-10/CARD.json"
# MEASURED in sim (runs/house/pick/nero_track_card.py, README there): per joint max |q - q_ref| of the NERO pick skill; sets the same-arm link margin of the pick planner
# (backends/pick_clearance.py, USER 2026-12-09 option a).  A missing file = the 5 mm rule for same-arm pairs (fail closed, recorded).
NERO_TRACK_CARD = "/common/users/ss5772/bimanual_data/results/nero_track_card_2026-12-09/CARD.json"
VLM_SIZE = "/common/users/ss5772/bimanual_data/results/vlm_size_2026-12-10"


# ----------------------------------------------------------------------------------------------------------------------- result folders
def _git_head():
    import subprocess
    from pathlib import Path
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True, text=True, timeout=20, check=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unknown ({e!r})"[:80]


def manifest_lines(out):
    """-> ['<sha256>  <relative path>', ...] for every file under out except MANIFEST.sha256 itself, sorted by path."""
    import hashlib
    from pathlib import Path
    out = Path(out)
    lines = []
    for p in sorted(x for x in out.rglob("*") if x.is_file() and not x.is_symlink() and not (x.parent == out and x.name == "MANIFEST.sha256")):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        lines.append(f"{h.hexdigest()}  {p.relative_to(out).as_posix()}")
    return sorted(lines, key=lambda s: s.split("  ", 1)[1])


def verify_manifest(out):
    """sha256sum -c semantics: -> list of relative paths that are missing or differ (empty = OK).  Files not listed are not checked."""
    import hashlib
    from pathlib import Path
    out = Path(out)
    bad = []
    for ln in (out / "MANIFEST.sha256").read_text().splitlines():
        if not ln.strip():
            continue
        digest, rel = ln.split("  ", 1)
        p = out / rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    return bad


def finish_run_dir(out, *, cause, rulings=(), commit=None):
    """write out/README.md (what ran, code commit, cause, rulings, CONFIG summary) and out/MANIFEST.sha256 (sha256 of every other file, sorted).
    Call it LAST: a file written afterwards is not in the manifest.  Existing files are not rewritten (README.md / MANIFEST.sha256 are replaced)."""
    import json
    from pathlib import Path
    out = Path(out)
    commit = commit or _git_head()
    cfg = {}
    if (out / "CONFIG.json").exists():
        try:
            cfg = json.loads((out / "CONFIG.json").read_text())
        except Exception:  # noqa: BLE001
            cfg = {}
    keys = ("task", "spec", "model", "reasoning", "noise", "worlds", "review_base_clearance_m", "argv")
    L = [f"# {out.name}", "",
         f"what ran: task `{cfg.get('task', '?')}`, " + (f"argv `{' '.join(map(str, cfg['argv']))}`" if cfg.get("argv") else "argv unknown"),
         f"code commit (git rev-parse HEAD): `{commit}`", f"cause: {cause or '(none given)'}", "rulings:"]
    L += [f"- {r}" for r in rulings] or ["- (none given)"]
    L += ["", "CONFIG summary (CONFIG.json):"] + [f"- {k}: {json.dumps(cfg[k], default=str)}" for k in keys if k in cfg]
    L += ["", "MANIFEST.sha256 lists sha256 of every other file in this folder (`sha256sum -c MANIFEST.sha256`)."]
    (out / "README.md").write_text("\n".join(L) + "\n")
    (out / "MANIFEST.sha256").write_text("\n".join(manifest_lines(out)) + "\n")


def clean(x):
    """JSON-friendly: inf -> None, tuples -> lists, numpy scalars -> float."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if math.isinf(x) or math.isnan(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x
SAME_ARM_DIST_CACHE = "/common/users/ss5772/bimanual_data/cache/same_arm_dist"       # MODEL tables: hull distance of a same-arm link pair over the joints between its bodies (backends/pick_clearance.py); rebuilt on a miss
