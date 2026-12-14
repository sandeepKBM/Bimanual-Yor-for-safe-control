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
BASE_END_ERROR_STAND_CARD = "/common/users/ss5772/bimanual_data/results/base_end_error_stand_2026-12-14/CARD_end_error.json"

# the restructure golden store runs/goldens.py checks against by default (OSMesa; README.txt there names the commit, and per smoke the cause and ruling of each change).
GOLDEN_STORE = "/common/users/ss5772/bimanual_data/results/restructure_goldens_2026-12-05_optc"

# MEASURED in sim (runs/geom_noise_study.py, code 260b9ff, worlds 0..49, clean seed 0 + zed2i_lab seeds 0-3, README.md there): the error tables of the tray / pot / box scenes,
# keys "<kind>:<target>" (crate, pan_table, counter, and shelf / counter2 / table2_top where the scene has them).
GEOM_NOISE_SCENES = "/common/users/ss5772/bimanual_data/results/geom_noise_scenes_2026-12-07"
# the same study for the furniture scene (box_stand), keys "stand:<target>" (crate, counter, counter2).
GEOM_NOISE_STAND = "/common/users/ss5772/bimanual_data/results/geom_noise_stand_2026-12-14"

# the stored HPP solution of the nominal box_stand world, seed 0, all six parts (problem.json + solution.json, read-only): tests/fast/test_hpp_registered.py, tests/sim/test_hpp_recovery_sim.py
HPP_SOLUTION_STAND = "/common/users/ss5772/bimanual_data/results/hpp_box_stand_2026-12-14/nominal_s0"
PROBE_CALIB_CLAW_GUARD = "/common/users/ss5772/bimanual_data/results/probe_calib_claw_guard_2026-12-03/CALIB.json"   # MEASURED n=20/task, every probe task (USER 2026-12-03); README next to it

# MEASURED in sim (runs/house/pick/track_card.py, FoundationPose after a pick scan, GPU, README.md next to it): the tracker's error vs sim truth over n frames; perception/house/foundation/obj_tracker.py
# carries its p95 as TRACK_ERR_XY_M / TRACK_ERR_Z_M and tests/fast/test_obj_tracker.py checks the constants against it when the file exists.
OBJTRACK_CARD = "/common/users/ss5772/bimanual_data/results/objtrack_card_2026-12-10/CARD.json"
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
