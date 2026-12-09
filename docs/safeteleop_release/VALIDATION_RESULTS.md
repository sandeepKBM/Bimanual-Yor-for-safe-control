# SafeTeleop validation results (2026-11-24)

Every result below comes from a run whose files are listed with it. All operator input was scripted (a WebSocket client or
headless Chrome). No human operator took part. Small counts (n = 1 or 2) are examples, not rates.

## 1. Hosts and code

| Host | CPU | GPU | Load during the runs | Runs |
|---|---|---|---|---|
| westeros | Intel Xeon Gold 5220 @ 2.20 GHz, 72 threads | RTX 2080 Ti (GPU 6), EGL | 42 to 90 (shared with other projects) | first full validation, 10-minute soak, real-sim pick checks |
| rlab3 (Slurm) | AMD EPYC 7352, 96 threads (all usable by the job) | RTX A4000 16 GB, EGL | about 5 to 10 | jobs 1425647, 1425694, 1425695 |
| rlab1 (Slurm) | AMD EPYC 7413, 96 threads | RTX 4500 Ada, EGL | about 2 to 3 | job 1425707 (scenario 3 under the final rules) |
| westeros, CPU render | as above | none (`MUJOCO_GL=osmesa`, `--fps 10`) | 42 to 90 | reruns of scenarios 3, 4 and 18 |

Software: Python 3.12.13, mujoco 3.9.0, aiohttp 3.13.3, numpy 2.4.3 (`config.json` of each run). Thread caps
`OMP/OPENBLAS/MKL/NUMBA_NUM_THREADS=1` in every run. Server flags for the soaks: `--scene h5 --task carry --shield --people off
--fps 30`. The Slurm runs used a node-local copy of the source; its git revision and any uncommitted diff are stored next to it
(`GIT_REV`, `GIT_DIFF.patch`).

## 2. Unit tests

| Suite | Result | Code |
|---|---|---|
| `pick/tests`, `teleop/web/tests`, `teleop/tests` (folders of `world_model/v2/house/` at that commit; CPU, osmesa) | 167 passed (143 s) | `f7f04ef` |
| Same | 169 passed (138 s) | `eee67d5` |
| Full `world_model` tree, per file (`cdx-agent --suite world_model --jobs 8`) | 36 files pass; `door_test.py` is a script with no tests (pytest exit 5) | `557e76e` (`bimanual_data/test_runs/2026-11-24_safeteleop_release_baseline/`) |

## 3. Scripted scenarios

Pass rules use telemetry only. Every threshold is a harness choice (ASSUMED) and is printed next to its value in
`results.jsonl`. Groups: carry (scenarios 1 to 12, 7b, 20), pick (13, 14, 16 to 19), pick_basket (15).

| Id | Scenario | Run A: westeros GPU, rules of `6e1badf` | Run B: rlab3 GPU, rules of `fbf0825` | Final rules (`f7f04ef`) |
|---|---|---|---|---|
| 1 | safe teleop without intervention | PASS | PASS | as B |
| 2 | safety-filter intervention | PASS | PASS | as B |
| 3 | recovery after intervention | FAIL | FAIL | PASS (rlab1 GPU, job 1425707: overshoot 0.034 m/s) |
| 4 | requested vs permitted visualization | FAIL | PASS | as B |
| 5 | base translation and rotation ghost / viz | PASS | PASS | as B |
| 6 | arm / tray and lift viz | PASS | PASS | as B |
| 7 | release response: smooth decay | PASS | PASS | as B |
| 7b | motion magnitude with graded input (pad) | PASS | PASS | as B |
| 8 | ghost toggle (O) | PASS | PASS | as B |
| 9 | shield toggle (V) | PASS | PASS | as B |
| 10 | emergency stop (Esc) and re-arm (Enter) | PASS | PASS | as B |
| 11 | episode reset (Backspace) | PASS | PASS | as B |
| 12 | camera switching | PASS | PASS | as B |
| 13 | scanning: proposals and boxes | PASS | PASS | as B |
| 14 | feasible selection, holding, episode success | PASS | PASS | as B |
| 15 | infeasible or unavailable selection refused with a reason | PASS | PASS | as B |
| 16 | stale invalidation and rescan | PASS | PASS | as B |
| 17 | successful assisted grasp (phase timings) | PASS | PASS | as B |
| 18 | grasp failure and retry | FAIL | PASS | as B |
| 19 | pick cancellation and interlock | PASS | PASS | as B |
| 20 | end-to-end transport to the episode goal | PASS | PASS | as B |
| | **Total** | **18 / 21** | **20 / 21** | **21 / 21** |

Files: run A `bimanual_data/results/safeteleop_validation_2026-11-24/out/`; run B
`bimanual_data/results/safeteleop_slurm_2026-11-24/rlab3_job1425647/validation/`. Scenarios 1 to 2 and 4 to 20 were not rerun
under the final rules; their rules did not change after `fbf0825`.

### Rule changes and why

The rules for scenarios 3, 4 and 18 changed after run A. The user asked for the threshold revision ("revise the thresholds and
rerun 3 and 4") and chose the scenario 3 outcome ("settled overshoot"). Run A's results are kept as they were.

- **Scenario 4.** Run A required requested >= permitted - 0.02 on every intervening sample. After the operator releases the key,
  both predictions start from the current velocity; the zero command predicts less travel than the shield's limited braking,
  so permitted can exceed requested (run A: by 0.234). The rule now applies only while the operator commands motion into the
  obstacle (|cmd_twist| > 0.05). Run B: 16 such samples, smallest margin +0.009.
- **Scenario 3.** With the command at zero, `interv_now = |(cmd_twist - safe_twist) / V_STICK|` is the shield's own braking
  output (`shield.py`, `filter`). The recorded rows (job 1425694) show the cause of the late rise: the cup-jerk rows
  (|a_k - a_k-1| <= J_MAX dt, J_MAX = 15 m/s^3, one-step QP) let the braking cross zero and ring once.

  | Sim s after release | Shield label | Safe vx (m/s) |
  |---|---|---|
  | 0.02 to 0.32 | cup_jerk, then cup_slip | -0.235 to -0.013 |
  | 0.34 | cup_jerk | +0.003 |
  | 0.40 to 0.42 | cup_jerk | +0.030 (wz +0.027) |
  | 0.50 to 0.54 | cup_jerk | -0.009 |
  | 0.58 and later | none | 0 |

  The same series appeared on westeros and on rlab3. The shield is unchanged (user ruling 2026-11-24, "settled overshoot").
  Final rule: during the 2 s hold, after the base speed first falls below 0.02 m/s, it stays <= 0.05 m/s (ASSUMED). Measured
  0.034 m/s (rlab1 GPU, job 1425707) and 0.031 m/s (CPU render).
- **Scenario 18.** A planning failure goes failed, planning, failed between two telemetry rows, so run A read the retry as
  refused. The check now reads `pick.last_reject`, which the server clears when it accepts a selection. In runs A and B the
  first attempt failed at planning (`UNREACHABLE`, IK residual 308 mm after the base nudge), not at the grasp. A retry after a
  grasp failure is covered by section 6.

Reruns (CPU render, `--fps 10`): `safeteleop_validation_rerun_3_4_2026-11-24` (4 PASS, 3 FAIL), `..._rerun2_3_...` (3 FAIL),
`..._rerun_18_...` (18 PASS), `..._rerun3_3_...` (3 FAIL: my window bug, it included the drive-away), `..._rerun4_3_...` (3 PASS).

## 4. Performance (10-minute scripted soak)

The same scripted session ran on both hosts: drive, turn, lift, tray jog, ghost and camera toggles, e-stop and re-arm, and an
episode reset every 3 minutes. Figures are p50 / p95 over 10-second windows (n about 590).

| Metric | westeros (load 42-72) | rlab3 (load ~10) | Beta handoff (GPU) |
|---|---|---|---|
| Rendered fps | 10.4 / 11.95 | 16.8 / 18.2 | 29.9 |
| Streamed fps | 10.0 / 14.0 | 17.0 / 19.0 | - |
| Telemetry rate (Hz) | 19 / 20 | 19 / 21 | - |
| Real-time factor | 0.21 / 0.23 | 0.34 / 0.35 | 0.77 |
| Render time (ms) | 24.7 / 35.7 | 26.4 / 30.4 | - |
| Sim tick wall time (ms) | 95.2 / 143.1 | 59.5 / 62.1 | 22 |
| Input-to-ack latency (ms) | 84 / 6406 (max 25 677) | 57 / 109 (max 10 458) | - |
| Ping round trip (ms) | 0.5 / 9.2 | 0.5 / 5.7 | - |
| Disconnects / client errors / server tracebacks | 0 / 0 / 0 | 0 / 0 / 0 | - |

Definitions (`world_model/v2/runs/house/teleop/validate/soak.py`): rendered fps = the server's render rate; streamed fps = video frames received per second;
ack latency = from sending a keyboard message to the first telemetry that acknowledges it (includes the up-to-50 ms telemetry
cadence); RSS = resident memory of the server and its child processes.

The long acks come from the episode resets: video stops and acks stall for about 20 s (westeros) and 10 s (rlab3) per reset,
while telemetry continues. Outside the reset windows, the per-window ack p95 is 121 to 220 ms (westeros) and 89 to 104 ms
(rlab3).

The two hosts differ in CPU and GPU as well as load, so the comparison does not isolate load. Even at low load the release runs
at about half the Beta handoff figures. That gap is not explained.

Files: `bimanual_data/results/safeteleop_soak_10min_2026-11-24/` (westeros),
`bimanual_data/results/safeteleop_slurm_2026-11-24/rlab3_job1425647/soak/` (rlab3).

## 5. Memory at episode resets

Release code (`f7f04ef`):

| Run | Resets | Total RSS (server + render process), first to last (MB) | Growth per reset (MB) |
|---|---|---|---|
| westeros soak, reset every 3 min | 2 | 1283 to 1715 | +213, +169 |
| rlab3 soak, reset every 3 min | 2 | 1781 to 2163 | +181, +174 |
| rlab3, reset every 30 s (job 1425695) | 11 | 1595 to 2927 | +268, then +97 to +150 (one step -8) |

The growth was in the server's main process (1080 to 2381 MB in job 1425695). The render process stayed flat. RSS did not grow
between resets.

**Cause.** The memory was not held by live objects. A probe after each rebuild (rlab1, job 1425847, 10 builds) showed malloc
memory in use flat at 362 MB, Python object counts flat and no new numba compilations. The free memory kept inside the glibc heap
grew from 237 to 641 MB. With glibc's dynamic mmap threshold, freeing the old scene's large arrays raises the threshold, so the
new scene's arrays go into the heap and the freed space stays there. `malloc_trim(0)` after each reset returned only 70 to 100 MB
and did not stop the growth. The old sim was also still alive while the new one was built (a reference from the sim loop's
locals).

**Fix (`eee67d5`).** `server.main` pins `M_MMAP_THRESHOLD` at 128 KiB (`pin_mmap_threshold`), which turns the dynamic threshold
off. A reset frees the old sim before it builds the new one. `RenderLink.reload` removes saved model files older than the
previous one (each is 87.6 MB; before, all of them stayed in the temp folder until exit).

rlab1 (RTX 4500 Ada), carry task, reset every 30 s, two servers at a time on one GPU:

| Job, arm | Code | Resets | Main RSS after rebuild 2 and 10 (MB) | Free memory kept in the heap (MB) | Main RSS slope (MB/min) | tick ms p50 | RTF p50 |
|---|---|---|---|---|---|---|---|
| 1425847 A | `f7f04ef` | 9 | 1282, 1690 | 237, 641 | 69.6 | n/a | 0.47 |
| 1425847 B, `malloc_trim(0)` after each rebuild | `f7f04ef` | 9 | 1178, 1483 (after trim) | 261, 588 | 57.6 | n/a | 0.47 |
| 1425891 A, old sim freed first only | `eee67d5` without the mmap pin | 9 | 1174, 1526 | 248, 596 | 54.3 | 42.9 | 0.47 |
| 1425891 B, same + `MALLOC_MMAP_THRESHOLD_=131072` | same | 9 | 1001, 1009 | 70, 78 | 1.6 | 43.2 | 0.47 |
| 1425902 A, probe | `eee67d5` | 9 | 1006, 1019 | 75, 88 | 2.6 | 43.6 | 0.47 |
| 1425902 B, plain server, 10-min soak (settings of job 1425695) | `eee67d5` | 12 | 1006.6 to 1034.1 (first to last sample) | not measured | 1.3 | 42.7 | 0.47 |

Rebuild time is unchanged at about 7.6 s per reset on rlab1, before and after, and so is the input-ack latency (p50 53 ms, p95
5.3 s). Not measured after the fix: westeros, rlab3, the pick task, and runs longer than 12 resets.

Files: `bimanual_data/results/safeteleop_slurm_2026-11-24/rlab3_job1425695_memsoak/` (release code) and
`bimanual_data/results/safeteleop_leak_2026-11-24/` (cause and fix: probe `wrap_server_v3.py`, node scripts, one folder per job).

## 6. Picking checks on the simulator (outside the browser)

| Check | Code | Result | n |
|---|---|---|---|
| Miss after a base nudge, before the stale-scan fix | `0fe88a5` and earlier | missed (2 in the Beta handoff, 2 here) | 4 |
| Same, label fix only (`557e76e`) | `557e76e` | missed, reported `NO_GRASP: fingers closed on nothing (gap 0.1 mm)` (was `SLIP`) | 1 |
| Same, after the stale-scan fix | `e4382e9` and later | held | 2 |
| Retry after a failed grasp, before the retreat fix | `557e76e` | retries collide in transit | 2 |
| Retry after a failed grasp (mug pushed 8 cm during TRANSIT) | `b4318e7` | attempt 1 `NO_GRASP`, status recovering then failed, arm back at READY; rescan and retry held the mug | 1 |

Files: `bimanual_data/results/safeteleop_bisect_D_557e76e_2026-11-24/`, `safeteleop_H5_check_2026-11-24/`,
`safeteleop_retry_realsim_2026-11-24.log`.

## 7. Screenshots and recordings

Headless Chrome on the local page, scripted input; each image carries the caption "scripted input (headless-browser capture,
simulation only)". rlab3, job 1425647.

- Carry: start card, controls panel, active driving with ghost and shield, five cameras, outcome card; `carry.mp4` (989 frames
  at 20 fps).
- Pick: start card, controls panel, active driving, five cameras, scanned boxes, failure help, outcome card; `pick.mp4` (826
  frames at 20 fps).

Seen in them: the picture-in-picture inset covers the mug's box in the ego view; all four boxes show "feasible" while the mug's
plan failed `UNREACHABLE` (IK residual 8 mm left, 215 mm right).

Files: `bimanual_data/results/safeteleop_slurm_2026-11-24/rlab3_job1425647/capture/`.

## 8. Not tested

- A human operator, a gamepad (scenario 7b uses a scripted pad), and any browser other than headless Chrome.
- The infeasible-object refusal path (no infeasible object in the test scenes).
- A fresh install outside the `mujoco_ur5e` environment.
- `--pick-backend live` (a live model service) and `--task coffee`.
- Hardware of any kind.
