# HPP plans in the recovery pipeline: a mid-carry weight change

Simulation only. No hardware, no live service. Worktree `.claude/worktrees/route-1126`; paths below are under `world_model/v2/`.
Tags: MEASURED (file, n), MODEL (formula or function), ASSUMED (chosen, not approved), USER (a ruling, with its date).
Written by an Opus design agent and reviewed against the code by the main Opus session (USER 2026-11-30: "send subagent and then you main
agent opus enrich and critique that model and make it more comprehensive"). Every code name in sections 2-6 was checked to exist in the
route-1126 tree on 11-30. Nothing here is built; the questions in section 7 are open.

## 0. What the user asked (2026-11-30)
- "let us make this run a perfect case perfect weight one and we move it okay but in the middle the weight kinda changes (we simulate
  sensor misreading from the arms) and then let us see what the recovery plans do ??"
- Picked "Real change: contents grow to 4.0 kg"; "let us say six segments between the box pickup to placing in bookshelces".
- "HPP uses the same pipeline right just instead of the VLm and other skills hpp is used ??"
- "note this plan down detailed one use opus to design and keep it all these stuff".
- Earlier: "later we need the VLM to do all this we need a new agentic architecture ig later for later for now we show with HPP".

Goal of this plan: HPP plans enter the same recovery pipeline the closed_chain planner uses (Rule 1 certificates per step, Rule 3
cover at run time, Rule 4, the uncertified cascade, `executor.run_segments`). Then the scenario runs: drawn box_bookcase world 6, its
saved HPP plan, contents 0.5 kg at the start, and at one of six branch points between pickup and placing the TRUE contents mass becomes
4.0 kg.

## 1. Where things stand (2026-11-30)

**Answer to "same pipeline?": partly.**

| Part | HPP today | closed_chain |
|---|---|---|
| Probe after the grasp (claw_guard, MEASURED calibration) | shared | shared |
| Static rows (torque / payload / support), quasi-static | shared rows; HPP samples via `backends/hpp_static.py` (new, uncommitted) | `backends/static_admission.py` |
| Sim episode, controller, U monitors | shared (`CarryEpisode`, swerve base, `wb_track` phase) | shared |
| Executor stepping | `run_phases` only; the segment loop is the runner's own loop in `runs/hpp_wb_smoke.py` | `executor.run_segments` |
| Per-step Rule 1 certificates (stored backup, read_then_retrace) | none | `backends/rule1_contents.py` |
| Run-time Rule 3 / Rule 4 / uncertified cascade | none | `executor._decide` / `_execute` |
| Planner registration (`core/registry.PLANNER_MODULES`) | not registered (H8) | registered |
| VLM proposer | none: the task is fixed in the runner | proposer chooses task-level items |

What a refusal does today in the HPP runner: ease the feedforward off, weld off, a plain 5 cm Cartesian `("retreat", ...)` (because
`CarryEpisode.retreat_phase()` asks closed_chain), hold. No certified recovery exists for any HPP step.

**Plans.** Backward base solve (commit b8ee524): 6 of 10 drawn worlds plan (0, 2, 3, 5, 6, 9); refused 1 (pregrasp reach), 4, 7, 8
(grasp reach: left elbow vs the low table, fingers vs the counter). World-4 bisect (commit 38513dc,
`bimanual_data/results/hpp_w4_bisect_2026-11-30`): the box y offset (-5.0 cm) alone blocks it.

**Sim without probe** (path clock, timed recheck ok): world 6 ends in R, no violation; world 3 in R; world 9 back-wheel liftoff
(USER 11-30: deferred, "kinodynamic planning problem and agentic skill problem").

**Probe + static rows sweep** (`bimanual_data/results/hpp_probe_weights_2026-11-30`, one run per cell: examples, not rates; run on
rlab1 GPU 2 of telecom's hold 1525651, both users approved):
- World 6: 0.5 kg carried, in R, clean. MEASURED (`w6_0.5kg.log`, n = 1): probe "free", Theta = [0.75, 0.839] kg total (true 0.750),
  c_admit_max 2.97 kg contents (MODEL, `hpp_static.c_admit_max`), admission "two arms", a_admit 0.5 m/s^2, feedforward 0.794 kg,
  crate a_plan 0.354 m/s^2 per world axis (MODEL: min(1.0, a_admit / sqrt 2)); part times P1 1.12 s, P2 14.47 s, P3 0.96 s; base error
  p95 5.7 mm in P2. 1.5 and 2.5 kg carried onto the shelf but obj_world flagged during the probe (crate overhangs the counter edge,
  wall within clearance diagonally); 1.5 kg a short wheel liftoff. 3.5 / 4.5 / 5.0 refused (decided_refuse after 12 rungs; lower bound
  passed 3.22 kg total = 2.97 + 0.25 box); the 5.0 rerun ends with obj_world on set-back.
- World 3: 0.5, 1.5 carried in R; 2.5 carried with wheel_liftoff; 3.5 / 4.5 / 5.0 refused cleanly, in R.
- World 9: 0.5, 1.5 carried in R; 2.5-5.0 PROBE MISREAD ("free" at 0.75-0.81 kg total vs true 2.75-5.25), admitted, carried with the
  wrong payload (2.5: wheel_liftoff; 3.5-5.0: obj_tilt, collisions). USER: "those misreadings are good those are the cases where we
  will see our system work properly pin those for later" (ledger Open; per-step records `diag/w9_3.5kg.json`, not analysed).

**Records of 11-30.**
- Results: `bimanual_data/results/hpp_probe_weights_2026-11-30/` (w{3,6,9}_{0.5..5.0}kg.{mp4,json,log}; `fix/` = the world-6 refuse reruns after
  the retreat fix; `diag/w9_3.5kg.json` = the pinned misread with per-rung records); `hpp_w4_bisect_2026-11-30/`; `hpp_backward_2026-11-29/`.
- Downloads: `downloads/bimanual/2026-11-30_world6_probe_weights/` (01-06, README, MANIFEST), `2026-11-30_hpp_box_bookcase_videos/`,
  `2026-11-30_hpp_box_bookcase_videos_one_view/`.
- World-6 refuse reruns (MEASURED, n = 1 each): 3.5 kg ends in R, no violation (clean refusal); 4.5 and 5.0 kg end with obj_world at the
  set-back (wall 4.9 / 4.8 mm from the counter edge).
- Uncommitted (route-1126): `backends/hpp_static.py` (new), `backends/carry/probe.py` (rest_pose override), `backends/static_admission.py`
  (be / end_xy), `runs/hpp_wb_smoke.py` (--probe, --contents-kg, rung records), `tests/fast/test_hpp_static_math.py`, `tests/sim/test_hpp_static.py`,
  the ledger rows. Committed 11-30: 6441013 (video), 3aa0e02, 38513dc (geometry groups, ctx2 fix, rulings).

**Independent review of `hpp_static` (11-30).** Frames correct (G within 0.01 Nm, TCP 0.3 mm vs the sim); R0 right at the grasp;
crate yaw drifts up to 6.4 deg over the parts (MEASURED, u change <= 0.02); the sqrt 2 step is correct. Not covered: COM offset terms
alpha r + omega^2 r (about 0.14 m/s^2 at L1, MODEL estimate), crate I alpha, spline vs tracked FK, DT samples + RATIO_TOL, tracking
error.

**Rows on the world-6 path** (MODEL, `hpp_static`, 19 samples: lift / carry / place 7 each, computed 11-30):

| contents kg | verdict | numbers |
|---|---|---|
| 2.5 | admitted, two arms | a_admit 0.5; still-pose u 0.833-0.845 |
| 2.97 | admitted, two arms slow | a_admit 0.051 |
| 3.0 | refused | still u 0.99-1.004 (11/19 samples <= 1) |
| 3.5 | refused | still u 1.147-1.164 (0/19) |
| 4.0 | refused | u_nom 1.39; still u 1.304-1.323 at ALL 19 samples |

Consequence for the user's 4.0 kg case: holding the crate still at ANY sampled pose exceeds the rated limits (U_ADMIT 1.0 = the limits
themselves, `checks/payload.py`, USER 11-09). Every recovery that keeps the crate in the claws for even one sample is refuted under
MODEL, so no Rule 1 landing and no Rule 4 transfer can be certified on this path. The 4.0 kg runs are expected to reach the
uncertified cascade. This is a refutation at real samples, so the "nothing certifiable" statement is sound under MODEL; it is not a
sampling gap. Section 7 proposes a mass ladder so the certified branches also appear; the user decides.

Not yet computed: WHICH row binds at 4.0 kg (the per-arm rated payload or a joint torque at config.tau_limit()). It decides what the sim can
show. If the payload row binds, the joints stay far below 100 Nm and the sim carries 4.25 kg without a torque flag; the trouble the sim does show
then comes from the wrong feedforward (as in the world-9 misreads: tilt, collisions), not from saturation. Build step 7 prints the binding row
per sample.

Note on what the sim checks: the sim's U set has no rated-payload row. It flags `tau_sat` only at the MJCF 100 Nm (`config.tau_limit()`),
plus tilt, drop, collision, obj_world and base flags (`carry._check`). A 4.25 kg crate may therefore land cleanly in the sim while
the rated payload is exceeded the whole time. Such a run is not a certified recovery. Every run records the rated utilisation it
actually incurred (section 5).

Other open user questions, unchanged by this plan: H6 tracking card numbers; world 1 timing; a 53 MB scratch delete; grasp freedom
(hold); probe for HPP (done); VLM agentic architecture (later).

## 2. Design question 1: Rule 1 for HPP plans (PathModel and Ctx)

**New module `backends/rule1_hpp.py`** (a sibling of `rule1_contents.py`). It sits next to it, not inside it: `rule1_contents.Ctx.__init__`
builds closed_chain inputs, which refuse on worlds the closed_chain planner cannot plan. Backends may not import planners, so the plan
comes in as plain arrays, the same way `hpp_static` takes it. Reused unchanged: `rule1_contents.PathModel`, `Br`, `MotionRef`, `_merge`,
`theta_box`, `claw_read_spec` (task `box` via `TK.fixed_task("box_bookcase")`; the CALIB holds `box`), `checks/rule1.admit_step`, the
`hpp_static.Backend` envelope (R0) and `hpp_static.admit` for the R_K witness.

**Input `HppPathData`** (a plain dict built by the planner side, section 3), per carry part P1 / P2 / P3 on the DT grid:
`t`, `s` (path parameter at each DT sample), `q18` (base x y yaw, lift, left 7, right 7), crate pose (from `full_q`), crate velocity,
`y_d`, `y_dd`, `lim_a`, `T`; also `crate_rest`, `crate_end`, the base yaw at the grasp, `plan_key`, and the timed-recheck verdict.

**Keys and samples.**
- Static keys per segment = `hpp_static.path_samples` (N_PER_PART = 6 per part, shared boundary). The R_K witness and the plan admission
  use these.
- Motion keys: one every 0.05 s of planned time (ASSUMED: sampling density, to be raised; P2 gives about 290 keys, about 330 in all),
  plus every branch key and every stop-end key. Gate: at the shared samples, u from these keys equals `hpp_static.admit`'s u to 1e-9.
- Segment names: lift = P1, carry = P2, place = P3 (`hpp_static.SEGS`).

**Branch points.** `rule1.branch_times(T_part)`: every 0.25 s of planned time plus the part end (BRANCH_DT 0.25 s ASSUMED, `checks/rule1.py`).
On world 6 that gives 6 + 59 + 5 = 70 branch points. Each one is an exact DT sample on the timed part.

**The motion row of a stop on a whole-body path (base moving).**
- The HPP stop is a path-clock stop, not a joint-space Hermite stop. The executor's clock (`executor._clock_step`) runs with r_goal = 0.
  rdot is as negative as keeps every coordinate of y = [base x, y, yaw, 14 arm joints, crate xyz] within its planned limit lim_a.
- The reference stays on the planned curve: y(tau), with tau' = tau + r dt. Its acceleration is rdot·y_d + r^2·y_dd.
- The crate's world-axis acceleration during the stop is therefore at most a_plan per axis (MODEL, by construction; checked to
  RATIO_TOL 1e-3, USER 2026-11-29). In the robot frame that is a box of sqrt 2 · a_plan = a_admit (MODEL, the same step the runner uses).
- So the stop row is the torque row at a = sqrt 2 · a_plan over the keys from the branch key to the stop-end key, then the hold row at
  a = 0 at the stop-end key. No new number: the stop time is not STOP_T_S (0.3 s ASSUMED, closed_chain) but whatever the plan's own
  limits give.
- Stop end. `rule1_hpp` simulates the clock stop offline from tau_b with the same pure function (moved to `controllers/path_clock.py`,
  see build step 1), until r = 0 or tau = T. The key at tau_end is `Br.ahead`.
- When no rdot < 0 fits (the plan already decelerates at a limit), r stays 1 and the stop runs to the part end. Each part is rest to
  rest, so that end is at rest. This is `Br.finish = True` with `ahead` = the part's last key.
- The overshoot never leaves the planned curve and never passes the part end, so the closed_chain "extension past the last sample" case
  (`_extend_stop`) does not exist here.
- `Br.v` = the planned crate speed at tau_b (record only).
- The record carries `stop=dict(tau_b, tau_end, r_trace_max_ratio, finish)`. If the offline stop gives a ratio above 1 + RATIO_TOL, the
  row is refuted.
- Base and yaw accelerations during the stop are also bounded by lim_a (base level limits, ASSUMED in `swerve.LEVELS`). The base
  acceleration rows are not covered (H7), as for the nominal carry.
- The stop adds no uncovered term beyond the nominal ones: the review's COM offset, I alpha, spline vs FK and tracking items apply
  equally.

**Retrace / advance rows.** Torque rows at a = a_r over the keys from tau_end back to the start of the target part (retrace) or forward
to the end of the target part (advance). a_r = A_BACKUP 0.25 m/s^2 (ASSUMED, `carry.A_BACKUP`) for the stored backup, or the bin's a for
a reading program. The retrace is timed with per-axis crate limit a_r / sqrt 2, so the robot-frame box is a_r (MODEL).

**Collision row (the "same curve" row).** A stop, retrace or advance visits only configurations y(s) of the part's timed spline, with s
inside the part's interval.
- That spline passed the server's coal recheck of the timed path (USER 2026-11-29: sampled every 5 ms, margins 5 mm with the base still
  and 5 mm + 38.1 mm with the base moving).
- Row: ok iff the plan's recheck record says ok for every part the recovery walks; guarantee `sampled` (the recheck is sampled);
  MISSING when no recheck record is bound to the plan key. The 11-30 sweep ran `--recheck 0`, so the scenario runs must run the recheck.
- Re-timing changes only s(t). At slower timing the s-samples are denser than at the rechecked timing, and between-sample coverage is
  the recheck's own.
- What it does not cover: tracking error (it differs at other speeds); base tracking error while reversing (wheel modules swing 180 deg);
  load sag and tilt under a heavier true load (crate vs world clearance at 4.25 kg); the set-down pose error before the G2 reversal; the
  claw vs held crate (unchecked in HPP, USER 11-27).

**Landings.**
- `set_down:start`. S = `SUP.support_row` at the crate's rest xy on counter 1 (the start of P1), through the base_route backend's
  `start_support` / `start_geo` as `rule1_contents` does. R_K = `hpp_static.admit` of the whole P1-P3 plan on theta_j (depth 1, proof
  under MODEL at the samples).
- `set_down:goal`. S = the support row at `hpp_static.end_point` on the shelf. R_K = goal (zero remaining moves; placement error not
  covered).
- `hold:*` is refuted: "safe = resting on a support" (USER 11-17).

**Programs per step.** These are ASSUMED and must be raised. The closed_chain rule is "retrace to the start before the base move,
advance to the goal after it" (USER 11-12/13 F1). In HPP the base moves inside P2, so P2 needs a choice:

| step | program 1 (stored_backup) | program 2 | program 3 |
|---|---|---|---|
| lift (P1) | stop, retrace P1, hold 0.3, weld off, G2 reversed, hold 0.6 -> set_down:start | read_then_retrace (same landing) | none |
| carry (P2) | stop, retrace P2 + P1, ... -> set_down:start | read_then_retrace | advance_to_goal: stop, advance P2 + P3, hold 0.3, weld off, hold 0.6 -> set_down:goal |
| place (P3) | stop, advance P3, hold 0.3, weld off, hold 0.6 -> set_down:goal | read_then_advance | none |

- The goal landing has no retreat: HPP has no validated post-release part. landed_safe needs only in_R and the welds off.
- "G2 reversed" is the HPP grasp leg run backwards (a free-arm part HPP validated with the crate at its rest pose).
- The reading program follows `Ctx.read_program`: bins of BIN_WIDTH_KG 0.5 (ASSUMED) over `reading_range(spec, theta_t)`; a_bin =
  min(A_BACKUP, a_max on the bin's keys) or refuse below A_MIN 0.05 (ASSUMED).
- Output: records in exactly the `run_cell` format (step, seg, admitted, program, admission, guarantee, program_spec, programs_spec,
  fallback_spec, plan_key, theta_0, read_spec, executable). `runtime_rules.certs_from_rule1`, `executor._check_certs` and `_attach` then
  take them unchanged.
- Guarantee of an HPP step admission: `sampled` (torque rows proof under MODEL at the samples, collision row sampled, branch grid
  0.25 s). Refusals are `refuted` (a failing sample is a counterexample under MODEL).

## 3. Design question 2: recovery motions on the planner side

**New module `planners/hpp_recovery.py`**, registered as `PLANNER_MODULES["hpp"]` (H8, the registration part only).

- `TimedPart` keeps its spline. `hpp_plan.time_part` stores the knots (s, Y, H) and `s_of_t` (already computed, now kept). A new
  `retime_slice(tp, s0, s1, a_crate_axis, base_limits)` re-times the SAME spline object over s in [s0, s1], forward or reversed. It does
  not rebuild a spline from cut knots: a new knot at the cut would change the not-a-knot spline near the cut.
- The reversed path is P'(sigma) = P(s0 - sigma), with P'_sigma = -P_s and P'_sigma,sigma = P_ss: a toppra path object over the same
  `SplineInterpolator`. Output: `wb_refs`-shaped dicts (base, base_d, left, right, y_d, y_dd, lim_v, lim_a), rest to rest.
- `HppPlan` (planner object, held in `Segment.meta["hpp"]` like `meta["cc"]`; the episode's `ep.hpp`):
  - `retrace(rest, segs, a)` / `advance(rest, segs, a)`: from the stop's rest point (part, s_end) to the start of segs[-1] (reversed)
    or the end of segs[-1] (forward); one `(refs, T)` piece per part.
  - `retreat_refs()`: G2 reversed.
  - `plan_key()` = dict(hpp_key = sha256 of the solution.json bytes + the timing summaries + the recheck record, a_plan).
  - `path_data()`: the `HppPathData` for `rule1_hpp`.
  - `backup_phases_for(seg)`: the table in section 2, as phase lists.
- `segments()` adds `meta["backup_phases"]`, `meta["accel"]` (a_plan per axis, sqrt 2 note), `meta["t_end"] = T`, `meta["plan_key"]`,
  `meta["hpp"]`. These are the keys `run_segments` reads.
- `CarryEpisode`: `resolve_planner` / `core/config.py` accept "hpp". `retreat_phase()` returns `("wb_track", G2 reversed refs, T)`
  under "hpp" instead of asking closed_chain. This also fixes the runner's refuse path.

## 4. Design question 3: the executor

All changes are additive. Closed_chain paths are unchanged; gates are the goldens SAME x5 and the fast tier.

1. **Path clock moved:** `_clock_step` goes to `controllers/path_clock.py` (pure; placement to confirm with the layout skill: "a
   controller ... tracks"). The executor imports it, and `rule1_hpp` uses the same function offline: one source for the stop model.
   Bit-equal test.
2. **`_run_wb(ep, refs, dur, branch, r_goal_fn)`:** the `wb_track` loop factored out. `wb_track` calls it with the gate.
3. **Snapshots on the path grid:** inside `_run_wb` the branch hook fires when tau crosses a multiple of 0.25 s and passes tau, not
   i·DT. With r = 1 nothing changes. With the gate below 1, the snapshot times equal the Rule 1 table times, so `cover.branch_time`
   looks up the right row.
4. **New phases:**
   - `("wb_stop",)`: continue the active clock with r_goal = 0 until r = 0 or tau = T, then trim the arm paths at now and
     `base_track_stop`. Sets `ep._wb_rest = dict(part, tau_end, s_end)` and logs `stop_log` mode "wb_path". Inside a `stop` phase, if
     a wb clock is active, the path stop is this one (as `_path_stop` is for closed_chain pieces).
   - `("wb_retrace", segs, a)` / `("wb_advance", segs, a)`: pieces from `ep.hpp.retrace/advance(ep._wb_rest, ...)`, each run by
     `_run_wb`.
   - `_cascade_phases` and `_run_program` / `_run_marked` accept `wb_retrace` / `wb_advance` wherever they accept `retrace` / `advance`.
     The cascade's `retrace_min` is the stored backup with a = A_MIN.
5. **Plan binding:** `_check_certs` and `_run_transfer` compare a certificate's `plan_key` with `sg.meta["plan_key"]` when present, else
   with `_plan_key_of(cc)` as today. A reading program is allowed when a plan key exists.
6. **Other keys:** `run_segments` sets `ep.hpp = sg.meta["hpp"]` when present. `rt["t_end"]` reads `meta["t_end"]` when there is no
   piece. `_rest_index` returns the stop's (part, tau_end) for HPP, with no nearest search.
7. **Boundary read:** armed when `"cc" in meta or "hpp" in meta`. The HPP phases of P1 and P2 then end with `("hold", READ_HOLD_S)`
   (0.4 s ASSUMED, 11-17; +0.8 s of nominal time: to raise).
8. **`run_segments(..., family=True)`:** a new keyword. False keeps the snapshots (the interrupt needs them) and skips the
   counterfactual families. P2 alone has 59 branch points with recoveries of about 15-30 s sim each, so families are a separate,
   optional sweep.

The HPP runner keeps G0-G2, the weld-on and the probe in its own loop (the closed_chain grasp path `_run_grasp` does not fit HPP). It
then calls `run_segments(ep, plan=[lift, carry, place, release], rec, certs, interrupt, handles, family=False)`.

## 5. Design questions 4 and 5: the scenario harness, records, videos

**Truth change in the sim: `backends/carry/truth_schedule.py`.** A step hook (`ep.step_hooks`) that holds the contents mass by sim step:
for `ep.k >= k_change` it sets `m.body_mass[contents] = m1` and `m.body_inertia[contents] = I0 · m1 / m0` (same block, density x8:
MODEL); for earlier steps it sets m0 / I0.
- Keyed on k, so `ep.restore` (snapshot k) gives the right truth on both sides of the change. The model is shared and not in the
  snapshot, which is why it is keyed on k.
- On each switch `mj_setConst(m, d_scratch)` runs on a SCRATCH MjData. It recomputes body_subtreemass and the invweight terms the
  solver's regularisation uses. On `ep.d` it would overwrite the state.
- Recorded in `ep.truth_log` (k, t, m). The change is instantaneous (ASSUMED; a real pour takes time). The robot side (feedforward
  `ctl.mass`, reads) is untouched: the reads use only robot quantities (`_claw_read_once`).
- Gates (tests/sim): the restore round trip keeps the mass right; `ep.d` is unchanged by the setConst call; a hold read after the change
  equals a fresh 4.0 kg episode's read at the same pose to within the read noise bound.

**Six branch points.** The user said "six". Placement is ASSUMED; the user picks.
- (A) Evenly in planned time over P1 start .. P3 end (T = 16.55 s, MEASURED `w6_0.5kg.log`), snapped to the 0.25 s grid: about 2.25,
  4.75, 7.0, 9.5, 11.75, 14.25 s from P1 start. All six fall inside P2 (P2 spans 1.12-15.59 s): only the carry step is tested, at six
  base positions.
- (B) Two per part at 1/3 and 2/3 of each part, snapped: P1 about 0.25 / 0.75 s, P2 about 4.75 / 9.75 s (part time), P3 about
  0.25 / 0.75 s. All three steps and all three stored backups (retrace from lift, the base-moving carry, advance from place) appear.
- (A) is what the user said ("six segments between the box pickup to placing"), so it is the default. (B) adds the lift and place steps; it can
  run as four extra points (P1 x2, P3 x2) next to (A) rather than instead of it. In both cases t_change = a snapshot time (tau on the 0.25 s grid), so the belief arrives exactly at a table
  time.

**Detection: how the robot notices.** Four modes. The first three are built from existing parts; the last is not built.

| mode | trigger | what gives theta_new | assumption | reuses |
|---|---|---|---|---|
| D0 inject | at t_change | Theta_0 ∩ slab(y_true) with the calibrated read band (the same ReadingSpec a real read uses, centred on the true total), so theta_new has the width a real read would give | detection ASSUMED: zero delay, exact value | `interrupt=dict(seg, t, theta_new)` (old interrupt experiments) |
| D1 stop-and-read | at t_change (trigger ASSUMED) | the robot's own hold read after a wb_stop: `read_claw_load(READ_HOLD_S, N_READ_RT)` -> `theta_from_reading(spec, Theta_0, y, theta_t)` | trigger ASSUMED; read MODEL + EPS_FREE MEASURED (transfer to a carry pose ASSUMED) | new `interrupt["detect"]="read"`: restore, wb_stop, read, `_decide(rest_at)`, `_execute(at_rest=True)` (same path as `_contradiction`) |
| D1b boundary read | none: the hold read at the end of P1 and P2 | as D1, at the part end | none beyond the read's | `run_segments` boundary read (USER 11-17 Q7) |
| D2 run-time load monitor | a moving-load estimate crosses a threshold | acceleration-compensated claw wrench | threshold and delay MEASURED later (false alarms over n clean runs, delay over n change runs) | NOT BUILT; a monitor that stops a skill reverses "Monitors log only" (USER 11-27): needs a ruling |

- D1b detects a change in P2 only at the P2 end, at the shelf, after the rest of P2 is carried at 4.25 kg. It shows the detection delay
  honestly.
- D1 without a read program would be worse. With `stop=True` and no theta_new, today's interrupt runs the ARMED program, which is
  `stored_backup` (first in preference order). It retraces with no read, and the executor counts it certified although the truth is
  outside theta_t. D1 therefore always reads.

**Feedforward after a read** (ASSUMED, to raise). The executor never updates `ctl.mass` after an in-carry read; the probe does (it ramps
the feedforward). Proposal: a flag `ff_update` (default off, matching today's executor). When on, a valid read ramps `ctl.mass` to y over
0.3 s before the recovery moves. Run both for the 4.0 kg case: the wrong feedforward is what tilted the world-9 crates.

**Misread variants (later, same machinery).**
- M1: the belief changes, the truth does not. D0 with y_mis = 4.25 while the truth stays 0.75: a false alarm, and what it costs.
- M2: the robot's own read is corrupted through the existing `ep.claw_reader` hook in D1 / D1b.
- M3: the pinned world-9 cases. The truth is 2.5-5.0 from the start and the probe belief is about 0.8; then D1 / D1b reads mid-carry.
  First find the cause of the probe misread (falsify-and-bisect on `diag/w9_3.5kg.json`). If the cause also corrupts hold reads, D1 will
  repeat the misread, and that is the finding.

**Baselines in the same table.**
- No detection: the same schedule, no interrupt, the plan runs to the shelf with 4.25 kg.
- The nominal 0.5 kg run.
- Both on the same world, plan, seed and probe result (Bounds rule 8).

**Records per run** (`bimanual_data/results/hpp_change_<date>/`; PREREG.json first, per the experiment-protocol skill):
- world, solution path, plan_key, recheck record, probe record (Theta, a_plan);
- truth schedule (m0, m1, k_change, part, tau_change);
- detection mode, read (y, nb, valid, v_max), theta_t, theta_new (cells);
- `_decision_json` (action, recovery, why, plan_kind, rule4: called, accepted, target, why, n_rounds), the lookahead record;
- ran, certified, cascade_tried, landing (`_landing`: in_R, landed_safe, R_fail, base pose, obj truth);
- U events before the change, from the change to rest, and after; recovery_s;
- rated utilisation incurred: u along the recovery from the envelope at the MEASURED joints with the TRUE mass, every 0.05 s, max;
- `rec["rule3"]` counters; video path.

**Result table:** one row per (mass, branch point, detection mode). Columns: part / tau, decision, Rule 4 result, what ran, certified,
landed_safe, first U, u_true max, recovery_s. The box (theta_t, Theta_0) is stated in every row.

**Videos.** `hpp_wb_smoke._video_recorder` (room_left, 1280x720, 30 fps, as 11-30). It must show one timeline: the recorder keeps frames
by k and drops frames with k > the restored k on `ep.restore` (a wrap of `restore`). Without that, the video would show the
counterfactual nominal continuation and then jump back. Rendering: OSMesa on westeros CPU, as the 11-30 sweep. EGL on a shared GPU only
with both users' approval.

## 6. Design question 6: build order (one commit per step, a test per step)

0. Commit today's uncommitted probe work (`hpp_static.py`, `probe.py` rest_pose, `static_admission` be / end_xy, `hpp_wb_smoke`
   --probe / --contents-kg / --video, its tests). The user decides. Everything below builds on it.
1. `controllers/path_clock.py` (moved `_clock_step`) + `_run_wb` + snapshot on the tau grid.
   tests/fast `test_path_clock.py`: bit-equal outputs vs the old function on random refs; r_goal = 0 keeps |y_dd| <= lim_a (1 + RATIO_TOL)
   and ends at r = 0 or T. Goldens SAME x5; fast tier green; tests/sim `test_hpp_wb.py` unchanged.
2. `hpp_plan`: keep the spline + `s_of_t`; `retime_slice`. tests/fast: sliced configurations equal the original spline at the same s
   (max abs diff < 1e-9); endpoints swapped on reversal; limit ratios <= 1 + RATIO_TOL; rest to rest.
3. `planners/hpp_recovery.py`, registration, the config / `resolve_planner` "hpp", `retreat_phase` under hpp. tests/fast: registry and
   dependency rules; phase JSON round trip; plan_key changes when the solution bytes change.
4. Executor phases (`wb_stop`, `wb_retrace`, `wb_advance`), plan binding, `family=` flag, HPP boundary read.
   tests/sim (world 6, 0.5 kg, no change): an interrupt at a P2 branch with stop -> the reference stays on the spline (zero deviation by
   construction), base error recorded; the retrace lands on the counter, landed_safe True; the advance from P3 lands on the shelf.
   Goldens SAME; `test_base_stop_interrupt.py` green.
5. `backends/rule1_hpp.py`. tests/fast on a small synthetic HppPathData (key / branch / stop-end mapping, finish case). tests/sim:
   world 6 at theta_t = [0.75, 0.839] -> lift / carry / place admitted, guarantee sampled; cell [4.0, 4.5] contents -> refuted with the
   still-u reason; u at the shared samples equals `hpp_static.admit`'s. Then an independent safety-math review of the rows (the
   safety-math-review skill: code and formulas, not this plan's conclusions).
6. `backends/rule4_hpp.py`: Rule 4 for HPP with the mock proposer. It keeps the `rule4_contents` interface
   (`hook(seg, t_branch, theta_new, rest_at)` -> accepted, record with transfer_phases, plan_key, state).
   - Targets: set_down_start (retrace) and set_down_goal (advance). hold_here / hold_lower are refuted (USER 11-17); let_go and
     set_down_support are MISSING (no S row).
   - Ladders (replacing the closed_chain stop-time ladder): the crate-axis stop deceleration cap a_s in {a_plan, a_plan/2, ...} >= A_MIN,
     applied as an extra lim_a in the clock stop, and retrace halvings >= A_MIN.
   - tests/fast on synthetic data; tests/sim: refusal at 4.0 kg with the still-u reason.
   - Option: run step 7 with no Rule 4 first (the record then says "no rule4 handle").
7. The offline decision table (no sim stepping): `runs/hpp_change.py --dry`. For each (mass, branch point) it computes theta_new from
   y_true ± noise and runs `_decide` (cover -> Rule 4) on the certificates. Shown to the user BEFORE any sim run, so "expected" is
   computed, not guessed.
8. `backends/carry/truth_schedule.py` + `runs/hpp_change.py` (reuses `hpp_wb_smoke.load_solution`, `_probe` and the recorder; no copied
   loop). tests/sim: the gates of section 5.
9. Runs: a smoke (one cell), then the pre-registered grid, `--no-video`, CPU, threads pinned, background job (not a subagent), pool sized
   from idle cores. Then videos for the cells the user picks.

**Rollback:** every step is a separate commit on a branch off route-1126. The old runner loop in `hpp_wb_smoke` stays as it is (a
reference). Steps 1 and 4 are the only edits to shared code; each is gated by goldens SAME + the fast tier and reverts alone.

## 6b. Expected outcomes: how the decision follows from the tables

The run-time decision is a table lookup (`checks/cover.py cover`): at the branch time, (1) the armed program's verified set contains theta_new
-> continue; (2) another listed program's set contains it -> switch; (3) `fallback_ok_on` contains it -> certified fallback; else (4) Rule 4
(`handles["rule4"]`), then (5) the uncertified cascade (retrace at A_MIN, stored backup at A_BACKUP, hold), counted certified False.
- Continue and switch can happen only through the WIDE table (USER 11-17 Q5): Rule 1 must get theta_0 = the prior cells (carry_cert.cells,
  0.5 kg wide), else every listed set equals theta_t and any reading outside the probe interval falls to (3)-(5). `rule1_hpp` therefore always
  passes theta_0.
- From the 11-30 rows (prediction, to be computed in step 7): contents 1.5 and 2.5 kg are admitted on the path, so (1) or (2) is possible;
  3.0 kg is at the edge (11/19 samples); 3.5 and 4.0 kg fail at every sample, so (1)-(4) are impossible and every such run ends in (5).
- Consequence for the 4.0 kg runs: the decision is known before the sim runs (the cascade). What the sim adds is the physical result of the
  cascade (where the box ends, which flags fire, rated utilisation incurred) and the comparison with the no-detection baseline.
- Uncertified does not mean unsafe in the sim: a cascade that lands the box on the counter with no flag is still certified False; the table
  reports both columns.

## 6c. Points to settle before build step 5
- Rule 1 cost: 70 branch points x up to 3 programs x 10 prior cells (wide table) over about 330 motion keys. Measure the wall time on world 6
  in step 5; if too slow, compute the wide extension only at the branch points the scenario uses.
- The boundary holds (0.4 s at the P1 and P2 ends) change the nominal carry: rerun the 0.5 kg baseline with them, so the baseline and the
  change runs have the same timing (Bounds rule 8).
- Wheel liftoff with heavier loads is recorded and not acted on (USER 11-30: deferred). World 6 at 1.5 kg already showed a short liftoff.
- The feedforward ramp time (0.3 s) under `ff_update` is a new ASSUMED number.
- The G2 reversal after a set-down starts from the tracked set-down pose, not the planned one; its claw clearance is not checked (record the
  claw-tab distance at weld-off).
- The stop's base deceleration uses the swerve level limits (`swerve.LEVELS`, ASSUMED). The base tip under that deceleration is H7.
- The world-6 counter overhang: a retrace landing on the counter is expected to meet the obj_world flag again (seen at 4.5 / 5.0 kg set-back).
- Later, the Rule 4 proposer is the VLM (USER 11-30: "later we need the VLM to do all this ... for now we show with HPP"); this plan uses the
  offline mock only.

## 7. Questions for the user (nothing below is decided)

1. **The 4.0 kg demonstration.** At 4.0 kg nothing on this path can be certified (still u 1.30-1.32 at every sample), so every run ends
   in the uncertified cascade. Should we also run a ladder on the same world, plan and branch points, so the certified outcomes appear?
   - Offered: 1.5 kg (expected "continue": the armed backup still covers it), 2.5 kg (expected Rule 4 or fallback), 3.0 kg (the
     boundary: 11/19 samples <= 1), 3.5 and 4.0 kg (expected uncertified).
   - The "expected" labels are predictions from the 11-30 rows; step 7 computes them first.
2. **Branch point placement:** (A) evenly in time over pickup..placing (your words; all six fall in P2), or (A) plus four points in the lift
   and place steps (B).
3. **Detection modes** for the first runs: D0 only, D0 + D1, or D0 + D1 + D1b. D2 needs a ruling on "Monitors log only".
4. **Programs per step** (section 2 table). In particular: should the carry step's stored backup retrace to the counter, or advance to
   the shelf?
5. **Feedforward update** after a valid read: off, on, or both.
6. **New ASSUMED numbers:** motion-key spacing 0.05 s; the feedforward ramp 0.3 s; the boundary hold 0.4 s at the P1 and P2 ends (READ_HOLD_S reused); an
   instantaneous mass change; the contents block geometry kept (density x8).
7. **Rule 4 for HPP** now (step 6), or first the runs without it.
8. **Step 0:** commit today's probe work.

## 8. Risks and what this plan does not cover

- Rated-limit vs sim: the sim has no rated-payload U row, so a clean sim landing at 4.25 kg is not a certified one. The record shows u_true.
- Not covered by any HPP row (same as the nominal carry):
  - base acceleration and tip (H7; back-wheel liftoff deferred, USER 11-30);
  - the COM offset alpha r + omega^2 r, crate I alpha;
  - spline vs tracked FK, tracking error, recovery load tilt;
  - the set-down pose error before G2 reversed;
  - claw vs held crate (unchecked in HPP).
- The "same curve" collision row holds only with a bound, passing timed recheck. The 11-30 sweep ran `--recheck 0`.
- The probe-time obj_world flag (the crate overhangs the counter edge) exists on world 6 at 1.5 / 2.5 kg. A set-down on the counter can
  meet it again.
- Branch grid: a change between 0.25 s points is not checked (guarantee capped at sampled); the scenario places changes on the grid.
- Detection D0 / D1 trigger times are assumptions; only D1b has no trigger assumption, and D2 is not built.
- Rule 4 latency 0 in sim time (ASSUMED, `runtime_rules`); the mock proposer only, no VLM.
- One world, one plan, one seed per cell: examples, not rates.
- Wheel liftoff under heavier loads: recorded, not acted on (USER 11-30, deferred to the kinodynamic / agentic-skill work).
- Out of scope: the VLM agentic architecture (USER 11-30: later); proposer registration of HPP beyond `PLANNER_MODULES` (task-level reply
  format with H8, USER 11-29); world 9's wheel liftoff; grasp freedom (hold); the families sweep (optional, after the scenario).
