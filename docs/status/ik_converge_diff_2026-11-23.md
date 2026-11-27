# IK convergence on SRS: measured differences (stages B1 and B2a, 2026-11-23)

`robots/nero_arm/srs_ik.solve_pose` is the one IK entry. `nero/ik.ArmIK.solve`/`collect` and `backends/democ/kin.PoseIK.solve`/`collect_pose` are thin
adapters over it (same signatures); the old numerical code is kept in uncalled `_legacy_*` methods/functions. `pan/skills/kin.Kin` is NOT converted
(mink with clearance and joint-limit constraints and several simultaneous site targets: `solve_pose` cannot express them). Nothing is re-baselined: failing
tests stay failing, no expectation or golden was edited. Same machine, CPU tests with `CUDA_VISIBLE_DEVICES=` empty, 6 files in parallel (times are wall, load-dependent).

Columns: **old** = the DLS solvers (before 4f362c3); **stage 1** = 4f362c3; **fixed** = stage 1 plus (a) the seed-local arm-angle search and (b) the base-pose fix below.

Adapter semantics (MODEL, chosen here): seed = `q0` (the old `q_post`, `k_post`, `iters`, `lam`, `tol` are ignored); no in-limit solution returns the closest
out-of-limit configuration clipped to the limits (`q0` clipped when the pose is out of reach) with its real errors; `ArmIK` accepts both signs of the jaw axis
(180 deg about the tool z axis); `collect*` returns the in-limit solutions of the arm-angle grid (3 deg step) ordered by the widest joint margin, kept when >0.08 rad apart.

## Speed
`solve_pose` with a seed searches the arm angles ring by ring outward from the seed's own arm angle (up to 4 grid steps of 2 deg either side, both elbow roots,
both jaw forms) and returns the closest in-limit solution of the first ring that has one (with the rings before it); only when the window has none it searches the
full grid. No seed: full grid, widest margin (unchanged).

| case | stage 1 | fixed |
|---|---|---|
| `test_carry_cert` under cProfile | 145 `solve_pose` calls in 113 s (0.78 s per call), test killed at 500 s | 2280 calls, 42.9 s cumulative (0.019 s per call), 2 passed |
| `ArmIK.solve` on a hold pose, no profiler | 0.09 s | 0.010 s (old DLS: 0.003 s) |

## Base-pose bug of stage 1 (found by the replay of `test_carry_base`)
In the swerve scenes the base has moved when `CarryEpisode._add_path` solves (`backends/carry/carry.py:661`: `pik.ik.d.qpos[:] = self.d.qpos`). The SRS arm kept its own
MjData at the original base pose, so its FK residual check rejected every candidate: `solve_pose` said "out of reach" and the adapter returned `q0`. Replay of the
`test_carry_base` start-up (lift 0.05 m, then the base move): old IK 0 bad solves, largest per-step dq 0.0024 rad; stage 1 120 bad solves on the lift path with
residuals growing 4e-5 ... 0.05 m while the arm never moved, then `load_world_contact` (`box_floor` vs `counter`, t 1.9 s) and path IK error 0.05. Fix: the adapter copies the full
qpos into the SRS arm's MjData and refreshes its base before every solve (`nero/ik.py`, `_srs_arm`).

## Fast tier
Old 907 passed, 15 skipped (908 / 14 on some runs: `test_model_keyed_caches` skips on a nondeterministic address-reuse condition); stage 1 908 / 14; fixed 907 / 15.

## Sim-tier files that changed or hit the cap
| file | old | stage 1 | fixed |
|---|---|---|---|
| `test_carry_base.py` | 4 passed | 1 failed, 3 passed (`wheel_liftoff` t 6.445 s, tilt 0.538 deg, back_left+back_right) | 4 passed (135.7 s) |
| `test_grasp_search.py` | 9 passed | 3 failed, 6 passed | 3 failed, 6 passed: `test_box_table_reproduced[0,4,5]`; hold-clearance count left 14 vs expected 16 (case 0), left 15 vs 18 (another), right 15 vs 0-expected; the reason `IK (joint limit)` is the same, the counts differ: SRS collects fewer in-limit candidates than the random-restart DLS |
| `test_carry_cert.py` | 28s, 2 passed | over the 500 s cap | 43.3 s |
| `test_coffee.py` | 88s, 2 passed | over the 500 s cap | 89.6 s |
| `test_l_admit_behind.py` | 38s, 1 passed | over the 500 s cap | 42.9 s |
| `test_obj_world_gate.py` | 174s, 7 passed | over the 500 s cap | 181.0 s |
| `test_pot.py` | 87s, 8 passed | over the 500 s cap | 86.7 s |
| `test_probe_0b.py` | 22s, 11 passed | over the 500 s cap | 32.2 s |
| `test_probe_al.py` | 44s, 6 passed | over the 500 s cap | 72.2 s |
| `test_probe.py` | 197s, 13 passed | over the 500 s cap | 192.1 s |
| `test_set_admission.py` | 46s, 16 passed | over the 500 s cap | 104.9 s |
| `test_tasks_match_nero.py` | 434s, 18 passed | over the 500 s cap | 491.5 s |

Columns of the second table above: old = counts and wall before; stage 1 = over the 500 s cap; fixed = wall of the passing run. All ten files pass with the old counts.
Not run (long or red before, and they import the adapters): `adapters/tests/test_pregrasp_world_gate.py`, `test_model_query_gate.py`, `test_set_rows_gate.py`, `test_grasp_rows_gate.py`, `tests/cluster/test_t4_gate.py`.

## Goldens (EGL, gpu6; stored goldens unchanged; order of values: stored golden, then new)
Stage 1 (`ik1`) and fixed (`ik3`) give the same difference counts, so the speed search and the base-pose fix changed no golden: carry 123, base_route 32, rows 16,
run3_mock 2, run3_mock_w2 3 (all DIFF). Largest changes:
| golden | stored -> new |
|---|---|
| carry | segment-0 nominal `cup_tilt_max` 0.5239 -> 0.4193 (lower), `Fz_max` 5.0832 -> 5.0673, `fl_res_static_min_m` 0.0243 -> 0.0068, `e_int_deg` 0.101 -> 0.0994 |
| base_route | `cup_tilt_max_deg` 0.469 -> 0.4892, `F_end_mean/left[1]` -0.619 -> -0.0679, `right[1]` 0.6231 -> 0.076 (N), `obj_end_xyz[0]` -1.3763 -> -1.3767 |
| rows | worst waypoint: `box/static_cell/worst_one/wp` p11 -> p0; `tray2/.../lift/torque_payload/worst/wp` p6 -> p0; `place` p13 -> p18 |
| rows | box place payload row binds: `box/static_cell/rows/place/torque_payload/u_max` inf -> 1.0417, `u_best_split` inf -> 0.6697, `box/static_cell/u_one_nom` inf -> 1.3395; `worst_one` binding none -> payload, worst joint 5, worst mass 2.5 -> 3.0 kg; `ok` false in both |
| run3_mock | `refusal/why` clearance count 16/12 -> 14/12 (two hold poses lost) |
| run3_mock_w2 | first rejection reason of the rejected plan attempts changes from segment 2 `Lift_Top_collision` to segment 0 (line -0.7154 m) `left_arm_link4_col` |

### Why `cup_tilt_max` changes in the carry golden (evidence: hold pose of the golden world, 2-cup tray world, rng seed 3)
The hold pose differs, not the controller. Old solver (stored golden) vs SRS:
| | old | SRS |
|---|---|---|
| left q | [0.9501, -0.6655, 1.9541, 1.3794, -0.1902, -0.0882, 1.3723] | [1.0092, -0.8221, 1.6892, 1.3794, 0.0081, -0.2731, 1.3552] |
| right q | [2.1366, 0.7474, 1.3489, 1.318, 0.0687, 0.1914, 1.433] | [-1.02, -0.8079, -1.6932, 1.318, -0.0127, 0.262, 1.431] |
| arm angle psi left / right | -41.31 / +50.81 deg | -57.0 / +57.0 deg |
| joint margin left / right | 0.1985 / 0.1378 rad | 0.2156 / 0.1398 rad |
| elbow xyz left / right | (0.1163, 0.2629, 0.8318) / (0.1174, -0.6863, 0.8042) | (0.126, 0.2655, 0.7828) / (0.1217, -0.6863, 0.7857) |
The old DLS left the right arm on the other shoulder branch (`q1` +2.137, `q3` +1.349, a configuration that is not the mirror of the left arm); SRS picks the pair that is mirror-symmetric
about the tray (psi -57 / +57 deg, mirrored joint signs). With that pose the same nominal segment gives `cup_tilt_max` 0.4193 (old 0.5239), `obj_tilt_max` 0.4183 (0.5228),
`Fz_max` 5.0673 (5.0832), `tau_ratio` 0.0905 (0.0908). Not isolated: which part of the pose change (elbow height 0.832 -> 0.783 m on the left, wrist q5/q6) causes the tilt difference.

## Re-baselined to the SRS IK (user ruling 11-23: "Merge, re-baseline now")
Goldens (`bimanual_data/results/restructure_goldens_2026-11-22/egl/`): the five stored files and their `.sha256` were copied to `egl/before_ik_srs/` (verified equal), then replaced by the files written from c9c47cd. The values listed in the golden table above (old -> new) are the changes; a second `gold_par.sh` run prints SAME for all five against the new store.

| item | old value | new value |
|---|---|---|
| golden carry (123 entries), e.g. `cup_tilt_max` | 0.5239 | 0.4193 |
| golden base_route (32 entries), e.g. `cup_tilt_max_deg` | 0.469 | 0.4892 |
| golden rows (16 entries), e.g. worst waypoint of `box/static_cell/worst_one` | p11 | p0 |
| golden run3_mock (2 entries), `refusal/why` hold-clearance count | 16 / 12 | 14 / 12 |
| golden run3_mock_w2 (3 entries), first rejection reason | segment 2 `Lift_Top_collision` | segment 0 `left_arm_link4_col` |
| `test_grasp_search.py::test_box_table_reproduced[0]` | hold clearance, left 16, right 12 | hold clearance, left 14, right 12 |
| `test_box_table_reproduced[4]` | IK (joint limit), left 18, right 0 | IK (joint limit), left 15, right 0 |
| `test_box_table_reproduced[5]` | IK (joint limit), left 0, right 15 | IK (joint limit), left 0, right 12 |

The test now carries its expected numbers inline and no longer reads the 11-20 per-world JSONs. No other test failed because of the SRS change in the files that were run.

The MEASURED 11-20 grasp-alternatives table (`downloads/bimanual/2026-11-20_grasp_alternatives/`) was made with the DLS solver. Re-measuring it with the SRS IK is an open item.
