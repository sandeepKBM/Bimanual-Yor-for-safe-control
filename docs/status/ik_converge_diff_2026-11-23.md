# IK convergence on SRS: measured differences (stage B1, 2026-11-23)

`robots/nero_arm/srs_ik.solve_pose` is the one IK entry. `nero/ik.ArmIK.solve`/`collect` and `backends/democ/kin.PoseIK.solve`/`collect_pose` are thin
adapters over it (same signatures); the old numerical code is kept in uncalled `_legacy_*` methods/functions. `pan/skills/kin.Kin` is NOT converted
(mink with clearance and joint-limit constraints and several simultaneous site targets: `solve_pose` cannot express them). Nothing is re-baselined: failing
tests stay failing, no expectation or golden was edited. Same machine, same inputs, CPU tests with `CUDA_VISIBLE_DEVICES=` empty, 6 files in parallel.

Adapter semantics (MODEL, chosen here): seed = `q0` (the old `q_post`, `k_post`, `iters`, `lam`, `tol` are ignored); no in-limit solution returns the closest
out-of-limit configuration clipped to the limits (or `q0` clipped when the pose is out of reach) with its real errors; `ArmIK` accepts both signs of the jaw axis
(180 deg about the tool z axis); `collect*` returns the in-limit solutions of the arm-angle grid (3 deg step) ordered by the widest joint margin, kept when >0.08 rad apart.
Arm-angle grid of `solve_pose`: 2 deg step plus the seed's own angle.

## Fast tier
908 passed, 14 skipped: unchanged.

## Sim-tier and nero/pan test files (78 run; 61 same counts, 17 listed)
| file | before | after |
|---|---|---|
| `tests/sim/test_carry_base.py` | 4 passed | 1 failed, 3 passed: `test_base_move_then_world_frame_place` now sees a `wheel_liftoff` event (base_tilt_deg 0.5381, edge back_left+back_right, t 6.445 s) where the test expects none |
| `tests/sim/test_grasp_search.py` | 9 passed | 3 failed, 6 passed: `test_box_table_reproduced[0,4,5]`: reproduced hold-clearance count `{'left': 14, 'right': 12}` vs expected `{'left': 16, 'right': 12}`, and 2 cases now fail with reason `IK (joint limit)` where the test expects it equal the pinned reason |
| `nero/pan/tests/test_cert_runtime.py`, `test_observe_pose.py` | red in the 11-22 reference (no baseline run here) | 2 failed / 1 failed, 2 passed |
| `tests/sim/test_carry_cert.py` | 28s wall, 2 passed, 3 warnings | over the 500 s cap (killed) |
| `tests/sim/test_l_admit_behind.py` | 38s wall, 1 passed, 3 warnings | over the 500 s cap (killed) |
| `tests/sim/test_probe_0b.py` | 22s wall, 11 passed, 3 warnings | over the 500 s cap (killed) |
| `tests/sim/test_probe_al.py` | 44s wall, 6 passed, 3 warnings | over the 500 s cap (killed) |
| `tests/sim/test_coffee.py` | 88s wall, 2 passed, 3 warnings | over the 500 s cap (killed) |
| `tests/sim/test_obj_world_gate.py` | 174s wall, 7 passed, 54 warnings | over the 500 s cap (killed) |
| `tests/sim/test_tasks_match_nero.py` | 434s wall, 18 passed, 1 warning | over the 500 s cap (killed) |
| `tests/sim/test_pot.py` | 87s wall, 8 passed, 3 warnings | over the 500 s cap (killed) |
| `tests/sim/test_probe.py` | 197s wall, 13 passed, 3 warnings | over the 500 s cap (killed) |
| `tests/sim/test_set_admission.py` | 46s wall, 16 passed, 1 warning | over the 500 s cap (killed) |

The 10 killed files are slowdowns, not failures: `solve_pose` costs about 0.4-0.8 s per call (profile: 145 calls in 113 s, the arm-angle grid x both elbow roots in
`ik_full`/`_solve`/`_euler3`) against a few ms to 100 ms for the old DLS call. Their results under the cap are unknown; they need a longer cap or a faster `solve_pose` before a re-baseline.
Files not run (long or red before, and they import the adapters): `adapters/tests/test_pregrasp_world_gate.py` (ArmIK), `test_model_query_gate.py` and `test_set_rows_gate.py` (over 500 s before),
`test_grasp_rows_gate.py` (650 s before), `tests/cluster/test_t4_gate.py` (about 25 min).

## Goldens (EGL, gpu6; `gold_par.sh ik1`; stored goldens unchanged)
| golden | result | differences after path mapping | largest changes |
|---|---|---|---|
| carry | DIFF | 123 | segment-0 nominal `cup_tilt_max` 0.5239 vs 0.4193 (stored 0.4193), `Fz_max` 5.0832 vs 5.0673, `fl_res_static_min_m` 0.0243 vs 0.0068; `e_int_deg` 0.101 vs 0.0994 |
| base_route | DIFF | 32 | `cup_tilt_max_deg` 0.469 vs 0.4892; `F_end_mean/left[1]` -0.619 vs -0.0679, `right[1]` 0.6231 vs 0.076 (N); `obj_end_xyz` x -1.3763 vs -1.3767 |
| rows | DIFF | 16 | worst waypoint changes: `box/static_cell/worst_one/wp` p11 -> p0; `tray2/.../lift/torque_payload/worst/wp` p6 -> p0; `place` p13 -> p18 |
| run3_mock | DIFF | 2 | `refusal/why`: no hold pose with >= 5 mm clearance, count 16/12 -> 14/12 (IK failures gained: 2 hold poses) |
| run3_mock_w2 | DIFF | 3 | rejected plan attempts: first reason changes from `base_move segment 2 ... Lift_Top_collision` to `base_move segment 0 (line -0.7154 m) ... left_arm_link4_col` |

The `ik1` outputs are in `/common/home/ss5772/.tmp/claude-1905239669/gold_ik1/` (not kept in the repo).
