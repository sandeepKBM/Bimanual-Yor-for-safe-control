# assumed_sweep grasp_settle

jobs 100 (ok 99); wall per job n=100 p50 844 p95 3.09e+03 max 3.83e+03 s

n = 53 held-out worlds with an executed grasp trace (6 default, 47 base-move); not run (class none / no trace): 46

| GRASP_SETTLE_MAX_S / GRASP_POLL_S | reached | rate | settle_s p50 / p95 / max |
|---|---|---|---|
| 2/0.01 | 1/53 | 0.0189 | 0 / 0 / 0 |
| 2/0.02 | 1/53 | 0.0189 | 0 / 0 / 0 |
| 2/0.05 | 1/53 | 0.0189 | 0 / 0 / 0 |
| 2/0.1 | 1/53 | 0.0189 | 0 / 0 / 0 |
| 4/0.01 | 1/53 | 0.0189 | 0 / 0 / 0 |
| 4/0.02 | 1/53 | 0.0189 | 0 / 0 / 0 |
| 4/0.05 | 1/53 | 0.0189 | 0 / 0 / 0 |
| 4/0.1 | 1/53 | 0.0189 | 0 / 0 / 0 |
| 6/0.01 | 4/53 | 0.0755 | 5.55 / 5.72 / 5.74 |
| 6/0.02 | 4/53 | 0.0755 | 5.56 / 5.72 / 5.74 |
| 6/0.05 | 4/53 | 0.0755 | 5.58 / 5.74 / 5.75 |
| 6/0.1 | 4/53 | 0.0755 | 5.6 / 5.79 / 5.8 |
| 10/0.01 | 25/53 | 0.472 | 8.41 / 9.84 / 9.95 |
| 10/0.02 | 25/53 | 0.472 | 8.42 / 9.85 / 9.96 |
| 10/0.05 | 25/53 | 0.472 | 8.45 / 9.87 / 9.95 |
| 10/0.1 | 25/53 | 0.472 | 8.5 / 9.88 / 10 |
| 15/0.01 | 48/53 | 0.906 | 9.91 / 12.3 / 12.9 |
| 15/0.02 | 48/53 | 0.906 | 9.92 / 12.3 / 12.9 |
| 15/0.05 | 48/53 | 0.906 | 9.93 / 12.3 / 12.9 |
| 15/0.1 | 48/53 | 0.906 | 9.95 / 12.3 / 13 |

first entry into 1 mm / 1 deg (0.01 s trace): n=48 p50 9.91 p95 12.3 max 12.9 s; traces without an entry within 15 s: 5
wall per simulated second of waiting: n=53 p50 18.8 p95 42.3 max 184
A grid time beyond the trace end counts as reached when the trace's last 0.5 s stayed inside (assumption).  Verify entries: []
errors: [('w188_c1', 'PlanRefused: left: no retreat of the claw is reachable from the goal pose')]

skipped (not admitted by the pre-grasp records, or no plan): 46 [(100, 'base_move', 'no cell 2 (class base_move, 2 compiling cell(s) found)'), (100, 'base_move', 'no cell 3 (class base_move, 2 compiling cell(s) found)'), (102, 'base_move', 'no cell 3 (class base_move, 3 compiling cell(s) found)'), (108, 'base_move', 'no cell 2 (class base_move, 2 compiling cell(s) found)'), (108, 'base_move', 'no cell 3 (class base_move, 2 compiling cell(s) found)'), (116, 'base_move', 'no cell 3 (class base_move, 3 compiling cell(s) found)'), (118, 'base_move', 'no cell 1 (class base_move, 1 compiling cell(s) found)'), (118, 'base_move', 'no cell 2 (class base_move, 1 compiling cell(s) found)'), (118, 'base_move', 'no cell 3 (class base_move, 1 compiling cell(s) found)'), (126, 'base_move', 'no cell 2 (class base_move, 2 compiling cell(s) found)'), (126, 'base_move', 'no cell 3 (class base_move, 2 compiling cell(s) found)'), (130, 'base_move', 'no cell 2 (class base_move, 2 compiling cell(s) found)'), (130, 'base_move', 'no cell 3 (class base_move, 2 compiling cell(s) found)'), (132, 'base_move', 'no cell 1 (class base_move, 1 compiling cell(s) found)'), (132, 'base_move', 'no cell 2 (class base_move, 1 compiling cell(s) found)'), (132, 'base_move', 'no cell 3 (class base_move, 1 compiling cell(s) found)'), (133, 'base_move', 'no cell 3 (class base_move, 3 compiling cell(s) found)'), (137, 'base_move', 'no cell 1 (class base_move, 1 compiling cell(s) found)'), (137, 'base_move', 'no cell 2 (class base_move, 1 compiling cell(s) found)'), (137, 'base_move', 'no cell 3 (class base_move, 1 compiling cell(s) found)'), (141, 'base_move', 'no cell 3 (class base_move, 3 compiling cell(s) found)'), (144, 'base_move', 'no cell 2 (class base_move, 2 compiling cell(s) found)'), (144, 'base_move', 'no cell 3 (class base_move, 2 compiling cell(s) found)'), (147, 'base_move', 'no cell 2 (class base_move, 2 compiling cell(s) found)'), (147, 'base_move', 'no cell 3 (class base_move, 2 compiling cell(s) found)'), (149, 'base_move', 'no cell 3 (class base_move, 3 compiling cell(s) found)'), (151, 'base_move', 'no cell 2 (class base_move, 2 compiling cell(s) found)'), (151, 'base_move', 'no cell 3 (class base_move, 2 compiling cell(s) found)'), (159, 'base_move', 'no cell 1 (class base_move, 1 compiling cell(s) found)'), (159, 'base_move', 'no cell 2 (class base_move, 1 compiling cell(s) found)'), (159, 'base_move', 'no cell 3 (class base_move, 1 compiling cell(s) found)'), (161, 'base_move', 'no cell 1 (class base_move, 1 compiling cell(s) found)'), (161, 'base_move', 'no cell 2 (class base_move, 1 compiling cell(s) found)'), (161, 'base_move', 'no cell 3 (class base_move, 1 compiling cell(s) found)'), (177, 'base_move', 'no cell 1 (class base_move, 1 compiling cell(s) found)'), (177, 'base_move', 'no cell 2 (class base_move, 1 compiling cell(s) found)'), (177, 'base_move', 'no cell 3 (class base_move, 1 compiling cell(s) found)'), (188, 'base_move', 'no cell 2 (class base_move, 2 compiling cell(s) found)'), (188, 'base_move', 'no cell 3 (class base_move, 2 compiling cell(s) found)'), (193, 'base_move', 'no cell 2 (class base_move, 2 compiling cell(s) found)'), (193, 'base_move', 'no cell 3 (class base_move, 2 compiling cell(s) found)'), (194, 'base_move', 'no cell 1 (class base_move, 1 compiling cell(s) found)'), (194, 'base_move', 'no cell 2 (class base_move, 1 compiling cell(s) found)'), (194, 'base_move', 'no cell 3 (class base_move, 1 compiling cell(s) found)'), (196, 'base_move', 'no cell 2 (class base_move, 2 compiling cell(s) found)'), (196, 'base_move', 'no cell 3 (class base_move, 2 compiling cell(s) found)')]

arm path deviation (hull-point displacement FK(q actual) vs FK(q planned), every 5 steps of the approach jpath legs), per executed grasp: n = 53; max / p50 / p95 [mm] = 36.4 / 8.28 / 18 (max over n, never a bound)
by leg (max mm, n): {'final': (36.44, 53), 'travel': (15.45, 53)}
executed min clearance to world geoms [mm] (min / p50 over grasps): 1.98 / 7.88; grasps with an arm-world/object contact in the approach: 0
