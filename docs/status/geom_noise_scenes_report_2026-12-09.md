# Scene noise study: error of the scene probe, per entity and field

Source: `/common/users/ss5772/bimanual_data/results/geom_noise_scenes_2026-12-07/` (read only). Numbers below are computed from the
1750 raw records in its `runs/` (not from the aggregate file). Code commit `260b9ff`, `world_model/v2/runs/geom_noise_study.py`.

## Setup

- Probe: `backends/geom_probe_run.measure_scene` on the four room cameras, one capture per (world, noise, seed). Error = measured - truth
  (truth read in the study only, never by the probe). Fields: `cx cy cz sx sy sz` in m, `yaw` in degrees (folded mod 90 deg).
- Noise models (`perception/carry/geom_probe.lab_clouds`):
  - `clean`: no depth noise; deterministic, seed 0 only.
  - `zed2i_lab`: per-pixel depth sigma = z^2 * SIGMA_D_PX / (f_px * BASELINE_M) (SIGMA_D_PX 0.2 px, baseline 0.12 m), plus a correlated
    field (0.5 sigma, 15 px at 720p), 5 % pixel dropout, per-camera extrinsic error (3 mm, 0.1 deg); seeds 0, 1, 2, 3. The depth
    constants are ASSUMED (user approved 11-19); the baseline is the ZED 2i datasheet value.
- Worlds 0..49 of seven tasks (`box`, `box_behind`, `pot`, `tray2`, `tray4`, `tray6`, `tray6_behind`); the world list is the one the e2e
  runs use. Records: 7 tasks x 50 worlds x (clean seed 0 + zed2i_lab seeds 0-3) = 1750.
- Keys are `<kind>:<target>`; tasks of one kind are pooled: `tray` = tray2 + tray4 + tray6 + tray6_behind, `box` = box + box_behind, `pot` = pot.
  `counter2` and `table2_top` exist only in the behind tasks; `shelf` only in `box`.
- Columns: n derived = readings of that field in the captures of the key; captures = captures of the key (the denominator).
  p50, p95 and max are over |error| of the n derived readings (percentiles by linear interpolation, numpy default).
- The pot footprint is its bounding square (user 12-06), so its yaw is not defined; its yaw rows describe that choice, not a fit error.
  A row with n derived 0 means the probe never produced that field.

## What these numbers leave out

- The noise is synthetic, on a virtual camera. No real ZED 2i capture is in them.
- The segmentation is the privileged simulator one (ASSUMED stand-in).
- The worlds are 0..49, the same worlds Run 3 uses, so any Run 3 result that reads these tables is in-sample.
- Guarantee type: sampled. A max over n is the largest error seen in n readings, not a bound on the error of a new world.
- Truth for the carried body (`crate`) is the union of its geoms except the grasp tabs; for the pot, the bounding square of its cylinder geoms.

## Cross-check with the stored half-widths

For every (noise, key, field) the maximum of the raw |error| (yaw converted to radians) equals the half-width in `halfwidth_<noise>.json`
(tolerance 1e-12 relative), and n equals the stored n: 192 of 192 entries match, 0 mismatches. p50, p95 and max also agree with
`ERRORS_FILL.md` to within 1 % in all 192 rows compared.

## Largest entries

| noise | quantity | largest p95 (key, field, n) | largest max over n |
|---|---|---|---|
| clean | length (m) | `pot:crate` sy, n = 50: 0.0158 | `pot:crate` sy, n = 50: 0.0183 |
| clean | yaw (deg) | `pot:crate`, n = 50: 29.9 (not defined, see above); `tray:crate`, n = 200: 0.300 | `pot:crate`: 44.3; `tray:crate`: 0.749 |
| zed2i_lab | length (m) | `tray:crate` sx, n = 175: 0.298 | `tray:crate` sy, n = 184: 0.468 |
| zed2i_lab | yaw (deg) | `tray:crate`, n = 508: 38.6; `pot:crate`, n = 186: 44.6 | `tray:crate`: 44.9; `pot:crate`: 44.9 |

Under `zed2i_lab` the tray footprint (`tray:crate` sx, sy) was derived in 175 and 184 of 800 captures and the pot footprint (cx, cy, sx, sy) in none of 200.
Apart from the carried body (`crate`), the largest length error under `zed2i_lab` is the table-top width sx (`pan_table`, `table2_top`): max over n = 0.102 to 0.115 m, p95 0.090 to 0.095 m, n = 200 to 800.

## Tables

Units: m for cx..sz, degrees for yaw.

### clean

| key | field | n derived | captures | p50 | p95 | max over n |
|---|---|---|---|---|---|---|
| box:crate | cx | 100 | 100 | 7.43e-06 | 0.000314 | max over n = 100: 0.000886 |
| box:crate | cy | 100 | 100 | 1.09e-05 | 4.34e-05 | max over n = 100: 0.000417 |
| box:crate | cz | 100 | 100 | 0.000267 | 0.00493 | max over n = 100: 0.0133 |
| box:crate | sx | 100 | 100 | 1.92e-05 | 0.00101 | max over n = 100: 0.00259 |
| box:crate | sy | 100 | 100 | 4.04e-05 | 0.000141 | max over n = 100: 0.000704 |
| box:crate | sz | 100 | 100 | 0.000558 | 0.00552 | max over n = 100: 0.0108 |
| box:crate | yaw | 100 | 100 | 0.00346 | 0.046 | max over n = 100: 0.205 |
| box:pan_table | cx | 100 | 100 | 3.54e-05 | 5.36e-05 | max over n = 100: 5.86e-05 |
| box:pan_table | cy | 100 | 100 | 1.75e-06 | 4.65e-06 | max over n = 100: 5.23e-06 |
| box:pan_table | cz | 100 | 100 | 0.00221 | 0.00279 | max over n = 100: 0.0029 |
| box:pan_table | sx | 100 | 100 | 7.06e-05 | 0.000107 | max over n = 100: 0.000117 |
| box:pan_table | sy | 100 | 100 | 1.75e-05 | 2.51e-05 | max over n = 100: 2.75e-05 |
| box:pan_table | sz | 100 | 100 | 0.00448 | 0.00563 | max over n = 100: 0.00585 |
| box:pan_table | yaw | 100 | 100 | 0.000388 | 0.000798 | max over n = 100: 0.00095 |
| box:counter | cx | 100 | 100 | 2.63e-05 | 4.44e-05 | max over n = 100: 4.73e-05 |
| box:counter | cy | 100 | 100 | 2.47e-06 | 9.39e-06 | max over n = 100: 2.26e-05 |
| box:counter | cz | 100 | 100 | 0.00275 | 0.00377 | max over n = 100: 0.0039 |
| box:counter | sx | 100 | 100 | 5.24e-05 | 8.87e-05 | max over n = 100: 9.43e-05 |
| box:counter | sy | 100 | 100 | 2.72e-05 | 4.19e-05 | max over n = 100: 5.68e-05 |
| box:counter | sz | 100 | 100 | 0.0057 | 0.0077 | max over n = 100: 0.00804 |
| box:counter | yaw | 100 | 100 | 0.000851 | 0.0063 | max over n = 100: 0.00854 |
| box:counter2 | cx | 50 | 50 | 2.91e-05 | 3.42e-05 | max over n = 50: 4.29e-05 |
| box:counter2 | cy | 50 | 50 | 5.76e-07 | 1.88e-06 | max over n = 50: 2.4e-06 |
| box:counter2 | cz | 50 | 50 | 0.00262 | 0.00407 | max over n = 50: 0.0046 |
| box:counter2 | sx | 50 | 50 | 5.82e-05 | 6.73e-05 | max over n = 50: 6.98e-05 |
| box:counter2 | sy | 50 | 50 | 2.08e-05 | 3.24e-05 | max over n = 50: 3.47e-05 |
| box:counter2 | sz | 50 | 50 | 0.00532 | 0.00824 | max over n = 50: 0.00927 |
| box:counter2 | yaw | 50 | 50 | 0.00026 | 0.000913 | max over n = 50: 0.00128 |
| box:table2_top | cx | 50 | 50 | 1.87e-05 | 3.19e-05 | max over n = 50: 5.48e-05 |
| box:table2_top | cy | 50 | 50 | 1.24e-06 | 4.13e-06 | max over n = 50: 5.34e-06 |
| box:table2_top | cz | 50 | 50 | 0.00221 | 0.00281 | max over n = 50: 0.0029 |
| box:table2_top | sx | 50 | 50 | 3.73e-05 | 6.39e-05 | max over n = 50: 0.000109 |
| box:table2_top | sy | 50 | 50 | 1.61e-05 | 2.17e-05 | max over n = 50: 2.34e-05 |
| box:table2_top | sz | 50 | 50 | 0.00448 | 0.00567 | max over n = 50: 0.00585 |
| box:table2_top | yaw | 50 | 50 | 0.00028 | 0.000777 | max over n = 50: 0.000933 |
| box:shelf | cx | 50 | 50 | 4.65e-05 | 0.000667 | max over n = 50: 0.00152 |
| box:shelf | cy | 50 | 50 | 2.41e-06 | 1.52e-05 | max over n = 50: 2.7e-05 |
| box:shelf | cz | 50 | 50 | 0.00282 | 0.00329 | max over n = 50: 0.00331 |
| box:shelf | sx | 50 | 50 | 9.2e-05 | 0.00132 | max over n = 50: 0.00304 |
| box:shelf | sy | 50 | 50 | 2.86e-05 | 3.53e-05 | max over n = 50: 3.95e-05 |
| box:shelf | sz | 50 | 50 | 0.00573 | 0.00669 | max over n = 50: 0.00676 |
| box:shelf | yaw | 50 | 50 | 0.0019 | 0.00561 | max over n = 50: 0.00835 |
| pot:crate | cx | 50 | 50 | 0.000593 | 0.00147 | max over n = 50: 0.00183 |
| pot:crate | cy | 50 | 50 | 0.000115 | 0.00169 | max over n = 50: 0.00482 |
| pot:crate | cz | 50 | 50 | 0.000134 | 0.00019 | max over n = 50: 0.000223 |
| pot:crate | sx | 50 | 50 | 0.0113 | 0.0118 | max over n = 50: 0.0122 |
| pot:crate | sy | 50 | 50 | 0.0152 | 0.0158 | max over n = 50: 0.0183 |
| pot:crate | sz | 50 | 50 | 0.000747 | 0.000845 | max over n = 50: 0.000874 |
| pot:crate | yaw | 50 | 50 | 0.433 | 29.9 | max over n = 50: 44.3 |
| pot:pan_table | cx | 50 | 50 | 3.03e-05 | 3.9e-05 | max over n = 50: 4.33e-05 |
| pot:pan_table | cy | 50 | 50 | 1.45e-06 | 3.68e-06 | max over n = 50: 4.54e-06 |
| pot:pan_table | cz | 50 | 50 | 0.00216 | 0.00272 | max over n = 50: 0.00287 |
| pot:pan_table | sx | 50 | 50 | 6.06e-05 | 7.76e-05 | max over n = 50: 8.62e-05 |
| pot:pan_table | sy | 50 | 50 | 1.87e-05 | 2.49e-05 | max over n = 50: 2.97e-05 |
| pot:pan_table | sz | 50 | 50 | 0.00434 | 0.00549 | max over n = 50: 0.00577 |
| pot:pan_table | yaw | 50 | 50 | 0.000376 | 0.000585 | max over n = 50: 0.000641 |
| pot:counter | cx | 50 | 50 | 2.37e-05 | 3.08e-05 | max over n = 50: 3.19e-05 |
| pot:counter | cy | 50 | 50 | 1.96e-06 | 4.07e-06 | max over n = 50: 5.73e-06 |
| pot:counter | cz | 50 | 50 | 0.00262 | 0.00362 | max over n = 50: 0.0039 |
| pot:counter | sx | 50 | 50 | 4.55e-05 | 5.98e-05 | max over n = 50: 6.37e-05 |
| pot:counter | sy | 50 | 50 | 2.22e-05 | 2.95e-05 | max over n = 50: 3.13e-05 |
| pot:counter | sz | 50 | 50 | 0.00535 | 0.00733 | max over n = 50: 0.0079 |
| pot:counter | yaw | 50 | 50 | 0.000783 | 0.00159 | max over n = 50: 0.00183 |
| tray:crate | cx | 200 | 200 | 0.000118 | 0.000165 | max over n = 200: 0.000194 |
| tray:crate | cy | 200 | 200 | 6.4e-05 | 0.000499 | max over n = 200: 0.000665 |
| tray:crate | cz | 199 | 200 | 0.00354 | 0.00381 | max over n = 199: 0.00387 |
| tray:crate | sx | 200 | 200 | 0.000878 | 0.000951 | max over n = 200: 0.0011 |
| tray:crate | sy | 200 | 200 | 0.000736 | 0.00154 | max over n = 200: 0.00192 |
| tray:crate | sz | 199 | 200 | 0.00627 | 0.00667 | max over n = 199: 0.00685 |
| tray:crate | yaw | 200 | 200 | 0.0179 | 0.3 | max over n = 200: 0.749 |
| tray:pan_table | cx | 200 | 200 | 2.96e-05 | 4.07e-05 | max over n = 200: 4.79e-05 |
| tray:pan_table | cy | 200 | 200 | 1.58e-06 | 4.39e-06 | max over n = 200: 6.39e-06 |
| tray:pan_table | cz | 200 | 200 | 0.00222 | 0.00283 | max over n = 200: 0.0029 |
| tray:pan_table | sx | 200 | 200 | 5.92e-05 | 8.11e-05 | max over n = 200: 9.62e-05 |
| tray:pan_table | sy | 200 | 200 | 1.81e-05 | 2.58e-05 | max over n = 200: 2.99e-05 |
| tray:pan_table | sz | 200 | 200 | 0.00449 | 0.00569 | max over n = 200: 0.00585 |
| tray:pan_table | yaw | 200 | 200 | 0.000357 | 0.000663 | max over n = 200: 0.00127 |
| tray:counter | cx | 200 | 200 | 2.56e-05 | 3.13e-05 | max over n = 200: 3.37e-05 |
| tray:counter | cy | 200 | 200 | 3.29e-06 | 1.23e-05 | max over n = 200: 3.03e-05 |
| tray:counter | cz | 200 | 200 | 0.00272 | 0.00384 | max over n = 200: 0.00404 |
| tray:counter | sx | 200 | 200 | 4.91e-05 | 5.95e-05 | max over n = 200: 6.38e-05 |
| tray:counter | sy | 200 | 200 | 3.03e-05 | 4.64e-05 | max over n = 200: 6.92e-05 |
| tray:counter | sz | 200 | 200 | 0.00559 | 0.00781 | max over n = 200: 0.0082 |
| tray:counter | yaw | 200 | 200 | 0.00127 | 0.00783 | max over n = 200: 0.0112 |
| tray:counter2 | cx | 50 | 50 | 2.86e-05 | 3.22e-05 | max over n = 50: 4.77e-05 |
| tray:counter2 | cy | 50 | 50 | 6.99e-07 | 2.45e-06 | max over n = 50: 2.91e-06 |
| tray:counter2 | cz | 50 | 50 | 0.00243 | 0.00399 | max over n = 50: 0.00456 |
| tray:counter2 | sx | 50 | 50 | 5.69e-05 | 6.11e-05 | max over n = 50: 6.37e-05 |
| tray:counter2 | sy | 50 | 50 | 2.11e-05 | 3.25e-05 | max over n = 50: 3.58e-05 |
| tray:counter2 | sz | 50 | 50 | 0.00493 | 0.00804 | max over n = 50: 0.00918 |
| tray:counter2 | yaw | 50 | 50 | 0.000418 | 0.00116 | max over n = 50: 0.00163 |
| tray:table2_top | cx | 50 | 50 | 1.82e-05 | 2.72e-05 | max over n = 50: 3.44e-05 |
| tray:table2_top | cy | 50 | 50 | 1.24e-06 | 3.34e-06 | max over n = 50: 4.99e-06 |
| tray:table2_top | cz | 50 | 50 | 0.00204 | 0.0028 | max over n = 50: 0.00283 |
| tray:table2_top | sx | 50 | 50 | 3.63e-05 | 5.46e-05 | max over n = 50: 6.87e-05 |
| tray:table2_top | sy | 50 | 50 | 1.55e-05 | 2.33e-05 | max over n = 50: 2.56e-05 |
| tray:table2_top | sz | 50 | 50 | 0.00411 | 0.00565 | max over n = 50: 0.0057 |
| tray:table2_top | yaw | 50 | 50 | 0.000192 | 0.000712 | max over n = 50: 0.000999 |

### zed2i_lab

| key | field | n derived | captures | p50 | p95 | max over n |
|---|---|---|---|---|---|---|
| box:crate | cx | 399 | 400 | 0.0011 | 0.00437 | max over n = 399: 0.0566 |
| box:crate | cy | 399 | 400 | 0.000971 | 0.00218 | max over n = 399: 0.0045 |
| box:crate | cz | 400 | 400 | 0.00255 | 0.00483 | max over n = 400: 0.00602 |
| box:crate | sx | 399 | 400 | 0.00418 | 0.00965 | max over n = 399: 0.118 |
| box:crate | sy | 400 | 400 | 0.00329 | 0.0067 | max over n = 400: 0.00804 |
| box:crate | sz | 400 | 400 | 0.00147 | 0.00544 | max over n = 400: 0.0157 |
| box:crate | yaw | 400 | 400 | 0.272 | 0.844 | max over n = 400: 2.05 |
| box:pan_table | cx | 400 | 400 | 0.0061 | 0.023 | max over n = 400: 0.033 |
| box:pan_table | cy | 400 | 400 | 0.00162 | 0.00491 | max over n = 400: 0.0089 |
| box:pan_table | cz | 400 | 400 | 0.000756 | 0.00246 | max over n = 400: 0.00383 |
| box:pan_table | sx | 400 | 400 | 0.0466 | 0.0912 | max over n = 400: 0.114 |
| box:pan_table | sy | 400 | 400 | 0.0258 | 0.0341 | max over n = 400: 0.049 |
| box:pan_table | sz | 400 | 400 | 0.00212 | 0.00408 | max over n = 400: 0.00791 |
| box:pan_table | yaw | 400 | 400 | 0.506 | 1.71 | max over n = 400: 3.36 |
| box:counter | cx | 400 | 400 | 0.00169 | 0.0214 | max over n = 400: 0.0325 |
| box:counter | cy | 400 | 400 | 0.000754 | 0.00345 | max over n = 400: 0.00882 |
| box:counter | cz | 400 | 400 | 0.00108 | 0.00746 | max over n = 400: 0.0152 |
| box:counter | sx | 400 | 400 | 0.00317 | 0.0706 | max over n = 400: 0.0888 |
| box:counter | sy | 400 | 400 | 0.0024 | 0.00683 | max over n = 400: 0.0279 |
| box:counter | sz | 400 | 400 | 0.00837 | 0.0232 | max over n = 400: 0.0367 |
| box:counter | yaw | 400 | 400 | 0.366 | 1.12 | max over n = 400: 1.96 |
| box:counter2 | cx | 200 | 200 | 0.00187 | 0.00282 | max over n = 200: 0.028 |
| box:counter2 | cy | 200 | 200 | 0.00183 | 0.00291 | max over n = 200: 0.00419 |
| box:counter2 | cz | 200 | 200 | 0.00239 | 0.00615 | max over n = 200: 0.0072 |
| box:counter2 | sx | 200 | 200 | 0.00412 | 0.00573 | max over n = 200: 0.0988 |
| box:counter2 | sy | 200 | 200 | 0.00223 | 0.00728 | max over n = 200: 0.00777 |
| box:counter2 | sz | 200 | 200 | 0.00622 | 0.0128 | max over n = 200: 0.0154 |
| box:counter2 | yaw | 200 | 200 | 0.129 | 0.357 | max over n = 200: 0.982 |
| box:table2_top | cx | 200 | 200 | 0.00923 | 0.0274 | max over n = 200: 0.0327 |
| box:table2_top | cy | 200 | 200 | 0.00235 | 0.00689 | max over n = 200: 0.0104 |
| box:table2_top | cz | 200 | 200 | 0.00164 | 0.00386 | max over n = 200: 0.00432 |
| box:table2_top | sx | 200 | 200 | 0.0633 | 0.0923 | max over n = 200: 0.112 |
| box:table2_top | sy | 200 | 200 | 0.0284 | 0.0392 | max over n = 200: 0.0496 |
| box:table2_top | sz | 200 | 200 | 0.00254 | 0.00736 | max over n = 200: 0.00841 |
| box:table2_top | yaw | 200 | 200 | 0.559 | 2.21 | max over n = 200: 3.2 |
| box:shelf | cx | 200 | 200 | 0.016 | 0.033 | max over n = 200: 0.0431 |
| box:shelf | cy | 200 | 200 | 0.0025 | 0.00733 | max over n = 200: 0.00809 |
| box:shelf | cz | 200 | 200 | 0.00123 | 0.0042 | max over n = 200: 0.00495 |
| box:shelf | sx | 200 | 200 | 0.0533 | 0.0812 | max over n = 200: 0.101 |
| box:shelf | sy | 200 | 200 | 0.0245 | 0.0378 | max over n = 200: 0.0459 |
| box:shelf | sz | 200 | 200 | 0.00291 | 0.00718 | max over n = 200: 0.0145 |
| box:shelf | yaw | 200 | 200 | 2.01 | 7.07 | max over n = 200: 13.8 |
| pot:crate | cx | 0 | 200 | - | - | - |
| pot:crate | cy | 0 | 200 | - | - | - |
| pot:crate | cz | 200 | 200 | 0.00533 | 0.00722 | max over n = 200: 0.00796 |
| pot:crate | sx | 0 | 200 | - | - | - |
| pot:crate | sy | 0 | 200 | - | - | - |
| pot:crate | sz | 200 | 200 | 0.00637 | 0.00901 | max over n = 200: 0.00968 |
| pot:crate | yaw | 186 | 200 | 41.1 | 44.6 | max over n = 186: 44.9 |
| pot:pan_table | cx | 200 | 200 | 0.00479 | 0.0219 | max over n = 200: 0.033 |
| pot:pan_table | cy | 200 | 200 | 0.00165 | 0.00541 | max over n = 200: 0.00814 |
| pot:pan_table | cz | 200 | 200 | 0.00078 | 0.00219 | max over n = 200: 0.0026 |
| pot:pan_table | sx | 200 | 200 | 0.0451 | 0.0902 | max over n = 200: 0.102 |
| pot:pan_table | sy | 200 | 200 | 0.026 | 0.0351 | max over n = 200: 0.048 |
| pot:pan_table | sz | 200 | 200 | 0.00227 | 0.00432 | max over n = 200: 0.00552 |
| pot:pan_table | yaw | 200 | 200 | 0.508 | 1.65 | max over n = 200: 3.36 |
| pot:counter | cx | 200 | 200 | 0.00158 | 0.0179 | max over n = 200: 0.0238 |
| pot:counter | cy | 200 | 200 | 0.000695 | 0.0029 | max over n = 200: 0.00705 |
| pot:counter | cz | 200 | 200 | 0.00145 | 0.0106 | max over n = 200: 0.0156 |
| pot:counter | sx | 200 | 200 | 0.00291 | 0.0725 | max over n = 200: 0.0822 |
| pot:counter | sy | 200 | 200 | 0.00255 | 0.00671 | max over n = 200: 0.0352 |
| pot:counter | sz | 200 | 200 | 0.00732 | 0.0261 | max over n = 200: 0.0349 |
| pot:counter | yaw | 200 | 200 | 0.34 | 1.03 | max over n = 200: 1.52 |
| tray:crate | cx | 117 | 800 | 0.0283 | 0.0647 | max over n = 117: 0.0994 |
| tray:crate | cy | 118 | 800 | 0.0107 | 0.0614 | max over n = 118: 0.0868 |
| tray:crate | cz | 791 | 800 | 0.00953 | 0.0136 | max over n = 791: 0.0157 |
| tray:crate | sx | 175 | 800 | 0.151 | 0.298 | max over n = 175: 0.38 |
| tray:crate | sy | 184 | 800 | 0.0949 | 0.177 | max over n = 184: 0.468 |
| tray:crate | sz | 791 | 800 | 0.0123 | 0.0196 | max over n = 791: 0.0225 |
| tray:crate | yaw | 508 | 800 | 4.15 | 38.6 | max over n = 508: 44.9 |
| tray:pan_table | cx | 800 | 800 | 0.00562 | 0.0229 | max over n = 800: 0.033 |
| tray:pan_table | cy | 800 | 800 | 0.00182 | 0.00576 | max over n = 800: 0.0108 |
| tray:pan_table | cz | 800 | 800 | 0.000772 | 0.00237 | max over n = 800: 0.00365 |
| tray:pan_table | sx | 800 | 800 | 0.0446 | 0.0903 | max over n = 800: 0.115 |
| tray:pan_table | sy | 800 | 800 | 0.0256 | 0.0355 | max over n = 800: 0.0506 |
| tray:pan_table | sz | 800 | 800 | 0.00229 | 0.00451 | max over n = 800: 0.007 |
| tray:pan_table | yaw | 800 | 800 | 0.546 | 1.76 | max over n = 800: 3.41 |
| tray:counter | cx | 800 | 800 | 0.00149 | 0.0214 | max over n = 800: 0.0327 |
| tray:counter | cy | 800 | 800 | 0.000692 | 0.00429 | max over n = 800: 0.00881 |
| tray:counter | cz | 800 | 800 | 0.000778 | 0.0123 | max over n = 800: 0.0165 |
| tray:counter | sx | 800 | 800 | 0.00288 | 0.0692 | max over n = 800: 0.0849 |
| tray:counter | sy | 800 | 800 | 0.00252 | 0.00674 | max over n = 800: 0.0329 |
| tray:counter | sz | 800 | 800 | 0.00769 | 0.0316 | max over n = 800: 0.0384 |
| tray:counter | yaw | 800 | 800 | 0.366 | 0.854 | max over n = 800: 1.66 |
| tray:counter2 | cx | 200 | 200 | 0.00196 | 0.0028 | max over n = 200: 0.0282 |
| tray:counter2 | cy | 200 | 200 | 0.00161 | 0.00282 | max over n = 200: 0.00426 |
| tray:counter2 | cz | 200 | 200 | 0.00234 | 0.00625 | max over n = 200: 0.0185 |
| tray:counter2 | sx | 200 | 200 | 0.00412 | 0.00574 | max over n = 200: 0.0803 |
| tray:counter2 | sy | 200 | 200 | 0.00226 | 0.00738 | max over n = 200: 0.00804 |
| tray:counter2 | sz | 200 | 200 | 0.00607 | 0.0133 | max over n = 200: 0.0369 |
| tray:counter2 | yaw | 200 | 200 | 0.128 | 0.395 | max over n = 200: 1.02 |
| tray:table2_top | cx | 200 | 200 | 0.0105 | 0.0298 | max over n = 200: 0.0358 |
| tray:table2_top | cy | 200 | 200 | 0.00194 | 0.00604 | max over n = 200: 0.0079 |
| tray:table2_top | cz | 200 | 200 | 0.00144 | 0.0038 | max over n = 200: 0.00433 |
| tray:table2_top | sx | 200 | 200 | 0.064 | 0.0947 | max over n = 200: 0.113 |
| tray:table2_top | sy | 200 | 200 | 0.0276 | 0.0403 | max over n = 200: 0.0543 |
| tray:table2_top | sz | 200 | 200 | 0.00231 | 0.00713 | max over n = 200: 0.00839 |
| tray:table2_top | yaw | 200 | 200 | 0.431 | 1.98 | max over n = 200: 3.46 |
