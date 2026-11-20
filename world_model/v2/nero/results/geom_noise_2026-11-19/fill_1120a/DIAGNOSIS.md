# Why the 11-19 depth box fit never observes most bookcase-board fields (11-20, M7)

Evidence: `DIAGNOSIS_faces_clean.txt` (worlds 0, 5, 12, clean; `diagnose_faces.py`): per board and camera, the number of the board's points on each of its six faces, and the `measure_box` face list.

Cause: geometry of the bookcase, not a mapping bug and not the yaw fold.  `measure_box` observes a size / centre only from BOTH opposite faces of a family.
- Interior boards (l1_base, mid, top; 1.10 x 0.45 x 0.02): the x- (back) end abuts the back board and the y faces abut the side boards, so no camera sees them (world 0 l1_base: faces on x+ 717/1788/1532 points, x- 0, y+ 2 / 0; mid: x+ 1022/3681/3144, y 9 / 8).  Only the top plane and the 2 cm front (x+) strip are seen: `x-pair: one face only; y-pair: none`.
- Floor board / plinth (0.30 wide, free on both y sides): both y faces are seen (sy observed), but the x- end abuts the back board: x-pair one face only, so cx, cy, sx are unobserved.
- Side boards: both y planes seen, x- end hidden against the back board.  Back board: both x planes seen; its y pair only sometimes (cx 17/50).
- Bottoms: sz / cz need `support_top_z`; the 11-19 study passed it only for the crate.  Counter (a 0.06 slab on legs) has no support to pass: cz / sz 0/50.
- room_back sees none of the boards (the back board hides them), so each board is seen by three cameras at most, none from the back.
- zed2i_lab (sigma_z 1.0-1.7 cm vs 2 cm boards): the 2 cm front strips fail the face-width test, so even the board yaw is lost (11-19: l1_floor yaw 1/200).

Fix (adapters/geom_probe_run.measure_scene): shared bookcase yaw, refit of every board in that frame, back / side / front PLANES (measured), and the rigid-assembly contacts C1-C11 listed in that file (MODEL).  Error table = max over n of the study (`ERRORS_FILL.md`).
