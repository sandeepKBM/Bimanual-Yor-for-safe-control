# HPP environment (the `hpp` planner)

HPP (Humanoid Path Planner, LAAS-CNRS, BSD licence) runs in its own conda env. The main env `mujoco_ur5e` is not changed. Repo code
calls HPP through a subprocess (`world_model/v2/planners/hpp/`, `HPP_PYTHON`).

## The env
- Path: `/data/local/ss5772/envs/hpp` (westeros local disk; Slurm nodes cannot read it). Package cache: `/data/local/ss5772/conda_pkgs`.
- Versions: hpp-python, hpp-manipulation, hpp-core, hpp-constraints 7.0.0; pinocchio 3.9.0; coal 3.0.2; Python 3.14.
- Python bindings: the `pyhpp` package (`pyhpp.manipulation`, `pyhpp.core`, `pyhpp.constraints`, `pyhpp.pinocchio`).

Create it (downloads about 282 MB from conda-forge):

    CONDA_PKGS_DIRS=/data/local/ss5772/conda_pkgs /common/users/ss5772/miniforge3/bin/mamba create -y \
      -p /data/local/ss5772/envs/hpp -c conda-forge --override-channels \
      hpp-python hpp-manipulation-urdf pinocchio coal numpy

Check it:

    /data/local/ss5772/envs/hpp/bin/python -c "import pinocchio, pyhpp.manipulation; print(pinocchio.__version__)"

## Settings that pyhpp does not set for you
- Config validation is empty by default: add `CollisionValidation` and `JointBoundValidation` to the problem.
- Set `errorThreshold` and `maxIterProjection` on the problem explicitly; they start uninitialised.
- The default path validation step let paths go up to 2 cm into obstacles: use `DiscretizedCollisionAndJointBound(device, 0.005)`.
- Graph `errorThreshold` must be at least 1e-3 when a placement constraint is used (the placement leaves about 1e-4).
- Factory loop edges have weight 0: set the weight of the loop edges the planner must use to 1.
- SRDF quaternions are `w x y z`. Contact-surface triangle winding decides which side is up.
- `TransitionPlanner.planPath` needs at least two goal rows and a finite `maxIterations` or `timeOut`.
- `GraphRandomShortcut(p).optimize(path)`, not a call.
- `setSecurityMarginBetween` held for single configurations but not along planned paths in the 11-27 spike. The planner grows the
  obstacles by the margin instead and the checker judges the final path.
- `Problem.isConfigValid` is stateful (11-28, exact and fast scenes alike): right after a call that returned valid, a config that penetrates a
  pair by a few mm (measured: crate vs the real support, 2.5 mm) is reported valid; after a call on a deeply colliding config the same config is
  reported invalid. Judge a final path by pure coal distances (the server's `Stats`), not by `isConfigValid` alone: the server refuses a part
  (`stats_violation`) when a sampled grown-pair clearance is below the margin or any other sampled pair penetrates.
- Collision cost (11-28): 16,000 pairs and 27 ms per call on the P2 scene with BVH robot meshes and 23 pieces per grown box. One coal `Box`
  per obstacle with `setSweptSphereRadius(margin)` (the exact Minkowski sum; coal's box-vs-convex and box-vs-box solvers honour it) and the
  robot meshes as coal `Convex` (`buildConvexRepresentation`, then assign `geometry.convex`) give 2,000 pairs and 2 ms. The problem.json key
  `fast` selects them (`planners/hpp/server.py` `speedups`); `tests/sim/test_hpp_fast_equiv.py` is the equivalence gate.
- Never lock a joint by equal joint bounds when the planner must sample (11-28). The shooter draws a planar or freeflyer rotation ignoring
  the bounds, so no sample is in bounds and no RRT extension succeeds (measured: 2 nodes after 60 s on a scene where 305 of 400 random arm
  configs were valid). With the base locked that way, P1 and P3 solved only when the direct start-goal line was free (2 nodes each
  time). Load a locked base or crate as an `anchor` at its pose instead (`Ctx` does: the part's config drops those entries; `Ctx.cq`
  and `Ctx.full` convert).
- A `pyhpp.manipulation.Problem` refuses to plan without a constraint graph ("No graph in the problem"). For a part with no grasp and a
  fixed crate the server uses `core.Problem`, `core.BiRRTPlanner` and `core.RandomShortcut`.
- HPP's full grasp graph (free, pre-grasp, grasp states) found no path from free arms to both claws on the crate in 120 s (11-28, world 3).
  The server's grasp mode plans the reach to the pre-grasp pose as a free-arm part and solves the last 4 cm leg as a straight Cartesian line
  (damped least squares on each arm); when the straight leg fails, the leg is planned from a solved pre-grasp config (bent leg).
- Base poses at the grasp and the shelf: `build_problem(..., base_solve="free")` (default) solves the base with the arms from
  `BASE_GUESS` guesses around the crate; `base_solve="locked"` gives the 11-28 behaviour (base drawn near the nominal pose and held).
- The adapter's cache key (`hpp_planner.content_key`) covers the problem files, the bytes of `server.py` (it imports no
  repo module) and the HPP env's package versions (`hpp_planner.env_versions`, from its conda-meta).

## The 11-27 spike
Toy robot (planar base, two 6-joint arms, one box, two tables, one obstacle): files and results in
`/common/home/ss5772/.tmp/claude-1905239669/hpp_spike/` (scratch; `spike2.py` is the phased run). Run, from that folder:

    OMP_NUM_THREADS=1 /data/local/ss5772/envs/hpp/bin/python spike2.py

MEASURED there (one toy scene, host load about 22 on 4 cores): left- vs right-hand box pose residual max 0.36 mm / 0.46 mrad
(16 paths, n = 200 each); a single-plan two-hand carry found nothing in 420 s (0 of 5); split into grasp, carry and release, each
part solved (grasp 17 s, carry 2-16 s over 3 seeds, release 54 s).
