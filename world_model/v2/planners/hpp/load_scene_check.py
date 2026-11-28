"""load_scene_check.py -- STANDALONE (no repo imports; runs in the HPP env, planners.hpp.HPP_PYTHON): load robot + env + crate (the files of
backends/hpp_scene.export_world) into ONE pyhpp Device, build a ConstraintGraphFactory graph with grippers [robot/left_claw, robot/right_claw] and
handles [crate/tab_left, crate/tab_right] (the single state "both grasped": left claw on tab_left, right claw on tab_right; no other pairing exists in
the graph) and judge the START configuration (robot start + crate start pose).

    HPP_PYTHON load_scene_check.py <abs problem.json> [crate_env_margin]
problem.json keys: robot_urdf robot_srdf env_urdf env_srdf crate_urdf crate_srdf (absolute), q_robot (nq robot), crate_pose (7: xyz + quaternion
  xyzw),
goal_crate_pose (7), lift_idx ([i1, i2] in the robot q), env_contacts, grow_m.
-> one JSON line: dict(config_size, valid (collision + joint bounds), report, state, residual_max (inf-norm of the both-grasped state's constraint
  error
at the start config), residual_norm, applied_ok / applied_residual (after applyStateConstraints, the projection), crate_env_collision (see below),
  grippers, handles).

Lift: lift_1 and lift_2 (the MuJoCo model couples them, the URDF does not) are LOCKED at the start value by zero-width joint bounds (not a
  numerical constraint).
Planar root q = (x, y, cos, sin).

Crate vs the GROWN environment: the supports are grown by grow_m (hpp_scene), the crate rests on the REAL support top, so the crate penetrates the
  grown
support it rests on by up to grow_m.  The crate-vs-support pairs (the contact geoms named in env_contacts) are therefore REMOVED from the collision
  pairs of the
Device and judged separately: coal distance from every crate geometry to the REAL support box (the grown box shrunk by grow_m, the floor is not
  grown);
`crate_support_min_dist` = the minimum (m, must be >= 0).  Every other crate-env pair and every robot pair stays in the validation as built.
"""
import json
import sys

import coal
import numpy as np
import pinocchio
from pyhpp.manipulation import Device, Problem, Graph
from pyhpp.manipulation.urdf import loadModel
from pyhpp.manipulation.constraint_graph_factory import ConstraintGraphFactory, Rule

P = json.load(open(sys.argv[1]))
GR = ["robot/left_claw", "robot/right_claw"]
HD = ["crate/tab_left", "crate/tab_right"]

d = Device("scene")
I = pinocchio.SE3.Identity()
loadModel(d, 0, "robot", "planar", P["robot_urdf"], P["robot_srdf"], I)
loadModel(d, 0, "crate", "freeflyer", P["crate_urdf"], P["crate_srdf"], I)
loadModel(d, 0, "env", "anchor", P["env_urdf"], P["env_srdf"], I)
d.setJointBounds("robot/root_joint", [-6.0, 6.0, -6.0, 6.0, -1.01, 1.01, -1.01, 1.01])
d.setJointBounds("crate/root_joint", [-6.0, 6.0, -6.0, 6.0, 0.0, 3.0] + [-1.01, 1.01] * 4)
q = np.array(list(P["q_robot"]) + list(P["crate_pose"]), float)
for jn in ("robot/lift_1", "robot/lift_2"):
    v = float(q[P["lift_idx"][0 if jn.endswith("1") else 1]])
    d.setJointBounds(jn, [v, v])
assert d.configSize() == len(q), (d.configSize(), len(q))

gm = d.geomModel()
GROW = float(P["grow_m"])
sup_names = ["env/" + n[:-4] + "_0" for n in P["env_contacts"]]
idx = {o.name: i for i, o in enumerate(gm.geometryObjects)}
crate_ids = [i for n, i in idx.items() if n.startswith("crate/")]
sup_ids = [idx[n] for n in sup_names]
for i in crate_ids:
    for j in sup_ids:
        if gm.existCollisionPair(pinocchio.CollisionPair(min(i, j), max(i, j))):
            gm.removeCollisionPair(pinocchio.CollisionPair(min(i, j), max(i, j)))

p = Problem(d)
p.addConfigValidation("CollisionValidation")
p.addConfigValidation("JointBoundValidation")
p.errorThreshold = 1e-3
p.maxIterProjection = 60
g = Graph("g", d, p)
g.maxIterations(60)
g.errorThreshold(1e-3)
f = ConstraintGraphFactory(g)
f.setGrippers(GR)
f.setObjects(["crate"], [HD], [["crate/bottom"]])
f.environmentContacts(["env/" + n for n in P["env_contacts"]])
f.setRules([Rule(GR, HD, True)])
f.generate()
g.initialize()
p.constraintGraph(g)

state_names = list(g.getStateNames())
both = g.getState(state_names[0])
ok, rep = p.isConfigValid(q)
err = g.getConfigErrorForState(both, q)
err_v = np.asarray(err[0] if isinstance(err, tuple) else err, float)
ok2, q2, e2 = g.applyStateConstraints(both, q)
pm, pd, gd = d.model(), d.data(), d.geomData()
pinocchio.forwardKinematics(pm, pd, q)
pinocchio.updateGeometryPlacements(pm, pd, gm, gd, q)
req, res = coal.DistanceRequest(), coal.DistanceResult()
dmin = np.inf
for j in sup_ids:
    half = np.asarray(gm.geometryObjects[j].geometry.halfSide) - (0.0 if gm.geometryObjects[j].name == "env/floor_0" else GROW)
    Tj = gd.oMg[j]
    for i in crate_ids:
        Ti = gd.oMg[i]
        res.clear()
        coal.distance(gm.geometryObjects[i].geometry, coal.Transform3s(Ti.rotation, Ti.translation), coal.Box(*(2 * half)),
                coal.Transform3s(Tj.rotation, Tj.translation), req, res)
        dmin = min(dmin, float(res.min_distance))
print(json.dumps(dict(crate_support_min_dist=dmin, config_size=int(d.configSize()), valid=bool(ok), report=str(rep)[:300], state=state_names,
        residual_max=float(np.abs(err_v).max()),
                      residual_norm=float(np.linalg.norm(err_v)), applied_ok=bool(ok2),
                      applied_residual=float(e2) if np.isscalar(e2) else float(np.linalg.norm(e2)),
                      grippers=sorted(str(k) for k in d.grippers().keys()) if hasattr(d.grippers(), "keys") else [str(e.key()) for e in d.grippers()],
                      handles=sorted(str(k) for k in d.handles().keys()) if hasattr(d.handles(), "keys") else [])))
