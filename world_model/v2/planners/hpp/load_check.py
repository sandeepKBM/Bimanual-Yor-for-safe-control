"""load_check.py -- STANDALONE (no repo imports; runs in the HPP env, planners.hpp.HPP_PYTHON): load the exported URDF + SRDF into a pyhpp Device
and print one JSON line.

    HPP_PYTHON load_check.py <abs robot.urdf> <abs robot.srdf>
-> {"config_size": int, "n_joints": int (planar root + movable joints, 'universe' not counted), "joint_names": [...], "grippers": [...],
   "n_geometry_objects": int}
Paths must be absolute (the loader reads a relative path as a directory)."""
import json
import sys

import pinocchio
from pyhpp.manipulation import Device
from pyhpp.manipulation.urdf import loadModel

urdf, srdf = sys.argv[1], sys.argv[2]
d = Device("check")
loadModel(d, 0, "robot", "planar", urdf, srdf, pinocchio.SE3.Identity())
names = [n for n in d.getJointNames() if n != "universe"]
print(json.dumps(dict(config_size=int(d.configSize()), n_joints=len(names), joint_names=names,
                      grippers=sorted(str(e.key()) for e in d.grippers()), n_geometry_objects=len(d.geomModel().geometryObjects))))
