"""cameras.py -- the one camera model: the two ZED cameras and the two wrist cameras.  Pure data (numpy only, no imports from
this repo), SIMULATION ONLY.

  ZED_NAV   the real YOR navigation ZED (YOR/robot/zed_pub_node.py).
  ZED_HEAD  the proposed head / mast ZED, used by every head or torso camera in carry and house code.
  WRIST_L / WRIST_R  the YOR wrist cameras `left_arm_egocentric` / `right_arm_egocentric`.

Frames.  `pos` is in the frame of `mount_body`:
  'base'  the robot (base) frame: x forward, y left, z up, origin on the floor under the base, at lift 0 for cameras that ride the lift.
  'lift'  the same robot frame at lift 0; the camera rides the lift (z = pos z + lift height).
  'tray'  the tray frame of a rigid bimanual grasp (the pose is the same for every carry pose).
Orientation is `pitch_deg` (camera looks along robot +x, pitched down, image right = robot -y) or, when `xyaxes` is set, the
MuJoCo `<camera xyaxes>` pair (camera x and y axes in the mount frame).  `rot()` returns the camera-to-mount rotation
(columns = camera x, y, z axes; the camera looks along -z).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    name: str
    mount_body: str            # 'base' | 'lift' | 'tray'
    pos: tuple                 # in the mount_body frame [m]
    fovy_deg: float            # vertical field of view [deg] (MuJoCo convention)
    baseline_m: float          # stereo baseline [m] (virtual for the wrist cameras)
    tag: str                   # MEASURED / MODEL / ASSUMED, as used in the bounds rule
    source: str                # where the numbers come from
    pitch_deg: float | None = None
    xyaxes: tuple | None = None

    def rot(self):
        """camera-to-mount rotation, columns = camera x (image right), y (image up), z (backwards) axes."""
        if self.xyaxes is not None:
            x = np.array(self.xyaxes[:3], float)
            x /= np.linalg.norm(x)
            y = np.array(self.xyaxes[3:], float)
            y -= (y @ x) * x
            y /= np.linalg.norm(y)
            return np.stack([x, y, np.cross(x, y)], 1)
        p = np.deg2rad(self.pitch_deg)
        fwd = np.array([np.cos(p), 0.0, -np.sin(p)])
        right = np.array([0.0, -1.0, 0.0])
        return np.stack([right, np.cross(right, fwd), -fwd], 1)

    def record(self):
        return dict(name=self.name, mount_body=self.mount_body, pos=list(self.pos), pitch_deg=self.pitch_deg,
                    xyaxes=None if self.xyaxes is None else list(self.xyaxes), fovy_deg=self.fovy_deg,
                    baseline_m=self.baseline_m, tag=self.tag, source=self.source)


# The real YOR navigation ZED.  Extrinsic Twb = Twc @ Tcb @ Tcb_t @ Tcb_2 in YOR/robot/zed_pub_node.py: Tcb = rotation about x
# by 23.8 deg, Tcb_t = translation (0.0603, 0, 0.2143), Tcb_2 = axis swap.  The sim reads it as: 0.2143 m forward and 0.0603 m
# to the left of the base origin (y -0.20955 is the lift-column centreline), pitched down 23.8 deg.
ZED_NAV = CameraSpec(
    name="zed_nav", mount_body="base", pos=(0.2143, -0.209550 + 0.0603, 0.25), pitch_deg=23.8, fovy_deg=70.0, baseline_m=0.12,
    tag="MODEL pitch 23.8 deg and offsets (0.2143, 0.0603) from YOR/robot/zed_pub_node.py; USER 2026-12-03 (approved, \"within arm "
        "operational limits\"): height 0.25 m, fovy 70 (ZED nominal vertical FOV), baseline 0.12 m (ZED 2 nominal)",
    source="YOR/robot/zed_pub_node.py (Twb = Twc @ Tcb @ Tcb_t @ Tcb_2); scenes/ZED_CAMERA.md; scripts/zed_camera.py")

# The proposed head / mast ZED: robot frame (0.05, -0.20955, 1.15) at lift 0 (over the lift column, 0.05 m ahead of it), rides the
# lift; pitched down 36.3 deg.
ZED_HEAD = CameraSpec(
    name="zed_head", mount_body="lift", pos=(0.05, -0.209550, 1.15), pitch_deg=36.3, fovy_deg=70.0, baseline_m=0.12,
    tag="ASSUMED proposed mount, confirm on hardware (position, pitch 36.3 deg, baseline 0.12 m = ZED 2 nominal); fovy 70 = ZED "
        "nominal vertical FOV (datasheet default)",
    source="backends/house/perception_bridge.py HEAD_NEW_POS_LIFT0; backends/house/zed_demo/rig.py; scripts/zed_camera.py ZED_FOVY_DEG")

# YOR wrist cameras (piper_{left,right}.xml <camera name="egocentric" fovy="53.1">), pose in the tray frame of the rigid grasp
# (forward kinematics of the front / mid_mid carry pose, YOR/robot/yor-description/robot-welded-base-and-lift.mjcf).
# Depth is not documented for these cameras; the 0.06 m baseline is a virtual stereo (ASSUMED).
_WRIST_SRC = ("YOR wrist camera 'egocentric' (YOR/robot/yor-description); pose = forward kinematics of the front mid_mid carry "
              "pose in the tray frame; depth is NOT documented, baseline 0.06 m is a virtual stereo")
WRIST_L = CameraSpec(
    name="wrist_l", mount_body="tray", pos=(-0.123004, 0.088512, 0.014978), fovy_deg=53.1, baseline_m=0.06,
    xyaxes=(-0.000011, -0.000804, -1.0, -0.258800, -0.965931, 0.000780),
    tag="MODEL pose and fovy 53.1 (YOR MJCF); ASSUMED depth capability and baseline 0.06 m", source=_WRIST_SRC)
WRIST_R = CameraSpec(
    name="wrist_r", mount_body="tray", pos=(-0.123000, -0.088500, -0.014972), fovy_deg=53.1, baseline_m=0.06,
    xyaxes=(0.0, 0.000796, 1.0, -0.258819, 0.965926, -0.000769),
    tag="MODEL pose and fovy 53.1 (YOR MJCF); ASSUMED depth capability and baseline 0.06 m", source=_WRIST_SRC)

CAMERAS = {c.name: c for c in (ZED_NAV, ZED_HEAD, WRIST_L, WRIST_R)}

# Lift_Top body (scenes/scene_yor_canonical.xml, `home` keyframe, lift 0): position in the robot frame and a 180 deg yaw about z.
# For code that places a camera in the Lift_Top frame (scripts/zed_camera.py, perception/carry/plan_images.py).
LIFT_TOP_HOME_POS_ROBOT = (-0.0001, -0.20955, 0.6142)   # MODEL: Lift_Top xpos at the home keyframe


def get(name):
    return CAMERAS[name]


def lift_top_local_pos(spec=ZED_HEAD):
    """position of a 'lift'-mounted camera in Lift_Top's local frame (Lift_Top is yawed 180 deg to the robot frame)."""
    d = np.asarray(spec.pos, float) - np.asarray(LIFT_TOP_HOME_POS_ROBOT, float)
    return (float(-d[0]), float(-d[1]), float(d[2]))
