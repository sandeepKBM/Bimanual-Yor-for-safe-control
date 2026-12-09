"""teleop/ghost.py -- operator-intent ghost ("arm shadow").  SIMULATION ONLY.

Draws a translucent copy of the robot where it WOULD be if the operator's RAW command were executed, next to the physical robot,
which executes the shield-filtered command.  The filter is teleop/shield.py (base-twist QP + tray-jog / lift governor); the arms run the
unmodified FL-MPC in both cases.  This module only reads; it never writes the sim's MjModel / MjData and never enters physics, contacts or
control.

Prediction (every tick, re-synced to the measured state, so nothing accumulates):
  From the current base pose / twist, roll the base model (base.BaseSim.advance: the sim's own slew-limited integrator) forward for
  H seconds twice: once under the operator's command u_op, once under the shield's u_safe, each held constant (zero-order hold: "if the
  operator kept the stick here").  The ghost is the physical pose composed with the difference of the two rollouts:
        ghost = pose (+) [ p_safe(H)^-1 (+) p_raw(H) ]
  So if the shield passes the command, u_op = u_safe and the ghost sits exactly on the robot (it is hidden below SHOW_POS / SHOW_ANG).
  If the shield changes it, the ghost moves away by the requested-minus-permitted motion over H.
  Lift: the same rule with the sim's lift rate model (LIFT_V_MAX, LIFT_A_HW, [0, H_MAX]).
  Arms (live only): the tray-frame jog is integrated under both commands with ObjectFrame's own clamps, the two hand targets go through
  the same damped-least-squares IK as ObjectFrame.solve (private scratch MjData), and the ghost arm joints are q_phys + (q_raw - q_safe).
  The display is first-order smoothed (TAU) so it eases back onto the robot when the input stops.

Base arrows: requested base motion over H (u_op, thin) and permitted base motion over H (u_safe, thick; the shield QP's output this tick),
coloured by the magnitude colour C(n) (see the magnitude block above) -- no longer orange / green.  The green arrow is the command the shield admitted under its model for this tick, not a
guarantee over the horizon.  Nothing else is drawn as a recovery direction.

Motion magnitudes (display only): per channel (base_t, base_r, lift, arm_l, arm_r, tray) the predicted displacement over H under the
requested (u_op) and the permitted (u_safe) command, divided by a fixed MODEL reference (the model's own maximum displacement over H under
the full command), clamped to [0, 1] and first-order smoothed with a frame-rate-independent filter (VIZ_TAU).  Colour = continuous Oklab
interpolation over VIZ_STOPS.  Arrows are drawn per channel and command whenever its smoothed magnitude exceeds VIZ_DRAW_MIN, independent
of the ghost's visibility.  Magnitudes snap to 0 (no decay) when the command is not live (disarmed, latched, watchdog, shield off,
autonomous phases).  Nothing here touches u_op, u_safe, the telemetry of the shield or the sim.

Display constants (H, TAU, VIZ_*, the show thresholds) are display choices, not safety bounds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from world_model.v2.robots.yor_base.house.teleop import base as BS

TICK = 0.02
H_LOOK = 0.8              # display look-ahead [s] (a display choice)
TAU = 0.15                # display smoothing [s]
SHOW_POS = 0.01           # ghost hidden while it is within 1 cm ...
SHOW_ANG = math.radians(1.0)   # ... and 1 deg (and 0.02 rad on every arm joint) of the robot
FULL_POS = 0.05           # full opacity from 5 cm / 5 deg of separation
INTERV_ON = 0.02          # same "shield active" threshold as the HUDs (|du| / V_STICK)
AUX_ON = 0.005            # jog / lift governor active
LIFT_V_MAX, LIFT_A_HW, LIFT_H_MAX = 0.12, 1.5, 0.416   # = teleop/sim.py LIFT_V_MAX, LIFT_A_HW and scene.H_MAX

JOG_V_MAX, JOG_W_MAX = 0.08, 0.15     # = teleop/shield.py ShieldCfg.jog_v_max / jog_w_max (tray jog full-scale; tests assert equality)

# ---- motion-magnitude visualisation (display only)
VIZ_TAU = 0.20                         # magnitude smoothing time constant [s] (display choice; server --viz-tau)
VIZ_CHANNELS = ("base_t", "base_r", "lift", "arm_l", "arm_r", "tray")
VIZ_STOPS = ("#2f6bff", "#d94fe0", "#ffe45c")   # low -> high, evenly spaced in n, interpolated in Oklab (blue -> magenta -> yellow)
VIZ_DRAW_MIN = 0.02                    # ASSUMED display choice: arrows are drawn above this smoothed normalized magnitude
ARM_LEVER_DEFAULT = 0.30               # ASSUMED display choice: hand lever arm about the tray frame [m] when no ObjectFrame is given
ARM_ARROW_SCALE = 4.0                  # ASSUMED display choice: hand arrow length = predicted hand displacement x 4 (so 6 cm shows as 24 cm)
LIFT_ARROW_SCALE = 4.0                 # ASSUMED display choice: lift arrow length = predicted lift displacement x 4
LIFT_ARROW_Z0 = 0.90                   # ASSUMED display choice: world z [m] of the lift arrow tail
ARC_RADIUS = 0.55                      # ASSUMED display choice: radius [m] of the base-rotation arc (permitted; requested is 8 % larger)
ARC_SEGS = 6                           # max connector segments per arc
ARROW_W_REQ, ARROW_W_PERM = 0.012, 0.030   # shaft radius [m]: requested thin, permitted thick
ARROW_A_REQ, ARROW_A_PERM = 0.45, 0.95     # alpha: requested lower, permitted opaque
RGBA_OK = (0.25, 0.80, 1.00)      # cyan: shield passes / small residual
RGBA_WARN = (1.00, 0.55, 0.10)    # orange: shield is intervening
ALPHA_MAX = 0.38
ARROW_REQ = (1.00, 0.50, 0.08, 0.95)
ARROW_OK = (0.15, 0.95, 0.35, 0.95)
Z_ARROW_CHASE = 1.45     # arrows above the robot in the chase / top views (at floor level the base hides them)
Z_ARROW_EGO = 0.02       # on the floor in the head-camera view


# ------------------------------------------------------------------------------------------------------------------ SE(2)
def se2_compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], BS.wrap(a[2] + b[2])])


def se2_inv(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([-(c * a[0] + s * a[1]), s * a[0] - c * a[1], -a[2]])


def rollout(v0, u, H=H_LOOK, dt=TICK, a_hw=BS.A_HW):
    """base pose after H s of command u from twist v0, in the START body frame (start pose = origin)."""
    b = BS.BaseSim(0.0, 0.0, 0.0, v=np.asarray(v0, float).copy())
    for _ in range(max(1, int(round(H / dt)))):
        b.advance(u, dt, a_hw)
    return np.array([b.x, b.y, b.yaw])


def lift_rollout(h, lv, u, H=H_LOOK, dt=TICK):
    for _ in range(max(1, int(round(H / dt)))):
        lv = float(np.clip(lv + np.clip(u - lv, -LIFT_A_HW * dt, LIFT_A_HW * dt), -LIFT_V_MAX, LIFT_V_MAX))
        h = float(np.clip(h + lv * dt, 0.0, LIFT_H_MAX))
    return h


# ------------------------------------------------------------------------------------------------------------------ colour (Oklab)
def _srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c):
    c = np.clip(np.asarray(c, float), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
_M2I = np.array([[1.0, 0.3963377774, 0.2158037573], [1.0, -0.1055613458, -0.0638541728], [1.0, -0.0894841775, -1.2914855480]])
_M1I = np.array([[4.0767416621, -3.3077115913, 0.2309699292], [-1.2684380046, 2.6097574011, -0.3413193965], [-0.0041960863, -0.7034186147, 1.7076147010]])


def hex_to_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def rgb_to_hex(c):
    return "#" + "".join(f"{int(round(float(x) * 255)):02x}" for x in np.clip(c, 0, 1))


def srgb_to_oklab(rgb):
    """sRGB in [0, 1] (3,) -> Oklab (L, a, b)."""
    return _M2 @ np.cbrt(_M1 @ _srgb_to_lin(rgb))


def oklab_to_srgb(lab):
    return _lin_to_srgb(_M1I @ (_M2I @ np.asarray(lab, float)) ** 3)


_STOP_LAB = {}


def viz_oklab(n, stops=VIZ_STOPS):
    """continuous piecewise-linear path through the stops in Oklab (stops evenly spaced in n); n clamped to [0, 1]."""
    labs = _STOP_LAB.get(stops)
    if labs is None:
        labs = _STOP_LAB[stops] = np.array([srgb_to_oklab(hex_to_rgb(h)) for h in stops])
    x = float(np.clip(n, 0.0, 1.0)) * (len(labs) - 1)
    i = min(int(x), len(labs) - 2)
    return labs[i] + (x - i) * (labs[i + 1] - labs[i])


def viz_color(n, stops=VIZ_STOPS):
    """C(n): sRGB floats (3,) in [0, 1].  The same n gives the same colour in every view."""
    return oklab_to_srgb(viz_oklab(n, stops))


# ------------------------------------------------------------------------------------------------------------------ reference magnitudes
def base_refs(H=H_LOOK, dt=TICK, a_hw=BS.A_HW):
    """max displacement over H of the base under the full-stick twist, from a start already at full speed (the sim's own slew model)."""
    vs = np.asarray(BS.V_STICK, float)
    ut = np.array([vs[0], vs[1], 0.0])
    ur = np.array([0.0, 0.0, vs[2]])
    rt = rollout(ut, ut, H, dt, a_hw)       # MODEL: ||p(H)|| of BaseSim.advance, start v = u = (V_STICK x, V_STICK y, 0)
    rr = rollout(ur, ur, H, dt, a_hw)       # MODEL: |yaw(H)| of BaseSim.advance, start v = u = (0, 0, V_STICK wz)
    return float(np.hypot(rt[0], rt[1])), abs(float(rr[2]))


def lift_ref(H=H_LOOK, dt=TICK):
    """max lift displacement over H under full command from full speed, mid-range so the [0, H_MAX] clamp is not active."""
    h0 = 0.5 * LIFT_H_MAX
    return abs(lift_rollout(h0, LIFT_V_MAX, LIFT_V_MAX, H, dt) - h0)       # MODEL: lift_rollout under u = v = LIFT_V_MAX


def arm_refs(r_lever=None, H=H_LOOK, jog_v=JOG_V_MAX, jog_w=JOG_W_MAX):
    """reference hand / tray displacement over H under the full jog (ObjectFrame jog limits x H).  r_lever = max |hand - G0| [m]."""
    r = ARM_LEVER_DEFAULT if r_lever is None else float(r_lever)
    src_r = "ASSUMED display choice: lever arm 0.30 m" if r_lever is None else f"MODEL lever arm {r:.3f} m = max |hand0 - G0p|"
    rot = jog_w * H                                                       # MODEL jog_w_max * H
    t_hand = jog_v * H + 2.0 * r * math.sin(0.5 * rot)                    # MODEL jog_v_max*H + 2 r sin(jog_w_max*H/2)
    out = {}
    for ch in ("arm_l", "arm_r"):
        out[ch] = dict(value=t_hand, unit="m", source=f"{'ASSUMED' if r_lever is None else 'MODEL'} jog_v_max*H + 2 r sin(jog_w_max*H/2); {src_r}",
                       rot=dict(value=rot, unit="rad", source="MODEL jog_w_max*H"))
    out["tray"] = dict(value=jog_v * H, unit="m", source="MODEL jog_v_max*H (single-axis full jog)",
                       rot=dict(value=rot, unit="rad", source="MODEL jog_w_max*H"))
    return out


# ------------------------------------------------------------------------------------------------------------------ frame
def g_len(ndq=12):
    """length of GhostFrame.to_vec() for `ndq` arm joints (2 x joints per arm: Piper 12, NERO 14)."""
    return 3 + 3 + ndq + 1 + 1 + 1 + 2 + 2 + 2 + 3 + 3 + 12 + 2 + 2 + 12     # see GhostFrame.to_vec


G_LEN = g_len(12)


def arm_nv(m):
    """joints per arm of a compiled model: 7 with the NERO NYU gripper (its nut joint exists), else 6 (Piper; its joint7 / joint8 are fingers)."""
    try:
        m.joint("left_arm_gripper_nut")
        return 7
    except KeyError:
        return 6


@dataclass
class GhostFrame:
    pose: np.ndarray = field(default_factory=lambda: np.zeros(3))       # physical base pose the ghost was built on (x, y, yaw)
    ghost: np.ndarray = field(default_factory=lambda: np.zeros(3))      # ghost base pose (world)
    dq: np.ndarray = field(default_factory=lambda: np.zeros(12))        # ghost - physical arm joints (left nv, right nv; 12 = Piper)
    dh: float = 0.0                                                      # ghost - physical lift height
    alpha: float = 0.0                                                   # 0 = hidden
    warn: bool = False                                                   # shield intervening
    req_end: np.ndarray = field(default_factory=lambda: np.zeros(2))     # world xy of the requested base motion end (H)
    perm_end: np.ndarray = field(default_factory=lambda: np.zeros(2))    # world xy of the permitted base motion end (H)
    gap: np.ndarray = field(default_factory=lambda: np.zeros(2))         # (metres, radians) ghost-to-robot base separation
    u_op: np.ndarray = field(default_factory=lambda: np.zeros(3))
    u_safe: np.ndarray = field(default_factory=lambda: np.zeros(3))
    viz: np.ndarray = field(default_factory=lambda: np.zeros(12))        # smoothed normalized magnitudes: requested x VIZ_CHANNELS, then permitted
    yaw: np.ndarray = field(default_factory=lambda: np.zeros(2))         # signed predicted yaw change over H (requested, permitted) [rad]
    dlift: np.ndarray = field(default_factory=lambda: np.zeros(2))       # signed predicted lift change over H (requested, permitted) [m]
    hand: np.ndarray = field(default_factory=lambda: np.zeros(12))       # predicted hand displacement, base frame: [cmd(req, perm)][hand(L, R)][xyz]

    def to_vec(self):
        return np.concatenate([self.pose, self.ghost, self.dq, [self.dh, self.alpha, float(self.warn)], self.req_end, self.perm_end,
                               self.gap, self.u_op, self.u_safe, self.viz, self.yaw, self.dlift, self.hand]).astype(float)

    @staticmethod
    def from_vec(v, ndq=12):
        v = np.asarray(v, float)
        s = ndq - 12                       # every field after dq moves by the extra arm joints (0 for Piper)
        return GhostFrame(pose=v[0:3].copy(), ghost=v[3:6].copy(), dq=v[6:18 + s].copy(), dh=float(v[18 + s]), alpha=float(v[19 + s]), warn=bool(v[20 + s] > 0.5),
                          req_end=v[21 + s:23 + s].copy(), perm_end=v[23 + s:25 + s].copy(), gap=v[25 + s:27 + s].copy(), u_op=v[27 + s:30 + s].copy(), u_safe=v[30 + s:33 + s].copy(),
                          viz=v[33 + s:45 + s].copy(), yaw=v[45 + s:47 + s].copy(), dlift=v[47 + s:49 + s].copy(), hand=v[49 + s:61 + s].copy())


# ------------------------------------------------------------------------------------------------------------------ prediction
class Predictor:
    """per-tick ghost state.  step() is pure in its inputs except for the display smoothing state; reset() clears it."""

    def __init__(self, H=H_LOOK, tau=TAU, dt=TICK, a_hw=BS.A_HW, viz_tau=VIZ_TAU, arm_ref=None, ndq=12):
        """tau: ghost smoothing; viz_tau: magnitude smoothing (display only).  arm_ref: ArmIntent.refs() (None = ASSUMED lever arm)."""
        self.H, self.tau, self.dt, self.a_hw = H, tau, dt, np.asarray(a_hw, float)
        self.ndq = int(ndq)                     # arm joints of both arms (12 Piper, 14 NERO)
        self.viz_tau = float(viz_tau)
        bt, br = base_refs(H, dt, self.a_hw)
        self.ref = {"base_t": dict(value=bt, unit="m", source="MODEL ||p(H)|| of BaseSim.advance from v = u = full-stick (V_STICK vx, vy), A_HW slew"),
                    "base_r": dict(value=br, unit="rad", source="MODEL |yaw(H)| of BaseSim.advance from v = u = full-stick wz (V_STICK), A_HW slew"),
                    "lift": dict(value=lift_ref(H, dt), unit="m", source="MODEL |dh(H)| of lift_rollout from v = u = LIFT_V_MAX (LIFT_A_HW slew)")}
        self.ref.update(arm_ref if arm_ref is not None else arm_refs(None, H))
        self._rt = np.array([self.ref[c]["value"] for c in VIZ_CHANNELS])
        self._rr = np.array([self.ref[c].get("rot", {}).get("value", np.nan) for c in VIZ_CHANNELS])
        self.reset()

    def reset(self):
        self._D = np.zeros(3)
        self._dh = 0.0
        self._dq = np.zeros(self.ndq)
        self._n = np.zeros((2, len(VIZ_CHANNELS)))      # smoothed normalized magnitudes [requested / permitted][channel]

    def viz_meta(self):
        """the `viz` block of the hello message (WP-B contract)."""
        ref = {}
        for c in VIZ_CHANNELS:
            e = dict(self.ref[c])
            if "rot" in e:
                e["rot"] = dict(e["rot"])
            ref[c] = e
        return dict(cmap=list(VIZ_STOPS), tau_s=self.viz_tau, ref=ref, channels=list(VIZ_CHANNELS), draw_min=VIZ_DRAW_MIN,
                    horizon_s=H_LOOK)

    def viz_state(self):
        """telemetry block: {channel: {"req": n, "perm": n}}, smoothed, in [0, 1], 3 decimals."""
        return {c: dict(req=round(float(self._n[0, i]), 3), perm=round(float(self._n[1, i]), 3)) for i, c in enumerate(VIZ_CHANNELS)}

    def _smooth(self, n):
        a = 1.0 - math.exp(-self.dt / self.viz_tau) if self.viz_tau > 0 else 1.0
        self._n += a * (n - self._n)

    def step(self, pose, v, u_op, u_safe, interv=0.0, interv_aux=0.0, lift=None, arm_dq=None, active=True, armed=True, arm_viz=None):
        """pose, v: measured base pose / twist at the tick start.  lift = (h, lift_v, lift_op, lift_safe) or None.
        arm_dq: (12,) raw-minus-safe arm joints from ArmIntent, or None.  active=False (autonomous phases, shield off): ghost eases out.
        armed=False (disarmed / latched / watchdog / autonomous skill): the motion magnitudes snap to 0 (display only).
        arm_viz: ArmIntent.intent()["viz"] = (mag (2 cmd, 3 [arm_l, arm_r, tray], 2 [m, rad]), hand (2, 2, 3)) or None."""
        pose = np.asarray(pose, float)
        u_op, u_safe = np.asarray(u_op, float), np.asarray(u_safe, float)
        rr = rollout(v, u_op, self.H, self.dt, self.a_hw)
        rp = rr if np.allclose(u_op, u_safe, atol=1e-9) else rollout(v, u_safe, self.H, self.dt, self.a_hw)
        D = se2_compose(se2_inv(rp), rr) if (active and rp is not rr) else np.zeros(3)
        dh = 0.0
        live = bool(active and armed)
        lr = lp = 0.0                                           # signed lift change over H under u_op / u_safe
        if lift is not None and active:
            same = abs(lift[2] - lift[3]) <= 1e-9
            hr = lift_rollout(lift[0], lift[1], lift[2], self.H, self.dt)
            hp = hr if same else lift_rollout(lift[0], lift[1], lift[3], self.H, self.dt)
            lr, lp = hr - lift[0], hp - lift[0]
            if active and not same:
                dh = hr - hp
        dq = np.asarray(arm_dq, float) if (active and arm_dq is not None) else np.zeros(self.ndq)
        k = 1.0 - math.exp(-self.dt / self.tau)
        self._D = self._D + k * np.r_[D[:2] - self._D[:2], BS.wrap(D[2] - self._D[2])]
        self._dh += k * (dh - self._dh)
        self._dq += k * (dq - self._dq)
        g = se2_compose(pose, self._D)
        gap_p, gap_a = float(np.hypot(*self._D[:2])), abs(float(self._D[2]))
        sep = max(gap_p / FULL_POS, gap_a / math.radians(5.0), abs(self._dh) / FULL_POS, float(np.abs(self._dq).max(initial=0.0)) / 0.1)
        shown = gap_p > SHOW_POS or gap_a > SHOW_ANG or abs(self._dh) > SHOW_POS or float(np.abs(self._dq).max(initial=0.0)) > 0.02
        alpha = float(np.clip(sep, 0.25, 1.0)) if shown else 0.0
        warn = bool(active and (interv > INTERV_ON or interv_aux > AUX_ON))
        c, s = math.cos(pose[2]), math.sin(pose[2])
        to_w = lambda p: pose[:2] + np.array([c * p[0] - s * p[1], s * p[0] + c * p[1]])
        # ---- motion magnitudes (display only): displacement / MODEL reference, clamped, smoothed; snapped to 0 when not live
        yaw = np.zeros(2)
        hand = np.zeros(12)
        if live:
            yaw = np.array([BS.wrap(rr[2]), BS.wrap(rp[2])])
            m_t = np.zeros((2, 6))
            m_r = np.zeros((2, 6))
            m_t[0, 0], m_t[1, 0] = math.hypot(rr[0], rr[1]), math.hypot(rp[0], rp[1])
            m_t[0, 1], m_t[1, 1] = abs(yaw[0]), abs(yaw[1])          # base_r's primary reference is already in rad
            m_t[0, 2], m_t[1, 2] = abs(lr), abs(lp)
            if arm_viz is not None:
                mag = np.asarray(arm_viz[0], float)
                m_t[:, 3:] = mag[:, :, 0]
                m_r[:, 3:] = mag[:, :, 1]
                hand = np.asarray(arm_viz[1], float).reshape(-1)
            with np.errstate(invalid="ignore"):
                n_t = np.clip(m_t / self._rt, 0.0, 1.0)
                n_r = np.where(np.isnan(self._rr), 0.0, np.clip(m_r / self._rr, 0.0, 1.0))
            self._smooth(np.maximum(n_t, n_r))                   # translation and rotation are normalized separately, then max (never metres + radians)
        else:
            self._n[:] = 0.0                                     # snap, no decay: nothing is commanded
            lr = lp = 0.0
        return GhostFrame(viz=np.r_[self._n[0], self._n[1]], yaw=yaw, dlift=np.array([lr, lp]), hand=hand, pose=pose.copy(), ghost=g, dq=self._dq.copy(), dh=float(self._dh), alpha=alpha, warn=warn,
                          req_end=to_w(rr), perm_end=to_w(rp), gap=np.array([gap_p, gap_a]), u_op=u_op.copy(), u_safe=u_safe.copy())


def track(pose, v, u_op, u_safe, interv=None, interv_aux=None, active=None, H=H_LOOK, tau=TAU, dt=TICK, a_hw=BS.A_HW, viz_tau=VIZ_TAU):
    """replay helper: ghost vectors (n, G_LEN) from recorded per-tick arrays.  Recorded pose / v are AFTER tick k, and u_op[k] was issued
    from the state after tick k-1, so tick k predicts from (pose[k-1], v[k-1]) and the frame is then re-anchored on pose[k]."""
    n = len(pose)
    P = Predictor(H, tau, dt, a_hw, viz_tau)
    out = np.zeros((n, G_LEN))
    for k in range(n):
        j = max(k - 1, 0)
        f = P.step(pose[j], v[j], u_op[k], u_safe[k], 0.0 if interv is None else interv[k], 0.0 if interv_aux is None else interv_aux[k],
                   active=True if active is None else bool(active[k]))
        D = se2_compose(se2_inv(f.pose), f.ghost)
        f.ghost = se2_compose(np.asarray(pose[k], float), D)
        sh = np.asarray(pose[k], float)[:2] - f.pose[:2]
        f.req_end, f.perm_end, f.pose = f.req_end + sh, f.perm_end + sh, np.asarray(pose[k], float).copy()
        out[k] = f.to_vec()
    return out


class ArmIntent:
    """raw-vs-safe arm joints from the tray-frame jog, through ObjectFrame's own clamps and DLS IK, on a PRIVATE scratch MjData.
    Never calls ObjectFrame.jog / solve (those set the controller reference)."""

    def __init__(self, of, H=H_LOOK, dt=TICK, iters=8):
        self.of, self.H, self.dt, self.iters = of, H, dt, iters
        self.ndq = len(of.qL) + len(of.qR)
        self.ds = mujoco.MjData(of.m)
        self.ds.qpos[:] = of.ds.qpos
        self.ds.mocap_pos[:] = of.ds.mocap_pos
        self.ds.mocap_quat[:] = of.ds.mocap_quat

    def refs(self, H=None):
        """reference hand / tray displacements (MODEL, from this ObjectFrame's hand lever arm and the jog limits)."""
        of = self.of
        r = max(float(np.linalg.norm(p0 - of.G0p)) for (p0, _R0) in of.hand0)
        return arm_refs(r, self.H if H is None else H)

    def _offset(self, jog):
        from world_model.v2.controllers.house.teleop.arm import _log_R, _rotvec_to_R
        of = self.of
        dp, dR = of.dp.copy(), of.dR.copy()
        if not np.any(jog):                       # nothing commanded: the offset does not move
            return dp, dR
        v, w = np.asarray(jog[:3], float), np.asarray(jog[3:], float)
        for _ in range(max(1, int(round(self.H / self.dt)))):
            dp = np.clip(dp + v * self.dt, -of.box, of.box)
            dR = _rotvec_to_R(w * self.dt) @ dR
            rv = _log_R(dR)
            rv[:2] = np.clip(rv[:2], -of.tilt_cap, of.tilt_cap)
            rv[2] = np.clip(rv[2], -of.yaw_cap, of.yaw_cap)
            dR = _rotvec_to_R(rv)
        return dp, dR

    def _hands(self, qL, qR):
        of, ds = self.of, self.ds
        ds.qpos[of.ctl.lq] = qL
        ds.qpos[of.ctl.rq] = qR
        mujoco.mj_kinematics(of.m, ds)
        mujoco.mj_comPos(of.m, ds)
        return [(of.base_R.T @ (ds.xpos[b] - of.base_p), of.base_R.T @ ds.xmat[b].reshape(3, 3)) for b in (of.bL, of.bR)]

    def _jac(self, body, dofs):
        of = self.of
        jp = np.zeros((3, of.m.nv)); jr = np.zeros((3, of.m.nv))
        mujoco.mj_jacBody(of.m, self.ds, jp, jr, body)
        J = np.vstack([jp, jr])[:, dofs]
        Rb = of.base_R.T
        return np.vstack([Rb @ J[:3], Rb @ J[3:]])

    def _ik(self, dp, dR):
        from world_model.v2.controllers.house.teleop.arm import _log_R
        of = self.of
        tg = [(of.G0p + dp + dR @ (p0 - of.G0p), dR @ R0) for (p0, R0) in of.hand0]
        q = [of.qL.copy(), of.qR.copy()]
        for _ in range(self.iters):
            hands = self._hands(q[0], q[1])
            for k, (b, dofs) in enumerate(((of.bL, of.dofL), (of.bR, of.dofR))):
                p, R = hands[k]
                e = np.concatenate([tg[k][0] - p, _log_R(tg[k][1] @ R.T)])
                J = self._jac(b, dofs)
                dq = J.T @ np.linalg.solve(J @ J.T + of.damp ** 2 * np.eye(6), e)
                q[k] = np.clip(q[k] + np.clip(dq, -0.05, 0.05), of.jlo[k], of.jhi[k])
        return np.concatenate(q)

    def _disp(self, off):
        """(hand_l, hand_r, tray) translation [m] and rotation [rad] of the predicted offset from the current one, plus the two hand vectors."""
        from world_model.v2.controllers.house.teleop.arm import _log_R
        of = self.of
        dp, dR = off
        mag = np.zeros((3, 2))
        hv = np.zeros((2, 3))
        for k, (p0, _R0) in enumerate(of.hand0):
            hv[k] = (dp + dR @ (p0 - of.G0p)) - (of.dp + of.dR @ (p0 - of.G0p))      # same target formula as ObjectFrame.hand_targets
        rot = float(np.linalg.norm(_log_R(dR @ of.dR.T)))
        mag[0] = (np.linalg.norm(hv[0]), rot)
        mag[1] = (np.linalg.norm(hv[1]), rot)
        mag[2] = (float(np.linalg.norm(dp - of.dp)), rot)
        return mag, hv

    def intent(self, jog_op, jog_safe, ik=True):
        """one pass of the two offsets: dq (raw - safe joints, IK) and the display magnitudes.  viz = (mag (2, 3, 2), hand (2, 2, 3))."""
        same = np.allclose(jog_op, jog_safe, atol=1e-9)
        o_op = self._offset(jog_op)
        o_sf = o_op if same else self._offset(jog_safe)
        m_op, h_op = self._disp(o_op)
        m_sf, h_sf = (m_op, h_op) if same else self._disp(o_sf)
        dq = np.zeros(self.ndq) if (same or not ik) else self._ik(*o_op) - self._ik(*o_sf)
        return dict(dq=dq, viz=(np.stack([m_op, m_sf]), np.stack([h_op, h_sf])))

    def dq(self, jog_op, jog_safe):
        if np.allclose(jog_op, jog_safe, atol=1e-9):
            return np.zeros(self.ndq)
        return self._ik(*self._offset(jog_op)) - self._ik(*self._offset(jog_safe))


# ------------------------------------------------------------------------------------------------------------------ drawing
def _yaw_quat(y):
    return np.array([math.cos(y / 2), 0.0, 0.0, math.sin(y / 2)])


class Drawer:
    """adds the ghost to an mjvScene that update_scene() already filled from MjData d.  Uses the scene's own robot geoms as templates
    (so it shows exactly what is visible: same meshes / groups) re-posed by a ghost kinematics pass on a private MjData."""

    def __init__(self, m, root="yor_root"):
        self.m = m
        rid = m.body(root).id
        self.mocap = int(m.body_mocapid[rid])
        in_robot = np.array([m.body_rootid[b] == rid for b in range(m.nbody)])
        arm_body = np.array([(m.body(b).name or "").startswith(("left_arm", "right_arm")) for b in range(m.nbody)])
        self.mask_all = in_robot[m.geom_bodyid]
        self.mask_arms = (in_robot & arm_body)[m.geom_bodyid]
        self.arm_q = np.array([m.jnt_qposadr[m.joint(f"{s}_arm_joint{i}").id] for s in ("left", "right") for i in range(1, arm_nv(m) + 1)])
        self.slider_q = [int(m.jnt_qposadr[m.joint(f"Slider_{i}").id]) for i in (1, 2)
                         if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"Slider_{i}") >= 0]
        self.ds = mujoco.MjData(m)

    def pose_data(self, d, gf: GhostFrame):
        """the ghost kinematics on the private MjData (returned)."""
        ds = self.ds
        ds.qpos[:] = d.qpos
        ds.mocap_pos[:] = d.mocap_pos
        ds.mocap_quat[:] = d.mocap_quat
        P, G = gf.pose, gf.ghost
        dy = BS.wrap(G[2] - P[2])
        c, s = math.cos(dy), math.sin(dy)
        p = d.mocap_pos[self.mocap]
        rel = p[:2] - P[:2]
        ds.mocap_pos[self.mocap] = (G[0] + c * rel[0] - s * rel[1], G[1] + s * rel[0] + c * rel[1], p[2])
        q = np.empty(4)
        mujoco.mju_mulQuat(q, _yaw_quat(dy), d.mocap_quat[self.mocap])
        ds.mocap_quat[self.mocap] = q
        ds.qpos[self.arm_q] += gf.dq
        for a in self.slider_q:
            ds.qpos[a] += gf.dh / 2.0
        mujoco.mj_kinematics(self.m, ds)
        return ds

    def _hand_ids(self):
        if not hasattr(self, "_hands_id"):
            ids = []
            for sd in ("left", "right"):
                try:
                    ids.append(int(self.m.body(f"{sd}_arm_gripper_base").id))
                except KeyError:
                    ids.append(-1)
            self._hands_id = ids
        return self._hands_id

    @staticmethod
    def _shaft(scn, a, b, rgba, w, kind=mujoco.mjtGeom.mjGEOM_ARROW):
        if scn.ngeom >= scn.maxgeom:
            return 0
        ng = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(ng, kind, np.zeros(3), np.zeros(3), np.eye(3).reshape(-1), np.asarray(rgba, np.float32))
        mujoco.mjv_connector(ng, kind, w, np.asarray(a, float), np.asarray(b, float))
        ng.category = mujoco.mjtCatBit.mjCAT_DECOR
        scn.ngeom += 1
        return 1

    def _arrows(self, scn, d, gf: GhostFrame, z_arrow):
        """magnitude arrows: per channel and command (requested thin / permitted thick), colour C(its own smoothed n), drawn while n > VIZ_DRAW_MIN."""
        n = np.asarray(gf.viz, float).reshape(2, len(VIZ_CHANNELS))
        if not np.any(n > VIZ_DRAW_MIN):
            return 0
        added = 0
        yaw = float(gf.pose[2])
        cy, sy = math.cos(yaw), math.sin(yaw)
        o = np.r_[gf.pose[:2], z_arrow]
        hid = self._hand_ids()
        for k in (0, 1):                                              # 0 = requested (thin, translucent), 1 = permitted (thick, opaque)
            w, al = (ARROW_W_REQ, ARROW_A_REQ) if k == 0 else (ARROW_W_PERM, ARROW_A_PERM)
            rgba = lambda ch: (*viz_color(n[k, ch]), al)
            if n[k, 0] > VIZ_DRAW_MIN:                                # base translation: floor arrow to the predicted end
                e = np.r_[gf.req_end if k == 0 else gf.perm_end, z_arrow]
                if np.linalg.norm(e - o) >= 0.02:
                    added += self._shaft(scn, o, e, rgba(0), w)
            if n[k, 1] > VIZ_DRAW_MIN and abs(gf.yaw[k]) > 0.03:      # base rotation: arc around the base, swept angle = predicted yaw change
                sw = float(np.clip(gf.yaw[k], -2.5, 2.5))
                R = ARC_RADIUS * (1.08 if k == 0 else 1.0)
                ns = int(min(ARC_SEGS, max(2, math.ceil(abs(sw) / 0.4))))
                pts = [o + R * np.array([math.cos(yaw + sw * i / ns), math.sin(yaw + sw * i / ns), 0.0]) for i in range(ns + 1)]
                for i in range(ns):
                    added += self._shaft(scn, pts[i], pts[i + 1], rgba(1), w,
                                         mujoco.mjtGeom.mjGEOM_ARROW if i == ns - 1 else mujoco.mjtGeom.mjGEOM_CAPSULE)
            if n[k, 2] > VIZ_DRAW_MIN and abs(gf.dlift[k]) > 0.005:   # lift: vertical arrow beside the torso
                side = np.array([0.0, 0.07 if k == 0 else -0.07])
                p = gf.pose[:2] + np.array([cy * side[0] - sy * side[1], sy * side[0] + cy * side[1]])
                added += self._shaft(scn, np.r_[p, LIFT_ARROW_Z0], np.r_[p, LIFT_ARROW_Z0 + LIFT_ARROW_SCALE * gf.dlift[k]], rgba(2), w)
            for h, ch in ((0, 3), (1, 4)):                            # hands: from the current hand along the predicted displacement
                if n[k, ch] > VIZ_DRAW_MIN and hid[h] >= 0:
                    v = np.asarray(gf.hand, float).reshape(2, 2, 3)[k, h]
                    if np.linalg.norm(v) * ARM_ARROW_SCALE >= 0.02:
                        vw = np.array([cy * v[0] - sy * v[1], sy * v[0] + cy * v[1], v[2]]) * ARM_ARROW_SCALE
                        p = np.asarray(d.xpos[hid[h]], float)
                        added += self._shaft(scn, p, p + vw, rgba(ch), w)
        return added

    def add(self, scn, d, gf: GhostFrame, which="all", arrows=True, z_arrow=Z_ARROW_CHASE):
        """returns the number of geoms added.  The ghost copy is drawn only while it is visible (alpha > 0); the magnitude arrows are
        independent of that (they follow the smoothed magnitude of their own channel)."""
        if gf is None:
            return 0
        added = 0
        if gf.alpha > 0.0:
            mask = self.mask_all if which == "all" else self.mask_arms
            ds = self.pose_data(d, gf)
            col = RGBA_WARN if gf.warn else RGBA_OK
            rgba = np.array([*col, ALPHA_MAX * gf.alpha], np.float32)
            n0 = scn.ngeom
            tmpl = [i for i in range(n0) if scn.geoms[i].objtype == mujoco.mjtObj.mjOBJ_GEOM and 0 <= scn.geoms[i].objid < len(mask)
                    and mask[scn.geoms[i].objid]]
            for i in tmpl:
                if scn.ngeom >= scn.maxgeom:
                    break
                g = scn.geoms[i]
                gid = g.objid
                Rp, pp = d.geom_xmat[gid].reshape(3, 3), d.geom_xpos[gid]
                Rg, pg = ds.geom_xmat[gid].reshape(3, 3), ds.geom_xpos[gid]
                Rd = Rg @ Rp.T
                mat = Rd @ np.asarray(g.mat, float).reshape(3, 3)
                pos = pg + Rd @ (np.asarray(g.pos, float) - pp)
                ng = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(ng, int(g.type), np.asarray(g.size, float), pos, mat.reshape(-1), rgba)
                ng.dataid = g.dataid
                ng.category = mujoco.mjtCatBit.mjCAT_DECOR
                ng.emission = 0.35
                scn.ngeom += 1
                added += 1
        if arrows:
            added += self._arrows(scn, d, gf, z_arrow)
        return added


def describe(gf: GhostFrame):
    """short text lines for a HUD: requested vs permitted twist and the ghost separation."""
    f = lambda u: f"vx {u[0]:+.2f}  vy {u[1]:+.2f}  wz {u[2]:+.2f}"
    return dict(requested=f(gf.u_op), permitted=f(gf.u_safe),
                gap=f"ghost {100 * gf.gap[0]:.0f} cm / {math.degrees(gf.gap[1]):.0f} deg" + (f"  lift {100 * gf.dh:+.0f} cm" if abs(gf.dh) > 0.005 else "")
                + (f"  arm {math.degrees(float(np.abs(gf.dq).max())):.0f} deg" if float(np.abs(gf.dq).max()) > 0.02 else ""))
