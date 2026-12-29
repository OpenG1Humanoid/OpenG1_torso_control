"""Arm kinematics on the simulator's own model: hand poses, inverse kinematics, self-collision, gravity load.

Everything works on a private copy of the state, so it never disturbs an environment or a viewer.
Hand positions are in the torso frame: x forward, y to the robot's left, z up, in metres, from the
torso_link origin (the waist). q is always the 14 joint angles in radians, in JOINT_NAMES order.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .calibration import JOINT_NAMES, SERVO_OF, SERVOS, SIDES, split

# Links two joints apart in the wrist always sit within a few mm; the joint ranges keep them apart.
_IGNORE = [{"elbow_link", "wrist_pitch_link"}, {"wrist_roll_link", "wrist_yaw_link"}]
CLEARANCE = 0.005            # keep this far from the torso, the head and the other arm (m)
MARGIN = 0.01                # MuJoCo reports pairs closer than this


def rot_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Rotation vector (rad, torso frame) that turns `current` into `target`; both 3x3."""
    q, v = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(q, (target @ current.T).ravel())
    if q[0] < 0:
        q = -q
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def rpy_to_mat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def mat_to_rpy(m: np.ndarray) -> np.ndarray:
    return np.array([np.arctan2(m[2, 1], m[2, 2]), np.arcsin(np.clip(-m[2, 0], -1, 1)), np.arctan2(m[1, 0], m[0, 0])])


class ArmKinematics:
    def __init__(self, model: mujoco.MjModel):
        # Private data; the model itself is copied because the collision margin is changed.
        import copy
        self.m = copy.copy(model)
        self.m.geom_margin[:] = MARGIN / 2       # the margins of the two geoms add up
        self.d = mujoco.MjData(self.m)
        joints = [self.m.joint(f"{n}_joint") for n in JOINT_NAMES]
        self.qadr = np.array([j.qposadr[0] for j in joints])
        self.dadr = np.array([j.dofadr[0] for j in joints])
        self.range = np.array([j.range for j in joints])
        self.site = {s: self.m.site(f"{s}_hand").id for s in SIDES}
        self.torso = self.m.body("torso_link").id
        self.torque = np.array([SERVOS[SERVO_OF[split(n)[1]]]["torque"] for n in JOINT_NAMES])
        self.arm = {"left": np.arange(0, 7), "right": np.arange(7, 14)}
        self._pair_cache: dict[tuple[int, int], tuple[str, str, float] | None] = {}

    # ------------------------------------------------------------------ forward
    def set(self, q: np.ndarray) -> None:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def hand(self, side: str, q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(position, 3x3 rotation) of a hand in the torso frame."""
        if q is not None:
            self.set(q)
        R = self.d.xmat[self.torso].reshape(3, 3)
        i = self.site[side]
        return R.T @ (self.d.site_xpos[i] - self.d.xpos[self.torso]), R.T @ self.d.site_xmat[i].reshape(3, 3)

    def to_world(self, pos: np.ndarray) -> np.ndarray:
        return self.d.xpos[self.torso] + self.d.xmat[self.torso].reshape(3, 3) @ pos

    def to_torso(self, pos: np.ndarray) -> np.ndarray:
        return self.d.xmat[self.torso].reshape(3, 3).T @ (pos - self.d.xpos[self.torso])

    def jacobian(self, side: str) -> np.ndarray:
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site[side])
        R = self.d.xmat[self.torso].reshape(3, 3).T
        cols = self.dadr[self.arm[side]]
        return np.vstack([R @ jp[:, cols], R @ jr[:, cols]])

    # ------------------------------------------------------------------ inverse
    def ik_step(self, side: str, q: np.ndarray, pos: np.ndarray, rot: np.ndarray | None, limits: np.ndarray,
                max_step: np.ndarray, rest: np.ndarray, reach: float = 0.01, turn: float = 0.05,
                damping: float = 0.03, locked: np.ndarray | None = None) -> np.ndarray:
        """One step of damped least-squares IK for one arm; returns the new 14-joint q.

        reach / turn: how far the hand may move (m) and turn (rad) in this step.
        limits: (14, 2) joint limits. max_step: (14,) largest joint change. rest: posture the spare
        joints drift towards. locked: (14,) True for joints that must not move.
        """
        idx = self.arm[side]
        self.set(q)
        x, R = self.hand(side)
        J = self.jacobian(side)
        e = pos - x
        n = np.linalg.norm(e)
        far = min(1.0, n / reach)            # 1 while travelling, 0 on target
        e = e * min(1.0, reach / n) if n > 0 else e
        if rot is None:
            J = J[:3]
        else:
            w = 0.1                              # 1 rad of hand rotation counts like 10 cm
            r = rot_error(rot, R)
            n = np.linalg.norm(r)
            far = max(far, min(1.0, n / turn))
            r = r * min(1.0, turn / n) if n > 0 else r
            J = np.vstack([J[:3], w * J[3:]])
            e = np.concatenate([e, w * r])

        lo = np.maximum(limits[idx, 0] - q[idx], -max_step[idx])
        hi = np.minimum(limits[idx, 1] - q[idx], max_step[idx])
        lo, hi = np.minimum(lo, 0), np.maximum(hi, 0)       # outside its range: only allow moving back in
        free = np.ones(7, bool) if locked is None else ~locked[idx]
        dq = np.zeros(7)
        posture = far * np.clip(0.05 * (rest[idx] - q[idx]), -0.01, 0.01)     # still once the hand has arrived
        # solve, pin whichever joint breaks its limit worst, and share the rest among the others
        for _ in range(7):
            if not free.any():
                break
            Jf = J[:, free]
            inv = Jf.T @ np.linalg.inv(Jf @ Jf.T + damping ** 2 * np.eye(len(J)))
            step = inv @ (e - J[:, ~free] @ dq[~free])
            step += (np.eye(free.sum()) - inv @ Jf) @ posture[free]
            over = np.maximum(step - hi[free], lo[free] - step)
            if over.max() <= 1e-9:
                dq[free] = step
                break
            k = int(over.argmax())
            j = np.flatnonzero(free)[k]
            dq[j] = np.clip(step[k], lo[j], hi[j])
            free[j] = False
        out = q.copy()
        out[idx] += dq
        return out

    def solve(self, side: str, pos, rot=None, q0=None, limits=None, rest=None, iterations: int = 400,
              locked=None) -> tuple[np.ndarray, float, float]:
        """Run ik_step to convergence. Returns (q, position error in m, rotation error in rad)."""
        limits = self.range if limits is None else limits
        q = np.zeros(14) if q0 is None else np.array(q0, float)
        rest = q.copy() if rest is None else rest
        pos = np.asarray(pos, float)
        for _ in range(iterations):
            new = self.ik_step(side, q, pos, rot, limits, np.full(14, 0.1), rest, reach=0.03, turn=0.2, locked=locked)
            done = np.abs(new - q).max() < 1e-5
            q = new
            if done:
                break
        x, R = self.hand(side, q)
        return q, float(np.linalg.norm(pos - x)), 0.0 if rot is None else float(np.linalg.norm(rot_error(rot, R)))

    # ------------------------------------------------------------------ collisions
    def _pair(self, g1: int, g2: int):
        """(name, name, clearance to keep) for a geom pair, or None if it can be ignored."""
        key = (g1, g2)
        if key not in self._pair_cache:
            a, b = (self.m.body(self.m.geom_bodyid[g]).name for g in key)
            links = {n.split("_", 1)[1] for n in (a, b)}
            same_arm = a.split("_")[0] == b.split("_")[0]
            keep = None if same_arm and links in _IGNORE else (a, b, CLEARANCE)
            # the shoulder roll link sits about 1 mm from the torso's outline in ordinary poses
            if keep and "torso_link" in (a, b) and any("shoulder_roll" in n for n in (a, b)):
                keep = (a, b, 0.0)
            self._pair_cache[key] = keep
        return self._pair_cache[key]

    def too_close(self, q: np.ndarray) -> dict[tuple[str, str], float]:
        """Pairs of links closer than allowed, and by how much (m)."""
        self.set(q)
        mujoco.mj_collision(self.m, self.d)
        out: dict[tuple[str, str], float] = {}
        for c in self.d.contact[: self.d.ncon]:
            pair = self._pair(int(c.geom1), int(c.geom2))
            if pair and c.dist < pair[2]:
                out[pair[:2]] = max(out.get(pair[:2], 0.0), pair[2] - c.dist)
        return out

    # ------------------------------------------------------------------ load
    def load(self, q: np.ndarray) -> np.ndarray:
        """Torque needed to hold this pose, as a fraction of each servo's stall torque at 6 V."""
        self.d.qpos[self.qadr] = q
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)
        return np.abs(self.d.qfrc_bias[self.dadr]) / self.torque
