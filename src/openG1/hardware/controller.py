"""TorsoController: turns joint or hand goals into smooth, collision-checked joint motion, for the model on
screen and the real servos at the same time. No GUI in here, so scripts can use it too."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .calibration import DEFAULT_FILE, JOINT_NAMES, SIDES, Calibration, sign, split
from .kinematics import ArmKinematics, rot_error
from .link import LinkError
from .robot import TorsoRobot

ASSETS = Path(__file__).resolve().parent.parent / "assets"
UPPER_XML = str(ASSETS / "open_g1_upper.xml")

# degrees, left side; the right side is mirrored
POSES = {"rest": {"shoulder_roll": 10, "elbow": 85},                      # arms hanging down
         "ready": {"shoulder_roll": 10},                                  # elbows bent 90°, hands forward
         "arms out": {"shoulder_roll": 90, "elbow": 90}}


def pose(name: str) -> np.ndarray:
    p = POSES[name]
    return np.radians([p.get(split(n)[1], 0) * sign(n) for n in JOINT_NAMES])


def joint_ranges_deg(model: mujoco.MjModel) -> dict[str, tuple[float, float]]:
    return {n: tuple(np.degrees(model.joint(f"{n}_joint").range)) for n in JOINT_NAMES}


@dataclass
class Target:
    pos: np.ndarray                      # torso frame, m
    rot: np.ndarray                      # 3x3
    keep_rotation: bool = False


@dataclass
class Status:
    blocked: list[str] = field(default_factory=list)      # "left arm: head_link / left_elbow_link"
    reach_error: dict[str, float] = field(default_factory=dict)
    load: np.ndarray = field(default_factory=lambda: np.zeros(14))


class TorsoController:
    def __init__(self, robot: TorsoRobot, model: mujoco.MjModel):
        self.robot = robot
        self.kin = ArmKinematics(model)
        self.q = pose("rest")            # what the model shows and the servos are sent
        self.goal = self.q.copy()
        self.mode = "joints"             # or "hands"
        self.targets: dict[str, Target] = {}
        self.joint_speed = 40.0          # deg/s
        self.hand_speed = 0.12           # m/s
        self.guard = True
        self.status = Status()
        self.refresh_limits()

    @classmethod
    def open(cls, port: str | None = None, calibration: str = DEFAULT_FILE, model: mujoco.MjModel | None = None):
        """port=None runs without hardware."""
        model = model or mujoco.MjModel.from_xml_path(UPPER_XML)
        cal = Calibration.load(calibration, joint_ranges_deg(model))
        return cls(TorsoRobot.connect(port, cal) if port else TorsoRobot(cal), model)

    # ------------------------------------------------------------------ limits
    def refresh_limits(self) -> None:
        """Call after the calibration changes."""
        cal = np.radians([self.robot.cal[n].range_deg() for n in JOINT_NAMES])
        self.limits = np.column_stack([np.maximum(cal[:, 0], self.kin.range[:, 0]),
                                       np.minimum(cal[:, 1], self.kin.range[:, 1])])

    def locked(self) -> np.ndarray:
        """Joints that can't be driven yet, so the arm must be planned without them."""
        return np.array([not self.robot.usable(n) for n in JOINT_NAMES])

    # ------------------------------------------------------------------ goals
    def set_joints(self, q) -> None:
        self.mode = "joints"
        self.goal = np.clip(np.asarray(q, float), self.limits[:, 0], self.limits[:, 1])

    def set_pose(self, name: str) -> None:
        self.set_joints(pose(name))

    def follow_hands(self) -> None:
        """Switch to hand control, with the targets starting where the hands are."""
        for side in SIDES:
            pos, rot = self.kin.hand(side, self.q)
            keep = self.targets[side].keep_rotation if side in self.targets else False
            self.targets[side] = Target(pos.copy(), rot.copy(), keep)
        self.mode = "hands"

    def set_hand(self, side: str, pos=None, rot=None, keep_rotation: bool | None = None) -> None:
        """Move a hand's target. pos in metres in the torso frame, rot a 3x3 matrix."""
        if self.mode != "hands":
            self.follow_hands()
        t = self.targets[side]
        if pos is not None:
            t.pos = np.asarray(pos, float)
        if rot is not None:
            t.rot, t.keep_rotation = np.asarray(rot, float), True
        if keep_rotation is not None:
            t.keep_rotation = keep_rotation

    def stop(self) -> None:
        """Stop where the arms are now."""
        self.robot.hold()
        self.set_joints(self.q)

    # ------------------------------------------------------------------ control step
    def _next(self, dt: float) -> np.ndarray:
        step = np.radians(self.joint_speed) * dt
        if self.mode == "joints":
            delta = self.goal - self.q
            # each arm keeps its joints in step, so they all arrive together
            for idx in self.kin.arm.values():
                worst = np.abs(delta[idx]).max()
                if worst > step:
                    delta[idx] *= step / worst
            return self.q + delta
        q, rest = self.q, pose("ready")
        for side in SIDES:
            t = self.targets[side]
            q = self.kin.ik_step(side, q, t.pos, t.rot if t.keep_rotation else None, self.limits, np.full(14, step),
                                 rest, reach=self.hand_speed * dt, turn=np.radians(60) * dt, locked=self.locked())
        return q

    def _guarded(self, new: np.ndarray) -> np.ndarray:
        """Accept a step unless it brings two links too close. Moving apart is always allowed."""
        before = self.kin.too_close(self.q)

        def worse(q):
            return [p for p, d in self.kin.too_close(q).items() if d > before.get(p, 0.0) + 1e-6]

        hit = worse(new)
        if not hit:
            return new
        # keep whichever arm can still move
        for side in SIDES:
            q = self.q.copy()
            q[self.kin.arm[side]] = new[self.kin.arm[side]]
            blocked = worse(q)
            if blocked:
                self.status.blocked.append(f"{side} arm: {' / '.join(blocked[0])}")
            else:
                ok = q
        if len(self.status.blocked) == 1:
            return ok
        if not self.status.blocked:      # each is fine alone, but not both together
            self.status.blocked.append(f"both arms: {' / '.join(hit[0])}")
        return self.q

    def tick(self, dt: float) -> Status:
        """One control step (50 Hz is right): move towards the goal, then send it to the servos."""
        self.status = Status()
        new = self._next(min(max(dt, 1e-4), 0.05))
        moving = np.abs(new - self.q).max() > 1e-7
        if moving:
            self.q = self._guarded(new) if self.guard else new
        if self.mode == "hands":
            for side in SIDES:
                pos, _ = self.kin.hand(side, self.q)
                self.status.reach_error[side] = float(np.linalg.norm(self.targets[side].pos - pos))
        self.status.load = self.kin.load(self.q)
        self.robot.send(self.angles_deg())
        return self.status

    def angles_deg(self) -> dict[str, float]:
        return dict(zip(JOINT_NAMES, np.degrees(self.q)))

    # ------------------------------------------------------------------ for scripts
    def power_on(self) -> None:
        self.robot.power_on(self.angles_deg())

    def settled(self) -> bool:
        if self.mode == "joints":
            return bool(np.abs(self.goal - self.q).max() < 1e-3)
        done = all(e < 0.003 for e in self.status.reach_error.values()) and bool(self.status.reach_error)
        return done and all(not t.keep_rotation or
                            np.linalg.norm(rot_error(t.rot, self.kin.hand(s, self.q)[1])) < 0.03
                            for s, t in self.targets.items())

    def run(self, seconds: float | None = None, on_tick=None, dt: float = 0.02) -> bool:
        """Step in real time until the goal is reached or `seconds` have passed. True if it got there."""
        end = time.monotonic() + (seconds if seconds is not None else 30.0)
        nxt = time.monotonic()
        while time.monotonic() < end:
            self.tick(dt)
            for e in self.robot.take_events():
                raise LinkError(e)
            if on_tick:
                on_tick(self)
            if self.settled():
                return True
            nxt += dt
            time.sleep(max(0.0, nxt - time.monotonic()))
        return self.settled()

    def close(self, park: bool = True) -> None:
        """Lower the arms, then switch the servos off."""
        try:
            if park and self.robot.powered and self.robot.link.alive:
                self.set_pose("rest")
                self.run(12)
        except LinkError:
            pass
        finally:
            self.robot.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
