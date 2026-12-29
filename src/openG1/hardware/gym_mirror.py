"""HardwareMirror: a Gymnasium wrapper that makes the real arms copy an environment.

    env = HardwareMirror(gym.make("OpenG1UpperBody-Reach-v0"), port="/dev/ttyACM0")

Works with any environment whose model has the 14 OpenG1 arm joints (the upper-body and full-robot ones).
The arms follow the simulated joint angles, not the raw actions, so they get the simulator's smooth,
torque-limited motion, and each step goes through the same speed limit, joint limits and collision check
as the app. Steps are paced to real time.
"""
from __future__ import annotations

import time

import gymnasium as gym
import numpy as np

from .calibration import DEFAULT_FILE, JOINT_NAMES
from .controller import TorsoController
from .link import LinkError


class HardwareMirror(gym.Wrapper):
    def __init__(self, env: gym.Env, port: str | None = None, calibration: str = DEFAULT_FILE,
                 controller: TorsoController | None = None, joint_speed: float = 60.0):
        """port=None runs without hardware. joint_speed (deg/s) caps how fast the real arms follow."""
        super().__init__(env)
        self.arms = controller or TorsoController.open(port, calibration)
        self.arms.joint_speed = joint_speed
        model = env.unwrapped.model
        self._qadr = np.array([model.joint(f"{n}_joint").qposadr[0] for n in JOINT_NAMES])
        self._next = None

    def _sim_q(self) -> np.ndarray:
        return self.env.unwrapped.data.qpos[self._qadr].copy()

    def _check(self) -> None:
        for e in self.arms.robot.take_events():
            raise LinkError(e)

    def power_on(self) -> None:
        """Hold the arms hanging at the robot's sides first: the servos go straight to the rest pose."""
        self.arms.power_on()

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        # the simulator teleports on reset; the real arms walk to the new start pose
        self.arms.set_joints(self._sim_q())
        self.arms.run(15)
        self._next = time.monotonic()
        return out

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        dt = self.env.unwrapped.dt
        self.arms.set_joints(self._sim_q())
        status = self.arms.tick(dt)
        self._check()
        info["arm_lag_deg"] = float(np.degrees(np.abs(self.arms.goal - self.arms.q).max()))
        info["arm_blocked"] = list(status.blocked)
        now = time.monotonic()
        self._next = max((self._next or now) + dt, now)      # never try to catch up by going faster
        time.sleep(self._next - now)
        return obs, reward, terminated, truncated, info

    def close(self):
        self.arms.close()
        return self.env.close()
