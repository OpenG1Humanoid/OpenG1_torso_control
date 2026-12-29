"""The gym environment drives the real arms (python examples/torso_mirror_env.py [--port /dev/ttyACM0]).

Runs OpenG1UpperBody-Reach-v0 and makes the real torso copy it. Swap `policy` for your own.
"""
from openG1._display_env import fix_snap_env
fix_snap_env(reexec=True)   # must run before anything opens a window (VS Code snap fix)

import argparse

import gymnasium as gym
import numpy as np

import openG1  # noqa: F401  (registers the environments)
from openG1.hardware import HardwareMirror, TorsoController

ap = argparse.ArgumentParser()
ap.add_argument("--port")
ap.add_argument("--calibration", default="torso_calibration.json")
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--headless", action="store_true", help="no viewer window")
a = ap.parse_args()

env = HardwareMirror(gym.make("OpenG1UpperBody-Reach-v0", render_mode=None if a.headless else "human"),
                     port=a.port, calibration=a.calibration)
lo, hi = env.unwrapped.model.actuator_ctrlrange.T
planner = TorsoController.open(calibration=a.calibration)      # no port: only plans, collision-checked


def policy(obs):
    """Move both hands smoothly to the two targets. obs = qpos, qvel, hands, targets, target - hand."""
    for side, target in zip(("left", "right"), obs[34:40].reshape(2, 3)):
        planner.set_hand(side, planner.kin.to_torso(target))
    planner.tick(env.unwrapped.dt)
    return ((planner.q - lo) / (hi - lo) * 2 - 1).astype(np.float32)


if a.port:
    missing = env.arms.robot.cal.missing()
    if missing:
        raise SystemExit("Calibrate these joints first: " + ", ".join(missing))
    input("Let both arms hang straight down, keep clear, then press Enter to power on. ")
env.power_on()
try:
    for ep in range(a.episodes):
        obs, info = env.reset(seed=ep)
        planner.q = obs[:14].copy()
        for _ in range(300):
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            if terminated or truncated:
                break
        print(f"episode {ep}: left {info['dist_left'] * 100:.1f} cm, right {info['dist_right'] * 100:.1f} cm from target, "
              f"real arms {info['arm_lag_deg']:.0f} deg behind, blocked: {info['arm_blocked'] or 'no'}")
finally:
    env.close()
