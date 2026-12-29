"""Move the hands from a script (python examples/torso_reach.py [--port /dev/ttyACM0]).

Without --port it only prints what it would do. Calibrate first with examples/torso_control.py.
"""
import argparse

from openG1.hardware import TorsoController

ap = argparse.ArgumentParser()
ap.add_argument("--port")
ap.add_argument("--calibration", default="torso_calibration.json")
a = ap.parse_args()

with TorsoController.open(a.port, a.calibration) as arms:      # lowers the arms and switches off at the end
    missing = arms.robot.cal.missing()
    if a.port and missing:
        raise SystemExit("Calibrate these joints first: " + ", ".join(missing))
    if a.port:
        input("Let both arms hang straight down, keep clear, then press Enter to power on. ")
    arms.power_on()
    arms.set_pose("ready")
    arms.run()
    # metres from the waist: forward, left, up
    for left in ([0.30, 0.20, 0.15], [0.30, 0.20, 0.30], [0.25, 0.32, 0.25], [0.30, 0.18, 0.05]):
        arms.set_hand("left", left)
        arms.set_hand("right", [left[0], -left[1], left[2]])
        ok = arms.run(8)
        print(left, "reached" if ok else f"stopped short: {arms.status.reach_error} {arms.status.blocked}")
