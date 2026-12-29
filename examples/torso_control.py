"""Slider app for the real torso: calibrate, move joints, steer the hands (python examples/torso_control.py)."""
from openG1._display_env import fix_snap_env
fix_snap_env(reexec=True)   # must run before anything opens a window (VS Code snap fix)

from openG1.hardware.app import main

main()
