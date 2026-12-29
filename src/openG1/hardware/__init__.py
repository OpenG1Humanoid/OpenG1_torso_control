"""Drive the real OpenG1 torso (14 arm servos on two PCA9685 boards, firmware/torso_servos) from the simulator.

    from openG1.hardware import TorsoController, HardwareMirror

TorsoController: joint and hand goals -> smooth, collision-checked motion. HardwareMirror: a gym wrapper
that makes the real arms copy an environment. The slider app is openG1.hardware.app.
"""
from .calibration import DEFAULT_FILE, JOINT_NAMES, Calibration, JointCal
from .controller import POSES, TorsoController
from .gym_mirror import HardwareMirror
from .kinematics import ArmKinematics, rpy_to_mat
from .link import DryRunLink, LinkError, SerialLink, list_ports
from .robot import TorsoRobot

__all__ = ["DEFAULT_FILE", "JOINT_NAMES", "Calibration", "JointCal", "POSES", "TorsoController", "HardwareMirror",
           "ArmKinematics", "rpy_to_mat", "DryRunLink", "LinkError", "SerialLink", "list_ports", "TorsoRobot"]
