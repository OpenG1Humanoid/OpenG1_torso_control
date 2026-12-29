"""Servo calibration for the 14 arm joints: which channel, and how pulse width maps to joint angle.

Every joint is a straight line, pulse = us_at_zero + us_per_deg * angle, measured from two poses
(see TwoPoint in the app's Calibrate tab). A negative us_per_deg means the servo turns the other way.
Angles are the simulator's joint angles, in degrees. The file is plain JSON, so it can be edited by hand.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

US_MIN, US_MAX = 500, 2500          # the firmware refuses anything outside this
DEFAULT_FILE = "torso_calibration.json"

SIDES = ("left", "right")
JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
JOINT_NAMES = [f"{s}_{j}" for s in SIDES for j in JOINTS]      # same order and names as the model's actuators
MIRRORED = ("shoulder_roll", "shoulder_yaw", "wrist_roll", "wrist_yaw")   # sign flips between left and right

# torque in N·m at 6 V: DS3235 32 kg·cm, MG92B 3.5 kg·cm. us_per_deg is only the starting guess.
SERVOS = {"DS3235": {"torque": 3.14, "us_per_deg": 2000 / 270},
          "MG92B": {"torque": 0.343, "us_per_deg": 2000 / 180}}
SERVO_OF = {"shoulder_pitch": "DS3235", "shoulder_roll": "DS3235", "shoulder_yaw": "MG92B", "elbow": "DS3235",
            "wrist_roll": "MG92B", "wrist_pitch": "MG92B", "wrist_yaw": "MG92B"}

# The two poses used to calibrate each joint (left side, degrees). They are right angles or half right
# angles, which are easy to judge by eye or with a set square.
REFERENCES = {"shoulder_pitch": (0, -90), "shoulder_roll": (0, 90), "shoulder_yaw": (0, 45), "elbow": (0, 90),
              "wrist_roll": (0, 45), "wrist_pitch": (0, 45), "wrist_yaw": (0, 45)}


def split(name: str) -> tuple[str, str]:
    side, joint = name.split("_", 1)
    return side, joint


def sign(name: str) -> int:
    """-1 for the right-hand joints whose angle is the mirror of the left one."""
    side, joint = split(name)
    return -1 if side == "right" and joint in MIRRORED else 1


@dataclass
class JointCal:
    channel: int
    servo: str
    us_at_zero: float
    us_per_deg: float
    min_deg: float
    max_deg: float
    calibrated: bool = False

    def to_us(self, deg: float) -> float:
        return self.us_at_zero + self.us_per_deg * deg

    def to_deg(self, us: float) -> float:
        return (us - self.us_at_zero) / self.us_per_deg

    def range_deg(self) -> tuple[float, float]:
        """The joint range, cut down to what the servo can reach with 500-2500 us."""
        a, b = sorted((self.to_deg(US_MIN), self.to_deg(US_MAX)))
        return max(self.min_deg, a), min(self.max_deg, b)

    def range_us(self) -> tuple[int, int]:
        a, b = sorted(self.to_us(d) for d in self.range_deg())
        return max(US_MIN, int(a)), min(US_MAX, int(b + 0.999))


def two_point(deg_a: float, us_a: float, deg_b: float, us_b: float) -> tuple[float, float]:
    """(us_at_zero, us_per_deg) of the line through two measured poses."""
    if abs(deg_b - deg_a) < 10:
        raise ValueError("The two poses must be at least 10 degrees apart.")
    if abs(us_b - us_a) < 50:
        raise ValueError("Both poses have nearly the same pulse. Move the joint to the second pose, then set it.")
    k = (us_b - us_a) / (deg_b - deg_a)
    return us_a - k * deg_a, k


class Calibration:
    def __init__(self, joints: dict[str, JointCal], path: str | os.PathLike | None = None):
        self.joints = joints
        self.path = Path(path) if path else None

    def __getitem__(self, name: str) -> JointCal:
        return self.joints[name]

    @classmethod
    def default(cls, ranges_deg: dict[str, tuple[float, float]], path=None) -> "Calibration":
        """Starting guess: left arm on channels 0-6, right arm on 16-22, horns fitted with the servo at
        1500 us and the joint in the middle of its range."""
        joints = {}
        for name in JOINT_NAMES:
            side, joint = split(name)
            lo, hi = ranges_deg[name]
            k = SERVOS[SERVO_OF[joint]]["us_per_deg"]
            joints[name] = JointCal(channel=JOINTS.index(joint) + (16 if side == "right" else 0),
                                    servo=SERVO_OF[joint], us_at_zero=round(1500 - k * (lo + hi) / 2, 1),
                                    us_per_deg=round(k, 3), min_deg=round(lo, 1), max_deg=round(hi, 1))
        return cls(joints, path)

    @classmethod
    def load(cls, path, ranges_deg) -> "Calibration":
        """Read `path`, or start from the defaults if it does not exist yet."""
        cal = cls.default(ranges_deg, path)
        if Path(path).exists():
            saved = json.loads(Path(path).read_text())
            for name, values in saved["joints"].items():
                if name not in cal.joints:
                    raise ValueError(f"{path}: unknown joint {name!r}")
                cal.joints[name] = JointCal(**values)
            cal.check()
        return cal

    def check(self) -> None:
        used: dict[int, str] = {}
        for name, c in self.joints.items():
            if not 0 <= c.channel <= 31:
                raise ValueError(f"{name}: channel {c.channel} is not in 0-31")
            if c.channel in used:
                raise ValueError(f"{name} and {used[c.channel]} are both on channel {c.channel}")
            used[c.channel] = name
            if c.servo not in SERVOS:
                raise ValueError(f"{name}: unknown servo {c.servo!r}, use one of {sorted(SERVOS)}")
            if abs(c.us_per_deg) < 1:
                raise ValueError(f"{name}: us_per_deg {c.us_per_deg} is too small")
            lo, hi = c.range_deg()
            if hi - lo < 5:
                raise ValueError(f"{name}: no usable range (pulses at its limits are outside {US_MIN}-{US_MAX} us)")

    def save(self) -> None:
        if self.path is None:
            return
        data = {"units": "degrees and microseconds; pulse = us_at_zero + us_per_deg * angle",
                "joints": {n: asdict(c) for n, c in self.joints.items()}}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")     # never leave a half-written file behind
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, self.path)

    def missing(self, side: str | None = None) -> list[str]:
        return [n for n, c in self.joints.items() if not c.calibrated and (side is None or n.startswith(side))]
