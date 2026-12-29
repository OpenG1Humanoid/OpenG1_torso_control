"""TorsoRobot: joint angles in, servo pulses out. Knows the calibration, not the kinematics."""
from __future__ import annotations

import re
import time

from .calibration import US_MAX, US_MIN, Calibration
from .link import DryRunLink, LinkError, SerialLink


class TorsoRobot:
    def __init__(self, calibration: Calibration, link=None):
        self.cal = calibration
        self.link = link or DryRunLink()
        self.powered: set[str] = set()
        self.max_speed = 90.0              # deg/s, enforced by the firmware
        self._raw: str | None = None       # joint being jogged by pulse in the Calibrate tab
        for name in self.cal.joints:
            self.push_limits(name)

    @classmethod
    def connect(cls, port: str, calibration: Calibration) -> "TorsoRobot":
        link = SerialLink(port)
        try:
            return cls(calibration, link)
        except LinkError:
            link.close()
            raise

    @property
    def simulated(self) -> bool:
        return self.link.simulated

    def usable(self, name: str) -> bool:
        """Can this joint be driven by angle? On the real robot it has to be calibrated first."""
        return self.simulated or self.cal[name].calibrated

    # ------------------------------------------------------------------ limits
    def push_limits(self, name: str) -> None:
        """Send a joint's pulse limits and speed limit to the firmware."""
        c = self.cal[name]
        lo, hi = (US_MIN, US_MAX) if name == self._raw else c.range_us()
        speed = 300 if name == self._raw else max(10, round(self.max_speed * abs(c.us_per_deg)))
        self.link.request(f"L {c.channel} {lo} {hi}")
        self.link.request(f"V {c.channel} {min(speed, 20000)}")

    def set_max_speed(self, deg_per_s: float) -> None:
        self.max_speed = float(deg_per_s)
        for name in self.cal.joints:
            self.push_limits(name)

    # ------------------------------------------------------------------ power
    def power_on(self, angles_deg: dict[str, float], gap: float = 0.15) -> None:
        """Switch joints on, one at a time, hand first so the shoulders pick up a held arm.

        A hobby servo can't tell us where it is, so each one jumps to its angle at its own full speed.
        Put the arm close to the pose first.
        """
        bad = [n for n in angles_deg if not self.usable(n)]
        if bad:
            raise LinkError("Not calibrated yet: " + ", ".join(bad))
        for name in reversed(list(angles_deg)):
            c = self.cal[name]
            self.link.request(f"E {c.channel} {self._pulse(name, angles_deg[name])}")
            self.powered.add(name)
            if not self.simulated:
                time.sleep(gap)
                self.link.move({})         # keep the firmware's watchdog fed

    def off(self, *names: str) -> None:
        """No pulses: the joints go limp. With no names, everything."""
        if not names:
            self.powered.clear()
            self.link.request("O")
        for name in names:
            self.link.request(f"O {self.cal[name].channel}")
            self.powered.discard(name)

    def hold(self) -> None:
        self.link.request("H")

    # ------------------------------------------------------------------ motion
    def _pulse(self, name: str, deg: float) -> int:
        lo, hi = self.cal[name].range_us()
        return round(min(max(self.cal[name].to_us(deg), lo), hi))

    def send(self, angles_deg: dict[str, float]) -> None:
        """Stream joint angles. Joints that are off, uncalibrated or being jogged by pulse are left alone."""
        self.link.move({self.cal[n].channel: self._pulse(n, a) for n, a in angles_deg.items()
                        if n in self.powered and n != self._raw and self.usable(n)})

    # ------------------------------------------------------------------ calibration (raw pulses)
    def jog(self, name: str, us: float) -> None:
        """Move one joint by pulse width, ignoring its calibration. Slow, 500-2500 us."""
        if self._raw != name:
            self.end_jog()
            self._raw = name
            self.push_limits(name)
        self.link.request(f"E {self.cal[name].channel} {round(min(max(us, US_MIN), US_MAX))}")
        self.powered.add(name)

    def end_jog(self) -> None:
        if self._raw is not None:
            name, self._raw = self._raw, None
            self.push_limits(name)

    def set_channel(self, name: str, channel: int) -> None:
        """Move a joint to another channel. If another joint had it, the two swap."""
        old = self.cal[name].channel
        if channel == old:
            return
        other = next((n for n, c in self.cal.joints.items() if c.channel == channel), None)
        self.off(name)
        if other:
            self.off(other)
            self.cal[other].channel = old
            self.push_limits(other)
        self.cal[name].channel = channel
        self.push_limits(name)

    def take_events(self) -> list[str]:
        """What the firmware reported since the last call. Joints it switched off are marked off."""
        ev, self.link.events[:] = list(self.link.events), []
        for e in ev:
            m = re.match(r"ERR board (\d) (lost|restarted)", e)
            if m:
                self.powered = {n for n in self.powered if self.cal[n].channel // 16 != int(m.group(1))}
            elif "Arduino restarted" in e or "port lost" in e:
                self.powered.clear()
                self._raw = None
                if self.link.alive:          # it has forgotten the limits and the watchdog
                    self.link.request("W 500")
                    for name in self.cal.joints:
                        self.push_limits(name)
        return ev

    def close(self) -> None:
        try:
            if self.link.alive:
                self.off()
        except LinkError:
            pass
        self.link.close()
