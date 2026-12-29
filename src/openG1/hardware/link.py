"""Serial link to firmware/torso_servos: checksummed text lines, with replies checked."""
from __future__ import annotations

import queue
import re
import threading
import time

_ASYNC = re.compile(r"ERR (board \d|no commands|bad M|line too long)")   # not a reply to a request


class LinkError(RuntimeError):
    pass


def list_ports() -> list[str]:
    from serial.tools import list_ports as lp
    return sorted(p.device for p in lp.comports() if p.vid is not None or "ttyAMA" in p.device or "ttyTHS" in p.device)


def checksummed(text: str) -> bytes:
    x = 0
    for c in text.encode("ascii"):
        x ^= c
    return f"{text}*{x:02X}\n".encode("ascii")


class SerialLink:
    simulated = False

    def __init__(self, port: str, baud: int = 115200, boot_wait: float = 4.0):
        import serial

        self.events: list[str] = []          # things the firmware reported by itself
        self._replies: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._open = True
        self._connected = False
        self._ready = threading.Event()
        try:
            self._s = serial.Serial(port, baud, timeout=0.1, write_timeout=0.5)
        except (serial.SerialException, OSError) as e:
            raise LinkError(f"Can't open {port}: {e}") from e
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        try:
            # an Uno, Nano or Mega restarts when the port opens; boards with native USB don't
            self._ready.wait(boot_wait)
            reply = self.request("I", expect="ID ")
            m = re.match(r"ID torso-servos 1 boards=([01]+)", reply)
            if not m:
                raise LinkError(f"{port} answered {reply!r}: that isn't the torso_servos firmware")
            self.boards = [c == "1" for c in m.group(1)]
            self.request("O")                # known state: everything off
            self.request("W 500")            # if this program dies, the arms stop where they are
            self._connected = True
        except LinkError:
            self.close()
            raise

    def _read(self) -> None:
        buf = b""
        while self._open:
            try:
                buf += self._s.read(max(1, self._s.in_waiting))
            except Exception as e:           # unplugged
                if self._open:
                    self.events.append(f"serial port lost: {e}")
                    self._open = False
                return
            *lines, buf = buf.split(b"\n")
            for raw in lines:
                line = raw.decode("ascii", "replace").strip()
                if line.startswith("READY"):
                    if self._connected:
                        self.events.append("the Arduino restarted")
                    self._ready.set()
                elif _ASYNC.match(line):
                    self.events.append(line)
                elif line:
                    self._replies.put(line)

    def _write(self, text: str) -> None:
        if not self._open:
            raise LinkError("The serial port is closed.")
        try:
            self._s.write(checksummed(text))
        except Exception as e:
            self._open = False
            raise LinkError(f"The serial port was lost: {e}") from e

    def request(self, text: str, expect: str | None = None, timeout: float = 0.4) -> str:
        """Send a command and wait for its answer. Retries if the line was lost or garbled."""
        expect = expect or f"OK {text[0]}"
        with self._lock:
            for _ in range(3):
                while not self._replies.empty():
                    self._replies.get_nowait()
                self._write(text)
                end = time.monotonic() + timeout
                while (left := end - time.monotonic()) > 0:
                    try:
                        line = self._replies.get(timeout=left)
                    except queue.Empty:
                        break
                    if line.startswith(expect):
                        return line
                    if line == "ERR checksum":
                        break
                    if line.startswith("ERR"):
                        raise LinkError(f"{text!r}: {line[4:]}")
        raise LinkError(f"The Arduino didn't answer {text!r}.")

    def move(self, pulses: dict[int, float]) -> None:
        """Stream targets. Not acknowledged, so this is quick enough for 50 Hz."""
        with self._lock:
            self._write("M " + " ".join(f"{ch}:{us:.0f}" for ch, us in pulses.items()) if pulses else "K")

    def positions(self) -> dict[int, int]:
        """Powered channels and the pulse each is getting now (after the firmware's speed limit)."""
        line = self.request("G", expect="P")
        return {int(a): int(b) for a, b in (item.split(":") for item in line[1:].split())}

    def close(self) -> None:
        self._open = False
        try:
            self._s.close()
        except Exception:
            pass

    @property
    def alive(self) -> bool:
        return self._open


class DryRunLink:
    """Stands in for the Arduino, so everything can be tried without the robot."""
    simulated = True
    alive = True
    boards = [True, True]

    def __init__(self):
        self.events: list[str] = []
        self.on: dict[int, float] = {}

    def request(self, text: str, expect=None, timeout=0.0) -> str:
        cmd, *args = text.split()
        if cmd == "E":
            self.on[int(args[0])] = float(args[1])
        elif cmd == "O":
            self.on = {} if not args else {c: u for c, u in self.on.items() if c != int(args[0])}
        return f"OK {cmd}"

    def move(self, pulses):
        self.on.update({c: u for c, u in pulses.items() if c in self.on})

    def positions(self):
        return {c: round(u) for c, u in self.on.items()}

    def close(self):
        pass
