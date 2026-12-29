"""Slider app for the OpenG1 torso: calibrate the servos, move joints, and steer the hands.

Run it with:  python examples/torso_control.py
The MuJoCo window beside it shows the pose the servos are being sent.
"""
from __future__ import annotations

import argparse
import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import mujoco
import numpy as np

from .calibration import (DEFAULT_FILE, JOINT_NAMES, JOINTS, MIRRORED, REFERENCES, SERVOS, SIDES, US_MAX, US_MIN,
                          Calibration, sign, split, two_point)
from .controller import POSES, UPPER_XML, TorsoController, joint_ranges_deg, pose
from .kinematics import mat_to_rpy, rpy_to_mat
from .link import LinkError, list_ports
from .robot import TorsoRobot

TICK_MS = 20
NO_ROBOT = "No robot (simulation only)"
INK, MUTED, OK, WARN, BAD = "#1d232b", "#66707c", "#1f7a4d", "#9a5b00", "#b3261e"


def nice(name: str) -> str:
    return name.replace("_", " ").capitalize()


def build_model() -> mujoco.MjModel:
    """The gym's upper-body model, plus a box on each hand target so it can be dragged in the viewer."""
    spec = mujoco.MjSpec.from_file(UPPER_XML)
    for side, rgba in (("left", (0.1, 0.8, 0.1, 0.55)), ("right", (0.85, 0.15, 0.1, 0.55))):
        spec.body(f"target_{side}").add_geom(name=f"grab_{side}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.025] * 3,
                                             rgba=rgba, contype=0, conaffinity=0)
    return spec.compile()


class Slider(ttk.Frame):
    """Label, slider and number. `on_user` is called only when the person moves it, not when set() is."""

    def __init__(self, parent, label, lo, hi, on_user, unit="°", digits=0, length=190, label_width=15):
        super().__init__(parent)
        self.on_user, self.unit, self.digits, self._quiet = on_user, unit, digits, False
        ttk.Label(self, text=label, width=label_width).grid(row=0, column=0, sticky="w")
        self.var = tk.DoubleVar()
        self.scale = ttk.Scale(self, from_=lo, to=hi, variable=self.var, length=length, command=self._moved)
        self.scale.grid(row=0, column=1, sticky="ew", padx=6)
        self.text = ttk.Label(self, width=8, anchor="e")
        self.text.grid(row=0, column=2)
        self.columnconfigure(1, weight=1)
        self.set(min(max(0, lo), hi))

    def _moved(self, _):
        self._show()
        if not self._quiet:
            self.on_user(self.var.get())

    def _show(self):
        self.text.config(text=f"{self.var.get():.{self.digits}f}{self.unit}".replace("-0" + self.unit, "0" + self.unit))

    def set(self, value):
        self._quiet = True
        self.var.set(value)
        self._show()
        self._quiet = False

    def get(self):
        return self.var.get()

    def limits(self, lo, hi):
        self.scale.config(from_=lo, to=hi)


class App:
    def __init__(self, cal_path: str = DEFAULT_FILE, port: str | None = None, viewer: bool = True):
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.cal = Calibration.load(cal_path, joint_ranges_deg(self.model))
        self.c = TorsoController(TorsoRobot(self.cal), self.model)
        self.power_queue: list[str] = []
        self.power_wait = 0
        self.parking = False
        self.connecting: queue.Queue | None = None
        self.stop_flag = threading.Event()
        self._written = None
        self._last = time.monotonic()
        self._ticks = 0
        self._sticky = 0.0                   # keep an error on screen until this time

        self.root = tk.Tk()
        self.root.title("OpenG1 torso control")
        self.root.report_callback_exception = lambda kind, e, tb: self.fail(e)
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.root.bind_all("<Escape>", lambda _: self.stop())
        self._style()
        self._header(port)
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=(4, 0))
        self.cal_tab, self.joint_tab, self.hand_tab = CalibrateTab(self), JointsTab(self), HandsTab(self)
        for tab, title in ((self.cal_tab, "1  Calibrate"), (self.joint_tab, "2  Joints"), (self.hand_tab, "3  Hands")):
            self.tabs.add(tab, text=title)
        self.pages = [self.cal_tab, self.joint_tab, self.hand_tab]
        self.page = self.cal_tab
        self.tabs.bind("<<NotebookTabChanged>>", self._tab)
        self.message = ttk.Label(self.root, style="Msg.TLabel", anchor="w", wraplength=820)
        self.message.pack(fill="x", padx=14, pady=(6, 10))
        self.viewer = self._open_viewer() if viewer else None
        self.say("Pick the Arduino's port and connect, or try everything without the robot first.")
        self.page.enter()
        self.root.after(TICK_MS, self._tick)
        if port:
            self.connect()

    # ------------------------------------------------------------------ window
    def _style(self):
        st = ttk.Style()
        st.theme_use("clam")
        bg = "#f4f5f7"
        self.root.configure(bg=bg)
        st.configure(".", background=bg, foreground=INK, font=("TkDefaultFont", 10))
        st.configure("TNotebook", background=bg, bordercolor="#c9ced6")
        st.configure("TNotebook.Tab", padding=(16, 7), background="#dfe3e8", foreground=MUTED, bordercolor="#c9ced6")
        st.map("TNotebook.Tab", background=[("selected", bg)], foreground=[("selected", INK)],
               padding=[("selected", (16, 7))], expand=[("selected", (0, 0, 0, 0))])
        st.configure("TButton", background="#ffffff", bordercolor="#c3c9d1", padding=(8, 5))
        st.map("TButton", background=[("pressed", "#cfe0f5"), ("active", "#eaf1fa")])
        st.configure("Horizontal.TScale", troughcolor="#d5dae1", background="#2f6fbd", bordercolor="#c3c9d1",
                     lightcolor="#2f6fbd", darkcolor="#2f6fbd")
        st.map("Horizontal.TScale", background=[("disabled", "#aab2bc"), ("active", "#24599a")])
        st.configure("Muted.TLabel", foreground=MUTED)
        st.configure("Head.TLabel", font=("TkDefaultFont", 12, "bold"))
        st.configure("Stop.TButton", background="#f2b134", foreground=INK, font=("TkDefaultFont", 10, "bold"))
        st.map("Stop.TButton", background=[("active", "#ffc957")])
        st.configure("Off.TButton", background=BAD, foreground="white", font=("TkDefaultFont", 10, "bold"))
        st.map("Off.TButton", background=[("active", "#d23a31")])
        for name, colour in (("Ok", OK), ("Warn", WARN), ("Bad", BAD)):
            st.configure(f"{name}.TLabel", foreground=colour)

    def _header(self, port):
        bar = ttk.Frame(self.root, padding=(12, 10, 12, 4))
        bar.pack(fill="x")
        self.port = tk.StringVar(value=port or NO_ROBOT)
        self.port_box = ttk.Combobox(bar, textvariable=self.port, width=26, postcommand=self._ports)
        self.port_box.pack(side="left")
        self.connect_btn = ttk.Button(bar, text="Connect", command=self.connect)
        self.connect_btn.pack(side="left", padx=6)
        self.power_lbl = ttk.Label(bar, style="Muted.TLabel")
        self.power_lbl.pack(side="left", padx=6)
        ttk.Button(bar, text="Servos off", style="Off.TButton", command=self.all_off).pack(side="right")
        ttk.Button(bar, text="Stop (Esc)", style="Stop.TButton", command=self.stop).pack(side="right", padx=6)
        ttk.Button(bar, text="Lower arms, then off", command=self.park).pack(side="right")
        ttk.Button(bar, text="Power on arms", command=self.power_on).pack(side="right", padx=6)

    def _ports(self):
        try:
            found = list_ports()
        except ImportError:
            found = []
        self.port_box["values"] = [NO_ROBOT, *found]

    def _open_viewer(self):
        import mujoco.viewer

        def key(code):
            if code == 32:                   # space bar in the 3D window
                self.stop_flag.set()

        v = mujoco.viewer.launch_passive(self.model, self.data, show_left_ui=False, show_right_ui=False,
                                         key_callback=key)
        with v.lock():
            v.cam.lookat[:] = (0.1, 0, 0.95)
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.7, 150, -12
        return v

    def _tab(self, _=None):
        new = self.pages[self.tabs.index("current")]
        if new is not self.page:
            self.page.leave()
            self.page = new
            new.enter()

    def say(self, text, kind="Muted"):
        self.message.config(text=text, style=f"{kind}.TLabel")

    # ------------------------------------------------------------------ robot
    @property
    def robot(self) -> TorsoRobot:
        return self.c.robot

    def _use(self, robot):
        self.c.robot = robot
        self.c.refresh_limits()
        self.power_queue.clear()
        self.parking = False
        self.connect_btn.config(text="Connect" if robot.simulated else "Disconnect")

    def connect(self):
        if self.connecting:
            return
        if not self.robot.simulated:
            if self.robot.powered and not messagebox.askokcancel(
                    "Disconnect", "The servos will switch off and the arms will drop. Hold them first."):
                return
            self.robot.close()
            self._use(TorsoRobot(self.cal))
            self.say("Disconnected.")
            return
        port = self.port.get()
        if port == NO_ROBOT or not port:
            self.say("Simulation only: the model moves, nothing is sent.")
            return
        self.say(f"Connecting to {port}...")
        self.connecting = queue.Queue()

        def work(q=self.connecting):
            try:
                q.put(TorsoRobot.connect(port, self.cal))
            except Exception as e:
                q.put(e)

        threading.Thread(target=work, daemon=True).start()

    def _connected(self):
        try:
            got = self.connecting.get_nowait()
        except queue.Empty:
            return
        self.connecting = None
        if isinstance(got, Exception):
            self.fail(got)
            return
        self._use(got)
        self.page.enter()
        lost = [f"0x{0x40 + i:02X}" for i, ok in enumerate(got.link.boards) if not ok]
        todo = len(self.cal.missing())
        if lost:
            self.say(f"Connected, but servo board {' and '.join(lost)} isn't answering. Check its SDA, SCL, VCC and "
                     "ground wires, and the A0 jumper on the second board.", "Bad")
        elif todo:
            self.say(f"Connected. All servos are off. {todo} of 14 joints still need calibrating.", "Ok")
        else:
            self.say("Connected and calibrated. All servos are off.", "Ok")

    def fail(self, e):
        """Any error in a button or in the control loop ends up here."""
        self.power_queue.clear()
        self.parking = False
        self.say(str(e) or type(e).__name__, "Bad")
        self._sticky = time.monotonic() + 8
        if not isinstance(e, (LinkError, ValueError)):
            import traceback
            traceback.print_exception(type(e), e, e.__traceback__)
        if not self.robot.link.alive:
            self.robot.close()
            self._use(TorsoRobot(self.cal))

    def power_on(self):
        ready = [n for n in JOINT_NAMES if self.robot.usable(n)]
        if not ready:
            self.say("Calibrate at least one joint first (tab 1).", "Bad")
            return
        if not self.robot.powered:
            # nothing is holding the arms, so they are hanging down: start there to keep the jump small
            self.c.q = pose("rest")
            self.c.set_joints(self.c.q)
            if not self.robot.simulated:
                skipped = 14 - len(ready)
                note = f"\n\n{skipped} joints aren't calibrated and will stay limp." if skipped else ""
                if not messagebox.askokcancel(
                        "Power on arms", "Let both arms hang straight down, like the model on screen, and keep hands "
                        "clear.\n\nServos can't report where they are, so each one jumps to this pose at full speed "
                        "as it switches on." + note):
                    return
        self.power_queue = [n for n in reversed(ready) if n not in self.robot.powered]
        self.page.enter()
        self.say("Powering on, one joint at a time...")

    def stop(self):
        self.power_queue.clear()
        self.parking = False
        self.c.stop()
        self.page.stopped()
        self.say("Stopped. The arms are holding where they are.", "Warn")
        self._sticky = time.monotonic() + 3

    def all_off(self):
        self.power_queue.clear()
        self.parking = False
        self.robot.off()
        self.c.set_joints(self.c.q)
        self.page.stopped()
        self.say("All servos are off.", "Warn")

    def park(self):
        if not self.robot.powered:
            return self.say("The servos are already off.")
        self.tabs.select(self.joint_tab)
        self._tab()
        self.power_queue.clear()
        self.c.set_pose("rest")
        self.joint_tab.show(self.c.goal)
        self.parking = True
        self.say("Lowering the arms...")

    # ------------------------------------------------------------------ loop
    def _tick(self):
        try:
            self._step()
        except Exception as e:
            self.fail(e)
        self.root.after(TICK_MS, self._tick)

    def _step(self):
        now = time.monotonic()
        dt, self._last = min(now - self._last, 0.05), now
        self._ticks += 1
        if self.connecting:
            self._connected()
        if self.stop_flag.is_set():
            self.stop_flag.clear()
            self.stop()
        for e in self.robot.take_events():
            if "no commands" not in e:
                self.power_queue.clear()
                self.c.stop() if self.robot.link.alive else None
                self.page.stopped()
                raise LinkError(self._explain(e))
        if self.power_queue:
            self.power_wait -= 1
            if self.power_wait <= 0:
                name = self.power_queue.pop(0)
                self.robot.power_on({name: self.c.angles_deg()[name]}, gap=0)
                self.power_wait = 8
                if not self.power_queue:
                    self.say(f"{len(self.robot.powered)} joints are on.", "Ok")
        self._dragged()
        status = self.c.tick(dt)
        if self.parking and self.c.settled():
            self.all_off()
            self.say("Arms lowered, servos off.", "Ok")
        self.page.update_status(status)
        if self._ticks % 5 == 0:
            self._show_state(status)
        self._draw()

    @staticmethod
    def _explain(e: str) -> str:
        if "restarted" in e or "lost" in e:
            what = {"0": "Servo board 0x40", "1": "Servo board 0x41"}.get(e[10:11], "The Arduino")
            if "port" in e:
                return "The USB connection to the Arduino was lost."
            did = "stopped answering" if "lost" in e else "restarted"
            return f"{what} {did}, so its servos were switched off. This is usually the supply voltage dipping."
        return f"The Arduino reported: {e}"

    def _show_state(self, status):
        n = len(self.robot.powered)
        where = "Simulation only" if self.robot.simulated else "Connected"
        self.power_lbl.config(text=f"{where} · {n} of 14 on")
        if self.power_queue or self.parking or self.connecting or time.monotonic() < self._sticky:
            return
        worst = int(status.load.argmax())
        if status.blocked:
            self.say("Blocked to avoid a collision: " + "; ".join(status.blocked).replace("_link", "").replace("_", " "),
                     "Warn")
        elif status.load[worst] > 0.7:
            over = status.load[worst] > 1
            self.say(f"{nice(JOINT_NAMES[worst])} needs {status.load[worst]:.0%} of its servo's stall torque to hold "
                     "this pose. " + ("It will sag and overheat, so move out of it." if over else
                                      "The servo will get hot if you stay here."), "Bad" if over else "Warn")
        elif self.message.cget("text").startswith(("Blocked", *map(nice, JOINT_NAMES))):
            self.say("")

    def _dragged(self):
        """Pick up targets the person moved in the 3D window (double-click a box, then Ctrl + right-drag)."""
        if self.viewer is None or self._written is None or self.c.mode != "hands":
            return
        for side in SIDES:
            i = self.model.body(f"target_{side}").mocapid[0]
            pos, quat = self._written[side]
            if np.abs(self.data.mocap_pos[i] - pos).max() > 1e-6:
                self.c.set_hand(side, pos=self.c.kin.to_torso(self.data.mocap_pos[i]))
                self.hand_tab.show(side)
            if np.abs(self.data.mocap_quat[i] - quat).max() > 1e-6:
                m = np.zeros(9)
                mujoco.mju_quat2Mat(m, self.data.mocap_quat[i])
                self.c.set_hand(side, rot=m.reshape(3, 3))       # the torso isn't rotated in the world
                self.hand_tab.show(side)

    def _draw(self):
        if self.viewer is None:
            return
        if not self.viewer.is_running():
            self.viewer = None
            self.say("The 3D window was closed. The sliders still work; restart the app to get it back.")
            return
        with self.viewer.lock():
            self.data.qpos[self.c.kin.qadr] = self.c.q
            hands = self.c.mode == "hands"
            self._written = {}
            for side in SIDES:
                i = self.model.body(f"target_{side}").mocapid[0]
                if hands:
                    t = self.c.targets[side]
                    self.data.mocap_pos[i] = self.c.kin.to_world(t.pos)
                    rot = t.rot if t.keep_rotation else self.c.kin.hand(side)[1]
                    mujoco.mju_mat2Quat(self.data.mocap_quat[i], rot.ravel())
                else:
                    self.data.mocap_pos[i] = (0, 0, -5)          # out of sight
                self._written[side] = (self.data.mocap_pos[i].copy(), self.data.mocap_quat[i].copy())
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            self.page.decorate(self.viewer.user_scn)
        self.viewer.sync()

    def quit(self):
        if self.robot.powered and not self.robot.simulated:
            a = messagebox.askyesnocancel("Close", "Lower the arms before switching the servos off?\n\n"
                                          "Yes: lower, then off.   No: off now, the arms drop.")
            if a is None:
                return
            if a:
                self.c.close(park=True)
        self.robot.close()
        if self.viewer is not None:
            self.viewer.close()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


class Page(ttk.Frame):
    def __init__(self, app: App):
        super().__init__(app.root, padding=14)
        self.app = app

    def enter(self): ...
    def leave(self): ...
    def stopped(self): ...
    def update_status(self, status): ...

    def decorate(self, scene):
        scene.ngeom = 0


# ---------------------------------------------------------------------- 1. calibrate
class CalibrateTab(Page):
    def __init__(self, app):
        super().__init__(app)
        self.name = JOINT_NAMES[0]
        self.jogging = False                       # True while the pulse slider is in charge of this joint
        self.measured: dict[str, dict[str, tuple[float, float]]] = {n: {} for n in JOINT_NAMES}
        self.showing = "A"

        left = ttk.Frame(self)
        left.pack(side="left", fill="y", padx=(0, 18))
        ttk.Label(left, text="Joint", style="Head.TLabel").pack(anchor="w", pady=(0, 4))
        self.list = tk.Listbox(left, height=14, width=24, exportselection=False, activestyle="none",
                               font=("TkDefaultFont", 10), relief="flat", highlightthickness=1)
        self.list.pack()
        self.list.bind("<<ListboxSelect>>", lambda _: self.select(JOINT_NAMES[self.list.curselection()[0]])
                       if self.list.curselection() else None)
        ttk.Label(left, style="Muted.TLabel", wraplength=190, justify="left",
                  text="Work from the shoulder to the hand. Joints you have done stay powered and hold the "
                       "model's pose.").pack(anchor="w", pady=8)

        r = ttk.Frame(self)
        r.pack(side="left", fill="both", expand=True)
        self.title = ttk.Label(r, style="Head.TLabel")
        self.title.pack(anchor="w")
        self.info = ttk.Label(r, style="Muted.TLabel", wraplength=560, justify="left")
        self.info.pack(anchor="w", pady=(0, 8))

        row = ttk.Frame(r)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text="Channel").pack(side="left")
        self.channel = tk.StringVar()
        box = ttk.Spinbox(row, from_=0, to=31, width=4, textvariable=self.channel, command=self.set_channel)
        box.bind("<Return>", lambda _: self.set_channel())
        box.pack(side="left", padx=6)
        self.board = ttk.Label(row, style="Muted.TLabel")
        self.board.pack(side="left")
        self.power_btn = ttk.Button(row, command=self.toggle_power)
        self.power_btn.pack(side="right")

        ttk.Label(r, text="Move the servo until the real joint matches the model", padding=(0, 10, 0, 2)).pack(anchor="w")
        self.pulse = Slider(r, "Pulse", US_MIN, US_MAX, self.jog, unit=" µs", length=380, label_width=7)
        self.pulse.pack(fill="x")
        row = ttk.Frame(r)
        row.pack(pady=4)
        for d in (-50, -10, -5, 5, 10, 50):
            ttk.Button(row, text=f"{d:+d}", width=5, command=lambda d=d: self.jog(self.pulse.get() + d)).pack(side="left", padx=2)
        ttk.Button(row, text="Centre (1500)", command=lambda: self.jog(1500)).pack(side="left", padx=(12, 0))

        grid = ttk.Frame(r, padding=(0, 8, 0, 0))
        grid.pack(fill="x")
        self.angle, self.result, self.show_btn = {}, {}, {}
        for i, k in enumerate("AB"):
            self.show_btn[k] = ttk.Button(grid, text=f"Show pose {k}", command=lambda k=k: self.show_pose(k))
            self.show_btn[k].grid(row=i, column=0, pady=3)
            self.angle[k] = tk.StringVar()
            e = ttk.Entry(grid, textvariable=self.angle[k], width=6, justify="right")
            e.bind("<Return>", lambda _, k=k: self.show_pose(k))
            e.grid(row=i, column=1, padx=(8, 2))
            ttk.Label(grid, text="°").grid(row=i, column=2)
            ttk.Button(grid, text=f"It matches: set {k}", command=lambda k=k: self.measure(k)).grid(row=i, column=3, padx=8)
            self.result[k] = ttk.Label(grid, style="Muted.TLabel")
            self.result[k].grid(row=i, column=4, sticky="w")

        ttk.Separator(r).pack(fill="x", pady=10)
        self.summary = ttk.Label(r, wraplength=560, justify="left")
        self.summary.pack(anchor="w")
        self.check = Slider(r, "Check", -90, 90, self.check_angle, length=380, label_width=7)
        self.check.pack(fill="x", pady=(6, 2))
        row = ttk.Frame(r)
        row.pack(anchor="w", pady=4)
        ttk.Button(row, text="Use this angle as the minimum", command=lambda: self.limit("min_deg")).pack(side="left")
        ttk.Button(row, text="...as the maximum", command=lambda: self.limit("max_deg")).pack(side="left", padx=6)
        ttk.Button(row, text="Full range", command=self.reset_limits).pack(side="left")

    # -------------------------------------------------- page
    def enter(self):
        self.app.c.set_joints(self.app.c.q)
        self.refresh_list()
        self.select(self.name)

    def leave(self):
        self.finish_jog()

    def stopped(self):
        self.refresh()

    def refresh_list(self):
        self.list.delete(0, "end")
        for i, n in enumerate(JOINT_NAMES):
            done = self.app.cal[n].calibrated
            self.list.insert("end", f" {'✓' if done else '   '}  {nice(n)}")
            self.list.itemconfig(i, foreground=OK if done else INK)
        self.list.selection_set(JOINT_NAMES.index(self.name))

    def select(self, name):
        self.finish_jog()
        self.name = name
        a, b = (v * sign(name) for v in REFERENCES[split(name)[1]])
        got = self.measured[name]
        self.angle["A"].set(f"{got['A'][0] if 'A' in got else a:g}")
        self.angle["B"].set(f"{got['B'][0] if 'B' in got else b:g}")
        self.show_pose("A")

    def refresh(self):
        c, robot = self.app.cal[self.name], self.app.robot
        on = self.name in robot.powered
        self.title.config(text=nice(self.name))
        self.info.config(text=f"{c.servo}. The arrow on the model shows the joint's axis: positive angles turn "
                              "anticlockwise when the arrow points at you.")
        self.channel.set(str(c.channel))
        self.board.config(text=f"board 0x{0x40 + c.channel // 16:02X}, output {c.channel % 16}")
        self.power_btn.config(text="Switch this servo off" if on else "Power this servo")
        for k in "AB":
            m = self.measured[self.name].get(k)
            self.result[k].config(text=f"set: {m[0]:g}° at {m[1]:.0f} µs" if m else "")
            self.show_btn[k].state(["pressed" if self.showing == k else "!pressed"])
        lo, hi = c.range_deg()
        self.check.limits(lo, hi)
        if c.calibrated:
            a, b = c.range_us()
            text = (f"Calibrated: {abs(c.us_per_deg):.2f} µs per degree{', reversed' if c.us_per_deg < 0 else ''}. "
                    f"Range {lo:.0f}° to {hi:.0f}° uses {a}-{b} µs.")
            style = "Ok.TLabel"
            expect = SERVOS[c.servo]["us_per_deg"]
            if not 0.7 < abs(c.us_per_deg) / expect < 1.4:
                text += f" That's far from the usual {expect:.1f} for this servo, so check both poses."
                style = "Warn.TLabel"
            elif lo > c.min_deg + 1 or hi < c.max_deg - 1:
                text += (f" The servo runs out before the joint's full {c.min_deg:.0f}° to {c.max_deg:.0f}°. Moving the "
                         "horn a tooth or two may fix that.")
                style = "Warn.TLabel"
            self.summary.config(text=text, style=style)
        else:
            self.summary.config(text="Not calibrated yet. Set pose A, then pose B.", style="Muted.TLabel")

    # -------------------------------------------------- actions
    def _index(self):
        return JOINT_NAMES.index(self.name)

    def set_channel(self):
        try:
            ch = int(self.channel.get())
        except ValueError:
            ch = -1
        if not 0 <= ch <= 31:
            self.channel.set(str(self.app.cal[self.name].channel))
            raise ValueError("Channels are 0-15 on board 0x40 and 16-31 on board 0x41.")
        self.finish_jog()
        self.app.robot.set_channel(self.name, ch)
        self.app.cal.save()
        self.refresh()

    def toggle_power(self):
        robot, c = self.app.robot, self.app.cal[self.name]
        if self.name in robot.powered:
            robot.off(self.name)
            self.finish_jog()
        elif c.calibrated:
            robot.power_on({self.name: self.app.c.angles_deg()[self.name]}, gap=0)
        else:
            self.jog(1500)
        self.refresh()

    def jog(self, us):
        us = min(max(us, US_MIN), US_MAX)
        if not self.jogging and not self.app.robot.simulated and self.name not in self.app.robot.powered:
            us = min(max(us, 1400), 1600)          # first power-up of an unknown servo: stay near its middle
        self.app.robot.jog(self.name, us)
        self.pulse.set(us)
        if not self.jogging:
            self.jogging = True
            self.refresh()

    def finish_jog(self):
        """Hand the joint back to angle control, carrying on from where the pulse slider left it."""
        if not self.jogging:
            return
        self.jogging = False
        c, ctl, i = self.app.cal[self.name], self.app.c, self._index()
        if c.calibrated:
            ctl.q[i] = np.radians(np.clip(c.to_deg(self.pulse.get()), *c.range_deg()))
            ctl.set_joints(ctl.q)
        self.app.robot.end_jog()

    def _pose(self, deg):
        """Reference pose for the model: this joint at deg, the rest of its arm straight ahead."""
        side, joint = split(self.name)
        q = pose("rest")
        q[self.app.c.kin.arm[side]] = 0
        if joint == "shoulder_roll":               # straight arm: a bent elbow would overload the yaw servo
            q[JOINT_NAMES.index(f"{side}_elbow")] = np.radians(90)
        q[self._index()] = np.radians(deg)
        return q

    def show_pose(self, k):
        try:
            deg = float(self.angle[k].get())
        except ValueError:
            raise ValueError("Type the pose angle as a number of degrees.") from None
        lo, hi = self.app.cal[self.name].min_deg, self.app.cal[self.name].max_deg
        if not lo <= deg <= hi:
            raise ValueError(f"{nice(self.name)} only goes from {lo:.0f}° to {hi:.0f}°.")
        self.showing = k
        q = self._pose(deg)
        self.app.c.set_joints(q)
        self.app.c.goal[self._index()] = q[self._index()]       # not limited by the old calibration
        if not self.jogging:
            self.pulse.set(min(max(self.app.cal[self.name].to_us(deg), US_MIN), US_MAX))
        self.check.set(deg)
        self.refresh()

    def measure(self, k):
        if not self.jogging:
            raise ValueError("Power this servo and move the pulse slider until the joint matches, then set the pose.")
        if self.showing != k:
            raise ValueError(f"The model is showing pose {self.showing}. Press Show pose {k} first.")
        deg = float(self.angle[k].get())
        if abs(np.degrees(self.app.c.q[self._index()]) - deg) > 0.5:
            raise ValueError(f"The model hasn't reached {deg:g}° yet. Press Show pose {k} and wait until it stops.")
        self.measured[self.name][k] = (deg, self.pulse.get())
        got = self.measured[self.name]
        if len(got) < 2:
            other = "B" if k == "A" else "A"
            self.app.say(f"Pose {k} set. Now press Show pose {other} and match that one.", "Ok")
            self.refresh()
            return
        zero, slope = two_point(*got["A"], *got["B"])
        c = self.app.cal[self.name]
        old = (c.us_at_zero, c.us_per_deg, c.calibrated)
        c.us_at_zero, c.us_per_deg, c.calibrated = round(zero, 1), round(slope, 4), True
        lo, hi = c.range_deg()
        if hi - lo < 5:
            c.us_at_zero, c.us_per_deg, c.calibrated = old
            raise ValueError("Those two poses leave the joint no usable range. Set them again.")
        self.app.cal.save()
        self.app.c.refresh_limits()
        self.finish_jog()
        self.refresh_list()
        self.refresh()
        left = len(self.app.cal.missing())
        self.app.say(f"{nice(self.name)} is calibrated and saved. " +
                     (f"{left} to go." if left else "That was the last one: go to the Joints tab."), "Ok")

    def check_angle(self, deg):
        c = self.app.cal[self.name]
        if not c.calibrated and not self.app.robot.simulated:
            raise ValueError("Set poses A and B first.")
        self.finish_jog()
        self.app.c.set_joints(self._pose(deg))
        if c.calibrated:
            self.pulse.set(c.to_us(deg))

    def limit(self, which):
        c = self.app.cal[self.name]
        if not c.calibrated:
            raise ValueError("Set poses A and B first.")
        deg, old = round(self.check.get(), 1), getattr(c, which)
        setattr(c, which, deg)
        if c.max_deg - c.min_deg < 5:
            setattr(c, which, old)
            raise ValueError("The minimum has to be below the maximum.")
        self._limits_changed()

    def reset_limits(self):
        c = self.app.cal[self.name]
        c.min_deg, c.max_deg = (round(v, 1) for v in np.degrees(self.app.c.kin.range[self._index()]))
        self._limits_changed()

    def _limits_changed(self):
        self.app.cal.save()
        self.app.c.refresh_limits()
        self.app.robot.push_limits(self.name)
        self.refresh()

    def decorate(self, scene):
        """An arrow along the joint's axis."""
        m, d = self.app.model, self.app.data
        j = m.joint(f"{self.name}_joint").id
        a, ax = d.xanchor[j], d.xaxis[j]
        scene.ngeom = 1
        mujoco.mjv_initGeom(scene.geoms[0], mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.array([0.95, 0.55, 0.05, 1], np.float32))
        mujoco.mjv_connector(scene.geoms[0], mujoco.mjtGeom.mjGEOM_ARROW, 0.008, a - 0.02 * ax, a + 0.16 * ax)


# ---------------------------------------------------------------------- 2. joints
class JointsTab(Page):
    def __init__(self, app):
        super().__init__(app)
        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 10))
        ttk.Label(top, text="Poses").pack(side="left")
        for name in POSES:
            ttk.Button(top, text=name.capitalize(), command=lambda n=name: self.go(n)).pack(side="left", padx=(6, 0))
        self.mirror = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Move both arms together", variable=self.mirror).pack(side="right")
        cols = ttk.Frame(self)
        cols.pack(fill="both", expand=True)
        self.sliders = {}
        for k, side in enumerate(SIDES):
            f = ttk.Frame(cols)
            f.grid(row=0, column=k, sticky="nsew", padx=(0, 24) if k == 0 else 0)
            cols.columnconfigure(k, weight=1)
            ttk.Label(f, text=f"{side.capitalize()} arm", style="Head.TLabel").pack(anchor="w", pady=(0, 6))
            for joint in JOINTS:
                n = f"{side}_{joint}"
                self.sliders[n] = Slider(f, nice(joint), -90, 90, lambda v, n=n: self.moved(n, v))
                self.sliders[n].pack(fill="x", pady=5)
        self.speed = Slider(self, "Speed", 5, 90, self.set_speed, unit="°/s", length=300)
        self.speed.pack(anchor="w", pady=(14, 0))
        self.speed.set(app.c.joint_speed)

    def set_speed(self, v):
        self.app.c.joint_speed = v

    def enter(self):
        c = self.app.c
        for i, n in enumerate(JOINT_NAMES):
            self.sliders[n].limits(*np.degrees(c.limits[i]))
            self.sliders[n].scale.state(["disabled" if not self.app.robot.usable(n) else "!disabled"])
        c.set_joints(c.q)
        self.show(c.goal)

    def stopped(self):
        self.show(self.app.c.goal)

    def show(self, q):
        for i, n in enumerate(JOINT_NAMES):
            self.sliders[n].set(np.degrees(q[i]))

    def go(self, name):
        q = pose(name)
        q[self.app.c.locked()] = self.app.c.q[self.app.c.locked()]
        self.app.parking = False
        self.app.c.set_joints(q)
        self.show(self.app.c.goal)

    def moved(self, name, deg):
        self.app.parking = False
        q = self.app.c.goal.copy()
        q[JOINT_NAMES.index(name)] = np.radians(deg)
        if self.mirror.get():
            side, joint = split(name)
            other = f"{'right' if side == 'left' else 'left'}_{joint}"
            if self.app.robot.usable(other):
                q[JOINT_NAMES.index(other)] = np.radians(-deg if joint in MIRRORED else deg)
        self.app.c.set_joints(q)
        if self.mirror.get():
            self.show(self.app.c.goal)


# ---------------------------------------------------------------------- 3. hands
class HandsTab(Page):
    AXES = (("Forward", 0, 55), ("Left", -60, 60), ("Up", -30, 75))        # cm from the waist

    def __init__(self, app):
        super().__init__(app)
        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 10))
        ttk.Label(top, style="Muted.TLabel", wraplength=560, justify="left",
                  text="Move a hand with its sliders, or in the 3D window: double-click its box, then hold Ctrl and "
                       "drag with the right mouse button (left button turns it). Distances are from the waist.").pack(side="left")
        self.mirror = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Move both hands together", variable=self.mirror).pack(side="right", anchor="n")
        cols = ttk.Frame(self)
        cols.pack(fill="both", expand=True)
        self.pos, self.rpy, self.keep, self.err = {}, {}, {}, {}
        for k, side in enumerate(SIDES):
            f = ttk.Frame(cols)
            f.grid(row=0, column=k, sticky="nsew", padx=(0, 24) if k == 0 else 0)
            cols.columnconfigure(k, weight=1)
            colour = "green" if side == "left" else "red"
            ttk.Label(f, text=f"{side.capitalize()} hand ({colour} box)", style="Head.TLabel").pack(anchor="w", pady=(0, 6))
            self.pos[side] = [Slider(f, label, lo, hi, lambda _, s=side: self.moved(s), unit=" cm", digits=1)
                              for label, lo, hi in self.AXES]
            for s in self.pos[side]:
                s.pack(fill="x", pady=5)
            self.keep[side] = tk.BooleanVar(value=False)
            ttk.Checkbutton(f, text="Also hold the hand at this angle", variable=self.keep[side],
                            command=lambda s=side: self.keep_changed(s)).pack(anchor="w", pady=(10, 2))
            self.rpy[side] = [Slider(f, label, lo, hi, lambda _, s=side: self.turned(s))
                              for label, lo, hi in (("Roll", -180, 180), ("Pitch", -89, 89), ("Yaw", -180, 180))]
            for s in self.rpy[side]:
                s.pack(fill="x", pady=5)
            self.err[side] = ttk.Label(f, style="Muted.TLabel")
            self.err[side].pack(anchor="w", pady=(8, 0))
        self.speed = Slider(self, "Hand speed", 2, 40, self.set_speed, unit=" cm/s", length=300)
        self.speed.pack(anchor="w", pady=(14, 0))
        self.speed.set(app.c.hand_speed * 100)

    def set_speed(self, v):
        self.app.c.hand_speed = v / 100

    def enter(self):
        self.app.c.follow_hands()
        for side in SIDES:
            self.show(side)

    stopped = enter

    def show(self, side):
        t = self.app.c.targets[side]
        for s, v in zip(self.pos[side], t.pos):
            s.set(v * 100)
        for s, v in zip(self.rpy[side], np.degrees(mat_to_rpy(t.rot))):
            s.set(v)
            s.scale.state(["!disabled" if t.keep_rotation else "disabled"])
        self.keep[side].set(t.keep_rotation)

    def _other(self, side):
        return "right" if side == "left" else "left"

    def moved(self, side):
        p = np.array([s.get() for s in self.pos[side]]) / 100
        self.app.c.set_hand(side, pos=p)
        if self.mirror.get():
            self.app.c.set_hand(self._other(side), pos=p * (1, -1, 1))
            self.show(self._other(side))

    def turned(self, side):
        r, p, y = np.radians([s.get() for s in self.rpy[side]])
        self.app.c.set_hand(side, rot=rpy_to_mat(r, p, y))
        if self.mirror.get():
            self.app.c.set_hand(self._other(side), rot=rpy_to_mat(-r, p, -y))
            self.show(self._other(side))

    def keep_changed(self, side):
        c = self.app.c
        for s in (SIDES if self.mirror.get() else (side,)):
            rot = c.kin.hand(s, c.q)[1].copy()        # start from the hand's angle now
            c.set_hand(s, rot=rot, keep_rotation=self.keep[side].get())
            c.targets[s].keep_rotation = self.keep[side].get()
            self.show(s)

    def update_status(self, status):
        if self.app._ticks % 5:
            return
        for side, e in status.reach_error.items():
            if e < 0.005:
                self.err[side].config(text="On target", style="Ok.TLabel")
            else:
                self.err[side].config(text=f"{e * 100:.1f} cm to go", style="Muted.TLabel")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Calibrate and control the OpenG1 torso.")
    ap.add_argument("--port", help="Arduino serial port, e.g. /dev/ttyACM0 or COM5 (or pick it in the window)")
    ap.add_argument("--calibration", default=DEFAULT_FILE, help="calibration file (default: ./%(default)s)")
    ap.add_argument("--no-viewer", action="store_true", help="don't open the MuJoCo window")
    a = ap.parse_args(argv)
    App(a.calibration, a.port, viewer=not a.no_viewer).run()


if __name__ == "__main__":
    main()
