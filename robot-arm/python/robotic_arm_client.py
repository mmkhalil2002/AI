"""Windows desktop client with an independent, embedded simulator."""
import asyncio
import json
import os
import queue
import threading
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets as Qt
from websockets.asyncio.client import connect

from robotic_arm import StartupError
from robotic_arm.protocol import MOTORS, VERSION, fingerprint, home, load_config, number
from robotic_arm.settings import load_settings
from robotic_arm.trajectory import load_recording, save_recording
from robotic_arm_simulator import FLOOR_COLORS, SHAPES, Simulator


class Network(QtCore.QThread):
    changed = QtCore.Signal(dict)
    failed = QtCore.Signal(str)

    def __init__(self, uri, token, rate, digest):
        super().__init__()
        self.uri, self.token, self.rate = uri, token, rate
        self.digest = digest
        self.controls = queue.SimpleQueue()
        self.lock = threading.Lock()
        self.latest = None
        self.ending = threading.Event()

    def send(self, command, **fields):
        with self.lock:
            if command == "move":
                self.latest = (command, fields)
            else:
                if command in ("disarm", "stop", "emergency_stop"):
                    self.latest = None
                    pending_emergency = False
                    while not self.controls.empty():
                        pending_emergency |= self.controls.get_nowait()[0] == "emergency_stop"
                    if pending_emergency:
                        command = "emergency_stop"
                self.controls.put((command, fields))

    def run(self):
        try:
            asyncio.run(self.session())
        except Exception as exc:
            self.failed.emit(str(exc))

    async def session(self):
        async with connect(self.uri, additional_headers={"Authorization": f"Bearer {self.token}"},
                           open_timeout=3, close_timeout=.25, max_size=8192) as socket:
            seq = 1
            heartbeat = 0
            next_move = 0
            await socket.send(json.dumps(dict(version=VERSION, seq=seq, command="hello")))
            hello = json.loads(await asyncio.wait_for(socket.recv(), timeout=.75))
            if hello.get("version") != VERSION or hello.get("seq") != seq or not hello.get("accepted"):
                raise ValueError("Server protocol negotiation failed.")
            if hello.get("motion_digest") != self.digest:
                raise ValueError("Server motion configuration differs. Check the shared .env and motor calibration.")
            self.changed.emit(hello)
            while not self.ending.is_set():
                now = time.monotonic()
                request = None
                with self.lock:
                    if not self.controls.empty():
                        request = self.controls.get_nowait()
                    elif now >= next_move:
                        request, self.latest = self.latest, None
                if request is None and now >= heartbeat:
                    request = "heartbeat", {}
                if request:
                    command, fields = request
                    if command == "move":
                        next_move = now + 1/self.rate
                    seq += 1
                    await socket.send(json.dumps(dict(version=VERSION, seq=seq, command=command, **fields)))
                    response = json.loads(await asyncio.wait_for(socket.recv(), timeout=.75))
                    if response.get("version") != VERSION or response.get("type") != "ack":
                        raise ValueError("Unexpected server response")
                    if response.get("accepted") and response.get("seq") != seq:
                        raise ValueError("Unexpected acknowledgment sequence")
                    self.changed.emit(response)
                    heartbeat = time.monotonic() + .04
                await asyncio.sleep(.01)


BUTTON_HELP = {
    "Simulator": "Switch to offline simulation and disarm any connected robot.",
    "Real Robot": "Select synchronized mode. Connecting and arming are separate steps.",
    "Settings": "View model and calibration details.",
    "Record": "Start recording motor targets and speed.",
    "Save Recording": "Stop recording and choose where to save the motion file.",
    "Replay": "Load a saved motion recording. Press Run to play it.",
    "Help": "Show camera, scene objects, and robot connection instructions.",
    "Exit": "Close the robotic arm client.",
    "Orbit": "Drag the viewport to rotate the camera around the arm.",
    "Pan": "Drag the floor and robot together left, right, up, or down in the viewport.",
    "Zoom in": "Move the camera closer.",
    "Zoom out": "Move the camera farther away.",
    "Front": "View the arm from the front.",
    "Side": "View the arm from the side.",
    "Top": "View the arm from above.",
    "Reset": "Restore the default camera view.",
    "Joints": "Show or hide motor labels on the 3D arm.",
    "Connect": "Connect to the robot server using the host and port shown.",
    "Disconnect": "Close the server connection and stop sending motor targets.",
    "Home": "Move the arm toward its configured home position.",
    "Calibrate": "Show the active calibration and instructions for commissioning the hardware.",
    "Limits": "Show the allowed range for each motor.",
    "Speed": "Focus the speed slider so you can adjust the movement speed.",
    "Stop": "Stop the current movement and disarm the connected robot.",
    "Emergency Stop": "Latch an emergency stop. Reset Fault is required before motion can resume.",
    "Run": "Resume simulation, play a loaded recording, or send targets if the robot is armed.",
    "Pause": "Pause simulation and playback, and disarm the connected robot.",
}

VIEWPORT_SYMBOLS = {
    "Orbit": "⟳",
    "Pan": "✥",
    "Zoom in": "",
    "Zoom out": "",
    "Front": "▣",
    "Side": "◧",
    "Top": "⬒",
    "Reset": "↺",
    "Joints": "⚬",
}


def describe_button(widget, label, description=None):
    widget.setText(VIEWPORT_SYMBOLS.get(label, label))
    tooltip = description if description is not None else BUTTON_HELP[label]
    if label in VIEWPORT_SYMBOLS:
        widget.setAccessibleName(label)
        widget.setProperty("viewportTool", True)
        tooltip = f"{label}. {tooltip}"
    widget.setToolTip(tooltip)


def button(layout, label, callback, role="", *, description=None):
    widget = Qt.QPushButton()
    describe_button(widget, label, description)
    if role:
        widget.setProperty("role", role)
    widget.clicked.connect(lambda checked=False: callback())
    layout.addWidget(widget)
    return widget


class TouchSlider(Qt.QSlider):
    def __init__(self):
        super().__init__(QtCore.Qt.Orientation.Horizontal)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_AcceptTouchEvents)
        self.setMinimumHeight(28)
        self.touch_id = None

    def event(self, event):
        kind = event.type()
        touch = QtCore.QEvent.Type
        if kind not in (touch.TouchBegin, touch.TouchUpdate, touch.TouchEnd, touch.TouchCancel):
            return super().event(event)
        if kind == touch.TouchBegin:
            self.touch_id = event.point(0).id()
        for point in event.points():
            if point.id() == self.touch_id:
                self.set_touch_position(point.position().x())
                if point.state() == QtGui.QEventPoint.State.Released:
                    self.touch_id = None
                break
        if kind in (touch.TouchEnd, touch.TouchCancel):
            self.touch_id = None
        event.accept()
        return True

    def set_touch_position(self, x):
        option = Qt.QStyleOptionSlider()
        self.initStyleOption(option)
        style = self.style()
        control = Qt.QStyle.ComplexControl.CC_Slider
        groove = style.subControlRect(control, option, Qt.QStyle.SubControl.SC_SliderGroove, self)
        handle = style.subControlRect(control, option, Qt.QStyle.SubControl.SC_SliderHandle, self)
        span = groove.width() - handle.width()
        if span > 0:
            position = round(x - groove.left() - (handle.width() - 1) / 2)
            self.setValue(Qt.QStyle.sliderValueFromPosition(
                self.minimum(), self.maximum(), position, span, option.upsideDown))


class Viewport(Qt.QLabel):
    RESOLUTIONS = (
        ("Very Low", 160),
        ("Low", 320),
        ("Medium", 480),
        ("High Medium", 640),
        ("High", 960),
        ("Very High", 1600),
    )

    def __init__(self):
        super().__init__()
        self.setStyleSheet("background-color: #000;")
        self.setMinimumSize(320, 280)
        self.setSizePolicy(Qt.QSizePolicy.Policy.Ignored, Qt.QSizePolicy.Policy.Ignored)
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        startup_width = float(os.environ.get("ARM_RENDER_WIDTH", "320"))
        self.frame_width = min((width for _, width in self.RESOLUTIONS), key=lambda width: abs(width - startup_width))
        self.last_frame_key = None
        self.pan_axes = None
        self.show_joints = True
        self.mode = "Orbit"
        self.drag = None
        self.reset()

    def reset(self):
        self.target = [-.08, -.07, .36]
        self.distance = 1.25
        self.action("Front")

    def action(self, name):
        if name == "Reset":
            self.reset()
        elif name in ("Front", "Side", "Top"):
            self.yaw, self.pitch = {"Front": (0, -5), "Side": (90, -5), "Top": (0, -89)}[name]
        else:
            self.mode = name

    def draw(self, simulator, angles):
        objects = tuple((object_id, item["body"], *(round(value, 3) for vector in
                         simulator.pb.getBasePositionAndOrientation(item["body"]) for value in vector))
                        for object_id, item in simulator.objects.items())
        scene = (self.width(), self.height(), self.frame_width, self.yaw, self.pitch, self.distance, tuple(self.target),
                 tuple(round(angle, 1) for angle in angles.values()), objects, self.show_joints)
        if scene == self.last_frame_key:
            return
        width = self.frame_width
        height = max(1, round(self.height() * width / self.width()))
        view, projection = simulator.camera_matrices(width, height, self.target, self.distance, self.yaw, self.pitch)
        self.pan_axes = view[:12:4], view[1:12:4], projection[5]
        _, _, pixels, depth, _ = simulator.frame(width, height, view, projection)
        pixels = np.array(pixels, dtype=np.uint8, order="C", copy=True).reshape(height, width, 4)
        pixels[np.asarray(depth).reshape(height, width) >= .999999, :3] = 0
        image = QtGui.QImage(pixels.data, width, height, width * 4, QtGui.QImage.Format.Format_RGBA8888)
        pixmap = QtGui.QPixmap.fromImage(image).scaled(self.size(),
                 QtCore.Qt.AspectRatioMode.IgnoreAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation)
        if self.show_joints:
            self.draw_joints(pixmap, simulator.joint_anchors(), view, projection)
        self.setPixmap(pixmap)
        self.last_frame_key = scene

    def draw_joints(self, pixmap, anchors, view, projection):
        transform = np.reshape(projection, (4, 4), order="F") @ np.reshape(view, (4, 4), order="F")
        labels = ("Base rotation", "Shoulder lift", "Elbow bend", "Wrist pitch", "Wrist rotation", "Gripper")
        sides = ([], [])
        width, height = pixmap.width(), pixmap.height()
        for name, label in zip(MOTORS, labels):
            clip = transform @ (*anchors[name], 1)
            if clip[3] <= 0:
                continue
            x, y, z = clip[:3] / clip[3]
            if max(abs(x), abs(y), abs(z)) > 1:
                continue
            point = QtCore.QPointF((1 + x) * width / 2, (1 - y) * height / 2)
            sides[int(x >= 0)].append((point, name, label))

        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        font = self.font()
        font.setPixelSize(12)
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        for right, items in enumerate(sides):
            items.sort(key=lambda item: item[0].y())
            top = 7
            for index, (point, name, label) in enumerate(items):
                tag = f"{name}  {label}"
                tag_width = metrics.horizontalAdvance(tag) + 18
                x = width - tag_width - 9 if right else 9
                y = min(max(top, point.y() - 11), height - 29 - 27 * (len(items) - index - 1))
                top = y + 27
                box = QtCore.QRectF(x, y, tag_width, 22)
                color = QtGui.QColor("#ffc76b" if name in ("M1", "M5") else "#8ad7ff")
                painter.setPen(QtGui.QPen(color, 1.5))
                painter.drawLine(point, QtCore.QPointF(box.left() if right else box.right(), box.center().y()))
                painter.setBrush(QtGui.QColor("#0a2038"))
                painter.drawEllipse(point, 4, 4)
                painter.drawRoundedRect(box, 5, 5)
                painter.drawText(box, QtCore.Qt.AlignmentFlag.AlignCenter, tag)
        painter.end()

    def wheelEvent(self, event):
        self.zoom(event.angleDelta().y() / 120)

    def zoom(self, delta):
        self.distance = min(4, max(.32, self.distance * .90 ** delta))

    def mousePressEvent(self, event):
        self.drag = event.position()

    def mouseMoveEvent(self, event):
        if self.drag is None:
            return
        delta = event.position() - self.drag
        self.drag = event.position()
        if self.mode == "Orbit":
            self.yaw -= delta.x() * .45
            self.pitch = max(-89, min(40, self.pitch - delta.y() * .45))
        elif self.mode == "Pan":
            if self.pan_axes is not None:
                right, up, vertical_scale = self.pan_axes
                scale = 2 * self.distance / (self.height() * vertical_scale)
                self.target = [
                    value + scale * (-delta.x() * horizontal + delta.y() * vertical)
                    for value, horizontal, vertical in zip(self.target, right, up)
                ]

    def mouseReleaseEvent(self, event):
        self.drag = None


class Window(Qt.QMainWindow):
    def __init__(self, config, settings=None):
        super().__init__()
        self.config = config
        self.settings = settings or load_settings()
        self.sim = Simulator(config, self.settings)
        self.goal = self.settings.initial_targets(config)
        self.worker = None
        self.status = {}
        self.last_ack = 0
        self.last_sent = None
        self.sync = self.armed = self.arm_pending = self.latched = self.paused = False
        self.recording = None
        self.playback = None
        self.paused_offset = None
        self.frames = None
        self.play_index = 0
        self.last_tick = time.monotonic()
        self.setWindowTitle("Robotic Arm Control")
        self.resize(1440, 850)
        root = Qt.QWidget()
        self.setCentralWidget(root)
        outer = Qt.QVBoxLayout(root)
        header = Qt.QFrame()
        header.setObjectName("header")
        bar = Qt.QHBoxLayout(header)
        title = Qt.QLabel("Robotic Arm Control")
        title.setObjectName("title")
        bar.addWidget(title)
        self.sim_nav = button(bar, "Simulator", lambda: self.mode(False))
        self.real_nav = button(bar, "Real Robot", lambda: self.mode(True))
        self.sim_nav.setCheckable(True)
        self.real_nav.setCheckable(True)
        button(bar, "Settings", self.show_settings)
        self.record_button = button(bar, "Record", self.record, "record")
        button(bar, "Replay", self.load)
        button(bar, "Help", self.help)
        bar.addStretch()
        button(bar, "Exit", self.close)
        outer.addWidget(header)
        split = Qt.QSplitter()
        outer.addWidget(split, 1)
        scroll = Qt.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)
        sidebar = Qt.QWidget()
        self.controls = Qt.QVBoxLayout(sidebar)
        scroll.setWidget(sidebar)
        split.addWidget(scroll)
        self.connection()
        self.viewport = Viewport()
        self.viewport_controls()
        self.motors()
        self.objects()
        self.controls.addStretch()
        stage = Qt.QFrame()
        stage.setObjectName("stage")
        stage_layout = Qt.QHBoxLayout(stage)
        tools = Qt.QVBoxLayout()
        stage_layout.addLayout(tools)
        stage_layout.addWidget(self.viewport, 1)
        camera_modes = Qt.QButtonGroup(self)
        for name in ("Orbit", "Pan"):
            control = button(tools, name, lambda name=name: self.viewport.action(name))
            control.setCheckable(True)
            camera_modes.addButton(control)
            control.setChecked(name == "Orbit")
        for name, step in (("Zoom in", 1), ("Zoom out", -1)):
            control = button(tools, name, lambda step=step: self.viewport.zoom(step))
            control.setIcon(self.zoom_icon(step > 0))
            control.setIconSize(QtCore.QSize(22, 22))
        for name in ("Front", "Side", "Top", "Reset"):
            button(tools, name, lambda name=name: self.viewport.action(name))
        joint_labels = button(tools, "Joints", lambda: setattr(self.viewport, "show_joints", joint_labels.isChecked()))
        joint_labels.setCheckable(True)
        joint_labels.setChecked(True)
        tools.addStretch()
        split.addWidget(stage)
        split.setSizes([400, 990])
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        self.toolbar(outer)
        self.mode(self.settings.client_mode == "synchronized")
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        fps = number(float(os.environ.get("ARM_FPS", "24")), 5, 60)
        self.timer.start(round(1000/fps))

    def group(self, title):
        group = Qt.QGroupBox(title)
        self.controls.addWidget(group)
        return Qt.QVBoxLayout(group)

    def viewport_controls(self):
        layout = self.group("Viewport")
        label = Qt.QLabel("Resolution")
        menu = Qt.QComboBox()
        menu.setAccessibleName("Viewport resolution")
        label.setBuddy(menu)
        for name, width in self.viewport.RESOLUTIONS:
            menu.addItem(name, width)
        menu.setCurrentIndex(menu.findData(self.viewport.frame_width))
        menu.currentIndexChanged.connect(lambda index: setattr(self.viewport, "frame_width", menu.itemData(index)))
        layout.addWidget(label)
        layout.addWidget(menu)
        floor_label = Qt.QLabel("Floor color")
        floor_menu = Qt.QComboBox()
        floor_menu.setAccessibleName("Floor color")
        floor_label.setBuddy(floor_menu)
        floor_menu.addItems(list(FLOOR_COLORS))
        floor_menu.currentTextChanged.connect(self.set_floor_color)
        size_label = Qt.QLabel("Square size")
        size_menu = Qt.QComboBox()
        size_menu.setAccessibleName("Checkerboard square size")
        size_label.setBuddy(size_menu)
        for percent in range(100, 0, -10):
            size_menu.addItem(f"{percent}%", percent)
        size_menu.currentIndexChanged.connect(lambda index: self.set_floor_square_size(size_menu.itemData(index)))
        floor_options = Qt.QGridLayout()
        floor_options.addWidget(floor_label, 0, 0)
        floor_options.addWidget(size_label, 0, 1)
        floor_options.addWidget(floor_menu, 1, 0)
        floor_options.addWidget(size_menu, 1, 1)
        layout.addLayout(floor_options)
        checkerboard = Qt.QCheckBox("Checkerboard floor")
        checkerboard.toggled.connect(self.set_floor_checkerboard)
        layout.addWidget(checkerboard)

    def set_floor_color(self, name):
        self.sim.set_floor_color(name)
        self.viewport.last_frame_key = None

    def set_floor_checkerboard(self, enabled):
        self.sim.set_floor_checkerboard(enabled)
        self.viewport.last_frame_key = None

    def set_floor_square_size(self, percent):
        self.sim.set_floor_square_size(percent)
        self.viewport.last_frame_key = None

    def motors(self):
        layout = self.group("Motor Controls (6)")
        grid = Qt.QGridLayout()
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        self.inputs = {}
        motions = {
            "M1": "↔  Left / right",
            "M2": "↕  Up / down",
            "M3": "↕  Up / down",
            "M4": "↕  Up / down",
            "M5": "↷ CW / CCW ↶",
            "M6": "Close / open",
        }
        for row, (name, config) in enumerate(self.config["motors"].items()):
            label = Qt.QLabel(config["label"])
            label.setObjectName("motorLabel")
            grid.addWidget(label, row, 0)
            slider = TouchSlider()
            slider.setRange(round(config["min"]*10), round(config["max"]*10))
            unit = "% open" if name == "M6" else "°"
            detail = f"{config['label']} in " + ("percent open." if name == "M6" else "degrees.")
            if name == "M5":
                detail += " Viewed from the gripper tip toward the wrist, decreasing the angle rotates clockwise and increasing it rotates counterclockwise."
            slider.setAccessibleName(f"{name} {detail}")
            slider.setToolTip(detail)
            slider_column = Qt.QVBoxLayout()
            slider_column.setSpacing(1)
            slider_column.addWidget(slider)
            motion = Qt.QLabel(f"{motions[name]} · {unit}")
            motion.setToolTip(detail)
            motion.setStyleSheet("color: #385777; font-size: 11px; font-weight: 600;")
            motion.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            slider_column.addWidget(motion)
            grid.addLayout(slider_column, row, 1)
            spin = Qt.QDoubleSpinBox()
            spin.setDecimals(1)
            spin.setRange(config["min"], config["max"])
            spin.setSuffix(" %" if name == "M6" else "°")
            spin.setButtonSymbols(Qt.QAbstractSpinBox.ButtonSymbols.NoButtons)
            spin.setKeyboardTracking(False)
            grid.addWidget(spin, row, 2)
            slider.valueChanged.connect(lambda value, spin=spin: spin.setValue(value/10))
            spin.valueChanged.connect(lambda value, name=name: self.set_motor(name, value))
            self.inputs[name] = slider, spin
            self.set_motor(name, self.goal[name])
            reset_column = Qt.QVBoxLayout()
            button(reset_column, "↺", lambda name=name, value=config["home"]: self.set_motor(name, value),
                   description=f"Return {name} {config['label']} to its configured home value.")
            grid.addLayout(reset_column, row, 3)

    def set_motor(self, name, value):
        self.goal[name] = value
        for widget, display in zip(self.inputs[name], (round(value*10), value)):
            with QtCore.QSignalBlocker(widget):
                widget.setValue(display)

    def objects(self):
        layout = self.group("Objects (Simulator)")
        shape_row = Qt.QHBoxLayout()
        layout.addLayout(shape_row)
        self.checks = {}
        self.scene_objects = {}
        for name, (_, color) in SHAPES.items():
            check = Qt.QCheckBox(name)
            rgb = QtGui.QColor.fromRgbF(*color).name()
            check.setIcon(self.shape_icon(name, QtGui.QColor(rgb)))
            check.setStyleSheet(f"QCheckBox {{border-bottom: 3px solid {rgb}; padding: 7px 2px;}}")
            check.setToolTip(f"Check to add a {name.lower()}. Uncheck to remove it.")
            check.toggled.connect(lambda checked, name=name: self.toggle_object(name, checked))
            shape_row.addWidget(check)
            self.checks[name] = check

    @staticmethod
    def zoom_icon(zoom_in):
        pixmap = QtGui.QPixmap(22, 22)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        pen = QtGui.QPen(QtCore.Qt.GlobalColor.white, 2)
        pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawEllipse(2, 2, 13, 13)
        painter.drawLine(14, 14, 19, 19)
        center = 8.5
        half_span = 4 if zoom_in else 1.5
        start, end = center - half_span, center + half_span
        painter.drawLine(QtCore.QPointF(start, center), QtCore.QPointF(end, center))
        painter.drawLine(QtCore.QPointF(center, start), QtCore.QPointF(center, end))
        painter.end()
        return QtGui.QIcon(pixmap)

    @staticmethod
    def shape_icon(name, color):
        pixmap = QtGui.QPixmap(22, 22)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(color.darker(150))
        painter.setBrush(color)
        if name == "Ball":
            light = QtGui.QRadialGradient(8, 7, 13)
            light.setColorAt(0, color.lighter(160))
            light.setColorAt(1, color.darker(140))
            painter.setBrush(light)
            painter.drawEllipse(3, 3, 16, 16)
        else:
            width = 16 if name == "Block" else 13
            height = 7 if name == "Block" else 12
            painter.drawRoundedRect(2, 7, width, height, 2 if name == "Cylinder" else 0,
                                    2 if name == "Cylinder" else 0)
            painter.setBrush(color.lighter(145))
            if name == "Cylinder":
                painter.drawEllipse(2, 4, width, 6)
            else:
                painter.drawPolygon(QtGui.QPolygon([
                    QtCore.QPoint(x, y) for x, y in ((2, 7), (6, 4), (width+6, 4), (width+2, 7))
                ]))
        painter.end()
        return QtGui.QIcon(pixmap)

    def connection(self):
        layout = self.group("Connection & Status")
        panel = layout.parentWidget()
        panel.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.ActionsContextMenu)
        panel.setToolTip("Right-click the panel for robot safety controls.")
        self.arm_action = panel.addAction("Arm", self.arm)
        self.arm_action.setEnabled(False)
        panel.addAction("Disarm", lambda: self.inhibit("disarm"))
        panel.addAction("Reset Fault", self.reset_fault)
        row = Qt.QHBoxLayout()
        layout.addLayout(row)
        self.host = Qt.QLineEdit(self.settings.host)
        self.host.setPlaceholderText("Raspberry Pi host")
        row.addWidget(self.host, 1)
        self.port = Qt.QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(self.settings.port)
        row.addWidget(self.port)
        self.connect_button = button(row, "Connect", self.toggle_connect)
        self.connection_label = Qt.QLabel()
        self.connection_label.setWordWrap(True)
        layout.addWidget(self.connection_label)
        self.message = Qt.QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)

    def toolbar(self, outer):
        row = Qt.QHBoxLayout()
        outer.addLayout(row)
        button(row, "Home", self.go_home, "primary")
        button(row, "Calibrate", self.settings)
        button(row, "Limits", self.limits)
        button(row, "Speed", lambda: self.speed.setFocus())
        row.addStretch()
        button(row, "Stop", lambda: self.inhibit("stop"), "stop")
        button(row, "Emergency Stop", self.emergency, "stop")
        button(row, "Run", self.resume, "run")
        button(row, "Pause", self.pause)
        self.speed = TouchSlider()
        self.speed.setRange(1, 100)
        self.speed.setValue(round(self.settings.speed))
        self.speed.setMaximumWidth(180)
        row.addWidget(self.speed)
        self.speed_label = Qt.QLabel()
        row.addWidget(self.speed_label)

    def toggle_object(self, name, checked):
        if self.armed or self.sync:
            self.inhibit("disarm")
        if checked:
            try:
                self.scene_objects[name] = self.sim.add(name)
            except ValueError as exc:
                self.message.setText(str(exc))
                with QtCore.QSignalBlocker(self.checks[name]):
                    self.checks[name].setChecked(False)
        else:
            self.sim.remove(self.scene_objects.pop(name))

    def mode(self, sync):
        changed = sync != self.sync
        if not sync and self.sync:
            self.inhibit("disarm")
            if self.worker:
                self.worker.ending.set()
        self.sync = sync
        self.sim_nav.setChecked(not sync)
        self.real_nav.setChecked(sync)
        if changed and sync and self.settings.auto_sync and not self.worker and os.environ.get("ARM_TOKEN"):
            self.toggle_connect()

    def toggle_connect(self):
        if self.worker:
            self.worker.ending.set()
            self.armed = self.arm_pending = False
            self.playback = self.paused_offset = None
            return
        if not self.sync:
            self.message.setText("Select Real Robot in the top bar to connect.")
            return
        token = os.environ.get("ARM_TOKEN", "")
        if not token:
            self.message.setText("Set ARM_TOKEN in the process environment before connecting.")
            return
        scheme = os.environ.get("ARM_SCHEME", "ws")
        host = self.host.text().strip()
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        rate = number(float(os.environ.get("ARM_RATE", "20")), 2, 50)
        self.worker = Network(f"{scheme}://{host}:{self.port.value()}", token, rate, self.sim.arm.readiness.digest)
        self.worker.changed.connect(self.ack)
        self.worker.failed.connect(self.message.setText)
        self.worker.finished.connect(self.disconnected)
        self.last_ack = 0
        self.arm_pending = False
        describe_button(self.connect_button, "Disconnect")
        self.worker.start()

    def disconnected(self):
        self.worker.deleteLater()
        self.worker = None
        self.status = {}
        self.armed = self.arm_pending = False
        self.playback = self.paused_offset = None
        describe_button(self.connect_button, "Connect")

    def ack(self, status):
        self.status = status
        self.last_ack = time.monotonic()
        if status.get("fault") or status.get("error"):
            self.message.setText(status.get("fault") or status["error"])
        if status.get("state") != "armed":
            if status.get("command") == "arm":
                self.arm_pending = False
            if self.armed or status.get("state") in ("fault", "emergency_stop"):
                self.playback = self.paused_offset = None
            self.armed = False
        elif self.sync and status.get("command") == "arm" and status.get("accepted") and self.arm_pending:
            self.armed = True
            self.arm_pending = False
            self.last_sent = None

    def arm(self):
        if not self.worker or not self.sync or self.latched or self.status.get("state") != "disarmed":
            return
        calibration = fingerprint(self.config)
        if self.status.get("calibration") != calibration:
            self.message.setText("Client and server calibration fingerprints differ.")
            return
        hardware = self.status.get("backend") == "pca9685"
        confirmation = not hardware or Qt.QMessageBox.question(
            self, "Confirm initial pose", "Is the physical arm at the configured home pose, with the workspace clear?"
        ) == Qt.QMessageBox.StandardButton.Yes
        if confirmation:
            self.arm_pending = True
            self.paused = True
            self.worker.send("arm", calibration=calibration, motion_digest=self.sim.arm.readiness.digest,
                             initial_pose_confirmed=hardware)
            self.message.setText("Press Run to start synchronized targets after arming.")

    def inhibit(self, command):
        was_arming = self.arm_pending
        self.armed = self.arm_pending = False
        self.last_sent = None
        self.playback = self.paused_offset = None
        if self.worker and (command != "disarm" or was_arming or self.status.get("state") == "armed"):
            self.worker.send(command)
        if command != "disarm":
            self.paused = True
            if command == "emergency_stop":
                self.sim.arm.emergency_stop()
            else:
                self.sim.arm.stop()
            for name, value in self.sim.measured_simulation().items():
                motor = self.config["motors"][name]
                self.set_motor(name, max(motor["min"], min(motor["max"], value)))
            self.sim.arm._seed(self.goal)
            self.sim.last_target = None

    def emergency(self):
        self.latched = True
        self.inhibit("emergency_stop")

    def reset_fault(self):
        if Qt.QMessageBox.question(self, "Reset Fault", "Reset the latched stop or fault?") != Qt.QMessageBox.StandardButton.Yes:
            return
        self.sim.arm.reset_fault()
        self.latched = False
        if self.worker and self.status.get("state") in ("fault", "emergency_stop"):
            self.worker.send("reset")

    def pause(self):
        offset = self.paused_offset if self.playback is None else time.monotonic() - self.playback
        self.paused = True
        self.inhibit("disarm")
        self.paused_offset = offset

    def go_home(self):
        if self.latched:
            return
        self.playback = self.paused_offset = None
        for name, value in home(self.config).items():
            self.set_motor(name, value)
        self.paused = False

    def resume(self):
        if not self.latched:
            self.paused = False
            if self.frames and self.playback is None:
                self.start_playback()

    def start_playback(self):
        offset = self.paused_offset
        if self.armed and Qt.QMessageBox.question(
            self, "Authorize physical replay", "Send this validated recording to the armed controller?"
        ) != Qt.QMessageBox.StandardButton.Yes:
            self.inhibit("disarm")
        self.playback = time.monotonic() - (offset or 0)
        self.paused_offset = None
        if offset is None:
            self.play_index = 0

    def record(self):
        if self.recording is None:
            self.recording = time.monotonic()
            self.capture = []
            describe_button(self.record_button, "Save Recording")
        else:
            self.recording = None
            describe_button(self.record_button, "Record")
            path, _ = Qt.QFileDialog.getSaveFileName(self, "Save Recording", "arm.json", "JSON (*.json)")
            if path and self.capture:
                try:
                    save_recording(path, self.config, self.capture)
                except (OSError, ValueError) as exc:
                    self.message.setText(str(exc))

    def load(self):
        path, _ = Qt.QFileDialog.getOpenFileName(self, "Open Recording", "", "JSON (*.json)")
        if path:
            try:
                frames = load_recording(path, self.config)
                self.playback = self.paused_offset = None
                self.frames = frames
                self.message.setText("Recording loaded. Press Run to replay.")
            except (OSError, ValueError) as exc:
                self.message.setText(str(exc))

    def show_settings(self):
        Qt.QMessageBox.information(self, "Configuration and Calibration",
            f"Model: {self.config['model']}\nCalibration: {self.config['calibration']}\n"
            "Host and port are in Connection & Status. Update installation settings in the client environment file. "
            "Calibrate individual servos during hardware commissioning, then load the same motor configuration on both systems.")

    def limits(self):
        Qt.QMessageBox.information(self, "Motor Limits", "\n".join(
            f"{key} {m['label']}: {m['min']} to {m['max']}" for key, m in self.config["motors"].items()))

    def help(self):
        Qt.QMessageBox.information(self, "Robotic Arm Control",
            "Drag the viewport to orbit. Use the wheel to zoom. Check a shape to add it and uncheck it to remove it. "
            "Real Robot mode requires connection, matching calibration, Arm and Run.")

    def tick(self):
        now = time.monotonic()
        dt = now - self.last_tick
        self.last_tick = now
        stale = self.worker is not None and now - self.last_ack > .8
        if stale and self.armed:
            self.inhibit("disarm")
        if self.playback is not None:
            while self.play_index < len(self.frames) and self.frames[self.play_index]["time"] <= now-self.playback:
                frame = self.frames[self.play_index]
                for name, value in frame["motors"].items():
                    self.set_motor(name, value)
                self.speed.setValue(round(frame["speed"]))
                self.play_index += 1
            if self.play_index == len(self.frames):
                self.playback = self.frames = None
        speed = self.speed.value()
        self.speed_label.setText(f"{speed/100:.2f}×")
        if not self.paused and not self.latched:
            self.sim.step(self.goal, speed, dt)
            snapshot = (dict(self.goal), speed)
            if self.worker and self.sync and self.armed and not stale and snapshot != self.last_sent:
                self.worker.send("move", motors=snapshot[0], speed_percent=speed)
                self.last_sent = snapshot
        if self.recording is not None:
            self.capture.append(dict(time=now-self.recording, motors=dict(self.goal), speed=speed))
        state = self.status.get("state")
        sim_status = "Stopped" if self.latched else ("Paused" if self.paused else "Running")
        status_lines = [f"Simulator {sim_status} · Contacts: {self.sim.collision_status()}"]
        if self.worker:
            link = "Connecting / stale" if stale else "Connected"
            activity = "Active" if self.armed and not self.paused else "Inactive"
            connection = [link, f"Sync {activity}"]
            if state and state != "offline":
                connection.insert(1, state)
            status_lines.insert(0, " · ".join(connection))
        self.connection_label.setText("\n".join(status_lines))
        self.arm_action.setEnabled(self.sync and not self.latched and not stale
                                   and not self.arm_pending and state == "disarmed")
        self.viewport.draw(self.sim, self.sim.measured_simulation())

    def closeEvent(self, event):
        if self.worker:
            self.worker.ending.set()
            self.worker.wait(4500)
        try:
            self.sim.arm.stop_robot()
        finally:
            self.sim.pb.disconnect()
        super().closeEvent(event)


STYLE = """
QMainWindow { background: #eef3fa; }
QWidget { font-family: 'Segoe UI'; font-size: 13px; color: #142540; }
QFrame#header { background: #081d3c; border-radius: 9px; }
QFrame#stage { background: #000; border-radius: 9px; }
QLabel#title { color: white; font-size: 23px; font-weight: 700; padding: 5px 15px; }
QLabel#motorLabel { color: #b91c1c; font-size: 20px; font-weight: 700; }
QGroupBox { font-weight: 700; background: #f7faff; border: 1px solid #b7c9e1;
            border-radius: 7px; margin-top: 19px; padding-top: 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 7px; color: white; background: #123966;
                  border-radius: 4px; padding: 2px 9px; }
QPushButton { background: #edf3fc; border: 1px solid #aabfdc; border-radius: 6px;
              padding: 6px 10px; font-weight: 600; }
QFrame#header QPushButton, QFrame#stage QPushButton { background: #152d50; color: white; border-color: #425978; }
QFrame#stage QPushButton[viewportTool="true"] { font-family: 'Segoe UI Symbol'; font-size: 20px; min-width: 26px; }
QPushButton:checked, QFrame#header QPushButton:checked, QPushButton[role="primary"] {
              background: #075eef; color: white; }
QPushButton[role="stop"] { background: #c71f32; color: white; }
QPushButton[role="run"] { background: #178743; color: white; }
QPushButton:disabled { color: #687b94; }
QSlider::groove:horizontal { height: 5px; background: #aabbd1; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #075eef; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; background: #075eef; border-radius: 7px; margin: -5px 0; }
"""


def main():
    app = Qt.QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    try:
        settings = load_settings()
        path = os.environ.get("ARM_CONFIG")
        window = Window(load_config(path) if path else load_config(), settings)
    except (OSError, ValueError, KeyError, StartupError) as exc:
        Qt.QMessageBox.critical(None, "Robot configuration error", str(exc))
        return 1
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
