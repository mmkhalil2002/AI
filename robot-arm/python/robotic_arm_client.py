"""Windows desktop client with an independent, embedded simulator."""
import asyncio
import base64
import binascii
import json
import math
import os
import queue
import random
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from html import escape
from pathlib import Path

try:
    import winsound
except ImportError:
    winsound = None

import numpy as np
from PySide6 import QtCore, QtGui, QtSvg, QtWidgets as Qt
try:
    from PySide6.QtTextToSpeech import QTextToSpeech, QVoice
except ImportError:
    QTextToSpeech = None
from websockets.asyncio.client import connect

from robotic_arm import MotionError, StartupError
from robotic_arm.object_profiles import SHAPES as PROFILE_SHAPES, load_object_profiles
from robotic_arm.profiles import list_profiles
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
                           open_timeout=3, close_timeout=.25, max_size=32768) as socket:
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
    "Real Robot": "Run the simulator alongside a connected robot. Connect, arm, then press F5 to start motion.",
    "Settings": "View model and calibration details.",
    "Record": "Start recording motor targets and speed.",
    "Save Recording": "Stop recording and choose where to save the motion file.",
    "Replay": "Load a saved motion recording. Press F5 to play it.",
    "Help": "Show camera, scene objects, and robot connection instructions.",
    "Exit": "Close the robotic arm client.",
    "Game": "Start a pickup game, or cancel the active game.",
    "Orbit": "Drag the viewport to rotate the camera around the arm.",
    "Pan": "Drag the floor and robot together left, right, up, or down in the viewport.",
    "Zoom in": "Move the camera closer.",
    "Zoom out": "Move the camera farther away.",
    "Front": "View the arm from the front.",
    "Side": "View the arm from the side.",
    "Top": "View the arm from above.",
    "Reset": "Restore the default camera view.",
    "Joints": "Show or hide joint labels and terrain dimensions.",
    "Connect": "Connect to the robot server using the host and port shown.",
    "Disconnect": "Close the server connection and stop sending motor targets.",
    "Home": "Move the arm toward its configured home position.",
    "Calibrate": "Show the active calibration and instructions for commissioning the hardware.",
    "Limits": "Show the allowed range for each motor.",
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

HEADER_ICONS = {
    "Simulator": None,
    "Real Robot": None,
    "Settings": "SP_FileDialogDetailedView",
    "Record": None,
    "Save Recording": "SP_DialogSaveButton",
    "Replay": "SP_DialogOpenButton",
    "Help": "SP_DialogHelpButton",
    "Exit": "SP_DialogCloseButton",
}


def front_view_icon():
    """Draw a clear framed F icon for the front orthographic camera view."""
    image = QtGui.QPixmap(24, 24)
    image.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(image)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.setPen(QtGui.QPen(QtGui.QColor("#8ad7ff"), 1.8))
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(QtCore.QRectF(2, 2, 20, 20), 3, 3)
    font = painter.font()
    font.setBold(True)
    font.setPixelSize(15)
    painter.setFont(font)
    painter.setPen(QtGui.QColor("white"))
    painter.drawText(QtCore.QRectF(2, 1, 20, 21), QtCore.Qt.AlignmentFlag.AlignCenter, "F")
    painter.end()
    return QtGui.QIcon(image)


def describe_button(widget, label, description=None):
    widget.setText(VIEWPORT_SYMBOLS.get(label, label))
    tooltip = description if description is not None else BUTTON_HELP[label]
    if label in VIEWPORT_SYMBOLS:
        widget.setAccessibleName(label)
        widget.setProperty("viewportTool", True)
        tooltip = f"{label}. {tooltip}"
        if label == "Front":
            widget.setText("")
            widget.setIcon(front_view_icon())
            widget.setIconSize(QtCore.QSize(22, 22))
    if label in HEADER_ICONS:
        widget.setText("")
        widget.setAccessibleName(label)
        widget.setIconSize(QtCore.QSize(22, 22))
        icon_name = HEADER_ICONS[label]
        if icon_name is None:
            image = QtGui.QPixmap(22, 22)
            image.fill(QtCore.Qt.GlobalColor.transparent)
            painter = QtGui.QPainter(image)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            if label == "Simulator":
                painter.setPen(QtGui.QPen(QtGui.QColor("white"), 2,
                                          QtCore.Qt.PenStyle.SolidLine,
                                          QtCore.Qt.PenCapStyle.RoundCap,
                                          QtCore.Qt.PenJoinStyle.RoundJoin))
                painter.drawPolyline(QtGui.QPolygon([
                    QtCore.QPoint(x, y) for x, y in ((4, 3), (6, 6), (9, 4),
                                                     (10, 7), (8, 9), (5, 9), (3, 6), (4, 3))
                ]))
                painter.drawLine(8, 9, 18, 19)
                painter.drawLine(10, 12, 18, 4)
                pen = painter.pen()
                pen.setWidth(4)
                painter.setPen(pen)
                painter.drawLine(4, 18, 9, 13)
            elif label == "Real Robot":
                ink = QtGui.QColor("white")
                painter.setPen(QtGui.QPen(ink, 2, QtCore.Qt.PenStyle.SolidLine,
                                          QtCore.Qt.PenCapStyle.RoundCap))
                for x1, y1, x2, y2 in ((3, 19, 13, 19), (8, 19, 8, 15), (8, 15, 4, 7),
                                       (4, 7, 15, 4), (15, 4, 17, 10), (17, 10, 14, 13),
                                       (17, 10, 20, 12)):
                    painter.drawLine(x1, y1, x2, y2)
                painter.setBrush(ink)
                painter.drawEllipse(QtCore.QPoint(4, 7), 1.5, 1.5)
                painter.drawEllipse(QtCore.QPoint(8, 15), 1.5, 1.5)
            else:
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.setBrush(QtGui.QColor("#dc2626"))
                painter.drawEllipse(4, 4, 14, 14)
            painter.end()
            widget.setIcon(QtGui.QIcon(image))
        else:
            widget.setIcon(widget.style().standardIcon(getattr(Qt.QStyle.StandardPixmap, icon_name)))
        if label == "Exit":
            artwork = QtGui.QPixmap(str(Path(__file__).with_name("exit-button.png")))
            if not artwork.isNull():
                size = QtCore.QSize(48, 48)
                artwork = artwork.scaled(size, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                         QtCore.Qt.TransformationMode.SmoothTransformation)
                rounded = QtGui.QPixmap(artwork.size())
                rounded.fill(QtCore.Qt.GlobalColor.transparent)
                painter = QtGui.QPainter(rounded)
                painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.setBrush(QtGui.QBrush(artwork))
                painter.drawRoundedRect(QtCore.QRectF(rounded.rect()), 9, 9)
                painter.end()
                widget.setIcon(QtGui.QIcon(rounded))
                widget.setIconSize(rounded.size())
                widget.setFixedSize(rounded.size())
                widget.setObjectName("exitButton")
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
                self.set_touch_position(self.mapFromGlobal(point.globalPosition()).x())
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


class ObjectTile(Qt.QToolButton):
    mime_type = "application/x-robot-arm-object-profile"

    def __init__(self, profile_id):
        super().__init__()
        self.profile_id = profile_id
        self.press_position = None

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.press_position = event.position()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if (self.press_position is not None and event.buttons() & QtCore.Qt.MouseButton.LeftButton
                and (event.position() - self.press_position).manhattanLength() >= Qt.QApplication.startDragDistance()):
            self.press_position = None
            self.setDown(False)
            mime = QtCore.QMimeData()
            mime.setData(self.mime_type, self.profile_id.encode("ascii"))
            drag = QtGui.QDrag(self)
            drag.setMimeData(mime)
            drag.setPixmap(self.icon().pixmap(self.iconSize()))
            drag.setHotSpot(QtCore.QPoint(self.iconSize().width() // 2, self.iconSize().height() // 2))
            drag.exec(QtCore.Qt.DropAction.CopyAction)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self.press_position = None
        super().mouseReleaseEvent(event)


class Viewport(Qt.QLabel):
    selection_changed = QtCore.Signal()
    selection_released = QtCore.Signal()
    joint_dragged = QtCore.Signal(str, float)
    object_dropped = QtCore.Signal(str, object)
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
        self.mode = None
        self.drag = None
        self.drag_offset = None
        self.dragged_joint = None
        self.joint_drag_axis = None
        self.joint_angle_signs = {"M2": -1, "M3": -1}
        self.object_pressed = False
        self.touch_id = None
        self.twist_pair = None
        self.twist_angle = None
        self.pinch_span = None
        self.camera_moved = False
        self.scene = None
        self.object_editable = lambda: False
        self.grab_available = lambda: False
        self.pickup_candidate = lambda simulator: None
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_AcceptTouchEvents)
        self.setAcceptDrops(True)
        self.frame_target = [-.08, -.07, .36]
        self.frame_distance = 1.25
        self.top_distance = self.frame_distance
        self.reset()

    def reset(self):
        self.orbit_rotation = np.eye(3)
        self.target = list(self.frame_target)
        self.distance = self.frame_distance
        self.action("Front")

    def frame_model(self, simulator):
        self.scene = simulator
        self.top_distance = simulator.side_mm / (1800 * math.tan(math.radians(22)))
        if simulator.legacy:
            self.frame_target = [-.08, -.07, .36]
            self.frame_distance = 1.25
        else:
            dims = simulator.arm.get_robot_dimensions()
            height = sum(dims[name] for name in ("shoulder_height", "upper_arm_length",
                                                 "forearm_length", "wrist_to_grip"))
            self.frame_target = [0, 0, height / 2400]
            self.frame_distance = max(.4, height / 550)
        self.last_frame_key = None
        self.reset()

    def action(self, name):
        if name == "Reset":
            self.reset()
        elif name in ("Front", "Side", "Top"):
            # Change the viewing direction while retaining the user's current
            # X/Y/Z orbit rotation and camera target.
            self.yaw, self.pitch = {"Front": (0, -5), "Side": (90, -5), "Top": (0, -90)}[name]
            if name == "Top":
                # Zoom out only when needed to fit the terrain in the top view.
                self.distance = max(self.distance, self.top_distance)
        elif name in ("Orbit", "Pan"):
            self.mode = None if self.mode == name else name

    def rotate_axis(self, axis, degrees=15):
        axis_index = "XYZ".index(axis)
        first, second = (axis_index + 1) % 3, (axis_index + 2) % 3
        angle = math.radians(degrees)
        rotation = np.eye(3)
        rotation[first, first] = rotation[second, second] = math.cos(angle)
        rotation[first, second] = -math.sin(angle)
        rotation[second, first] = math.sin(angle)
        self.orbit_rotation = rotation @ self.orbit_rotation
        self.last_frame_key = None

    def camera_matrices(self, simulator, width, height):
        view, projection = simulator.camera_matrices(width, height, self.target, self.distance, self.yaw, self.pitch)
        if not np.array_equal(self.orbit_rotation, np.eye(3)):
            offset = self.orbit_rotation @ np.array(view[2:12:4]) * self.distance
            up = self.orbit_rotation @ np.array(view[1:12:4])
            view = simulator.pb.computeViewMatrix(np.array(self.target) + offset, self.target, up)
        return view, projection

    def draw(self, simulator, angles):
        objects = tuple((object_id, item["body"], *(round(value, 3) for vector in
                         simulator.pb.getBasePositionAndOrientation(item["body"]) for value in vector))
                        for object_id, item in simulator.objects.items())
        observed = tuple((body, simulator.pb.getBasePositionAndOrientation(body)[0])
                         for body, _ in simulator.observation_bodies.values())
        now = time.monotonic()
        coordinate_color = self.selected_coordinate_color(simulator, now)
        # Show the nearby-object cue as soon as a grasp candidate is detected;
        # selection and the Grab button's enabled state are not prerequisites.
        pickup_target = self.pickup_candidate(simulator) if self.object_editable() else None
        pickup_color = ("#55ff91" if int(now * 3) % 2 == 0 else "#34a85e") if pickup_target else None
        scene = (self.width(), self.height(), self.frame_width, self.yaw, self.pitch, self.distance, tuple(self.target),
                 tuple(round(angle, 1) for angle in angles.values()), objects, observed, self.show_joints,
                 simulator.side_mm, simulator.floor_color, simulator.floor_checkerboard, simulator.floor_square_size,
                 simulator.selected_object, coordinate_color, pickup_target, pickup_color)
        if scene == self.last_frame_key:
            return
        width = self.frame_width
        height = max(1, round(self.height() * width / self.width()))
        view, projection = self.camera_matrices(simulator, width, height)
        self.pan_axes = view[:12:4], view[1:12:4], projection[5]
        selected = simulator.objects.get(simulator.selected_object)
        _, _, pixels, depth, ids = simulator.frame(width, height, view, projection, viewport=True,
                                                   segmentation=True)
        pixels = np.array(pixels, dtype=np.uint8, order="C", copy=True).reshape(height, width, 4)
        depth = np.asarray(depth).reshape(height, width)
        ids = np.asarray(ids).reshape(height, width)
        body_ids = ids & ((1 << 24) - 1)
        pixels[depth >= .999999, :3] = 0
        self.tint_terrain(pixels, depth, view, projection, simulator.side_mm / 2000,
                          simulator.terrain_top, simulator.terrain_thickness)
        if selected:
            mask = (ids >= 0) & (body_ids == selected["body"])
            padded = np.pad(mask, 1)
            outline = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
            pixels[outline & ~mask, :3] = (22, 139, 255)
        if pickup_target in simulator.objects:
            candidate = simulator.objects[pickup_target]
            mask = (ids >= 0) & (body_ids == candidate["body"])
            padded = np.pad(mask, 1)
            outline = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
            rgb = QtGui.QColor(pickup_color).getRgb()[:3]
            pixels[outline & ~mask, :3] = rgb
        image = QtGui.QImage(pixels.data, width, height, width * 4, QtGui.QImage.Format.Format_RGBA8888)
        pixmap = QtGui.QPixmap.fromImage(image).scaled(self.size(),
                 QtCore.Qt.AspectRatioMode.IgnoreAspectRatio, QtCore.Qt.TransformationMode.SmoothTransformation)
        occluders = (ids >= 0) & (body_ids != simulator.floor) & (body_ids != simulator.backdrop)
        self.draw_annotations(pixmap, simulator, view, projection, coordinate_color, occluders,
                              pickup_target, pickup_color)
        self.setPixmap(pixmap)
        self.last_frame_key = scene

    @staticmethod
    def tint_terrain(pixels, depth, view, projection, half_side, top, thickness):
        """Blend the terrain color into the visible platform surfaces."""
        height, width = depth.shape
        inverse = np.linalg.inv(np.reshape(projection, (4, 4), order="F")
                                @ np.reshape(view, (4, 4), order="F"))
        clip_x = (2 * (np.arange(width) + .5) / width - 1)[None, :]
        clip_y = (1 - 2 * (np.arange(height) + .5) / height)[:, None]
        clip_z = 2 * depth - 1

        def coordinate(row):
            return row[0] * clip_x + row[1] * clip_y + row[2] * clip_z + row[3]

        w = coordinate(inverse[3])
        # TinyRenderer samples at integer pixel locations. Allow the corresponding
        # vertical pixel footprint so the overlay remains continuous at shallow angles.
        top_row = inverse[2] - top * inverse[3]
        height_from_top = coordinate(top_row)
        tolerance = abs(top_row[0]) / width + abs(top_row[1]) / height + .0003 * w
        x_tolerance = abs(inverse[0, 0]) / width + abs(inverse[0, 1]) / height
        y_tolerance = abs(inverse[1, 0]) / width + abs(inverse[1, 1]) / height
        mask = ((depth < .999999) & (w > 0) & np.any(pixels[:, :, :3] != 0, axis=2)
                & (height_from_top <= tolerance) & (height_from_top > -thickness * w)
                & (np.abs(coordinate(inverse[0])) <= half_side * w + x_tolerance)
                & (np.abs(coordinate(inverse[1])) <= half_side * w + y_tolerance))
        opacity = .30
        pixels[mask, :3] = (1 - opacity) * pixels[mask, :3] + opacity * np.array([235, 24, 39])

    def selected_coordinate_color(self, simulator, now):
        if (self.object_editable() and self.grab_available()
                and simulator.selected_object_near_gripper()):
            return "#55ff91" if int(now * 3) % 2 == 0 else "#34a85e"
        return "#8ad7ff"

    def draw_annotations(self, pixmap, simulator, view, projection, coordinate_color, occluders,
                         pickup_target, pickup_color):
        transform = np.reshape(projection, (4, 4), order="F") @ np.reshape(view, (4, 4), order="F")
        font = self.font()
        font.setPixelSize(12)
        font.setBold(True)
        terrain = QtGui.QPixmap(pixmap.size())
        terrain.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(terrain)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setFont(font)
        self.draw_terrain_edges(painter, pixmap.size(), transform, simulator.side_mm, simulator.terrain_top)
        alpha = np.ascontiguousarray(occluders.astype(np.uint8) * 255)
        rows, columns = alpha.shape
        mask = QtGui.QImage(alpha.data, columns, rows, alpha.strides[0], QtGui.QImage.Format.Format_Alpha8)
        painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_DestinationOut)
        painter.drawImage(terrain.rect(), mask)
        painter.end()

        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setFont(font)
        painter.drawPixmap(0, 0, terrain)
        if self.show_joints:
            self.draw_joint_labels(painter, pixmap.size(), simulator.joint_anchors(), transform)
        coordinate_target = (pickup_target if pickup_target is not None
                             else simulator.selected_object)
        target = simulator.objects.get(coordinate_target)
        if target:
            position, _ = simulator.pb.getBasePositionAndOrientation(target["body"])
            color = pickup_color if pickup_target is not None else coordinate_color
            self.draw_selected_coordinates(painter, pixmap.size(), transform, position,
                                           simulator.terrain_top, color)
        painter.end()

    def draw_selected_coordinates(self, painter, size, transform, position, top, color):
        x, y = position[:2]
        clipped = self.visible_edge(transform @ (0, 0, top, 1), transform @ (x, y, top, 1))
        if clipped is None:
            return
        start, end = (QtCore.QPointF((1 + point[0] / point[3]) * size.width() / 2,
                                    (1 - point[1] / point[3]) * size.height() / 2) for point in clipped)
        painter.setPen(QtGui.QPen(QtGui.QColor(color), 1.5, QtCore.Qt.PenStyle.DashLine))
        painter.drawLine(start, end)
        label = f"X {x * 1000:.1f} mm   Y {y * 1000:.1f} mm"
        width = painter.fontMetrics().horizontalAdvance(label) + 14
        left = max(2, min(size.width() - width - 2, end.x() + 8))
        top = max(2, min(size.height() - 22, end.y() + 8))
        box = QtCore.QRectF(left, top, width, 20)
        painter.setPen(QtGui.QPen(QtGui.QColor(color), 1.5))
        painter.setBrush(QtGui.QColor("#0a2038"))
        painter.drawRoundedRect(box, 4, 4)
        painter.drawText(box, QtCore.Qt.AlignmentFlag.AlignCenter, label)

    def draw_terrain_edges(self, painter, size, transform, side_mm, top):
        half = side_mm / 2000
        corners = [transform @ (x, y, top, 1) for x, y in
                   ((-half, -half), (half, -half), (half, half), (-half, half))]
        center = QtCore.QPointF(size.width() / 2, size.height() / 2)
        yellow = QtGui.QColor("#ffde39")
        label_color = QtGui.QColor("#00e5ff")
        edge_font = painter.font()
        edge_font.setPixelSize(18)
        edge_font.setBold(True)
        painter.setFont(edge_font)
        for first, second in zip(corners, corners[1:] + corners[:1]):
            clipped = self.visible_edge(first, second)
            if clipped is None:
                continue
            start, end = (QtCore.QPointF((1 + p[0] / p[3]) * center.x(), (1 - p[1] / p[3]) * center.y())
                          for p in clipped)
            painter.setPen(QtGui.QPen(yellow, 2.5))
            painter.drawLine(start, end)
            # Show only the measurement number, centered on each terrain edge.
            label = f"{side_mm:.0f}"
            edge_angle = math.degrees(math.atan2(end.y() - start.y(), end.x() - start.x()))
            if edge_angle > 90:
                edge_angle -= 180
            elif edge_angle < -90:
                edge_angle += 180
            midpoint = QtCore.QPointF((start.x() + end.x()) / 2,
                                      (start.y() + end.y()) / 2)
            metrics = painter.fontMetrics()
            text_width = metrics.horizontalAdvance(label) + 8
            text_height = metrics.height()
            painter.save()
            painter.translate(midpoint)
            painter.rotate(edge_angle)
            painter.setPen(label_color)
            text_rect = QtCore.QRectF(-text_width / 2, -text_height / 2, text_width, text_height)
            painter.drawText(text_rect, QtCore.Qt.AlignmentFlag.AlignCenter, label)
            painter.restore()

    @staticmethod
    def visible_edge(first, second):
        # Trim to the six perspective clip planes before dividing by W.
        for axis in range(3):
            for sign in (-1, 1):
                a, b = first[3] + sign * first[axis], second[3] + sign * second[axis]
                if a < 0 and b < 0:
                    return None
                if a < 0:
                    first = first + (second - first) * (a / (a - b))
                elif b < 0:
                    second = second + (first - second) * (b / (b - a))
        if min(first[3], second[3]) <= 0:
            return None
        return first, second

    def draw_joint_labels(self, painter, size, anchors, transform):
        labels = ("Base rotation", "Shoulder lift", "Elbow bend", "Wrist pitch", "Wrist rotation", "Gripper")
        sides = ([], [])
        width, height = size.width(), size.height()
        for name, label in zip(MOTORS, labels):
            clip = transform @ (*anchors[name], 1)
            if clip[3] <= 0:
                continue
            x, y, z = clip[:3] / clip[3]
            if max(abs(x), abs(y), abs(z)) > 1:
                continue
            point = QtCore.QPointF((1 + x) * width / 2, (1 - y) * height / 2)
            sides[int(x >= 0)].append((point, name, label))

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

    def wheelEvent(self, event):
        self.zoom(event.angleDelta().y() / 120)

    def zoom(self, delta):
        self.distance = min(4, max(.32, self.distance * .90 ** delta))

    def mousePressEvent(self, event):
        self.press(event.position(), event.button() == QtCore.Qt.MouseButton.LeftButton)

    def mouseMoveEvent(self, event):
        self.move_pointer(event.position())

    def mouseReleaseEvent(self, event):
        self.release_pointer()

    def dragEnterEvent(self, event):
        if self.object_editable() and event.mimeData().hasFormat(ObjectTile.mime_type):
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        if not self.object_editable() or self.scene is None or not event.mimeData().hasFormat(ObjectTile.mime_type):
            return
        point = self.terrain_point(*self.pointer_ray(event.position()))
        if point is None:
            return
        try:
            profile_id = bytes(event.mimeData().data(ObjectTile.mime_type)).decode("ascii")
        except UnicodeDecodeError:
            return
        self.object_dropped.emit(profile_id, tuple(map(float, point * 1000)))
        event.acceptProposedAction()

    def event(self, event):
        kind, types = event.type(), QtCore.QEvent.Type
        if kind not in (types.TouchBegin, types.TouchUpdate, types.TouchEnd, types.TouchCancel):
            return super().event(event)
        points = [point for point in event.points() if point.state() != QtGui.QEventPoint.State.Released]
        if kind in (types.TouchEnd, types.TouchCancel):
            if self.touch_id is not None:
                self.release_pointer(cancelled=kind == types.TouchCancel)
            self.touch_id = self.twist_pair = self.twist_angle = self.pinch_span = None
        elif len(points) >= 2:
            if self.touch_id is not None:
                self.release_pointer(cancelled=True)
                self.touch_id = None
            self.twist(points)
        elif self.twist_pair is not None:
            self.twist_angle = self.pinch_span = None
        elif kind == types.TouchBegin and points:
            point = points[0]
            self.touch_id = point.id()
            self.press(self.mapFromGlobal(point.globalPosition()), True)
        elif self.touch_id is not None:
            point = next((point for point in points if point.id() == self.touch_id), None)
            if point is None:
                self.release_pointer()
                self.touch_id = None
            else:
                self.move_pointer(self.mapFromGlobal(point.globalPosition()))
        event.accept()
        return True

    def twist(self, points):
        first, second = sorted(points, key=lambda point: point.id())[:2]
        pair = first.id(), second.id()
        direction = second.globalPosition() - first.globalPosition()
        span = math.hypot(direction.x(), direction.y())
        if span < 12:
            self.twist_pair, self.twist_angle = pair, None
            self.pinch_span = None
            return
        angle = math.degrees(math.atan2(direction.y(), direction.x()))
        if self.twist_pair == pair and self.twist_angle is not None:
            if self.mode == "Orbit":
                # Screen Y increases downward, so positive finger and terrain turns are clockwise.
                turn = (angle - self.twist_angle + 180) % 360 - 180
                self.yaw = (self.yaw + turn + 180) % 360 - 180
            self.distance = min(4, max(.32, self.distance * self.pinch_span / span))
        self.twist_pair, self.twist_angle = pair, angle
        self.pinch_span = span

    def pointer_ray(self, position):
        scene = self.scene
        view, projection = self.camera_matrices(scene, self.width(), self.height())
        inverse = np.linalg.inv(np.reshape(projection, (4, 4), order="F")
                                @ np.reshape(view, (4, 4), order="F"))
        x = 2 * position.x() / self.width() - 1
        y = 1 - 2 * position.y() / self.height()
        near = inverse @ (x, y, -1, 1)
        far = inverse @ (x, y, 1, 1)
        return near[:3] / near[3], far[:3] / far[3]

    @staticmethod
    def terrain_point(near, far, height=0):
        direction = far - near
        if abs(direction[2]) > 1e-8:
            t = (height - near[2]) / direction[2]
            if 0 <= t <= 1:
                return (near + t * direction)[:2]
        return None

    def visible_robot_joint(self, position):
        width = self.frame_width
        height = max(1, round(self.height() * width / self.width()))
        view, projection = self.camera_matrices(self.scene, width, height)
        _, _, _, _, segmentation = self.scene.frame(width, height, view, projection,
                                                      viewport=True, segmentation=True)
        x, y = int(position.x() * width / self.width()), int(position.y() * height / self.height())
        if 0 <= x < width and 0 <= y < height:
            hit = int(np.asarray(segmentation).reshape(height, width)[y, x])
            if hit >= 0 and hit & ((1 << 24) - 1) == self.scene.robot:
                return (hit >> 24) - 1
        return None

    def near_elbow_pivot(self, position):
        # The shoulder housing can overlap the elbow pivot in side views.
        view, projection = self.camera_matrices(self.scene, self.width(), self.height())
        transform = np.reshape(projection, (4, 4), order="F") @ np.reshape(view, (4, 4), order="F")
        distances = []
        for name in ("M2", "M3"):
            link = self.scene.joints[name]
            anchor = self.scene.pb.getLinkState(self.scene.robot, link, computeForwardKinematics=True)[4]
            clip = transform @ (*anchor, 1)
            if clip[3] <= 0:
                return False
            pivot_x = (1 + clip[0] / clip[3]) * self.width() / 2
            pivot_y = (1 - clip[1] / clip[3]) * self.height() / 2
            distances.append(math.hypot(position.x() - pivot_x, position.y() - pivot_y))
        shoulder_distance, elbow_distance = distances
        return elbow_distance <= 14 and elbow_distance + 3 < shoulder_distance

    @staticmethod
    def joint_frame(scene, name):
        joint = scene.joints[name]
        _, _, _, _, pivot, orientation = scene.pb.getLinkState(scene.robot, joint, computeForwardKinematics=True)
        local_axis = scene.pb.getJointInfo(scene.robot, joint)[13]
        axis = np.reshape(scene.pb.getMatrixFromQuaternion(orientation), (3, 3)) @ local_axis
        return pivot, axis

    def joint_drag_direction(self, name):
        scene = self.scene
        pivot, axis = self.joint_frame(scene, name)
        next_joint = scene.joints["M3" if name == "M2" else "M4"]
        tip = scene.pb.getLinkState(scene.robot, next_joint, computeForwardKinematics=True)[4]
        # Estimate the attached link's screen motion for a small positive joint rotation.
        moved = tip + math.radians(5) * np.cross(axis, np.subtract(tip, pivot))
        view, projection = self.camera_matrices(scene, self.width(), self.height())
        transform = np.reshape(projection, (4, 4), order="F") @ np.reshape(view, (4, 4), order="F")
        before, after = (transform @ (*point, 1) for point in (tip, moved))
        if min(before[3], after[3]) <= 0:
            return None
        delta = (after[:2] / after[3] - before[:2] / before[3]) * (self.width() / 2, -self.height() / 2)
        length = np.linalg.norm(delta)
        return delta / length if length >= 2 else None

    def press(self, position, pick):
        self.drag = position
        self.orbit_start = position
        self.orbit_angles = self.yaw, self.pitch
        self.orbit_axis = None
        self.camera_moved = False
        self.empty_click = False
        self.object_pressed = False
        self.dragged_joint = None
        self.joint_drag_axis = None
        if not pick or not self.scene or not self.object_editable():
            return
        scene = self.scene
        near, far = self.pointer_ray(position)
        body, link, _, hit_position, _ = scene.pb.rayTest(near, far)[0]
        instance = next((key for key, item in scene.objects.items() if item["body"] == body), None)
        if instance is None:
            visible_link = self.visible_robot_joint(position)
            if visible_link is not None or body == scene.robot:
                link = link if visible_link is None else visible_link
                if link == scene.joints["M2"] and self.near_elbow_pivot(position):
                    link = scene.joints["M3"]
                self.dragged_joint = next((name for name, index in scene.joints.items() if index == link), "M1")
                if self.dragged_joint == "M6_mirror":
                    self.dragged_joint = "M6"
                if self.dragged_joint in ("M2", "M3"):
                    self.joint_drag_axis = self.joint_drag_direction(self.dragged_joint)
                return
            self.empty_click = True
            return
        scene.select_instance(instance)
        self.object_pressed = True
        low, _ = scene.pb.getAABB(body)
        self.drag_height = hit_position[2] if low[2] < scene.terrain_top - .002 else scene.terrain_top
        point = self.terrain_point(near, far, self.drag_height)
        if point is not None and not scene.is_object_held(instance):
            center, _ = scene.pb.getBasePositionAndOrientation(body)
            self.drag_offset = np.array(center[:2]) - point
            scene.begin_object_drag(instance)
        self.selection_changed.emit()

    def move_pointer(self, position):
        if self.drag is None:
            return
        delta = position - self.drag
        self.drag = position
        if self.dragged_joint:
            if self.object_editable():
                distance = delta.x()
                if self.dragged_joint in ("M2", "M3", "M4") and abs(delta.y()) >= abs(delta.x()):
                    distance = -delta.y() if self.dragged_joint == "M3" else delta.y()
                if self.dragged_joint in self.joint_angle_signs:
                    distance *= -self.joint_angle_signs[self.dragged_joint]
                if self.joint_drag_axis is not None:
                    along_axis = float(self.joint_drag_axis @ (delta.x(), delta.y()))
                    if abs(along_axis) >= .35 * math.hypot(delta.x(), delta.y()):
                        distance = along_axis
                # Finger motion is less precise than a mouse drag, so scale
                # touchscreen joint changes down to keep small swipes gradual.
                if self.touch_id is not None:
                    distance *= .1
                self.joint_dragged.emit(self.dragged_joint, distance)
            return
        if self.scene and self.scene.dragged_object is not None:
            point = self.terrain_point(*self.pointer_ray(position), self.drag_height)
            if point is not None:
                try:
                    x_mm, y_mm = map(float, (point + self.drag_offset) * 1000)
                    self.scene.move_instance(self.scene.dragged_object, x_mm, y_mm)
                except ValueError:
                    pass
            return
        if self.object_pressed:
            return
        if self.mode == "Orbit":
            offset = position - self.orbit_start
            if self.orbit_axis is None:
                if max(abs(offset.x()), abs(offset.y())) < 6:
                    return
                self.orbit_axis = "yaw" if abs(offset.x()) >= abs(offset.y()) else "pitch"
            self.camera_moved = True
            yaw, pitch = self.orbit_angles
            if self.orbit_axis == "yaw":
                turn = max(-90, min(90, .20 * offset.x()))
                self.yaw = (yaw - turn + 180) % 360 - 180
            else:
                self.pitch = max(-90, min(-5, pitch - .20 * offset.y()))
        elif self.mode == "Pan":
            self.camera_moved |= not delta.isNull()
            if self.pan_axes is not None:
                right, up, vertical_scale = self.pan_axes
                scale = 2 * self.distance / (self.height() * vertical_scale)
                self.target = [
                    value + scale * (-delta.x() * horizontal + delta.y() * vertical)
                    for value, horizontal, vertical in zip(self.target, right, up)
                ]
                self.target[2] = max(0, self.target[2])

    def release_pointer(self, *, cancelled=False):
        if self.scene and self.object_editable():
            self.scene.end_object_drag()
            if self.empty_click and not self.camera_moved and not cancelled:
                self.scene.select_instance(None)
                self.selection_changed.emit()
            elif self.object_pressed and self.scene.selected_object is not None:
                self.selection_released.emit()
        self.object_pressed = False
        self.dragged_joint = None
        self.drag_offset = None
        self.drag = None


class CelebrationBalloons(Qt.QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.flight = QtCore.QVariantAnimation(self)
        self.flight.setStartValue(0.0)
        self.flight.setEndValue(1.0)
        self.flight.setDuration(4800)
        self.flight.setLoopCount(-1)
        self.flight.valueChanged.connect(lambda _: self.update())
        self.hide()

    def launch(self):
        self.flight.stop()
        self.setGeometry(self.parentWidget().rect())
        self.show()
        self.raise_()
        self.flight.start()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        progress = self.flight.currentValue() or 0.0
        colors = ("#ed437d", "#8d54eb", "#168edf", "#f2aa18", "#16aa79")
        for index in range(10):
            age = progress - index * 0.046
            if age < 0 and self.flight.currentLoop() == 0:
                continue
            age %= 1.0
            x = self.width() * (index + 1) / 11 + 15 * math.sin(age * 10 + index)
            y = self.height() + 15 - age * (self.height() + 110)
            color = QtGui.QColor(colors[index % len(colors)])
            painter.setPen(QtGui.QPen(color.darker(), 1.5))
            painter.drawLine(QtCore.QPointF(x, y + 46), QtCore.QPointF(x - 6, y + 72))
            painter.setBrush(color)
            painter.drawEllipse(QtCore.QRectF(x - 17, y, 34, 46))
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(255, 255, 255, 155))
            painter.drawEllipse(QtCore.QRectF(x - 10, y + 8, 7, 12))


def game_setup(parent, saved_name, max_objects):
    """Build a modal game setup form with explicit start and cancel actions."""
    dialog = Qt.QDialog(parent, QtCore.Qt.WindowType.FramelessWindowHint)
    dialog.setWindowTitle("Welcome")
    dialog.setFixedSize(510, 400)
    dialog.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
    dialog.setMask(QtGui.QRegion(dialog.rect(), QtGui.QRegion.RegionType.Ellipse))
    dialog.setStyleSheet("QDialog { background: qlineargradient(x1:0,y1:0,x2:1,y2:1, "
                         "stop:0 #b7f3ff, stop:0.55 #ece1ff, stop:1 #ffe4aa); }")
    layout = Qt.QVBoxLayout(dialog)
    layout.setContentsMargins(96, 34, 96, 39)
    faces = Qt.QLabel()
    faces.setAccessibleName("Two smiling cartoon children")
    faces.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    artwork = QtGui.QPixmap(str(Path(__file__).with_name("welcome-faces.png")))
    if artwork.isNull():
        faces.setText("👦 👧")
        faces.setStyleSheet("font-family: 'Segoe UI Emoji'; font-size: 38px;")
    else:
        faces.setPixmap(artwork.scaled(260, 140, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                       QtCore.Qt.TransformationMode.SmoothTransformation))
    layout.addWidget(faces)
    prompt = Qt.QLabel("What’s your name?")
    prompt.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    prompt.setStyleSheet("font-size: 20px; font-weight: bold; color: #16345b;")
    layout.addWidget(prompt)
    name = Qt.QLineEdit(saved_name)
    name.setAccessibleName("Your name")
    name.setPlaceholderText("Enter your name")
    name.setMaxLength(40)
    name.selectAll()
    layout.addWidget(name)
    count_prompt = Qt.QLabel("How many objects?")
    count_prompt.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    count_prompt.setStyleSheet("font-size: 20px; font-weight: bold; color: #5d287d;")
    layout.addWidget(count_prompt)
    count = Qt.QSpinBox()
    count.setRange(1, max_objects)
    count.setValue(max_objects)
    count_prompt.setBuddy(count)
    layout.addWidget(count)
    start = Qt.QPushButton("Start Game")
    start.setStyleSheet("font-size: 20px; font-weight: bold; color: #a73b00;")
    start.setDefault(True)
    start.setEnabled(bool(name.text().strip()))
    name.textChanged.connect(lambda value: start.setEnabled(bool(value.strip())))
    start.clicked.connect(dialog.accept)
    cancel = Qt.QPushButton("Cancel Game")
    cancel.setStyleSheet("font-size: 20px; font-weight: bold; color: #5d287d;")
    cancel.setAutoDefault(False)
    cancel.clicked.connect(dialog.reject)
    actions = Qt.QHBoxLayout()
    actions.addStretch()
    actions.addWidget(start)
    actions.addWidget(cancel)
    actions.addStretch()
    layout.addLayout(actions)
    name.setFocus()
    return dialog, name, count


class Window(Qt.QMainWindow):
    def __init__(self, config, settings=None):
        super().__init__()
        self.config = config
        self.settings = settings or load_settings()
        measured_profiles = [
            profile for profile in list_profiles(self.settings.models_dir)
            if isinstance(evidence := profile.get("measurement_evidence"), dict) and evidence.get("fields")
        ]
        if settings is None and self.settings.client_mode == "simulator" and measured_profiles:
            self.settings = replace(self.settings, model_id=measured_profiles[0]["model_id"])
        self.sim = Simulator(config, self.settings)
        self.object_profiles = load_object_profiles(self.settings.objects_db_dir)
        self.selection_generation = 0
        self.goal = self.settings.initial_targets(config)
        self.worker = None
        self.status = {}
        self.remote_sequence = -1
        self.remote_objects = {}
        self.remote_image_sequence = -1
        self.last_ack = 0
        self.last_sent = None
        self.sync = self.armed = self.arm_pending = self.latched = self.paused = False
        self.recording = None
        self.grab_motion = None
        self.game_objects = set()
        self.game_terrain_before = None
        self.game_setup_dialog = None
        self.joint_drag_remainders = dict.fromkeys(MOTORS, 0.0)
        self.ungrab_pending = False
        self.playback = None
        self.paused_offset = None
        self.frames = None
        self.play_index = 0
        self.last_tick = time.monotonic()
        self.setWindowTitle("Robotic Arm Control")
        self.player_name = ""
        self.last_celebration_template = None
        self.speech = None
        self.balloons = CelebrationBalloons(self)
        self.celebration = Qt.QLabel(self)
        self.celebration.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.celebration.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.celebration.setWordWrap(True)
        self.celebration.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        glow = Qt.QGraphicsOpacityEffect(self.celebration)
        self.celebration.setGraphicsEffect(glow)
        self.celebration_animation = QtCore.QPropertyAnimation(glow, b"opacity", self)
        self.celebration_animation.setDuration(900)
        self.celebration_animation.setStartValue(0.3)
        self.celebration_animation.setKeyValueAt(0.4, 1.0)
        self.celebration_animation.setKeyValueAt(0.7, 0.75)
        self.celebration_animation.setEndValue(1.0)
        self.celebration.hide()
        self.celebration_timer = QtCore.QTimer(self)
        self.celebration_timer.setSingleShot(True)
        self.celebration_timer.timeout.connect(self.hide_celebration)
        self.celebration_voice_timer = QtCore.QTimer(self)
        self.celebration_voice_timer.setSingleShot(True)
        self.celebration_voice_timer.timeout.connect(self.speak_celebration)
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
        self.game_button = button(bar, "Game", self.start_game)
        self.game_button.setObjectName("gameButton")
        self.game_button.setText("")
        self.game_button.setIcon(self.game_controller_icon())
        self.game_button.setIconSize(QtCore.QSize(30, 24))
        self.game_button.setAccessibleName("Start game")
        exit_button = button(bar, "Exit", self.close)
        header_button_size = self.game_button.sizeHint()
        self.game_button.setFixedSize(header_button_size)
        exit_button.setFixedSize(header_button_size)
        exit_button.setIconSize(header_button_size)
        outer.addWidget(header)
        split = Qt.QSplitter()
        outer.addWidget(split, 1)
        scroll = Qt.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)
        sidebar = Qt.QWidget()
        self.controls = Qt.QVBoxLayout(sidebar)
        self.controls.setContentsMargins(4, 4, 4, 4)
        self.controls.setSpacing(4)
        scroll.setWidget(sidebar)
        split.addWidget(scroll)
        self.connection()
        self.viewport = Viewport()
        self.viewport.frame_model(self.sim)
        self.viewport.object_editable = self.local_objects
        self.viewport.pickup_candidate = self.nearby_grab_target
        self.viewport.selection_changed.connect(self.selection_changed)
        self.viewport.selection_released.connect(self.selection_released)
        self.viewport.joint_dragged.connect(self.drag_joint)
        self.viewport.object_dropped.connect(self.spawn_object)
        self.motors()
        self.objects()
        self.create_model_selector(measured_profiles)
        self.viewport_controls()
        self.controls.addStretch()
        stage = Qt.QFrame()
        stage.setObjectName("stage")
        stage_layout = Qt.QHBoxLayout(stage)
        tools = Qt.QVBoxLayout()
        stage_layout.addLayout(tools)
        stage_layout.addWidget(self.viewport, 1)
        self.camera_modes = {}
        self.axis_rotation_buttons = {}
        for name in ("Orbit", "Pan"):
            control = button(tools, name, lambda name=name: self.toggle_camera_mode(name))
            control.setCheckable(True)
            control.setProperty("cameraMode", True)
            self.camera_modes[name] = control
            if name == "Orbit":
                for axis in "ZYX":
                    rotation = Qt.QPushButton()
                    describe_button(rotation, "", f"Start or stop rotating around the world {axis} axis.")
                    rotation.setCheckable(True)
                    rotation.setProperty("axisRotation", True)
                    rotation.setAccessibleName(f"Rotate around the {axis} axis")
                    rotation.setIcon(self.axis_rotation_icon(axis))
                    rotation.setIconSize(QtCore.QSize(28, 28))
                    tools.addWidget(rotation)
                    self.axis_rotation_buttons[axis] = rotation
        for name, step in (("Zoom in", 2), ("Zoom out", -2)):
            control = button(tools, name, lambda step=step: self.zoom_view(step))
            control.setIcon(self.zoom_icon(step > 0))
            control.setIconSize(QtCore.QSize(22, 22))
        self.delete_object_button = button(tools, "Delete selected object", self.delete_selected_object,
                                           description="Remove the selected virtual object from the terrain.")
        self.delete_object_button.setAccessibleName("Delete selected object")
        self.delete_object_button.setText("")
        self.delete_object_button.setIcon(self.style().standardIcon(Qt.QStyle.StandardPixmap.SP_TrashIcon))
        self.delete_object_button.setIconSize(QtCore.QSize(22, 22))
        self.delete_object_button.setEnabled(False)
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
        self.create_tracking_panel()
        scene_menu = self.menuBar().addMenu("Scene")
        scene_menu.addAction("Reset virtual objects", self.reset_demo)
        self.menuBar().addAction(self.tracking_dock.toggleViewAction())
        self.mode(self.settings.client_mode == "synchronized")
        self.update_delete_button()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        fps = number(float(os.environ.get("ARM_FPS", "24")), 5, 60)
        self.timer.start(round(1000/fps))

    def create_model_selector(self, profiles):
        layout = self.group("Robot Model")
        thumbnails = Qt.QHBoxLayout()
        layout.addLayout(thumbnails)
        self.models = QtGui.QActionGroup(self)
        for model in profiles:
            icon = (QtGui.QIcon(model["image"]) if model.get("image")
                    else self.style().standardIcon(Qt.QStyle.StandardPixmap.SP_FileIcon))
            action = QtGui.QAction(self.models)
            action.setIcon(icon)
            action.setCheckable(True)
            action.setData(model["model_id"])
            action.setChecked(model["model_id"] == self.settings.model_id)
            thumbnail = Qt.QToolButton()
            thumbnail.setObjectName("modelThumbnail")
            thumbnail.setAccessibleName(model["name"].split(" — ", 1)[0])
            thumbnail.setDefaultAction(action)
            thumbnail.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonIconOnly)
            thumbnail.setIconSize(QtCore.QSize(48, 48))
            thumbnail.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
            thumbnails.addWidget(thumbnail)
        thumbnails.addStretch()
        self.models.triggered.connect(self.change_model)

    def change_model(self, action):
        model_id = action.data()
        if model_id == self.settings.model_id:
            return
        try:
            if self.sync or self.worker:
                raise ValueError("Switch to Simulator and disconnect before selecting a model")
            if self.recording is not None or self.playback is not None or self.grab_motion is not None or self.game_objects:
                raise ValueError("Finish the current operation before selecting a model")
            self.sim.arm.select_robot_model(model_id)
        except (OSError, ValueError, MotionError, StartupError) as exc:
            self.set_status(f"Model selection failed. {exc}", "error")
            for choice in self.models.actions():
                choice.setChecked(choice.data() == self.settings.model_id)
            return
        self.settings = settings = self.sim.arm.settings
        for name, target in settings.initial_targets(self.config).items():
            self.set_motor(name, target)
        self.camera_view.clear()
        self.workspace_view.clear()
        if self.sim.tracking:
            for key, control in self.camera_settings.items():
                control.setValue(round(getattr(self.sim.tracking, key)))
        self.viewport.frame_model(self.sim)
        self.selection_changed()
        self.update_simulation_joint_limits()
        self.refresh_terrain_sizes()
        self.set_status("Robot model loaded.", "success")

    def local_objects(self):
        return not self.sync and self.worker is None and self.grab_motion is None

    def selection_changed(self):
        self.selection_generation += 1
        self.update_delete_button()

    def selection_released(self):
        self.selection_generation += 1
        generation = self.selection_generation
        instance = self.sim.selected_object

        def expire():
            if generation == self.selection_generation and self.sim.selected_object == instance:
                self.sim.select_instance(None)
                self.selection_changed()

        QtCore.QTimer.singleShot(self.settings.object_selection_timeout_ms, self, expire)
        self.update_delete_button()

    def update_delete_button(self):
        selected = self.sim.selected_object
        held = self.sim.is_object_held(selected)
        can_pick = self.local_objects() and selected is not None and self.sim.dragged_object is None and not held
        self.delete_object_button.setEnabled(can_pick and not self.game_objects)
        can_grab = (self.local_objects() and self.sim.dragged_object is None and not self.sim.legacy
                    and not self.sim.grasp and not self.paused and not self.latched
                    and self.recording is None and self.playback is None)
        self.grab_button.setEnabled(can_grab and (bool(self.game_objects) or self.grab_target() is not None))
        self.ungrab_button.setEnabled(self.local_objects() and self.sim.grasp is not None
                                      and not self.paused and not self.latched and not self.ungrab_pending)
        can_cancel_game = self.local_objects() and not self.sim.legacy and bool(self.game_objects)
        can_cancel_setup = self.local_objects() and not self.sim.legacy and self.game_setup_dialog is not None
        can_start_game = (self.local_objects() and not self.sim.legacy and not self.sim.grasp
                          and not self.paused and not self.latched
                          and self.recording is None and self.playback is None)
        self.game_button.setEnabled(can_cancel_game or can_cancel_setup or can_start_game)

    def grab_target(self):
        selected = self.sim.selected_object
        item = self.sim.objects.get(selected)
        if item is not None and "profile_id" in item:
            # Use the same close-and-feasible check as the green proximity cue,
            # so pressing Grab is enabled exactly when the cue says it is ready.
            if ((not self.game_objects or selected in self.game_objects)
                    and not self.sim.is_object_held(selected)
                    and self.sim.selected_object_near_gripper()):
                return selected
        return self.nearby_grab_target()

    def nearby_grab_target(self, simulator=None):
        """Return the closest feasible object near the gripper, selected or not."""
        if (not self.local_objects() or self.sim.legacy or self.sim.grasp or self.paused
                or self.latched or self.recording is not None or self.playback is not None):
            return None
        if self.game_objects:
            instances = tuple(self.game_objects)
        else:
            instances = tuple(instance for instance, item in self.sim.objects.items()
                              if "profile_id" in item)
        candidates = []
        for instance in instances:
            item = self.sim.objects.get(instance)
            if (item is None or self.sim.is_object_held(instance)
                    or not self.sim.object_near_gripper(instance)
                    or not self.sim.object_in_grasp_range(instance)):
                continue
            candidates.append((self.game_object_distance(instance), instance))
        if candidates:
            selected = self.sim.selected_object
            return min(candidates, key=lambda candidate: (
                candidate[0], candidate[1] != selected, str(candidate[1])))[1]
        return None

    def game_object_distance(self, instance):
        """Return horizontal gripper-to-object-center distance for a nearby game object."""
        x, y, _ = self.sim.grasp_tip_position()
        low, high = self.sim.pb.getAABB(self.sim.objects[instance]["body"])
        return math.hypot(x - (low[0] + high[0]) / 2, y - (low[1] + high[1]) / 2)

    def game_object_near_gripper(self, instance):
        """Allow a game pickup only when the gripper is beside and vertically aligned with it."""
        return self.sim.object_near_gripper(instance)

    def ungrab(self):
        if self.ungrab_button.isEnabled():
            self.set_motor("M6", 100)
            self.ungrab_pending = True
            self.set_status("Opening the gripper…")
            self.update_delete_button()

    def grab_selected(self):
        if not self.grab_button.isEnabled():
            return
        target = self.grab_target()
        if target is None:
            if self.sim.selected_object is not None:
                message = "Move the gripper close to the selected object, then press Grab."
            else:
                message = "Tap an object or move the gripper closer to it, then press Grab."
            self.set_status(message, "error")
            self.selection_changed()
            return
        self.sim.select_instance(target)
        try:
            if target in self.game_objects and self.sim.object_off_terrain(target):
                self.sim.restore_fallen_game_object(target, self.game_slots())
            self.grab_motion = self.sim.arm.begin_grip_selected_object(
                speed_percent=self.automatic_speed_menu.currentData())
        except (MotionError, ValueError) as exc:
            self.set_status(str(exc), "error")
            return
        self.selection_changed()
        self.set_status("Picking up the selected object…")

    def advance_grab(self, steps):
        try:
            for _ in range(steps):
                pose = next(self.grab_motion)
                for name, value in pose.items():
                    self.display_motor(name, value)
        except StopIteration as complete:
            self.grab_motion = None
            instance = complete.value["instance_id"]
            if instance in self.game_objects:
                self.finish_game_pickup(instance)
            else:
                self.set_status(f"Object lifted {complete.value['lift_mm']:.0f} mm.", "success")
            # A completed pickup is no longer an active target. Clearing it
            # removes the proximity flash and its floor-coordinate annotation.
            self.sim.select_instance(None)
            self.selection_changed()
        except (MotionError, ValueError) as exc:
            self.cancel_grab()
            self.set_status(str(exc), "error")

    def celebration_template(self, filename, fallback, previous=None):
        try:
            entries = json.loads(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            entries = []
        if not isinstance(entries, list):
            entries = []
        templates = [entry for entry in entries if isinstance(entry, str) and "{name}" in entry]
        choices = [template for template in templates if template != previous]
        return random.choice(choices or templates or [fallback])

    def celebrate_grab(self, *, game=False, game_complete=False):
        if not game:
            return
        template = self.celebration_template("celebration-messages.json", "Congratulations, {name}! You did it!",
                                             self.last_celebration_template)
        self.last_celebration_template = template
        if game_complete:
            template += " " + self.celebration_template("game-completion-messages.json",
                                                         "Congratulations, {name}! You picked up all the objects!")
        message = template.replace("{name}", self.player_name or "robot explorer")
        color = random.choice(("#ffe38d", "#ffc9e5", "#aef1d9"))
        banner = self.celebration
        artwork = Path(__file__).with_name("welcome-faces.png")
        faces = f'<img src="{escape(artwork.as_uri())}" width="192" height="96">' if artwork.is_file() else "😄 🌟 😄"
        banner.setText(f'<div align="center">⭐ &nbsp; {faces} &nbsp; ⭐<br>{escape(message)}</div>')
        banner.setAccessibleName(message)
        banner.setStyleSheet(f"background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 {color}, "
                             "stop:0.53 #fff8dd, stop:1 #e1c7ff); color: #442070; border: 5px solid #a457d5; "
                             "border-radius: 30px; font-size: 27px; font-weight: bold; padding: 16px;")
        width = min(520, self.width() - 32)
        banner.setFixedWidth(width)
        banner.resize(width, banner.heightForWidth(width))
        banner.move((self.width() - width) // 2, 66)
        self.balloons.launch()
        banner.show()
        banner.raise_()
        self.celebration_animation.stop()
        self.celebration_animation.start()
        self.celebration_timer.start(15_000)
        chime = Path(__file__).with_name("celebration-chime.wav")
        if winsound is not None and chime.is_file():
            try:
                winsound.PlaySound(str(chime), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            except RuntimeError:
                pass
        if self.celebration_voice_timer.isActive():
            self.celebration_voice_timer.stop()
        if self.speech is not None:
            self.speech.stop()
        self.celebration_message = message
        self.celebration_voice_timer.start(620)

    def speak_celebration(self):
        if self.speech is None and QTextToSpeech is not None:
            engines = sorted(QTextToSpeech.availableEngines(), key=lambda name: name != "winrt")
            ages = (QVoice.Age.Child, QVoice.Age.Teenager)
            best_rank = (True, len(ages) + 1)

            def voice_rank(voice):
                age = voice.age()
                return (voice.gender() != QVoice.Gender.Female,
                        ages.index(age) if age in ages else len(ages))

            for engine in engines:
                if engine == "mock":
                    continue
                speech = QTextToSpeech(engine, self)
                voices = speech.availableVoices()
                if not voices:
                    speech.deleteLater()
                    continue
                voice = min(voices, key=voice_rank)
                rank = voice_rank(voice)
                if rank >= best_rank:
                    speech.deleteLater()
                    continue
                if self.speech is not None:
                    self.speech.deleteLater()
                self.speech = speech
                best_rank = rank
                speech.setVoice(voice)
                speech.setPitch(0.22 if voice.age() in ages else 0.44)
                speech.setRate(-0.20)
                speech.setVolume(1.0)
                if rank == (False, 0):
                    break
        if self.speech is not None:
            self.speech.say(self.celebration_message)

    def cancel_grab(self):
        if self.grab_motion is not None:
            self.grab_motion.close()
            self.grab_motion = None
            for name, value in self.sim.measured_simulation().items():
                motor = self.control_config()["motors"][name]
                self.display_motor(name, max(motor["min"], min(motor["max"], value)))
            self.selection_released()

    def delete_selected_object(self):
        if not self.delete_object_button.isEnabled():
            return
        try:
            self.sim.arm.delete_object(self.sim.selected_object)
        except (ValueError, MotionError) as exc:
            self.set_status(str(exc), "error")
        else:
            self.set_status("Object deleted.", "success")
        self.selection_changed()

    def spawn_object(self, profile_id, pose=None):
        if self.game_objects:
            return
        if not self.local_objects():
            self.set_status("Object creation requires Simulator mode.", "error")
            return
        try:
            profile = self.object_profiles[profile_id]
            instance = self.sim.add_profile(profile, pose)
        except (KeyError, ValueError) as exc:
            self.set_status(str(exc), "error")
        else:
            self.set_status(f"{profile['name']} placed.", "success")
            return instance

    def reset_demo(self):
        if self.game_objects:
            return
        if not self.local_objects():
            self.set_status("Scene reset requires Simulator mode.", "error")
            return
        if any(self.sim.is_object_held(key) for key in self.sim.objects):
            self.set_status("Release the grasped object first.", "error")
            return
        self.sim.clear()
        if self.sim.tracking:
            self.sim.tracking.invalidate()
        self.selection_changed()
        self.set_status("Virtual objects cleared.", "success")

    @staticmethod
    def game_slots():
        return [(radius * math.cos(angle), radius * math.sin(angle))
                for radius in (145, 185) for angle in (math.tau * i / 24 for i in range(24))]

    def start_game(self):
        if self.game_objects:
            self.cancel_active_game()
            return
        if self.game_setup_dialog is not None:
            self.game_setup_dialog.reject()
            return
        if not self.game_button.isEnabled():
            return
        preferences = QtCore.QSettings("Robot Arm", "Robotic Arm Control")
        dialog, name, count = game_setup(self, preferences.value("playerName", "", type=str), 5)
        self.game_setup_dialog = dialog
        self.set_game_button_active(True)
        dialog.accepted.connect(lambda: self.accept_game_setup(dialog, name, count))
        dialog.rejected.connect(lambda: self.discard_game_setup(dialog))
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        self.update_delete_button()

    def accept_game_setup(self, dialog, name, count):
        """Save the setup form values and launch the game after the dialog closes."""
        if self.game_setup_dialog is not dialog:
            return
        self.game_setup_dialog = None
        player_name = name.text().strip()
        count_value = count.value()
        QtCore.QSettings("Robot Arm", "Robotic Arm Control").setValue("playerName", player_name)
        dialog.deleteLater()
        QtCore.QTimer.singleShot(0, lambda: self.launch_game(player_name, count_value))
        self.update_delete_button()

    def discard_game_setup(self, dialog):
        """Close a canceled setup form without changing the normal simulator mode."""
        if self.game_setup_dialog is dialog:
            self.game_setup_dialog = None
            dialog.deleteLater()
            self.set_game_button_active(False)
            self.update_delete_button()

    def launch_game(self, player_name, count):
        """Place the requested number of game objects and enter gaming mode."""
        self.player_name = player_name or "robot explorer"
        previous = tuple(self.sim.objects)
        starting_terrain = self.sim.side_mm
        normal_terrain = (self.game_terrain_before if self.game_objects and self.game_terrain_before is not None
                          else starting_terrain)
        placed = set()
        try:
            self.sim.resize_terrain(400)
            profiles = [profile for profile in self.object_profiles.values()
                        if profile["shape"] in ("cube", "cuboid", "cylinder")]
            slots = self.game_slots()
            random.shuffle(slots)
            used = []
            for x, y in slots:
                if any(math.dist((x, y), point) < 44 for point in used):
                    continue
                profile = random.choice(profiles)
                dimensions = profile["simulation_size_mm"]
                position = (x / 1000, y / 1000, dimensions[2] / 2000)
                try:
                    self.sim.plan_catalog_grasp(dimensions, position, (0, 0, 0, 1),
                                                shape=PROFILE_SHAPES[profile["shape"]])
                    instance = self.sim.add_profile(profile, (x, y))
                except (MotionError, ValueError):
                    continue
                placed.add(instance)
                used.append((x, y))
                if len(placed) == count:
                    break
            if len(placed) != count:
                raise ValueError(f"Could only place {len(placed)} of {count} objects. Try a smaller number.")
        except (OSError, RuntimeError, ValueError) as exc:
            for instance in placed:
                self.sim.remove(instance)
            if self.sim.side_mm != starting_terrain:
                self.sim.resize_terrain(starting_terrain)
            self.set_game_button_active(False)
            self.set_status(str(exc), "error")
            self.refresh_terrain_sizes()
            return
        for instance in previous:
            self.sim.remove(instance)
        self.game_objects = placed
        self.game_terrain_before = normal_terrain
        self.set_game_button_active(True)
        self.sim.select_instance(None)
        self.refresh_terrain_sizes()
        self.terrain_menu.setEnabled(False)
        # The game terrain can be a different size; update its top-view fit
        # distance without changing the user's current camera pose or rotation.
        self.viewport.top_distance = self.sim.side_mm / (1800 * math.tan(math.radians(22)))
        self.camera_view.clear()
        self.workspace_view.clear()
        self.selection_changed()
        self.set_status(f"Game started. Objects remaining: {len(placed)}.", "success")

    def cancel_active_game(self):
        """Stop the active pickup game and return to regular simulator controls."""
        self.cancel_grab()
        for instance in tuple(self.game_objects):
            self.sim.remove(instance)
        if self.sim.tracking:
            self.sim.tracking.invalidate()
        self.celebration_timer.stop()
        self.celebration_voice_timer.stop()
        self.celebration_animation.stop()
        if self.speech is not None:
            self.speech.stop()
        self.hide_celebration()
        self.leave_game_mode()
        self.set_status("Game cancelled. Simulator mode.")

    def finish_game_pickup(self, instance):
        self.sim.remove(instance)
        self.game_objects.remove(instance)
        self.set_motor("M6", 100)
        remaining = len(self.game_objects)
        message = f"Objects remaining: {remaining}." if remaining else "Round complete. Simulator mode."
        self.set_status(message, "success")
        self.celebrate_grab(game=True, game_complete=not remaining)
        if not remaining:
            self.leave_game_mode()
        else:
            self.terrain_menu.setEnabled(False)

    def leave_game_mode(self):
        """Restore normal simulator controls and terrain after a game ends."""
        self.game_objects.clear()
        self.set_game_button_active(False)
        self.terrain_menu.setEnabled(True)
        previous_terrain = self.game_terrain_before
        self.game_terrain_before = None
        if previous_terrain is not None and self.sim.side_mm != previous_terrain:
            self.sim.resize_terrain(previous_terrain)
            self.refresh_terrain_sizes()
            self.viewport.top_distance = previous_terrain / (1800 * math.tan(math.radians(22)))
            self.viewport.frame_model(self.sim)
            self.camera_view.clear()
            self.workspace_view.clear()
            if self.sim.tracking:
                for key, control in self.camera_settings.items():
                    control.setValue(round(getattr(self.sim.tracking, key)))
        self.selection_changed()

    def set_game_button_active(self, active):
        """Refresh the Game button style to show whether a pickup game is active."""
        if active:
            self.game_button.setAccessibleName("Cancel active game")
            self.game_button.setToolTip("Game active. Click to cancel and return to simulator mode.")
            self.game_button.setStyleSheet(
                "QPushButton { background: #35b85a; border-color: #208a40; }"
                "QPushButton:hover { background: #4dca70; }"
                "QPushButton:pressed { background: #279b49; }"
            )
        else:
            # An empty widget stylesheet restores the normal yellow app style.
            self.game_button.setAccessibleName("Start game")
            self.game_button.setToolTip("Game. Start a pickup game.")
            self.game_button.setStyleSheet("")

    def create_tracking_panel(self):
        dock = self.tracking_dock = Qt.QDockWidget("Object Tracking / Camera Calibration", self)
        panel = Qt.QWidget()
        layout = Qt.QVBoxLayout(panel)
        self.tracking_status = Qt.QLabel()
        layout.addWidget(self.tracking_status)
        self.camera_view = Qt.QLabel()
        self.camera_view.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.camera_view)
        self.workspace_view = Qt.QLabel()
        self.workspace_view.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.workspace_view)
        controls = Qt.QHBoxLayout()
        self.pause_camera = Qt.QCheckBox("Pause camera")
        self.pause_camera.setToolTip("Pause automatic camera capture")
        controls.addWidget(self.pause_camera)
        self.capture_camera = button(controls, "Capture frame", lambda: self.update_tracking(single=True),
                                     description="Capture and process a single camera frame")
        layout.addLayout(controls)
        self.demo_stage = Qt.QComboBox()
        self.demo_stage.setAccessibleName("Camera calculation stage")
        self.demo_stage.addItems(("Continuous", "1 Capture", "2 Tags", "3 Calibration",
                                  "4 Detection", "5 Transform", "6 Publish"))
        layout.addWidget(self.demo_stage)
        form = Qt.QFormLayout()
        self.camera_settings = {}
        for key, label, minimum, maximum, default in (
                ("height_mm", "Camera distance (mm)", 300, 5000,
                 round(max(self.settings.camera_height, self.sim.side_mm * 1.16))),
                ("tilt_deg", "Camera tilt (°)", -30, 30, 0),
                ("fov", "Camera FOV (°)", 35, 85, self.sim.tracking.fov if self.sim.tracking else 56)):
            control = Qt.QSpinBox()
            control.setRange(minimum, maximum)
            control.setValue(default)
            self.camera_settings[key] = control
            form.addRow(label, control)
        layout.addLayout(form)
        self.show_calculation = Qt.QCheckBox("Calculation Details")
        layout.addWidget(self.show_calculation)
        self.calculation = Qt.QPlainTextEdit(readOnly=True)
        self.calculation.setMaximumHeight(145)
        self.calculation.hide()
        self.show_calculation.toggled.connect(self.calculation.setVisible)
        layout.addWidget(self.calculation)
        self.show_verification = Qt.QCheckBox("Simulator verification")
        layout.addWidget(self.show_verification)
        self.verification = Qt.QLabel()
        layout.addWidget(self.verification)
        grasp_controls = Qt.QHBoxLayout()
        button(grasp_controls, "Preview grasp", self.preview_grasp,
               description="Inspect jaw fit and approach height for a tracked object")
        button(grasp_controls, "Release", lambda: self.set_motor("M6", 100),
               description="Open the jaws using the manual gripper control")
        layout.addLayout(grasp_controls)
        dock.setWidget(panel)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)
        dock.hide()

    def preview_grasp(self):
        objects = self.sim.arm.get_object_observations()
        ids = [key for key, item in objects.items() if item["valid"]]
        if self.sync or not ids:
            self.tracking_status.setText("Grasp preview requires a current simulator pose")
            return
        object_id, accepted = Qt.QInputDialog.getItem(self, "Grasp preview", "Tracked object", ids, editable=False)
        if not accepted:
            return
        angle = None
        if objects[object_id]["shape"] in ("Block", "Cube"):
            angle, accepted = Qt.QInputDialog.getDouble(self, "Grasp preview",
                                                        "Object angle relative to jaw axis (°)", 0, -360, 360, 1)
        if accepted:
            try:
                plan = self.sim.arm.plan_grasp(object_id, relative_angle_deg=angle)
            except MotionError as exc:
                Qt.QMessageBox.information(self, "Grasp preview", str(exc))
                return
            fit = "fits provisionally" if plan["jaw_fit"] else "exceeds modeled jaw gap"
            reach = "inside nominal reach" if plan["inside_nominal_reach"] else "outside nominal reach"
            Qt.QMessageBox.information(self, "Grasp preview",
                                      f"Opening {plan['pre_opening_mm']:.1f} mm ({fit})\n"
                                      f"Grasp height {plan['grasp_height_mm']:.1f} mm\n"
                                      f"Approach height {plan['approach_height_mm']:.1f} mm\n"
                                      f"{reach.capitalize()}. IK and collision checks pending.")

    def update_tracking(self, *, single=False):
        tracker = self.sim.tracking
        if self.sync:
            self.update_remote_tracking()
            return
        if tracker is None:
            self.tracking_status.setText(self.sim.tracking_error or "Tracking disabled")
            self.camera_view.clear()
            self.workspace_view.clear()
            self.calculation.clear()
            self.verification.clear()
            return
        stage = self.demo_stage.currentIndex()
        tracker.paused = self.pause_camera.isChecked() or stage > 0
        for key, control in self.camera_settings.items():
            if getattr(tracker, key) != control.value():
                setattr(tracker, key, control.value())
                tracker.invalidate()
        types = [(PROFILE_SHAPES[item["shape"]], item["simulation_size_mm"],
                  tuple(bytes.fromhex(item["rgb"][1:])), item["id"]) for item in self.object_profiles.values()]
        tracker.update(types, single=single)
        if not self.tracking_dock.isVisible():
            return
        img = tracker.image
        status = tracker.status
        if stage in (1, 2, 3) and tracker.stage_images:
            img = tracker.stage_images[0 if stage == 1 else 1]
            if stage == 1:
                status = f"Captured {tracker.width} × {tracker.height} RGB frame"
            if stage == 2 and tracker.details:
                status = "Detected four black squares"
        self.tracking_status.setText(status)
        if img is not None:
            height, width, _ = img.shape
            image = QtGui.QImage(img.data, width, height, width * 3, QtGui.QImage.Format.Format_RGB888)
            self.camera_view.setPixmap(QtGui.QPixmap.fromImage(image).scaledToWidth(340))
        observations = (tracker.stage_observations if 1 <= stage <= 5 else self.sim.arm.get_object_observations())
        if stage == 0 or stage >= 5:
            self.draw_workspace(observations)
        else:
            self.workspace_view.clear()
        if self.show_calculation.isChecked():
            self.calculation.setPlainText(json.dumps({"calibration": tracker.details,
                                                       "observations": observations}, indent=2))
        self.verification.setText(self.verification_text(observations) if self.show_verification.isChecked() else "")

    def update_remote_tracking(self):
        snapshot = self.status.get("object_tracking") if self.worker else None
        observations = {}
        status = "Waiting for server camera observations"
        if snapshot and isinstance(snapshot.get("sequence"), int):
            sequence = snapshot["sequence"]
            if sequence >= self.remote_sequence:
                self.remote_sequence = sequence
                status = str(snapshot.get("status", status))
                if sequence > self.remote_image_sequence and "preview_jpeg" in snapshot:
                    self.remote_image_sequence = sequence
                    try:
                        jpeg = base64.b64decode(snapshot["preview_jpeg"] or "", validate=True)
                        image = QtGui.QPixmap()
                        image.loadFromData(jpeg, "JPEG")
                        self.camera_view.setPixmap(image)
                    except (binascii.Error, TypeError, ValueError):
                        self.camera_view.clear()
                now = datetime.now(timezone.utc)
                for item in snapshot.get("objects", []):
                    try:
                        age = (now - datetime.fromisoformat(item["timestamp_utc"])).total_seconds()
                        if (item.get("frame") != "robot_base_table" or item.get("units") != "mm"
                                or not item["valid"] or not -1 <= age <= self.settings.stale_seconds):
                            continue
                        position = tuple(float(item[axis]) for axis in ("x_mm", "y_mm", "z_mm"))
                        size = tuple(float(item["dimensions_mm"][axis]) for axis in ("width", "length", "height"))
                        if (not np.isfinite([*position, *size]).all() or min(size) <= 0
                                or item["shape"] not in SHAPES or not isinstance(item["object_id"], str)):
                            continue
                        observations[item["object_id"]] = dict(
                            item, x_mm=position[0], y_mm=position[1], z_mm=position[2],
                            dimensions_mm=dict(zip(("width", "length", "height"), size)))
                    except (KeyError, ValueError, TypeError):
                        continue
        if observations != self.remote_objects:
            self.remote_objects = observations
            self.sim.show_observations(observations)
        self.tracking_status.setText(status)
        if snapshot is None:
            self.camera_view.clear()
        self.verification.clear()
        if self.tracking_dock.isVisible():
            self.draw_workspace(observations)
            if self.show_calculation.isChecked():
                self.calculation.setPlainText(json.dumps(observations, indent=2))

    def draw_workspace(self, observations):
        pixmap = QtGui.QPixmap(235, 235)
        pixmap.fill(QtGui.QColor("#e9eff7"))
        scale = 200 / self.sim.side_mm
        with QtGui.QPainter(pixmap) as painter:
            painter.drawRect(17, 17, 200, 200)
            painter.drawLine(17, 117, 217, 117)
            painter.drawLine(117, 17, 117, 217)
            painter.drawText(120, 130, "0")
            painter.drawText(188, 112, "+X")
            painter.drawText(121, 32, "+Y")
            for tag, (x, y) in enumerate(self.sim.tags_mm):
                painter.drawText(round(117 + scale * x), round(117 - scale * y), str(tag))
            for key, item in observations.items():
                point = QtCore.QPointF(117 + scale * item["x_mm"], 117 - scale * item["y_mm"])
                painter.setPen(QtGui.QColor("#126646" if item["valid"] else "#805324"))
                painter.drawEllipse(point, 3, 3)
                painter.drawText(point + QtCore.QPointF(5, -3), key)
        self.workspace_view.setPixmap(pixmap)

    def verification_text(self, observations):
        errors = []
        for key, measurement in observations.items():
            if not measurement["valid"]:
                continue
            positions = [self.sim.pb.getBasePositionAndOrientation(item["body"])[0]
                         for item in self.sim.objects.values() if item["name"] == measurement["shape"]]
            if positions:
                x, y = min(((x * 1000, y * 1000) for x, y, _ in positions),
                           key=lambda pos: np.hypot(pos[0] - measurement["x_mm"], pos[1] - measurement["y_mm"]))
                observed = measurement["x_mm"], measurement["y_mm"]
                error = np.hypot(x - observed[0], y - observed[1])
                errors.append(f"{key}  ({observed[0]:.1f}, {observed[1]:.1f}) vs ({x:.1f}, {y:.1f}) mm  Δ {error:.1f} mm")
        return "\n".join(errors)

    def group(self, title):
        group = Qt.QGroupBox(title)
        self.controls.addWidget(group)
        layout = Qt.QVBoxLayout(group)
        layout.setContentsMargins(8, 4, 8, 6)
        layout.setSpacing(4)
        return layout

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
        terrain_label = Qt.QLabel("Terrain size")
        self.terrain_menu = Qt.QComboBox()
        self.terrain_menu.setAccessibleName("Terrain size")
        terrain_label.setBuddy(self.terrain_menu)
        floor_options.addWidget(terrain_label, 0, 2)
        floor_options.addWidget(self.terrain_menu, 1, 2)
        speed_label = Qt.QLabel("Auto speed")
        self.automatic_speed_menu = Qt.QComboBox()
        self.automatic_speed_menu.setAccessibleName("Automatic speed")
        self.automatic_speed_menu.setToolTip("Speed for automatic Grab. A change applies to the next pickup.")
        speed_label.setBuddy(self.automatic_speed_menu)
        for speed in (20, 40, 50, 60, 80, 100):
            self.automatic_speed_menu.addItem(f"{speed}%", speed)
        self.automatic_speed_menu.setCurrentIndex(self.automatic_speed_menu.findData(60))
        floor_options.addWidget(speed_label, 0, 3)
        floor_options.addWidget(self.automatic_speed_menu, 1, 3)
        self.refresh_terrain_sizes()
        self.terrain_menu.currentIndexChanged.connect(self.change_terrain_size)
        layout.addLayout(floor_options)
        checkerboard = Qt.QCheckBox("Checkerboard floor")
        checkerboard.toggled.connect(self.set_floor_checkerboard)
        layout.addWidget(checkerboard)

    def hide_celebration(self):
        self.celebration.hide()
        self.balloons.flight.stop()
        self.balloons.hide()

    def refresh_terrain_sizes(self):
        with QtCore.QSignalBlocker(self.terrain_menu):
            self.terrain_menu.clear()
            for side in sorted(set(self.sim.terrain_sizes()) | {self.sim.side_mm}):
                self.terrain_menu.addItem(f"{side} mm", side)
            self.terrain_menu.setCurrentIndex(self.terrain_menu.findData(self.sim.side_mm))

    def change_terrain_size(self, index):
        side = self.terrain_menu.itemData(index)
        if side is None or side == self.sim.side_mm:
            return
        try:
            if not self.local_objects():
                raise ValueError("Terrain resizing requires an idle local simulator")
            self.sim.resize_terrain(side)
        except (OSError, ValueError, RuntimeError) as exc:
            self.set_status(str(exc), "error")
            self.refresh_terrain_sizes()
            return
        self.viewport.top_distance = side / (1800 * math.tan(math.radians(22)))
        if self.viewport.pitch == -90:
            self.viewport.distance = max(self.viewport.distance, self.viewport.top_distance)
        self.viewport.last_frame_key = None
        if self.sim.tracking:
            for key, control in self.camera_settings.items():
                control.setValue(round(getattr(self.sim.tracking, key)))
        self.camera_view.clear()
        self.workspace_view.clear()
        self.set_status(f"Terrain resized to {side} × {side} mm.", "success")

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
        grid.setVerticalSpacing(3)
        for row, (name, config) in enumerate(self.config["motors"].items()):
            label = Qt.QLabel(config["label"])
            label.setObjectName("motorLabel")
            grid.addWidget(label, row, 0)
            slider = TouchSlider()
            slider.setMinimumWidth(72)
            minimum, maximum = self.motor_display_range(name, config)
            slider.setRange(round(minimum * 10), round(maximum * 10))
            slider.setInvertedAppearance(name != "M6")
            slider.setInvertedControls(name != "M6")
            detail = f"{config['label']} in " + ("percent open." if name == "M6" else "degrees.")
            if name == "M1":
                detail += " Increasing the angle turns the base clockwise in Top view."
            elif name == "M2":
                detail += " In Simulator mode, positive angles turn the shoulder counterclockwise in the current view."
            elif name == "M3":
                detail += " In Simulator mode, positive angles turn the elbow counterclockwise in the current view."
            elif name == "M4":
                detail += " Positive angles lower the wrist in the left-facing working pose."
            elif name == "M5":
                detail += " Increasing the angle turns the wrist counterclockwise when viewed from the gripper tip toward the wrist."
            slider.setAccessibleName(f"{name} {detail}")
            slider.setToolTip(detail)
            grid.addWidget(slider, row, 1)
            spin = Qt.QDoubleSpinBox()
            spin.setToolTip(detail)
            spin.setFixedWidth(78)
            spin.setDecimals(1)
            spin.setRange(minimum, maximum)
            spin.setSuffix(" %" if name == "M6" else "°")
            spin.setButtonSymbols(Qt.QAbstractSpinBox.ButtonSymbols.NoButtons)
            spin.setKeyboardTracking(False)
            grid.addWidget(spin, row, 2)
            slider.valueChanged.connect(lambda value, spin=spin: spin.setValue(value/10))
            spin.valueChanged.connect(lambda value, name=name: self.set_motor(name, self.display_angle(name, value)))
            self.inputs[name] = slider, spin
            self.set_motor(name, self.goal[name])
            reset_column = Qt.QVBoxLayout()
            reset = button(reset_column, "↺",
                           lambda name=name: self.set_motor(name, self.settings.initial_targets(self.config)[name]),
                           description=f"Return {name} {config['label']} to its startup value.")
            reset.setAccessibleName(f"Reset {name} to startup value")
            reset.setFixedWidth(34)
            grid.addLayout(reset_column, row, 3)

    def set_motor(self, name, value):
        if self.grab_motion is None:
            self.display_motor(name, value)
        else:
            self.display_motor(name, self.goal[name])

    def display_motor(self, name, value):
        motor = self.control_config()["motors"][name]
        value = max(motor["min"], min(motor["max"], value))
        self.goal[name] = value
        angle = self.display_angle(name, value)
        for widget, display in zip(self.inputs[name], (round(angle * 10), angle)):
            with QtCore.QSignalBlocker(widget):
                widget.setValue(display)

    def display_angle(self, name, value):
        if name == "M1":
            return -value
        if not self.sync:
            return self.viewport.joint_angle_signs.get(name, 1) * value
        return value

    def motor_display_range(self, name, motor):
        return sorted(self.display_angle(name, motor[limit]) for limit in ("min", "max"))

    def control_config(self):
        return self.config if self.sync else self.sim.arm.config

    def toggle_camera_mode(self, name):
        self.viewport.action(name)
        for mode, control in self.camera_modes.items():
            control.setChecked(mode == self.viewport.mode)

    def zoom_view(self, step):
        self.viewport.zoom(step)
        self.viewport.draw(self.sim, self.sim.measured_simulation())

    def drag_joint(self, name, pixels):
        if not self.local_objects() or self.latched or self.paused:
            return
        degrees_per_pixel = {"M2": 1.0, "M3": 1.35}.get(name, .35)
        change = degrees_per_pixel * pixels + self.joint_drag_remainders[name]
        rounded_change = round(change, 1)
        self.joint_drag_remainders[name] = change - rounded_change
        if rounded_change:
            self.set_motor(name, self.goal[name] + rounded_change)

    def update_simulation_joint_limits(self, names=("M2", "M3")):
        motors = self.control_config()["motors"]
        for name in names:
            minimum, maximum = self.motor_display_range(name, motors[name])
            slider, spin = self.inputs[name]
            for widget, low, high in ((slider, round(minimum * 10), round(maximum * 10)), (spin, minimum, maximum)):
                with QtCore.QSignalBlocker(widget):
                    widget.setRange(low, high)
            self.set_motor(name, self.goal[name])

    def update_joint_angle_directions(self):
        if self.sync:
            return
        view, _ = self.viewport.camera_matrices(self.sim, 1, 1)
        # Keep the previous sign near edge-on, where clockwise motion is ambiguous.
        for name, sign in self.viewport.joint_angle_signs.items():
            _, axis = self.viewport.joint_frame(self.sim, name)
            if float(axis @ view[2:12:4]) * sign < -.15:
                self.viewport.joint_angle_signs[name] = -sign
                self.update_simulation_joint_limits((name,))

    def objects(self):
        layout = self.group("Objects (Simulator)")
        scroll = self.object_library = Qt.QScrollArea()
        scroll.setAccessibleName("Object library")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        scroll.setFrameShape(Qt.QFrame.Shape.NoFrame)
        tile_width, tile_height, gap = 78, 65, 3
        scroll.setFixedHeight(2 * tile_height + gap)
        panel = Qt.QWidget()
        grid = Qt.QGridLayout(panel)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(gap)
        grid.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        self.object_tiles = {}
        for index, (key, profile) in enumerate(self.object_profiles.items()):
            renderer = QtSvg.QSvgRenderer(profile["image_path"])
            if not renderer.isValid():
                raise ValueError(f"Invalid SVG thumbnail for {key}")
            image = QtGui.QPixmap(36, 36)
            image.fill(QtCore.Qt.GlobalColor.transparent)
            painter = QtGui.QPainter(image)
            renderer.render(painter)
            painter.end()
            name = profile["name"]
            approximate = profile.get("approximation")
            shape = profile["shape"]
            display = {"triangular_prism": "Tri. prism", "parallelepiped": "Parallel."}.get(shape, shape.title())
            tile = ObjectTile(key)
            tile.setText(display + (" *" if approximate else ""))
            tile.setAccessibleName(name)
            size = " ? ".join(f"{value:g}" for value in profile["simulation_size_mm"])
            tooltip = f"{name}, {size} mm"
            if approximate:
                tooltip += f". Simulation approximation: {approximate}"
            tooltip += ". Drag onto the terrain or click to place automatically."
            tile.setToolTip(tooltip)
            tile.setIcon(QtGui.QIcon(image))
            tile.setIconSize(image.size())
            tile.setFixedSize(tile_width, tile_height)
            tile.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            tile.clicked.connect(lambda checked=False, key=key: self.spawn_object(key))
            grid.addWidget(tile, index // 4, index % 4)
            self.object_tiles[key] = tile
        scroll.setWidget(panel)
        layout.addWidget(scroll)

    @staticmethod
    def game_controller_icon():
        icon = QtGui.QIcon()
        for mode, body, controls in ((QtGui.QIcon.Mode.Normal, "#6934a5", ("#fff1a5", "#ff9eb0", "#a4f6e5")),
                                     (QtGui.QIcon.Mode.Disabled, "#64728a", ("#dbe2ec",) * 3)):
            pixmap = QtGui.QPixmap(30, 24)
            pixmap.fill(QtCore.Qt.GlobalColor.transparent)
            painter = QtGui.QPainter(pixmap)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(body))
            painter.drawRoundedRect(QtCore.QRectF(1, 3, 28, 18), 8, 8)
            pen = QtGui.QPen(QtGui.QColor(controls[0]), 2)
            pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawLine(6, 12, 12, 12)
            painter.drawLine(9, 9, 9, 15)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            for x, y, color in ((18, 14, controls[1]), (23, 10, controls[2])):
                painter.setBrush(QtGui.QColor(color))
                painter.drawEllipse(QtCore.QPointF(x, y), 1.8, 1.8)
            painter.end()
            icon.addPixmap(pixmap, mode)
        return icon

    @staticmethod
    def axis_rotation_icon(axis):
        pixmap = QtGui.QPixmap(28, 28)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        pen = QtGui.QPen(QtCore.Qt.GlobalColor.white, 1.6)
        pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawArc(4, 4, 20, 20, 150 * 16, 300 * 16)
        painter.drawPolyline(QtGui.QPolygon([
            QtCore.QPoint(18, 1), QtCore.QPoint(14, 4), QtCore.QPoint(18, 7),
        ]))
        font = painter.font()
        font.setPixelSize(13)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(pixmap.rect(), QtCore.Qt.AlignmentFlag.AlignCenter, axis)
        painter.end()
        return QtGui.QIcon(pixmap)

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
    def gripper_icon(opened):
        filename = "ungrab-hand.png" if opened else "grab-hand.png"
        artwork = QtGui.QPixmap(str(Path(__file__).with_name(filename)))
        icon = QtGui.QIcon(artwork)
        icon.addPixmap(artwork, QtGui.QIcon.Mode.Disabled)
        return icon

    def connection(self):
        layout = self.group("Robot Status")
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
        self.message.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)

    def set_status(self, text, outcome=None):
        colors = {"error": ("Error: ", "#b91c1c"), "success": ("Successful: ", "#08752c")}
        prefix, color = colors.get(outcome, ("", "#142540"))
        self.message.setStyleSheet(f"color: {color};")
        self.message.setText(prefix + text)

    def toolbar(self, outer):
        row = Qt.QHBoxLayout()
        outer.addLayout(row)
        button(row, "Home", self.go_home, "primary")
        button(row, "Calibrate", self.settings)
        button(row, "Limits", self.limits)
        row.addStretch()
        for key, callback in (("F5", self.resume), ("F6", self.pause),
                              ("F7", lambda: self.inhibit("stop")), ("F8", self.emergency)):
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(callback)
        self.grab_button = button(row, "Grab", self.grab_selected,
                                  description="Grab. Pick up and lift the highlighted simulator object.")
        self.viewport.grab_available = lambda: self.grab_button.isEnabled()
        self.ungrab_button = button(row, "Ungrab", self.ungrab,
                                    description="Ungrab. Open the gripper and release the held object.")
        for name, control, opened in (("Grab", self.grab_button, False), ("Ungrab", self.ungrab_button, True)):
            control.setAccessibleName(name)
            control.setText("")
            control.setIcon(self.gripper_icon(opened))
            control.setProperty("gripperAction", True)
            control.setIconSize(QtCore.QSize(48, 48))
            control.setEnabled(False)
        self.motion_speed = round(self.settings.speed)

    def mode(self, sync):
        if sync and self.game_objects:
            self.real_nav.setChecked(False)
            self.set_status("Finish the pickup game before switching to Real Robot mode.", "error")
            return
        changed = sync != self.sync
        if changed:
            self.cancel_grab()
            self.ungrab_pending = False
        if not sync and self.sync:
            self.inhibit("disarm")
            if self.worker:
                self.worker.ending.set()
        self.sync = sync
        self.terrain_menu.setEnabled(not sync and not self.game_objects)
        self.automatic_speed_menu.setEnabled(not sync)
        self.update_simulation_joint_limits()
        if changed:
            self.sim.end_object_drag()
            self.sim.select_instance(None)
            self.selection_changed()
        if changed and self.sim.tracking:
            self.sim.tracking.invalidate()
        if changed:
            self.remote_sequence = -1
            self.remote_image_sequence = -1
            self.remote_objects = {}
            self.sim.show_observations({})
            self.camera_view.clear()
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
            self.set_status("Select Real Robot in the top bar to connect.", "error")
            return
        token = os.environ.get("ARM_TOKEN", "")
        if not token:
            self.set_status("Set ARM_TOKEN in the process environment before connecting.", "error")
            return
        scheme = os.environ.get("ARM_SCHEME", "ws")
        host = self.host.text().strip()
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        rate = number(float(os.environ.get("ARM_RATE", "20")), 2, 50)
        self.worker = Network(f"{scheme}://{host}:{self.port.value()}", token, rate, self.sim.arm.readiness.digest)
        self.worker.changed.connect(self.ack)
        self.worker.failed.connect(lambda message: self.set_status(message, "error"))
        self.worker.finished.connect(self.disconnected)
        self.last_ack = 0
        self.arm_pending = False
        describe_button(self.connect_button, "Disconnect")
        self.worker.start()

    def disconnected(self):
        self.remote_sequence = -1
        self.remote_image_sequence = -1
        self.worker.deleteLater()
        self.worker = None
        self.status = {}
        self.armed = self.arm_pending = False
        self.playback = self.paused_offset = None
        describe_button(self.connect_button, "Connect")

    def ack(self, status):
        first_status = not self.status
        new_camera = status.get("object_tracking")
        previous_camera = self.status.get("object_tracking")
        if (new_camera and previous_camera and new_camera["sequence"] == previous_camera["sequence"]
                and "preview_jpeg" in previous_camera and "preview_jpeg" not in new_camera):
            new_camera["preview_jpeg"] = previous_camera["preview_jpeg"]
        self.status = status
        self.last_ack = time.monotonic()
        if status.get("fault") or status.get("error"):
            self.set_status(status.get("fault") or status["error"], "error")
        elif first_status:
            self.set_status("Connected to the robot server.", "success")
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
            self.set_status("Robot armed. Press F5 to start synchronized targets.", "success")

    def arm(self):
        if not self.worker or not self.sync or self.latched or self.status.get("state") != "disarmed":
            return
        calibration = fingerprint(self.config)
        if self.status.get("calibration") != calibration:
            self.set_status("Client and server calibration fingerprints differ.", "error")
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
            self.set_status("Waiting for the controller to confirm arming.")

    def inhibit(self, command):
        if command != "disarm":
            self.cancel_grab()
            self.ungrab_pending = False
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
                motor = self.control_config()["motors"][name]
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
        if self.grab_motion is not None:
            return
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
        if self.grab_motion is not None:
            return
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
                    motors = self.config["motors"]
                    extended = any(not motors[name]["min"] <= frame["motors"][name] <= motors[name]["max"]
                                   for frame in self.capture for name in ("M2", "M3"))
                    save_recording(path, self.sim.arm.config if extended else self.config, self.capture)
                    self.set_status("Recording saved.", "success")
                except (OSError, ValueError) as exc:
                    self.set_status(str(exc), "error")

    def load(self):
        path, _ = Qt.QFileDialog.getOpenFileName(self, "Open Recording", "", "JSON (*.json)")
        if path:
            try:
                try:
                    frames = load_recording(path, self.config)
                except ValueError:
                    if self.sync or self.sim.legacy:
                        raise
                    try:
                        frames = load_recording(path, self.sim.arm.config)
                    except ValueError as exc:
                        previous = dict(self.sim.arm.config["motors"])
                        previous["M2"] = {**previous["M2"], "min": self.config["motors"]["M2"]["min"]}
                        for elbow in (previous["M3"],
                                      {**self.config["motors"]["M3"],
                                       "max": max(110, self.config["motors"]["M3"]["max"])}):
                            previous["M3"] = elbow
                            try:
                                frames = load_recording(path, {**self.sim.arm.config, "motors": previous})
                            except ValueError:
                                continue
                            break
                        else:
                            raise exc
                self.playback = self.paused_offset = None
                self.frames = frames
                self.set_status("Recording loaded. Press F5 to replay.", "success")
            except (OSError, ValueError) as exc:
                self.set_status(str(exc), "error")

    def show_settings(self):
        Qt.QMessageBox.information(self, "Configuration and Calibration",
            f"Model: {self.sim.arm.get_robot_model()['name']}\nCalibration: {self.config['calibration']}\n"
            "Host and port are in Robot Status. Update installation settings in the client environment file. "
            "Calibrate individual servos during hardware commissioning, then load the same motor configuration on both systems.")

    def limits(self):
        lines = []
        for name, motor in self.control_config()["motors"].items():
            low, high = self.motor_display_range(name, motor)
            lines.append(f"{name} {motor['label']}  {low:g} to {high:g}")
        Qt.QMessageBox.information(self, "Motor Limits", "\n".join(lines))

    def help(self):
        Qt.QMessageBox.information(self, "Robotic Arm Control",
            "Turn on Orbit to rotate the view or Pan to move it. Press the active button again to turn it off. "
            "Drag the base, wrist roll, or gripper sideways, "
            "or drag a shoulder, elbow, or wrist pitch link up or down. "
            "Pinch or use the wheel to zoom. Drag an object tile onto the terrain or click it to place automatically. "
            "Drag an object to move it, or select it and click the trash button. "
            "Real Robot mode requires connection, matching calibration, Arm and F5.\n\n"
            "Motion shortcuts\nF5 Run\nF6 Pause\nF7 Stop\nF8 Emergency Stop")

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
                self.motion_speed = round(frame["speed"])
                self.play_index += 1
            if self.play_index == len(self.frames):
                self.playback = self.frames = None
        speed = self.motion_speed
        if self.grab_motion is not None:
            if not self.paused and not self.latched:
                self.advance_grab(max(1, min(6, round(dt * 60))))
        elif not self.paused and not self.latched:
            self.sim.step(self.goal, speed, dt)
            if self.sim.grasp and self.sim.grasp[0] in self.game_objects:
                instance = self.sim.grasp[0]
                body = self.sim.objects[instance]["body"]
                if self.sim.pb.getAABB(body)[0][2] >= self.sim.terrain_top + .020:
                    self.finish_game_pickup(instance)
            snapshot = (dict(self.goal), speed)
            if self.worker and self.sync and self.armed and not stale and snapshot != self.last_sent:
                self.worker.send("move", motors=snapshot[0], speed_percent=speed)
                self.last_sent = snapshot
        if self.recording is not None:
            self.capture.append(dict(time=now-self.recording, motors=dict(self.goal), speed=speed))
        if self.ungrab_pending and self.sim.grasp is None:
            self.ungrab_pending = False
            self.set_status("Object released.", "success")
        state = self.status.get("state")
        sim_status = "Stopped" if self.latched else ("Paused" if self.paused else "Running")
        measured_angles = self.sim.measured_simulation()
        base_actual = self.display_angle("M1", measured_angles["M1"])
        base_target = self.display_angle("M1", self.goal["M1"])
        status_lines = [f"Simulator {sim_status} · Terrain {self.sim.side_mm:g} × {self.sim.side_mm:g} mm"
                        f" · Contacts: {self.sim.collision_status()}",
                        f"Simulated base {base_actual:.1f}° · Target {base_target:.1f}°"]
        if self.sim.grasp:
            status_lines.append(f"Holding object · Simulated jaws {measured_angles['M6']:.0f}% open")
        if self.worker:
            link = "Connecting / stale" if stale else "Connected"
            activity = "Active" if self.armed and not self.paused else "Inactive"
            connection = [link, f"Sync {activity}"]
            if state and state != "offline":
                connection.insert(1, state)
            status_lines.insert(0, " · ".join(connection))
        self.connection_label.setText("\n".join(status_lines))
        self.update_delete_button()
        self.arm_action.setEnabled(self.sync and not self.latched and not stale
                                   and not self.arm_pending and state == "disarmed")
        for axis, rotation in self.axis_rotation_buttons.items():
            if rotation.isChecked():
                self.viewport.rotate_axis(axis, 5 * min(dt, 0.1))
        self.update_joint_angle_directions()
        self.viewport.draw(self.sim, measured_angles)
        self.update_tracking()

    def closeEvent(self, event):
        self.timer.stop()
        self.cancel_grab()
        if self.worker:
            self.worker.ending.set()
            self.worker.wait(4500)
        self.sim.close()
        super().closeEvent(event)


STYLE = """
QMainWindow { background: #eef3fa; }
QWidget { font-family: 'Segoe UI'; font-size: 13px; color: #142540; }
QFrame#header { background: #081d3c; border-radius: 9px; }
QFrame#stage { background: #000; border-radius: 9px; }
QLabel#title { color: white; font-size: 23px; font-weight: 700; padding: 5px 15px; }
QLabel#motorLabel { color: #b91c1c; font-size: 17px; font-weight: 700; }
QToolButton#modelThumbnail { border: 2px solid #b7c9e1; border-radius: 6px; padding: 2px; }
QToolButton#modelThumbnail:checked { border-color: #075eef; background: #e1edff; }
QGroupBox { color: #08752c; font-size: 17px; font-weight: 900; background: #f7faff; border: 1px solid #b7c9e1;
            border-radius: 7px; margin-top: 24px; padding-top: 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 7px; color: #08752c; background: #ffdc54;
                  border-radius: 4px; padding: 2px 9px; }
QPushButton { background: #9cc9f5; color: #102847; border: 1px solid #608fbe; border-radius: 6px;
              padding: 6px 10px; font-weight: 600; }
QFrame#header QPushButton, QFrame#stage QPushButton { background: #152d50; color: white; border-color: #425978; }
QFrame#header QPushButton#exitButton { background: transparent; border: none; padding: 0; }
QFrame#header QPushButton#gameButton { background: #ffdf40; border-color: #e4ac16; }
QFrame#header QPushButton#gameButton:hover { background: #ffeb79; }
QFrame#header QPushButton#gameButton:pressed { background: #ffc928; }
QFrame#header QPushButton#gameButton:disabled { background: #c4cbd3; border-color: #a4adb9; }
QFrame#stage QPushButton[viewportTool="true"] { font-family: 'Segoe UI Symbol'; font-size: 20px; min-width: 26px; }
QPushButton:checked, QFrame#header QPushButton:checked, QPushButton[role="primary"] {
              background: #075eef; color: white; }
QFrame#stage QPushButton[cameraMode="true"] { border: 2px solid #425978; }
QFrame#stage QPushButton[cameraMode="true"]:checked { background: #152d50; border-color: #3399ff; }
QFrame#stage QPushButton[axisRotation="true"]:checked { background: #075eef; border-color: #70c7ff; }
QPushButton[role="stop"] { background: #c71f32; color: white; }
QPushButton[role="run"] { background: #178743; color: white; }
QPushButton:disabled { color: #687b94; }
QPushButton[gripperAction="true"]:disabled { background: #c4cbd3; border-color: #a4adb9; }
QSlider::groove:horizontal { height: 5px; background: #aabbd1; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #075eef; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; background: #075eef; border-radius: 7px; margin: -5px 0; }
"""


def main():
    app = Qt.QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    try:
        window = Window(load_config())
    except (OSError, ValueError, KeyError, StartupError) as exc:
        Qt.QMessageBox.critical(None, "Robot configuration error", str(exc))
        return 1
    window.showMaximized()
    if window.settings.gaming_mode and window.settings.client_mode == "simulator":
        QtCore.QTimer.singleShot(0, window.start_game)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
