"""Live USB camera MJPEG server; frames are retained only in memory."""
import argparse
import json
import logging
import platform
import re
import select
import shutil
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from math import gcd
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from dotenv import dotenv_values


# Linux capture modes and resolution selection
@dataclass(frozen=True)
class Mode:
    width: tuple
    height: tuple
    fourcc: str

    def supports(self, width, height):
        return all(low <= value <= high and (value - low) % step == 0
                   for value, (low, high, step) in ((width, self.width), (height, self.height)))


def parse_modes(output):
    """Parse discrete sizes and stepwise/continuous ranges from v4l2-ctl."""
    modes = set()
    fourcc = ''
    for line in output.splitlines():
        format_match = re.search(r"\[\d+\]:\s*'([^']{4})'", line)
        if format_match:
            fourcc = format_match[1]
        discrete = re.search(r'Size:\s*Discrete\s+(\d+)x(\d+)', line)
        ranged = re.search(r'Size:\s*(Stepwise|Continuous)\s+(\d+)x(\d+)\s*-\s*(\d+)x(\d+)(?:\s+with step\s+(\d+)/(\d+))?', line)
        if discrete:
            w, h = map(int, discrete.groups())
            mode = Mode((w, w, 1), (h, h, 1), fourcc)
        elif ranged:
            kind, w, h, maxw, maxh, sw, sh = ranged.groups()
            if kind == 'Stepwise' and (sw is None or sh is None):
                continue
            mode = Mode((int(w), int(maxw), int(sw or 1)),
                        (int(h), int(maxh), int(sh or 1)), fourcc)
        else:
            continue
        if fourcc and all(0 < low <= high and step > 0 for low, high, step in (mode.width, mode.height)):
            modes.add(mode)
    return modes


def read_modes(device):
    if platform.system() != 'Linux':
        raise ValueError('Automatic common resolution requires Linux V4L2; set positive WIDTH and HEIGHT on this OS')
    executable = shutil.which('v4l2-ctl')
    if executable is None:
        raise ValueError('Automatic resolution requires v4l-utils: sudo apt install v4l-utils')
    path = f'/dev/video{device}' if isinstance(device, int) else str(device)
    try:
        result = subprocess.run([executable, '--device', path, '--list-formats-ext'],
                                capture_output=True, text=True, errors='replace', timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f'Cannot query camera modes for {path}: {exc}') from exc
    if result.returncode:
        raise ValueError(f'Cannot query camera modes for {path}: {result.stderr.strip() or "check device and permissions"}')
    modes = parse_modes(result.stdout)
    if not modes:
        raise ValueError(f'No supported frame sizes reported for {path}; verify the capture node')
    return modes


def intersect_axis(a, b):
    """Intersect two bounded arithmetic progressions without enumerating pixels."""
    low, high = max(a[0], b[0]), min(a[1], b[1])
    divisor = gcd(a[2], b[2])
    difference = b[0] - a[0]
    if low > high or difference % divisor:
        return None
    modulus = b[2] // divisor
    offset = ((difference // divisor) * pow(a[2] // divisor, -1, modulus)) % modulus if modulus > 1 else 0
    step = a[2] * modulus
    first = a[0] + a[2] * offset
    first += ((low - first + step - 1) // step) * step
    return (first, high, step) if first <= high else None


def lowest_common_resolution(mode_sets):
    """Choose minimum pixel area, then width/height, shared by every camera."""
    if not mode_sets or any(not modes for modes in mode_sets):
        raise ValueError('Cannot choose a common resolution without modes for every enabled camera')
    common = {(mode.width, mode.height) for mode in mode_sets[0]}
    for modes in mode_sets[1:]:
        intersections = set()
        for width, height in common:
            for mode in modes:
                w = intersect_axis(width, mode.width)
                h = intersect_axis(height, mode.height)
                if w and h:
                    intersections.add((w, h))
        common = intersections
        if not common:
            raise ValueError('Enabled cameras have no common supported resolution; configure positive WIDTH and HEIGHT')
    return min(((w[0], h[0]) for w, h in common), key=lambda size: (size[0] * size[1], *size))


def configure_resolution(cameras, capture):
    """Resolve auto dimensions once and apply the same size to every worker."""
    width, height, fps, quality = capture
    if bool(width) != bool(height):
        raise ValueError('WIDTH and HEIGHT must both be 0 for automatic selection, or both positive')
    enabled = [camera for camera in cameras.values() if camera.enabled and camera.device is not None]
    if width == height == 0:
        mode_sets = []
        for camera in enabled:
            modes = read_modes(camera.device)
            if camera.pixel_format:
                modes = {mode for mode in modes if mode.fourcc == camera.pixel_format}
                if not modes:
                    raise ValueError(f'Camera {camera.device} does not advertise {camera.pixel_format} capture')
            mode_sets.append(modes)
        width, height = lowest_common_resolution(mode_sets)
        for camera, modes in zip(enabled, mode_sets):
            formats = {mode.fourcc for mode in modes if mode.supports(width, height)}
            camera.pixel_format = 'MJPG' if 'MJPG' in formats else sorted(formats)[0]
    for camera in cameras.values():
        camera.settings = (width, height, fps, quality)
    return width, height


# USB device discovery and mapping
INTEGRATED_NAMES = ("integrated", "built-in", "builtin", "truevision", "facetime", "surface camera")


def is_integrated(name):
    return any(word in name.casefold() for word in INTEGRATED_NAMES)


@dataclass(frozen=True)
class DirectShowCamera:
    index: int
    identifier: str
    name: str

    def __str__(self):
        return f"{self.index}: {self.name or 'DirectShow camera'}"


def directshow_cameras():
    """Return DirectShow video monikers in the same order OpenCV indexes them."""
    from ctypes import (POINTER, WINFUNCTYPE, WinDLL, byref, c_byte, c_long,
                        c_ulong, c_void_p, c_wchar_p, cast, wstring_at)

    ole = WinDLL("ole32")
    automation = WinDLL("oleaut32")
    pointer = c_void_p

    def guid(value):
        result = (c_byte * 16)()
        ole.CLSIDFromString(c_wchar_p(value), byref(result))
        return result

    def method(obj, slot, result, *args):
        address = cast(obj, POINTER(POINTER(pointer)))[0][slot]
        return WINFUNCTYPE(result, pointer, *args)(address)

    def check(result):
        if result < 0:
            raise OSError(f"DirectShow enumeration failed (HRESULT {result & 0xffffffff:#010x})")

    def release(obj):
        if obj:
            method(obj, 2, c_ulong)(obj)

    def friendly_name(moniker):
        bag = pointer()
        property_bag = guid("{55272A00-42CB-11CE-8135-00AA004BB851}")
        result = method(moniker, 9, c_long, pointer, pointer, pointer, POINTER(pointer))(
            moniker, None, None, byref(property_bag), byref(bag))
        if result < 0:
            return ""
        # A VARIANT stores its type at offset 0 and its BSTR pointer at offset 8.
        value = (c_byte * 24)()
        try:
            result = method(bag, 3, c_long, c_wchar_p, pointer, pointer)(
                bag, "FriendlyName", byref(value), None)
            if result >= 0 and value[0] == 8:  # VT_BSTR
                address = pointer.from_buffer(value, 8).value
                return wstring_at(address) if address else ""
            return ""
        finally:
            automation.VariantClear(byref(value))
            release(bag)

    check(ole.CoInitialize(None))
    device_enum, monikers = pointer(), pointer()
    try:
        clsid = guid("{62BE5D10-60EB-11D0-BD3B-00A0C911CE86}")
        iid = guid("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
        category = guid("{860BB310-5D01-11D0-BD3B-00A0C911CE86}")
        check(ole.CoCreateInstance(byref(clsid), None, 1, byref(iid), byref(device_enum)))
        check(method(device_enum, 3, c_long, pointer, POINTER(pointer), c_ulong)(
            device_enum, byref(category), byref(monikers), 0))
        cameras = []
        while monikers:
            moniker = pointer()
            result = method(monikers, 3, c_long, c_ulong, POINTER(pointer), pointer)(
                monikers, 1, byref(moniker), None)
            check(result)
            if result == 1:  # S_FALSE means the enumeration is exhausted.
                break
            display_name = pointer()
            try:
                check(method(moniker, 20, c_long, pointer, pointer, POINTER(pointer))(
                    moniker, None, None, byref(display_name)))
                cameras.append(DirectShowCamera(len(cameras), wstring_at(display_name),
                                                friendly_name(moniker)))
            finally:
                ole.CoTaskMemFree(display_name)
                release(moniker)
        return cameras
    finally:
        release(monikers)
        release(device_enum)
        ole.CoUninitialize()


def linux_cameras():
    """Prefer stable links, skip metadata nodes, and keep one node per USB camera."""
    if shutil.which("v4l2-ctl") is None:
        raise ValueError("Ubuntu camera discovery requires v4l-utils: sudo apt install v4l-utils")
    devices = Path("/dev")
    links = {}
    for directory in ("by-id", "by-path"):
        for link in sorted((devices / "v4l" / directory).glob("*")):
            if link.exists():
                links.setdefault(link.resolve(), link)
    capture_nodes = {}
    nodes = (node for node in devices.glob("video*") if node.name[5:].isdecimal())
    for node in sorted(nodes, key=lambda path: int(path.name[5:])):
        sys_node = Path("/sys/class/video4linux") / node.name
        hardware = (sys_node / "device").resolve()
        usb_device = next((parent for parent in (hardware, *hardware.parents)
                           if (parent / "idVendor").is_file()), None)
        # Platform codecs and image processors can advertise capture formats too.
        if usb_device is None or usb_device in capture_nodes:
            continue
        device = str(links.get(node, node))
        try:
            read_modes(device)
        except ValueError:
            continue
        try:
            name = (sys_node / "name").read_text(encoding="utf-8", errors="replace")
        except OSError:
            name = ""
        capture_nodes[usb_device] = (device, not is_integrated(name))
    external = [device for device, is_external in capture_nodes.values() if is_external]
    return sorted(external or [device for device, _ in capture_nodes.values()])


def discover_cameras():
    if platform.system() == "Windows":
        cameras = directshow_cameras()
        external = [camera for camera in cameras
                    if "usb#" in camera.identifier.casefold()
                    and not is_integrated(camera.name)]
        return sorted(external or cameras, key=lambda camera: camera.identifier.casefold())
    return linux_cameras()


def camera_source(device):
    """Resolve a stable DirectShow moniker to the index it has at open time."""
    if isinstance(device, DirectShowCamera):
        for camera in directshow_cameras():
            if camera.identifier.casefold() == device.identifier.casefold():
                return camera.index
        raise ValueError(f"Camera is unavailable: {device.name or device.identifier}")
    if device is None:
        raise ValueError("No camera detected for this position")
    return device


def assign_cameras(values):
    """Fill auto positions from discovery, reserving explicitly selected devices."""
    windows = platform.system() == "Windows"
    auto = [not value or str(value).strip().casefold() == "auto" for value in values]
    devices = [None] * len(values)
    reserved = set()
    detected = discover_cameras() if any(auto) else []

    def key(device):
        if windows:
            return device.index if isinstance(device, DirectShowCamera) else device
        path = f"/dev/video{device}" if isinstance(device, int) else device
        return Path(path).resolve()

    for index, value in enumerate(values):
        if auto[index]:
            continue
        value = str(value).strip()
        if value.isdecimal():
            device = int(value)
        elif not windows:
            device = value
        elif value.casefold().startswith("dshow:"):
            identifier = value[6:]
            device = next((camera for camera in directshow_cameras()
                           if camera.identifier.casefold() == identifier.casefold()),
                          DirectShowCamera(-1, identifier, ""))
        else:
            raise ValueError(f"Expected auto, a Windows camera index, or a dshow: identifier, got {value!r}")
        devices[index] = device
        reserved.add(key(device))

    available = iter(device for device in detected if key(device) not in reserved)
    for index, automatic in enumerate(auto):
        if automatic:
            devices[index] = next(available, None)
    return devices


# Local diagnostics and preview windows
def display_resolutions(device, name=None):
    """Print driver-reported formats, frame sizes/ranges, and frame rates.

    Example: display_resolutions(0, 'FRONT') queries /dev/video0.
    Returns True when modes were reported; preview can continue on failure.
    """
    path = f'/dev/video{device}' if isinstance(device, int) else str(device)
    print(f'\n=== {name or path}: supported resolutions ({path}) ===', flush=True)
    if platform.system() != 'Linux':
        print('Mode enumeration requires Linux V4L2 for these camera tests.', flush=True)
        return False
    executable = shutil.which('v4l2-ctl')
    if executable is None:
        print('Cannot enumerate modes: install v4l-utils with: sudo apt install v4l-utils', flush=True)
        return False
    try:
        result = subprocess.run([executable, '--device', path, '--list-formats-ext'],
                                capture_output=True, text=True, errors='replace', timeout=15,
                                check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f'Cannot enumerate modes for {path}: {exc}', flush=True)
        return False
    if result.stdout.strip():
        print(result.stdout.strip(), flush=True)
    if result.returncode != 0:
        print(f'Mode query failed for {path}: {result.stderr.strip() or "check device and permissions"}', flush=True)
        return False
    if 'Size:' not in result.stdout:
        print('No frame sizes reported by this device; verify it is a capture node.', flush=True)
        return False
    return True


WIDTH, HEIGHT, FPS = 640, 480, 15
PREVIEW_TITLES = ("FRONT", "BACK", "LEFT SIDE", "RIGHT SIDE")
PREVIEW_SECONDS = 0.5


def show_status(title, message):
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    cv2.putText(frame, message, (24, HEIGHT // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (255, 255, 255), 2)
    cv2.imshow(title, frame)


def show_frame(title, frame, label):
    image = frame.copy()
    cv2.rectangle(image, (0, 0), (min(image.shape[1] - 1, 205), 32), (0, 0, 0), -1)
    cv2.putText(image, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 2)
    cv2.imshow(title, image)


def exit_requested(titles):
    if cv2.waitKey(1) & 0xff in (ord("q"), ord("Q"), 27):
        return True
    try:
        return any(cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
                   for title in titles)
    except cv2.error:
        # Some HighGUI backends remove the window handle as soon as it closes.
        return True


def open_camera(device, title, backend):
    try:
        source = camera_source(device)
    except (OSError, ValueError) as error:
        show_status(title, "Camera not detected")
        print(f"{title}: {error}", flush=True)
        return None
    cap = cv2.VideoCapture(source, backend)
    if not cap.isOpened():
        cap.release()
        show_status(title, "Could not open camera")
        print(f"{title}: could not open camera", flush=True)
        return None
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((code >> (8 * offset)) & 255) for offset in range(4))
        print(f"{title}: opened, format={fourcc!r}, "
              f"FPS={cap.get(cv2.CAP_PROP_FPS):g}", flush=True)
    except Exception:
        cap.release()
        raise
    return cap


def preview_in_turn(devices, titles, backend):
    for title in titles:
        show_status(title, "Waiting for camera...")
    while True:
        for device, title in zip(devices, titles):
            if exit_requested(titles):
                return
            cap = open_camera(device, title, backend)
            if cap is None:
                time.sleep(0.1)
                continue
            try:
                deadline = time.monotonic() + PREVIEW_SECONDS
                last_frame = None
                while time.monotonic() < deadline:
                    if exit_requested(titles):
                        return
                    ok, frame = cap.read()
                    if not ok:
                        show_status(title, "Could not read frame")
                        last_frame = None
                        break
                    last_frame = frame
                    show_frame(title, frame, "LIVE")
                if last_frame is not None:
                    show_frame(title, last_frame, "LAST FRAME")
            finally:
                cap.release()


def run_preview(args, parser):
    """Open one live preview per requested camera, including offline slots."""
    count = args.preview or 1
    windows = platform.system() == "Windows"
    backend = cv2.CAP_DSHOW if windows else cv2.CAP_V4L2
    if args.devices and len(args.devices) != count:
        parser.error(f"provide exactly {count} camera device(s)")
    try:
        if args.list_cameras:
            for device in discover_cameras():
                print(f"{device} | dshow:{device.identifier}" if isinstance(device, DirectShowCamera)
                      else device)
            return
        devices = assign_cameras(args.devices or ["auto"] * count)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    titles = [f"{position} [{device if device is not None else 'undetected'}]"
              for position, device in zip(PREVIEW_TITLES, devices)]
    cameras = {}
    offline = set()
    frame_counts = dict.fromkeys(titles, 0)
    print("Press Q or Esc in any preview window to exit.", flush=True)
    try:
        for index, title in enumerate(titles):
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, 360, 270)
            cv2.moveWindow(title, 40 + index % 2 * 380, 40 + index // 2 * 310)
            show_status(title, "Opening camera...")

        if args.sequential and count > 1:
            if not windows:
                for title, device in zip(titles, devices):
                    if device is not None:
                        display_resolutions(device, title)
            preview_in_turn(devices, titles, backend)
            return

        for title, device in zip(titles, devices):
            if exit_requested(titles):
                return
            if not windows and device is not None:
                display_resolutions(device, title)
            cap = open_camera(device, title, backend)
            if cap is None:
                offline.add(title)
                continue
            cameras[title] = cap

        last_report = time.monotonic()
        while not exit_requested(titles):
            for title, cap in cameras.items():
                ok, frame = cap.read()
                if ok:
                    cv2.imshow(title, frame)
                    frame_counts[title] += 1
                    offline.discard(title)
                elif title not in offline:
                    show_status(title, "Could not read frame")
                    offline.add(title)
            now = time.monotonic()
            elapsed = now - last_report
            if elapsed >= 5:
                print(" | ".join(f"{title}: {frame_counts[title] / elapsed:.1f} FPS"
                                 for title in titles), flush=True)
                frame_counts = dict.fromkeys(titles, 0)
                last_report = now
            if not cameras:
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        for cap in cameras.values():
            cap.release()
        cv2.destroyAllWindows()


# Camera streaming service

POSITIONS = (('front', 'FRONT_CAMERA'), ('back', 'BACK_CAMERA'),
             ('left', 'LEFT_CAMERA'), ('right', 'RIGHT_CAMERA'))


def integer(settings, key, default, low, high):
    """Read a bounded integer, e.g. integer({}, 'FPS', 15, 1, 120)."""
    try:
        value = int(settings.get(key, default))
        if not low <= value <= high:
            raise ValueError()
        return value
    except (TypeError, ValueError):
        raise ValueError(f'{key} must be an integer from {low} to {high}') from None


class Camera:
    def __init__(self, name, device, enabled, settings, stop):
        self.name, self.device, self.enabled = name, device, enabled
        self.settings, self.stop = settings, stop
        self.condition = threading.Condition()
        self.frame = None
        self.sequence = 0
        self.connected = False
        self.thread = None
        self.pixel_format = None

    def start(self):
        if self.enabled and self.device is not None:
            self.thread = threading.Thread(target=self.capture, name=self.name, daemon=True)
            self.thread.start()

    def capture(self):
        """Reconnect independently and replace the single latest JPEG frame."""
        width, height, fps, quality = self.settings
        backend = cv2.CAP_DSHOW if platform.system() == 'Windows' else cv2.CAP_V4L2
        while not self.stop.is_set():
            cap = None
            try:
                cap = cv2.VideoCapture(camera_source(self.device), backend)
                if not cap.isOpened():
                    raise RuntimeError('unable to open device; check mapping and permissions')
                if self.pixel_format:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.pixel_format))
                # Auto selection resolves zero dimensions before workers start.
                if width and height:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                for prop, value in ((cv2.CAP_PROP_FPS, fps), (cv2.CAP_PROP_BUFFERSIZE, 1)):
                    cap.set(prop, value)
                if self.pixel_format:
                    actual = int(cap.get(cv2.CAP_PROP_FOURCC))
                    expected = cv2.VideoWriter_fourcc(*self.pixel_format)
                    if actual != expected:
                        reported = ''.join(chr((actual >> (8 * offset)) & 255)
                                           for offset in range(4)) if actual else 'unknown'
                        logging.warning('%s: requested capture format %s, driver reports %r',
                                        self.name, self.pixel_format, reported)
                while not self.stop.is_set():
                    started = time.monotonic()
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError('camera read failed; reconnecting')
                    if width and height and frame.shape[:2] != (height, width):
                        raise RuntimeError(f'camera delivered {frame.shape[1]}x{frame.shape[0]}, '
                                           f'expected {width}x{height}; check supported modes')
                    ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                    if not ok:
                        raise RuntimeError('JPEG encoding failed')
                    with self.condition:
                        self.frame = jpeg.tobytes()
                        self.sequence += 1
                        self.connected = True
                        self.condition.notify_all()
                    self.stop.wait(max(0, 1 / fps - (time.monotonic() - started)))
            except Exception as exc:
                logging.warning('%s: %s', self.name, exc)
            finally:
                with self.condition:
                    self.connected = False
                    self.frame = None
                    self.condition.notify_all()
                if cap is not None:
                    cap.release()
            self.stop.wait(2)

    def status(self):
        with self.condition:
            return {'enabled': self.enabled, 'connected': self.connected,
                    'state': 'disabled' if not self.enabled else
                    ('connected' if self.connected else 'offline')}


def configure_stream_socket(connection):
    """Bound writes and probe idle TCP streams for unreachable clients."""
    connection.settimeout(5)
    connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    if platform.system() == 'Windows':
        connection.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 10000, 2000))
    elif platform.system() == 'Linux':
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 10)
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 2)
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)


def handler_for(cameras, stop):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/status':
                body = json.dumps({name: camera.status() for name, camera in cameras.items()}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)
                return
            camera = cameras.get(self.path.removeprefix('/stream/')) if self.path.startswith('/stream/') else None
            if camera is None or not camera.enabled:
                self.send_error(404, 'Camera not configured')
                return
            try:
                configure_stream_socket(self.connection)
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                sequence = -1
                while not stop.is_set():
                    readable, _, _ = select.select([self.connection], [], [], 0)
                    if readable and not self.connection.recv(1, socket.MSG_PEEK):
                        break
                    with camera.condition:
                        camera.condition.wait_for(lambda: stop.is_set() or
                                                  (camera.frame is not None and camera.sequence != sequence), 1)
                        if stop.is_set():
                            break
                        if camera.frame is None or camera.sequence == sequence:
                            continue
                        frame, sequence = camera.frame, camera.sequence
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' +
                                     str(len(frame)).encode() + b'\r\n\r\n' + frame + b'\r\n')
                    self.wfile.flush()
            except OSError as exc:
                logging.debug('Stream connection ended for %s: %s', self.path, exc)

        def log_message(self, fmt, *args):
            logging.debug(fmt, *args)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-v', type=int, choices=(0, 1, 2), default=1)
    parser.add_argument('-p', type=int, help='video port override')
    diagnostics = parser.add_mutually_exclusive_group()
    diagnostics.add_argument('--preview', type=int, choices=range(1, 5),
                             help='Preview 1 to 4 cameras locally instead of serving video.')
    diagnostics.add_argument('--list-cameras', action='store_true', help='List devices and exit.')
    parser.add_argument('devices', nargs='*', metavar='DEVICE', help='Device overrides for --preview.')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--sequential', action='store_true', help='Cycle through preview cameras.')
    modes.add_argument('--simultaneous', action='store_true', help='Preview all cameras together (default).')
    args = parser.parse_args()
    if not args.preview and (args.devices or args.sequential or args.simultaneous):
        parser.error('Device overrides and preview modes require --preview COUNT')
    if args.preview or args.list_cameras:
        return run_preview(args, parser)
    logging.basicConfig(level=(logging.ERROR, logging.INFO, logging.DEBUG)[args.v],
                        format='%(asctime)s %(levelname)s %(message)s')
    settings = dotenv_values(Path(__file__).with_name('.env.camera'))
    try:
        count = integer(settings, 'CAMERA_COUNT', 2, 1, 4)
        capture = tuple(integer(settings, key, default, low, high) for key, default, low, high in
                        [('WIDTH', 640, 0, 7680), ('HEIGHT', 480, 0, 4320),
                         ('FPS', 10, 1, 120), ('JPEG_QUALITY', 80, 1, 100)])
        if bool(capture[0]) != bool(capture[1]):
            raise ValueError('WIDTH and HEIGHT must both be 0 for automatic selection, or both positive')
        video_format = (settings.get('VIDEO_FORMAT') or '').strip().upper() or 'MJPEG'
        if video_format not in ('AUTO', 'MJPEG', 'MJPG'):
            raise ValueError('VIDEO_FORMAT must be AUTO or MJPEG')
        port = integer({'PORT': args.p if args.p is not None else settings.get('SERVER_PORT', 14095)}, 'PORT', 14095, 1, 65535)
        stop = threading.Event()
        cameras = {}
        devices = assign_cameras([settings.get(key) for _, key in POSITIONS[:count]])
        for index, (name, _) in enumerate(POSITIONS):
            device = devices[index] if index < count else None
            cameras[name] = Camera(name, device, index < count, capture, stop)
            if video_format != 'AUTO':
                cameras[name].pixel_format = 'MJPG'
            if index < count:
                if device is None:
                    logging.warning('%s: no camera detected for this position', name)
                else:
                    logging.info('%s: camera %s', name, device)
        width, height = configure_resolution(cameras, capture)
        logging.info('Capture resolution for all enabled cameras: %sx%s (%s)', width, height,
                     'lowest common supported mode' if capture[0] == 0 else 'configured')
        server = ThreadingHTTPServer((settings.get('SERVER_HOST') or '127.0.0.1', port), handler_for(cameras, stop))
        server.daemon_threads = True
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    def shutdown(signum, frame):
        stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    try:
        for camera in cameras.values():
            camera.start()
        logging.info('Video listening on %s:%s', *server.server_address)
        server.serve_forever(poll_interval=0.25)
    finally:
        stop.set()
        server.server_close()
        for camera in cameras.values():
            with camera.condition:
                camera.condition.notify_all()
            if camera.thread:
                camera.thread.join(timeout=5)


if __name__ == '__main__':
    main()
