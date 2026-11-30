"""Single-owner USB camera worker for the WebSocket server."""
import base64
import json
import math
import threading
import time
from datetime import datetime, timezone

import cv2
import numpy as np

from .profiles import geometry_digest, load_profile, positive
from .tracking import Localizer, TrackStore


class USBTracking:
    def __init__(self, settings):
        """Validate measured camera calibration and object definitions, then start the acquisition thread.

        Require calibration for the active robot geometry, capture resolution and tabletop
        coordinate frame.
        """
        self.settings = settings
        data = json.loads(settings.camera_file.read_text(encoding="utf-8"))
        profile = load_profile(settings.models_dir, settings.model_id)
        if (data.get("schema_version") != 1 or data.get("verified") is not True
                or data.get("geometry_digest") != geometry_digest(profile)
                or data.get("frame") != "robot_base_table"):
            raise ValueError("USB camera calibration must be verified for the active geometry and table frame")
        self.resolution = (settings.camera_width, settings.camera_resolution_height)
        # Camera intrinsics and marker geometry are valid only for the calibrated setup.
        if data.get("resolution") != list(self.resolution) or data.get("tag_size_mm") != settings.tag_size:
            raise ValueError("Camera resolution or measured tag size differs from calibration")
        self.intrinsics = np.asarray(data["intrinsics"], dtype=float)
        self.distortion = np.asarray(data["distortion"], dtype=float)
        centers = np.asarray(data["centers_mm"], dtype=float)
        table = np.asarray(data["table_bounds_mm"], dtype=float)
        if (self.intrinsics.shape != (3, 3) or self.distortion.shape not in ((4,), (5,), (8,), (12,), (14,))
                or centers.shape != (4, 2) or table.shape != (2, 2)
                or not all(np.isfinite(values).all() for values in (self.intrinsics, self.distortion, centers, table))
                or min(self.intrinsics[0, 0], self.intrinsics[1, 1]) <= 0
                or not np.allclose(self.intrinsics[2], [0, 0, 1])
                or np.linalg.matrix_rank(centers[1:] - centers[0]) != 2
                or np.any(centers - settings.tag_size / 2 < table[0])
                or np.any(centers + settings.tag_size / 2 > table[1])):
            raise ValueError("Invalid USB intrinsics, distortion, measured table or tag geometry")
        self.localizer = Localizer(centers, settings.tag_size, settings.reprojection_error)
        self.types = []
        used_hues = []
        for entry in data.get("object_types", []):
            shape, color = entry["shape"], entry["rgb"]
            if (shape not in ("Cube", "Block", "Ball", "Cylinder") or len(color) != 3
                    or any(type(channel) is not int or not 0 <= channel <= 255 for channel in color)):
                raise ValueError("Invalid calibrated object shape or RGB color")
            hue = int(cv2.cvtColor(np.array([[color]], np.uint8), cv2.COLOR_RGB2HSV)[0, 0, 0])
            if any(min(abs(hue - other), 180 - abs(hue - other)) <= 18 for other in used_hues):
                raise ValueError("Calibrated object colors must be separable")
            used_hues.append(hue)
            dimensions = entry.get("dimensions_mm")
            if dimensions is not None:
                if entry.get("source") != "user measured" or len(dimensions) != 3:
                    raise ValueError("Physical object dimensions require user measurements")
                for dimension in dimensions:
                    positive(dimension, "measured object dimension")
                if shape in ("Cube", "Ball") and len(set(dimensions)) != 1:
                    raise ValueError("Cube and sphere dimensions must be equal")
            self.types.append((shape, dimensions, tuple(color)))
        self.store = TrackStore(settings.stale_seconds)
        self.status = "Opening USB camera"
        self.preview = None
        self.sequence = 0
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.worker = threading.Thread(target=self.run, name="arm-usb-camera", daemon=True)
        self.worker.start()

    def snapshot(self, after=-1):
        """Return the current transport-ready status and up to twelve tracked objects.

        Include a JPEG preview only when the latest sequence is newer than after.
        """
        with self.lock:
            fields = ("object_id", "shape", "frame", "units", "x_mm", "y_mm", "z_mm", "dimensions_mm",
                      "z_source", "sequence", "timestamp_utc", "valid", "stale", "distance_mm",
                      "base_rotation_deg")
            result = {"status": self.status, "sequence": self.sequence,
                      "objects": [{key: item[key] for key in fields if key in item}
                                  for item in list(self.store.observations().values())[:12]]}
            if self.sequence > after:
                result["preview_jpeg"] = self.preview
            return result

    def observations(self):
        """Return a lock-protected snapshot of the latest object tracks."""
        with self.lock:
            return self.store.observations()

    def run(self):
        """Own the USB device, measure frames and publish observations and a size-limited preview.

        On capture or calibration failure, clear stale output, release the device and retry after a
        delay.
        """
        device = self.settings.camera_device
        while not self.stopping.is_set():
            source = cv2.VideoCapture(int(device) if device.isdecimal() else device)
            try:
                source.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
                source.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
                source.set(cv2.CAP_PROP_FPS, self.settings.camera_fps)
                while not self.stopping.is_set() and source.isOpened():
                    ok, bgr = source.read()
                    if not ok:
                        break
                    captured = time.monotonic()
                    stamp = datetime.now(timezone.utc).isoformat()
                    if bgr.shape[1::-1] != self.resolution:
                        raise ValueError("USB camera delivered an uncalibrated resolution")
                    overlay, detections, _, status = self.localizer.measure(
                        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.intrinsics, self.distortion,
                        self.types, self.sequence + 1, stamp)
                    preview = cv2.resize(overlay, (320, round(320 * self.resolution[1] / self.resolution[0])),
                                         interpolation=cv2.INTER_AREA)
                    encoded, jpeg = cv2.imencode(".jpg", cv2.cvtColor(preview, cv2.COLOR_RGB2BGR),
                                                [cv2.IMWRITE_JPEG_QUALITY, 45])
                    with self.lock:
                        self.sequence += 1
                        self.status = status
                        self.preview = base64.b64encode(jpeg).decode("ascii") if encoded and len(jpeg) <= 15000 else None
                        # Expire older measurements before assigning IDs to new observations.
                        self.store.tracks = {key: item for key, item in self.store.tracks.items()
                                             if captured - item[0] <= self.store.timeout}
                        self.store._associate(detections, captured)
                    self.stopping.wait(max(0, 1 / self.settings.tracking_rate - (time.monotonic() - captured)))
                failure = "USB camera disconnected or unavailable"
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                failure = f"USB camera error ({exc})"
            finally:
                # Release the old device handle before retrying after a disconnect.
                source.release()
            with self.lock:
                self.sequence += 1
                self.status = failure
                self.preview = None
                self.store.tracks.clear()
            self.stopping.wait(1)

    def close(self):
        """Signal the camera worker to stop and wait up to two seconds for it to finish."""
        self.stopping.set()
        self.worker.join(timeout=2)
