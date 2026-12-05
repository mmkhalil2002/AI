"""AprilTag calibration and HSV localization from RGB frames."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import math
import time

import cv2
import numpy as np


def plane_point(homography, pixel):
    """Project an image pixel onto the table with the provided homography.

    Return the homogeneous vector and its normalized tabletop X and Y, or reject a point at
    infinity.
    """
    q = homography @ np.array([*pixel, 1.])
    if not np.isfinite(q).all() or abs(q[2]) < 1e-9:
        raise ValueError("Pixel is outside the calibrated plane")
    return q, q[:2] / q[2]


def height_point(intrinsics, rotation, translation, pixel, height):
    # Invert the world-to-camera transform to obtain the ray origin in table coordinates.
    """Intersect the camera ray through a pixel with a plane at the supplied height in millimeters.

    Use intrinsics and the world-to-camera rotation and translation. Reject parallel rays and
    intersections behind the camera.
    """
    camera = -rotation.T @ translation.reshape(3)
    direction = rotation.T @ np.linalg.solve(intrinsics, [*pixel, 1])
    if abs(direction[2]) < 1e-9:
        raise ValueError("Camera ray is parallel to the height plane")
    scale = (height - camera[2]) / direction[2]
    if scale <= 0:
        raise ValueError("Height plane is behind the camera")
    return camera + scale * direction


class Localizer:
    def __init__(self, centers, tag_size, max_error, *, black_squares=False):
        """Configure the marker detector and build known 3D corner coordinates from table marker centers.

        Marker dimensions and centers are in millimeters. max_error is the allowed reprojection
        error in pixels.
        """
        self.black_squares = black_squares
        if not black_squares:
            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        half = tag_size / 2
        order = np.array([[-half, half, 0], [half, half, 0],
                          [half, -half, 0], [-half, -half, 0]])
        self.corners = {index: order + [x, y, 0] for index, (x, y) in enumerate(centers)}
        self.max_error = max_error

    @staticmethod
    def square_markers(rgb):
        """Locate four simulated black squares and return ordered image corners with marker IDs.

        Require one suitable convex quadrilateral per quadrant and refine its corners to subpixel
        locations.
        """
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        height, width = gray.shape
        contours, _ = cv2.findContours(cv2.inRange(gray, 0, 12), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        squares = {}
        for contour in contours:
            if not 40 <= cv2.contourArea(contour) <= width * height / 16:
                continue
            quad = cv2.approxPolyDP(contour, .025 * cv2.arcLength(contour, True), True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            quad = quad.reshape(4, 2)
            x, y = quad.mean(axis=0)
            quadrant = (x >= width / 2, y >= height / 2)
            if quadrant in squares:
                return [], None
            top, bottom = np.split(quad[quad[:, 1].argsort()], 2)
            corners = np.vstack((top[top[:, 0].argsort()], bottom[bottom[:, 0].argsort()[::-1]]))
            corners = corners.astype(np.float32).reshape(1, 4, 2)
            cv2.cornerSubPix(gray, corners.reshape(4, 1, 2), (3, 3), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .01))
            squares[quadrant] = corners
        # Map each visible image quadrant to the fixed marker ID used by the tabletop profile.
        order = ((False, True), (True, True), (True, False), (False, False))
        visible = [(squares[key], index) for index, key in enumerate(order) if key in squares]
        if len(visible) < 3:
            return [], None
        return ([corners for corners, _ in visible],
                np.array([index for _, index in visible], dtype=np.int32).reshape(-1, 1))

    @staticmethod
    def cylinder_silhouette(footprint, camera, dimensions):
        """Fit the projected top and bottom circles of an upright cylinder on the table plane."""
        points = footprint.reshape(-1, 2)
        camera_xy = camera[:2]
        direction = points.mean(axis=0) - camera_xy
        distance = np.linalg.norm(direction)
        radial = direction / distance if distance > 1e-6 else np.array([1., 0.])
        lateral = np.array([-radial[1], radial[0]])
        radius = dimensions[0] / 2
        scale = 1 - dimensions[2] / camera[2]
        across = points @ lateral
        top = (max(points @ radial) - radius / scale) * radial + (min(across) + max(across)) / 2 * lateral
        base = camera_xy + (top - camera_xy) * scale
        angles = np.arange(32) * (math.tau / 32)
        circle = radius * np.column_stack((np.cos(angles), np.sin(angles)))
        expected = cv2.convexHull(np.vstack((base + circle, top + circle / scale)).astype(np.float32))
        observed = cv2.convexHull(footprint)
        overlap, _ = cv2.intersectConvexConvex(observed, expected)
        union = cv2.contourArea(observed) + cv2.contourArea(expected) - overlap
        return 2 * (1 - overlap / union), top

    @staticmethod
    def classify_catalog(contour, plane, homography, camera, pixel, candidates):
        """Compare a segmented contour to the candidate catalog footprints for its color.

        Use projected dimensions and fill to return a profile match, an ambiguous result, or None
        when no candidate fits.
        """
        footprint = cv2.perspectiveTransform(contour.astype(np.float32), homography)
        top_contours, _ = cv2.findContours(plane, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        top = max(top_contours, key=cv2.contourArea) if top_contours else contour
        top_footprint = cv2.perspectiveTransform(top.astype(np.float32), homography)
        _, center = plane_point(homography, pixel)
        _, adjacent = plane_point(homography, (pixel[0] + 1, pixel[1]))
        pixel_width = np.linalg.norm(adjacent - center)
        scores = []
        for name, dimensions, profile_id in candidates:
            if name == "Cylinder":
                if camera[2] > dimensions[2]:
                    error, _ = Localizer.cylinder_silhouette(footprint, camera, dimensions)
                    scores.append((error, name, dimensions, profile_id))
                continue
            flat_top = name in ("Cube", "Block", "Parallelepiped")
            measurement = top_footprint if flat_top else footprint
            measured = sorted(cv2.minAreaRect(measurement)[1])
            if measured[0] <= 0:
                continue
            fill = cv2.contourArea(measurement) / math.prod(measured)
            height = dimensions[2] if flat_top else dimensions[2] / 2
            # Correct the projected footprint for its assumed height above the table.
            scale = 1 - height / camera[2]
            measured = [(value + pixel_width) * scale for value in measured]
            expected = sorted(dimensions[:2])
            target_fill = {"Cone": .78, "Ball": .78, "Triangular prism": .65}.get(name, .95)
            error = sum(abs(math.log(actual / nominal)) for actual, nominal in zip(measured, expected))
            scores.append((error + 1.4 * abs(fill - target_fill), name, dimensions, profile_id))
        scores.sort()
        if not scores or scores[0][0] > .65:
            return None
        best = scores[0]
        if len(scores) > 1 and scores[1][0] - best[0] < .065:
            return "Unknown", None, None
        return best[1:]

    def measure(self, rgb, intrinsics, distortion, types, sequence, timestamp):
        """Calibrate a frame using the visible markers and derive object observations from its pixels.

        Return the annotated RGB image, detections, calibration details and status. Valid 3D
        observations require a supported known height.
        """
        rgb = cv2.undistort(rgb, intrinsics, distortion)
        overlay = rgb.copy()
        if self.black_squares:
            corners, ids = self.square_markers(rgb)
        else:
            corners, ids, _ = self.detector.detectMarkers(rgb)
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(overlay, corners, ids)
        tag_view = overlay.copy()
        visible_ids = [] if ids is None else [int(tag) for tag in ids.ravel()]
        if (len(visible_ids) < 3 or len(set(visible_ids)) != len(visible_ids)
                or any(tag not in self.corners for tag in visible_ids)):
            markers = "black squares" if self.black_squares else "AprilTags"
            return overlay, [], {"views": (rgb, tag_view)}, f"Waiting for at least three of four {markers}"
        points = np.concatenate(corners).reshape(-1, 2).astype(np.float64)
        world = np.concatenate([self.corners[tag] for tag in visible_ids])
        # Calibrate the image-to-table transform separately from the 3D camera pose.
        homography, _ = cv2.findHomography(points, world[:, :2])
        if homography is None or not np.isfinite(homography).all() or np.linalg.matrix_rank(homography) != 3:
            return overlay, [], {}, "Degenerate tag calibration"
        ok, rvec, translation = cv2.solvePnP(world, points, intrinsics, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return overlay, [], {}, "Unable to estimate camera pose"
        rotation, _ = cv2.Rodrigues(rvec)
        projected, _ = cv2.projectPoints(world, rvec, translation, intrinsics, None)
        error = float(np.max(np.linalg.norm(projected.reshape(-1, 2) - points, axis=1)))
        homography_pixels = cv2.perspectiveTransform(
            world[:, :2].copy().reshape(-1, 1, 2), np.linalg.inv(homography)).reshape(-1, 2)
        error = max(error, float(np.max(np.linalg.norm(homography_pixels - points, axis=1))))
        if np.any((world @ rotation.T + translation.ravel())[:, 2] <= 0) or error > self.max_error:
            return overlay, [], {}, f"Rejected calibration ({error:.2f} px)"
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        camera = -rotation.T @ translation.ravel()
        detections = []
        grouped = {}
        for name, dimensions, color, *profile in types:
            grouped.setdefault(color, []).append((name, dimensions, profile[0] if profile else None))
        for color, candidates in grouped.items():
            catalog = candidates[0][2] is not None
            hue, saturation, _ = map(int, cv2.cvtColor(np.array([[color]], np.uint8), cv2.COLOR_RGB2HSV)[0, 0])
            delta = np.abs(hsv[:, :, 0].astype(np.int16) - hue)
            mask = ((np.minimum(delta, 180 - delta) <= (6 if catalog else 9))
                    & (hsv[:, :, 1] >= (.78 * saturation if catalog else 175))
                    & (hsv[:, :, 2] >= 55)).astype(np.uint8)
            if catalog:
                mask[hsv[:, :, 1] > saturation + 38] = 0
            for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                if cv2.contourArea(contour) < 30:
                    continue
                region = np.zeros(mask.shape, np.uint8)
                cv2.drawContours(region, [contour], -1, 1, cv2.FILLED)
                # The overhead-facing surface receives the strongest directional light.
                values = hsv[:, :, 2][(region & mask) != 0]
                plane = (region & mask) * (hsv[:, :, 2] >= np.percentile(values, 75) - 2)
                moments = cv2.moments(plane.astype(np.uint8))
                if moments["m00"] <= 0:
                    continue
                pixel = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
                classification = (self.classify_catalog(contour, plane, homography, camera, pixel, candidates)
                                  if catalog else candidates[0])
                if classification is None:
                    continue
                name, dimensions, profile_id = classification
                height = dimensions[2] if dimensions is not None else None
                if catalog and name == "Cylinder" and camera[2] > height:
                    footprint = cv2.perspectiveTransform(contour.astype(np.float32), homography)
                    _, center = self.cylinder_silhouette(footprint, camera, dimensions)
                    pixel = tuple(cv2.perspectiveTransform(center.reshape(1, 1, 2),
                                                           np.linalg.inv(homography))[0, 0])
                q, tabletop = plane_point(homography, pixel)
                known = height is not None and (name in ("Cube", "Block", "Parallelepiped")
                                                or name == "Cylinder" and catalog)
                point = height_point(intrinsics, rotation, translation, pixel, height) if known else tabletop
                if dimensions:
                    scale_point = height_point(intrinsics, rotation, translation, (pixel[0] + 1, pixel[1]),
                                               height if known else 0)
                    scale_origin = point if known else height_point(intrinsics, rotation, translation, pixel, 0)
                    estimated_area = cv2.contourArea(contour) * np.linalg.norm(scale_point - scale_origin) ** 2
                    nominal_area = dimensions[0] * dimensions[1]
                    if not .3 * nominal_area < estimated_area < 2.5 * nominal_area:
                        continue
                x, y = map(float, point[:2])
                left, top, width, depth = cv2.boundingRect(contour)
                cv2.drawContours(overlay, [contour], -1, color, 1)
                cv2.rectangle(overlay, (left, top), (left + width, top + depth), color, 1)
                cv2.circle(overlay, tuple(map(round, pixel)), 3, (255, 255, 255), -1)
                detections.append(dict(type="object_observation", shape=name, profile_id=profile_id,
                                       rgb=color, frame="robot_base_table",
                                       units="mm", x_mm=x, y_mm=y, z_mm=height / 2 if known else None,
                                       z_source="known_height" if known else "unknown",
                                       distance_mm=math.hypot(x, y), base_rotation_deg=math.degrees(math.atan2(x, y)),
                                       valid=known, sequence=sequence, timestamp_utc=timestamp,
                                       dimensions_mm=dict(zip(("width", "length", "height"), dimensions))
                                       if dimensions else None,
                                       pixel=pixel, homogeneous=q.tolist(), tabletop_mm=tabletop.tolist(),
                                       bbox=[left, top, width, depth]))
        details = dict(homography=homography.tolist(), tag_pixels=points.tolist(),
                       tag_world_mm=world.tolist(), reprojection_error_px=error, views=(rgb, tag_view))
        return overlay, detections, details, f"Calibrated ({error:.2f} px), {len(detections)} detections"


class TrackStore:
    def __init__(self, timeout):
        """Initialize an empty track store with an observation timeout in seconds."""
        self.timeout = timeout
        self.next_id = 1
        self.tracks = {}

    def _associate(self, items, captured):
        """Associate fresh detections with nearby compatible tracks at the monotonic capture time.

        Assign fresh IDs when needed and mark unclaimed tracks stale. Leave ambiguous matches
        unassigned.
        """
        candidates = [[key for key, (_, previous) in self.tracks.items()
                       if previous["shape"] == item["shape"]
                       and previous.get("rgb") == item.get("rgb")
                       and math.hypot(previous["x_mm"] - item["x_mm"],
                                      previous["y_mm"] - item["y_mm"]) < 35] for item in items]
        claimed = set()
        for item, matches in zip(items, candidates):
            # Withhold an identity when two assignments compete instead of guessing which object
            # moved.
            if len(matches) > 1 or any(sum(key in row for row in candidates) > 1 for key in matches):
                continue
            key = matches[0] if matches else f"{item['shape'].lower()}_{self.next_id:02}"
            if not matches:
                self.next_id += 1
            self.tracks[key] = (captured, dict(item, object_id=key))
            claimed.add(key)
        for key in self.tracks.keys() - claimed:
            previous_time, item = self.tracks[key]
            self.tracks[key] = previous_time, dict(item, valid=False, stale=True)

    def observations(self):
        """Return copies of tracked observations with freshness and validity evaluated at the current time."""
        now = time.monotonic()
        return {key: dict(item, valid=item["valid"] and now - captured <= self.timeout,
                          stale=item.get("stale", False) or now - captured > self.timeout)
                for key, (captured, item) in self.tracks.items()}

class VirtualTracking(TrackStore):
    width, height = 640, 480

    def __init__(self, scene, settings):
        """Configure the simulated overhead camera, marker geometry and background image processor.

        The scene owns rendering. A single worker processes one frame at a time.
        """
        self.scene = scene
        self.localizer = Localizer(scene.tags_mm, scene.tag_size_mm, settings.reprojection_error,
                                   black_squares=True)
        self.height_mm = max(settings.camera_height, scene.side_mm * 1.16)
        self.tilt_deg = 0
        self.fov = max(35, min(56, round(math.degrees(2 * math.atan(scene.side_mm * .54 / self.height_mm)))))
        self.interval = 1 / settings.tracking_rate
        super().__init__(settings.stale_seconds)
        self.next_capture = 0
        self.sequence = 0
        self.status = "Waiting for camera"
        self.image = None
        self.details = {}
        self.stage_images = ()
        self.stage_observations = {}
        self.pending = None
        self.discard_pending = False
        self.paused = False
        self.tag_bodies = []
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arm-vision")
        self._render_tags(scene.tag_size_mm)

    def _render_tags(self, tag_size):
        """Create visual-only black square marker bodies at the scene's millimeter marker coordinates."""
        import pybullet as pb

        half = tag_size / 2000
        visual = self.scene.pb.createVisualShape(pb.GEOM_BOX, halfExtents=(half, half, .000025),
                                                 rgbaColor=(0, 0, 0, 1))
        for x, y in self.scene.tags_mm:
            body = self.scene.pb.createMultiBody(baseVisualShapeIndex=visual,
                                                 basePosition=(x / 1000, y / 1000, .000025))
            self.tag_bodies.append(body)

    def capture(self, types, now):
        """Render one RGB frame and enqueue measurement using the derived camera intrinsics.

        Stamp each frame with a sequence, monotonic capture time and UTC timestamp.
        """
        tilt = math.radians(self.tilt_deg)
        eye = (0, -self.height_mm * math.sin(tilt) / 1000, self.height_mm * math.cos(tilt) / 1000)
        view = self.scene.pb.computeViewMatrix(eye, (0, 0, 0), (0, 1, 0))
        projection = self.scene.pb.computeProjectionMatrixFOV(self.fov, self.width / self.height, .02, 8)
        focal = self.height * projection[5] / 2
        intrinsics = np.array([[focal, 0, self.width / 2], [0, focal, self.height / 2], [0, 0, 1.]])
        frame = self.scene.frame(self.width, self.height, view, projection)
        rgb = np.asarray(frame[2], dtype=np.uint8).reshape(self.height, self.width, 4)[:, :, :3].copy()
        self.sequence += 1
        self.next_capture = now + self.interval
        self.capture_time = now
        stamp = datetime.now(timezone.utc).isoformat()
        # Render on the scene owner and pass only pixel data to the worker.
        self.pending = self.executor.submit(self.localizer.measure, rgb, intrinsics, np.zeros(5),
                                            types, self.sequence, stamp)

    def update(self, types, *, single=False):
        """Publish any finished frame, age tracks and schedule the next eligible capture.

        An explicit single capture can run while continuous capture is paused.
        """
        now = time.monotonic()
        if self.pending is not None and self.pending.done():
            try:
                result = self.pending.result()
                if not self.discard_pending:
                    self.image, items, self.details, self.status = result
                    self.stage_images = self.details.pop("views", ())
                    self._associate(items, self.capture_time)
                    self.stage_observations = self.observations()
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                self.status = f"Camera processing failed ({exc})"
            self.pending = None
            self.discard_pending = False
        self.tracks = {key: value for key, value in self.tracks.items() if now - value[0] <= self.timeout}
        if self.pending is None and (single or not self.paused and now >= self.next_capture):
            self.capture(types, now)

    def invalidate(self):
        # A frame captured before invalidation must never repopulate the cleared track state.
        """Clear the current visual and tracking state and discard any pending frame from the previous state."""
        self.discard_pending = self.pending is not None
        self.tracks.clear()
        self.details = {}
        self.stage_images = ()
        self.stage_observations = {}
        self.image = None
        self.status = "Waiting for calibration"

    def close(self):
        """Stop image processing and remove the visual marker bodies from the scene."""
        self.executor.shutdown(wait=True, cancel_futures=True)
        for body in self.tag_bodies:
            self.scene.pb.removeBody(body)
        self.tag_bodies.clear()
