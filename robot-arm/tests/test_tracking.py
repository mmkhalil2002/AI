import math
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from robotic_arm.catalog import Catalog
from robotic_arm.object_profiles import SHAPES as PROFILE_SHAPES, load_object_profiles
from robotic_arm.profiles import geometry_digest, load_profile, workspace
from robotic_arm.protocol import load_config
from robotic_arm.settings import load_settings
from robotic_arm.tracking import TrackStore, height_point, plane_point
from robotic_arm.usb_tracking import USBTracking
from robotic_arm_simulator import SHAPES, Simulator


class GeometryTests(unittest.TestCase):
    def test_documented_planar_fixture(self):
        homography = np.array([[.5, 0, -200], [0, -.5, 400], [0, 0, 1]])
        q, point = plane_point(homography, (600, 300))
        np.testing.assert_array_equal(q, [100, 250, 1])
        np.testing.assert_array_equal(point, [100, 250])
        self.assertAlmostEqual(math.hypot(*point), 269.258, places=3)
        self.assertAlmostEqual(math.degrees(math.atan2(*point)), 21.801, places=3)
        intrinsic = np.diag([400., 400., 1.])
        result = height_point(intrinsic, np.diag([1., -1., -1.]),
                              np.array([0., 0., 440.]), (100, -250), 40)
        np.testing.assert_allclose(result, [100, 250, 40])

    def test_profiles_and_terrain(self):
        settings = load_settings()
        profile = load_profile(settings.models_dir, "amazon_B01LVVEP8K")
        self.assertEqual(workspace(profile), (600, ((-265, -265), (265, -265), (265, 265), (-265, 265))))
        self.assertEqual(workspace(profile, simulator=True),
                         (400, ((-150, -150), (150, -150), (150, 150), (-150, 150))))
        alternate = load_profile(settings.models_dir, "assembly_demo")
        self.assertGreater(workspace(alternate)[0], 600)
        self.assertNotEqual(geometry_digest(profile), geometry_digest(alternate))
        config = load_config()
        self.assertNotEqual(settings.digest(config), replace(settings, model_id="assembly_demo").digest(config))
        with self.assertRaises(ValueError):
            load_profile(settings.models_dir, "../assembly_demo")

    def test_catalog_revision_and_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "objects.sqlite3"
            catalog = Catalog(path, SHAPES)
            catalog.resize("Cube", (40, 40, 40), 1)
            self.assertEqual(Catalog(path, SHAPES).entries()["Cube"][1], (40, 40, 40))
            with self.assertRaisesRegex(ValueError, "changed"):
                catalog.resize("Cube", (35, 35, 35), 1)
            with self.assertRaisesRegex(ValueError, "equal"):
                catalog.resize("Cube", (30, 35, 30), 2)
            catalog.create("Second cube", "Cube", (30, 30, 30), (.2, .3, 1), 65)
            catalog.save_instance(42, "Second cube", (.1, .1, .015), (0, 0, 0))
            self.assertEqual(Catalog(path, SHAPES).instances()[42][0], "Second cube")
            with self.assertRaisesRegex(ValueError, "Remove instances"):
                catalog.delete("Second cube")
            catalog.remove_instance(42)
            catalog.delete("Second cube")

    def test_same_color_tracks_and_ambiguity(self):
        store = TrackStore(1)
        now = time.monotonic()

        def item(x):
            return {"shape": "Cube", "x_mm": x, "y_mm": 0, "valid": True}

        store._associate([item(0), item(50)], now)
        initial = store.observations()
        self.assertEqual(len(initial), 2)
        store._associate([item(48), item(2)], now + .01)
        self.assertEqual({key: value["x_mm"] for key, value in store.observations().items()},
                         {key: 2 if value["x_mm"] == 0 else 48 for key, value in initial.items()})
        store._associate([item(25)], now + .02)
        self.assertTrue(all(value["stale"] for value in store.observations().values()))

    def test_usb_calibration_mismatch_and_mock_disconnect(self):
        settings = load_settings()
        profile = load_profile(settings.models_dir, settings.model_id)
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "camera.json"
            settings = replace(settings, camera_file=file)
            calibration = {"schema_version": 1, "verified": True, "frame": "robot_base_table",
                           "resolution": [settings.camera_width, settings.camera_resolution_height],
                           "tag_size_mm": 50, "geometry_digest": "wrong",
                           "intrinsics": [[600, 0, 640], [0, 600, 360], [0, 0, 1]],
                           "distortion": [0] * 5, "centers_mm": workspace(profile)[1],
                           "table_bounds_mm": [[-300, -300], [300, 300]]}
            file.write_text(json.dumps(calibration), encoding="utf-8")
            source = Mock()
            source.isOpened.return_value = False
            with patch("robotic_arm.usb_tracking.cv2.VideoCapture", return_value=source) as capture:
                with self.assertRaisesRegex(ValueError, "active geometry"):
                    USBTracking(settings)
                capture.assert_not_called()
                calibration["geometry_digest"] = geometry_digest(profile)
                file.write_text(json.dumps(calibration), encoding="utf-8")
                tracker = USBTracking(settings)
                try:
                    for _ in range(100):
                        if tracker.snapshot()["sequence"]:
                            break
                        time.sleep(.01)
                    self.assertIn("disconnected", tracker.snapshot()["status"])
                    self.assertEqual(tracker.snapshot()["objects"], [])
                    source.release.assert_called_once()
                finally:
                    tracker.close()


class RenderedCameraTests(unittest.TestCase):
    def test_catalog_camera_keeps_same_color_cubes_as_separate_observations(self):
        settings = load_settings()
        scene = Simulator(load_config(), settings)
        self.addCleanup(scene.close)
        self.assertEqual(scene.side_mm, 400)
        corner = scene.arm.add_object("cube_blue", (-191, -191))
        scene.arm.delete_object(corner)
        for position in ((-110, 47), (-60, 47)):
            scene.arm.add_object("cube_blue", position)
        scene.arm.add_object("cuboid_blue", (95, 47))
        scene.arm.add_object("cylinder_red", (-145, -70))
        profiles = load_object_profiles(settings.objects_db_dir)
        types = [(PROFILE_SHAPES[p["shape"]], p["simulation_size_mm"],
                  tuple(bytes.fromhex(p["rgb"][1:])), p["id"]) for p in profiles.values()]
        tracks = scene.tracking
        for tilt in (0, 12):
            tracks.tilt_deg = tilt
            now = time.monotonic()
            tracks.capture(types, now)
            _, detections, _, status = tracks.pending.result(timeout=5)
            cubes = [item for item in detections if item["profile_id"] == "cube_blue"]
            self.assertGreaterEqual(len(cubes), 2 if tilt == 0 else 1, (tilt, status, detections))
            self.assertEqual(sum(item["profile_id"] == "cuboid_blue" for item in detections), 1)
            self.assertEqual(len(detections), 4)
            cylinders = [item for item in detections if item["profile_id"] == "cylinder_red"]
            self.assertEqual(len(cylinders), 1, (tilt, status, detections))
            cylinder = cylinders[0]
            self.assertTrue(cylinder["valid"])
            self.assertAlmostEqual(cylinder["x_mm"], -145, delta=3)
            self.assertAlmostEqual(cylinder["y_mm"], -70, delta=3)
            self.assertEqual(cylinder["z_mm"], 18)
            self.assertTrue(all(not item["valid"] for item in detections if item["profile_id"] is None))
            tracks._associate(detections, now)
            observed = [object_id for object_id, item in tracks.observations().items()
                        if item["profile_id"] == "cube_blue" and item["valid"]]
            self.assertEqual(len(observed), len(cubes))

    def test_assembly_demo_shoulder_points_to_left_edge_at_half_turn(self):
        config = load_config()
        scene = Simulator(config)
        self.addCleanup(scene.close)
        pose = dict(scene.arm.settings.initial_targets(config), M2=65, M3=0, M4=0, M5=0)
        for angle in (-180, 180):
            with self.subTest(angle=angle):
                scene.pose(dict(pose, M1=angle), initialize=True)
                anchors = scene.joint_anchors()
                base, wrist = anchors["M1"], anchors["M5"]
                self.assertLess(wrist[0], base[0] - .05)
                self.assertAlmostEqual(wrist[1], base[1], places=5)

    def test_rendered_tracking_overhead_and_tilted(self):
        scene = Simulator(load_config(), load_settings())
        self.addCleanup(scene.close)
        tracks = scene.tracking
        self.assertIsNotNone(tracks, scene.tracking_error)
        positions = {}
        for name in SHAPES:
            key = scene.add(name)
            positions[name] = np.array(scene.pb.getBasePositionAndOrientation(scene.objects[key]["body"])[0]) * 1000
        types = [(name, tuple(x * 1000 for x in size), tuple(round(c * 255) for c in color))
                 for name, (size, color) in SHAPES.items()]
        for tilt in (0, 12):
            with self.subTest(tilt=tilt):
                tracks.tilt_deg = tilt
                tracks.capture(types, time.monotonic())
                _, detections, details, status = tracks.pending.result(timeout=5)
                self.assertLessEqual(details.get("reprojection_error_px", math.inf), 2, status)
                by_shape = {item["shape"]: item for item in detections}
                self.assertEqual(set(by_shape), set(positions))
                for name in ("Cube", "Block"):
                    item = by_shape[name]
                    err = math.dist((item["x_mm"], item["y_mm"]), positions[name][:2])
                    print(f"{tilt} deg {name} XY error {err:.3f} mm; tag max {details['reprojection_error_px']:.3f} px")
                    self.assertLessEqual(err, 5)
                self.assertIsNone(by_shape["Ball"]["z_mm"])
        tracks._associate(detections, time.monotonic() - tracks.timeout * 2)
        self.assertFalse(any(item["valid"] for item in tracks.observations().values()))
        blank = np.zeros((480, 640, 3), np.uint8)
        result = tracks.localizer.measure(blank, np.eye(3), np.zeros(5), types, 3, "")
        self.assertEqual(result[1], [])
        self.assertIn("black squares", result[3])

    def test_bent_arm_faces_left_at_half_turn(self):
        config = load_config()
        settings = load_settings()
        scene = Simulator(config, settings)
        self.addCleanup(scene.close)
        pose = dict(settings.initial_targets(config), M2=0, M3=-65, M4=0, M5=0)
        view, projection = scene.camera_matrices(640, 480, (0, 0, .15), 1, 0, -90)
        transform = np.reshape(projection, (4, 4), order="F") @ np.reshape(view, (4, 4), order="F")
        left_edge = transform @ np.array([-.3, -.3, 0, 1])
        far_corner = transform @ np.array([-.3, .3, 0, 1])
        self.assertAlmostEqual(left_edge[0], far_corner[0])
        for angle, direction in ((0, 1), (-180, -1), (180, -1)):
            with self.subTest(angle=angle):
                goal = dict(pose, M1=angle)
                for _ in range(360):
                    scene.step(goal, 100, 1 / 60)
                self.assertAlmostEqual(scene.measured_simulation()["M1"], angle, places=2)
                anchors = scene.joint_anchors()
                base = transform @ np.array([*anchors["M1"], 1])
                wrist = transform @ np.array([*anchors["M5"], 1])
                base = base / base[3]
                wrist = wrist / wrist[3]
                self.assertGreater(direction * (wrist[0] - base[0]), .05)
                self.assertAlmostEqual(wrist[1], base[1], places=5)

    def test_grasp_preview_does_not_move(self):
        scene = Simulator(load_config(), load_settings())
        self.addCleanup(scene.close)
        tracker = scene.tracking
        tracker._associate([dict(shape="Block", x_mm=50, y_mm=100, z_mm=12.5,
                                 distance_mm=111.8, dimensions_mm={"width": 40, "length": 20, "height": 25},
                                 valid=True)], time.monotonic())
        object_id = next(iter(scene.arm.get_objects()))
        before = scene.arm.get_joint_angles()
        plan = scene.arm.plan_grasp(object_id, relative_angle_deg=45)
        self.assertAlmostEqual(plan["span_mm"], 60 / math.sqrt(2))
        self.assertAlmostEqual(plan["approach_height_mm"], 32.5)
        self.assertFalse(plan["execution_ready"])
        self.assertEqual(scene.arm.get_joint_angles(), before)

    def test_select_model_preserves_instance_size_and_pose(self):
        scene = Simulator(load_config(), load_settings())
        self.addCleanup(scene.close)
        key = scene.add("Cube")
        arm = scene.arm
        original = scene.objects[key]
        scene.pb.resetBasePositionAndOrientation(original["body"], (.18, .18, .0155), (0, 0, 0, 1))
        position = scene.pb.getBasePositionAndOrientation(original["body"])[0]
        arm.select_robot_model("assembly_demo")
        self.assertGreater(scene.side_mm, 600)
        self.assertIs(scene.arm, arm)
        self.assertEqual(scene.objects[key]["size"], original["size"])
        self.assertEqual(scene.pb.getBasePositionAndOrientation(scene.objects[key]["body"])[0], position)
