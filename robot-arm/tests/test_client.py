import math
import os
import random
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch
from xml.etree import ElementTree

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from robotic_arm.protocol import MOTORS, ROOT, home, load_config
from robotic_arm.settings import load_settings
from robotic_arm.trajectory import load_recording, save_recording


class RecordingTests(unittest.TestCase):
    def test_save_load_and_invalid_trajectory(self):
        config = load_config()
        frames = [dict(time=0, motors=home(config), speed=30)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "simulation.json"
            save_recording(path, config, frames)
            self.assertEqual(load_recording(path, config), frames)
            frames[0]["motors"]["M6"] = 101
            save_recording(path, config, frames)
            with self.assertRaises(ValueError):
                load_recording(path, config)

    def test_urdf_actuators_and_meshes(self):
        path = ROOT / "models/robotic_arm.urdf"
        root = ElementTree.parse(path).getroot()
        self.assertEqual([joint.attrib["name"] for joint in root.findall("joint")], [*MOTORS, "M6_mirror"])
        children = [joint.find("child").attrib["link"] for joint in root.findall("joint")]
        self.assertEqual(set(children), {link.attrib["name"] for link in root.findall("link")} - {"base"})
        for mesh in root.findall(".//mesh"):
            self.assertTrue((path.parent / mesh.attrib["filename"]).is_file())


class SimulatorTests(unittest.TestCase):
    def test_translucent_terrain_tints_only_the_floor_inside_its_bounds(self):
        import numpy as np
        from robotic_arm_client import Viewport
        from robotic_arm_simulator import Simulator

        scene = Simulator(load_config(), replace(load_settings(), tracking_enabled=False))
        self.addCleanup(scene.close)
        view, projection = scene.camera_matrices(160, 160, (0, 0, 0), 1.1 * scene.side_mm / 600, 0, -89)
        _, _, rgba, depth, ids = scene.frame(160, 160, view, projection, segmentation=True)
        original = np.asarray(rgba).reshape(160, 160, 4)
        tinted = original.copy()
        Viewport.tint_terrain(tinted, np.asarray(depth).reshape(160, 160), view, projection,
                              scene.side_mm / 2000, scene.terrain_top, scene.terrain_thickness)
        ids = np.asarray(ids).reshape(160, 160) & ((1 << 24) - 1)
        floor = ids == scene.floor
        backdrop = ids == scene.backdrop
        self.assertTrue(np.any((tinted[:, :, 0] > original[:, :, 0]) & floor))
        self.assertTrue(np.any((tinted[:, :, 1] < original[:, :, 1]) & floor))
        self.assertTrue(np.any(backdrop))
        np.testing.assert_array_equal(tinted[backdrop], original[backdrop])
        np.testing.assert_array_equal(tinted[80, 80], original[80, 80])
        terrain_low, terrain_high = scene.pb.getAABB(scene.floor)
        _, floor_high = scene.pb.getAABB(scene.backdrop)
        self.assertAlmostEqual(terrain_high[2] - floor_high[2], .030)
        self.assertAlmostEqual(terrain_low[2], floor_high[2])
        self.assertAlmostEqual(floor_high[0] - terrain_high[0], .055)

    def test_bilateral_contact_grasp_and_release(self):
        from robotic_arm_simulator import Simulator

        config = load_config()
        scene = Simulator(config)
        self.addCleanup(lambda: scene.pb.disconnect())
        pose = dict(home(config), M6=38)
        scene.arm._seed(pose)
        scene.pose(pose, initialize=True)
        _, _, _, _, palm, orientation = scene.pb.getLinkState(scene.robot, scene.joints["M5"],
                                                             computeForwardKinematics=True)[:6]
        center, _ = scene.pb.multiplyTransforms(palm, orientation, (0, 0, .086), (0, 0, 0, 1))
        rotation = [math.degrees(angle) for angle in scene.pb.getEulerFromQuaternion(orientation)]
        item = scene.put("Cube", (.045, .045, .045), .05, .8, (0, .2, 1), center, rotation)
        scene.pb.performCollisionDetection()
        scene.update_grasp(38)
        self.assertIsNotNone(scene.grasp)
        self.assertEqual(scene.grasp[0], item)
        for _ in range(30):
            scene.step(dict(pose, M1=15), 40, .02)
        carried = scene.pb.getBasePositionAndOrientation(scene.objects[item]["body"])[0]
        self.assertGreater(math.dist(center, carried), .02)
        self.assertGreater(carried[2], .15)
        scene.update_grasp(100)
        self.assertIsNone(scene.grasp)

    def test_rot3u_closes_on_cube_lifts_and_releases(self):
        import pybullet as pb
        from robotic_arm_simulator import Simulator

        config, settings = load_config(), load_settings()
        scene = Simulator(config, settings)
        self.addCleanup(scene.close)
        for wrist_pitch in (-45, 0, 45):
            scene.pose(dict(settings.initial_targets(config), M4=wrist_pitch, M5=0, M6=100), initialize=True)
            jaw_centers = [scene.pb.getLinkState(scene.robot, scene.joints[name],
                                                computeForwardKinematics=True)[4]
                           for name in ("M6", "M6_mirror")]
            self.assertAlmostEqual(jaw_centers[0][2], jaw_centers[1][2], places=6)
        for name in ("M6", "M6_mirror"):
            jaw = scene.joints[name]
            collider, = scene.pb.getCollisionShapeData(scene.robot, jaw)
            finger = next(shape for shape in scene.pb.getVisualShapeData(scene.robot)
                          if shape[1] == jaw and shape[2] == pb.GEOM_BOX
                          and math.dist(shape[3], collider[3]) < 1e-6)
            self.assertAlmostEqual(finger[5][2], collider[5][2] + scene.pb.getDynamicsInfo(scene.robot, jaw)[3][2])
        instance = scene.arm.add_object("cube_blue", (-166.745, 0))
        body = scene.objects[instance]["body"]
        pose = dict(settings.initial_targets(config), M1=0, M2=81.5, M3=70, M4=28.5, M5=-90, M6=100)
        scene.arm._seed(pose)
        scene.pose(pose, initialize=True)
        self.assertIsNone(scene.grasp)
        for _ in range(120):
            scene.step(dict(pose, M6=0), 100, 1 / 60)
        self.assertIsNotNone(scene.grasp)
        self.assertEqual(scene.grasp[0], instance)
        lift = dict(pose, M2=76.5, M4=33.5, M6=0)
        for _ in range(60):
            scene.step(lift, 100, 1 / 60)
        _, _, height = scene.pb.getBasePositionAndOrientation(body)[0]
        self.assertGreater(height, .020)
        for _ in range(120):
            scene.step(dict(lift, M6=100), 100, 1 / 60)
        self.assertIsNone(scene.grasp)
        self.assertAlmostEqual(scene.pb.getBasePositionAndOrientation(body)[0][2], .009, places=3)

    def test_library_grips_catalog_object_by_position(self):
        from robotic_arm import MotionError
        from robotic_arm_simulator import Simulator

        scene = Simulator(load_config(), load_settings())
        self.addCleanup(scene.close)
        arm = scene.arm
        far = arm.add_object("cube_blue", (-191, -191))
        before = scene.measured_simulation()
        with self.assertRaisesRegex(MotionError, "reach"):
            arm.grip_object("cube_blue", -191, -191)
        self.assertEqual(scene.measured_simulation(), before)
        arm.delete_object(far)
        instance = arm.add_object("cube_blue", (-185, 0))
        body = scene.objects[instance]["body"]
        position, _ = scene.pb.getBasePositionAndOrientation(body)
        sideways = scene.pb.getQuaternionFromEuler((math.pi / 2, 0, 0))
        scene.pb.resetBasePositionAndOrientation(body, position, sideways)
        arm.select_object(instance)
        self.assertTrue(scene.selected_object_in_grasp_range())
        with self.assertRaisesRegex(MotionError, "one matching object"):
            arm.grip_object("cube_red", -185, 0)
        result = arm.grip_object("cube_blue", -185, 0)
        self.assertEqual(result["instance_id"], instance)
        self.assertEqual(result["grasp_width_mm"], 18)
        self.assertTrue(result["held"])
        self.assertEqual(scene.grasp[0], instance)
        self.assertGreater(arm.get_objects()[instance]["z_mm"], 25)

    def test_angled_pickup_at_screenshot_distance(self):
        from robotic_arm_simulator import Simulator

        config, settings = load_config(), load_settings()
        scene = Simulator(config, settings)
        self.addCleanup(scene.close)
        angle = math.radians(64.6)
        x, y = -200 * math.cos(angle), -200 * math.sin(angle)
        instance = scene.arm.add_object("cube_blue", (x, y))
        pose = dict(settings.initial_targets(config), M1=64.6, M2=82.8, M3=70, M4=18.4, M5=-89.8, M6=100)
        scene.arm._seed(pose)
        scene.pose(pose, initialize=True)
        result = scene.arm.grip_object("cube_blue", x, y)
        self.assertEqual(result["instance_id"], instance)
        self.assertAlmostEqual(result["lift_mm"], 60, delta=4)

    def test_extended_elbow_picks_up_nearby_cube(self):
        from robotic_arm_simulator import Simulator

        scene = Simulator(load_config(), load_settings())
        self.addCleanup(scene.close)
        x, y = 5.6, -118.9
        instance = scene.arm.add_object("cube_red", (x, y))
        result = scene.arm.grip_object("cube_red", x, y)
        self.assertEqual(result["instance_id"], instance)
        self.assertAlmostEqual(result["lift_mm"], 60, delta=4)

    def test_pickup_descends_from_current_side_without_turning_the_base(self):
        from robotic_arm_simulator import Simulator

        config, settings = load_config(), load_settings()
        scene = Simulator(config, settings)
        self.addCleanup(scene.close)
        instance = scene.arm.add_object("cube_blue", (-175, 0))
        # Begin just above the cube, with the base facing opposite the usual approach.
        start = dict(scene.grasp_waypoint((-.175, 0), .025, 180, 0, -1, -1, 180), M6=100)
        scene.arm._seed(start)
        scene.pose(start, initialize=True)
        motion = scene.iter_grip_profile(scene.arm.get_object_profile("cube_blue"), -175, 0)
        try:
            first = next(motion)
            self.assertLess(first["M2"], start["M2"])
            self.assertAlmostEqual(first["M1"], 180)
            self.assertAlmostEqual(first["M5"], 0)
            for pose in motion:
                self.assertAlmostEqual(pose["M1"], 180)
                self.assertAlmostEqual(pose["M5"], 0)
        finally:
            motion.close()
        self.assertEqual(scene.grasp[0], instance)
        self.assertGreater(scene.arm.get_objects()[instance]["z_mm"], 25)

    def test_grab_button_lifts_only_the_highlighted_object(self):
        from PySide6.QtWidgets import QApplication
        from robotic_arm_client import Window

        app = QApplication.instance() or QApplication([])
        window = Window(load_config(), load_settings())
        self.addCleanup(window.close)
        window.timer.stop()
        self.assertFalse(window.grab_button.isEnabled())
        self.assertFalse(window.ungrab_button.isEnabled())
        for name, control in (("Grab", window.grab_button), ("Ungrab", window.ungrab_button)):
            self.assertEqual(control.accessibleName(), name)
            self.assertFalse(control.text())
            self.assertFalse(control.icon().isNull())
            self.assertIn(name, control.toolTip())
        arm = window.sim.arm
        window.sim.resize_terrain(500)
        target = arm.add_object("cube_blue", (-230, 0))
        other = arm.add_object("cube_blue", (150, 0))
        arm.select_object(target)
        window.selection_released()
        self.assertEqual(window.viewport.selected_coordinate_color(window.sim, 0), "#8ad7ff")
        self.assertTrue(window.grab_button.isEnabled())
        window.grab_button.click()
        self.assertFalse(window.grab_button.isEnabled())
        before = window.sim.measured_simulation()
        window.advance_grab(1)
        self.assertIsNone(window.grab_motion)
        self.assertEqual(window.sim.measured_simulation(), before)
        self.assertIn("out of reach at 230 mm", window.message.text())
        self.assertIn("mm from the base", window.message.text())
        self.assertTrue(window.message.text().startswith("Error: "))
        self.assertIn("#b91c1c", window.message.styleSheet())
        arm.move_object(target, -185, 0)
        window.selection_released()
        self.assertEqual(window.viewport.selected_coordinate_color(window.sim, 0), "#55ff91")
        self.assertEqual(window.viewport.selected_coordinate_color(window.sim, .4), "#34a85e")
        speed_menu = window.automatic_speed_menu
        self.assertEqual([speed_menu.itemText(i) for i in range(speed_menu.count())],
                         ["20%", "40%", "50%", "60%", "80%", "100%"])
        self.assertEqual(speed_menu.currentData(), 60)
        speed_menu.setCurrentIndex(speed_menu.findData(50))
        manual_speed = window.motion_speed
        window.grab_button.click()
        for _ in range(300):
            if window.grab_motion is None:
                break
            window.advance_grab(6)
        self.assertIsNone(window.grab_motion)
        self.assertIn("Object lifted", window.message.text())
        self.assertEqual(window.motion_speed, manual_speed)
        self.assertTrue(window.message.text().startswith("Successful: "))
        self.assertIn("#08752c", window.message.styleSheet())
        self.assertEqual(window.sim.grasp[0], target)
        self.assertGreater(arm.get_objects()[target]["z_mm"], 25)
        self.assertAlmostEqual(arm.get_objects()[other]["z_mm"], 9, delta=.2)
        self.assertTrue(window.ungrab_button.isEnabled())
        window.ungrab_button.click()
        self.assertEqual(window.goal["M6"], 100)
        for _ in range(100):
            window.sim.step(window.goal, 100, 1 / 60)
        window.tick()
        self.assertIsNone(window.sim.grasp)
        self.assertFalse(window.ungrab_button.isEnabled())
        self.assertEqual(window.message.text(), "Successful: Object released.")
        self.assertAlmostEqual(arm.get_objects()[target]["z_mm"], 9, delta=.2)

    def test_pickup_game_clears_the_terrain_and_celebrates_completion(self):
        from PySide6.QtWidgets import QApplication
        from robotic_arm_client import Window

        app = QApplication.instance() or QApplication([])
        settings = replace(load_settings(), celebrations_enabled=False, auto_sync=False)
        window = Window(load_config(), settings)
        self.addCleanup(window.close)
        window.timer.stop()
        window.player_name = "Alex"
        window.celebrate_grab = Mock()
        views = set()
        for axis in "ZYX":
            window.viewport.action("Top")
            window.viewport.rotate_axis(axis)
            views.add(tuple(window.viewport.camera_matrices(window.sim, 640, 480)[0]))
        self.assertEqual(len(views), 3)
        x_rotation = window.axis_rotation_buttons["X"]
        with patch.object(window.viewport, "rotate_axis") as rotate:
            x_rotation.click()
            self.assertTrue(x_rotation.isChecked())
            window.tick()
            window.tick()
            self.assertEqual([call.args[0] for call in rotate.call_args_list], ["X", "X"])
            x_rotation.click()
            self.assertFalse(x_rotation.isChecked())
            window.tick()
            self.assertEqual(rotate.call_count, 2)
        self.assertTrue(window.game_button.isEnabled())
        with patch("robotic_arm_client.game_setup", return_value=None):
            window.game_button.click()
        self.assertFalse(window.game_objects)
        rng = random.Random(8)
        with (patch("robotic_arm_client.game_setup", return_value=("Alex", 2)) as setup,
              patch("robotic_arm_client.QtCore.QSettings"),
              patch("robotic_arm_client.random.shuffle", side_effect=rng.shuffle),
              patch("robotic_arm_client.random.choice", side_effect=rng.choice)):
            window.game_button.click()
        setup.assert_called_once()
        self.assertEqual(setup.call_args.args[2], 5)
        self.assertEqual(window.sim.side_mm, 400)
        self.assertEqual(len(window.game_objects), 2)
        self.assertFalse(window.terrain_menu.isEnabled())
        window.grab_button.click()
        self.assertIn("Tap an object or move the gripper closer", window.message.text())
        for index, instance in enumerate(tuple(window.sim.objects)):
            if index == 0:
                scene = window.sim
                item = scene.objects[instance]
                position, orientation = scene.pb.getBasePositionAndOrientation(item["body"])
                descent, _, _, _ = scene.plan_catalog_grasp(
                    tuple(value * 1000 for value in item["size"]), position, orientation, shape=item["name"])
                radius = math.hypot(*position[:2])
                nearby = tuple(value * (radius - .024) / radius for value in position[:2])
                _, high = scene.pb.getAABB(item["body"])
                above = scene.grasp_waypoint(nearby, high[2] + .075, descent[0]["M1"], descent[0]["M5"],
                                             1, 1, 180)
                pose = dict(above, M6=100)
                scene.arm._seed(pose)
                scene.pose(pose, initialize=True)
                self.assertIsNone(scene.selected_object)
                self.assertEqual(window.grab_target(), instance)
                window.selection_changed()
                self.assertTrue(window.grab_button.isEnabled())
            else:
                scene = window.sim
                body = scene.objects[instance]["body"]
                scene.pb.resetBasePositionAndOrientation(body, (-.236, -.236, -.018), (0, 0, 0, 1))
                self.assertTrue(scene.object_off_terrain(instance))
                self.assertIsNone(scene.selected_object)
            window.grab_button.click()
            self.assertFalse(scene.object_off_terrain(instance))
            for _ in range(400):
                if window.grab_motion is None:
                    break
                window.advance_grab(6)
            self.assertNotIn(instance, window.sim.objects, window.message.text())
        self.assertFalse(window.game_objects)
        self.assertTrue(window.terrain_menu.isEnabled())
        self.assertEqual(window.celebrate_grab.call_count, 2)
        window.celebrate_grab.assert_called_with(game=True, game_complete=True)

        instance = window.sim.add_profile(next(iter(window.object_profiles.values())))
        window.game_objects.add(instance)
        window.terrain_menu.setEnabled(False)
        window.celebration_voice_timer.start(10_000)
        with patch("robotic_arm_client.game_setup", return_value=None):
            window.game_button.click()
        self.assertFalse(window.game_objects)
        self.assertNotIn(instance, window.sim.objects)
        self.assertFalse(window.celebration_voice_timer.isActive())
        self.assertTrue(window.terrain_menu.isEnabled())
        window.mode(True)
        self.assertFalse(window.game_button.isEnabled())
        window.mode(False)
        self.assertTrue(window.game_button.isEnabled())

    def test_offline_scene_controls(self):
        import json
        import numpy as np
        from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt
        from PySide6.QtGui import QDropEvent, QEventPoint, QImage, QPixmap, QTouchEvent
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QGroupBox, QPushButton
        from robotic_arm_client import Window

        app = QApplication.instance() or QApplication([])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        settings = replace(load_settings(), catalog_path=Path(folder.name) / "objects.sqlite3",
                           object_selection_timeout_ms=45)
        window = Window(load_config(), settings)
        window.timer.stop()
        self.addCleanup(window.close)
        window.show()
        app.processEvents()
        panels = {panel.title(): panel for panel in window.findChildren(QGroupBox)}
        self.assertIn("Robot Status", panels)
        terrain = window.terrain_menu
        self.assertEqual([terrain.itemData(index) for index in range(terrain.count())], [200, 300, 400, 500])
        self.assertEqual(terrain.currentData(), 400)
        angles = window.sim.measured_simulation()
        for side in (200, 300, 400, 500):
            terrain.setCurrentIndex(terrain.findData(side))
            self.assertEqual(window.sim.side_mm, side)
            self.assertEqual(window.sim.measured_simulation(), angles)
            window.update_tracking(single=True)
            _, _, _, status = window.sim.tracking.pending.result(timeout=5)
            self.assertTrue(status.startswith("Calibrated"), status)
        far = window.sim.arm.add_object("cube_blue", (-185, 0))
        terrain.setCurrentIndex(terrain.findData(200))
        self.assertEqual(terrain.currentData(), 500)
        self.assertEqual(window.sim.side_mm, 500)
        self.assertIn("Error: Move objects", window.message.text())
        window.sim.arm.delete_object(far)
        self.assertIn("Motor Controls (6)", panels)
        self.assertNotIn("PCA9685", panels)
        self.assertNotIn("Motor Angles", panels)
        resolution = panels["Viewport"].findChild(QComboBox)
        self.assertEqual([resolution.itemText(i) for i in range(resolution.count())],
                         ["Very Low", "Low", "Medium", "High Medium", "High", "Very High"])
        resolution.setCurrentText("Medium")
        self.assertEqual(window.viewport.frame_width, 480)
        floor_colors = next(menu for menu in panels["Viewport"].findChildren(QComboBox)
                            if menu.accessibleName() == "Floor color")
        self.assertEqual(floor_colors.count(), 7)
        self.assertGreaterEqual(floor_colors.findText("Yellow"), 0)
        floor_colors.setCurrentText("Sand")
        self.assertAlmostEqual(window.sim.pb.getVisualShapeData(window.sim.floor)[0][7][0], .66)
        for control in window.findChildren(QPushButton):
            self.assertTrue(control.toolTip(), control.text())
        window.record()
        self.assertIn("choose where to save", window.record_button.toolTip())
        window.recording = None
        self.assertIsNone(window.worker)
        self.assertFalse(window.sync)
        self.assertFalse(window.sim.objects)
        startup = settings.initial_targets(window.config)
        window.inputs["M5"][1].setValue(30)
        self.assertEqual(window.goal["M5"], 30)
        window.inputs["M4"][1].setValue(30)
        self.assertEqual(window.goal["M4"], 30)
        for name, value in startup.items():
            window.set_motor(name, 20 if value != 20 else 10)
            reset = next(control for control in window.findChildren(QPushButton)
                         if control.accessibleName() == f"Reset {name} to startup value")
            reset.click()
            self.assertEqual(window.goal[name], value)
        for name, (slider, _) in window.inputs.items():
            self.assertEqual(slider.invertedAppearance(), name != "M6")
        base_slider, base_value = window.inputs["M1"]
        base_slider.set_touch_position(0)
        self.assertEqual(base_value.value(), 180, base_slider.geometry())
        self.assertEqual(window.goal["M1"], -180)
        window.set_motor("M1", 0)
        first = list(window.object_tiles)
        self.assertEqual(len(first), 35)
        self.assertEqual(first[:8], ["cube_blue", "cuboid_red", "cone_yellow", "sphere_green",
                                    "cylinder_blue", "triangular_prism_yellow", "parallelepiped_pink",
                                    "cube_red"])
        for index in range(0, len(first), 4):
            row = [window.object_profiles[key]["shape"] for key in first[index:index + 4]]
            self.assertEqual(len(row), len(set(row)))
        library = window.object_library
        layout = library.widget().layout()
        self.assertEqual(library.viewport().height(), 2 * window.object_tiles[first[0]].height()
                         + layout.verticalSpacing())
        self.assertGreater(library.verticalScrollBar().maximum(), 0)
        with (settings.objects_db_dir / "index.json").open(encoding="utf-8") as source:
            self.assertEqual(sum(json.load(source)["kit_quantity_by_shape"].values()), 70)
        catalog_before = {path: path.read_bytes() for path in settings.objects_db_dir.rglob("*")
                          if path.suffix in (".json", ".svg")}
        window.object_tiles["cube_blue"].click()
        window.object_tiles["cube_blue"].click()
        self.assertEqual(len(window.sim.objects), 2)
        first_id, second_id = tuple(window.sim.objects)
        self.assertNotEqual(first_id, second_id)
        self.assertAlmostEqual(window.sim.arm.get_objects()[first_id]["dimensions_mm"]["width"], 18)
        viewport = window.viewport
        viewport.action("Top")
        body = window.sim.objects[first_id]["body"]
        device = QTest.createTouchDevice()

        def send_touch(kind, state, *points):
            event_points = [QEventPoint(index, state, QPointF(point), QPointF(viewport.mapToGlobal(point)))
                            for index, point in enumerate(points)]
            viewport.event(QTouchEvent(kind, device, Qt.KeyboardModifier.NoModifier, event_points))

        shoulder_slider, shoulder_spin = window.inputs["M2"]
        for kind, state, x in (
            (QEvent.Type.TouchBegin, QEventPoint.State.Pressed, 0),
            (QEvent.Type.TouchUpdate, QEventPoint.State.Updated, shoulder_slider.width() - 1),
            (QEvent.Type.TouchEnd, QEventPoint.State.Released, shoulder_slider.width() - 1),
        ):
            point = QPoint(x, shoulder_slider.height() // 2)
            touch_point = QEventPoint(0, state, QPointF(point), QPointF(shoulder_slider.mapToGlobal(point)))
            shoulder_slider.event(QTouchEvent(kind, device, Qt.KeyboardModifier.NoModifier, [touch_point]))
        self.assertEqual(shoulder_spin.value(), -90)
        self.assertEqual(window.goal["M2"], 90)
        window.set_motor("M2", startup["M2"])

        origin = viewport.rect().center()
        for endpoint in (90, -90):
            window.set_motor("M2", 0)
            with (patch.object(viewport, "visible_robot_joint", return_value=window.sim.joints["M2"]),
                  patch.object(viewport, "joint_drag_direction", return_value=None)):
                send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed, origin)
            end = origin + QPoint(-endpoint * 11 // 10, 0)
            send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, end)
            send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, end)
            self.assertEqual(shoulder_spin.value(), endpoint)
            self.assertEqual(window.goal["M2"], -endpoint)
        window.set_motor("M2", startup["M2"])

        elbow_spin = window.inputs["M3"][1]
        for endpoint in (120, -120):
            window.set_motor("M3", 0)
            with (patch.object(viewport, "visible_robot_joint", return_value=window.sim.joints["M3"]),
                  patch.object(viewport, "joint_drag_direction", return_value=None)):
                send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed, origin)
            end = origin + QPoint(-endpoint, 0)
            send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, end)
            send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, end)
            self.assertEqual(elbow_spin.value(), endpoint)
            self.assertEqual(window.goal["M3"], -endpoint)
        elbow_spin.setValue(120)
        with (patch.object(viewport, "visible_robot_joint", return_value=window.sim.joints["M3"]),
              patch.object(viewport, "joint_drag_direction", return_value=None)):
            send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed, origin)
        send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, origin + QPoint(0, -100))
        self.assertLess(elbow_spin.value(), 0)
        end = origin + QPoint(0, -180)
        send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, end)
        send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, end)
        self.assertEqual(elbow_spin.value(), -120)
        elbow_spin.setValue(0)
        viewport.action("Side")
        view, projection = viewport.camera_matrices(window.sim, viewport.width(), viewport.height())
        transform = np.reshape(projection, (4, 4), order="F") @ np.reshape(view, (4, 4), order="F")
        clip = transform @ (*window.sim.joint_anchors()["M3"], 1)
        elbow_point = QPoint(round((1 + clip[0] / clip[3]) * viewport.width() / 2),
                             round((1 - clip[1] / clip[3]) * viewport.height() / 2) + 5)
        send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed, elbow_point)
        self.assertEqual(viewport.dragged_joint, "M3")
        end = elbow_point + QPoint(0, 40)
        send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, end)
        send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, end)
        self.assertAlmostEqual(elbow_spin.value(), 54)
        viewport.action("Front")
        scene = window.sim
        def projected_joint_motion(transform, name, next_name):
            joint = scene.joints[name]
            positions = []
            for sample in (0, .08):
                scene.pb.resetJointState(scene.robot, joint, sample)
                tip = scene.pb.getLinkState(scene.robot, scene.joints[next_name], computeForwardKinematics=True)[4]
                clip = transform @ (*tip, 1)
                positions.append(clip[:2] / clip[3] * (viewport.width() / 2, -viewport.height() / 2))
            scene.pb.resetJointState(scene.robot, joint, 0)
            return positions[0], positions[1] - positions[0]

        for yaw, expected_sign in ((0, 1), (180, -1)):
            viewport.yaw = yaw
            elbow_spin.setValue(0)
            window.update_joint_angle_directions()
            elbow_spin.setValue(15)
            self.assertEqual(window.goal["M3"], expected_sign * 15)
            view, projection = viewport.camera_matrices(scene, viewport.width(), viewport.height())
            transform = np.reshape(projection, (4, 4), order="F") @ np.reshape(view, (4, 4), order="F")
            wrist, delta = projected_joint_motion(transform, "M3", "M4")
            pivot = transform @ (*scene.joint_anchors()["M3"], 1)
            pivot = pivot[:2] / pivot[3] * (viewport.width() / 2, -viewport.height() / 2)
            forearm = wrist - pivot
            screen_turn = forearm[0] * delta[1] - forearm[1] * delta[0]
            self.assertLess(expected_sign * screen_turn, 0)
            elbow, shoulder_delta = projected_joint_motion(transform, "M2", "M3")
            shoulder_pivot = transform @ (*scene.joint_anchors()["M2"], 1)
            shoulder_pivot = shoulder_pivot[:2] / shoulder_pivot[3] * (viewport.width() / 2, -viewport.height() / 2)
            upper_arm = elbow - shoulder_pivot
            shoulder_turn = upper_arm[0] * shoulder_delta[1] - upper_arm[1] * shoulder_delta[0]
            shoulder_spin.setValue(15)
            self.assertLess(window.goal["M2"] * shoulder_turn, 0)
            for name, motion in (("M2", shoulder_delta), ("M3", delta)):
                swipe = np.rint(40 * motion / np.linalg.norm(motion)).astype(int)
                for direction in (-1, 1):
                    window.set_motor(name, 0)
                    with patch.object(viewport, "visible_robot_joint", return_value=scene.joints[name]):
                        send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed, origin)
                    end = origin + QPoint(*(direction * swipe).tolist())
                    send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, end)
                    send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, end)
                    self.assertGreater(direction * window.goal[name], 35, (yaw, name))
        window.set_motor("M2", startup["M2"])
        window.set_motor("M3", startup["M3"])
        viewport.action("Top")

        def projected_edge():
            view, _ = window.sim.camera_matrices(viewport.width(), viewport.height(), viewport.target,
                                                 viewport.distance, viewport.yaw, viewport.pitch)
            return np.array((view[0], -view[1]))

        orbit, pan = (window.camera_modes[name] for name in ("Orbit", "Pan"))
        self.assertFalse(orbit.isChecked())
        self.assertFalse(pan.isChecked())
        origin = QPoint(150, 150)
        send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed,
                   origin + QPoint(-40, 0), origin + QPoint(40, 0))
        send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated,
                   origin + QPoint(-30, 30), origin + QPoint(30, -30))
        self.assertEqual(viewport.yaw, 0)
        send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, origin)
        orbit.click()
        self.assertTrue(orbit.isChecked())
        for direction in (-1, 1):
            origin = QPoint(150, 150)
            before = projected_edge()
            send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed,
                       origin + QPoint(-40, 0), origin + QPoint(40, 0))
            send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated,
                       origin + QPoint(-30, -direction * 30), origin + QPoint(30, direction * 30))
            self.assertAlmostEqual(viewport.yaw, direction * 45)
            self.assertEqual(viewport.pitch, -90)
            after = projected_edge()
            self.assertGreater(direction * (before[0] * after[1] - before[1] * after[0]), 0)
            self.assertEqual(window.goal["M1"], 0)
            send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, origin)
            viewport.action("Top")
        orbit.click()
        self.assertFalse(orbit.isChecked())
        origin = QPoint(150, 150)
        original_distance = viewport.distance
        viewport.distance = .8
        send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed,
                   origin + QPoint(-50, 0), origin + QPoint(50, 0))
        send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated,
                   origin + QPoint(-40, 0), origin + QPoint(40, 0))
        self.assertAlmostEqual(viewport.distance, 1)
        send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated,
                   origin + QPoint(-80, 0), origin + QPoint(80, 0))
        self.assertAlmostEqual(viewport.distance, .5)
        self.assertEqual(viewport.yaw, 0)
        send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, origin)
        viewport.distance = original_distance

        empty = QPoint(12, 12)
        orbit.click()
        send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed, empty)
        send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, empty + QPoint(50, 15))
        send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, empty + QPoint(55, 300))
        self.assertAlmostEqual(viewport.yaw, -11)
        self.assertEqual(viewport.pitch, -90)
        send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, empty)

        send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed, empty)
        send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, empty + QPoint(2, -500))
        self.assertAlmostEqual(viewport.yaw, -11)
        self.assertEqual(viewport.pitch, -5)
        send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, empty)
        pan.click()
        self.assertTrue(pan.isChecked())
        self.assertFalse(orbit.isChecked())
        viewport.draw(window.sim, window.sim.measured_simulation())
        previous = tuple(viewport.target)
        send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed, empty)
        send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, empty + QPoint(25, 15))
        send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, empty)
        self.assertNotEqual(tuple(viewport.target), previous)
        self.assertAlmostEqual(viewport.yaw, -11)
        pan.click()
        self.assertFalse(pan.isChecked())
        previous = tuple(viewport.target)
        send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed, empty)
        send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, empty + QPoint(25, 15))
        send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, empty)
        self.assertEqual(tuple(viewport.target), previous)
        viewport.action("Top")

        view, projection = window.sim.camera_matrices(viewport.width(), viewport.height(),
                                                     viewport.target, viewport.distance,
                                                     viewport.yaw, viewport.pitch)
        transform = np.reshape(projection, (4, 4), order="F") @ np.reshape(view, (4, 4), order="F")
        pixel = transform @ np.array([.036, -.036, .025, 1])
        base_point = QPoint(round((1 + pixel[0] / pixel[3]) * viewport.width() / 2),
                            round((1 - pixel[1] / pixel[3]) * viewport.height() / 2))
        end = base_point + QPoint(-40, 0)
        send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed, base_point)
        self.assertEqual(viewport.dragged_joint, "M1")
        send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, end)
        send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, end)
        base_slider, base_value = window.inputs["M1"]
        self.assertEqual(base_slider.value(), 140)
        self.assertEqual(base_value.value(), 14)
        for _ in range(60):
            window.sim.step(window.goal, 100, 1 / 60)
        self.assertAlmostEqual(window.sim.measured_simulation()["M1"], -14, places=1)
        window.set_motor("M1", 0)
        for _ in range(60):
            window.sim.step(window.goal, 100, 1 / 60)

        for zoom, touch in ((0, False), (2, False), (-1, True)):
            window.sim.arm.select_object(None)
            viewport.zoom(zoom)
            start, _ = window.sim.pb.getBasePositionAndOrientation(body)
            view, projection = window.sim.camera_matrices(viewport.width(), viewport.height(),
                                                         viewport.target, viewport.distance,
                                                         viewport.yaw, viewport.pitch)
            transform = np.reshape(projection, (4, 4), order="F") @ np.reshape(view, (4, 4), order="F")
            pixel = transform @ np.array([*start, 1])
            point = QPoint(round((1 + pixel[0] / pixel[3]) * viewport.width() / 2),
                           round((1 - pixel[1] / pixel[3]) * viewport.height() / 2))
            viewport.draw(window.sim, window.sim.measured_simulation())
            plain = viewport.pixmap().toImage()
            if touch:
                send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed, point)
            else:
                QTest.mousePress(viewport, Qt.MouseButton.LeftButton, pos=point)
            self.assertEqual(window.sim.selected_object, first_id, (zoom, touch, start, point))
            self.assertFalse(window.delete_object_button.isEnabled())
            self.assertEqual(window.sim.pb.getDynamicsInfo(body, -1)[0], 0)
            viewport.draw(window.sim, window.sim.measured_simulation())
            outlined = viewport.pixmap().toImage()
            before = plain.convertToFormat(QImage.Format.Format_RGBX8888)
            after = outlined.convertToFormat(QImage.Format.Format_RGBX8888)
            original_pixels = np.frombuffer(before.bits(), np.uint8).reshape(-1, 4)
            selected_pixels = np.frombuffer(after.bits(), np.uint8).reshape(-1, 4)
            self.assertTrue(np.any((selected_pixels[:, 2] >= 210) & (selected_pixels[:, 0] <= 70)
                                   & np.any(selected_pixels != original_pixels, axis=1)))
            end = point + QPoint(0, 7)
            if touch:
                send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, end)
                send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, end)
            else:
                QTest.mouseMove(viewport, end)
                QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=end)
            self.assertTrue(window.delete_object_button.isEnabled())
            self.assertGreater(window.sim.pb.getDynamicsInfo(body, -1)[0], 0)
            moved = window.sim.pb.getBasePositionAndOrientation(body)[0]
            self.assertLess(moved[1], start[1])
        with self.assertRaises(ValueError):
            window.sim.arm.move_object(first_id, 900, 900)
        np.testing.assert_allclose(window.sim.pb.getBasePositionAndOrientation(body)[0], moved)
        QTest.qWait(80)
        self.assertIsNone(window.sim.selected_object)
        self.assertFalse(window.delete_object_button.isEnabled())
        slow_timeout = replace(window.settings, object_selection_timeout_ms=200)
        window.sim.arm.select_object(first_id)
        window.selection_released()
        window.settings = slow_timeout
        window.sim.arm.select_object(second_id)
        window.selection_released()
        QTest.qWait(80)
        self.assertEqual(window.sim.selected_object, second_id)
        window.settings = settings
        for key in first[1:7]:
            window.object_tiles[key].click()
        self.assertEqual(len(window.sim.objects), 8)
        for _ in range(25):
            window.sim.step(window.goal, 30, .025)
        self.assertTrue(any(window.sim.pb.getContactPoints(bodyA=window.sim.floor, bodyB=item["body"])
                            for item in window.sim.objects.values()))
        window.sim.arm.select_object(second_id)
        window.selection_released()
        window.sim.grasp = (second_id, None)
        try:
            with self.assertRaisesRegex(ValueError, "grasped"):
                window.sim.arm.delete_object(second_id)
            window.update_delete_button()
            self.assertFalse(window.delete_object_button.isEnabled())
        finally:
            window.sim.grasp = None
        window.update_delete_button()
        self.assertTrue(window.delete_object_button.isEnabled())
        window.delete_object_button.click()
        self.assertIn(first_id, window.sim.objects)
        self.assertNotIn(second_id, window.sim.objects)
        self.assertFalse(window.delete_object_button.isEnabled())
        snapshot = dict(window.goal)
        window.reset_demo()
        self.assertFalse(window.sim.objects)
        self.assertEqual(window.goal, snapshot)
        self.assertTrue(all(path.read_bytes() == contents for path, contents in catalog_before.items()))
        viewport.action("Top")
        view, projection = window.sim.camera_matrices(viewport.width(), viewport.height(), viewport.target,
                                                     viewport.distance, viewport.yaw, viewport.pitch)
        transform = np.reshape(projection, (4, 4), order="F") @ np.reshape(view, (4, 4), order="F")
        pixel = transform @ np.array([-.105, .05, 0, 1])
        point = QPointF((1 + pixel[0] / pixel[3]) * viewport.width() / 2,
                        (1 - pixel[1] / pixel[3]) * viewport.height() / 2)
        tile = window.object_tiles["cylinder_blue"]
        mime = QMimeData()
        mime.setData(tile.mime_type, tile.profile_id.encode("ascii"))
        for _ in range(2):
            event = QDropEvent(point, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
                               Qt.KeyboardModifier.NoModifier)
            viewport.dropEvent(event)
            self.assertEqual(len(window.sim.objects), 1)
        item = next(iter(window.sim.arm.get_objects().values()))
        self.assertEqual(item["profile_id"], "cylinder_blue")
        self.assertEqual(item["dimensions_mm"], {"width": 18, "length": 18, "height": 36})
        np.testing.assert_allclose([item["x_mm"], item["y_mm"]], [-105, 50], atol=.01)
        for _ in range(60):
            window.sim.step(window.goal, window.motion_speed, 1 / 60)
        item = next(iter(window.sim.arm.get_objects().values()))
        self.assertAlmostEqual(item["z_mm"], 18, delta=.2)
        window.reset_demo()
        scene = window.sim
        fallen = scene.arm.add_object("cube_blue", (130, 70))
        fallen_body = scene.objects[fallen]["body"]
        scene.pb.resetBasePositionAndOrientation(fallen_body, (scene.side_mm / 2000 + .09, .07, -.15),
                                                 (0, 0, 0, 1))
        scene.step(window.goal, window.motion_speed, 1 / 60)
        caught, _ = scene.pb.getBasePositionAndOrientation(fallen_body)
        self.assertGreater(caught[0], scene.side_mm / 2000)
        self.assertGreater(caught[2], -.03)
        viewport.action("Top")
        view, projection = viewport.camera_matrices(scene, viewport.width(), viewport.height())
        transform = np.reshape(projection, (4, 4), order="F") @ np.reshape(view, (4, 4), order="F")
        points = []
        for position in (caught, (.13, .07, caught[2])):
            clip = transform @ (*position, 1)
            points.append(QPoint(round((1 + clip[0] / clip[3]) * viewport.width() / 2),
                                 round((1 - clip[1] / clip[3]) * viewport.height() / 2)))
        send_touch(QEvent.Type.TouchBegin, QEventPoint.State.Pressed, points[0])
        self.assertEqual(scene.dragged_object, fallen)
        send_touch(QEvent.Type.TouchUpdate, QEventPoint.State.Updated, points[1])
        send_touch(QEvent.Type.TouchEnd, QEventPoint.State.Released, points[1])
        returned, _ = scene.pb.getBasePositionAndOrientation(fallen_body)
        np.testing.assert_allclose(returned, (.13, .07, .010), atol=.005)
        self.assertIsNone(scene.dragged_object)
        window.reset_demo()
        shoulder = window.sim.measured_simulation()["M2"]
        window.inputs["M2"][0].setValue(350)
        self.assertEqual(window.goal["M2"], -35)
        window.sim.step(window.goal, window.motion_speed, .45)
        self.assertLess(window.sim.measured_simulation()["M2"], shoulder - 2)
        shoulder_control = window.inputs["M2"][1]
        self.assertEqual((shoulder_control.minimum(), shoulder_control.maximum()), (-90, 90))
        for endpoint in (90, -90):
            shoulder_control.setValue(endpoint)
            for _ in range(300):
                window.sim.step(window.goal, 100, 1 / 60)
            self.assertAlmostEqual(window.sim.measured_simulation()["M2"], -endpoint, places=1)
        shoulder_control.setValue(-35)
        for _ in range(240):
            window.sim.step(window.goal, 100, 1 / 60)
        elbow = window.inputs["M3"][1]
        self.assertEqual((elbow.minimum(), elbow.maximum()), (-120, 120))
        for endpoint in (120, -120):
            elbow.setValue(endpoint)
            for _ in range(330):
                window.sim.step(window.goal, 100, 1 / 60)
            self.assertAlmostEqual(window.sim.measured_simulation()["M3"], -endpoint, places=1)
        window.inputs["M3"][1].setValue(-70)
        self.assertEqual(window.inputs["M2"][1].maximum(), 90)
        window.inputs["M2"][1].setValue(-81.5)
        window.inputs["M4"][1].setValue(28.5)
        for _ in range(300):
            window.sim.step(window.goal, 100, 1 / 60)
        self.assertAlmostEqual(window.sim.measured_simulation()["M2"], 81.5, places=1)
        scene = window.sim
        _, _, _, _, wrist, rotation = scene.pb.getLinkState(scene.robot, scene.joints["M5"])
        grasp_point, _ = scene.pb.multiplyTransforms(wrist, rotation, (0, 0, .028), (0, 0, 0, 1))
        np.testing.assert_allclose(grasp_point, (-.167, 0, .009), atol=.001)
        window.mode(True)
        self.assertEqual(window.inputs["M2"][1].maximum(), 65)
        self.assertEqual(window.inputs["M2"][1].minimum(), -55)
        self.assertEqual(window.goal["M2"], 65)
        self.assertEqual(window.inputs["M3"][1].maximum(), 15)
        self.assertEqual(window.inputs["M3"][1].minimum(), -110)
        self.assertEqual(window.goal["M3"], 15)
        window.arm()
        self.assertFalse(window.armed)
        window.tick()
        self.assertIsNotNone(window.viewport.pixmap())
        viewport = window.viewport
        angles = window.sim.measured_simulation()
        cached_frame = viewport.pixmap().cacheKey()
        viewport.draw(window.sim, angles)
        self.assertEqual(viewport.pixmap().cacheKey(), cached_frame)
        zoom_in, zoom_out = (
            next(control for control in window.findChildren(QPushButton) if control.accessibleName() == name)
            for name in ("Zoom in", "Zoom out")
        )
        distance = viewport.distance
        QTest.mouseClick(zoom_in, Qt.MouseButton.LeftButton)
        self.assertLess(viewport.distance, distance)
        self.assertNotEqual(viewport.pixmap().cacheKey(), cached_frame)
        QTest.mouseClick(zoom_out, Qt.MouseButton.LeftButton)
        self.assertAlmostEqual(viewport.distance, distance)
        viewport.action("Top")
        viewport.draw(window.sim, angles)

        def yellow_pixel_count(pixmap):
            image = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBX8888)
            pixels = np.frombuffer(image.bits(), np.uint8).reshape(-1, 4)
            return np.count_nonzero(np.all(pixels[:, :3] == (255, 222, 57), axis=1))

        with_labels = yellow_pixel_count(viewport.pixmap())
        labels_button = next(control for control in window.findChildren(QPushButton)
                             if control.accessibleName() == "Joints")
        labels_button.click()
        viewport.draw(window.sim, angles)
        without_labels = yellow_pixel_count(viewport.pixmap())
        self.assertFalse(viewport.show_joints)
        self.assertGreater(without_labels, 0)
        self.assertNotEqual(with_labels, without_labels)
        scene = window.sim
        view, projection = scene.camera_matrices(640, 480, viewport.frame_target,
                                                viewport.frame_distance, 0, -5)
        _, _, _, _, ids = scene.frame(640, 480, view, projection, segmentation=True)
        ids = np.asarray(ids).reshape(480, 640)
        robot_mask = (ids >= 0) & ((ids & ((1 << 24) - 1)) == scene.robot)
        unmasked, masked = QPixmap(640, 480), QPixmap(640, 480)
        for pixmap, mask in ((unmasked, np.zeros_like(robot_mask)), (masked, robot_mask)):
            pixmap.fill(Qt.GlobalColor.black)
            viewport.draw_annotations(pixmap, scene, view, projection, "#8ad7ff", mask)
        self.assertGreater(yellow_pixel_count(masked), 0)
        self.assertLess(yellow_pixel_count(masked), yellow_pixel_count(unmasked))
        labels_button.click()
        camera = window.sim.camera_matrices(32, 32, [.10, -.10, 0], .4, 0, -89)
        _, _, _, depth, _ = window.sim.frame(32, 32, *camera)
        center_depth = depth[16 * 32 + 16] if isinstance(depth, tuple) else depth[16, 16]
        self.assertLess(float(center_depth), .99)
        camera = window.sim.camera_matrices(32, 32, [.10, -.10, 0], .7, 0, -89)
        checkerboard = panels["Viewport"].findChild(QCheckBox)
        solid = window.sim.frame(32, 32, *camera)[2]
        checkerboard.setChecked(True)
        original = window.sim.frame(32, 32, *camera)[2]
        self.assertFalse(np.array_equal(solid, original))
        square_size = next(menu for menu in panels["Viewport"].findChildren(QComboBox)
                           if menu.accessibleName() == "Checkerboard square size")
        self.assertEqual([square_size.itemText(i) for i in range(square_size.count())],
                         ["100%", "90%", "80%", "70%", "60%", "50%", "40%", "30%", "20%", "10%"])
        square_size.setCurrentText("90%")
        reduced = window.sim.frame(32, 32, *camera)[2]
        self.assertFalse(np.array_equal(original, reduced))
        window.mode(False)
        window.tracking_dock.show()
        window.update_tracking(single=True)
        tracker = window.sim.tracking
        tracker.pending.result(timeout=5)
        window.update_tracking()
        self.assertIsNotNone(window.camera_view.pixmap())
        self.assertIsNotNone(window.workspace_view.pixmap())
        square_size.setCurrentText("10%")
        self.assertFalse(np.array_equal(reduced, window.sim.frame(32, 32, *camera)[2]))
        square_size.setCurrentText("100%")
        np.testing.assert_array_equal(original, window.sim.frame(32, 32, *camera)[2])
        checkerboard.setChecked(False)
        np.testing.assert_array_equal(solid, window.sim.frame(32, 32, *camera)[2])
        worker = Mock()
        window.worker = worker
        window.status = {"state": "armed"}
        window.armed = True
        try:
            window.object_tiles["cube_blue"].click()
            worker.send.assert_not_called()
            self.assertFalse(window.sim.objects)
            self.assertTrue(window.armed)
        finally:
            window.worker = None
        window.emergency()
        self.assertTrue(window.latched)
        self.assertEqual(window.sim.arm.get_status()["fault"], "emergency_stop")
