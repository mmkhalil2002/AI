import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from xml.etree import ElementTree

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from robotic_arm.protocol import MOTORS, ROOT, home, load_config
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

    def test_offline_scene_controls(self):
        import numpy as np
        from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QGroupBox, QPushButton
        from robotic_arm_client import Window

        app = QApplication.instance() or QApplication([])
        window = Window(load_config())
        window.timer.stop()
        self.addCleanup(window.close)
        window.show()
        app.processEvents()
        panels = {panel.title(): panel for panel in window.findChildren(QGroupBox)}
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
        window.checks["Cube"].setChecked(True)
        window.checks["Ball"].setChecked(True)
        self.assertEqual(len(window.sim.objects), 2)
        for check in window.checks.values():
            check.setChecked(True)
        self.assertEqual(len(window.sim.objects), 4)
        self.assertEqual(set(item["name"] for item in window.sim.objects.values()), set(window.checks))
        window.checks["Cylinder"].setChecked(False)
        self.assertEqual(len(window.sim.objects), 3)
        object_id = window.scene_objects["Block"]
        block = window.sim.objects[object_id]
        window.sim.put("Block", block["size"], .15, .9, (.1, .2, .7),
                       (-.45, .2, .18), (0, 0, 45), object_id)
        position, rotation = window.sim.pb.getBasePositionAndOrientation(window.sim.objects[object_id]["body"])
        self.assertAlmostEqual(position[2], .18)
        self.assertAlmostEqual(rotation[2], .382683, delta=.00001)
        for _ in range(40):
            window.sim.step(window.goal, 30, .025)
        self.assertTrue(any(window.sim.pb.getContactPoints(bodyA=window.sim.floor, bodyB=item["body"])
                            for item in window.sim.objects.values()))
        snapshot = dict(window.goal)
        for check in window.checks.values():
            check.setChecked(False)
        self.assertFalse(window.sim.objects)
        self.assertEqual(window.goal, snapshot)
        shoulder = window.sim.measured_simulation()["M2"]
        window.inputs["M2"][0].setValue(350)
        self.assertEqual(window.goal["M2"], 35)
        window.sim.step(window.goal, window.speed.value(), .45)
        self.assertGreater(window.sim.measured_simulation()["M2"], shoulder + 2)
        window.mode(True)
        window.arm()
        self.assertFalse(window.armed)
        window.tick()
        self.assertIsNotNone(window.viewport.pixmap())
        viewport = window.viewport
        angles = window.sim.measured_simulation()
        cached_frame = viewport.pixmap().cacheKey()
        viewport.draw(window.sim, angles)
        self.assertEqual(viewport.pixmap().cacheKey(), cached_frame)
        camera = window.sim.camera_matrices(32, 32, [1, 1, 0], .4, 0, -89)
        _, _, _, depth, _ = window.sim.frame(32, 32, *camera)
        center_depth = depth[16 * 32 + 16] if isinstance(depth, tuple) else depth[16, 16]
        self.assertLess(float(center_depth), .99)
        camera = window.sim.camera_matrices(32, 32, [1, 1, 0], .7, 0, -89)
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
            window.checks["Cube"].setChecked(True)
            worker.send.assert_called_once_with("disarm")
            self.assertFalse(window.armed)
        finally:
            window.worker = None
        window.emergency()
        self.assertTrue(window.latched)
        self.assertEqual(window.sim.arm.get_status()["fault"], "emergency_stop")
