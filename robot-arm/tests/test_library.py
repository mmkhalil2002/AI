import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from robotic_arm import MotionError, RobotArm, StartupError
from robotic_arm.backends.mock import MockBackend
from robotic_arm.protocol import load_config
from robotic_arm.settings import DEFAULT_ENV, load_settings


class SharedLibraryTests(unittest.TestCase):
    def test_mock_start_is_independent_of_cwd_and_optional_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", "-c",
                 "import sys; sys.path.insert(0, sys.argv[1]); from robotic_arm import RobotArm; "
                 "arm = RobotArm(); arm.start_robot(); arm.stop_robot(); "
                 "assert not {'pybullet', 'adafruit_servokit', 'PySide6', 'websockets'} & sys.modules.keys()",
                 str(DEFAULT_ENV.parent)], cwd=directory, capture_output=True, text=True, timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_directional_api_and_atomic_validation(self):
        backend = MockBackend()
        arm = RobotArm(backend=backend)
        self.assertIsNone(backend.applied)
        with self.assertRaises(MotionError):
            arm.set_joint_angle("M1", 1)
        with arm:
            readiness = arm.start_robot()
            self.assertIs(readiness, arm.start_robot())
            directions = {
                "move_hand_left": ("M1", -1), "move_hand_right": ("M1", 1),
                "shoulder_raise": ("M2", 1), "shoulder_lower": ("M2", -1),
                "elbow_bend": ("M3", 1), "elbow_extend": ("M3", -1),
                "wrist_raise": ("M4", 1), "wrist_lower": ("M4", -1),
                "rotate_wrist_cw": ("M5", 1), "rotate_wrist_ccw": ("M5", -1),
                "rotate_rest_cw": ("M5", 1), "rotate_rest_ccw": ("M5", -1),
            }
            for method, (name, sign) in directions.items():
                with self.subTest(method=method):
                    result = getattr(arm, method)(10)
                    getattr(arm, method)(10)
                    self.assertEqual(result.accepted_targets[name], sign * 10)
                    self.assertEqual(arm.get_joint_angles()[name], sign * 10)
            self.assertEqual(arm.gripper_close(50).accepted_targets["M6"], 50)
            self.assertEqual(arm.gripper_open(100).accepted_targets["M6"], 0)
            self.assertEqual(arm.gripper_close().accepted_targets["M6"], 100)
            result = arm.neutral()
            self.assertEqual(result.accepted_targets["M6"], 100)
            before = arm.get_joint_angles()
            for value in (float("nan"), float("inf"), True, 200):
                with self.assertRaises(ValueError):
                    arm.move_joints({"M1": 10, "M2": value})
                self.assertEqual(arm.get_joint_angles(), before)
            with self.assertRaises(ValueError):
                arm.set_speed(0)
            self.assertEqual(arm.wait_for_command(result.command_id), result)
            arm.advance(.02)
            self.assertIsNotNone(backend.applied)
        self.assertIsNone(backend.applied)

    def test_shared_defaults_and_validation(self):
        settings = load_settings()
        self.assertEqual((settings.client_mode, settings.server_mode), ("simulator", "mock"))
        config = load_config()
        self.assertEqual(settings.digest(config), replace(settings, host="different.host").digest(config))
        self.assertNotEqual(settings.digest(config), replace(settings, speed=34).digest(config))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            with self.assertRaisesRegex(StartupError, "missing"):
                RobotArm(env_path=path).start_robot()
            text = DEFAULT_ENV.read_text(encoding="utf-8-sig")
            for broken in (text.replace("INTEGRITY_CHECK=true", "INTEGRITY_CHECK=false"),
                           text + "\nSERVER_PORT=9999\n", text + "\nBROKEN='${\n"):
                path.write_text(broken, encoding="utf-8")
                with self.assertRaises(StartupError):
                    RobotArm(env_path=path).start_robot()

    def test_backend_gating_and_adapter_rollback(self):
        settings = load_settings()
        config = load_config()
        with self.assertRaisesRegex(StartupError, "verified"):
            RobotArm("hardware", config).start_robot()
        backend = Mock(spec=["kind", "disable", "write", "measured"])
        backend.kind = "simulator"
        backend.measured.return_value = settings.initial_targets(config)
        adapter = Mock()
        adapter.start.return_value = "mismatch"
        arm = RobotArm("simulator", config, backend=backend, synchronization=adapter)
        with self.assertRaisesRegex(StartupError, "Peer configuration"):
            arm.start_robot()
        adapter.stop.assert_called_once()
        backend.write.assert_not_called()
        self.assertIsNone(arm.get_joint_angles())
        adapter.reset_mock()
        adapter.start.return_value = settings.digest(config)
        arm.start_robot()
        adapter.submit.side_effect = lambda result, speed: result.requested_targets
        arm.rotate_wrist_cw(10)
        arm.advance(.02)
        self.assertLess(backend.write.call_args.args[0]["M5"], 0)
        adapter.submit.side_effect = OSError("link lost")
        with self.assertRaisesRegex(MotionError, "link lost"):
            arm.move_hand_right(10)
        self.assertEqual(arm.get_status()["fault"], "emergency_stop")
        adapter.stop.assert_called_once()
        arm.reset_fault()
        with self.assertRaisesRegex(MotionError, "Restart"):
            arm.move_hand_right(10)
