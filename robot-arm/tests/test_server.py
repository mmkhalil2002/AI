import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from robotic_arm.backends.mock import MockBackend
from robotic_arm.backends.pca9685 import PCA9685Backend
from robotic_arm.controller import Controller
from robotic_arm.protocol import decode, fingerprint, home, load_config
from robotic_arm.trajectory import Motion


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.backend = MockBackend()
        self.controller = Controller(self.config, self.backend, .5)
        self.move = dict(version=1, seq=1, command="move", motors=home(self.config), speed_percent=30)

    def arm(self, now=1):
        self.controller.execute(dict(command="arm", calibration=fingerprint(self.config),
                                     motion_digest=self.controller.arm.readiness.digest), now)

    def test_arming_watchdog_and_latch(self):
        with self.assertRaises(ValueError):
            self.controller.execute(self.move, 1)
        self.arm()
        self.controller.execute(self.move, 1.1)
        self.controller.tick(1.2, .02)
        self.assertIsNotNone(self.backend.applied)
        self.assertIsNone(self.controller.status()["measured_positions"])
        self.controller.tick(1.61, .02)
        self.assertEqual(self.controller.state, "fault")
        self.assertIsNone(self.backend.applied)
        self.controller.execute(dict(command="emergency_stop"), 2)
        self.controller.disconnected()
        self.assertEqual(self.controller.state, "emergency_stop")
        with self.assertRaises(ValueError):
            self.arm(2)
        self.controller.execute(dict(command="reset"), 2)
        self.assertEqual(self.controller.state, "disarmed")
        self.arm(3)
        self.controller.disconnected()
        self.assertEqual(self.controller.state, "disarmed")

    def test_protocol_rejects_invalid_snapshots(self):
        for value in (float("nan"), float("inf"), 1000, True, None):
            request = dict(self.move, motors=dict(self.move["motors"], M1=value))
            with self.subTest(value=value), self.assertRaises(ValueError):
                decode(json.dumps(request), 0, self.config)
        with self.assertRaises(ValueError):
            decode(json.dumps(self.move), 1, self.config)
        with self.assertRaises(ValueError):
            decode(json.dumps(dict(self.move, motors={"M1": 0})), 0, self.config)
        self.assertEqual(decode(json.dumps(self.move), 0, self.config)["motors"], self.move["motors"])

    def test_default_calibration_cannot_enable_pwm(self):
        with self.assertRaises(ValueError):
            PCA9685Backend(self.config)

    def test_pwm_channel_mapping_with_stubbed_servokit(self):
        config = self.config
        config.update(hardware_validated=True, safe_state="disable", calibration="test-fixture")
        for motor in config["motors"].values():
            motor["pwm_us"] = [1000, 2000]
        config["motors"]["M2"]["direction"] = -1
        channels = [Mock() for _ in range(16)]
        kit = Mock()
        kit.ServoKit.return_value.servo = channels
        with patch.dict(sys.modules, {"adafruit_servokit": kit}):
            backend = PCA9685Backend(config)
        self.assertTrue(all(channel.fraction is None for channel in channels[:6]))
        backend.write({name: motor["min"] for name, motor in config["motors"].items()})
        self.assertEqual([channel.fraction for channel in channels[:6]], [0, 1, 0, 0, 0, 0])
        self.assertEqual(backend.applied["M2"], 2000)
        self.assertNotIn("fraction", vars(channels[6]))
        backend.disable()
        self.assertIsNone(backend.applied)
        self.assertTrue(all(channel.fraction is None for channel in channels[:6]))

    def test_motion_limits(self):
        starting = home(self.config)
        motion = Motion(self.config, starting)
        goal = dict(starting, M1=50)
        previous = 0
        for _ in range(500):
            motion.advance(goal, 30, .02)
            velocity = motion.velocity["M1"]
            self.assertLessEqual(abs(velocity), 22.5)
            self.assertLessEqual(abs(velocity-previous), 3.600001)
            previous = velocity
        self.assertAlmostEqual(motion.position["M1"], 50, delta=.1)


class WebSocketTests(unittest.IsolatedAsyncioTestCase):
    async def test_authentication_and_snapshots(self):
        from websockets.asyncio.client import connect
        from websockets.asyncio.server import serve
        from websockets.exceptions import InvalidStatus
        from robotic_arm_server import ArmServer

        config = load_config()
        controller = Controller(config, MockBackend(), .5)
        tracker = Mock()
        tracker.snapshot.side_effect = lambda after: {
            "sequence": 1, "status": "Calibrated", "objects": [],
            **({"preview_jpeg": "testing"} if after < 1 else {}),
        }
        app = ArmServer(controller, "a-shared-test-token", tracker)
        async with serve(app.handle, "127.0.0.1", 0, process_request=app.authenticate) as server:
            port = server.sockets[0].getsockname()[1]
            address = f"ws://127.0.0.1:{port}"
            with self.assertRaises(InvalidStatus):
                async with connect(address):
                    self.fail("An unauthenticated connection opened")
            headers = {"Authorization": "Bearer a-shared-test-token"}
            async with connect(address, additional_headers=headers) as socket:
                async def request(seq, command, **fields):
                    await socket.send(json.dumps(dict(version=1, seq=seq, command=command, **fields)))
                    return json.loads(await socket.recv())

                hello = await request(1, "hello")
                self.assertEqual(hello["motion_digest"], controller.arm.readiness.digest)
                self.assertEqual(hello["object_tracking"]["preview_jpeg"], "testing")
                rejected = await request(2, "move", motors=home(config), speed_percent=30)
                self.assertFalse(rejected["accepted"])
                self.assertNotIn("object_tracking", rejected)
                self.assertFalse((await request(3, "arm", calibration=fingerprint(config),
                                                motion_digest="mismatch"))["accepted"])
                self.assertTrue((await request(4, "arm", calibration=fingerprint(config),
                                               motion_digest=controller.arm.readiness.digest))["accepted"])
                response = await request(5, "move", motors=home(config), speed_percent=30)
                self.assertTrue(response["accepted"])
                self.assertEqual(response["accepted_targets"], home(config))
                self.assertEqual(response["object_tracking"]["sequence"], 1)
                self.assertNotIn("preview_jpeg", response["object_tracking"])
                self.assertFalse((await request(6, "move", motors={"M1": 0}, speed_percent=30))["accepted"])
            for _ in range(20):
                if controller.state == "disarmed":
                    break
                await asyncio.sleep(.01)
            self.assertEqual(controller.state, "disarmed")
