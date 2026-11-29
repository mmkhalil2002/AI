"""Synchronous command facade. The owning application may drive the motion clock."""
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Mapping, Protocol

from .calibration import canonical, wire_angle
from .errors import MotionError, StartupError
from .models import CommandResult, Readiness
from .protocol import MOTORS, VERSION, home, load_config, number, targets, validate_config
from .settings import Settings, load_settings
from .trajectory import Motion


class Synchronization(Protocol):
    def start(self, version: int, digest: str, targets: dict[str, float]) -> str: ...
    def submit(self, command: CommandResult, speed: float) -> dict[str, float]: ...
    def stop(self) -> None: ...


class RobotArm:
    """Validated, absolute joint targets and explicit startup and safety controls."""

    def __init__(self, mode: str = "mock", config: Mapping | None = None, *,
                 env_path: str | Path | None = None, calibration_path: str | Path | None = None,
                 backend=None, synchronization: Synchronization | None = None,
                 settings: Settings | None = None):
        if mode not in ("mock", "simulator", "hardware"):
            raise ValueError("Unknown robot mode")
        self.mode = mode
        self.config = deepcopy(dict(config)) if config is not None else None
        self.env_path, self.calibration_path = env_path, calibration_path
        self.settings, self.backend = settings, backend
        self.synchronization = synchronization
        self.readiness = None
        self.fault = None
        self.armed = False
        self.active = False
        self._next_id = 1
        self._results = deque(maxlen=128)

    def start_robot(self) -> Readiness:
        """Validate both configurations and prepare outputs with hardware disarmed."""
        if self.readiness is not None:
            return self.readiness
        synchronizing = False
        try:
            settings = self.settings or load_settings(self.env_path)
            if self.config is not None:
                config = validate_config(self.config)
            elif self.calibration_path:
                config = load_config(self.calibration_path)
            else:
                config = load_config()
            initial = targets(settings.initial_targets(config), config)
            targets(home(config), config)
            if config["address"] != settings.address:
                raise ValueError("PCA9685_ADDRESS differs from the calibration")
            if self.mode == "hardware" and (not settings.hardware_verified or config["hardware_validated"] is not True):
                raise ValueError("Hardware requires verified deployment settings and commissioned calibration")
            if self.backend is None:
                if self.mode == "simulator":
                    raise ValueError("Simulator mode needs an existing PyBullet backend")
                if self.mode == "mock":
                    from .backends.mock import MockBackend

                    self.backend = MockBackend()
                else:
                    from .backends.pca9685 import PCA9685Backend

                    self.backend = PCA9685Backend(config)
            expected_backend = {"mock": "mock", "hardware": "pca9685", "simulator": "simulator"}
            if self.backend.kind != expected_backend[self.mode]:
                raise ValueError("Backend does not match the requested mode")
            self.settings, self.config = settings, config
            self._position = initial if self.mode != "hardware" else None
            self._motion = Motion(config, self._position or home(config))
            self.speed = settings.speed
            digest = settings.digest(config)
            if self.mode == "simulator" and self.synchronization and settings.auto_sync:
                synchronizing = True
                if self.synchronization.start(VERSION, digest, canonical(initial, config)) != digest:
                    raise ValueError("Peer configuration differs. Use matching shared settings and calibration")
            self.readiness = Readiness(self.mode, synchronizing, digest)
            return self.readiness
        except Exception as exc:
            if synchronizing:
                try:
                    self.synchronization.stop()
                except Exception:
                    pass
            self._position = None
            raise StartupError(str(exc)) from exc

    def _ready(self):
        if self.readiness is None:
            raise MotionError("Call start_robot() first")

    def authorize(self, *, initial_pose_confirmed: bool = False):
        """Authorize commissioned hardware after the operator verifies its home pose."""
        self._ready()
        if self.mode != "hardware" or initial_pose_confirmed is not True or self.fault:
            raise MotionError("Authorization requires ready hardware and a confirmed safe pose")
        self._seed(home(self.config))
        self.armed = True

    def _seed(self, position):
        self._position = targets(position, self.config)
        self._motion = Motion(self.config, self._position)
        self.active = False

    def set_speed(self, percent: float):
        self._ready()
        self.speed = number(percent, 1, 100)

    def move_joints(self, angles: Mapping[str, float], *, gripper_percent: float | None = None,
                    speed_percent: float | None = None) -> CommandResult:
        """Atomically accept signed joint angles and optional absolute gripper closure."""
        self._ready()
        if self.fault or (self.mode == "hardware" and not self.armed):
            raise MotionError("Motion requires a healthy, authorized arm")
        if (self.mode == "simulator" and self.settings.auto_sync and self.synchronization
                and not self.readiness.synchronized):
            raise MotionError("Restart the synchronized session before commanding motion")
        if not isinstance(angles, Mapping):
            raise MotionError("Angles must map M1–M5 to signed degrees")
        position = dict(self._position)
        position.update({name: wire_angle(name, value, self.config) for name, value in angles.items()})
        if gripper_percent is not None:
            position["M6"] = 100 - number(gripper_percent, 0, 100)
        position = targets(position, self.config)
        speed = self.speed if speed_percent is None else number(speed_percent, 1, 100)
        requested = canonical(position, self.config)
        result = CommandResult(self._next_id, dict(requested), dict(requested))
        self._next_id += 1
        if self.readiness.synchronized:
            try:
                if self.synchronization.submit(result, speed) != requested:
                    raise MotionError("Peer rejected or changed the requested targets")
            except Exception as exc:
                self.emergency_stop()
                raise MotionError(f"Synchronization failed: {exc}") from exc
        self._position, self.speed, self.active = position, speed, True
        self._results.append(CommandResult(result.command_id, dict(requested), dict(requested)))
        return result

    def _submit_wire(self, position, speed):
        values = canonical(targets(position, self.config), self.config)
        closure = values.pop("M6")
        return self.move_joints(values, gripper_percent=closure, speed_percent=speed)

    def advance(self, elapsed: float):
        """Apply the next rate-limited step on the owning physics or server loop."""
        self._ready()
        if self.active:
            self.backend.write(self._motion.advance(self._position, self.speed, elapsed))

    def get_joint_angles(self) -> dict[str, float] | None:
        return canonical(self._position, self.config) if getattr(self, "_position", None) is not None else None

    def get_status(self) -> dict:
        measured = self.backend.measured() if self.readiness and self.mode == "simulator" else None
        return {"ready": self.readiness is not None, "connected": bool(self.readiness and self.readiness.synchronized),
                "armed": self.armed, "fault": self.fault,
                "command": self.wait_for_command(self._results[-1].command_id) if self._results else None,
                "measured_positions": canonical(measured, self.config) if measured is not None else None}

    def wait_for_command(self, command_id: int, timeout: float = 0) -> CommandResult:
        """Return a recent synchronous acknowledgment by ID."""
        number(timeout, 0, 3600)
        for result in reversed(self._results):
            if result.command_id == command_id:
                return CommandResult(result.command_id, dict(result.requested_targets), dict(result.accepted_targets))
        raise LookupError("No acknowledgment retained for that command")

    def set_joint_angle(self, motor: str, degrees: float) -> CommandResult:
        return self.move_joints({motor: degrees})

    def set_gripper_percent(self, percent: float) -> CommandResult:
        return self.move_joints({}, gripper_percent=number(percent, 0, 100))

    def home(self) -> CommandResult:
        self._ready()
        return self._submit_wire(home(self.config), self.speed)

    def neutral(self) -> CommandResult:
        self._ready()
        angles = dict.fromkeys(MOTORS[:5], 0)
        if self.mode == "simulator" and hasattr(self.backend, "validate_pose"):
            position = {**{name: wire_angle(name, 0, self.config) for name in angles}, "M6": self._position["M6"]}
            self.backend.validate_pose(targets(position, self.config))
        return self.move_joints(angles)

    def stop(self):
        self.active = self.armed = False
        try:
            if self.backend is not None and self.readiness is not None:
                self.backend.disable()
        finally:
            self._disconnect()

    def emergency_stop(self):
        self.fault = "emergency_stop"
        self.stop()

    def reset_fault(self):
        self.stop()
        self.fault = None

    def _disconnect(self):
        if self.readiness and self.readiness.synchronized:
            self.readiness = Readiness(self.mode, False, self.readiness.digest)
            self.synchronization.stop()

    def stop_robot(self):
        try:
            self.stop()
        finally:
            self.readiness = None

    close = stop_robot

    def __enter__(self):
        self.start_robot()
        return self

    def __exit__(self, *_):
        self.stop_robot()

    def move_hand_left(self, degrees: float) -> CommandResult:
        return self.set_joint_angle("M1", -number(degrees, 0, 90))

    def move_hand_right(self, degrees: float) -> CommandResult:
        return self.set_joint_angle("M1", number(degrees, 0, 90))

    def shoulder_raise(self, degrees: float) -> CommandResult:
        return self.set_joint_angle("M2", number(degrees, 0, 90))

    def shoulder_lower(self, degrees: float) -> CommandResult:
        return self.set_joint_angle("M2", -number(degrees, 0, 90))

    def elbow_bend(self, degrees: float) -> CommandResult:
        return self.set_joint_angle("M3", number(degrees, 0, 90))

    def elbow_extend(self, degrees: float) -> CommandResult:
        return self.set_joint_angle("M3", -number(degrees, 0, 90))

    def wrist_raise(self, degrees: float) -> CommandResult:
        return self.set_joint_angle("M4", number(degrees, 0, 90))

    def wrist_lower(self, degrees: float) -> CommandResult:
        return self.set_joint_angle("M4", -number(degrees, 0, 90))

    def rotate_wrist_cw(self, degrees: float) -> CommandResult:
        return self.set_joint_angle("M5", number(degrees, 0, 90))

    def rotate_wrist_ccw(self, degrees: float) -> CommandResult:
        return self.set_joint_angle("M5", -number(degrees, 0, 90))

    rotate_rest_cw = rotate_wrist_cw
    rotate_rest_ccw = rotate_wrist_ccw

    def gripper_open(self, percent: float = 100) -> CommandResult:
        return self.set_gripper_percent(100 - number(percent, 0, 100))

    def gripper_close(self, percent: float = 100) -> CommandResult:
        return self.set_gripper_percent(percent)
