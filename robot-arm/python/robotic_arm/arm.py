"""Synchronous command facade. The owning application may drive the motion clock."""
from collections import deque
from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path
from typing import Mapping, Protocol

from .calibration import canonical, wire_angle
from .errors import MotionError, StartupError
from .models import CommandResult, Readiness
from .object_profiles import load_object_profiles
from .protocol import MOTORS, VERSION, home, load_config, number, targets, validate_config
from .profiles import list_profiles, load_profile
from .settings import Settings, load_settings
from .trajectory import Motion


class Synchronization(Protocol):
    def start(self, version: int, digest: str, targets: dict[str, float]) -> str:
        """Open a peer session using a protocol version, motion digest and canonical startup targets.

        Return the peer's digest so the caller can check that both configurations agree.
        """
        ...
    def submit(self, command: CommandResult, speed: float) -> dict[str, float]:
        """Send a canonical command with a speed percentage and return the targets accepted by the peer."""
        ...
    def stop(self) -> None:
        """Inhibit motion and close the peer session."""
        ...


class RobotArm:
    """Validated, absolute joint targets and explicit startup and safety controls."""

    def __init__(self, mode: str = "mock", config: Mapping | None = None, *,
                 env_path: str | Path | None = None, calibration_path: str | Path | None = None,
                 backend=None, synchronization: Synchronization | None = None,
                 settings: Settings | None = None, tracking_factory=None):
        """Store the operating mode and optional injected dependencies for deferred startup.

        Copy supplied calibration so callers cannot modify the arm by mutating their original
        mapping. No backend output is issued here.
        """
        if mode not in ("mock", "simulator", "hardware"):
            raise ValueError("Unknown robot mode")
        self.mode = mode
        self.config = deepcopy(dict(config)) if config is not None else None
        self.env_path, self.calibration_path = env_path, calibration_path
        self.settings, self.backend = settings, backend
        self.synchronization = synchronization
        self.tracking_factory = tracking_factory
        self.tracker = None
        self.readiness = None
        self.fault = None
        self.armed = False
        self.active = False
        self._next_id = 1
        self._results = deque(maxlen=128)

    def start_robot(self) -> Readiness:
        """Validate deployment settings and calibration, then prepare the selected backend.

        Return a Readiness record and reuse it on repeated calls. Startup errors prevent readiness,
        and the hardware path requires additional geometry and gripper support.
        """
        if self.readiness is not None:
            return self.readiness
        # Track whether startup opened a peer session that must be closed on failure.
        synchronizing = False
        try:
            settings = self.settings or load_settings(self.env_path)
            profile = load_profile(settings.models_dir, settings.model_id)
            if self.config is not None:
                config = validate_config(self.config)
            elif self.calibration_path:
                config = load_config(self.calibration_path)
            else:
                config = load_config()
            # Validate startup and home coordinates before creating or enabling a backend.
            initial = targets(settings.initial_targets(config), config)
            targets(home(config), config)
            if config["address"] != settings.address:
                raise ValueError("PCA9685_ADDRESS differs from the calibration")
            if self.mode == "hardware" and (not settings.hardware_verified or config["hardware_validated"] is not True):
                raise ValueError("Hardware requires verified deployment settings and commissioned calibration")
            if self.mode == "hardware":
                raise ValueError("Hardware requires verified joint geometry and gripper calibration support")
            if self.backend is None:
                if self.mode == "simulator":
                    raise ValueError("Simulator mode needs an existing PyBullet backend")
                if self.mode == "mock":
                    from .backends.mock import MockBackend

                    self.backend = MockBackend()
                else:
                    from .backends.pca9685 import PCA9685Backend

                    self.backend = PCA9685Backend(config)
            # An injected backend must match the declared operating mode.
            expected_backend = {"mock": "mock", "hardware": "pca9685", "simulator": "simulator"}
            if self.backend.kind != expected_backend[self.mode]:
                raise ValueError("Backend does not match the requested mode")
            self.settings, self.config = settings, config
            self.profile = profile
            self._position = initial if self.mode != "hardware" else None
            self._motion = Motion(config, self._position or home(config))
            self.speed = settings.speed
            # Use the same digest for handshake validation and reported readiness.
            digest = settings.digest(config)
            if self.mode == "simulator" and self.synchronization and settings.auto_sync:
                synchronizing = True
                if self.synchronization.start(VERSION, digest, canonical(initial, config)) != digest:
                    raise ValueError("Peer configuration differs. Use matching shared settings and calibration")
            if settings.tracking_enabled and self.tracking_factory:
                self.tracker = self.tracking_factory(settings)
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

    def list_robot_models(self):
        """Return valid robot profile records in filename order from the configured models directory.

        This can be called before startup, using the supplied settings or the shared environment
        file.
        """
        settings = self.settings or load_settings(self.env_path)
        return list_profiles(settings.models_dir)

    def get_robot_model(self):
        """Return a detached copy of the active robot profile after startup."""
        self._ready()
        return deepcopy(self.profile)

    def get_robot_dimensions(self):
        """Return the active model's millimeter dimensions as a detached dictionary."""
        return self.get_robot_model()["dimensions_mm"]

    def get_gripper_capacity(self):
        """Return the profile's jaw-gap limits in millimeters and any stored calibration curve."""
        return self.get_robot_model()["gripper"]

    def select_robot_model(self, model_id):
        """Select a profile for the next startup or rebuild the owned simulator scene.

        Return the resulting profile. A running arm outside the supported simulator path must be
        stopped first.
        """
        settings = self.settings or load_settings(self.env_path)
        profile = load_profile(settings.models_dir, model_id)
        if self.readiness is not None:
            if self.fault or self.mode != "simulator" or not hasattr(self, "select_scene_model"):
                raise MotionError("Stop the arm before changing its model")
            self.select_scene_model(model_id)
            return self.get_robot_model()
        self.settings = replace(settings, model_id=model_id)
        return deepcopy(profile)

    def list_object_profiles(self):
        """Read the validated object catalog in index order.

        Records include simulation dimensions in millimeters and the provenance of modeled geometry.
        """
        settings = self.settings or load_settings(self.env_path)
        return list(load_object_profiles(settings.objects_db_dir).values())

    def get_object_profile(self, profile_id):
        """Return the catalog record for a profile ID, such as cube_blue.

        Raise ValueError if the ID is unknown or has an unsupported type.
        """
        if isinstance(profile_id, str):
            for profile in self.list_object_profiles():
                if profile["id"] == profile_id:
                    return profile
        raise ValueError("Unknown object profile")

    def _virtual_scene(self):
        """Return the attached simulator scene after verifying that the arm is ready.

        Raise MotionError when scene editing is unavailable for the active mode.
        """
        self._ready()
        scene = getattr(self, "object_scene", None)
        if self.mode != "simulator" or scene is None:
            raise MotionError("Object editing requires a simulator scene")
        return scene

    def add_object(self, profile_id, pose=None):
        """Create a new virtual instance from a catalog profile and return its instance ID.

        An explicit pose is an (x, y) tabletop location in millimeters. Omit it for automatic
        placement.
        """
        return self._virtual_scene().add_profile(self.get_object_profile(profile_id), pose)

    def select_object(self, instance_id):
        """Select a virtual instance by ID or clear the selection with None."""
        self._virtual_scene().select_instance(instance_id)

    def move_object(self, instance_id, x_mm, y_mm):
        """Move an existing virtual instance to tabletop X and Y in millimeters.

        The scene preserves the object's orientation and checks the path and footprint.
        """
        self._virtual_scene().move_instance(instance_id, x_mm, y_mm)

    def delete_object(self, instance_id):
        """Remove a virtual instance from the scene without changing its catalog profile.

        The scene rejects deletion while the object is held or being dragged.
        """
        self._virtual_scene().delete_instance(instance_id)

    def grip_object(self, profile_id, x_mm, y_mm):
        """Find, grasp and lift the specified catalog object in the local simulator.

        X and Y are millimeters relative to the base. The scene requires exactly one matching
        instance within 5 mm and checks jaw fit, reach and contact.
        Return the held instance ID, profile ID, modeled grasp width and measured lift. Raise
        MotionError if the pickup cannot complete.
        """
        scene = self._pickup_scene()
        return scene.grip_profile(self.get_object_profile(profile_id), x_mm, y_mm)

    def grip_selected_object(self):
        """Pick up the currently selected virtual object and return its grasp result.

        This synchronous wrapper runs the same pickup steps used by the desktop Grab button.
        """
        return self._pickup_scene().finish_pickup(self.begin_grip_selected_object())

    def _pickup_scene(self):
        """Return a ready simulator scene that has no synchronization adapter attached."""
        scene = self._virtual_scene()
        if self.synchronization is not None:
            raise MotionError("Object pickup requires a local simulator")
        return scene

    def begin_grip_selected_object(self, *, speed_percent=100):
        """Build a pickup iterator using the selected virtual object's profile and current tabletop position.

        Supply a motion speed from 1 to 100 percent. Advance the iterator on the simulator's
        owning thread. Each yield reports a joint target, and StopIteration carries the result.
        """
        scene = self._pickup_scene()
        item = scene.objects.get(scene.selected_object)
        if not item or "profile_id" not in item:
            raise MotionError("Select a virtual catalog object first")
        position, _ = scene.pb.getBasePositionAndOrientation(item["body"])
        x, y = (value * 1000 for value in position[:2])
        return scene.iter_grip_profile(self.get_object_profile(item["profile_id"]), x, y,
                                       speed_percent=speed_percent)

    def get_object_observations(self):
        """Return camera observations by track ID, or an empty dictionary when tracking is unavailable."""
        return self.tracker.observations() if self.tracker else {}

    def get_objects(self):
        # Camera track IDs and simulator instance IDs represent different sources.
        """Return a snapshot combining camera observations and catalog instances from the attached scene.

        Each record identifies its source. Virtual poses and dimensions are in millimeters, with
        orientation in degrees.
        """
        observations = {key: {**item, "source": "observed"}
                        for key, item in self.get_object_observations().items()}
        scene = getattr(self, "object_scene", None)
        if scene is None or self.readiness is None:
            return observations
        for key, item in scene.objects.items():
            if "profile_id" not in item:
                continue
            position, quaternion = scene.pb.getBasePositionAndOrientation(item["body"])
            rotation = scene.pb.getEulerFromQuaternion(quaternion)
            observations[key] = {"instance_id": key, "profile_id": item["profile_id"],
                                 "shape": item["name"], "source": "virtual",
                                 "color": tuple(item["color"]), "selected": key == scene.selected_object,
                                 "dimensions_mm": dict(zip(("width", "length", "height"),
                                                          (v * 1000 for v in item["size"]))),
                                 **dict(zip(("x_mm", "y_mm", "z_mm"), (v * 1000 for v in position))),
                                 "rotation_deg": tuple(map(math.degrees, rotation))}
        return observations

    def get_object_position(self, object_id):
        """Return the observation record for a camera track ID or None if it is absent."""
        return self.get_object_observations().get(object_id)

    def get_tracking_status(self):
        """Return the camera tracker's latest status text or an unavailable message."""
        return self.tracker.status if self.tracker else "Tracking unavailable"

    def get_object_dimensions(self, object_id):
        """Return a copy of the dimensions for a camera observation in millimeters.

        Raise MotionError if the observation is missing or has no known dimensions.
        """
        observation = self.get_object_position(object_id)
        if observation is None:
            raise MotionError("Unknown object observation")
        dimensions = observation.get("dimensions_mm")
        if dimensions is None:
            raise MotionError("Object dimensions are unknown")
        return dict(dimensions)

    def plan_grasp(self, object_id, *, relative_angle_deg=None):
        """Estimate jaw fit and approach geometry for a fresh, valid camera observation.

        For a rectangular footprint, supply its angle in degrees relative to the jaw axis. The
        result contains spans, opening and heights in millimeters.
        The readiness fields distinguish geometric estimates from operation that could be executed.
        """
        observation = self.get_object_position(object_id)
        if not observation or not observation["valid"] or observation.get("stale"):
            raise MotionError("Grasp preview requires a fresh, valid object pose")
        dimensions = self.get_object_dimensions(object_id)
        width, length = dimensions["width"], dimensions["length"]
        if observation["shape"] in ("Ball", "Cylinder"):
            span = width
        elif relative_angle_deg is not None:
            angle = math.radians(number(relative_angle_deg, -360, 360))
            # Project both footprint dimensions onto the jaw closing axis.
            span = abs(width * math.cos(angle)) + abs(length * math.sin(angle))
        else:
            raise MotionError("Enter the object's angle relative to the jaw closing axis")
        capacity = self.get_gripper_capacity()
        opening = span + 2 * self.settings.open_clearance
        dims = self.get_robot_dimensions()
        nominal = sum(dims[key] for key in ("upper_arm_length", "forearm_length", "wrist_to_grip"))
        nominal += dims.get("shoulder_radial_offset", 0)
        return {"object_id": object_id, "span_mm": span, "pre_opening_mm": opening,
                "jaw_fit": opening <= capacity["max_gap_mm"],
                "jaw_calibrated": capacity.get("gap_curve") is not None,
                "grasp_height_mm": observation["z_mm"],
                "approach_height_mm": observation["z_mm"] + self.settings.approach_clearance,
                "inside_nominal_reach": observation["distance_mm"] <= nominal,
                "execution_ready": False}

    def _ready(self):
        """Raise MotionError if startup has not produced an active readiness record."""
        if self.readiness is None:
            raise MotionError("Call start_robot() first")

    def authorize(self, *, initial_pose_confirmed: bool = False):
        """Authorize ready hardware only when the operator explicitly confirms the starting pose.

        Seed motion at configured home and mark the backend armed without sending a move target.
        """
        self._ready()
        if self.mode != "hardware" or initial_pose_confirmed is not True or self.fault:
            raise MotionError("Authorization requires ready hardware and a confirmed safe pose")
        self._seed(home(self.config))
        self.armed = True

    def _seed(self, position):
        """Validate and store a wire-coordinate pose as the start of a new idle trajectory."""
        self._position = targets(position, self.config)
        self._motion = Motion(self.config, self._position)
        self.active = False

    def set_speed(self, percent: float):
        """Store the default motion speed from 1 to 100 percent after startup."""
        self._ready()
        self.speed = number(percent, 1, 100)

    def move_joints(self, angles: Mapping[str, float], *, gripper_percent: float | None = None,
                    speed_percent: float | None = None) -> CommandResult:
        """Accept absolute canonical joint angles in degrees and an optional gripper closure percentage.

        Merge supplied joints with the last full target and validate all limits. Use the default
        speed unless overridden.
        Return a synchronous CommandResult for target acceptance. Actual motion progresses in
        advance.
        """
        self._ready()
        if self.fault or (self.mode == "hardware" and not self.armed):
            raise MotionError("Motion requires a healthy, authorized arm")
        if (self.mode == "simulator" and self.settings.auto_sync and self.synchronization
                and not self.readiness.synchronized):
            raise MotionError("Restart the synchronized session before commanding motion")
        if not isinstance(angles, Mapping):
            raise MotionError("Angles must map M1–M5 to signed degrees")
        # Validate a complete candidate pose before replacing the current accepted target.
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
                # Keep the local target unchanged unless the peer accepts the exact canonical target.
                if self.synchronization.submit(result, speed) != requested:
                    raise MotionError("Peer rejected or changed the requested targets")
            except Exception as exc:
                self.emergency_stop()
                raise MotionError(f"Synchronization failed: {exc}") from exc
        self._position, self.speed, self.active = position, speed, True
        # Copy result mappings so callers cannot change the retained acknowledgment.
        self._results.append(CommandResult(result.command_id, dict(requested), dict(requested)))
        return result

    def _submit_wire(self, position, speed):
        """Convert a full wire-coordinate target into canonical library inputs and submit it."""
        values = canonical(targets(position, self.config), self.config)
        closure = values.pop("M6")
        return self.move_joints(values, gripper_percent=closure, speed_percent=speed)

    def advance(self, elapsed: float):
        """Advance the active rate-limited trajectory by elapsed seconds and write its next output.

        The owning application supplies the physics or server clock.
        """
        self._ready()
        if self.active:
            self.backend.write(self._motion.advance(self._position, self.speed, elapsed))

    def get_joint_angles(self) -> dict[str, float] | None:
        """Return the last accepted canonical target angles and closure percentage, or None before a target exists.
        """
        return canonical(self._position, self.config) if getattr(self, "_position", None) is not None else None

    def get_status(self) -> dict:
        """Return readiness, connection, fault and last acknowledgment status.

        Canonical measured positions are available for the simulator backend only.
        """
        measured = self.backend.measured() if self.readiness and self.mode == "simulator" else None
        return {"ready": self.readiness is not None, "connected": bool(self.readiness and self.readiness.synchronized),
                "armed": self.armed, "fault": self.fault,
                "command": self.wait_for_command(self._results[-1].command_id) if self._results else None,
                "measured_positions": canonical(measured, self.config) if measured is not None else None}

    def wait_for_command(self, command_id: int, timeout: float = 0) -> CommandResult:
        """Look up a retained synchronous acknowledgment by command ID.

        Validate timeout for API compatibility. Raise LookupError if the command is outside the
        retained history.
        """
        number(timeout, 0, 3600)
        for result in reversed(self._results):
            if result.command_id == command_id:
                return CommandResult(result.command_id, dict(result.requested_targets), dict(result.accepted_targets))
        raise LookupError("No acknowledgment retained for that command")

    def set_joint_angle(self, motor: str, degrees: float) -> CommandResult:
        """Request one absolute canonical joint angle in degrees while preserving all other targets."""
        return self.move_joints({motor: degrees})

    def set_gripper_percent(self, percent: float) -> CommandResult:
        """Request an absolute gripper closure from 0 percent open to 100 percent closed."""
        return self.move_joints({}, gripper_percent=number(percent, 0, 100))

    def home(self) -> CommandResult:
        """Submit the configured home pose at the current motion speed."""
        self._ready()
        return self._submit_wire(home(self.config), self.speed)

    def neutral(self) -> CommandResult:
        """Request zero canonical joint angles while preserving gripper closure.

        When available, run the simulator's collision check before accepting the target.
        """
        self._ready()
        angles = dict.fromkeys(MOTORS[:5], 0)
        if self.mode == "simulator" and hasattr(self.backend, "validate_pose"):
            position = {**{name: wire_angle(name, 0, self.config) for name in angles}, "M6": self._position["M6"]}
            self.backend.validate_pose(targets(position, self.config))
        return self.move_joints(angles)

    def stop(self):
        """Stop the trajectory, disarm the backend and end synchronization.

        Use the backend-specific disable behavior while keeping the arm initialized.
        """
        self.active = self.armed = False
        try:
            if self.backend is not None and self.readiness is not None:
                self.backend.disable()
        finally:
            self._disconnect()

    def emergency_stop(self):
        """Latch an emergency-stop fault, then stop motion and inhibit outputs."""
        self.fault = "emergency_stop"
        self.stop()

    def reset_fault(self):
        """Stop and disarm the arm before clearing the fault latch."""
        self.stop()
        self.fault = None

    def _disconnect(self):
        """Clear the synchronization readiness flag and close an active peer session."""
        if self.readiness and self.readiness.synchronized:
            self.readiness = Readiness(self.mode, False, self.readiness.digest)
            self.synchronization.stop()

    def stop_robot(self):
        """Stop the arm, clear readiness and close any installed camera tracker."""
        try:
            self.stop()
        finally:
            self.readiness = None
            # Detach the tracker before closing it, so later calls do not use a closing worker.
            tracker, self.tracker = self.tracker, None
            if tracker:
                tracker.close()

    close = stop_robot

    def __enter__(self):
        """Start the arm and return it for use in a with block."""
        self.start_robot()
        return self

    def __exit__(self, *_):
        """Stop and close the arm when leaving a with block, including upon exceptions."""
        self.stop_robot()

    def move_hand_left(self, degrees: float) -> CommandResult:
        """Set base yaw to the left of canonical zero by up to 90 degrees."""
        return self.set_joint_angle("M1", -number(degrees, 0, 90))

    def move_hand_right(self, degrees: float) -> CommandResult:
        """Set base yaw to the right of canonical zero by up to 90 degrees."""
        return self.set_joint_angle("M1", number(degrees, 0, 90))

    def shoulder_raise(self, degrees: float) -> CommandResult:
        """Set a positive canonical shoulder angle of up to 90 degrees, subject to calibrated limits."""
        return self.set_joint_angle("M2", number(degrees, 0, 90))

    def shoulder_lower(self, degrees: float) -> CommandResult:
        """Set a negative canonical shoulder angle using a degree magnitude up to 90."""
        return self.set_joint_angle("M2", -number(degrees, 0, 90))

    def elbow_bend(self, degrees: float) -> CommandResult:
        """Set a positive canonical elbow bend using a degree magnitude up to 90."""
        return self.set_joint_angle("M3", number(degrees, 0, 90))

    def elbow_extend(self, degrees: float) -> CommandResult:
        """Set a negative canonical elbow angle using a degree magnitude up to 90."""
        return self.set_joint_angle("M3", -number(degrees, 0, 90))

    def wrist_raise(self, degrees: float) -> CommandResult:
        """Set a positive canonical wrist pitch using a degree magnitude up to 90."""
        return self.set_joint_angle("M4", number(degrees, 0, 90))

    def wrist_lower(self, degrees: float) -> CommandResult:
        """Set a negative canonical wrist pitch using a degree magnitude up to 90."""
        return self.set_joint_angle("M4", -number(degrees, 0, 90))

    def rotate_wrist_cw(self, degrees: float) -> CommandResult:
        """Set a clockwise canonical wrist rotation using a degree magnitude up to 90."""
        return self.set_joint_angle("M5", number(degrees, 0, 90))

    def rotate_wrist_ccw(self, degrees: float) -> CommandResult:
        """Set a counterclockwise canonical wrist rotation using a degree magnitude up to 90."""
        return self.set_joint_angle("M5", -number(degrees, 0, 90))

    rotate_rest_cw = rotate_wrist_cw
    rotate_rest_ccw = rotate_wrist_ccw

    def gripper_open(self, percent: float = 100) -> CommandResult:
        """Set the absolute opening percentage and convert it into canonical closure."""
        return self.set_gripper_percent(100 - number(percent, 0, 100))

    def gripper_close(self, percent: float = 100) -> CommandResult:
        """Set the absolute closure percentage, defaulting to fully closed."""
        return self.set_gripper_percent(percent)
