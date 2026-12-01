"""Typed deployment configuration shared by both applications."""
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv.parser import parse_stream

from .profiles import geometry_digest, load_profile
from .protocol import MOTORS, ROOT, VERSION, number

DEFAULT_ENV = Path(__file__).resolve().parents[1] / ".env"
# Preserve protocol v1 coordinates and existing calibrations. Public directions use
# the library convention, including clockwise-positive wrist and bend-positive elbow.
SIGNS = {"M1": 1, "M2": 1, "M3": -1, "M4": 1, "M5": -1}


@dataclass(frozen=True)
class Settings:
    path: Path
    client_mode: str
    server_mode: str
    host: str
    bind: str
    port: int
    auto_sync: bool
    speed: float
    angles: tuple[float, ...]
    closure: float
    address: int
    hardware_verified: bool
    models_dir: Path = ROOT / "robots_db"
    model_id: str = "amazon_B01LVVEP8K"
    terrain_step: float = 100
    terrain_margin: float = 50
    tracking_enabled: bool = True
    tag_size: float = 50
    tag_margin: float = 10
    camera_height: float = 700
    tracking_rate: float = 10
    stale_seconds: float = 1
    reprojection_error: float = 2
    catalog_path: Path = ROOT / "config" / "objects.sqlite3"
    camera_file: Path = ROOT / "config" / "camera.json"
    camera_device: str = "/dev/video0"
    camera_width: int = 1280
    camera_resolution_height: int = 720
    camera_fps: float = 30
    object_auto_sync: bool = True
    open_clearance: float = 5
    approach_clearance: float = 20
    objects_db_dir: Path = ROOT / "objects_db"
    object_selection_timeout_ms: int = 10000
    celebrations_enabled: bool = True

    def initial_targets(self, calibration):
        """Convert canonical startup angles and closure from the environment to M1–M6 wire targets."""
        return {**{name: calibration["motors"][name]["zero"] + SIGNS[name] * angle
                   for name, angle in zip(MOTORS[:5], self.angles)}, "M6": 100 - self.closure}

    def digest(self, calibration):
        # Couple motion settings to the geometry and coordinate conventions used by both peers.
        """Hash the protocol, startup targets and calibration with the active model and workspace convention.

        Return the handshake digest used to detect incompatible motion configuration between hosts.
        """
        geometry = geometry_digest(load_profile(self.models_dir, self.model_id))
        payload = [VERSION, SIGNS, self.angles, self.closure, self.speed, self.address, calibration,
                   geometry, self.terrain_step, self.terrain_margin, self.tag_size, self.tag_margin,
                   "robot_base_table|mm|x-right|y-forward|z-up"]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_settings(path=None) -> Settings:
    """Read and validate deployment settings from an absolute path or the bundled environment file.

    An explicit path takes priority over ROBOT_ENV_PATH. Resolve configured asset directories from
    the repository root.
    """
    location = Path(path or os.environ.get("ROBOT_ENV_PATH") or DEFAULT_ENV)
    if not location.is_absolute():
        raise ValueError("ROBOT_ENV_PATH must be absolute")
    if not location.is_file():
        raise ValueError(f"Shared configuration file is missing: {location}")
    values = {}
    with location.open(encoding="utf-8-sig") as source:
        for binding in parse_stream(source):
            if binding.error:
                raise ValueError(f"Invalid shared configuration syntax at line {binding.original.line}")
            if binding.key is not None:
                if binding.key in values:
                    raise ValueError(f"Duplicate key in shared configuration: {binding.key}")
                values[binding.key] = binding.value
    # Keep the connection token out of the shared deployment file.
    if "ARM_TOKEN" in values:
        raise ValueError("Supply ARM_TOKEN through the process environment, outside the shared .env")

    def required(key):
        """Return the stripped value of a required key or raise with the config filename."""
        value = values.get(key)
        if not value or not value.strip():
            raise ValueError(f"Missing {key} in {location}")
        return value.strip()

    def choice(key, choices):
        """Normalize a required value to lowercase and enforce the allowed choices."""
        value = required(key).lower()
        if value not in choices:
            raise ValueError(f"{key} must be one of {', '.join(choices)}")
        return value

    def bounded(key, low, high):
        """Parse a required numeric setting and validate its inclusive bounds."""
        try:
            return number(float(required(key)), low, high)
        except ValueError as exc:
            raise ValueError(f"{key} must be a finite number between {low} and {high}") from exc

    def optional(key, default, low, high):
        """Return the validated numeric override when present, or the supplied default."""
        return bounded(key, low, high) if key in values else default

    if required("ROBOT_CONFIG_VERSION") != str(VERSION):
        raise ValueError("Unsupported ROBOT_CONFIG_VERSION")
    if choice("INTEGRITY_CHECK", ("true", "false")) != "true":
        raise ValueError("INTEGRITY_CHECK must be true")
    if "CAMERA_TYPE" in values:
        choice("CAMERA_TYPE", ("usb",))
    if "APRILTAG_FAMILY" in values:
        choice("APRILTAG_FAMILY", ("36h11",))
    host, bind = required("SERVER_HOST"), required("SERVER_BIND")
    if any(char.isspace() or char in "/?#@" for endpoint in (host, bind) for char in endpoint):
        raise ValueError("SERVER_HOST and SERVER_BIND must be plain host names or IP addresses")
    try:
        port = int(required("SERVER_PORT"))
        address = int(required("PCA9685_ADDRESS"), 0)
    except ValueError as exc:
        raise ValueError("Invalid SERVER_PORT or PCA9685_ADDRESS") from exc
    if not 1 <= port <= 65535 or not 0x40 <= address <= 0x7F:
        raise ValueError("SERVER_PORT or PCA9685_ADDRESS is out of range")
    return Settings(location, choice("CLIENT_DEFAULT_MODE", ("simulator", "synchronized")),
                    choice("SERVER_DEFAULT_MODE", ("mock", "hardware")), host, bind, port,
                    choice("AUTO_SYNC", ("true", "false")) == "true",
                    bounded("DEFAULT_SPEED_PERCENT", 1, 100),
                    tuple(bounded(f"{name}_DEFAULT_DEGREES", -360, 360) for name in MOTORS[:5]),
                    bounded("M6_DEFAULT_CLOSURE_PERCENT", 0, 100), address,
                    choice("HARDWARE_CALIBRATION_VERIFIED", ("true", "false")) == "true",
                    (ROOT / values.get("ROBOT_MODELS_DIR", "robots_db")).resolve(),
                    values.get("ROBOT_MODEL_ID", "amazon_B01LVVEP8K"),
                    optional("TERRAIN_STEP_MM", 100, 1, 10000),
                    optional("TERRAIN_EDGE_MARGIN_MM", 50, 0, 10000),
                    choice("OBJECT_TRACKING_ENABLED", ("true", "false")) == "true"
                    if "OBJECT_TRACKING_ENABLED" in values else True,
                    optional("APRILTAG_SIZE_MM", 50, 1, 1000),
                    optional("APRILTAG_EDGE_MARGIN_MM", 10, 0, 1000),
                    optional("VIRTUAL_CAMERA_HEIGHT_MM", 700, 50, 10000),
                    optional("OBJECT_SYNC_RATE_HZ", 10, .1, 60),
                    optional("OBJECT_STALE_TIMEOUT_SECONDS", 1, .1, 60),
                    optional("OBJECT_MAX_REPROJECTION_ERROR_PX", 2, .1, 10),
                    (ROOT / values.get("OBJECT_DATABASE_FILE", "config/objects.sqlite3")).resolve(),
                    (ROOT / values.get("CAMERA_CALIBRATION_FILE", "config/camera.json")).resolve(),
                    values.get("CAMERA_DEVICE", "/dev/video0"),
                    int(optional("CAMERA_WIDTH", 1280, 320, 4096)),
                    int(optional("CAMERA_HEIGHT", 720, 240, 4096)),
                    optional("CAMERA_FPS", 30, 1, 120),
                    choice("OBJECT_AUTO_SYNC", ("true", "false")) == "true"
                    if "OBJECT_AUTO_SYNC" in values else True,
                    optional("GRIPPER_OPEN_CLEARANCE_MM", 5, 0, 100),
                    optional("GRIPPER_APPROACH_CLEARANCE_MM", 20, 0, 200),
                    (ROOT / values.get("OBJECTS_DB_DIR", "objects_db")).resolve(),
                    int(optional("OBJECT_SELECTION_TIMEOUT_MS", 10000, 1, 60000)),
                    celebrations_enabled=choice("CELEBRATIONS_ENABLED", ("true", "false")) == "true"
                    if "CELEBRATIONS_ENABLED" in values else True)
