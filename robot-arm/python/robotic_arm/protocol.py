"""Shared protocol, limits and configuration."""
import hashlib
import json
import math
import os
from pathlib import Path
from dotenv.parser import parse_stream

ROOT = Path(__file__).resolve().parents[2]
VERSION = 1
MOTORS = tuple(f"M{i}" for i in range(1, 7))
MOTOR_CHANNEL_KEYS = {
    "M1": "BASE_ROTATION_CHANNEL",
    "M2": "SHOULDER_CHANNEL",
    "M3": "ELBOW_CHANNEL",
    "M4": "WRIST_VERTICAL_CHANNEL",
    "M5": "WRIST_ROTATION_CHANNEL",
    "M6": "GRIPPER_CHANNEL",
}
MOTOR_ENV_NAMES = {
    "M1": "BASE_ROTATION",
    "M2": "SHOULDER",
    "M3": "ELBOW",
    "M4": "WRIST_VERTICAL",
    "M5": "WRIST_ROTATION",
    "M6": "GRIPPER",
}
COMMANDS = {"hello", "arm", "disarm", "move", "stop", "emergency_stop",
            "heartbeat", "status", "reset"}
DEFAULT_SHARED_ENV = ROOT / "config" / ".env-common"


def read_shared_env(env_path=None):
    """Read all key/value pairs from the one shared environment file."""
    # Respect the same shared-file override used by deployment settings.
    location = Path(env_path or os.environ.get("ROBOT_ENV_PATH") or DEFAULT_SHARED_ENV)
    if not location.is_absolute():
        raise ValueError("ROBOT_ENV_PATH must be absolute")
    if not location.is_file():
        raise ValueError(f"Shared configuration file is missing: {location}")

    # Parse dotenv syntax rather than splitting lines, so quoting and comments
    # behave the same way as they do in the general settings loader.
    values = {}
    with location.open(encoding="utf-8-sig") as source:
        for binding in parse_stream(source):
            if binding.error:
                raise ValueError(f"Invalid shared configuration syntax at line {binding.original.line}")
            if binding.key is not None:
                if binding.key in values:
                    raise ValueError(f"Duplicate key in shared configuration: {binding.key}")
                values[binding.key] = binding.value
    return location, values


def _required_value(values, key, location):
    """Return a required nonempty shared setting or report its file and key."""
    value = values.get(key)
    if value is None or not value.strip():
        raise ValueError(f"Missing {key} in {location}")
    return value.strip()


def _float_value(values, key, location):
    """Parse a finite numeric value from a named shared setting."""
    try:
        value = float(_required_value(values, key, location))
    except ValueError as exc:
        raise ValueError(f"{key} must be numeric in {location}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite in {location}")
    return value


def _channels_from_values(values, location):
    """Validate named channel assignments already parsed from the shared file."""
    # Keep human-readable environment keys mapped to internal protocol IDs.
    channels = {}
    for name in MOTORS:
        key = MOTOR_CHANNEL_KEYS[name]
        try:
            channel = int(values[key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be set to an integer from 0 to 15 in {location}") from exc
        if not 0 <= channel <= 15:
            raise ValueError(f"{key} must be an integer from 0 to 15 in {location}")
        channels[name] = channel
    if len(set(channels.values())) != len(MOTORS):
        raise ValueError("Each named motor channel value must be unique")
    return channels


def load_motor_channels(env_path=None):
    """Read and validate named PCA9685 channel assignments from the shared .env."""
    location, values = read_shared_env(env_path)
    return _channels_from_values(values, location)


def _calibration_from_env(values, location):
    """Build the existing internal calibration mapping from named .env values."""
    # Local helpers keep all motor calibration parsing tied to the one file.
    def text_value(key):
        return _required_value(values, key, location)

    def numeric_value(key):
        return _float_value(values, key, location)

    def integer_value(key):
        raw = text_value(key)
        try:
            value = int(raw, 0)
        except ValueError as exc:
            raise ValueError(f"{key} must be an integer in {location}") from exc
        return value

    def boolean_value(key):
        raw = text_value(key).lower()
        if raw not in ("true", "false"):
            raise ValueError(f"{key} must be true or false in {location}")
        return raw == "true"

    channels = _channels_from_values(values, location)
    motors = {}
    for motor_id in MOTORS:
        prefix = MOTOR_ENV_NAMES[motor_id]
        is_gripper = motor_id == "M6"
        axis_text = text_value(f"{prefix}_AXIS")
        try:
            axis = [float(component.strip()) for component in axis_text.split(",")]
        except ValueError as exc:
            raise ValueError(f"{prefix}_AXIS must contain three comma-separated numbers") from exc
        pulse_text = text_value(f"{prefix}_PWM_US")
        if pulse_text.lower() == "none":
            pwm_us = None
        else:
            try:
                pwm_us = [int(component.strip()) for component in pulse_text.split(",")]
            except ValueError as exc:
                raise ValueError(f"{prefix}_PWM_US must be none or two comma-separated integers") from exc
        travel_suffix = "PERCENT" if is_gripper else "DEGREES"
        motors[motor_id] = {
            "label": text_value(f"{prefix}_LABEL"),
            "axis": axis,
            "min": numeric_value(f"{prefix}_MIN_{travel_suffix}"),
            "max": numeric_value(f"{prefix}_MAX_{travel_suffix}"),
            "home": numeric_value(f"{prefix}_HOME_{travel_suffix}"),
            "zero": numeric_value(f"{prefix}_ZERO_{travel_suffix}"),
            "direction": integer_value(f"{prefix}_DIRECTION"),
            "speed": numeric_value(f"{prefix}_SPEED"),
            "acceleration": numeric_value(f"{prefix}_ACCELERATION"),
            "pwm_us": pwm_us,
            "channel": channels[motor_id],
        }

    address_text = text_value("PCA9685_ADDRESS")
    try:
        address = int(address_text, 0)
    except ValueError as exc:
        raise ValueError("PCA9685_ADDRESS must be an integer such as 64 or 0x40") from exc
    safe_state = text_value("CALIBRATION_SAFE_STATE")
    if safe_state.lower() == "none":
        safe_state = None
    return {
        "model": text_value("MOTOR_MODEL"),
        "calibration": text_value("CALIBRATION_ID"),
        "hardware_validated": boolean_value("HARDWARE_CALIBRATION_VERIFIED"),
        "safe_state": safe_state,
        "address": address,
        "frequency": numeric_value("PCA9685_FREQUENCY"),
        "jaw_travel_m": numeric_value("GRIPPER_JAW_TRAVEL_M"),
        "motors": motors,
    }


def number(value, low, high):
    """Validate a real int or float in an inclusive interval and return it as a float.

    Reject booleans, numeric strings and out-of-range values.
    """
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"Expected a finite number between {low} and {high}")
    return float(value)


def load_config(env_path=None):
    """Load and validate all deployment and motor settings from one shared .env file."""
    location, values = read_shared_env(env_path)
    return validate_config(_calibration_from_env(values, location))


def validate_config(config, env_path=None):
    """Validate motor calibration, channels, board settings, limits, and jaw travel."""
    if not isinstance(config, dict) or not isinstance(config.get("motors"), dict):
        raise ValueError("Motor calibration must be a mapping with a motors map")
    # Fill missing channels from the one shared env source for injected mappings.
    if set(config["motors"]) == set(MOTORS) and all(
        isinstance(motor, dict) and "channel" not in motor for motor in config["motors"].values()
    ):
        channels = load_motor_channels(env_path)
        config = {
            **config,
            "motors": {
                name: {**config["motors"][name], "channel": channels[name]}
                for name in MOTORS
            },
        }
    for field in ("model", "calibration"):
        if not isinstance(config.get(field), str) or not config[field].strip():
            raise ValueError(f"Missing calibration {field}")
    if type(config.get("address")) is not int or not 0x40 <= config["address"] <= 0x7F:
        raise ValueError("Calibration requires a valid PCA9685 address")
    if type(config.get("hardware_validated")) is not bool:
        raise ValueError("Calibration hardware_validated must be true or false")
    if config.get("safe_state") not in (None, "disable"):
        raise ValueError("Calibration safe_state must be none or disable")
    number(config.get("frequency"), 40, 100)
    number(config.get("jaw_travel_m"), .001, .1)
    if set(config["motors"]) != set(MOTORS):
        raise ValueError("Expected M1 through M6")
    # Each motor can use any PCA9685 output, but two motors cannot share one.
    assigned_channels = set()
    for name in MOTORS:
        motor = config["motors"][name]
        if not isinstance(motor, dict):
            raise ValueError(f"Invalid motor calibration for {name}")
        channel = motor.get("channel")
        if type(channel) is not int or not 0 <= channel <= 15:
            raise ValueError(f"{name} channel must be an integer from 0 to 15")
        if channel in assigned_channels:
            raise ValueError(f"PCA9685 channel {channel} is assigned to more than one motor")
        assigned_channels.add(channel)
        if type(motor["direction"]) is not int or motor["direction"] not in (-1, 1):
            raise ValueError(f"Invalid mapping for {name}")
        low = number(motor["min"], 0 if name == "M6" else -360, 360)
        high = number(motor["max"], low, 100 if name == "M6" else 360)
        if low == high:
            raise ValueError(f"Empty travel for {name}")
        number(motor["home"], low, high)
        number(motor["zero"], low, high)
        number(motor["speed"], .01, 1000)
        number(motor["acceleration"], .01, 10000)
        axis = motor.get("axis")
        if (not isinstance(axis, (tuple, list)) or len(axis) != 3
                or any(type(component) not in (int, float) or not math.isfinite(component)
                       for component in axis)
                or not math.isclose(math.hypot(*axis), 1)):
            raise ValueError(f"Invalid axis for {name}")
        if not isinstance(motor.get("label"), str) or not motor["label"].strip():
            raise ValueError(f"Invalid label for {name}")
        pulses = motor.get("pwm_us")
        if pulses is not None:
            if not isinstance(pulses, (tuple, list)) or len(pulses) != 2:
                raise ValueError(f"{name} PWM calibration must be none or two pulse endpoints")
            pulse_low = number(pulses[0], 400, 3000)
            pulse_high = number(pulses[1], 400, 3000)
            if pulse_low >= pulse_high:
                raise ValueError(f"Invalid PWM endpoints for {name}")
    return config


def fingerprint(config):
    """Return the SHA-256 digest of the calibration using stable JSON key ordering."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def home(config):
    """Return the complete M1–M6 wire-coordinate home targets from the calibration."""
    return {name: config["motors"][name]["home"] for name in MOTORS}


def targets(values, config):
    """Validate and normalize a complete wire-coordinate move against the calibrated motor ranges.

    Require exactly six motor keys. Return a new mapping containing floats.
    """
    if not isinstance(values, dict) or set(values) != set(MOTORS):
        raise ValueError("A move requires exactly M1 through M6")
    return {name: number(values[name], motor["min"], motor["max"])
            for name, motor in config["motors"].items()}


def decode(raw, previous, config):
    """Parse a protocol message and enforce its version, increasing sequence and recognized command.

    For move commands, normalize every motor target and the speed percentage before returning the
    message.
    """
    message = json.loads(raw)
    if not isinstance(message, dict) or type(message.get("version")) is not int or message["version"] != VERSION:
        raise ValueError("Unsupported protocol version")
    # Reject replays and keep sequence numbers in the range that JSON peers can represent exactly.
    seq = message.get("seq")
    if type(seq) is not int or not previous < seq < 2**53:
        raise ValueError("Sequence must increase")
    command = message.get("command")
    if not isinstance(command, str) or command not in COMMANDS:
        raise ValueError("Unknown command")
    if command == "move":
        message["motors"] = targets(message.get("motors"), config)
        message["speed_percent"] = number(message.get("speed_percent"), 1, 100)
    return message
