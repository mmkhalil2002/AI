"""Shared protocol, limits and configuration."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = 1
MOTORS = tuple(f"M{i}" for i in range(1, 7))
COMMANDS = {"hello", "arm", "disarm", "move", "stop", "emergency_stop",
            "heartbeat", "status", "reset"}


def number(value, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"Expected a finite number between {low} and {high}")
    return float(value)


def load_config(path=ROOT / "config/motor_config.json"):
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8")))


def validate_config(config):
    if not isinstance(config, dict) or not isinstance(config.get("motors"), dict):
        raise ValueError("Motor calibration must be a JSON object with a motors map")
    for field in ("model", "calibration"):
        if not isinstance(config.get(field), str) or not config[field].strip():
            raise ValueError(f"Missing calibration {field}")
    if type(config.get("address")) is not int or not 0x40 <= config["address"] <= 0x7F:
        raise ValueError("Calibration requires a valid PCA9685 address")
    if set(config["motors"]) != set(MOTORS):
        raise ValueError("Expected M1 through M6")
    for channel, name in enumerate(MOTORS):
        motor = config["motors"][name]
        if (type(motor["channel"]) is not int or motor["channel"] != channel
                or type(motor["direction"]) is not int or motor["direction"] not in (-1, 1)):
            raise ValueError(f"Invalid mapping for {name}")
        low = number(motor["min"], 0 if name == "M6" else -360, 360)
        high = number(motor["max"], low, 100 if name == "M6" else 360)
        if low == high:
            raise ValueError(f"Empty travel for {name}")
        number(motor["home"], low, high)
        number(motor["zero"], low, high)
        number(motor["speed"], .01, 1000)
        number(motor["acceleration"], .01, 10000)
        if len(motor["axis"]) != 3 or not math.isclose(math.hypot(*motor["axis"]), 1):
            raise ValueError(f"Invalid axis for {name}")
    number(config["jaw_travel_m"], .001, .1)
    return config


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def home(config):
    return {name: config["motors"][name]["home"] for name in MOTORS}


def targets(values, config):
    if not isinstance(values, dict) or set(values) != set(MOTORS):
        raise ValueError("A move requires exactly M1 through M6")
    return {name: number(values[name], motor["min"], motor["max"])
            for name, motor in config["motors"].items()}


def decode(raw, previous, config):
    message = json.loads(raw)
    if not isinstance(message, dict) or type(message.get("version")) is not int or message["version"] != VERSION:
        raise ValueError("Unsupported protocol version")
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
