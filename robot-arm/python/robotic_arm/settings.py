"""Typed deployment configuration shared by both applications."""
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv.parser import parse_stream

from .protocol import MOTORS, VERSION, number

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

    def initial_targets(self, calibration):
        return {**{name: calibration["motors"][name]["zero"] + SIGNS[name] * angle
                   for name, angle in zip(MOTORS[:5], self.angles)}, "M6": 100 - self.closure}

    def digest(self, calibration):
        payload = [VERSION, SIGNS, self.angles, self.closure, self.speed, self.address, calibration]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_settings(path=None) -> Settings:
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
    if "ARM_TOKEN" in values:
        raise ValueError("Supply ARM_TOKEN through the process environment, outside the shared .env")

    def required(key):
        value = values.get(key)
        if not value or not value.strip():
            raise ValueError(f"Missing {key} in {location}")
        return value.strip()

    def choice(key, choices):
        value = required(key).lower()
        if value not in choices:
            raise ValueError(f"{key} must be one of {', '.join(choices)}")
        return value

    def bounded(key, low, high):
        try:
            return number(float(required(key)), low, high)
        except ValueError as exc:
            raise ValueError(f"{key} must be a finite number between {low} and {high}") from exc

    if required("ROBOT_CONFIG_VERSION") != str(VERSION):
        raise ValueError("Unsupported ROBOT_CONFIG_VERSION")
    if choice("INTEGRITY_CHECK", ("true", "false")) != "true":
        raise ValueError("INTEGRITY_CHECK must be true")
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
                    choice("HARDWARE_CALIBRATION_VERIFIED", ("true", "false")) == "true")
