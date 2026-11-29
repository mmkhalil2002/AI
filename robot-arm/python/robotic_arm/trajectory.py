"""Bounded motion and versioned recording data."""
import json
import math
from pathlib import Path

from .protocol import MOTORS, fingerprint, number, targets


class Motion:
    def __init__(self, config, position):
        self.config = config
        self.position = dict(position)
        self.velocity = dict.fromkeys(MOTORS, 0.0)

    def advance(self, goal, speed, elapsed):
        dt = max(0, min(elapsed, .05))
        for name in MOTORS:
            motor = self.config["motors"][name]
            position = self.position[name]
            velocity = self.velocity[name]
            error = goal[name] - position
            acceleration = motor["acceleration"]
            maximum = motor["speed"] * speed / 100
            change = acceleration * dt
            # Leave room for the next step and the remaining braking distance.
            braking_speed = math.sqrt(change ** 2 + 2 * acceleration * abs(error)) - change
            desired = math.copysign(min(maximum, braking_speed), error)
            velocity += max(-change, min(change, desired - velocity))
            value = position + velocity * dt
            bounded = max(motor["min"], min(motor["max"], value))
            self.position[name] = bounded
            self.velocity[name] = velocity if value == bounded else 0.0
        return dict(self.position)


def save_recording(path, config, frames):
    payload = {"version": 1, "model": config["model"],
               "calibration": fingerprint(config), "frames": frames}
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def load_recording(path, config):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(payload, dict) or type(payload.get("version")) is not int or payload["version"] != 1
            or payload.get("model") != config["model"]
            or payload.get("calibration") != fingerprint(config)):
        raise ValueError("Incompatible recording model or calibration")
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Recording has no frames")
    previous = -1
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError("Invalid recording frame")
        timestamp = number(frame.get("time"), 0, 86400)
        if timestamp <= previous:
            raise ValueError("Frame timestamps must increase")
        previous = timestamp
        targets(frame.get("motors"), config)
        number(frame.get("speed"), 1, 100)
    return frames
