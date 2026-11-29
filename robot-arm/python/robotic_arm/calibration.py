"""Canonical library angles and backwards-compatible protocol coordinates."""
from .protocol import MOTORS, number
from .settings import SIGNS


def wire_angle(name, angle, calibration):
    if name not in SIGNS:
        raise ValueError("Use an M1–M5 joint ID")
    return calibration["motors"][name]["zero"] + SIGNS[name] * number(angle, -360, 360)


def canonical(position, calibration):
    return {**{name: SIGNS[name] * (position[name] - calibration["motors"][name]["zero"])
               for name in MOTORS[:5]}, "M6": 100 - position["M6"]}
