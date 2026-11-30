"""Canonical library angles and backwards-compatible protocol coordinates."""
from .protocol import MOTORS, number
from .settings import SIGNS


def wire_angle(name, angle, calibration):
    """Convert an M1–M5 canonical angle in degrees into its calibrated wire target.

    Apply the per-joint sign and zero offset. Validate mechanical travel separately with targets.
    """
    if name not in SIGNS:
        raise ValueError("Use an M1–M5 joint ID")
    # The offset establishes wire zero, while the sign sets the direction of increasing public angles.
    return calibration["motors"][name]["zero"] + SIGNS[name] * number(angle, -360, 360)


def canonical(position, calibration):
    """Convert complete wire targets to canonical angles and gripper closure percentage.

    Reverse the calibration offsets and signs, then convert M6 from percentage open to percentage
    closed.
    """
    return {**{name: SIGNS[name] * (position[name] - calibration["motors"][name]["zero"])
               for name in MOTORS[:5]}, "M6": 100 - position["M6"]}
