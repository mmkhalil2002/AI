"""Simple learning menu for absolute and relative six-servo movement."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any


class MotorController:
    """Translate menu angles into ServoKit commands and remember targets."""

    # FUNCTION HEADER: initialize the learning controller.
    # Keep the shared motor settings beside the driver. Starting at zero is only
    # a software reference for relative moves; it is not measured servo feedback.
    def __init__(self, kit: Any, motors: dict[str, dict[str, Any]]) -> None:
        self.kit = kit
        self.motors = motors
        self.last_angles = {motor_id: 0.0 for motor_id in motors}

    # FUNCTION HEADER: command one absolute logical angle.
    # This is the only method that writes to the servo, so all angle checks and
    # relative moves use the same safe path.
    def move_absolute(self, motor_id: str, angle: float) -> float:
        if motor_id not in self.motors:
            raise ValueError(f"Unknown motor: {motor_id}")

        angle = float(angle)
        if not math.isfinite(angle) or not -180 <= angle <= 180:
            raise ValueError("Angle must be a finite value from -180 to 180 degrees")

        # ServoKit expects a 0..180 degree command, while this learning menu
        # accepts a logical angle centered around zero (-180..180). Add 180 to
        # shift that range to 0..360, then divide by two to scale it to 0..180:
        # logical -180 -> ServoKit 0, logical 0 -> ServoKit 90, logical 180 -> 180.
        # This is a simple linear teaching map; real linkages need calibration.
        servo_angle = (angle + 180) / 2

        # Look up this motor's PCA9685 output channel from the shared
        # configuration. The channel is not hard-coded in this Python file.
        channel = self.motors[motor_id]["channel"]

        # `servo` and its `.angle` property come from Adafruit's ServoKit
        # hardware library (`adafruit_servokit`). Setting `.angle` asks that
        # library to convert the degrees to PWM and send the signal to the servo.
        self.kit.servo[channel].angle = servo_angle
        # Save only after the hardware accepts the command; relative movement
        # starts from the latest successful target, not an assumed sensor value.
        self.last_angles[motor_id] = angle
        return angle

    # FUNCTION HEADER: command a relative degree change from the latest target.
    # Reuse move_absolute so relative moves get the same range checks and write.
    def move_relative(self, motor_id: str, change: float) -> float:
        if motor_id not in self.last_angles:
            raise ValueError(f"Unknown motor: {motor_id}")

        change = float(change)
        if not math.isfinite(change):
            raise ValueError("Degree change must be a finite number")
        return self.move_absolute(motor_id, self.last_angles[motor_id] + change)


# FUNCTION HEADER: read and validate one number entered at a prompt.
# Reject invalid input here so it can be reported without ending the menu.
def read_number(prompt: str) -> float:
    try:
        value = float(input(prompt).strip())
    except ValueError as exc:
        raise ValueError("Enter a numeric degree value") from exc
    if not math.isfinite(value):
        raise ValueError("Enter a finite degree value")
    return value


# FUNCTION HEADER: show the six motors and return the chosen internal ID.
def choose_motor(motors: dict[str, dict[str, Any]]) -> str | None:
    print("\nSelect a motor:")
    motor_ids = list(motors)
    for number, motor_id in enumerate(motor_ids, start=1):
        print(f"  {number}. {motors[motor_id]['label']}")
    print("  Q. Back")

    choice = input("Motor: ").strip().lower()
    if choice == "q":
        return None
    if not choice.isdigit() or not 1 <= int(choice) <= len(motor_ids):
        print("Choose one of the listed motor numbers.")
        return None
    # Menu choices start at one; the list positions start at zero.
    return motor_ids[int(choice) - 1]


# FUNCTION HEADER: build the PCA9685 driver using shared board settings.
# Import ServoKit only when this hardware program runs, not when its code loads.
def build_kit(config: dict[str, Any]) -> Any:
    try:
        # ServoKit is the Adafruit CircuitPython hardware-library class that
        # provides the PCA9685 servo channels and their `.angle` properties.
        from adafruit_servokit import ServoKit
    except ImportError as exc:
        raise RuntimeError(
            'ServoKit is missing. Install the hardware extra with: python -m pip install -e ".[hardware]"'
        ) from exc
    return ServoKit(
        channels=16,
        address=config["address"],
        frequency=int(config["frequency"]),
    )


# FUNCTION HEADER: repeat the menu until the user quits.
# Absolute mode sets a target; relative mode adds to the motor's last target.
def run_menu(controller: MotorController) -> None:
    while True:
        print("\nSix servo motor motion")
        print("  1. Absolute angle (-180..180)")
        print("  2. Relative change from latest commanded angle")
        print("  Q. Quit")
        mode = input("Choose motion type: ").strip().lower()
        if mode == "q":
            return
        if mode not in ("1", "2"):
            print("Choose 1, 2, or Q.")
            continue

        motor_id = choose_motor(controller.motors)
        if motor_id is None:
            continue
        label = controller.motors[motor_id]["label"]
        prompt = "Absolute angle in degrees: " if mode == "1" else "Relative degree change (+/-): "
        try:
            value = read_number(prompt)
            if mode == "1":
                target = controller.move_absolute(motor_id, value)
            else:
                target = controller.move_relative(motor_id, value)
        except ValueError as exc:
            print(f"Command rejected: {exc}")
            continue

        # Show the conversion so the logical angle and servo angle are clear.
        print(
            f"{label} commanded to {target:g} logical degrees "
            f"(ServoKit target: {(target + 180) / 2:g} degrees)."
        )


# FUNCTION HEADER: load shared settings, initialize hardware, and run the menu.
# The common loader is the sole source for channels, calibration, address,
# frequency, and all other configuration values.
def main() -> int:
    source_dir = str(Path(__file__).resolve().parents[1] / "python")
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)

    try:
        from robotic_arm.protocol import load_config

        config = load_config()
        run_menu(MotorController(build_kit(config), config["motors"]))
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        print(f"Unable to start motor motion: {exc}")
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nExiting motor motion menu.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
