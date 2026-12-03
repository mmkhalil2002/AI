"""Interactive absolute and relative control for six PCA9685 servo motors."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


# These are logical arm angles; the servo command is mapped separately to 0..180.
MIN_ANGLE = -180.0
MAX_ANGLE = 180.0
# Each tuple connects the learning-menu key and label to the shared JSON motor ID.
MOTORS = (
    ("base", "Base rotation", "M1"),
    ("shoulder", "Shoulder", "M2"),
    ("elbow", "Elbow", "M3"),
    ("wrist_vertical", "Wrist vertical", "M4"),
    ("wrist_rotation", "Wrist rotation", "M5"),
    ("gripper", "Gripper", "M6"),
)


# FUNCTION HEADER — load_motor_config
# Read the motor configuration from the single shared .env source so the
# learning controller and main app use the same names, channels, and calibration.
def load_motor_config() -> dict[str, Any]:
    """Load the motor calibration and deployment settings from config/.env-common."""
    # Add the repository's Python source directory so this script can use the
    # same public config loader as the client and server.
    import sys
    source_dir = str(Path(__file__).resolve().parents[1] / "python")
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    from robotic_arm.protocol import load_config

    # load_config reads config/.env-common (or its ROBOT_ENV_PATH override),
    # validates unique channels and calibration values, and returns a mapping.
    return load_config()


class MotorController:
    """Track commanded logical angles and translate them to ServoKit angles."""

    # FUNCTION HEADER — MotorController.__init__
    # Store the hardware driver and channel assignments, then initialize a
    # software record of the last commanded logical angle for each motor.
    # Starting values are references for relative moves, not sensor readings.
    def __init__(self, kit: Any, channels: dict[str, int]) -> None:
        # Keep the ServoKit controller and the motor-to-channel mapping together.
        self.kit = kit
        self.channels = channels
        # This is a software starting reference, not a measured servo position.
        self.last_angles = {motor_key: 0.0 for motor_key, _label, _motor_id in MOTORS}

    # FUNCTION HEADER — MotorController._validate_angle
    # Convert a supplied value to float and require a finite angle in the
    # project's inclusive -180..180 logical range. Invalid input raises a
    # readable ValueError before any servo command is written.
    @staticmethod
    def _validate_angle(angle: float) -> float:
        # Reject NaN/infinity as well as values outside the documented range.
        angle = float(angle)
        if not math.isfinite(angle) or not MIN_ANGLE <= angle <= MAX_ANGLE:
            raise ValueError("Angle must be a finite value from -180 to 180 degrees")
        return angle

    # FUNCTION HEADER — MotorController._write
    # Validate a motor target, translate the logical angle to ServoKit's
    # 0..180 scale, write it to the configured channel, and update the saved
    # target only after the hardware write returns successfully.
    def _write(self, motor: str, target: float) -> float:
        # Validate both the motor name and target before addressing hardware.
        if motor not in self.channels:
            raise ValueError(f"Unknown motor: {motor}")
        target = self._validate_angle(target)
        # Convert [-180, 180] to [0, 180]: -180->0, 0->90, 180->180.
        servo_angle = (target - MIN_ANGLE) / (MAX_ANGLE - MIN_ANGLE) * 180.0
        # This is the first hardware write; startup and validation do not move it.
        self.kit.servo[self.channels[motor]].angle = servo_angle
        # Record only after the servo command succeeds so relative motion uses
        # the latest successfully requested position.
        self.last_angles[motor] = target
        return target

    # FUNCTION HEADER — MotorController.move_absolute
    # Send an absolute logical angle for one motor. The new value becomes that
    # motor's reference for any following relative command in this run.
    def move_absolute(self, motor: str, angle: float) -> float:
        """Command an absolute logical angle in the -180..180 range."""
        # Absolute commands replace the remembered target for this motor.
        return self._write(motor, angle)

    # FUNCTION HEADER — MotorController.move_relative
    # Add a signed degree delta to the last successfully commanded logical
    # angle for the selected motor. Reject a result outside -180..180 rather
    # than silently clipping the requested movement.
    def move_relative(self, motor: str, delta: float) -> float:
        """Add a degree delta to the motor's latest successfully commanded angle."""
        # Check the motor first so an invalid key gives a clear controller error.
        if motor not in self.last_angles:
            raise ValueError(f"Unknown motor: {motor}")
        # A relative delta may be negative, but it must still be finite.
        delta = float(delta)
        if not math.isfinite(delta):
            raise ValueError("Degree change must be a finite number")
        # _write checks the resulting target against the logical travel limits.
        return self._write(motor, self.last_angles[motor] + delta)


# FUNCTION HEADER — _read_number
# Prompt for a numeric value and reject malformed, NaN, or infinite input.
# Returning a finite float keeps the menu's command handling predictable.
def _read_number(prompt: str) -> float:
    # Read text rather than using input parsing helpers so malformed entries
    # can be reported without exiting the interactive menu.
    raw = input(prompt).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError("Enter a numeric degree value") from exc
    if not math.isfinite(value):
        raise ValueError("Enter a finite degree value")
    return value


# FUNCTION HEADER — _choose_motor
# Display the six human-readable motor names and translate a valid menu number
# to an internal motor key. Return None for an invalid choice or a request to
# go back, allowing the caller to keep the main menu loop alive.
def _choose_motor() -> str | None:
    # Show stable numbered choices; return None for invalid input or back-out.
    print("\nSelect a motor:")
    for index, (_key, label, _motor_id) in enumerate(MOTORS, 1):
        print(f"  {index}. {label}")
    print("  Q. Back to motion menu")
    choice = input("Motor: ").strip().lower()
    if choice == "q":
        return None
    if not choice.isdigit() or not 1 <= int(choice) <= len(MOTORS):
        print("Choose one of the listed motor numbers.")
        return None
    # Convert the user's one-based menu number to the tuple's zero-based index.
    return MOTORS[int(choice) - 1][0]


# FUNCTION HEADER — _build_kit
# Import Adafruit ServoKit only when hardware control is requested, then create
# a PCA9685 controller using the shared env file's board address and frequency.
# This constructs the driver but leaves angle writes to explicit commands.
def _build_kit(config: dict[str, Any]) -> Any:
    # Import the hardware driver lazily so the rest of this file remains easy
    # to read and import; only the actual run needs ServoKit installed.
    try:
        from adafruit_servokit import ServoKit
    except ImportError as exc:
        raise RuntimeError(
            'ServoKit is missing. Install the hardware extra with: python -m pip install -e ".[hardware]"'
        ) from exc
    # Use the same hardware settings as the main application; initialization
    # does not assign a target angle to any servo.
    return ServoKit(channels=16, address=config["address"], frequency=int(config["frequency"]))


# FUNCTION HEADER — run_menu
# Run the interactive interface. Each iteration asks for absolute or relative
# motion, then a motor and numeric value; invalid commands are reported and
# the loop continues, while Q exits without issuing an extra movement.
def run_menu(controller: MotorController) -> None:
    """Prompt for absolute/relative mode, motor, and value until the user quits."""
    # Repeat the top-level menu after each command so multiple motors can be
    # controlled during one session while retaining their last targets.
    while True:
        print("\nSix servo motor motion")
        print("  1. Absolute angle (-180..180)")
        print("  2. Relative change from latest commanded angle")
        print("  Q. Quit")
        mode = input("Choose motion type: ").strip().lower()
        if mode == "q":
            return
        if mode not in {"1", "2"}:
            print("Choose 1, 2, or Q.")
            continue

        # The user selects the motor after choosing the kind of motion.
        motor = _choose_motor()
        if motor is None:
            continue
        label = dict((key, name) for key, name, _motor_id in MOTORS)[motor]
        prompt = "Absolute angle in degrees: " if mode == "1" else "Relative degree change (+/-): "
        # Handle invalid values as a rejected command and continue the menu.
        try:
            value = _read_number(prompt)
            target = (
                controller.move_absolute(motor, value)
                if mode == "1"
                else controller.move_relative(motor, value)
            )
        except ValueError as exc:
            print(f"Command rejected: {exc}")
            continue
        # Display both coordinate systems to make the logical-to-servo mapping
        # visible while learning how the controller interprets the input.
        servo_angle = (target + 180.0) / 2.0
        print(f"{label} commanded to logical {target:g} degrees (ServoKit {servo_angle:g} degrees).")


# FUNCTION HEADER — main
# Load and validate channel configuration, initialize ServoKit, and start the
# menu. Convert setup failures to a concise message and return a process status
# code so the script can be launched directly from a terminal.
def main() -> int:
    # Load and validate configuration before opening the servo controller.
    try:
        config = load_motor_config()
        # Map the shared motor IDs into the menu's human-friendly keys.
        channels = {key: config["motors"][motor_id]["channel"]
                    for key, _label, motor_id in MOTORS}
        # ServoKit initializes only after config validation; the menu writes an
        # angle only after a valid motion command is entered.
        controller = MotorController(_build_kit(config), channels)
        run_menu(controller)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Unable to start motor motion: {exc}")
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nExiting motor motion menu.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
