# Learning: six servo motor motion

## Purpose

This learning project provides a small, standalone Python menu for commanding six positional servo motors connected through a PCA9685 board. It demonstrates two ways to set each motor:

1. **Absolute motion** sets a logical angle from `-180` through `180` degrees.
2. **Relative motion** adds a signed degree change to the last angle commanded by this program.

The logical range is mapped linearly to the servo controller's `0` through `180` degree range. This is a software mapping for learning; each physical servo and linkage must be calibrated before use. The initial remembered angle is `0` degrees, and starting the program does not move any servo.

## Files

- `config/.env-common` is the sole configuration source for the six channel assignments, motor calibration, PCA9685 address and frequency, and application settings. Both the main applications and this learning controller read it through the shared configuration loader.
- `learning/motor_motion.py` reads the shared configuration, displays the menu, validates commands, and sends ServoKit angle commands.

Set `BASE_ROTATION_CHANNEL`, `SHOULDER_CHANNEL`, `ELBOW_CHANNEL`, `WRIST_VERTICAL_CHANNEL`, `WRIST_ROTATION_CHANNEL`, and `GRIPPER_CHANNEL` only in `config/.env-common`; use distinct values from `0` to `15`. All six are controlled as angular servos in this learning example.

## Setup and run

From the repository root, install the hardware extra on the computer connected to the PCA9685 board:

```powershell
python -m pip install -e ".[hardware]"
python .\learning\motor_motion.py
```

The program asks whether to use absolute or relative motion, then asks for a motor and an angle or degree change. A relative move is rejected if the resulting logical angle would leave `-180..180`. The menu repeats until `Q` is selected.

## Servo and hardware notes

The script uses Adafruit ServoKit and reads the PCA9685 address and frequency from `config/.env-common`. Confirm those settings and actual servo specifications before operation. Servo pulse endpoints and mechanical travel vary; configure/calibrate them for the hardware before use. The requested logical range can map to the full `0..180` servo range, so test with the mechanism unloaded and physically supported. Power servos from a suitable external supply, connect its ground to the controller ground, and do not power them from a Raspberry Pi GPIO pin.

The program remembers commanded targets only for its current run. It has no position sensor or knowledge of the servo's actual starting position. No movement is performed until a valid command is submitted.
