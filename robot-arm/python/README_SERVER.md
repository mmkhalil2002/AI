# Raspberry Pi 5 server on Ubuntu 24.04

For installation, updates, launch, the Ubuntu systemd service, and uninstall instructions, see the [installation guide](../md/install.md).

See [Object tracking](robotic_arm/README_OBJECT_TRACKING.md) for USB calibration and WebSocket observations. The included profiles support camera commissioning in mock mode. Physical output remains blocked while verified model geometry is pending.

The shared `config/.env-common` defaults to mock and `127.0.0.1:8765`. It is the single source for named motor channels, travel limits, directions, axes, home/zero positions, speed/acceleration limits, PWM endpoints, PCA9685 address/frequency, and all other non-secret settings. For remote operation set `SERVER_HOST` and `SERVER_BIND` in the shared file and restrict access with the host firewall. Use `ROBOT_ENV_PATH` for an alternate absolute file path. Configure `ARM_TOKEN` and optional TLS values as described in the installation guide.

The protocol authenticates a single controlling WebSocket with an Authorization Bearer header. Commands carry `version: 1`, increasing positive `seq` values and a `command`. Commands include `hello`, `status`, `heartbeat`, `arm`, `disarm`, `move`, `stop`, `emergency_stop` and `reset`. An arm request supplies the `calibration` fingerprint and the `motion_digest` returned by `hello`. The hardware backend also requires `initial_pose_confirmed: true`. Every move includes all six targets and `speed_percent` from 1 through 100. Acknowledgments report acceptance, server state, accepted targets, applied PWM or mock positions, and measured-position availability. The watchdog faults and disables output when heartbeats or valid commands stop.

## Hardware commissioning

Use a PCA9685 at the address set by `PCA9685_ADDRESS` in `config/.env-common` (default 64 decimal, or 0x40). Assign every motor a distinct channel from CH0 through CH15 in that same file; the current CH0–CH5 sequence is only an editable sample default, not a confirmed wiring assignment. Set the shared board frequency with `PCA9685_FREQUENCY`. Verify the board pinout, then connect Raspberry Pi physical pins 1 (3.3 V), 3 (SDA), 5 (SCL) and 6 (GND) to VCC, SDA, SCL and GND, respectively. The servos use an independently regulated and fused V+ supply with common ground. Verify I2C bus and permissions with `i2cdetect -l` and confirm the address on the selected bus.

Confirm PWM compatibility, safe travel, direction, pulse-width endpoints, starting pose, supply capacity, and the safe response when PWM is disabled. Support the arm against a fall and provide a physical emergency stop. Commission individual unloaded actuators before coordinated operation. The software backend currently implements PWM disable as the safe state. Hardware that requires braking or powered holding needs a validated backend for that stop behavior.

After commissioning, update the `CALIBRATION_ID`, each named motor's `*_PWM_US` pair, `CALIBRATION_SAFE_STATE=disable`, `HARDWARE_CALIBRATION_VERIFIED=true`, and (when ready to enable hardware mode) `SERVER_DEFAULT_MODE=hardware` in `config/.env-common`. A `*_PWM_US` value is written as two verified microsecond endpoints separated by a comma, for example `900,2100`; keep it `none` until measured. The baseline values cannot enable physical output. The client requires confirmation that the physical arm is at the configured home pose before hardware arming.

For I2C errors, check interface enablement, permissions, wiring and address before manually resetting the fault. For connection errors, check bind address, firewall, TLS and secret. For arming errors, compare the loaded configuration on both machines and verify the server state.

The driver uses ServoKit and Adafruit Motor's fractional pulse interface. [ServoKit API](https://docs.circuitpython.org/projects/servokit/en/stable/api.html), [Adafruit Motor servo implementation](https://docs.circuitpython.org/projects/motor/en/3.4.10/_modules/adafruit_motor/servo.html).
