# Shared configuration

Configure the client, server, shared Python library, and learning controller through [`.env-common`](.env-common). It is the single source for non-secret deployment settings, named motor channels, motor calibration, and PCA9685 settings. The Python programs read it through the same configuration loader.

The install, update, run, and uninstall scripts in this directory are documented in one place: [`../md/install.md`](../md/install.md). Use that guide for platform commands and the Ubuntu `systemctl` service.

## Configure the system

`GAMING_MODE=false` starts the client in normal simulator mode. Set it to `true` only if the pickup-game setup should open automatically at client startup. The Game button can start a game at any time.

1. Edit `.env-common` with a text editor. Keep one blank line between settings and keep each explanatory comment above its setting.
2. Set `SERVER_HOST` to the address that clients use to reach the server. Set `SERVER_BIND` to the server's listening interface and `SERVER_PORT` to the same TCP port on both hosts. The supplied loopback addresses are local-only defaults.
3. Assign `BASE_ROTATION_CHANNEL`, `SHOULDER_CHANNEL`, `ELBOW_CHANNEL`, `WRIST_VERTICAL_CHANNEL`, `WRIST_ROTATION_CHANNEL`, and `GRIPPER_CHANNEL` to the PCA9685 outputs wired to each servo. Use distinct integers from 0 through 15; the current 0–5 values are examples.
4. Review the named motor calibration settings: axis, minimum and maximum travel, home and zero positions, direction, speed, acceleration, and PWM endpoints. Comments in `.env-common` explain each variable and its units. Supplied travel and motion values are simulation examples, not physical calibration.
5. Keep each `*_PWM_US=none` until the servo's safe pulse endpoints are measured. After commissioning, set the verified minimum and maximum pulse widths in microseconds, separated by a comma, such as `900,2100`.
6. Set `PCA9685_ADDRESS` and `PCA9685_FREQUENCY` to match the controller and servos. Address `64` is hexadecimal `0x40`.
7. Leave `SERVER_DEFAULT_MODE=mock` and `HARDWARE_CALIBRATION_VERIFIED=false` until the physical system has been inspected and calibrated. Sample values do not authorize hardware motion.

## Secrets and alternate configuration

Do not place credentials in `.env-common`. The Ubuntu system service reads `ARM_TOKEN` from the protected `~/.config/robot-arm/server.env` file described in the install guide. For manual client/server launches, provide `ARM_TOKEN` through the process environment. Keep TLS certificate and key paths outside `.env-common` as well.

To load another complete configuration file, set `ROBOT_ENV_PATH` to its absolute path before launching an application. The alternate file should contain deployment settings and motor calibration together.

The learning controller's simple logical-angle conversion does not replace the per-servo travel limits or physical calibration.
