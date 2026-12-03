# Configuration and scripts

This directory contains the shared system settings and the scripts used to set up, start, and remove the application environments. Configure the system in [`.env-common`](.env-common); the Python applications and learning controller read that file through the shared configuration loader.

## Scripts

| Script | Purpose |
| --- | --- |
| `install-windows.bat` | Installs the Windows client runtime and creates its desktop shortcut. |
| `install-ubuntu.sh` | Installs the Ubuntu server runtime in a dedicated virtual environment. |
| `uninstall-windows.bat` | Removes the client virtual environment and its application shortcut. |
| `uninstall-ubuntu.sh` | Removes the server virtual environment. It leaves system packages and project files in place. |
| `init-client-windows.bat` | Creates or updates the Windows client environment and installs its runtime requirements. |
| `init-server-ubuntu.sh` | Creates or updates the Ubuntu server environment and installs its runtime requirements. |
| `run-client-windows.bat` | Starts the Windows client, initializing its environment if needed. |
| `run-server-ubuntu.sh` | Starts the Ubuntu server, initializing its environment if needed. |

The install and initialization scripts install runtime dependencies only. They do not uninstall packages from system Python or another environment. See [`../md/install.md`](../md/install.md) for install and uninstall commands and environment path overrides.

## Configure the shared environment

1. Open `.env-common` in a text editor. Keep one blank line between settings and leave each explanatory comment above its setting.
2. Set `SERVER_HOST` to the server address the client will connect to. Set `SERVER_BIND` to the server's listening interface and `SERVER_PORT` to the matching TCP port. The supplied loopback addresses are local-only defaults.
3. Set each named `*_CHANNEL` variable to the PCA9685 output connected to that motor. Channel values must be distinct integers from 0 through 15. The current 0–5 assignments are examples; verify the board wiring.
4. Review each motor's `*_MIN_*`, `*_MAX_*`, `*_HOME_*`, `*_ZERO_*`, `*_DIRECTION`, `*_SPEED`, `*_ACCELERATION`, and `*_AXIS` settings. The comments in `.env-common` describe their units and meanings. The supplied travel and motion values are simulation examples, not physical servo calibration.
5. Keep each `*_PWM_US=none` until the servo's safe pulse endpoints have been measured. For a commissioned servo, replace `none` with its verified minimum and maximum pulse widths in microseconds, separated by a comma, for example `900,2100`.
6. Set `PCA9685_ADDRESS` and `PCA9685_FREQUENCY` to match the controller and servos. `PCA9685_ADDRESS=64` means hexadecimal address `0x40`.
7. Keep `SERVER_DEFAULT_MODE=mock` and `HARDWARE_CALIBRATION_VERIFIED=false` until the physical system has been inspected and calibrated. Do not enable hardware mode based only on the sample values.

The learning controller uses a simple logical-angle conversion. Its requested angle range does not replace the per-servo travel limits or physical calibration.

## Secrets and alternate configuration

Do not store credentials in `.env-common`. Set `ARM_TOKEN` in the process environment on both client and server. Set TLS certificate and key paths in the process environment when using TLS. To load another complete shared environment file, set `ROBOT_ENV_PATH` to its absolute path before starting the program; the override should contain deployment settings and motor calibration together.

## Typical commands

From the repository root:

```bat
config\install-windows.bat
```

```sh
sh config/install-ubuntu.sh
```

After editing `.env-common`, start the client with `config\run-client-windows.bat` or the server with `sh config/run-server-ubuntu.sh`. The server requires `ARM_TOKEN` to be set in its process environment.
