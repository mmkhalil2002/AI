# Client README — Windows 11

See the [client specification](AGENTS_CLIENT.md) and [shared library guide](../README_LIBRARY.md).

## Installation
Install Python 3.11. From the project root in PowerShell:

```powershell
.\config\init-client-windows.bat
```

The initializer installs the shared package and dependencies from `requirements-client.txt` in an environment outside the checkout.

## Configuration and launch
Both apps read the repository’s shared `python/.env` via `robotic_arm`. Configure `SERVER_HOST` and `SERVER_PORT` there, and set `ARM_TOKEN` in the process environment. Use `ROBOT_ENV_PATH` for an alternate absolute configuration path. Joint mapping and limits come from `config/motor_config.json` or the file selected by `ARM_CONFIG`. From the root:

```powershell
.\config\run-client-windows.bat
```

## GUI and operation
- Hover over a button to see a short description of its current action.
- Each slider shows its motion and units. M1 turns left or right, M2–M4 tilt up or down, and M5 twists clockwise (CW) or counterclockwise (CCW). Viewed from the gripper tip toward the wrist, moving M5 left turns it clockwise and moving it right turns it counterclockwise. M1–M5 use degrees (°). M6 uses percent open, with 0% closed and 100% open.
- Simulator Only: offline default. Use M1–M5 degree controls and M6 percent-open gripper control.
- Simulator + Robot: connect, verify calibration and explicitly arm; send complete six-motor targets. Disarm on disconnect or fault; manually rearm.
- Orbit, Pan, Zoom, Front, Side, Top and Reset control the right-side 3D viewport. All motor and object controls stay on the left.
- Connection & Status is at the top of the left sidebar. Set the host and port there and click Connect. Right-click the panel for Arm, Disarm, and Reset Fault.
- Check any combination of Cube, Ball, Cylinder and Block to add one of each chosen shape. Uncheck a shape to remove it. Object changes can disarm synchronization and send no motor targets.
- The viewport renders a sharper frame after motion settles. `ARM_RENDER_WIDTH` caps the settled render at 1600 pixels wide by default. The renderer can use up to twice the displayed width and scales down to smooth edges.
- Home, calibration, limits, speed, record/replay, run/pause and stop obey mode and safety restrictions. Actual motor positions are not measured by PCA9685.

## Troubleshooting and verification
If PyBullet installation fails, check the Python version and availability of wheels or build tools. If connection fails, check the host, port, firewall, authentication, and server status. The simulator can run offline. See VERIFICATION_CLIENT.md for results covering shape checkboxes, contacts, gripper behavior, synchronization safeguards, and rendering.
