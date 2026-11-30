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
- Select **Simulator** or **Real Robot** in the top bar. Simulator is the offline default. In Real Robot mode, connect, verify calibration and explicitly arm before sending targets. Rearm manually after disconnect or fault. Use **Exit** to close the client.
- The viewport opens in **Front** view. Use **Orbit**, **Pan**, the mouse wheel or the **Zoom in** and **Zoom out** magnifying glasses. The large plus zooms in and the small plus zooms out. **Reset** returns to Front view. Drag the divider to adjust the viewport width.
- Connection & Status is at the top of the left sidebar. Set the host and port there and click Connect. Right-click the panel for Arm, Disarm, and Reset Fault.
- Check any combination of Cube, Ball, Cylinder and Block to add one of each chosen shape. Uncheck a shape to remove it. Object changes can disarm synchronization and send no motor targets.
- The **Resolution** menu under **Viewport** offers six presets from Very Low to Very High. `ARM_RENDER_WIDTH` sets the closest startup preset. Under **Viewport**, choose **Floor color**, enable **Checkerboard floor**, and use **Square size** to select 100% through 10% of the original tile width in steps of 10%.

- On a touchscreen, touch anywhere on a motor or Speed slider and drag to adjust it. Each motor also has a numeric field and a reset button. In the default simulation calibration, M1 has a front-facing home at 0° and a range of −180° to +180°.

- Each slider shows its motion and units. M1 turns left or right, M2–M4 tilt up or down, and M5 twists clockwise (CW) or counterclockwise (CCW). Viewed from the gripper tip toward the wrist, moving M5 left turns it clockwise and moving it right turns it counterclockwise. M1–M5 use degrees (°). M6 uses percent open, with 0% closed and 100% open.

- Home, calibration, limits, speed, record/replay, run/pause and stop obey mode and safety restrictions. Actual motor positions are not measured by PCA9685.

## Troubleshooting and verification
If PyBullet installation fails, check the Python version and availability of wheels or build tools. If connection fails, check the host, port, firewall, authentication, and server status. The simulator can run offline. See VERIFICATION_CLIENT.md for results covering shape checkboxes, contacts, gripper behavior, synchronization safeguards, and rendering.
