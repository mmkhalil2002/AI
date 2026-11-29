# Windows 11 client

From any working directory in PowerShell, launch the client with:

```powershell
& 'C:\path\to\robot-arm\config\run-client-windows.bat'
```

The run script initializes the environment on first launch. To set it up without launching the app, run `config\init-client-windows.bat` from any directory. It selects Python 3.11 or 3.12 and installs `requirements-client.txt` under `%LOCALAPPDATA%\robot-arm\client-env-py311` or `client-env-py312`. Set `ARM_CLIENT_ENV` to choose a different environment path, or set `ARM_PYTHON` (or pass its executable path as the init script's first argument) to select Python. The pinned PyBullet release is distributed as source for Windows. Install Visual Studio C++ Build Tools if pip must compile it. [PyBullet release files](https://pypi.org/project/pybullet/3.2.7/#files).

The app starts in **Simulator Only**. Drag the viewport to orbit, use the wheel to zoom, or pick a camera tool. Use the sliders, numeric inputs and individual reset controls to set targets. The Motor Angles panel displays target and simulated angles. The embedded PyBullet model follows the arm pictured in the wiring diagrams and uses approximate dimensions.

Hover over a button to see what its current action does.

`ARM_FPS` sets the update target. `ARM_RENDER_WIDTH` caps the viewport render width in pixels (default 1600). The viewport uses a lighter render during movement. Once the scene settles, it renders at up to twice the display width, within that cap, then scales down to smooth edges.

The **Motor Controls** sliders show the motion and units. M1 turns left or right. M2–M4 tilt up or down. M5 twists clockwise (CW) or counterclockwise (CCW). Viewed from the gripper tip toward the wrist, moving the M5 slider left decreases the angle and turns it clockwise, and moving it right increases the angle and turns it counterclockwise. M1–M5 use degrees (°). M6 uses percent open, with 0% closed and 100% open.

In **Objects (Simulator)**, check a shape to add one instance and uncheck it to remove it. Multiple shapes can be present at once. Grasping uses a limited fixed constraint after both jaws contact the same object during closure. Opening releases it. Simulated contacts are shown in **Connection & Status** at the top of the sidebar.

Both apps read `python/.env` through the shared `robotic_arm` library. Edit `SERVER_HOST` and `SERVER_PORT` there or use the connection panel. Set `ARM_TOKEN` in the process environment. Use `ARM_SCHEME=wss` for a TLS server with a trusted certificate. Set `ROBOT_ENV_PATH` for an alternate absolute shared file path and `ARM_CONFIG` for commissioned motor calibration. The peers must match on motion defaults and calibration.

Select **Simulator + Robot**. With `AUTO_SYNC=true` and a token set, the client starts the connection and checks the peer configuration. Use **Connect** for a manual connection. Right-click **Connection & Status** and choose **Arm**, then click **Run**. The same menu provides **Disarm** and **Reset Fault**. **Pause** and **Stop** also disarm the server. An emergency stop latches and requires **Reset Fault** before rearming. Faults, stale responses and disconnects inhibit synchronized movement. Scene edits disarm synchronization when needed and issue no motor targets.

**Record** starts capture. **Save Recording** opens the JSON save dialog. **Replay** loads a validated recording and **Run** plays it. The client asks for authorization before playing a recording on an armed controller. For simulation preview, select **Simulator Only**.

For connection errors, check host, port, shared token, TLS scheme and server status. For arming errors, check the fault panel and confirm both apps loaded identical calibration.
