# Windows 11 client

For the end-user installer, desktop shortcut, and uninstaller, see the [installation guide](../md/install.md).

See [Robot models](../robot_lib/README.md) and [Object tracking](robotic_arm/README_OBJECT_TRACKING.md) for the model menu, object catalog and simulator camera workflow.

From any working directory in PowerShell, launch the client with:

```powershell
& 'C:\path\to\robot-arm\config\run-client-windows.bat'
```

The run script initializes the environment on first launch. To set it up without launching the app, run `config\init-client-windows.bat` from any directory. It selects Python 3.11 or 3.12 and installs `requirements-client.txt` under `%LOCALAPPDATA%\robot-arm\client-env-py311` or `client-env-py312`. Set `ARM_CLIENT_ENV` to choose a different environment path, or set `ARM_PYTHON` (or pass its executable path as the init script's first argument) to select Python. The pinned PyBullet release is distributed as source for Windows. Install Visual Studio C++ Build Tools if pip must compile it. [PyBullet release files](https://pypi.org/project/pybullet/3.2.7/#files).

The app starts in **Simulator** mode by default, with the camera in **Front** view. Drag the viewport to orbit or pan. Use the wheel or the magnifying-glass buttons to zoom. The large plus zooms in and the small plus zooms out. **Reset** restores the front view. Drag the divider to resize the viewport, or select **Exit** in the top bar to close the client.

Hover over a button to see what its current action does.

`ARM_FPS` sets the update target. The **Resolution** menu under **Viewport** offers six presets from Very Low to Very High. It starts at Low unless `ARM_RENDER_WIDTH` selects a closer preset. Choose **Floor color**, enable **Checkerboard floor**, and use **Square size** to select 100% through 10% of the original tile width in steps of 10%.

Use the sliders, numeric inputs and individual reset buttons to set motor targets. On a touchscreen, touch anywhere on a motor or Speed slider and drag to adjust it. The default simulation calibration centers Base Rotation (M1) at the calibrated front-facing 0° position and allows −180° to +180°.

The **Motor Controls** sliders show the motion and units. M1 turns left or right. M2–M4 tilt up or down. In Simulator mode, increasing the M2 or M3 angle turns the shoulder or elbow counterclockwise in the current camera view. Orbiting to the opposite side can reverse the signs shown in those controls without moving the arm. M5 twists clockwise (CW) or counterclockwise (CCW). Viewed from the gripper tip toward the wrist, moving the M5 slider left decreases the angle and turns it clockwise, and moving it right increases the angle and turns it counterclockwise. M1–M5 use degrees (°). M6 uses percent open, with 0% closed and 100% open.

In **Objects (Simulator)**, drag a tile onto a clear spot on the terrain or click it for automatic placement. The four-column library scrolls through 35 profiles from `objects_db/index.json`. Drag an instance to move it. The blue outline stays for 10 seconds after release, during which the trash button can delete the selected instance. **Scene → Reset virtual objects** clears the scene. The starred tiles use provisional geometry. Camera observations in **Real Robot** are read-only. Simulated contacts are shown in **Robot Status**.

While an object is highlighted, a line from the robot base shows its tabletop X and Y in millimeters. Use the **Grab** icon next to **Run** to pick up and lift the selected object in Simulator mode. Grab tries a straight-down approach first, then an angled approach if needed. If the pose is unreachable or the arm contacts an obstacle, pickup stops and Robot Status shows the reason. Use **Ungrab** to open the gripper and release the object.

In **Viewport**, use **Terrain size** beside **Square size** to choose 0.5×, 1×, 1.5×, or 2× the modeled arm length. Side lengths round up to a multiple of 100 mm. If an object would overlap a marker or fall outside the smaller terrain, move it before resizing.

Both apps read all shared settings and motor calibration from `config/.env-common` through the shared `robotic_arm` library. Edit `SERVER_HOST`, `SERVER_PORT`, the named motor channel variables, and named calibration variables there. Set `ARM_TOKEN` in the process environment. Use `ARM_SCHEME=wss` for a TLS server with a trusted certificate. Set `ROBOT_ENV_PATH` for an alternate absolute shared environment file path. The peers must match on motion defaults and calibration.

Select **Real Robot** in the top bar. With `AUTO_SYNC=true` and a token set, the client starts the connection and checks the peer configuration. Use **Connect** for a manual connection. Right-click **Robot Status** and choose **Arm**, then click **Run**. The same menu provides **Disarm** and **Reset Fault**. **Pause** and **Stop** also disarm the server. An emergency stop latches and requires **Reset Fault** before rearming. Faults, stale responses and disconnects inhibit synchronized movement. Scene edits disarm synchronization when needed and issue no motor targets.

**Record** starts capture. **Save Recording** opens the JSON save dialog. **Replay** loads a validated recording and **Run** plays it. The client asks for authorization before playing a recording on an armed controller. For simulation preview, select **Simulator** in the top bar.

For connection errors, check host, port, shared token, TLS scheme and server status. For arming errors, check the fault panel and confirm both apps loaded identical calibration.
