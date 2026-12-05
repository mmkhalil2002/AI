# Shared robotic arm library

`RobotArm` exposes model selection, dimensions, gripper capacity, and simulator tracking and grasp preview. See [Robot models](../../robot_lib/README.md) and [Object tracking](README_OBJECT_TRACKING.md).

The Windows simulator and Raspberry Pi server use the same `robotic_arm` package. Install from the repository root with `python -m pip install -e .`, or run the platform initializer in `config/` to install the app and its dependencies. The package extras are `.[simulator]` for PyBullet and `.[hardware]` for ServoKit. Qt and WebSocket transport belong to the applications.

From any working directory, the source installation reads the repositoryâ€™s `config/.env-common`. It contains shared deployment settings, the single PCA9685 channel map, all motor calibration values, and board address/frequency. Set `ROBOT_ENV_PATH` or pass `env_path` with an absolute path for another deployment. Keep `ARM_TOKEN` in the process environment. The apps compare a digest of the motion defaults and calibration before synchronizing.

## Object library

`list_object_profiles()` returns the kit profiles in JSON index order. `get_object_profile(profile_id)` retrieves one profile, including its catalog dimensions and any provisional simulation dimensions. The catalog lives under `objects_db/` by default. `OBJECTS_DB_DIR` is resolved relative to the repository root.

On the `RobotArm` attached to a PyBullet `Simulator`, `add_object(profile_id, pose=None)` places a new UUID instance. An explicit pose is an `(x_mm, y_mm)` terrain point. Use `select_object(instance_id)`, `move_object(instance_id, x_mm, y_mm)` and `delete_object(instance_id)` to edit virtual instances. `get_objects()` includes virtual instances and camera observations with distinct `source` values. `get_object_observations()` returns the tracking results alone. Virtual edits affect the current scene. Grasp preview continues to use camera observations.

Use `arm.grip_object(profile_id, x_mm, y_mm)` for a local ROT3U simulator pickup. Coordinates are millimeters relative to the base. The call finds a matching virtual object within 5 mm, uses the profile dimensions and resting orientation to choose jaw alignment, ranks feasible inverse-kinematics paths by total joint travel, and runs a straight-down approach, close, and lift. If the hand is already nearby and high enough to move safely, it proceeds from that pose instead of making an unnecessary shoulder backoff. It returns the instance ID, grasp width, and measured lift after confirming both jaws contact the target. Unreachable or obstructed pickups raise `MotionError`.

```python
arm = scene.arm  # An initialized robotic_arm_simulator.Simulator
arm.add_object("cube_blue", (-185, 0))
result = arm.grip_object("cube_blue", x_mm=-185, y_mm=0)
```

If you already have an instance ID, call `arm.select_object(instance_id)` then `arm.grip_selected_object()`. The simulatorâ€™s **Grab** button uses `begin_grip_selected_object()`, which returns an iterator for advancing the same pickup while the UI stays responsive.

```python
from robotic_arm import RobotArm

with RobotArm(mode="mock") as arm:
    arm.move_hand_left(30)
    arm.shoulder_raise(45)
    result = arm.gripper_close(50)
    print(arm.wait_for_command(result.command_id))
```

`start_robot()` validates configuration and returns readiness. Context entry starts the arm and exit calls `stop_robot()`. A failed startup raises `StartupError`. Construction alone performs no writes. Hardware stays disarmed until an operator confirms the calibrated home pose and authorizes motion. The server owns its timed control and watchdog loop.

Directional commands are absolute displacements from calibrated neutral. They accept 0â€“90Â° subject to the individual calibrated limits. `move_joints()` validates requested changes atomically and retains omitted targets. `set_speed()` accepts 1â€“100%. `home()` uses the configured home and `neutral()` uses the calibrated zero angles. `rotate_rest_cw` and `rotate_rest_ccw` are aliases for wrist rotation.

The library uses positive angles for right, raise, bend, and clockwise wrist rotation. View wrist rotation from the gripper tip toward the wrist. The library expresses M6 as percent closure. `gripper_open(100)` opens fully, `gripper_close(100)` closes fully, and 50% closure is the midpoint of calibrated travel. The existing slider and WebSocket coordinates retain their conventions, including M6 percent open. The library converts elbow, wrist roll, neutral offsets, and gripper coordinates at that boundary.

`get_joint_angles()` reports commanded targets. `get_status()` reports simulated joint positions separately when available. Command results acknowledge acceptance. Application loops call `advance(elapsed_seconds)` to apply rate-limited steps. Hardware remains unmeasured unless a sensor backend is added.

A simulator integration supplies a `PyBulletBackend` wrapping its existing client, body, and joint mapping. An optional synchronous `Synchronization` adapter can negotiate the version and digest, reconcile command acknowledgments, and close the session. The desktop client uses its own asynchronous WebSocket worker for this exchange. `emergency_stop()` latches motion, and `reset_fault()` leaves hardware disarmed.
