# Shared robotic arm library

The Windows simulator and Raspberry Pi server use the same `robotic_arm` package. Install from the repository root with `python -m pip install -e .`, or run the platform initializer in `config/` to install the app and its dependencies. The package extras are `.[simulator]` for PyBullet and `.[hardware]` for ServoKit. Qt and WebSocket transport belong to the applications.

From any working directory, the source installation reads the repository’s `python/.env`. Set `ROBOT_ENV_PATH` or pass `env_path` with an absolute path for another deployment. A wheel-only deployment should supply an absolute `env_path` and `calibration_path` to `RobotArm`. Distribute the shared settings on both hosts, and keep `ARM_TOKEN` in the process environment. The apps compare a digest of the motion defaults and calibration before synchronizing.

```python
from robotic_arm import RobotArm

with RobotArm(mode="mock") as arm:
    arm.move_hand_left(30)
    arm.shoulder_raise(45)
    result = arm.gripper_close(50)
    print(arm.wait_for_command(result.command_id))
```

`start_robot()` validates configuration and returns readiness. Context entry starts the arm and exit calls `stop_robot()`. A failed startup raises `StartupError`. Construction alone performs no writes. Hardware stays disarmed until an operator confirms the calibrated home pose and authorizes motion. The server owns its timed control and watchdog loop.

Directional commands are absolute displacements from calibrated neutral. They accept 0–90° subject to the individual calibrated limits. `move_joints()` validates requested changes atomically and retains omitted targets. `set_speed()` accepts 1–100%. `home()` uses the configured home and `neutral()` uses the calibrated zero angles. `rotate_rest_cw` and `rotate_rest_ccw` are aliases for wrist rotation.

The library uses positive angles for right, raise, bend, and clockwise wrist rotation. View wrist rotation from the gripper tip toward the wrist. The library expresses M6 as percent closure. `gripper_open(100)` opens fully, `gripper_close(100)` closes fully, and 50% closure is the midpoint of calibrated travel. The existing slider and WebSocket coordinates retain their conventions, including M6 percent open. The library converts elbow, wrist roll, neutral offsets, and gripper coordinates at that boundary.

`get_joint_angles()` reports commanded targets. `get_status()` reports simulated joint positions separately when available. Command results acknowledge acceptance. Application loops call `advance(elapsed_seconds)` to apply rate-limited steps. Hardware remains unmeasured unless a sensor backend is added.

A simulator integration supplies a `PyBulletBackend` wrapping its existing client, body, and joint mapping. An optional synchronous `Synchronization` adapter can negotiate the version and digest, reconcile command acknowledgments, and close the session. The desktop client uses its own asynchronous WebSocket worker for this exchange. `emergency_stop()` latches motion, and `reset_fault()` leaves hardware disarmed.

See [verification](VERIFICATION_LIBRARY.md) for the tests and commissioning limits.
