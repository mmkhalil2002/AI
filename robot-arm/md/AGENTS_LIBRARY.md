# AGENTS_LIBRARY.md --- Robotic arm Python library

## Objective

Implement an installable Python package `robotic_arm` exposing a synchronous `RobotArm` API for both the Windows 11 client with PyBullet and the Raspberry Pi 4/5 Ubuntu 24.04 server with PCA9685. Reuse the existing client/server transport and configuration; inspect their specifications and implementation before integrating. Do not create an incompatible protocol. Generate actual code, tests, pyproject.toml and `python/robotic_arm/README.md`. This document is a specification, not executable code.

## Public motion API

The channel column in the API reference below shows sample defaults only. Runtime channel assignments come from `config/.env-common`; each motor may use any distinct PCA9685 channel from CH0 through CH15.

All directional degree arguments are nonnegative finite real numbers, nominally 0--90 inclusive. They specify absolute displacement from calibrated neutral, not increments from the current position. Zero means neutral. Positive/negative joint directions are defined below. Base movement rotates the entire arm, not Cartesian translation. CW/CCW is viewed from the gripper tip toward the wrist; base left/right is viewed from above relative to the configured forward direction. Calibrate axes to match the simulator.

  -------------------------------------------------------------------------------------------------
  Motor          Channel        Function                     Input          Signed target
  -------------- -------------- ---------------------------- -------------- -----------------------
  M1             CH0            move_hand_left(degrees)      0--90°         -degrees

  M1             CH0            move_hand_right(degrees)     0--90°         +degrees

  M2             CH1            shoulder_raise(degrees)      0--90°         +degrees

  M2             CH1            shoulder_lower(degrees)      0--90°         -degrees

  M3             CH2            elbow_bend(degrees)          0--90°         +degrees

  M3             CH2            elbow_extend(degrees)        0--90°         -degrees

  M4             CH3            wrist_raise(degrees)         0--90°         +degrees

  M4             CH3            wrist_lower(degrees)         0--90°         -degrees

  M5             CH4            rotate_wrist_cw(degrees)     0--90°         +degrees

  M5             CH4            rotate_wrist_ccw(degrees)    0--90°         -degrees

  M6             CH5            gripper_open(percent=100)    0--100%        closure = 100-percent

  M6             CH5            gripper_close(percent=100)   0--100%        closure = percent
  -------------------------------------------------------------------------------------------------

Gripper percentage is absolute: 0% closure is fully open, 100% closure is fully closed, 50% is midpoint of calibrated servo travel, not necessarily half jaw distance or grip force. `gripper_open(100)` opens fully; `gripper_close(100)` closes fully. Nominal simulated gripper servo travel is 0--90°, with target = 90 \* closure / 100. Physical endpoints must be calibrated. No force feedback is implied. Provide aliases `rotate_rest_cw` and `rotate_rest_ccw` for compatibility with the requested spelling, documented as wrist rotation.

## Startup and synchronization (mandatory public facade)

- `start_robot()` is the single public startup call in simulator, hardware and mock modes. Internally perform package/API version and configuration integrity checks, backend initialization, joint mapping and calibration validation, safety initialization and applicable synchronization. No separate integrity or synchronization calls are required from application code or GUI users.
- Inject an optional synchronization adapter through configuration; the existing client/server transport implements it outside the library. The library orchestrates its lifecycle privately. In Simulator Only mode do not connect to the server. In Simulator + Robot mode automatically negotiate compatible versions, exchange canonical commanded targets, verify readiness and reconcile acknowledgements through the adapter. On the server, initialize local hardware and make readiness available through the existing transport without requiring a client to be present at startup.
- Hardware startup must not move motors, energize unsafe outputs or bypass explicit operator authorization. Obtain authorization through the existing application safety flow before enabling hardware motion. Never assume the commanded pose is the measured pose. Require a verified safe initial physical pose before synchronized motion; do not automatically drive to a guessed pose.
- Hide routine checks, handshakes, heartbeat and reconciliation from the GUI and application API. Keep diagnostic logs and report actionable failures; block motion on failed startup, incompatible versions, invalid calibration or lost synchronization. Never silently fall back to hardware or automatically rearm after a fault or disconnect.
- `start_robot()` is idempotent when ready; return structured readiness or raise a documented startup exception. Roll back partial initialization on failure. Reject motion before successful startup and required authorization. Maintain synchronization privately during operation, not just at startup. Mode changes must safely stop and reinitialize the relevant session.
- `stop_robot()` is the public shutdown counterpart: cancel pending motion, apply configured safe stop, stop synchronization and release resources. Context manager entry calls `start_robot()` and exit calls `stop_robot()`. Keep emergency stop publicly accessible.

## Shared `.env` configuration (mandatory)

Ship all non-secret deployment settings and motor calibration in one canonical `config/.env-common`, distributed identically to both machines (not two role-specific files). Both applications and the library use the same typed configuration loader. `start_robot()` automatically reads this file using python-dotenv, resolving the repository configuration directory independently of the current working directory; allow an explicit absolute environment-file path for deployments. Never silently substitute another file. Load and validate before backend initialization; reject missing required keys, invalid values, incompatible versions and invalid ranges. Do not silently overwrite values or reload during motion. Explicit constructor mode takes precedence over the corresponding role default; default client mode is simulator-only and server mode is mock. Never automatically select or arm hardware.

```dotenv
# Shared non-secret defaults; copy unchanged to client and server config/.env-common
ROBOT_CONFIG_VERSION=1
CLIENT_DEFAULT_MODE=simulator
SERVER_DEFAULT_MODE=mock
SERVER_HOST=127.0.0.1
SERVER_BIND=127.0.0.1
SERVER_PORT=8765
AUTO_SYNC=true
INTEGRITY_CHECK=true
DEFAULT_SPEED_PERCENT=20
BASE_ROTATION_DEFAULT_DEGREES=0
SHOULDER_DEFAULT_DEGREES=0
ELBOW_DEFAULT_DEGREES=0
WRIST_VERTICAL_DEFAULT_DEGREES=0
WRIST_ROTATION_DEFAULT_DEGREES=0
GRIPPER_DEFAULT_CLOSURE_PERCENT=0
BASE_ROTATION_CHANNEL=0
SHOULDER_CHANNEL=1
ELBOW_CHANNEL=2
WRIST_VERTICAL_CHANNEL=3
WRIST_ROTATION_CHANNEL=4
GRIPPER_CHANNEL=5
HARDWARE_CALIBRATION_VERIFIED=false
```

The shared file also defines `MOTOR_MODEL`, `CALIBRATION_ID`, `CALIBRATION_SAFE_STATE`, `PCA9685_ADDRESS`, `PCA9685_FREQUENCY`, `GRIPPER_JAW_TRAVEL_M`, and per-motor named fields for labels, axes, ranges, home/zero, direction, speed, acceleration and `PWM_US`. Use comma-separated triples for axes and either `none` or a comma-separated min,max pulse pair for each motor's PWM endpoints. `HARDWARE_CALIBRATION_VERIFIED` is the single calibration-verification setting and defaults to false. The five degree defaults and gripper closure are initial software targets only; they are not measured hardware readings, a verified safe home pose, or instructions to move at startup. Hardware targets remain unknown until safe initialization and operator verification. Speed 20% is a proposed default, subject to calibrated limits. Host/bind loopback is a safe placeholder: configure the actual Pi LAN host and bind before remote operation. Keep credentials outside the shared file.

AUTO_SYNC applies only when Simulator + Robot is explicitly selected; offline simulation never connects. Integrity checking is mandatory; reject attempts to disable it. Privately compare a canonical versioned digest of shared motion semantics, defaults and relevant configuration during synchronization; do not hash secrets or require identical platform-specific settings. On mismatch block synchronized motion and report an actionable error. Keep routine checks hidden. Update client/server integration specifications and README files to use this shared file rather than separate role-specific defaults. Test loading on both platforms, missing/malformed files, mismatches, role selection, and no physical motion on startup.

## Additional API

-   `RobotArm(mode="mock", config=None)`; support `simulator`, `hardware` and `mock` backends; default to mock for safety. Construction must not move hardware. Context manager closes resources on exit.
-   Backend connection, disconnection and hardware arming are internal lifecycle operations invoked by `start_robot()` and `stop_robot()` or the authorized safety flow. Explicit operator authorization and validated calibration remain mandatory.
-   `set_joint_angle(motor, degrees)` for M1--M5 signed angles; `set_gripper_percent(percent)` for absolute closure.
-   `move_joints(angles, *, gripper_percent=None, speed_percent=None)` for atomic multi-joint targets; omitted joints retain their target. Validate entire request before execution.
-   `get_joint_angles()` returns commanded signed targets, not measured positions. `get_status()` includes connection, armed state, faults, command acknowledgement, and feedback availability.
-   `set_speed(percent)` accepts 1--100% of calibrated maximum joint velocity; enforce acceleration and velocity limits. `home()` moves to a validated configured safe pose; no assumption that all zero angles are safe. `neutral()` requests calibrated zero for M1--M5 only, retaining gripper state, subject to collision and limit checks.
-   `stop()` cancels queued motion and requests local safe-stop; `emergency_stop()` latches fault until explicit reset. `reset_fault()` does not rearm. `close()` releases resources safely. Software stop is not a substitute for a physical emergency stop.
-   All motion methods return a structured command result with requested targets, accepted targets, command ID and status. Acknowledgement is not measured motion completion. Provide `wait_for_command(command_id, timeout)` for acknowledgement/status, not proof of physical arrival.

## Architecture

Both client and server install the same version of the `robotic_arm` package. Common API, signed targets, validation, trajectory rules and result models are backend-independent. Select a backend explicitly at construction; never switch automatically to hardware.

- Client: `RobotArm(mode="simulator", config=simulation_config)` controls the existing PyBullet arm. Inject the existing physics client ID, robot body ID and joint mapping; do not create a duplicate scene. Convert degrees to radians, apply calibrated axis signs and offsets, map gripper closure to both jaws, and use physics motor controls with configured velocity and force limits. Preserve scene objects, collisions and GUI responsiveness. Only the simulation backend imports PyBullet. The client owns the physics loop and GUI; serialize simulator calls with that loop.
- Server: `RobotArm(mode="hardware", config=validated_config)` controls PCA9685 exclusively. Serialize access through one server-owned control worker. Stop and watchdog events preempt queued movement. Explicit calibration and arming are mandatory.
- Mock: deterministic in-memory backend for either platform, with no I2C or PyBullet access.
- Simulator Only (default GUI mode): call the local simulator library; send no hardware commands. Simulator + Robot: call the local simulator library and send the same canonical signed targets, speed and gripper closure through the existing WebSocket protocol to the server. The server independently authenticates, validates and invokes its hardware library. Use command IDs and reconcile accepted targets; display rejection or disconnection explicitly. Do not present commanded hardware angles as measured feedback or promise exact physical synchronization.
- Keep Qt, WebSocket transport, authentication and network connections outside the library. Load backend dependencies lazily so the client needs no Raspberry Pi packages and the server needs no PyBullet. Use move_joints for atomic target validation and directional functions for individual targets. Simulator feedback may report actual simulated joint positions separately from commanded targets. Hardware feedback remains unavailable unless independent sensors are installed. Hardware arming methods must reject non-hardware modes without side effects.

## Server and hardware

PCA9685 address, PWM frequency, calibration and named channel assignments all live in `config/.env-common`. Give each motor a distinct channel from CH0--CH15; channel numbers are not fixed by motor ID. Pi 4 and Pi 5 physical pins 1 (3.3 V VCC), 3 (GPIO2 SDA), 5 (GPIO3 SCL), 6 (GND). External servo V+ supply must match actual servo ratings and combined current; common ground required. Do not power servos from Pi GPIO power. Use Adafruit ServoKit/PCA9685/Blinka only on the hardware server. Configure PWM frequency and pulse limits per actual servo specifications; PCA9685 frequency is shared across channels. Never assume 500--2500 us is safe. No direct physical PWM access from the GUI client or server transport handler; only the library hardware backend writes PWM.

Per motor configuration: channel, neutral servo angle or pulse, direction inversion, signed min/max, pulse endpoints, maximum velocity and acceleration, safe home target. For a conventional 180° servo with centered calibration, servo angle = 90 + signed joint angle (or 90 - signed angle if reversed); use calibrated mapping rather than hardcoding. Gripper uses separately calibrated open/closed endpoints. Hardware remains disabled until all calibration is explicitly verified. Nominal simulation ranges are not physical safety limits. Reject out-of-range, NaN, infinite, boolean and malformed input; do not silently clamp. Server independently validates all commands, ownership, armed state, freshness and limits. Require authenticated control on a trusted network, command IDs, bounded timeouts, heartbeat/watchdog, no automatic rearming after disconnect. Define safe stop behavior for gravity-loaded arm; removing torque may cause collapse. Require physical support and emergency power isolation as appropriate. Never claim PCA9685 provides measured angle or force feedback.

## Usage examples

Explicit startup (same API on both platforms; select `hardware` on the server with validated configuration):

```python
from robotic_arm import RobotArm

arm = RobotArm(mode="mock")
arm.start_robot()
try:
    arm.move_hand_left(30)
    arm.shoulder_raise(45)
    arm.gripper_close(50)
finally:
    arm.stop_robot()
```


Client (existing simulator configuration):

```python
from robotic_arm import RobotArm

with RobotArm(mode="simulator", config=simulation_config) as arm:
    arm.move_hand_left(30)
    arm.shoulder_raise(45)
    arm.elbow_bend(25)
    arm.gripper_close(50)
```

The client supplies its existing PyBullet scene configuration. The server uses the identical API with hardware mode and validated calibration.

Mock test on either platform:

``` python
from robotic_arm import RobotArm

with RobotArm(mode="mock") as arm:
    arm.move_hand_left(30)
    arm.shoulder_raise(45)
    arm.elbow_bend(25)
    arm.wrist_lower(15)
    arm.rotate_wrist_cw(45)
    arm.gripper_open(100)
    arm.gripper_close(50)
    arm.home()
```

For production, the server constructs one `RobotArm(mode="hardware", config=validated_config)` instance, calls `start_robot()` and obtains explicit operator authorization through the safety flow. On receiving a validated signed target, the server calls `arm.move_joints(angles, gripper_percent=closure)` and returns the result. Never instantiate a new controller per request. Use mock hardware in automated examples and tests.

## Deliverables and verification

-   Package modules: `__init__.py`, `arm.py`, `models.py`, `calibration.py`, `backends/` (pybullet, pca9685, mock), `errors.py`; adapt layout to existing repository.
-   `pyproject.toml` with separate optional simulator and Raspberry Pi hardware dependencies (`robotic_arm[simulator]` and `robotic_arm[hardware]`), typed public API, docstrings, example scripts and `python/robotic_arm/README.md`.
-   Unit tests for all 12 directional/gripper functions, aliases, neutral, absolute semantics, endpoint and midpoint conversion, inverted calibration, invalid input, atomic multi-joint validation, speed limits, mock isolation, and no movement on construction.
-   Integration tests of server handlers with the mock library backend for synchronization, rejection, disconnect, timeout, duplicate/stale commands, stop, fault reset and explicit rearm. Verify both GUI and server call the common library, Simulator Only sends no hardware commands, and synchronized mode transmits identical canonical targets. Test PyBullet in DIRECT mode using the existing URDF, joint mapping, signs, radians, gripper jaws, collision behavior, and commanded versus simulated positions. Test backend import isolation on both platforms and matching API results across mock and simulator. Update AGENTS_CLIENT.md and AGENTS_SERVER.md integration requirements when implementing, without replacing unrelated requirements. No physical hardware tests by default.
-   Document exact installation and test commands, actual results and untested items. Do not claim successful physical operation without evidence.

- Test startup integrity failures, idempotence, rollback, motion before startup, hidden synchronization through injected adapters, offline simulator isolation, authorization, reconnect without automatic rearming, and safe shutdown. Verify that ordinary client and server application code requires no separate integrity or synchronization calls.
