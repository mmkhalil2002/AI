# AGENTS_SERVER.md — Robotic Arm Server

Implement the headless Raspberry Pi 5 server on Ubuntu 24.04. PCA9685 is mandatory for physical control. Provide mock mode by default until hardware is validated. The companion AGENTS_CLIENT.md defines the GUI. The revised client layout places controls and status on the left and the 3D viewport on the right, with no PCA9685 board image. The server remains headless and reports controller status as data only; the protocol and hardware mapping are unchanged.

## Objective
Build a Python client/server system that displays a realistic interactive 3D robotic arm and synchronizes its commanded joint positions with a physical arm connected to a Raspberry Pi 5. Support standalone simulation and explicitly enabled physical control. Do not treat commanded positions as measured positions.

## Architecture

```text
Windows 11 client (Python / PySide6 / PyBullet)
  GUI <-> simulation (URDF + meshes)
  command generation / trajectory / recording
             | WebSocket over TCP / Wi-Fi
             | commands down, status and feedback up
Raspberry Pi 5 server (Ubuntu 24.04 / Python)
  authentication / validation / watchdog / calibration
             | I2C (PCA9685)
  PCA9685 + external servo power supply
             | M1–M6
  Physical robotic arm
```

The client must run without a server in simulation mode. The server must operate headlessly and must not require PyBullet or Qt. Use a hardware abstraction layer with a mock backend for testing and a mandatory PCA9685 hardware backend; enable physical output only after confirming motor compatibility.

## Shared interface contract
Both applications must implement the same versioned protocol and motor configuration. Changes to either must be reflected in both specifications and integration tests.

## Motor mapping

| ID | Function | Command unit |
|---|---|---|
| M1 | Base rotation | degrees |
| M2 | Shoulder | degrees |
| M3 | Elbow | degrees |
| M4 | Wrist vertical / pitch | degrees |
| M5 | Wrist rotation | degrees |
| M6 | Two-jaw clamp / gripper | percent open (0–100) |

Five rotational axes plus one gripper actuator. Define joint zero, direction, axis, physical travel, speed, PWM endpoints and channel per motor in configuration. Allow each motor to use any distinct PCA9685 channel from CH0–CH15; sample values are not fixed wiring assignments. Do not assume 180-degree travel or that all joints share the same limits. Convert degrees to radians for PyBullet; map gripper percentage to calibrated jaw travel and motor angle. Model both jaws with mechanically consistent motion.

## Communication protocol
Use authenticated WebSocket messages encoded as JSON. Proposed configurable port: 8765. Bind the server to a configured LAN interface (0.0.0.0 only when explicitly configured). Use firewall restrictions and TLS or a trusted private network; never expose an unauthenticated motor controller to the internet.

Example client command (illustrative positions, not approved hardware limits):

```json
{"version":1,"command":"move","seq":42,"motors":{"M1":45,"M2":35,"M3":-60,"M4":30,"M5":90,"M6":65},"speed_percent":30}
```

Example server response:

```json
{"version":1,"type":"ack","seq":42,"accepted":true,"state":"armed","measured_positions":null}
```

- Define hello/capabilities, arm, disarm, move, stop, emergency_stop, heartbeat and status messages.
- Send complete six-actuator target snapshots at a configurable rate (initial design target 20 Hz). Coalesce outdated motion commands; do not queue stale slider movements. Use sequence numbers and a single authorized controlling client.
- Reject malformed, nonfinite, out-of-range, stale or unauthorized commands. Return structured error messages and fault state. Enforce limits on the server regardless of client checks.
- Acknowledge acceptance separately from movement completion. Report actual positions only when supported by hardware sensors.
- Use a heartbeat and configurable watchdog (initial design target 500 ms, subject to hardware validation). On disconnect or timeout enter a validated safe state; never automatically resume movement on reconnect.
- Synchronization means matching target angles, not guaranteed simultaneous or identical actual motion. Use calibrated feedback and trajectory timing for improved accuracy.

## Raspberry Pi hardware and safety
- Required controller: PCA9685 16-channel PWM board over I2C using Adafruit ServoKit. Default address 0x40; motor channels are individually configured as distinct values from CH0–CH15. Confirm PWM servo compatibility before enabling outputs. Other motor types cannot be driven directly by this board.
- Connect Pi physical pin 1 (3.3 V) to VCC, pin 3 (GPIO2/SDA) to SDA, pin 5 (GPIO3/SCL) to SCL and pin 6 (GND) to GND; connect the external servo supply to V+ and common ground; verify board pinout, pull-ups and address. Use a common signal ground. Enable I2C in Ubuntu and verify with i2c-tools.
- Use an independent regulated servo supply rated for the actual motor voltage and combined peak/stall current. Do not power six servos from the Pi GPIO power pins. Provide appropriate fusing and wiring.
- Start disarmed; no unexpected motion on boot, reconnect or application launch. Require explicit enabling after checking initial pose. Calibrate one motor at a time with unloaded mechanisms and restricted travel.
- Enforce position, velocity and acceleration limits on the server. Validate entire commanded trajectory where practical. Avoid mechanical end stops and pinch points.
- Implement a latched emergency-stop state with explicit manual reset. Provide an independent physical emergency stop and design a safe response to power loss: an unsupported arm may fall if servo power is removed. Holding, braking or de-energizing must be selected after hardware risk assessment.
- Ordinary PWM servos do not normally return actual position; use feedback-capable servos or encoders for verified synchronization.

## Server installation

Keep platform script procedures and systemd service management in `md/install.md`. Verify I2C availability, permissions, Blinka support, and controller address on the actual Pi.

Document hardware-specific requirements. Pin tested package versions in separate requirements files after verification.

## Server deliverables
- `python/robotic_arm_server.py` and the shared controller, protocol, and trajectory code under `python/robotic_arm/`
- Use the installable `robotic_arm` package for mock and PCA9685 motion and run one watchdog/control loop. Load `SERVER_BIND`, `SERVER_PORT`, `SERVER_DEFAULT_MODE`, and the single motor channel map from `config/.env-common`. Keep `ARM_TOKEN` in the process environment.
- Report the shared motion digest in the existing version-1 status and hello responses. Require a matching digest in addition to calibration and explicit operator authorization before arming.
- config/.env-common; platform script behavior is documented in md/install.md
- requirements-server.txt, python/README_SERVER.md and server tests
- No GUI, PyBullet or Qt dependency.
- Serialize hardware access in one control loop; use monotonic time for watchdog and trajectory timing.
- Reject movement unless armed and calibrated; emergency stop is latched. Report accepted targets and applied PWM commands separately from measured angles.
- On I2C failure enter fault state and prevent further motion until explicitly reset; validate the physical safe-state mechanism before enabling hardware.
- Test mock hardware without energizing servos; verify actual I2C address and permissions separately.

## Recording and playback
- Store versioned JSON recordings containing relative timestamps, all six target values, speed and model/calibration identifiers.
- Validate recordings before playback; reject incompatible or unsafe trajectories. Support simulation-only preview and explicit authorization for physical playback.
- Stop playback on fault, disconnect or emergency stop. Do not silently replay after reconnect.

## Implementation sequence
1. Create project skeleton, configuration schema, protocol and mock motor backend.
2. Build approximate URDF and 3D viewport with six independent controls.
3. Implement client/server networking, status, watchdog and safety state machine.
4. Implement recording, playback, collision checks and motion presets.
5. Test with mock server and simulated hardware before connecting motors.
6. Obtain physical dimensions, motor specifications and power requirements; refine URDF and calibrate hardware.
7. Test individual motors, then coordinated motion at low speed in a cleared workspace.

## Verification and acceptance criteria
- Verify the GUI against docs/gui-reference.png: right 3D viewport, left controls/status, no controller board image, top navigation and bottom toolbar; verify realistic articulated meshes, white gripper and truthful status labels.
- Client starts in simulation mode without network or hardware; 3D model can be rotated and zoomed.
- Each motor control moves only its intended axis/mechanism; units and signs are correct.
- GUI remains responsive during networking and playback.
- Mock server receives complete target snapshots and returns acknowledgments.
- Invalid messages, out-of-range values and unauthorized commands are rejected.
- Disconnect, watchdog and emergency stop prevent further commanded movement; reconnect does not automatically arm.
- Recordings can be saved, loaded and replayed; invalid recordings are rejected.
- Actual motor calibration and safe stop behavior are verified separately on hardware. Compare measured positions against targets when feedback exists; report error and latency without inventing tolerances or measurements.
- Update README.md with installation, launch, configuration and troubleshooting instructions. Never claim hardware tests were performed without evidence.

## Open decisions and assumptions
The approved GUI is a visual mockup, not working software. Physical dimensions, CAD files, servo models, supply voltage/current, joint limits, feedback availability, mounting and safe stop behavior are not yet confirmed. PCA9685 and the latest GUI design are approved requirements. Address 0x40 is the default; channel assignments are user-configured per motor from CH0–CH15. Port 8765, command rate and watchdog timing remain proposed defaults pending validation. Obtain these details before enabling real motion. The implementation must remain usable in simulation and mock modes while these details are pending.


## Simulator object selection and mode integration
The client provides Simulator Only (default) and Simulator + Robot (explicitly armed). Independent checkboxes add or remove one cube, ball, cylinder, or rectangular block per shape. Scene objects and physics run in the client. The server stays headless with the existing versioned protocol, M1–M6 mapping, validation, watchdog and arming rules. Integration tests must confirm that scene changes send no physical motion targets, offline simulation works, and synchronized movement requires explicit arming. Check real workspace clearance and object positions independently.

## Documentation and multi-object acceptance update
- Maintain README.md as the project overview, python/README_CLIENT.md as the Windows client guide, and python/README_SERVER.md as the Ubuntu server guide. Keep installation, configuration, launch and troubleshooting instructions synchronized with implemented code.
- The GUI reference remains the appearance baseline. Each checkbox directly adds or removes its shape in the client. Test multiple checked shapes and verify that scene changes send no motor targets to the server.
