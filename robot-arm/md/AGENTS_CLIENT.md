# AGENTS_CLIENT.md — Robotic Arm Client

Implement the Windows 11 client independently of physical hardware. Use the approved GUI reference. The companion AGENTS_SERVER.md defines the server.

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

The GUI must show each slider’s motion and units. Label M1 left/right, M2–M4 up/down, and M5 clockwise/counterclockwise (CW/CCW). For M5, viewed from the gripper tip toward the wrist, decreasing the angle turns clockwise and increasing it turns counterclockwise. Show degrees (°) for M1–M5 and percent open for M6, with 0% closed and 100% open.

| ID | Function | Command unit |
|---|---|---|
| M1 | Base rotation | degrees |
| M2 | Shoulder | degrees |
| M3 | Elbow | degrees |
| M4 | Wrist vertical / pitch | degrees |
| M5 | Wrist rotation | degrees |
| M6 | Two-jaw clamp / gripper | percent open (0–100) |

Five rotational axes plus one gripper actuator. Define joint zero, direction, axis, physical travel, speed, PWM endpoints and channel per motor in configuration. Allow each motor to use any distinct PCA9685 channel from CH0–CH15; sample values are not fixed wiring assignments. Do not assume 180-degree travel or that all joints share the same limits. Convert degrees to radians for PyBullet; map gripper percentage to calibrated jaw travel and motor angle. Model both jaws with mechanically consistent motion.

## GUI requirements — approved visual reference

The user approved the realistic robotic arm appearance and requested the revised left-control/right-viewport layout without a controller board image. Use `docs/gui-reference.png` as the authoritative visual reference for layout and appearance, subject to the safety and feedback corrections below. Do not substitute a generic robot or a stick figure.

![Approved robotic arm GUI](docs/gui-reference.png)

- Use PySide6 with a dark navy header, white/light-gray control panels, blue sliders and a large interactive 3D viewport occupying approximately two-thirds of the window on the right. Place all motor controls and status panels in the left third. Preserve the reference layout on resize, with scrollable controls if necessary.
- Header: Robotic Arm Control, Simulator, Real Robot, Settings, Record, Replay and Help. Simulator selects simulation-only operation and Real Robot selects synchronized mode. Hardware arming requires a separate action. Each button shows a short tooltip on hover that describes its current action.
- Vertical toolbar at the left edge of the right-hand viewport: Orbit, Pan, Zoom, Front, Side, Top and Reset. Include XYZ axes, perspective camera, gridded floor and selectable pickup objects. Support mouse camera interaction and resizing.
- Model the physical arm shown in the approved reference: circular black base with gold spacers and fasteners, black/dark-gray mechanical side plates, visible servo housings, two articulated arm links, wrist assembly, routed red/yellow/black servo wiring and white two-jaw gripper. Use detailed solid meshes, realistic materials, lighting and shadows. Attach each component to the correct moving link. Cable visuals must not interfere with collision geometry. Do not use the reference screenshot as the rendered arm.
- Below Connection & Status and Operating Mode, show Motor Controls (6) with six rows for M1 Base Rotation, M2 Shoulder, M3 Elbow, M4 Wrist Vertical, M5 Wrist Rotation, and M6 Gripper. Each row has a slider, editable numeric value, unit and reset button. Reset must respect calibration and safety limits. All six controls update the actual 3D geometry interactively.
- Left middle compact/collapsible panels: Motor Angles and PCA9685. Display target and simulated values distinctly from measured hardware values. Label the reference's live angle table as commanded/simulated unless actual sensors are available; show measured values as unavailable otherwise. PCA9685 panel displays actual communication status, configured I2C address and each configured motor channel; never hard-code a green Online status or fixed channel list. Show controller status as text and a simple status indicator only; never display a PCA9685 board photograph, illustration or 3D model anywhere in the GUI.
- Place Connection & Status at the top of the left sidebar. Show Raspberry Pi host and port, Connect/Disconnect, connection and simulator status, synchronization state, and fault information. Put Arm, Disarm, and Reset Fault in the panel’s right-click menu. Place Operating Mode in its own panel immediately below. The screenshot IP address is illustrative only.
- Bottom toolbar: Home, Calibrate, Limits, Speed, red Stop, green Run, Pause and speed slider with multiplier. Provide a distinct latched emergency-stop action and independent physical emergency stop. Home and Run must obey server limits and arming rules. Record/Replay must support save/load and playback controls.
- In synchronized mode send complete six-motor target snapshots as the virtual arm moves; server applies calibrated, rate-limited commands to PCA9685. Keep GUI responsive using background networking and coalesce outdated targets.
- Render PyBullet camera frames inside Qt (DIRECT mode acceptable), not in a separate external simulator window. Target responsive rendering with configurable command and frame rates. Display stale feedback and faults clearly.
- The approved image is a design reference, not a functional application. Match its appearance while implementing real 3D motion and truthful status indicators. Exact mechanical fidelity requires physical measurements or CAD files.


### Operating modes and selectable scene objects (mandatory)
- Place two mutually exclusive, prominent buttons above the motor controls: **Simulator Only** (startup default, no physical motion commands) and **Simulator + Robot** (requires connection, validated calibration and explicit arming). Header shortcuts must reflect the same mode state. On disconnect or fault, inhibit physical commands and require manual rearming. The screenshot shows an illustrative connected state, not startup defaults.
- Place **Objects (Simulator)** below the motor controls. Show independent checkboxes for blue Cube, orange Ball, green Cylinder, and red Block. Checking a shape adds one instance directly. Unchecking it removes that instance. Use safe positive bounds and non-overlapping spawn locations.
- Create PyBullet visual and collision shapes with gravity, rigid-body contacts and friction. Support picking up, carrying and releasing objects with the two-jaw gripper and document any grasp approximation. Unchecking every shape leaves the robot and floor in place. Object changes send no physical motor targets. Pause or disarm physical synchronization before scene edits that could affect a running trajectory.
- Keep all controls on the left and the realistic 3D viewport on the right. Preserve commanded/simulated angle details and connection/arming controls in compact or collapsible left panels even if not visible in the reference. No PCA9685 board image. Status indicators must be truthful.
- Virtual objects are not detected physical objects. In synchronized mode transmit only the existing validated M1–M6 targets; do not infer physical object positions or authorize automatic physical grasping from the virtual scene. Physical workspace must be independently checked.
- Acceptance tests cover adding each shape by checking it, keeping several shapes in the scene, individual removal by unchecking, gravity and contacts, gripper pickup and release, and preserving motor targets when every shape is unchecked. Verify that scene changes send no hardware motion targets and that synchronized mode requires explicit arming. Record results in the verification documentation.

## URDF and simulation
URDF (Unified Robot Description Format) is an XML-based, widely adopted robotics description format supported by ROS and PyBullet. ROS is not required for this project.
- Define a connected kinematic tree with a fixed base, five revolute axes and gripper mechanism. Use stable joint names matching motor IDs and explicit origins and axes.
- Define visual geometry, collision geometry, mass, inertia, joint limits, effort and velocity. Use meters, kilograms and radians in URDF.
- Store STL meshes in models/meshes; apply materials/colors in URDF. Use simplified collision meshes. FreeCAD can produce dimensioned parts; Blender is optional for visual refinement.
- Until physical measurements or CAD are available, use clearly labeled approximate geometry. Do not claim an exact digital twin.
- Implement forward kinematics through PyBullet and smooth joint trajectories. Detect self-collisions, floor collisions and collisions with scene objects. Demonstrate simulated pickup and placement using jaw contacts/friction or a clearly documented grasp approximation.
- Treat collision checks as advisory for physical operation, not a substitute for hardware safeguards.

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

## Client installation

Keep platform script procedures in `md/install.md`. Use Python 3.11 or 3.12 and verify package availability on the target machine; PyBullet may require a compatible wheel or build tools.

Optional modeling/rendering packages: `trimesh`, `PyOpenGL`. FreeCAD and Blender are optional standalone tools. No dedicated GPU or ROS installation is required for a basic PyBullet implementation.


## Client deliverables
- `python/robotic_arm_client.py`, `python/robotic_arm_simulator.py`, and the shared package under `python/robotic_arm/`
- Use the installable `robotic_arm` package for the existing PyBullet scene, target validation, and trajectory stepping. Both apps load `config/.env-common` through the same typed loader. Use `SERVER_HOST`, `SERVER_PORT`, and the single motor channel map from that file; obtain `ARM_TOKEN` from the process environment.
- Simulator Only stays offline. In synchronized mode, the WebSocket worker negotiates the protocol version and shared motion digest before accepting motion. Arming remains a separate operator action.
- models/robotic_arm.urdf and models/meshes/
- config/.env-common; platform script behavior is documented in md/install.md
- requirements-client.txt, python/README_CLIENT.md and client tests
- Keep docs/gui-reference.png relative to the project root.
- Implement networking in a background worker; require explicit arming, show server rejection and stale status, and never replay queued targets after reconnect.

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
The approved GUI is a visual mockup, not working software. Physical dimensions, CAD files, servo models, supply voltage/current, joint limits, feedback availability, mounting and safe stop behavior are not yet confirmed. PCA9685 and the latest GUI design are approved requirements. Address 0x40 is the default; each motor's channel is a user-configured distinct value from CH0–CH15. Port 8765, command rate and watchdog timing remain proposed defaults pending validation. Obtain these details before enabling real motion. The implementation must remain usable in simulation and mock modes while these details are pending.


## Documentation and multi-object acceptance update
- Maintain README.md as the project overview, python/README_CLIENT.md as the Windows client guide, and python/README_SERVER.md as the Ubuntu server guide. Keep installation, configuration, launch and troubleshooting instructions synchronized with implemented code.
- The GUI reference remains the appearance baseline. Use independent shape checkboxes for direct scene changes and keep the articulated arm and left-control/right-viewport layout.
- Render a higher-resolution frame after motion settles. Use up to twice the displayed width, with a default cap of 1600 pixels. Downsample the result to soften edges.
