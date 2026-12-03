# AGENTS_ROBOT_MODELS.md

## Objective
Extend the existing PySide6/PyBullet robotic arm simulator and common RobotArm Python library with selectable, persistent robot model profiles. Preserve existing client/server APIs, automatic robot-dependent terrain sizing, object database, camera tracking and grasping features. Do not replace unrelated functionality.

## First model and provenance
Register `amazon_B01LVVEP8K` as the first profile, named `diymore ROT3U 6DOF — user-measured geometry`. Source: https://www.amazon.com/dp/B01LVVEP8K ; product description supplied by the user, not independently verified. Listed specifications: black aluminum self-assembly kit, six MG996R servos, nominal 180-degree rotation, advertised holder width 98 mm (not a verified inner jaw gap), overall height 460 mm with claw closed (pose unspecified), six 25T metal horns, advertised servo torque 13 kgf·cm at 4.8 V and 15 kgf·cm at 6 V. Torque is not a payload rating. Do not treat nominal rotation as safe joint limits. Do not derive individual link lengths or reach from overall height. Use the user-measured dimensions below instead; the listing height is inconsistent with the simplified measured chain and is retained only as reference. Store unknown values as null. Existing simulator geometry may be copied into a separately labeled unverified demo profile only.

## Robot Model menu
Add Robot Model selection with name and image thumbnail; no dimension editor or dimension menu. Load geometry from JSON profiles.

## Measurements to collect
Measure joint-axis center to joint-axis center, not external bracket length. Capture signed 3D offsets and joint axes as well as scalar lengths. Record evidence, measurement date, uncertainty, and status per field.

| Field | Meaning | Initial value for B01LVVEP8K |
|---|---|---|
| base_width_mm | square base width | 81 |
| base_depth_mm | square base depth | 81 |
| base_height_mm | mounting plane to rotating base reference | unknown |
| shoulder_height_mm | mounting plane to M2 motor center (assumed axis) | 100 |
| upper_arm_length_mm | M2 to M3 axis | 130 |
| forearm_length_mm | M3 to M4 axis | 80 |
| wrist_to_grip_mm | combined wrist-to-grip distance | 40 |
| wrist_length_mm | M4 to M5 reference | unknown |
| tcp_offset_mm | M5 reference to center of grasp | unknown |
| jaw_length_mm | usable finger length | unknown |
| jaw_min_gap_mm | minimum inner jaw spacing | unknown |
| jaw_max_gap_mm | maximum inner jaw spacing | 60 (user-measured finger spacing; confirm fully open inner gap) |
| overall_height_mm | listed height with claw closed, pose unspecified | 460 (listing) |
| link_widths_mm | per-link collision and visual widths | unknown |
| link_masses_g | per-link masses | unknown |
| payload_limit_g | verified allowable payload | unknown |
| joint_limits_deg | measured minimum, neutral, maximum for each axis | unknown |

Also collect joint origin XYZ/RPY, joint axis vectors, inertias, mesh dimensions, servo pulse calibration, jaw gap versus servo angle samples, and mounting offsets. Record measurements by editing the JSON profile offline. Verify against ruler/caliper measurements or an exact manufacturer drawing; distinguish verified, estimated and unknown values.

## Measured geometry implementation
Use square 81 x 81 mm base, shoulder height 100 mm, upper arm 130 mm, forearm 80 mm, combined wrist-to-grip 40 mm. In the simulator use the combined 40 mm offset once, not once per wrist joint. Separate wrist pitch/roll origins and TCP offsets remain unknown; label any assumed split as provisional. Simplified straight chain length is 250 mm and ideal vertical height is 350 mm, not guaranteed reach. Confirm whether measurements are joint-center to joint-center and whether 60 mm is fully open inner spacing. Allow simulation with these provisional assumptions; block uncalibrated hardware motion.

## Profile storage and selection
Load the supplied `robot_lib/amazon_B01LVVEP8K.json` seed profile and preserve its source status. Use 60 mm as provisional maximum inner gap; with 10 mm total clearance the provisional object width limit is 50 mm. Confirm fully open inner spacing and calibration before hardware grasping.
Use versioned JSON profiles under `robot_lib/` (or integrate with an existing equivalent registry). Shared `.env` contains `ROBOT_MODEL_ID=amazon_B01LVVEP8K` and `ROBOT_MODELS_DIR=robot_lib`; resolve relative paths from project root consistently. Do not overwrite existing .env values. Keep machine-local hardware calibration separate from shared geometry. Profile includes schema_version, model_id, revision, source_url, dimensions_mm, joints, gripper, meshes, verification status and provenance. Persist atomically; validate units, finite values, positive lengths, normalized axes, valid joint limits and jaw-gap monotonic segments. Hash canonical geometry and relevant conventions for synchronization. Reject incompatible revisions in connected mode. Profiles may be imported/exported without executable code or unsafe paths.

## Motor mapping and common API
For the existing six-actuator architecture, configure M1 base yaw, M2 shoulder pitch, M3 elbow pitch, M4 wrist pitch, M5 wrist roll and M6 gripper independently to any distinct PCA9685 channels from CH0 through CH15. The channel map belongs only in `config/.env-common`; its current CH0–CH5 sequence is an editable sample default, not a confirmed physical assignment. Verify actual wiring before hardware use. Five positioning axes plus gripper, not six independent pose axes. Preserve directional functions and absolute zero-centered targets; nominal +/-90 degrees is not a verified physical limit. Gripper API uses 0–100 percent with explicit opening/closing semantics. Add `list_robot_models()`, `get_robot_model()`, `select_robot_model(model_id)`, `get_robot_dimensions()` and `get_gripper_capacity()`. `start_robot()` automatically loads/validates profile, initializes backend and performs synchronization without separate user calls. Keep routine checks internal; surface blocking errors and status. No automatic physical movement at startup or model selection. Stop motion and require revalidation and explicit hardware enable before changing physical profile. Simulator selection rebuilds model safely and resets invalid joint targets. Keep WebSocket transport in existing client/server layer, not the core library.

## Geometry, physics and kinematics
Generate or load URDF with accurate joint transforms, masses, inertias, collision meshes and visual meshes from profile. Convert mm to meters and degrees to radians exactly once at boundaries. Use measured axis offsets in forward kinematics; compute TCP transform as product of successive joint transforms. Use constrained inverse kinematics with joint limits, collisions, reachability and residual checks; never assume arbitrary six-axis orientation is achievable. Derive reachable workspace by sampling valid configurations; distinguish theoretical from usable reach. No model-specific hard-coded dimensions in GUI or grasp planner. Unverified demo geometry may run only with clear label; block hardware control and claims of physical accuracy for incomplete profiles.

## Object grasp integration
Use actual object database dimensions and measured gripper gap/angle curve. Compute projected object width along jaw-closing direction, choose feasible orientation, require opening >= width + configurable clearance (default 10 mm total (5 mm per jaw), proposed), ensure gap is within limits. Derive TCP approach height from object shape, height and finger geometry; use existing inverse kinematics and collision checks. Reject overweight/unknown-payload or unreachable physical grasps as appropriate. Open, approach, descend, close slowly and stop on calibrated force/contact threshold or safe travel limit; retreat only when safe. Simulator uses PyBullet contacts and physics; physical mode requires actual feedback for confirmed grasp, not PCA9685 commands alone. Never infer measured joint position from PWM. Handle camera occlusion, stale object pose and unverified Z; prohibit automatic hardware grasp on insufficient localization.

## Verification and deliverables
Generate/update robot profile registry, GUI model selector, URDF builder, library integration, README_ROBOT_MODELS.md and automated tests. Test model selection, persistence, profile validation, missing dimensions, mismatched client/server hash, unit conversion, known forward/inverse kinematics fixture, unreachable targets, gripper fit, terrain changes without robot scaling, safe backend switching and no hardware writes during startup or invalid profile. Use mock hardware; do not claim physical validation without measurements and tests. Report existing integration conflicts instead of silently changing unrelated contracts.

## Automatic terrain sizing and robot database (mandatory, supersedes older conflicting requirements)
- Remove the Terrain Size menu and all manual robot dimension menu entries (Edit/View Physical Dimensions and dimension editor/wizard). Keep Robot Model selection and Object Size catalog editing. Robot Model menu lists valid JSON profiles with thumbnail and name; import/export profiles may remain. Dimensions are maintained in JSON files, not GUI controls.
- Store robot profiles in project-root `robot_lib/`, one JSON per robot, with relative image path. Resolve paths against the profile directory, reject traversal and missing required geometry; show a placeholder for missing images. Image is visual reference only, not geometry. Shared `.env`: `ROBOT_MODELS_DIR=robot_lib`, `ROBOT_MODEL_ID=amazon_B01LVVEP8K`, `TERRAIN_STEP_MM=100`, `TERRAIN_EDGE_MARGIN_MM=50`. Remove fixed terrain size and allowed-size settings. No live shared filesystem required: distribute identical profiles to both hosts and verify geometry revision/hash internally at startup.
- Automatically calculate square terrain side S in mm: R = maximum of nominal horizontal reach bound (shoulder radial offset + sum of link lengths to grasp center) and base half-diagonal; S = 100 * ceil(2*(R + 50)/100). Use configurable margin (default 50 mm), at least tag half-width plus edge clearance; increase automatically by 100 mm increments if marker/footprint clearance requires it. For measured ROT3U assume zero shoulder radial offset for simulation, R=130+80+40=250 mm; S=600 mm (60 x 60 cm). Shoulder height 100 mm is vertical and is not added to horizontal reach. Base 81 x 81 mm. Do not use advertised overall height as reach. Unknown offsets and finger geometry remain provisional; hardware requires verified dimensions. Actual reachable region is separately computed from valid joint configurations, not the nominal bound.
- Recalculate terrain, grid, tag layout, camera framing and calibration on model selection; preserve metric object sizes and poses, reject out-of-bounds objects until explicitly repositioned or removed. Never scale robot or objects. Show computed terrain size as read-only status, not a menu. Hardware physical tabletop must be independently measured and calibrated; computed virtual size does not establish physical dimensions. Block hardware grasping on mismatch or stale calibration. Keep startup checks and synchronization internal to start_robot(); report blocking errors.
- Tests: ROT3U yields 600 mm; all computed sizes are positive multiples of 100 mm; alternate profiles resize automatically; no dimension/terrain-size menu; object catalog still editable; verify JSON/image loading, geometry hash, tag clearance, unchanged object scale, invalid profiles and hardware mismatch. Do not claim physical validation.
