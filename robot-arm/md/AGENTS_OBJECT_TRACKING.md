# AGENTS_OBJECT_TRACKING.md

## Objective
Extend the existing Python RobotArm library, PySide6/PyBullet client and Raspberry Pi Ubuntu 24.04 server with camera-based object localization. Demonstrate the complete measurement pipeline in the simulator before using a physical USB camera. Preserve existing GUI controls, motor API and operating modes. Inspect existing code and configuration before editing; do not replace unrelated functionality.

## Architecture
- Simulator Only: render a virtual USB camera using PyBullet RGB rendering. Process its image with the same OpenCV pipeline as physical mode. Ground-truth object coordinates are permitted only for rendering and verification, never as detection inputs.
- Simulator + Actual Robot: server captures USB UVC camera frames using OpenCV, calculates object positions and sends timestamped observations over existing WebSocket transport. Client updates matching virtual objects. Physical observations are authoritative; do not send virtual object positions back as physical measurements.
- Common library: simulator, hardware and mock backends; preserve all existing motion functions. `start_robot()` automatically loads configuration, validates calibration, initializes camera and tracking, and starts synchronization. Keep routine checks internal; expose actionable errors and tracking status. `stop_robot()` releases resources. No automatic physical movement at startup.
- Keep transport implementation outside the core vision/math module; use injected adapters or existing application orchestration. Do not duplicate camera or WebSocket ownership.

## Shared configuration
Merge these defaults into the existing shared `python/.env` without overwriting unrelated settings. Both machines use equivalent copies; validate shared geometry and coordinate convention, not machine-specific camera paths. Resolve paths relative to project configuration, not current working directory.

```ini
OBJECT_TRACKING_ENABLED=true
OBJECT_AUTO_SYNC=true
OBJECT_SYNC_RATE_HZ=10
CAMERA_TYPE=USB
CAMERA_DEVICE=/dev/video0
CAMERA_WIDTH=1280
CAMERA_HEIGHT=720
CAMERA_FPS=30
CAMERA_CALIBRATION_FILE=config/camera.json
VIRTUAL_CAMERA_HEIGHT_MM=700
APRILTAG_FAMILY=36h11
APRILTAG_SIZE_MM=50
TERRAIN_STEP_MM=100
TERRAIN_EDGE_MARGIN_MM=50
ROBOT_MODELS_DIR=robot_lib
APRILTAG_EDGE_MARGIN_MM=10
OBJECT_DATABASE_FILE=config/objects.sqlite3
GRIPPER_APPROACH_CLEARANCE_MM=20
GRIPPER_OPEN_CLEARANCE_MM=5
OBJECT_DEFAULT_HEIGHT_MM=40 # demo fixture only; never substitute for unknown physical height
OBJECT_STALE_TIMEOUT_SECONDS=1.0
OBJECT_MAX_REPROJECTION_ERROR_PX=2.0
```
Defaults are proposed demonstration values, not measured physical geometry. Require verified real camera intrinsics, tag locations and object dimensions before hardware localization. Never silently substitute demo calibration for real calibration. Virtual camera resolution may be independently configured if necessary.

## Coordinate system and scene
Use robot base center projected onto tabletop as (0,0,0), +X right, +Y forward, +Z up. Use mm externally and convert to meters at PyBullet boundaries. Preserve the existing robot frame via an explicit transform if its axes differ. Place four flat, correctly encoded, distinct AprilTag 36h11 markers at the configured centers; render genuine tag textures, not decorative squares. Ensure tags fit within camera view with margins and avoid arm occlusion where possible. Use the automatically computed terrain-dependent marker centers defined below; the 400 mm mathematical fixture is a separate unit test, not the default scene. Include cube, sphere, cylinder and rectangular block, with unique IDs and multiple instances. Support moving objects manually in simulator-only mode. Provide an overhead virtual camera with adjustable position, orientation and field of view. Camera view must be derived from rendered RGB, not a screenshot of the GUI.

## Measurement procedure
1. Capture RGB image from virtual or physical camera; attach timestamp and frame ID. Convert color ordering correctly for OpenCV.
2. Correct lens distortion using calibrated intrinsics K and distortion coefficients. For ideal virtual camera derive K from projection parameters; use zero distortion unless explicitly simulated.
3. Detect AprilTags using OpenCV ArUco AprilTag dictionary DICT_APRILTAG_36h11 (or compatible detector). Associate IDs with known coordinates; use all valid marker corners and their correct physical ordering. Reject missing/degenerate correspondences, wrong IDs and excessive reprojection error. Require all four tags for initial demo calibration; cached calibration may be used only while camera is verified stationary and validity policy permits.
4. Compute image-to-table homography H using cv2.findHomography with robust estimation where appropriate. Validate finite, nonsingular matrix and residuals. Compute pixel-to-plane mapping using cv2.perspectiveTransform or homogeneous multiplication.
5. Detect objects using HSV segmentation, contours and shape features for the initial demo. Handle multiple same-color objects using contour separation and temporal association; do not claim identity when ambiguous. Extract bounding box and centroid (moments or bounding-box center as appropriate). Exclude tags and robot from segmentation. Optional object-specific tags may provide more reliable identity and pose.
6. Convert image point to robot coordinates. A tabletop homography applies only to points on the tabletop. For elevated object centers/top surfaces use calibrated camera pose and ray intersection with the known-height plane. Estimate pose with solvePnP from known tag corners, check positive depth and reprojection error. For camera extrinsics X_cam=R X_robot+t, camera center C=-R^T t and ray d=R^T K^-1 [u,v,1]^T. Intersect with plane Z=z_known using lambda=(z_known-C_z)/d_z and P=C+lambda*d. Reject near-parallel rays or intersections behind camera. For upright known cube use top-face center at Z=height, then report object center at Z=height/2. For spheres/cylinders use appropriate geometry or mark unsupported estimates uncertain; do not treat arbitrary bounding-box center as a tabletop contact point. Unknown heights and arbitrary lifted objects cannot be uniquely recovered from one RGB view; report unknown Z/uncertain pose rather than inventing depth. Orientation and dimensions must be labeled measured, known or estimated.
7. Calculate horizontal distance D=sqrt(X^2+Y^2), base angle theta=degrees(atan2(X,Y)) for right-positive convention. Check reachability and actual calibrated joint limits before motion. Inverse kinematics and collision checking are separate from detection; never initiate physical movement merely because an object is detected.
8. Publish observations and update virtual objects by stable ID. Use timestamp, sequence, confidence/validity, coordinate frame and units. Reject stale/out-of-order observations. Mark occluded or lost objects stale; never silently present old measurements as current. In synchronized mode do not let virtual physics overwrite authoritative measured poses. Use interpolation only for presentation and label it appropriately.

## Mathematical demonstration fixture
Idealized rectified 800 x 800 pixel coordinate span over 400 x 400 mm (coordinates are illustrative continuous endpoints, not literal last pixel indices):

| Tag | Pixel (u,v) | Robot (X,Y) mm |
|---|---|---|
| 0 | (0,800) | (-200,0) |
| 1 | (800,800) | (200,0) |
| 2 | (800,0) | (200,400) |
| 3 | (0,0) | (-200,400) |

Scale=400/800=0.5 mm/pixel. H=[[0.5,0,-200],[0,-0.5,400],[0,0,1]]. Input p=[u,v,1]^T. Compute q=H p=[a,b,w]^T; X=a/w, Y=b/w. For planar bounding box (560,260) to (640,340), center=(600,300), q=[100,250,1]^T, X=100 mm, Y=250 mm, D=269.258 mm, theta=21.801 degrees. For a known upright 40 mm cube at this footprint, center Z=20 mm. This fixture assumes the detected point is already on the reference plane or corrected for height; do not apply its ideal matrix directly to raw elevated-object pixels. The actual virtual camera must calculate its own H from rendered tags.

## Simulator GUI
Add an Object Tracking / Camera Calibration panel without replacing existing controls. Show virtual/physical camera image with tag IDs, detected contours, bounding boxes, centroids and tracking status. Show a top-down workspace with robot origin, axes, tag locations and detected objects. Add an optional Calculation Details view (collapsed by default) showing detected pixel coordinates, known marker coordinates, H, input vector, homogeneous output, normalized X/Y, Z source, distance and angle. Include step-by-step demonstration mode (capture, tags, calibration, object detection, transform, publish) and continuous automatic mode. Provide controls to add/move virtual objects, adjust virtual camera, pause/resume demo and reset demo scene. Show detected versus ground-truth position and error only in simulator verification view. In physical mode never label predicted servo angles as measured positions. Maintain responsive GUI via worker threads/queues and GUI-thread-safe updates.

## API and observation schema
Preserve existing `RobotArm(mode="simulator"|"hardware"|"mock")`, `start_robot()`, `stop_robot()` and twelve directional/gripper functions. Add `get_objects()`, `get_object_position(object_id)`, `get_tracking_status()` and optional `move_to_object(object_id)` with explicit user command, fresh valid pose, reachability, collision and calibration checks. Return structured errors for invalid/stale/unknown targets. Do not assume gripper force feedback exists.

Example observation (illustrative):
```json
{"type":"object_observation","object_id":"cube_01","frame":"robot_base_table","units":"mm","x_mm":100,"y_mm":250,"z_mm":20,"z_source":"known_height","distance_mm":269.258,"base_rotation_deg":21.801,"valid":true,"sequence":1,"timestamp_utc":"2026-01-01T00:00:00Z"}
```

## Implementation and verification
Use existing package structure; suggested modules vision/camera.py, vision/calibration.py, vision/detection.py, vision/tracking.py and vision/geometry.py. Use numpy, opencv-contrib-python (or compatible headless package for server), PyBullet and existing PySide6/WebSocket dependencies; avoid conflicting OpenCV wheels. Generate a runnable simulator demonstration and automated tests. Test exact numerical fixture, tilted virtual camera, height correction, multiple objects, duplicate colors, tag loss, occlusion, camera disconnect, stale messages, invalid calibration, unknown heights, simulator-only offline operation and safe startup/shutdown. For unobstructed rendered demo objects, target <=5 mm XY error and <=2 px tag reprojection error; report actual results and failures rather than claiming unexecuted tests passed. Hardware tests require real camera and measured calibration; do not energize servos during vision tests. Document installation, startup, GUI workflow, physical marker placement and limitations in README_OBJECT_TRACKING.md; record commands, results and untested items in VERIFICATION_OBJECT_TRACKING.md. Update existing client/server/library documentation where necessary, preserving separate files. Deliver all changed source and configuration files and a ZIP. Do not claim implementation or physical verification unless performed.


## Automatic terrain sizing and robot database (mandatory, supersedes older conflicting requirements)
- Remove the Terrain Size menu and all manual robot dimension menu entries (Edit/View Physical Dimensions and dimension editor/wizard). Keep Robot Model selection and Object Size catalog editing. Robot Model menu lists valid JSON profiles with thumbnail and name; import/export profiles may remain. Dimensions are maintained in JSON files, not GUI controls.
- Store robot profiles in project-root `robot_lib/`, one JSON per robot, with relative image path. Resolve paths against the profile directory, reject traversal and missing required geometry; show a placeholder for missing images. Image is visual reference only, not geometry. Shared `.env`: `ROBOT_MODELS_DIR=robot_lib`, `ROBOT_MODEL_ID=amazon_B01LVVEP8K`, `TERRAIN_STEP_MM=100`, `TERRAIN_EDGE_MARGIN_MM=50`. Remove fixed terrain size and allowed-size settings. No live shared filesystem required: distribute identical profiles to both hosts and verify geometry revision/hash internally at startup.
- Automatically calculate square terrain side S in mm: R = maximum of nominal horizontal reach bound (shoulder radial offset + sum of link lengths to grasp center) and base half-diagonal; S = 100 * ceil(2*(R + 50)/100). Use configurable margin (default 50 mm), at least tag half-width plus edge clearance; increase automatically by 100 mm increments if marker/footprint clearance requires it. For measured ROT3U assume zero shoulder radial offset for simulation, R=130+80+40=250 mm; S=600 mm (60 x 60 cm). Shoulder height 100 mm is vertical and is not added to horizontal reach. Base 81 x 81 mm. Do not use advertised overall height as reach. Unknown offsets and finger geometry remain provisional; hardware requires verified dimensions. Actual reachable region is separately computed from valid joint configurations, not the nominal bound.
- Recalculate terrain, grid, tag layout, camera framing and calibration on model selection; preserve metric object sizes and poses, reject out-of-bounds objects until explicitly repositioned or removed. Never scale robot or objects. Show computed terrain size as read-only status, not a menu. Hardware physical tabletop must be independently measured and calibrated; computed virtual size does not establish physical dimensions. Block hardware grasping on mismatch or stale calibration. Keep startup checks and synchronization internal to start_robot(); report blocking errors.
- Tests: ROT3U yields 600 mm; all computed sizes are positive multiples of 100 mm; alternate profiles resize automatically; no dimension/terrain-size menu; object catalog still editable; verify JSON/image loading, geometry hash, tag clearance, unchanged object scale, invalid profiles and hardware mismatch. Do not claim physical validation.

For square side S centered at origin, bounds are ±S/2. Tag centers are ±(S/2-L/2-m), with L=50 mm and m=10 mm; IDs 0 lower-left, 1 lower-right, 2 upper-right, 3 upper-left. Recompute calibration on geometry revision.

## Object Size menu and persistent catalog
- Use SQLite via Python sqlite3. Create object_types and object_instances tables with schema version, stable IDs, revision and timestamps. Catalog fields: name, shape, width_mm, length_mm, height_mm, diameter_mm where applicable, mass_g nullable, color, preferred grasp axis/orientation, calibrated force limit nullable, and dimension source (user measured, simulated, estimated). Instances reference type and store unique ID; live observations are separate from static dimensions. Support create, edit, duplicate, delete (with referential checks), search and multiple instances. Validate positive finite dimensions; enforce cube equal sides, sphere diameter, cylinder diameter and height. Store per-instance overrides explicitly if supported.
- Seed editable demo types: cube 30x30x30; sphere diameter 30; cylinder diameter 25 height 40; block width 40 length 20 height 25 mm. These are not measured physical objects. Unknown physical dimensions must remain unknown until verified. Editing dimensions updates PyBullet collision and visual shapes consistently, preserving identity and pose if valid. Reject overlap/out-of-bounds changes or request explicit repositioning.
- Simulator-only uses local persistent catalog. In connected mode server is authoritative for catalog and physical observations; client submits edits via existing transport, server validates and returns revisioned snapshots/deltas. Do not share a live SQLite file over network. Reject stale revisions and ambiguous object identity. Keep shared .env defaults consistent on both hosts; do not overwrite unrelated configuration.

## Dimension-aware grasp planning and execution
- Add get_object_dimensions(object_id), plan_grasp(object_id), and grasp_object(object_id). Preserve existing gripper functions. Plan must be inspectable without moving. Execution requires explicit command, fresh valid pose, matching catalog/terrain revisions, verified geometry and safe joint limits. No automatic motion just because the arm is above an object.
- For upright cube/block, compute jaw span from object orientation relative to closing axis: span=abs(width*cos(phi))+abs(length*sin(phi)), where phi is angle between width axis and closing axis. Choose feasible orientation minimizing span while respecting collision and grasp stability. For upright cylinder or sphere use diameter for a centered lateral grasp. Reject unsupported orientations or unknown dimensions. Target pre-opening=span+2*clearance_mm (clearance per jaw, default 5 mm). Verify against measured maximum/minimum jaw opening and calibrated aperture-to-servo mapping; never assume percent maps linearly to millimeters.
- Compute grasp height from shape and known pose, typically center height for lateral grasp of upright objects, adjusted for finger geometry and tabletop clearance. Plan approach above target, open jaws, descend to safe grasp pose, close slowly, stop at validated contact/force threshold, verify holding, then lift only if explicitly requested and safe. Use IK and collision checks for each stage; abort on stale pose, tracking loss before contact, unexpected collision, timeout or force limit. During occlusion use only validated state/feedback; do not fabricate pose.
- Simulator uses PyBullet jaw contact and force feedback, with physical collision geometry; no teleporting or attaching objects merely because target coordinates match. Verify opposing contacts and stable hold. Hardware requires calibrated force/contact sensors or equivalent validated feedback for automatic closing; if absent, allow preview and explicitly supervised position-limited motion only, never claim grip confirmation. PCA9685 alone cannot measure jaw aperture or force. Stop safely on failure; do not release a suspended object automatically.
- GUI shows selected object dimensions, planned jaw opening in mm and calibrated percent, approach/grasp height, reachability and status. Hide routine math and synchronization unless Calculation Details is expanded. Add explicit Grab Object and Release controls; preserve manual controls. Initialize catalog, geometry, tracking and synchronization through start_robot().

## Additional acceptance tests
- Verify automatic terrain sizing for multiple robot profiles, including 600 mm for ROT3U; verify grid, bounds, tags, recalibration, unchanged geometry and physical mismatch.
- Create/edit/reload catalog, multiple instances, invalid dimensions, server/client revision conflicts and offline persistence. Verify visual/collision geometry and observation dimensions agree.
- Test rotated rectangular block span, sphere/cylinder diameter, aperture limits, unknown dimensions, unreachable target, collision, stale tracking, missing force feedback and simulated successful/failed grasp. Verify no physical actuation during automated tests. Record actual results in verification documentation.
