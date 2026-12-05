# Object tracking

For client dependencies and launch steps, see the central [installation guide](../../md/install.md). The headless contrib OpenCV wheel supplies AprilTag support, and PySide6 presents the images.

1. Select **Simulator**, then choose the ROT3U under **Robot Model**. The status shows the 600 × 600 mm tabletop.
2. Click an **Objects (Simulator)** tile to place a copy. Drag the object on the terrain to move it. Select it and use the trash button to delete the instance. The ordered JSON catalog is read-only during simulation.
3. Open **Object Tracking / Camera Calibration** to see the rendered RGB image, marker IDs, contours, bounding boxes, centroids and workspace map. Select a numbered stage and click **Capture frame** to inspect one frame from capture through publish. Adjust the distance, tilt and field of view while keeping at least three of the four markers visible; localization can continue when one marker is covered by an object.
4. Expand **Calculation Details** for the marker correspondences, homography and homogeneous transform. **Simulator verification** compares valid detections to the nearest same-shape simulator body. The detector receives pixels and catalog dimensions.
5. **Preview grasp** shows the required jaw opening, approach height and nominal reach. Enter the angle between the object's width axis and the proposed jaw closing axis.

The robot base projected onto the tabletop is the origin, +X points right, +Y forward and +Z up. In the ROT3U demo, the 50 mm tag centers are at ±265 mm on each axis. IDs 0–3 start at lower left and increase counterclockwise. Print physical markers with a white surround, orient their printed tops toward +Y and measure their centers in the physical frame.

The localizer uses all 16 marker corners and intersects the estimated top-face ray for upright cubes and blocks with their known-height plane. Spheres, cylinders and unknown heights are displayed as uncertain. Lighting, partial occlusion, touching contours, lifted objects and indistinguishable colors can invalidate positions or identities. IDs are temporary and can change after loss.

## USB camera commissioning

For server setup and startup, see the central [installation guide](../../md/install.md). Start the server in mock mode for camera commissioning. With tracking and synchronization enabled, it starts a USB worker when the configured calibration file exists. Supply a file containing independently measured values.

| Field | Value |
| --- | --- |
| `schema_version`, `verified`, `frame` | `1`, `true` after measuring and checking the calibration, and `robot_base_table` |
| `geometry_digest` | Result of `robotic_arm.profiles.geometry_digest(load_profile(settings.models_dir, settings.model_id))` |
| `resolution`, `tag_size_mm` | Verified width, height, and printed black marker side length matching shared settings |
| `intrinsics`, `distortion` | Calibrated 3×3 camera matrix and OpenCV distortion coefficients |
| `centers_mm`, `table_bounds_mm` | Four measured XY centers in ID order and lower and upper measured XY bounds |
| `object_types` | Entries with `shape`, `rgb`, and optional `dimensions_mm` in width, length, height order with `source: "user measured"` |

Set `CAMERA_DEVICE` for the local USB device and synchronize the hosts' clocks. Connect in **Real Robot** with matching shared geometry. The client shows the server's compressed camera preview and uses fresh valid server positions for read-only bodies. The physical camera requires on-site validation. Automatic grasp execution remains pending.
