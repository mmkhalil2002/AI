# Object database verification

All 26 tests passed on Windows using Python 3.12 with PySide6, PyBullet and OpenCV. Run `python -B -m unittest discover -s tests` with the project’s `python` directory and its dependencies on `PYTHONPATH`.

- The supplied catalog contains 35 indexed JSON profiles and 35 SVG thumbnails. The shape-level kit counts total 70. The Qt test checks the first eight entries, distinct shapes within each row, the two-row viewport, and the vertical scrollbar.
- The simulator test spawns duplicate blue cubes with different UUIDs and all seven shapes. It checks mouse dragging at two zoom levels, Qt touch dragging, the blue outline, mass restoration on release, and rejection of an out-of-bounds move.
- The selection test verifies expiry and that an old timer cannot clear a newer selection. Trash removes the selected instance, blocks deletion of a grasped instance, and leaves the JSON and SVG assets byte-for-byte unchanged. A simulated connected-client test confirms that clicking a tile does not send robot commands.
- Rendered-camera fixtures distinguish two independently tracked blue cubes from a blue cuboid overhead. At 12° tilt the camera can mark a small silhouette ambiguous when the dimensions are too close to distinguish. Positioning and deletion use simulation collision geometry; camera classification uses rendered pixels.

The parallelepiped uses a right-angle box and the triangular prism uses a symmetric triangle with two 24 mm sides. Simulation mass is 10 g and lateral friction is 0.7. Initial automatic placement checks collisions and nominal radial reach. The tests exercise simulated touch events and mock connection state. Physical touch hardware, USB camera object recognition, measured friction and grasp execution require separate verification.
