# Object tracking verification

Ran `python -B -m unittest discover -s tests` with `python` and the installed OpenCV contrib directory on `PYTHONPATH`. All 23 tests passed on Windows in the Python 3.12 client environment. Ran `git diff --check` with no whitespace errors.

The camera test rendered PyBullet RGB using the default ROT3U scene. Ground truth was read afterward to compute XY error. All four demo shapes were detected. Only the upright cube and block received valid height-corrected positions.

| Camera tilt | Cube XY error | Block XY error | Maximum tag reprojection error |
| --- | ---: | ---: | ---: |
| 0° | 0.648 mm | 0.256 mm | 0.273 px |
| 12° | 0.015 mm | 0.280 mm | 0.534 px |

Also verified the documented 400 mm mathematical fixture, known-height ray intersection, same-color association and ambiguity, stale observations, tag loss, offscreen Qt panel display, catalog persistence and revision conflicts, nominal grasp preview without motion, mocked USB calibration mismatch and disconnect, and authenticated camera snapshot delivery through the existing WebSocket acknowledgment flow.

No physical camera or servo was used. Real distortion and measured marker geometry, hardware image acquisition, true-object localization, network catalog editing, live resizing, and successful or failed automatic grasps remain unverified or pending implementation. The test metrics apply to the listed fixtures.
