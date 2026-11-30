# Robot model verification

Ran `python -B -m unittest discover -s tests` with the project and OpenCV dependencies on `PYTHONPATH`. All 23 tests passed. Ran `git diff --check` with no whitespace errors.

The ROT3U profile yields 600 mm terrain and tag centers at ±265 mm. The legacy profile produces a larger tabletop and a different geometry and startup digest. The test suite rejects profile path traversal and checks that model switching preserves object ID, size and pose when the object fits. Existing manual controls, recording, mock WebSocket control and legacy grasp/release regression tests also passed.

The terrain-rendering regression verifies that translucent terrain tints the floor within its bounds while leaving the surrounding floor unaffected.

The simulator uses provisional link widths, joint transforms, masses and grip geometry. Physical dimensions, jaw gap mapping, payload, force sensing, hardware actuation and constrained IK were not verified. The legacy grasp regression covers the original simulator approximation. The new measured model supplies grasp geometry preview only.
