# Client verification

All four tests in `tests/test_client.py` passed on Windows with Python 3.12. They cover recording validation, the URDF and mesh, offline startup, checkbox-driven addition and removal, gravity contacts, and embedded rendering. The scene controls blocked arming while offline and issued only a disarm request when a synchronized scene change required it. Unchecking all shapes preserved motor targets.

The viewport test verifies the higher-resolution frame after settling.

A contact test placed a cube between the jaws, checked that bilateral contact attached the grasp constraint, moved the arm while carrying the cube, then verified release. An offscreen preview was compared with the supplied reference for the left control column, right viewport, camera toolbar, materials and white gripper. Geometry remains approximate. Interactive frame rate and physical geometry need separate acceptance on the target installation.
