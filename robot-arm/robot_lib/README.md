# Robot models

In Simulator mode, **Robot Model** lists profiles from `robot_lib/` with documented physical measurements and selects the first eligible profile in filename order. Click a thumbnail to select its model. Profiles can provide a relative image path, and profiles without an image show a placeholder. The headless server and desktop sessions that start in synchronized mode read `ROBOT_MODEL_ID` from the shared file and reject synchronization when the geometry digests differ.

The ROT3U profile records a user-measured 81 × 81 mm base, 100 mm shoulder height, 130 mm upper arm, 80 mm forearm and 40 mm combined wrist-to-grasp distance. The 60 mm jaw gap is provisional. The simulator uses provisional joint axes, wrist geometry, finger geometry, masses and primitive collision shapes. The older assembly demo keeps its original URDF.

The ROT3U starts with a 400 × 400 mm simulated tabletop. A cube placed flush in a corner is beyond the modeled straight-down grasp range. The physical camera workspace uses the shared terrain settings, and other profiles use the automatic terrain calculation. Profile selection rebuilds the model and camera layout, preserving existing object sizes and poses when they fit. Reposition or remove conflicting objects before retrying.

The 3D viewport shows the tabletop as a translucent red platform raised 30 mm above the surrounding floor. The **Top** view shows the narrow floor border around it.

Edit dimensions in the profile JSON. Keep images relative to that profile's directory. For physical commissioning, record field-level provenance, uncertainties, joint transforms, geometry and jaw measurements. Verified geometry, constrained IK and actual workspace sampling are pending. The shipped profiles do not authorize physical output. Use the mock server for camera commissioning.
