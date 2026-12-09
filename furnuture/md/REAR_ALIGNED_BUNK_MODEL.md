# Rear-aligned bunk bed model package

The package at `models/bed/rear-aligned-bunk/` was integrated from the supplied `share/rear_aligned_bunk/` directory. Its SQLite database registers `bunk.urdf` and `thumbnail.png`; all OBJ and MTL assets are stored under `meshes/` with the original relative paths.

The supplied specification describes a 260 × 150 × 15 cm lower mattress, a 250 × 90 × 15 cm upper mattress shifted 60 cm toward the rear, a 200 × 150 × 15 cm pull-out mattress, and an approximately 52-degree ladder slope. The URDF exposes three drawer slides and a trundle slide as four prismatic joints. The model database includes English and Arabic names, dimension labels, and joint labels.

The viewer successfully loads the URDF and its visual mesh assets. The source URDF has no inertial or collision elements; PyBullet warns that it supplies default inertial values. Treat this as a visual model only. It does not provide collision validation, physical dynamics, a construction drawing, or structural-safety approval.
