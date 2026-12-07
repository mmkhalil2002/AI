# Furniture Viewer

## Start on Windows

1. Run `config\install.bat` to create `.venv` and install the packages in `requirements.txt`.
2. Run `config\run_viewer.bat`.

Or run `python python/furnature-viewer.py models` from the project root after installing the requirements.

The current library contains one database-backed model: a double-width lower bunk and a single-width upper bunk. It opens with the pull-out mattress deployed 90 cm to match the supplied reference; use the joint control to move it. The model package and its visual reference are under `models/bunk-bed-mixed/`. Add future packages using the contract in [FURNITURE_3D_VIEWER.md](FURNITURE_3D_VIEWER.md).

The **Material** button in the top bar toggles a materials guide over the viewport and returns to the live model when clicked again. Each material card includes an illustrative photo from [material-samples.png](../assets/material-samples.png), with Amazon search links for that category. The images are visual examples, not verified product selections; material sizes and structural specifications require review.

The **Build** button opens a separate, bilingual step-by-step frame assembly window. It explains the order of assembly and links to CPSC bunk-bed guidance. It deliberately leaves tube sizing, cut dimensions, weld details and load ratings to an approved structural drawing.

## Current implementation limits

The viewer renders beveled UV-textured OBJ/MTL furniture through PyBullet TinyRenderer on a white studio background. It does not yet provide GLB/PBR rendering, normal maps, advanced lighting or collision-aware motion. Dimensions include targets and provisional geometry; the viewer does not certify structural or manufacturing safety.
