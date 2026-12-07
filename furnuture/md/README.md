# Furniture Viewer

## Start on Windows

1. Run `config\init_windows.bat`. It installs Python 3.12 with `winget` when needed, then installs the packages in `requirements.txt` into your system Python.
2. Run `config\run_viewer.bat`.

`config\install.bat` remains available when Python is already installed; it only installs the Python packages. Neither Windows script requires a project-local `.venv`.

The library is organized by room category: `models/bed/`, `models/dining/`, and `models/living/`. The top-bar Category menu filters the model library to one of these folders. The current double-width lower bunk and single-width upper bunk package is under `models/bed/bunk-bed-mixed/`; it opens with the pull-out mattress deployed 90 cm to match the supplied reference. Add future packages to the appropriate category using the contract in [FURNITURE_3D_VIEWER.md](FURNITURE_3D_VIEWER.md).

The **Material** button in the top bar toggles a materials guide over the viewport and returns to the live model when clicked again. It recommends no-drill factory-perforated structural aluminum L-angle with external brackets, bolts, washers and nylon-lock nuts; all fasteners pass through the factory hole pattern. Angle section, hole pattern, bracket count, bolt size and load rating still require engineering review. Each material card includes an illustrative photo from [material-samples.png](../assets/material-samples.png), with Amazon search links for that category. The images are visual examples, not verified product selections; material sizes and structural specifications require review.

The **Build** button opens a separate, bilingual visual assembly window. It presents the four accurate progressive frame stages—base frame, posts, upper frame and guardrails—in groups of two; use the left and right buttons to move between pages. The stage images retain their natural proportions, with material, tool and model-dimension labels beneath each one. Select **How the no-drill connection works** for the dedicated factory-perforated L-angle connection guide: external corner/gusset/ladder brackets, bolts, washers and nylon-lock nuts through existing holes. Angle, bracket, fastener and torque sizes require an approved structural drawing.

The bunk-bed model has no ladder or ladder mounting geometry.

The ladder reference supplied in `share/` is modeled as a separate URDF scene object built from basic rails, rungs, feet and hooks. It is not attached to the bed. Touch or click the ladder to select it, then drag in the viewport to move it. For Rotate X, Y or Z, select the existing axis icon, drag the yellow on-canvas axis cursor onto the ladder and release; the ladder is selected and rotated on that axis, then the yellow cursor disappears. Click the bed to return the toolbar to normal camera control.

## Current implementation limits

The viewer renders beveled UV-textured OBJ/MTL furniture through PyBullet TinyRenderer on a white studio background. `RENDER_QUALITY=ultra` supersamples the viewport at 4× before downscaling for a sharper display, up to 3840 × 3072; set it to `high`, `medium` or `low` in `config/.common-env` if the computer is slow. It does not yet provide GLB/PBR rendering, normal maps, advanced lighting or collision-aware motion. Dimensions include targets and provisional geometry; the viewer does not certify structural or manufacturing safety.
