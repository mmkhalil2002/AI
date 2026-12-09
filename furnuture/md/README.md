# Furniture Viewer

## Start on Windows

1. Run `config\init_windows.bat`. It installs Python 3.12 with `winget` when needed, then installs the packages in `requirements.txt` into your system Python.
2. Run `config\run_viewer.bat`.

`config\install.bat` remains available when Python is already installed; it only installs the Python packages. Neither Windows script requires a project-local `.venv`.

The library is organized by room category: `models/bed/`, `models/dining/`, and `models/living/`. The top-bar Category menu filters the model library to one of these folders. The current double-width lower bunk and single-width upper bunk package is under `models/bed/bunk-bed-mixed/`; it opens with the pull-out mattress deployed 90 cm to match the supplied reference. Add future packages to the appropriate category using the contract in [FURNITURE_3D_VIEWER.md](FURNITURE_3D_VIEWER.md).

The labeled **Material** button in the top bar toggles a materials guide over the viewport and returns to the live model when clicked again. The main-frame card shows the square-tube sample, requires at least 8 ft (96 in) stock to cut a 210 cm side rail, and separates the structural 6061-T6 frame-tube search from the corner-gusset search. It explicitly flags the shared Amazon results at 48 in and 24 in as too short for the long rails. Other cards name the drawer, ladder, deck and fastener materials. Amazon stock, alloy certificates, frame section, wall thickness and bed-load ratings are not verified; an engineer must approve the complete frame before purchase or use.

The labeled **Build** button opens a separate, bilingual visual assembly window. Its first page provides front, side and top structure drawings. Red dimension lines mark the overall dimension of each elevation, while blue component envelopes carry compact model-derived dimension labels directly on their objects. Labels use collision detection and are omitted where a small or overlapping part cannot be labelled clearly. It then presents four progressive frame stages—base frame, posts, upper frame and guardrails—in groups of two. The connection detail uses the same blue perforated L-gusset shape in all three joint examples, with bolts, washers and nylon-lock nuts through existing holes. Angle, bracket, fastener and torque sizes require an approved structural drawing.

The bunk-bed frame URDF has no built-in ladder geometry. The ladder from `share/` remains the same separate scene object, now placed at the right short end rather than along the long side. It is centered across that end, with both top hooks aligned to the first short-end guardrail bar; the drawers and trundle remain clear. Touch or click the bed or ladder to choose its rotation target; drag the ladder to move it. It is loaded as a movable scene body. Rotate X, Y or Z immediately rotates the last selected object and starts automatic rotation around that axis; select the same axis again to stop. The room remains stationary. The visual contact is not an engineered or certified joint.

The **Bed** category contains the **bunkbed-2up-2down-steel** and **bunkbed-2up-2down-wood** variants, plus the separate rear-aligned double-lower/single-upper model at `models/bed/rear-aligned-bunk/`. The new model was imported from `share/rear_aligned_bunk/` and has four movable joints: three drawers and the pull-out trundle. Its supplied dimensions and integration limits are documented in [REAR_ALIGNED_BUNK_MODEL.md](REAR_ALIGNED_BUNK_MODEL.md). The wood variant is a separate package at `models/bed/bunk-bed-wood/` with the same layout, bedding, drawers and standalone metal ladder; its frame and guardrails use a warm wood finish.

Use the icon-only Exit button at the far right of the header to close the viewer.

The steel model includes prominent regular silver factory-hole/fastener details along its front rails and posts, while the wood model keeps its bars smooth. The viewport uses a neutral indoor room scene with a floor, rear and side walls, a ceiling light fixture and a warm landscape painting mounted on the open side wall away from the bed.

For the shown 270 cm room ceiling, both bunk variants split the usable vertical clearance evenly: 76.5 cm from the lower mattress to the upper deck and 76.5 cm from the upper mattress to the ceiling. The upper mattress top is 193.5 cm and the upper guardrail top is 214 cm. This is a visualization layout, not confirmation of local building-code or bunk-bed safety compliance.

To change a wood finish, click or touch a wooden frame member, slat or drawer surface in the viewport. Choose natural oak grain, honey oak, walnut, light ash or a custom solid color. The finish is applied to the clicked wood component while metal fittings keep their original appearance. The vertical palette button reopens the finish chooser for the last selected wood component; clicking a pillow or mattress still opens its color picker. Drawer movement remains available through the movement controls and by clicking its non-wood handle. **Reset view** restores the model's original materials and colors.

## Current implementation limits

The viewer renders beveled UV-textured OBJ/MTL furniture through PyBullet TinyRenderer on a white studio background. `RENDER_QUALITY=ultra` supersamples the viewport at 4× before downscaling for a sharper display, up to 3840 × 3072; set it to `high`, `medium` or `low` in `config/.common-env` if the computer is slow. Automatic X/Y/Z rotation is capped to 10 fps and uses a temporary 1.5×/1920 × 1536 preview; it returns to the configured full quality as soon as rotation stops. It does not yet provide GLB/PBR rendering, normal maps, advanced lighting or collision-aware motion. Dimensions include targets and provisional geometry; the viewer does not certify structural or manufacturing safety.
