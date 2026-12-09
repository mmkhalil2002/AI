# Furniture Viewer

## Start on Windows

1. Run `config\init_windows.bat`. It installs Python 3.12 with `winget` when needed, then installs the packages in `requirements.txt` into your system Python.
2. Run `config\run_viewer.bat`.

`config\install.bat` remains available when Python is already installed; it only installs the Python packages. Neither Windows script requires a project-local `.venv`.

The library is organized by room category: `models/bed/`, `models/dining/`, and `models/living/`. The top-bar Category menu filters the model library to one of these folders. Model cards, headers, and print titles use the package directory name rather than a database title; rename the package directory to rename its displayed label. The current double-width lower bunk and single-width upper bunk steel package is under `models/bed/bunk-bed-mixed-steel/`; it opens with the pull-out mattress deployed 90 cm to match the supplied reference. Add future packages to the appropriate category using the contract in [FURNITURE_3D_VIEWER.md](FURNITURE_3D_VIEWER.md).

The labeled **Material** button in the top bar toggles a materials guide over the viewport and returns to the live model when clicked again. The main-frame card shows the square-tube sample, requires at least 8 ft (96 in) stock to cut a 210 cm side rail, and separates the structural 6061-T6 frame-tube search from the corner-gusset search. It explicitly flags the shared Amazon results at 48 in and 24 in as too short for the long rails. Other cards name the drawer, ladder, deck and fastener materials. Amazon stock, alloy certificates, frame section, wall thickness and bed-load ratings are not verified; an engineer must approve the complete frame before purchase or use.

The labeled **Build** button opens a separate, bilingual visual assembly window. Its first page provides front, side and top structure drawings. Red dimension lines mark the overall dimension of each elevation, while blue component envelopes carry compact model-derived dimension labels directly on their objects. Labels use collision detection and are omitted where a small or overlapping part cannot be labelled clearly. It then presents four progressive frame stages—base frame, posts, upper frame and guardrails—in groups of two. The connection detail uses the same blue perforated L-gusset shape in all three joint examples, with bolts, washers and nylon-lock nuts through existing holes. Angle, bracket, fastener and torque sizes require an approved structural drawing.

The steel and wood bunk-bed packages embed their ladders as fixed child links of their respective frame links, with the visible hook tops placed on the first/topmost continuous right-side end guard rail so each ladder rotates with its bed frame and remains clear of the mattress. Their visual contacts are not engineered or certified joints.

The **Bed** category contains the **bunkbed-2up-2down-steel** and **bunkbed-2up-2down-wood** variants, the separate rear-aligned double-lower/single-upper model at `models/bed/rear-aligned-bunk/`, **Grey-connected bunk bed** at `models/bed/grey-connected/`, **Curved gray bunk bed** at `models/bed/curved-gray-bunk/`, **Curved gray bunk bed — side ladder** at `models/bed/curved-grey-bunk-side-ladder/`, and **Double-curved bunk bed (90 cm)** at `models/bed/double-curved-bunk-90cm/`. The grey-connected, curved-gray, curved-gray side-ladder, and double-curved imports each have four movable joints: three drawers and the pull-out trundle; their supplied sources have no verified dimensions, so none are shown as facts in the viewer. All four have catalogue thumbnails: the side-ladder and double-curved packages supply their own, while the grey-connected and curved-gray packages use generated furniture previews. The rear-aligned model's supplied dimensions and integration limits are documented in [REAR_ALIGNED_BUNK_MODEL.md](REAR_ALIGNED_BUNK_MODEL.md). The wood variant is a separate package at `models/bed/bunk-bed-wood/` with the same layout, bedding, drawers and embedded metal ladder; its frame and guardrails use a warm wood finish.

Use the icon-only Exit button at the far right of the header to close the viewer.

The steel model includes prominent regular silver factory-hole/fastener details along its front rails and posts, while the wood model keeps its bars smooth. The viewport uses a neutral indoor room scene with a floor, rear and side walls, a ceiling light fixture and a warm landscape painting mounted on the open side wall away from the bed.

For the shown 270 cm room ceiling, both bunk variants split the usable vertical clearance evenly: 76.5 cm from the lower mattress to the upper deck and 76.5 cm from the upper mattress to the ceiling. The upper mattress top is 193.5 cm and the upper guardrail top is 214 cm. This is a visualization layout, not confirmation of local building-code or bunk-bed safety compliance.

In the viewport, a single click or tap opens or closes a movable part. Double-click or double-tap a wood, pillow or mattress surface to change its finish or color. Wood offers natural oak grain, honey oak, walnut, light ash or a custom solid color; metal fittings keep their original appearance. The vertical palette button also reopens the chooser for the last selected component. **Reset view** restores the model's original materials and colors.

## Current implementation limits

The viewer renders beveled UV-textured OBJ/MTL furniture through PyBullet TinyRenderer on a white studio background. The default `RENDER_QUALITY=high` supersamples static images at 2×; `ultra` uses 4× up to 3840 × 3072. Motion uses a responsive temporary 1× preview capped at 1280 × 960, then returns to the selected static quality. It does not yet provide GLB/PBR rendering, normal maps, advanced lighting or collision-aware motion. Dimensions include targets and provisional geometry; the viewer does not certify structural or manufacturing safety.
