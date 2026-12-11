# Verification record

## Current model package

The model specified by `BUNK_BED_MIXED_3D_MODEL.md` is implemented at `models/bed/bunk-bed-mixed-steel/`. It has one database row and five movable joints: three front drawers, one upper mattress slide and one pull-out bed. The upper and lower mattresses are 200 x 150 x 25 cm. The upper support remains 90 cm wide, leaving 30 cm mattress overhang per side per the requested mattress-only widening. To match the shared image, the pull-out bed starts at its 90 cm deployed home. The frame renders at 235 cm; the upper guard is 23 cm above the mattress versus the 30 cm target.

## Checks completed

| Check | Result |
|---|---|
| SQLite integrity | Passed (`ok`) |
| Bilingual metadata | 21 dimension rows; 42 English/Arabic labels; notes and joint labels included |
| PyBullet URDF load | Passed; 14 URDF joints total, including 5 movable joints |
| Movable ranges | Drawers and upper mattress 0-0.40 m; pull-out bed 0-1.60 m |
| Touch picking | Upper mattress and its fixed pillow child both resolve to the upper mattress slide joint |
| Frame envelope and connections | PyBullet frame AABB is -0.001 to 2.351 m high; upper frame span is 0.90 m (versus 1.52 m lower support); continuous outer corner posts remain at full width; 1.50 m upper guardrails now enclose the mattress and pillows while the deck support remains 0.90 m |
| Thumbnail rendering | Actual URDF rendered through TinyRenderer at the deployed trundle home; compared visually against the shared reference |
| Image comparison | Three long-side guard rails, four ladder treads, an 18 cm final step to the deck, 90 cm upper support, 150 cm upper mattress with guard rails enclosing both pillows, continuous outer corner posts, three equal drawers, right short-end ladder opening and deployed trundle compared visually against the reference |
| Drawer layout | Three 62 cm fronts evenly span 192 cm of usable lower-bed length; each body is 149 cm deep with 155 cm total envelope inside the 160 cm frame width |
| Ladder mount | Shifted 15 cm toward the near/front corner on the right short end; 48 cm guard opening follows its position; top plates overlap deck beam |
| Texture assets | Royal-blue quilt, pale trundle quilt and bright oak grain maps used; reference image preserved under the model package |
| GLB/PBR support | Not supported by the existing viewer; OBJ/MTL diffuse textures are used and this limitation is disclosed |
| Camera fit | Viewer fits the active model bounds using its current camera aspect ratio |
| Visible desktop viewer | Relaunched with dimensions at the left of the viewport and view controls at the right |
| Material overlay | Added a top-bar toggle that swaps the live model viewport for a bilingual material guide and returns to the same model view; includes Amazon searches for frame, drawer, ladder, deck and hardware materials |
| Material overlay smoke check | Passed Python compilation and offscreen Qt checks for toggle in/out, Arabic/English relabeling and retaining the selected overlay |
| Material photo tiles | Six cropped photos from `assets/material-samples.png` are used as illustrative material-category examples; the updated recommendations specify aluminum-alloy frame, ladder and deck components with stainless-steel hardware. |
| Material search selections | Main frame card now shows the square-tube material sample, targets 8 ft (96 in) stock to cut each 210 cm side rail, separates the frame-tube and connector searches, and explicitly marks the screenshot's 48 in and 24 in results as too short. Amazon inventory, alloy certificates, section size, wall thickness and bed-load ratings remain unverified. |
| Build connector consistency | Updated the connection-detail image to show one consistent blue perforated L-gusset shape in each joint example. |
| Build guide | Added separate bilingual Build window with eight frame assembly steps, structural-design limits and a link to CPSC bunk-bed guidance |
| Build guide smoke check | Passed Python compilation and offscreen Qt checks for separate window visibility, all eight steps, and English/Arabic relabeling while open |
| Detailed aluminum build-guide update | Superseded by the visual build guide below; the guide does not infer cut lengths, tube sections, wall thicknesses, joining details, or load ratings. |
| Visual build-guide update | Uses the four accurate progressive 3D frame stages, two stages per page, preserving image aspect ratio and placing dimensions, material and tool labels outside the image. |
| Guardrail-stage correction | Replaced the visual storyboard so the fourth stage places the three horizontal guardrails on the upper deck perimeter only, with a front-right ladder-access opening. |
| Build-step detail view | Added per-step zoom dialogs with an enlarged 3D reference, selected tube-profile and fastener visuals, plus the step's tool list. |
| Frame-connection detail | Updated the no-drill connection board to factory-perforated aluminum L-angle with external corner/gusset/ladder brackets, bolts, washers and nylon-lock nuts through existing holes. |
| Ladder placement | After the shared-image review, moved the existing ladder from the long side to the right short end, centered it across the end, and aligned both top hooks with the first end guardrail bar. Its saved end coordinate x=1.45 m is retained; y is centered at 0 m. Longitudinal scale is 1.1541×. TinyRenderer visual inspection confirmed the placement. |
| Ladder correction | Updated the straight ladder to match the shared close-up: two compact curved top hooks, one on each side rail; no tall handhold geometry. |
| Ladder mount | The paired hooks visibly hang over the upper rail. Hook dimensions, the upper rail and any lift-off retainer still require qualified structural and child-safety approval. |
| Header simplification | Removed the Library, Move and Info header controls; Material, Build, Language and Print remain as icon-only controls. |
| Viewport resolution | Added configurable 1×/1.5×/2×/3× TinyRenderer supersampling and set the default to `ultra` (3×), with a 2560 × 2048 internal-render cap. Runtime visual/performance validation remains pending. |
| Category library | Moved the bunk-bed package into `models/bed/`, added `models/dining/` and `models/living/`, and added a top-bar category filter populated from scanned folder names. |
| Header controls | Replaced the Library, Move and Info text controls with accessible icon-only buttons and retained localized tooltips. |
| Material/Build visibility | Material and Build labels are shown beside their icons so both header actions are visible without relying on tooltips. |
| Windows initialization script | Added `config/init_windows.bat` for Windows Python/package setup without a project-local virtual environment. |

## Rear-aligned model import

| Check | Result |
|---|---|
| Package import | Added `models/bed/rear-aligned-bunk/` from `share/rear_aligned_bunk/`, preserving the updated URDF and mesh assets; registered one SQLite model row and copied the supplied closed-state render as its thumbnail. |
| SQLite | Passed integrity check; includes English/Arabic model names, five supplied dimensions, translated dimension labels, and translated labels for all four movable joints. |
| Viewer discovery and load | Passed offscreen viewer scan: model appeared among three packages; PyBullet loaded the URDF, all 17 visual shapes resolved to mesh files, and the four prismatic controls were detected. |
| Known URDF limits | PyBullet emitted missing-inertial warnings; the supplied URDF has no collision geometry. It remains a visual model and is not validated for dynamics, collisions, construction, or structural safety. |

## Latest changes

| Check | Result |
|---|---|
| Ladder removal | Removed the ladder URDF link, fixed joint, visual geometry, collision geometry, and four ladder-specific mesh/material assets. |
| Lower side guardrail | Replaced the two lower short-side guard segments with one continuous 1.50 m guardrail, including matching collision geometry. |
| Separate ladder object | The existing ladder remains a separate URDF scene object, now attached at the right short end rather than along the drawer/trundle long side. It remains pointer/touch draggable and uses the existing X/Y/Z toolbar controls. |
| Ladder rotation body | Load scene objects as non-fixed movable bodies so drag and X/Y/Z orientation updates are applied directly to the ladder. |
| Ladder rotation smoke check | Passed: loaded the model offscreen, selected the standalone ladder, triggered Rotate X, and verified that its PyBullet base orientation changed. |
| Automatic axis rotation | Restored automatic X/Y/Z rotation: selecting an axis starts the timer and selecting it again stops it. It rotates the selected movable ladder, or the bed itself when no ladder is selected; the room remains stationary. |
| Rotation performance | Motion uses a temporary 1× preview capped at 1280 × 960; stopping returns to the configured static quality. |
| Bed variants | Renamed the model cards to `bunkbed-2up-2down-steel` and `bunkbed-2up-2down-wood`; placed the wood package at `models/bed/bunk-bed-wood/`. The wood frame is distinct while its external metal ladder remains unchanged; the model-load/render smoke check passed. |
| Exit control | Added an icon-only Exit button to the header. |
| Steel distinction and room environment | Added regular factory-hole visual details to the steel-only frame. The generic scene now includes a floor, two walls, framed wall art and a ceiling light fixture; the steel room scene smoke check passed. |
| Room-art placement | Replaced the blue black-framed placeholder with a warm landscape painting on the empty side wall, away from the bed. Enlarged the steel-only factory-hole details and changed them to bright metal for clear contrast. |
| Ladder/guard contact check | Passed PyBullet load and transform check: both hook centers resolve to (0.98, -0.23, 2.13) m and (0.98, 0.23, 2.13) m on the first short-end guardrail bar; base is (1.45, 0, 0) m. |
| Bedding color tool | Clicking a pillow or mattress opens the native color picker. The chosen color replaces the selected link's texture with a solid PyBullet visual color for the current session; the solid-color override smoke check passed. |
| Reset color restoration | Reset reloads the active model after a color change, restoring original URDF textures and colors; the reset-color smoke check passed. |
| Viewport resolution | `ultra` rendering now uses 4× supersampling, with a 3840 × 3072 internal-render cap (previously 3× and 2560 × 2048). Runtime visual/performance validation remains pending. |
| Shared 270 cm ceiling layout | Lowered upper supports, slats, mattress, guardrails, related fastener details and upper pillows by 18.5 cm in both variants. This gives 76.5 cm each above the lower and upper mattresses under the illustrated 270 cm ceiling; the portable ladder is uniformly scaled to 0.91315 to meet the lowered guardrail. |
| Build structure views | Added a first Build page with front, side and top dimensioned elevations. Red lines display each elevation's overall dimensions; blue component envelopes place compact live PyBullet AABB measurement labels directly on their objects, without a table or detached callouts. On-object labels use collision detection and are suppressed if an overlap cannot be avoided. |
| Wood finish selection | Single-click/tap opens or closes movable parts; double-click/double-tap a wood, pillow or mattress surface to open its finish/color picker. The palette button also opens the picker for the selected surface. Oak grain is offered in natural, honey, walnut and light-ash tints, plus custom solid color. Wood visuals sharing URDF links with non-wood parts are separated into fixed child links at load time, preserving original model files and keeping hardware colors unchanged. |
| Wood finish smoke checks | Source compilation passed. Offscreen Qt/PyBullet loaded all three registered models and confirmed that changing wood colors leaves non-wood visuals unchanged. The Natural Oak dialog action loaded the oak texture and rendered. Drawer hardware child links still map to their original movable drawer joints. |
| Viewport fit | Camera fitting now uses the actual view aspect ratio and filters out room/wall/floor objects while checking the model bounds, preventing the environment from forcing the bed to the maximum camera distance. Visual desktop verification remains pending. |
| Movable-part response | Drawer/trundle motion uses elapsed time rather than a fixed number of rendered frames; slow frames no longer prolong the requested duration. The automatic duration is now configured to 1.6 s with quintic easing and capped travel. The single-click wait remains capped at 300 ms to distinguish it from double-click finish/color selection. |
| Model-switch fitting | Replaced the 0.1 m linear camera-fit scan with an 8-step binary search using a compact render probe, reducing the number of offscreen renders during each model switch. `git diff --check` passed; runtime verification remains pending because Python is unavailable on this PATH. |
| Grey-connected import | Added `models/bed/grey-connected/` from `share/grey-connected/`, including all 17 referenced OBJ meshes and a SQLite library entry with English/Arabic model and joint labels. The source URDF declares three drawer slides and one trundle slide. No dimensions were supplied, so no dimensions were added. |
| Curved-gray import | Added `models/bed/curved-gray-bunk/` from `share/curved_gray_bunk/`, including all 17 referenced OBJ meshes and a SQLite library entry with English/Arabic model and joint labels. The source URDF declares three drawer slides and one trundle slide. No dimensions were supplied, so no dimensions were added. |
| Double-curved import | Added `models/bed/double-curved-bunk-90cm/` from `share/double_curved_bunk_90cm/`, including its supplied thumbnail, all 20 referenced OBJ meshes, and a SQLite library entry with English/Arabic model and joint labels. The source URDF declares three drawer slides and one trundle slide. No dimensions were supplied, so no dimensions were added. |
| Double-curved update | Synced the revised double-curved URDF, steel frame mesh, and five steel material files from the supplied package. The imported package now matches all current supplied source files; its 20 mesh references, four slides, and thumbnail were rechecked. |
| Grey-connected and curved-gray thumbnails | Added generated studio catalogue thumbnails at `models/bed/grey-connected/thumbnail.png` and `models/bed/curved-gray-bunk/thumbnail.png`, then registered `thumbnail.png` in each package database. These previews illustrate the supplied model variants; they are not dimensional or structural evidence. |
| Curved-gray side-ladder import | Added `models/bed/curved-grey-bunk-side-ladder/` from `share/curved_grey_bunk_side_ladder/`, including its supplied thumbnail, all 21 referenced OBJ meshes, and a SQLite library entry with English/Arabic model and joint labels. The source URDF declares three drawer slides and one trundle slide. No dimensions were supplied, so no dimensions were added. |
| Curved-gray side-ladder update | Synced the revised `frame_steel.obj` and supplied thumbnail from `share/curved_grey_bunk_side_ladder/`. The imported package now matches all current supplied source files; its 21 mesh references, four slides, and thumbnail were rechecked. |
| Curved-gray side-ladder front extension | Extended the three drawer bodies across the usable front-frame span (`x=-1.00…1.60 m`), while retaining their independent handles and movement joints. Extended both mattress meshes to the same front span. The fixed frame drawer-slide mesh now spans `x=-1.008…1.608 m`; each drawer retains a matching moving slide mesh, providing visible fixed and moving rail geometry for slide-in/slide-out motion. |
| Curved-gray side-ladder rolling trundle | Extended the bottom pull-out mattress to `x=-1.008…1.608 m` and its supporting steel tray to `x=-1.018…1.618 m`, matching the usable front span. It remains attached to the existing `trundle_joint` (1.65 m travel) and uses the package's existing ground-level rubber roller-wheel mesh. |
| Directory-based model labels | Changed viewer model labels to use each database package's parent-directory name directly. Model cards, the selected-model header, library rows, and print titles no longer map display names through `models` or `model_text`. |
| Imported-model overall dimensions | Added bilingual, provisional overall length/depth/height rows for every imported package that previously had no dimensions. Values are calculated from the supplied OBJ visual-mesh envelopes: curved side-ladder `339 × 167 × 216 cm`, curved 2-up/2-down `278 × 236 × 217 cm`, grey-connected `278 × 236 × 217 cm`, and double-curved `225 × 178 × 220 cm`. They are display measurements only, not certified dimensions. |
| Wood bunk embedded ladder | Moved the wood bunk's portable ladder from its separate `scene_objects` registration into `bunk_bed_wood.urdf` as a fixed child of the frame, retaining its placement, rotation, and display scale. The old scene-object row was removed, preventing a duplicate ladder and ensuring the ladder follows bed-frame rotation. XML and SQLite checks confirm one fixed ladder link/joint and no remaining wood-model scene object. |
| Steel and wood first-rail ladder mount | Positioned both embedded ladders on the right short side. The first continuous guard rail is the topmost rail at `z=2.14 m`. With each fixed-joint origin at `(1.40918036112516, 0, 0.081789255218167)` m and 90° yaw, the visible hook tops calculate to `(0.980000, -0.210025, 2.140000)` m and `(0.980000, 0.210025, 2.140000)` m—on that rail, clear of the mattress. |
| Per-component dimensions | Calculated provisional X × Y × Z bounds for every geometry-bearing link in all seven registered bed models: 64 component rows in total. Bounds include URDF visual origins and mesh scales; OBJ vertices and URDF box/cylinder visuals were measured in SI units and stored in cm with bilingual SQLite labels. The dimensions panel now lists every row and shows its provisional/target/verified status. Combined links (for example the frame, fastener sets, and pillow/slat assemblies) are reported as one envelope. These are visual-model bounds, not verified manufacturing sizes. |
| Build dimensioned views | Corrected the Build view camera fit and top-view projection. Offscreen rendering checked Front, Side, and Top for all seven registered bed models: each model produced three tabs, visible model geometry, and dimension marks; base pose and joint values were unchanged after view generation. The temporary top-view transform avoids TinyRenderer's vertical camera pole. |
| Shiny metal finish | Applied brightened diffuse color and full white specular reflection to metal-only visual shapes, with a stronger directional specular light in viewport and Build renders. URDF material names, mesh filenames, and OBJ material names identify metals; fabric and wood are left unchanged. All seven bed models load with 123 metal visual shapes receiving the finish; the grey-connected model render was visually reviewed. |
| Mattress and room colors | White lower, upper and trundle mattress meshes in the double-curved model receive a soft blue tint; other mattress colors are retained. Styled the room in muted sage and blue-gray, with warm-stone floor tiles and dark grout, and updated the painting to a walnut frame and muted landscape palette. Room-body colors are composited after rendering to prevent TinyRenderer lighting from washing them out. PyBullet visual-shape inspection confirmed all three white mattress meshes receive the tint. |
| Double-curved trundle click | Clicking the double-curved model's pull-out trundle link now toggles its eased open/close movement. Travel remains capped at 1.20 m to retain overlap with the frame; the Movement controls offer the same action. |
| Movable-part animation | Increased automatic movement duration to 1.6 s, scaled shorter moves by travel distance and applied quintic ease-in/ease-out. Motion renders at a temporary 0.6× preview size capped at 800 × 600 for faster redraws, then restores static quality. Drawers and sliding mattresses use their model-defined travel; trundles extend up to 1.20 m so they remain visibly supported by the frame. Viewport toggles, Movement open/close buttons and reset animate smoothly; manual slider dragging remains direct. |
| Full-depth drawers | Extended the three drawer meshes in the curved 2-up/2-down front-ladder, curved 2-up/2-down side-ladder, and straight 2-up/1-down front-stair models from 55.3 cm to 147.3 cm deep, stopping 19 cm short of the far inner frame rail. Their per-component SQLite dimensions were updated to match. Existing deep drawers in other bed models were already at full side depth. |
| Lower drawer and mattress pose | Audited the bed URDFs: lower mattresses are fixed, and drawer/pull-out joints translate along the depth axis with zero joint rotation. The steel and wood double-bunk packages previously started with the pull-out bed extended 90 cm; their home position is now fully stowed at 0 cm, flush under the frame. Their open limits are unchanged. |
| Steel bunk embedded ladder and thumbnail | Moved the steel bunk's portable ladder into `bunk_bed_mixed.urdf` as a fixed child of `frame`, using the same right-side rail mount as the wood model; removed its separate scene-object row to prevent duplication. Replaced `models/bed/bunk-bed-mixed-steel/thumbnail.png` with an updated catalogue image showing the steel model's rail-mounted ladder. |

## Unresolved checks

- Desktop viewer launch and visual inspection of the model card and fixed bilingual dimensions.
- Desktop visual inspection of the updated photo tiles at small window sizes; Amazon search links are constructed in-app but have not been opened or checked for live inventory.
- Desktop visual inspection of the Build structure-view tabs, tables and their behavior when changing the interface language while the window is open.
- Runtime syntax and UI smoke verification for the detailed aluminum build-guide update: the workspace has no `.venv` and the available Windows Python executable could not be launched by the sandbox (`Access is denied`). `git diff --check` passed.
- Validate drawer/trundle clearances at closed, intermediate and full travel; collision blocking is not implemented.
- Confirm the 235 cm rendered frame and 23 cm upper guard against the shared reference; the specification target for the guard is 30 cm.
- Review trundle width and 35 cm compartment clearance with platform and wheel geometry.
- Component bounds are axis-aligned envelopes of each URDF link's visual geometry; they do not separate multiple items grouped under one link, and they do not establish cut sizes, clearances, or structural safety.
- TinyRenderer remains flatter than the reference CGI and does not provide PBR materials, normal maps, soft studio shadows or metallic response. Print/export output and performance remain unverified.

This is a visualization model, not a structural design or safety certification.
