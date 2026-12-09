# Metal bunk bed: double upper and lower — revised image-matched model

Replace the existing mixed-width model specification with this revision. Keep its existing model identity, database location and thumbnail card; do not modify the separate all-metal variant or add model-specific code to the universal furniture viewer. The supplied image is the visual reference, not a dimensionally accurate engineering drawing.

## Dimensions

All dimensions are in cm. Store canonical geometry in meters and convert to cm for display. Use Western numerals in both languages.

| Component / English | العربية | Target |
|---|---|---:|
| Main frame length | طول الهيكل | 210 |
| Main frame width | عرض الهيكل | 160 |
| Upper deck support span | عرض دعامة المستوى العلوي | 90 |
| Overall frame height (post top) | الارتفاع الكلي للإطار | 235 |
| Upper guardrail top | أعلى حاجز الحماية العلوي | 214 |
| Upper double mattress (L × W × T) | مرتبة علوية مزدوجة لشخصين | 200 × 150 × 25 |
| Lower double mattress | المرتبة السفلية لشخصين | 200 × 150 × 25 |
| Pull-out mattress | المرتبة الإضافية القابلة للسحب | 200 × 150 × 25 |
| Each of three drawers (W × D × H) | أبعاد كل درج | 55 × 45 × 20 |
| Trundle compartment | ارتفاع حيز السرير الإضافي | 35 (proposed) |
| Vertical step spacing | المسافة الرأسية بين الدرجات | 18 nominal |
| Guardrail above mattress | ارتفاع حاجز الأمان فوق المرتبة | 30 |
| Lower clear headroom | الخلوص فوق المرتبة السفلية | 76.5 (shared ceiling allocation) |

The image specifies mattress sizes and height; the remaining dimensions are retained or proposed design parameters. Use three equal 62 cm drawer fronts with 3 cm gaps across the 192 cm usable lower-bed length. Each drawer body is 149 cm deep, with an overall front-to-back envelope of about 155 cm that fits inside the 160 cm outer frame width and corner posts. Widen only the upper mattress to 150 cm; leave the upper support and frame geometry unchanged at 90 cm, giving 30 cm of mattress overhang per side.

### Resolve dimensional conflicts explicitly

Use this vertical stack for a 270 cm ceiling: trundle compartment 0-35; drawer zone 35-55; lower support 55-61; lower mattress 61-86; lower clear headroom 86-162.5; upper support 162.5-168.5; upper mattress 168.5-193.5; upper clear headroom 193.5-270. This divides the available seated-space clearance equally at 76.5 cm per level. Upper guard top is 214 cm, leaving 20.5 cm above the mattress. Include wheel, platform and running clearances within the 35 cm trundle zone. Check actual usable internal width and length, including posts and fasteners.

## Metal frame layout and CGI appearance

- Match the reference matte charcoal-black powder-coated steel, beveled rectangular tubes, visible silver bolts and realistic joints. Keep all four outer corner posts continuous at the full lower-bed width, as in the reference. Make the upper mattress deck and support span 90 cm wide and connect the narrow deck crossmembers to the outer posts with short steel bridge members. No floating mattress or unsupported rail. Keep the visible long-side guard as three horizontal rails with connected end posts, not a dense vertical grid.
- Upper and lower beds: royal-blue quilted 200 × 150 cm mattresses. Place two soft blue pillows side-by-side across the head short end of each level.
- Keep the upper mattress 150 cm wide as requested, while leaving the upper support at 90 cm. The mattress overhangs the support by 30 cm per side. Place the upper guard rails at the mattress edges (150 cm span) so both pillows remain inside the rails; keep the 90 cm deck support unchanged and the outer posts continuous.
- Use separate natural-wood support slats with visible gaps and central support beams; no solid slab substituted for slats.
- Guardrails surround the upper bed without a ladder access opening. Measure height from actual mattress top. Verify openings and entrapment risks.
- Keep the open space between beds free of solid infill. A restrained light-colored fixed short-end storage fascia may conceal the drawer/trundle mechanism as shown; no short-end drawers, handles or pull-out openings. Do not add decorative end boards above the lower bed.
- Three equal natural oak/orange wood drawer fronts, realistic grain, beveled edges and curved silver handles. Model actual drawer interiors and slides.
- Below all drawers, add a light lavender/white quilted spare mattress on a black wheeled platform with a centered silver pull handle. Platform, wheels and mattress move together.
- Use realistic curved pillow meshes, rounded mattress corners, quilted fabric normal maps, UV-mapped wood grain, roughness and metallic material properties, soft shadows and a clean white studio background. Avoid primitive block-only geometry, flat colors and blue simulation grids.
- Prefer GLB with named component nodes and PBR materials for Panda3D rendering where supported by the existing viewer. Retain URDF and simplified collision meshes for movement/compatibility. If the current viewer lacks GLB/PBR support, report the gap rather than silently substituting a flat render. Keep visual and collision transforms synchronized.

## Separate ladder scene object

The frame URDF remains ladder-free. The ladder reference is loaded as a separate scene object from `ladder_reference.urdf`. Place it at the right short end, centered across the end guardrail, with both top hooks aligned to the first short-end guardrail bar at x=0.98 m, z=1.945 m. Its base pose is (1.45, 0, 0) m; scale it uniformly to 0.91315 so its feet remain at floor level while its hook height follows the lowered deck. This scene placement is illustrative; the hooks are not a certified structural connection. Keep the object selectable and movable in the viewer.

## Movable parts and viewer entry

Coordinate convention: X along bed length (left to right), Y from front toward back, Z upward. Front is negative Y. Maintain existing viewer convention through an explicit transform if different.

Use fixed joints for the frame, slats, lower mattress and lower pillows. Use prismatic joints along negative Y for the upper mattress and its attached pillows (0.40 m travel), three drawers and trundle. All attached visual nodes move with their parent joint. Drawers start closed; set the trundle display home to 90 cm extended to match the shared reference. Animate with existing generic controls and enforce travel limits.

| Joint | English | العربية | Proposed travel |
|---|---|---|---:|
| drawer_1_joint | Drawer 1 | الدرج 1 | 0–40 cm |
| drawer_2_joint | Drawer 2 | الدرج 2 | 0–40 cm |
| drawer_3_joint | Drawer 3 | الدرج 3 | 0–40 cm |
| upper_mattress_joint | Upper mattress | المرتبة العلوية | 0-40 cm |
| trundle_joint | Pull-out bed | السرير الإضافي | 0–160 cm |

Validate travel against the frame, handles and other moving parts; do not allow intersecting geometry. Keep trundle wheels on floor throughout motion. Verify closed and fully open configurations and simultaneous movement; block collisions with a bilingual explanation if necessary.

Register/update the existing SQLite model row with bilingual names (Mixed bunk bed — double upper and lower / سرير بطابقين — علوي فردي وسفلي مزدوج), dimension labels, notes and joint labels. Preserve the existing schema and relative paths; inspect schema before migration and back up existing data. No duplicate model card. Generate the thumbnail from the actual model with the trundle at its 90 cm display home, not from the reference image. The universal viewer must discover this model without a hardcoded branch.

## Viewer and printing

Retain XYZ rotation, zoom, front/back/left/right/top/bottom and perspective views. Fixed dimension tables and notes must remain stationary while the model rotates, zooms or moves. English/Arabic language selection updates labels, with RTL Arabic text and unchanged geometry and joint state. Include print preview and printing/export of front, side and top orthographic views, current view and all views, with fixed bilingual dimension tables and accurate dimension annotations. Use the selected language, white background and 300 DPI output. Show actual geometry dimensions and flag provisional targets; do not bake image labels into textures.

## Package files

- `md/BUNK_BED_MIXED_3D_MODEL.md`
- `models/bed/bunk-bed-mixed-steel/bunk_bed_mixed.db`
- `models/bed/bunk-bed-mixed-steel/bunk_bed_mixed.urdf`
- `models/bed/bunk-bed-mixed-steel/bunk_bed_mixed.glb` (if supported)
- `models/bed/bunk-bed-mixed-steel/thumbnail.png`
- `models/bed/bunk-bed-mixed-steel/meshes/`, `textures/`, `reference/design.webp`

Keep `config/.common-env`, existing BAT scripts and single `python/model_3d_viewer.py`. No new standalone Python viewer or JSON configuration files.

## Review criteria

- Compare front, right side, top and perspective renders against reference and dimensional targets; verify actual upper width is 90 cm versus lower 150 cm.
- Black frame, blue quilted bedding, two pillows at the short end of each level, three wood drawers and pale wheeled trundle are visible and realistic.
- Upper rails and support slats are connected; the separate ladder scene object is positioned at the right short end and meets the first end guardrail bar.
- No drawer or trundle obstruction; test each joint independently and together at closed, intermediate and full travel.
- Verify bounding boxes, actual height, mattress support dimensions, guardrail height, and trundle clearances. Report discrepancies instead of hiding them.
- Verify database discovery, thumbnail, bilingual switching without mirroring or state reset, fixed panels and printed orthographic views.
- Preserve other furniture models and existing viewer behavior. Record runtime tests and unresolved issues in `md/VERIFICATION.md`.

All dimensions are visualization targets or provisional geometry. This specification is not a structural design or safety certification. Obtain qualified structural and bunk-bed safety review before manufacturing or use. The revised specification does not itself generate or test 3D assets.

## Ladder attachment update

The bed frame URDF has no ladder links or ladder collision geometry; the separate ladder scene URDF is stored as a database scene object. The final default base pose is (1.45, 0, 0) m at the right short end; both upper hook centers meet the first end guardrail bar. The scene object remains independently movable, so dragging it can separate the visual connection.
