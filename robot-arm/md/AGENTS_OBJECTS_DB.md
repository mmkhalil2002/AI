# AGENTS_OBJECTS_DB.md — Object catalog and terrain interaction

## Scope and precedence
Implement in the Windows PySide6/PyBullet client and shared robot library. This specification replaces generic object dimensions, object-size editing menu and old checkbox-based object creation in earlier specifications. Preserve automatic robot-based terrain sizing, robot model selection, camera tracking, existing zoom/view controls and hardware safety. No physical robot motion or physical object movement is triggered by a GUI click or drag.

## Database
Use repository-root `objects_db/`, resolved relative to project root, not current working directory. Load `index.json` and one JSON profile per shape/color combination. Images are relative SVG paths inside `objects_db/images/`; render with QtSvg. Reject duplicate IDs, invalid dimensions, missing images and path traversal. Display useful errors; do not silently substitute dimensions. Source product images are in `references/`. JSON is the catalog source of truth; runtime instances have unique UUIDs and separate pose/state. Catalog files remain unchanged when instances are moved or deleted. Optional shared .env setting `OBJECTS_DB_DIR=objects_db`; `OBJECT_SELECTION_TIMEOUT_MS=5000`. Store all lengths in mm, convert to meters only at PyBullet boundary.

| Shape | Dimensions (mm) | Kit count |
|---|---|---:|
| Cube | 18 × 18 × 18 | 40 |
| Parallelepiped | 24 × 22 × 18; shear unknown | 5 |
| Cuboid | 22 × 18 × 18 | 5 |
| Cone | diameter 20, height 20 | 5 |
| Sphere | diameter 18 | 5 |
| Triangular prism | base 34, indicated side 24, depth 18; triangle height unknown | 5 |
| Cylinder | diameter 18, length 36 | 5 |

Create all seven shapes in yellow, red, blue, green and pink (35 profiles). Colors are approximate display values; physical availability per shape/color is unknown. Counts apply to shapes across colors, not each variant. Allow unlimited simulated copies. Images are illustrative vector thumbnails, not product photos. Mass, friction and missing geometry are unverified. For simulation only, use a documented provisional right-angle box for parallelepiped and symmetric triangle with two 24 mm sides (height sqrt(24²−17²) mm) for prism. Mark approximations visibly; do not use them for automatic hardware grasp until measured. Use explicit provisional simulation mass/friction settings, never present them as measured.

## Object library GUI
Use a QScrollArea with vertical scrollbar and a four-column grid; exactly two complete rows (eight tiles) visible at normal size, remaining rows scroll vertically. No horizontal scrollbar. Maintain tile dimensions and two-row viewport on resize; use compact labels and thumbnails, accessible names and dimension tooltips. Use the exact display order in index.json; never sort by shape or color. Cycle through cube, cuboid, cone, sphere, cylinder, triangular prism and parallelepiped, selecting unused color variants on each pass. Every row must contain distinct shapes, including the final partial row. The first eight tiles are cube_blue, cuboid_red, cone_yellow, sphere_green, cylinder_blue, triangular_prism_yellow, parallelepiped_pink, cube_red. Clicking/tapping a tile immediately creates a new instance at a collision-free, reachable terrain location; keep catalog tile in place. If no valid placement exists, show message and create nothing. No modal dialog. Display real size in simulation, not thumbnail scale.

## Selection and drag
Single selected instance at a time. Mouse press or touch selects via camera ray picking against instance collision geometry; highlight with bright blue outline (#168BFF), not recoloring the object. On press cancel pending deselection timer. Drag using ray intersection with terrain plane and preserve initial grab offset; constrain full footprint to terrain, avoid base, tags, robot and other objects. Keep last valid pose when invalid; no teleport through obstacles. Temporarily suspend dynamics for dragged instance, preserve orientation, settle on release and restore physics. Use actual geometry support height; cylinder default horizontal, cone upright. Do not move camera while dragging; preserve existing camera gestures outside objects. On release start single-shot 5000 ms timer; outline stays visible until timeout. New selection replaces previous and restarts timer on release. Use instance ID/generation token so stale timers cannot clear new selections. Clicking toolbar must not clear selection before action. Clear selection on empty terrain click, deletion or scene reset. Touch cancel safely ends drag and starts timer.

## Toolbar and deletion
Add trash icon next to existing zoom in/out, fit/reset and other existing controls; accessible label Delete selected object. Disable when no selected instance or when dragging/held by robot. On click remove selected instance from scene, physics, instance registry and simulated tracking state atomically; cancel timer, clear outline and selection. Never delete JSON or image. No hardware movement or claim that a real object disappeared. In Simulator + Actual Robot mode camera-observed objects are read-only physical observations; GUI drag/delete applies only to virtual instances and cannot overwrite real tracking. Block automatic hardware grasp of virtual-only objects. If an object is currently grasped, reject deletion until safely released.

## Shared API and tracking
Expose list_object_profiles(), get_object_profile(profile_id), add_object(profile_id, pose=None), select_object(instance_id), move_object(instance_id, x_mm, y_mm), delete_object(instance_id), get_objects(). Return explicit errors for invalid IDs, poses or state. Keep profile ID, instance UUID, color, dimensions, pose, source (virtual/observed), selection state separate. Integrate existing camera/AprilTag detection; use visual shape/color and calibrated pose, not simulator truth for detection. Identical objects require independent track IDs; do not assume color alone identifies a profile. Grasp width depends on orientation, geometry and clearance, not longest dimension alone. Hardware requires verified geometry and existing safety checks.

## Acceptance tests
- Load exactly 35 valid profiles and 35 image assets; source kit counts sum to 70.
- Four columns, two visible rows, every row has distinct shapes, all 35 profiles appear exactly once in index order, scroll reaches all profiles; click twice creates distinct IDs.
- Drag mouse/touch at multiple zoom levels; full footprint stays in terrain; collision invalid poses rejected.
- Blue outline appears on press, persists for five seconds after release, clears on timeout; stale timer cannot clear newer selection.
- Trash works during selection grace period, disables after timeout; only selected instance removed, database unchanged.
- Physics resumes on release; held objects cannot be deleted; camera observations cannot be dragged/deleted as physical objects.
- Existing zoom, automatic terrain sizing and robot selection continue to work. Document changes in client/library README and verification report. Do not claim implementation or hardware tests passed until actually executed.
