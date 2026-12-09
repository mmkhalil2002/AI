# Universal 3D Furniture Viewer — implementation specification

## Scope
Furniture only. The viewer is model-agnostic and accepts external furniture packages. No robotics models or requirements.

## Architecture
Maintain exactly one viewer source file, `furnature-viewer.py`. Use Python 3, PySide6, NumPy, SQLite and PyBullet DIRECT for URDF and joint transforms, with a textured OpenGL viewport embedded in PySide6 (QOpenGLWidget, PyOpenGL) for the required CGI quality. TinyRenderer may be retained as a diagnostic fallback only. Target Windows 11 and Ubuntu 24.04. Furniture models are external packages, not hardcoded in the viewer. No Blender or VTK runtime dependency. Offline mesh authoring tools are permitted.

## Model package contract
Each package contains a SQLite database, URDF, optional STL meshes and PNG thumbnail. A database can register multiple models. Resolve paths relative to the database directory. Use SI units in URDF (meters, radians); model specifications may use centimeters. X is length, Y depth, Z up, front is negative Y. Use a fixed base for visualization.

```sql
CREATE TABLE models (
 id INTEGER PRIMARY KEY,
 name TEXT NOT NULL,
 urdf_path TEXT NOT NULL,
 thumbnail_path TEXT
);
```

The viewer reads this table read-only. Additional model-specific tables are permitted but not consumed by the current viewer. Generate URDF from model-specific parameters before loading; editing SQLite does not automatically regenerate geometry in the existing viewer. Use relative mesh paths within URDF. Include visual and collision geometry, valid link hierarchy, inertial data and unique joint names. Movable components must be separate links with revolute, continuous or prismatic joints. For prismatic joints use minimum as closed and maximum as open; define finite limits. For other joints use meaningful limits and zero home where possible.

## GUI and behavior
- Left: model library with thumbnail, name and database filename; Add Databases and Scan Folder buttons. Accept multiple .db/.sqlite/.sqlite3 files, recursively discover folders, deduplicate database paths, list every model row. Use placeholder for missing thumbnails; render a preview on selection. Desired enhancement: generate/cache all missing thumbnails without disturbing active model.
- Center: embedded 3D viewport; X+/X−, Y+/Y−, Z+/Z− rotate camera around model center in 15-degree world-axis increments; mouse drag orbits, wheel zooms. Zoom +/−, Fit, Reset Model. Front, Back, Left, Right, Top, Bottom use orthographic views; 3D uses perspective. Rotation changes viewing orientation, not physical joint state.
- Right: discover movable URDF joints automatically, create independent slider and min/max buttons per joint. Display descriptive joint names. Animate click movement over 20 precise timer ticks at a 10 ms interval. Clamp to limits. Reset returns joints to initial positions and restores camera. Switching models clears old joints and pending animation.
- Desired enhancements: readable units/current values, model-defined action labels, dimension overlays, English/Arabic labels, reload, persistent library, automatic thumbnail generation, collision-aware movement with clear blocked-motion messages. These are not present in the current source. Do not claim collision safety until implemented and tested. Use explicit model metadata or URDF, not hardcoded furniture-model-specific logic in viewer.

## Installation and usage
```sh
# Windows: config\init_windows.bat then config\run_viewer.bat
python -m pip install PySide6 pybullet numpy PyOpenGL
python python/furnature-viewer.py models/
```

## Acceptance tests
1. Load two furniture databases, including one with multiple rows; verify thumbnails, selection and no duplicates.
2. Missing thumbnail shows placeholder; invalid database or missing URDF reports an error without crashing.
3. Verify all six axis rotation buttons, mouse orbit, zoom, fit and seven preset views on an asymmetric test model.
4. Operate each movable component independently; verify limits and no unintended joint motion. Switch models during animation and reset.
5. Verify visual and collision meshes align; test component interference separately. Existing viewer uses kinematic resetJointState and does not prevent collisions.
6. Run on both target OSes and record dependency versions, screenshots and results. Runtime verification remains outstanding.

## Required project layout and configuration
```
furniture-3d/
  config/
    .common-env
    install.bat
    run_viewer.bat
  models/
    example-model/
      model.db
      model.urdf
      thumbnail.png
      meshes/
      textures/
  python/model_3d_viewer.py
  md/
    FURNITURE_3D_VIEWER.md
    AGENTS.md
    README.md
    VERIFICATION.md
  requirements.txt
```
No JSON files. All configuration in config/.common-env using plain KEY=VALUE lines, comments and blank lines; never execute the file as code. Resolve project root from the Python file or batch script location. Both batch scripts read the same file; quote paths, preserve exit codes, work from any current directory. install.bat installs requirements into the available system Python interpreter (`py -3` or `python`); run_viewer.bat uses that same interpreter and does not require a project-local virtual environment. Proposed keys: MODELS_DIR=models, ROTATION_STEP_DEG=15, ZOOM_FACTOR=1.15, RENDER_QUALITY=high, ANIMATION_MS=350. Validate values and report errors. Scan models automatically at startup; accept additional database files and folders. All documentation belongs in md/.

## Required computer graphic art rendering
The supplied reference is a quality target, not a background or a substitute for geometry. Render actual 3D geometry at every angle. Support beveled meshes, smooth normals, UV-mapped OBJ plus MTL and PNG textures alongside STL collision meshes. Use a generic asset loader and map each visual mesh to its URDF link transform; account for visual origin and scale. PyBullet remains responsible for joint transforms; the OpenGL renderer uses those transforms each frame. Support material base color, roughness, metallic response, normal maps, ambient lighting, key/fill lights, contact shadows, antialiasing and a neutral studio floor. Use perspective and orthographic projection, aspect-correct framing, and depth testing. Keep lighting consistent across views. Use a high-quality actual-model render for thumbnails, never a stock image. Cache textures and meshes; release resources on model switch. Provide quality presets and a clear fallback warning if OpenGL features are unavailable. No model-specific rendering logic in viewer. Target responsive interaction (30 fps goal at 1080p on capable hardware); measure rather than assume.

## Generic material and action metadata
Optional SQLite tables: materials(id, name, base_color_texture, normal_texture, roughness REAL, metallic REAL, r REAL, g REAL, b REAL, a REAL); visual_materials(link_name, visual_index, material_id); joint_actions(joint_name, label, min_label, max_label, home REAL). Resolve asset paths relative to database; validate finite values and reject invalid references. Use default material and generic labels if tables absent. No JSON serialization required. Keep models table backward compatible. All enhanced features are implementation requirements, not claims about the earlier Python source.

## Collision and movement
Before applying each animation increment, test collision pairs relevant to moving parts using PyBullet; exclude intentional fixed contacts and documented permitted pairs. Stop at last valid position and report obstruction. Do not equate visualization collision checks with physical safety. Model-specific interlocks must be metadata-driven, not hardcoded. Preserve camera during movement. Provide independent open/close buttons and sliders; no accidental motion of other joints.


## Mandatory fixed information panels and bilingual interface
These requirements supersede earlier optional dimension overlays and language enhancements. Use a fixed Qt widget panel outside the OpenGL viewport, with a scrollable dimension table, model title, component sizes and important notes. Use a separate fixed movement-control panel. Only the 3D viewport responds to camera rotation, zoom, pan and preset views; textual dimensions never rotate, scale, move with joints or disappear behind geometry. Keep the panel visible by default in every view. Optional projected dimension arrows are separate from the fixed text and must not replace it. Update view title on preset selection; show overall dimensions regardless of view, optionally filter supplementary rows by view. Distinguish closed frame envelope from deployed footprint and current joint travel. Use a splitter and scrolling for small windows. Style like the reference: blue section headers, high-contrast text, clear tables, red emphasis for key dimensions and warnings; no baked text in meshes or thumbnails.

Add menu `Language / اللغة` with mutually exclusive `English` and `العربية` choices. Default from LANGUAGE=en in config/.common-env (allow en/ar); switch live without rebuilding geometry, resetting camera, changing selection or interrupting joint motion. Translate menus, toolbars, tooltips, view names, model names, dimension labels, notes, movement controls, errors and status messages. Use Qt Unicode shaping and RTL layout for Arabic text, LTR numeric cells and Western digits 0–9; use cm / سم. Keep physical axes, camera directions and joint signs unchanged; never mirror geometry. Use one shared model geometry and database for both languages, not duplicate assets. Generic UI translations live in the single Python file; model-specific translations live in SQLite. Missing translation falls back to English with a diagnostic; both languages mandatory for new packages.

### SQLite extension (required for new packages)
Keep existing models table. Use these additional tables, keyed by model ID, with foreign keys to models(id). Store UTF-8 text and numeric values separately; no JSON.
```sql
CREATE TABLE model_text (model_id INTEGER NOT NULL REFERENCES models(id), lang TEXT NOT NULL CHECK(lang IN ('en','ar')), name TEXT NOT NULL, description TEXT, PRIMARY KEY(model_id,lang));
CREATE TABLE dimensions (model_id INTEGER NOT NULL REFERENCES models(id), dimension_key TEXT NOT NULL, section_key TEXT NOT NULL, value_text TEXT NOT NULL, unit TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'target', sort_order INTEGER NOT NULL, PRIMARY KEY(model_id,dimension_key));
CREATE TABLE dimension_text (model_id INTEGER NOT NULL, dimension_key TEXT NOT NULL, lang TEXT NOT NULL CHECK(lang IN ('en','ar')), label TEXT NOT NULL, PRIMARY KEY(model_id,dimension_key,lang), FOREIGN KEY(model_id,dimension_key) REFERENCES dimensions(model_id,dimension_key));
CREATE TABLE model_notes (model_id INTEGER NOT NULL REFERENCES models(id), note_key TEXT NOT NULL, lang TEXT NOT NULL CHECK(lang IN ('en','ar')), text TEXT NOT NULL, sort_order INTEGER NOT NULL, PRIMARY KEY(model_id,note_key,lang));
CREATE TABLE joint_text (model_id INTEGER NOT NULL REFERENCES models(id), joint_name TEXT NOT NULL, lang TEXT NOT NULL CHECK(lang IN ('en','ar')), label TEXT NOT NULL, min_label TEXT NOT NULL, max_label TEXT NOT NULL, PRIMARY KEY(model_id,joint_name,lang));
```
Dimension value_text is language-neutral display text (e.g. 200 × 150 × 25); authoritative geometry parameters remain numeric in component records. Section keys map to translated generic headings. Status values target/provisional/verified must be localized and visible; verified means geometry checked, not structural certification. Use bound SQL parameters and read-only database access. Existing packages lacking extension tables load with English names and a missing-metadata message; never invent dimensions. Localize joint controls by model_id and joint_name, falling back to existing joint_actions or URDF names. Keep thumbnail language-neutral and update its adjacent caption live.


## Mandatory Print and Export menu / الطباعة والتصدير
Provide localized actions for Front / أمامي, Back / خلفي, Left side / الجانب الأيسر, Right side / الجانب الأيمن, Top / علوي, Bottom / سفلي, 3D / ثلاثي الأبعاد, Current view / العرض الحالي, and All views / جميع المساقط. Allow selection of multiple views, with front, both sides and top selected by default for the standard print set. Provide Print Preview, Print, Export PDF and Export PNG. Use Qt PrintSupport (QPrinter, QPrintDialog, QPrintPreviewDialog) and QPainter/QTextDocument for page composition; use offscreen OpenGL rendering of actual geometry at print resolution, not a screenshot of the GUI. Keep one Python source file. Use orthographic projection for standard views, perspective for 3D, and the exact current camera for Current view. Snapshot joints, camera and language; standard views default to closed/home state, with an explicit current-state option. Restore the live viewport unchanged after printing or cancellation.
Compose each page with model name, localized view title, rendered furniture, projected dimension arrows where metadata supports them, fixed dimension tables, material specifications and notes. Do not fabricate dimensions; show target/provisional status and unresolved warnings. Use white background, high contrast, readable text, Western digits and cm/سم; Arabic shaping and RTL text must work without mirroring geometry. Keep numeric strings LTR. Default one view per page, A4 or Letter selectable, portrait/landscape automatic with override, 10 mm margins, fit to page without distortion, 300 DPI raster target and vector text where possible. Label drawings not to scale unless a verified scale is explicitly implemented. Exclude GUI buttons and library from output. Preview exactly the output layout; support cancellation, printer errors and overwrite confirmation. Export selected views as a multipage PDF or separate named PNG files. Optional print settings in .common-env: PRINT_DPI=300, PRINT_PAPER=A4. No JSON.
