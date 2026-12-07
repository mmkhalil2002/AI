# Verification record

## Current model package

The model specified by `BUNK_BED_MIXED_3D_MODEL.md` is implemented at `models/bunk-bed-mixed/`. It has one database row and five movable joints: three front drawers, one upper mattress slide and one pull-out bed. The upper and lower mattresses are 200 x 150 x 25 cm. The upper support remains 90 cm wide, leaving 30 cm mattress overhang per side per the requested mattress-only widening. To match the shared image, the pull-out bed starts at its 90 cm deployed home. The frame renders at 235 cm; the upper guard is 23 cm above the mattress versus the 30 cm target.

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
| Material overlay | Added a top-bar toggle that swaps the live model viewport for a bilingual material guide and returns to the same model view; includes Amazon category searches for frame, drawer, ladder, deck and hardware materials |
| Material overlay smoke check | Passed Python compilation and offscreen Qt checks for toggle in/out, Arabic/English relabeling and retaining the selected overlay |
| Material photo tiles | Replaced color squares with six cropped photos from `assets/material-samples.png` representing steel tube, oak veneer, birch plywood, anti-slip steel, hardwood slats and fasteners |
| Build guide | Added separate bilingual Build window with eight frame assembly steps, structural-design limits and a link to CPSC bunk-bed guidance |
| Build guide smoke check | Passed Python compilation and offscreen Qt checks for separate window visibility, all eight steps, and English/Arabic relabeling while open |

## Unresolved checks

- Desktop viewer launch and visual inspection of the model card and fixed bilingual dimensions.
- Desktop visual inspection of the updated photo tiles at small window sizes; Amazon search links are constructed in-app but have not been opened or checked for live inventory.
- Desktop visual inspection of Build window layout and its behavior when changing the interface language while the window is open.
- Validate drawer/trundle clearances at closed, intermediate and full travel; collision blocking is not implemented.
- Confirm the 235 cm rendered frame and 23 cm upper guard against the shared reference; the specification target for the guard is 30 cm.
- Review trundle width and 35 cm compartment clearance with platform and wheel geometry.
- TinyRenderer remains flatter than the reference CGI and does not provide PBR materials, normal maps, soft studio shadows or metallic response. Print/export output and performance remain unverified.

This is a visualization model, not a structural design or safety certification.
