# Implementation instructions
Read FURNITURE_3D_VIEWER.md and the relevant model specification before editing. Furniture only. Keep one Python viewer file under python/. No JSON files. Use config/.common-env and Windows batch scripts. Keep all Markdown under md/. Do not hardcode model names or joints in the viewer. Preserve reference image and model dimensions; disclose unresolved geometry and never claim structural safety. Implement textured CGI rendering, not just primitive boxes. Run and document tests before claiming success. Update README and VERIFICATION after changes. Do not invent passing results.


Fixed dimension panels and live English/Arabic switching are mandatory. Read the bilingual SQLite contract; never hardcode model labels in the generic viewer. Preserve camera and joint state on language change. Use Western digits, Arabic shaping and correct RTL text without mirroring geometry.

## Print implementation
Implement the bilingual Print and Export menu in the single viewer source. Use generic model metadata, offscreen rendering and Qt print support. Preserve live state, and do not claim print functionality until tested. No model-specific print code or JSON.
