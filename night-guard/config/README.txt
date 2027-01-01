Config script setup, launch, update, and removal instructions are maintained in
README.md in this folder.

Camera preview utilities

Run a script from the project root with py -3.12 on Windows or python3 on
Ubuntu:

  python/night_guard_camera_server.py --preview 1
  python/night_guard_camera_server.py --preview 2
  python/night_guard_camera_server.py --preview 3
  python/night_guard_camera_server.py --preview 4

Each command opens one window per requested camera. Press Q or Esc to close the
previews. Use --sequential to cycle through cameras one at a time, or
--list-cameras to list detected devices. Ubuntu needs v4l-utils and a desktop
session or X11 forwarding for previews.
