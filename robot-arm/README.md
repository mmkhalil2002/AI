# Robotic Arm Control

A Windows desktop simulator and a headless Raspberry Pi server for a five-axis arm with a two-jaw gripper. The client starts offline. The server defaults to mock mode and reports measured positions as unavailable.

- [Windows installation and controls](python/README_CLIENT.md)
- [Shared Python library and configuration](python/robotic_arm/README.md)
- [Ubuntu server and commissioning](python/README_SERVER.md)
- [Configuration and setup scripts](config/README.md)
- [Install, run, update, and uninstall guide](md/install.md)
- [Visual reference](md/docs/gui-reference.png)

The applications read shared settings and named motor calibration from [config/.env-common](config/.env-common) and use an authenticated version-1 WebSocket protocol. M1–M5 use degrees. M6 uses percent open. The supplied model and calibration values describe the simulation.
