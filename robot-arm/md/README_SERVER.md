# Server README — Raspberry Pi 5 / Ubuntu 24.04

The headless server runs on Raspberry Pi 4 or 5. See the [server specification](AGENTS_SERVER.md) and [shared library guide](../python/robotic_arm/README.md).

## Installation
```bash
sudo apt update
sudo apt install -y python3-pip python3-venv i2c-tools
sh config/init-server-ubuntu.sh
```

Use `sh config/init-server-ubuntu.sh` to install the requirements and shared `robotic_arm` package. Set `SERVER_BIND`, `SERVER_PORT`, `SERVER_DEFAULT_MODE`, and all motor channels and calibration values in `config/.env-common`. Set `ARM_TOKEN` and any `ARM_WATCHDOG` override in the process environment. Startup defaults to mock and disarmed. Restrict network access to trusted clients. See the [full server guide](../python/README_SERVER.md).

## Wiring and mapping
| Pi physical pin | PCA9685 |
|---|---|
| 1 (3.3 V) | VCC |
| 3 (GPIO2) | SDA |
| 5 (GPIO3) | SCL |
| 6 (GND) | GND |

External regulated servo supply connects to V+ and common ground. Verify board pinout, servo voltage, peak current and fusing; never power six servos from Pi GPIO. Enable I2C and inspect available buses with `i2cdetect -l`; verify address 0x40 on the correct bus before enabling output.

Channel values come from `config/.env-common`. Assign each motor a distinct PCA9685 channel from CH0 through CH15 to match the actual wiring; the sample values below are not a confirmed hardware map.

| Motor | Function | Current default channel |
|---|---|---|
| M1 | Base | CH0 |
| M2 | Shoulder | CH1 |
| M3 | Elbow | CH2 |
| M4 | Wrist pitch | CH3 |
| M5 | Wrist rotation | CH4 |
| M6 | Gripper | CH5 |

## Launch and operation
From project root, with mock backend configured:
```bash
sh config/run-server-ubuntu.sh
```
The authenticated version-1 WebSocket protocol accepts complete M1–M6 targets after motion configuration verification, calibration, and arming. M1–M5 use degrees and M6 uses percent open. The server rejects unsafe, stale, and unauthorized commands. Shape checkboxes change the simulated scene without sending motor targets.

## Hardware commissioning and troubleshooting
Confirm actual servo compatibility, PWM frequency, calibrated endpoints, directions, travel, power and safe stop behavior. Support the arm against falling; provide independent physical emergency stop. Test one motor at a time before coordinated motion. No automatic restart after watchdog or disconnect. Check I2C permissions, wiring, address, network/firewall and authentication on faults. Acknowledged PWM targets are not measured angles. No hardware tests have been performed for this document.
