# Night Guard control server

The Raspberry Pi runs two independent HTTP services. Video uses TCP 14095 and [the camera settings](../python/.env.camera). Motion uses TCP 14098 and [the control settings](../python/.env.control). The [control process](../python/night_guard_control_server.py) owns the drive GPIOs and the PCA9685. It can run without cameras or a video connection. The existing desktop viewer only displays video.

## First start on Ubuntu

Run from the project root as the robot user. Keep MODE=simulation for the first run. Simulation never opens GPIO or I²C devices.

```bash
bash config/server-ubuntu.sh -start
curl http://127.0.0.1:14098/status
journalctl -u night_guard_control_server.service -n 30
```

The first run installs and enables both services at boot. Check for simulation mode and zero speed before trying the [command examples](CONTROL-API.md). To run locally on Windows with Python 3.12 and python-dotenv installed, use `config\server-windows.bat -start` in simulation mode.

## Manage the services

Use [the combined Ubuntu commands](../config/README.md#ubuntu-server-management) to manage both services. After changing settings, run `bash config/server-ubuntu.sh -restart`. Existing installations should copy any custom values from the old server.env into .env.camera before restarting.

Stopping video alone does not stop motion. Send /stop before servicing the robot and disconnect motor power.

## Raspberry Pi 5 hardware setup

The proposed PCA9685 replaces the direct steering signal on GPIO18 in the original wiring diagram. Verify the actual board, power supply and linkage before enabling outputs.

| Device | Connection |
| --- | --- |
| Cytron MDD10A motor 1 | BCM13 PWM and BCM19 direction |
| Cytron MDD10A motor 2 | BCM12 PWM and BCM16 direction |
| Dedicated PCA9685 | I²C bus 1, address 0x40, BCM2 SDA and BCM3 SCL |
| DS3218 steering servo | Channel 0 |
| Front, back, left, right pan and tilt | Channels 1/2, 3/4, 5/6 and 7/8 respectively |

1. Disconnect propulsion power, lift the wheels and provide a physical power cutoff. Use a suitable servo supply and common signal ground. Verify motor stall current and supply limits. Use 3.3 V logic on the Pi I²C bus.
2. Enable I²C and verify access to the GPIO and I²C devices through the gpio and i2c groups. Confirm the PCA9685 address does not conflict with the UPS. This server resets all 16 outputs on its dedicated board.
3. Remove unused pan/tilt pairs from .env.control. Each servo row contains channel, left/down pulse, center pulse and right/up pulse in microseconds at 50 Hz. Defaults are unverified starting values. Begin with small travel around the measured center. Swap endpoints to reverse an axis.
4. Set MODE=hardware and run `bash config/server-ubuntu.sh -install` again to install the hardware dependency and refresh device permissions. Check the journal and /status. Outputs start idle. Test one unloaded servo at a time before attaching linkages.
5. With the wheels raised, test brief drive commands at low speed. Set M1_INVERT or M2_INVERT to 1 if needed. Restart after edits. Verify stop, loss of commands and power cutoff before ground testing.

The watchdog requests zero PWM after 400 ms without a fresh drive command. It cannot protect against a frozen computer, process crash or failed driver. Use an independent hardware motor cutoff or watchdog. Steering and camera positions remain commanded when propulsion stops. The server has no obstacle detection or video-loss interlock.

## Verification

Run `python3 -B -m unittest discover -s tests -v` with python-dotenv installed. Tests use simulated outputs, an ephemeral loopback HTTP port and a mock motor driver. They cannot establish physical direction, braking distance or safe servo travel.
