# Server verification

All six tests in `tests/test_server.py` passed on Windows with Python 3.12. They cover snapshot validation, mock arming, watchdog, disconnect, latched emergency stop, velocity and acceleration limits, and loopback WebSocket authentication. The test suite verified that the supplied calibration blocks PWM output and checked PWM channel mapping with a ServoKit stub. Raspberry Pi I2C access, actuator calibration, applied pulse widths and physical stop behavior require commissioning tests on the target hardware.
