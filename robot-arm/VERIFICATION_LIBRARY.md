# Shared library verification

On Windows with Python 3.12, the editable package installed successfully with `python -m pip install -e . --no-deps`. The full suite passed with **14 tests**.

```text
python -B -m unittest discover -s tests -v
```

- Library tests cover the directional methods and wrist aliases, absolute targets, gripper closure, atomic validation, invalid inputs, startup and close, backend gating, and synchronization adapter failures.
- Configuration tests cover loading from another working directory, missing and malformed settings, duplicate values, mandatory integrity checks, digest changes, and importing the mock backend without Qt, WebSockets, PyBullet, or ServoKit.
- The simulator was exercised in PyBullet DIRECT mode through the Qt client. The authenticated loopback server tests verify the version-1 digest, rejection on mismatch, accepted targets, and disarming when the peer disconnects.
- PWM mapping was checked with a ServoKit stub. Raspberry Pi deployment, real I2C and actuators, physical pose calibration, and the independent emergency stop still require hardware verification.
