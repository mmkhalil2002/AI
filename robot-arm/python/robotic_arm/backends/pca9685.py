"""PCA9685 output mapping for commissioned positional servos."""
from ..protocol import number


class PCA9685Backend:
    kind = "pca9685"

    def __init__(self, config):
        """Validate commissioned servo calibration, initialize the PWM controller and disable outputs.

        Check that each motor has a verified pulse range in microseconds before opening the device.
        """
        if (config["hardware_validated"] is not True or config["safe_state"] != "disable"
                or config["calibration"].startswith("simulation")):
            raise ValueError("Hardware requires commissioned calibration and validated disable behavior")
        self.config = config
        address = number(config["address"], 0x40, 0x7F)
        frequency = number(config["frequency"], 40, 100)
        for motor in config["motors"].values():
            pulses = motor.get("pwm_us")
            if not isinstance(pulses, (tuple, list)) or len(pulses) != 2:
                raise ValueError("Each physical motor requires two verified PWM endpoints")
            low, high = pulses
            if number(low, 400, 3000) >= number(high, 400, 3000):
                raise ValueError("Invalid PWM endpoints")
        from adafruit_servokit import ServoKit

        self.kit = ServoKit(channels=16, address=int(address), frequency=int(frequency))
        self.applied = None
        self.online = True
        self.disable()

    def write(self, position):
        """Map calibrated wire targets to servo pulse fractions and drive their PWM channels.

        Store the applied pulse estimates in microseconds. Mark the controller offline and propagate
        communication errors.
        """
        applied = {}
        try:
            for name, value in position.items():
                motor = self.config["motors"][name]
                fraction = (value - motor["min"]) / (motor["max"] - motor["min"])
                # Reverse the calibrated fraction for a servo mounted in the opposite direction.
                if motor["direction"] < 0:
                    fraction = 1 - fraction
                low, high = motor["pwm_us"]
                servo = self.kit.servo[motor["channel"]]
                servo.set_pulse_width_range(low, high)
                servo.fraction = fraction
                applied[name] = round(low + fraction * (high - low), 2)
        except Exception:
            self.online = False
            raise
        self.applied = applied

    def disable(self):
        """Disable the six configured output channels and clear the applied pulse record.

        Channel locations come from the motor configuration and may be any unique
        PCA9685 outputs from 0 through 15. Try every assigned channel even if one
        fails, then propagate the final failure.
        """
        self.applied = None
        failure = None
        # Disable only outputs assigned to this arm, preserving unrelated board outputs.
        channels = sorted({motor["channel"] for motor in self.config["motors"].values()})
        # Continue attempting the other assigned channels if one write fails.
        for channel in channels:
            try:
                self.kit.servo[channel].fraction = None
            except Exception as exc:
                failure = exc
        self.online = failure is None
        if failure:
            raise failure
