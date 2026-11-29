"""PCA9685 output mapping for commissioned positional servos."""
from ..protocol import number


class PCA9685Backend:
    kind = "pca9685"

    def __init__(self, config):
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
        applied = {}
        try:
            for name, value in position.items():
                motor = self.config["motors"][name]
                fraction = (value - motor["min"]) / (motor["max"] - motor["min"])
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
        self.applied = None
        failure = None
        for channel in range(6):
            try:
                self.kit.servo[channel].fraction = None
            except Exception as exc:
                failure = exc
        self.online = failure is None
        if failure:
            raise failure
