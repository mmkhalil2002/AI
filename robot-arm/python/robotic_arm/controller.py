"""The server's single-owner control and watchdog state."""
from .arm import RobotArm
from .protocol import fingerprint, home


class Controller:
    def __init__(self, config, backend, watchdog, *, arm=None):
        """Start and own the arm used to serve validated protocol commands.

        The controller starts disarmed. The watchdog interval is in seconds.
        """
        self.config = config
        self.arm = arm or RobotArm(mode="mock" if backend.kind == "mock" else "hardware",
                                   config=config, backend=backend)
        self.arm.start_robot()
        self.backend = self.arm.backend
        self.watchdog = watchdog
        self.state = "disarmed"
        self.fault = None
        self.last_seen = 0
        self.accepted_targets = None

    def status(self):
        """Return the state, calibration digests and available backend output telemetry.

        Mock targets and PWM outputs describe commands. The server has no measured position feedback
        here.
        """
        return {"state": self.state, "fault": self.fault, "backend": self.backend.kind,
                "controller_online": self.backend.online, "address": self.config["address"],
                "measured_positions": None, "accepted_targets": self.accepted_targets,
                "applied_pwm_us": self.backend.applied if self.backend.kind == "pca9685" else None,
                "mock_positions": self.backend.applied if self.backend.kind == "mock" else None,
                "calibration": fingerprint(self.config), "motion_digest": self.arm.readiness.digest}

    def halt(self, state="disarmed", fault=None):
        """Inhibit output and enter the requested state with an optional fault message.

        Convert failures to disable outputs into a fault report while retaining an emergency-stop
        latch.
        """
        try:
            if state == "emergency_stop":
                self.arm.emergency_stop()
            elif state == "disarmed" and self.arm.fault:
                self.arm.reset_fault()
            else:
                self.arm.stop()
        except Exception as exc:
            fault = f"Output disable failed: {exc}"
            if state != "emergency_stop":
                state = "fault"
        self.state, self.fault = state, fault

    def disconnected(self):
        """Halt an armed controller when its owner disconnects."""
        if self.state == "armed":
            self.halt()

    def execute(self, message, now):
        """Apply a validated command at a monotonic time expressed in seconds.

        Expire stale arming before processing the command. Refresh the watchdog only when handling
        succeeds.
        """
        command = message["command"]
        # Check expiry before treating an incoming command as a new heartbeat.
        if self.state == "armed" and now - self.last_seen >= self.watchdog:
            self.halt("fault", "Watchdog expired")
        if command == "emergency_stop":
            self.halt("emergency_stop")
        elif command == "reset":
            if self.state not in ("emergency_stop", "fault"):
                raise ValueError("Reset requires a latched stop or fault")
            self.halt()
        elif command in ("disarm", "stop"):
            self.disconnected()
        elif command == "arm":
            if self.state != "disarmed" or message.get("calibration") != fingerprint(self.config):
                raise ValueError("Arming requires disarmed state and matching calibration")
            if message.get("motion_digest") != self.arm.readiness.digest:
                raise ValueError("Arming requires matching shared .env motion defaults and calibration")
            if self.backend.kind == "pca9685" and message.get("initial_pose_confirmed") is not True:
                raise ValueError("Confirm the physical arm is at the configured home pose")
            if self.backend.kind == "pca9685":
                self.arm.authorize(initial_pose_confirmed=True)
            else:
                self.arm._seed(home(self.config))
            self.accepted_targets = None
            self.state = "armed"
        elif command == "move":
            if self.state != "armed":
                raise ValueError("Motion requires an armed controller with a live heartbeat")
            self.arm._submit_wire(message["motors"], message["speed_percent"])
            self.accepted_targets = dict(message["motors"])
        # A rejected command never refreshes the watchdog.
        self.last_seen = now

    def tick(self, now, elapsed):
        """Check the watchdog and advance an armed trajectory by the elapsed seconds.

        Halt on watchdog expiration or backend communication failure.
        """
        if self.state != "armed":
            return
        if now - self.last_seen >= self.watchdog:
            self.halt("fault", "Watchdog expired")
        else:
            try:
                self.arm.advance(elapsed)
            except Exception as exc:
                self.halt("fault", f"Actuator communication failed: {exc}")
