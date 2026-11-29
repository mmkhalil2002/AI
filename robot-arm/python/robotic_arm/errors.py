class StartupError(RuntimeError):
    """Robot initialization failed and no motion session was established."""


class MotionError(ValueError):
    """The arm could not accept a motion or safety command."""
