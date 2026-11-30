"""Authenticated headless WebSocket server."""
import asyncio
import hmac
import json
import os
import signal
import ssl
from http import HTTPStatus
from websockets.asyncio.server import serve

from robotic_arm import RobotArm, StartupError
from robotic_arm.controller import Controller
from robotic_arm.protocol import COMMANDS, MOTORS, VERSION, decode, load_config, number
from robotic_arm.settings import load_settings


class ArmServer:
    def __init__(self, controller, token, tracking=None):
        self.controller = controller
        self.token = f"Bearer {token}".encode()
        self.owner = None
        self.tracking = tracking

    def authenticate(self, connection, request):
        headers = request.headers.get_all("Authorization")
        if len(headers) != 1 or not hmac.compare_digest(headers[0].encode(), self.token):
            return connection.respond(HTTPStatus.UNAUTHORIZED, "Authentication required\n")
        return None

    async def handle(self, connection):
        if self.owner is not None:
            await connection.close(1013, "Controller already connected")
            return
        self.owner = connection
        previous = 0
        previous_camera = -1
        loop = asyncio.get_running_loop()
        try:
            async for raw in connection:
                response = {"version": VERSION, "type": "ack", "seq": None, "accepted": False}
                try:
                    request = decode(raw, previous, self.controller.config)
                    previous = response["seq"] = request["seq"]
                    response["command"] = request["command"]
                    self.controller.execute(request, loop.time())
                    response["accepted"] = True
                    if request["command"] == "hello":
                        response["capabilities"] = {
                            "commands": sorted(COMMANDS),
                            "units": {name: "percent_open" if name == "M6" else "degrees" for name in MOTORS},
                            "watchdog_seconds": self.controller.watchdog,
                        }
                except (ValueError, UnicodeError, RecursionError) as exc:
                    response["error"] = str(exc)
                response.update(self.controller.status())
                if self.tracking and response["accepted"]:
                    camera = self.tracking.snapshot(previous_camera)
                    response["object_tracking"] = camera
                    previous_camera = camera["sequence"]
                await connection.send(json.dumps(response))
        finally:
            self.controller.disconnected()
            self.owner = None

    async def run(self, host, port, tls=None):
        async with serve(self.handle, host, port, process_request=self.authenticate,
                         max_size=8192, ssl=tls):
            print(f"{self.controller.backend.kind} controller listening on {host}:{port}", flush=True)
            loop = asyncio.get_running_loop()
            stopping = asyncio.Event()
            if os.name == "posix":
                loop.add_signal_handler(signal.SIGTERM, stopping.set)
            previous = loop.time()
            try:
                while not stopping.is_set():
                    await asyncio.sleep(.02)
                    if stopping.is_set():
                        break
                    now = loop.time()
                    self.controller.tick(now, now - previous)
                    previous = now
            finally:
                self.controller.halt()
                if os.name == "posix":
                    loop.remove_signal_handler(signal.SIGTERM)


def main():
    token = os.environ.get("ARM_TOKEN", "")
    if len(token) < 16:
        raise SystemExit("Set ARM_TOKEN to a shared secret of at least 16 characters")
    try:
        settings = load_settings()
        config_path = os.environ.get("ARM_CONFIG")
        config = load_config(config_path) if config_path else load_config()
        watchdog = number(float(os.environ.get("ARM_WATCHDOG", ".5")), .1, 5)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Server configuration: {exc}") from exc
    tls = None
    if os.environ.get("ARM_TLS_CERT"):
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(os.environ["ARM_TLS_CERT"], os.environ["ARM_TLS_KEY"])
    def camera_factory(shared):
        if not shared.object_auto_sync or not shared.camera_file.is_file():
            return None
        from robotic_arm.usb_tracking import USBTracking

        return USBTracking(shared)

    arm = RobotArm(mode=settings.server_mode, config=config, settings=settings, tracking_factory=camera_factory)
    try:
        controller = Controller(config, None, watchdog, arm=arm)
    except StartupError as exc:
        raise SystemExit(f"Server startup: {exc}") from exc
    try:
        asyncio.run(ArmServer(controller, token, arm.tracker).run(settings.bind, settings.port, tls))
    except (ImportError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Camera/server startup: {exc}") from exc
    finally:
        arm.stop_robot()


if __name__ == "__main__":
    main()
