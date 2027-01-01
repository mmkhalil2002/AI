"""Night Guard motion API. No hardware imports in simulation mode."""
import hmac
import json
import logging
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import dotenv_values

CAMERAS = ('front', 'back', 'left', 'right')


def number(value, low, high):
    n = int(value)
    if not low <= n <= high:
        raise ValueError(f'Expected {low}..{high}, got {n}')
    return n


def calibration(cfg):
    axes = {}
    names = ['steering']
    for camera in CAMERAS:
        pair = [camera + '_pan', camera + '_tilt']
        if any(key.upper() in cfg for key in pair):
            names.extend(pair)
    for name in names:
        channel, neg, center, pos = map(int, cfg[name.upper()].split(','))
        if not (500 <= min(neg, pos) < center < max(neg, pos) <= 2500):
            raise ValueError(f'Invalid pulse limits for {name}')
        axes[name] = (number(channel, 0, 15), neg, center, pos)
    if len({row[0] for row in axes.values()}) != len(axes):
        raise ValueError('Duplicate PCA9685 channel')
    return axes


class Hardware:
    def __init__(self, cfg):
        from gpiozero import DigitalOutputDevice, PWMOutputDevice
        from gpiozero.pins.lgpio import LGPIOFactory
        from smbus2 import SMBus

        pins = [number(cfg[f'M{i}_{kind}'], 0, 27)
                for i in (1, 2) for kind in ('PWM', 'DIR')]
        if len(set(pins)) != 4 or {2, 3}.intersection(pins):
            raise ValueError('Motor GPIOs must be unique and separate from I2C')
        self.factory = LGPIOFactory()
        self.motors = []
        for i in range(2):
            pwm = PWMOutputDevice(pins[i*2], frequency=1000, initial_value=0,
                                  pin_factory=self.factory)
            direction = DigitalOutputDevice(pins[i*2+1], pin_factory=self.factory)
            self.motors.append((pwm, direction, number(cfg[f'M{i+1}_INVERT'], 0, 1)))
        self.bus = SMBus(int(cfg['I2C_BUS']))
        self.addr = number(int(cfg['I2C_ADDRESS'], 0), 0x40, 0x77)
        # Dedicated PCA9685: sleep, set 50 Hz at 25 MHz, wake with auto-increment.
        self.bus.write_byte_data(self.addr, 0x00, 0x10)
        self.bus.write_byte_data(self.addr, 0xfe, 121)
        self.bus.write_byte_data(self.addr, 0x00, 0x20)
        time.sleep(.005)
        for channel in range(16):
            self.servo(channel, 0)

    def servo(self, channel, us):
        ticks = round(us * 4096 / 20000) if us else 4096  # full-off bit
        self.bus.write_i2c_block_data(self.addr, 6 + channel * 4,
                                      [0, 0, ticks & 255, ticks >> 8])

    def drive(self, speed):
        for pwm, direction, invert in self.motors:
            if speed:
                direction.value = (speed < 0) ^ bool(invert)
            pwm.value = abs(speed) / 100

    def stop(self):
        try:
            self.motors[0][0].value = 0
        finally:
            self.motors[1][0].value = 0

    def close(self):
        try:
            for channel in range(16):
                self.servo(channel, 0)
        finally:
            self.bus.close()
            self.factory.close()


class Robot:
    def __init__(self, cfg, hardware=None):
        self.axes = calibration(cfg)
        self.limit = number(cfg['MAX_SPEED_PERCENT'], 1, 100)
        self.timeout = number(cfg['WATCHDOG_MS'], 100, 1000) / 1000
        self.step = number(cfg['CAMERA_STEP_PERCENT'], 1, 100)
        self.positions = dict.fromkeys(self.axes, None)
        self.speed = 0
        self.deadline = 0
        self.lock = threading.Lock()
        self.servo_lock = threading.Lock()
        self.hardware = hardware
        self.closing = False

    def drive(self, speed):
        with self.lock:
            if speed and self.closing:
                raise ValueError('Shutting down')
            if self.speed * speed < 0:
                self._set_speed(0)
                raise ValueError('Stopped. Send direction again after wheels stop.')
            self._set_speed(speed)

    def _set_speed(self, speed):
        self.deadline = time.monotonic() + self.timeout
        self.speed = speed
        if self.hardware:
            try:
                if speed:
                    self.hardware.drive(speed)
                else:
                    self.hardware.stop()
            except Exception:
                self.speed = 0
                self.hardware.stop()
                raise

    def watchdog(self, done):
        while not done.wait(.02):
            with self.lock:
                if self.speed and time.monotonic() >= self.deadline:
                    self._set_speed(0)

    def position(self, axis, value):
        channel, neg, center, pos = self.axes[axis]
        endpoint = neg if value < 0 else pos
        pulse = round(center + (endpoint - center) * abs(value) / 100)
        if self.hardware:
            self.hardware.servo(channel, pulse)
        self.positions[axis] = value

    def command(self, path):
        if path in ('/drive/forward', '/drive/backward', '/stop', '/drive/stop'):
            self.drive({'/drive/forward': self.limit, '/drive/backward': -self.limit}.get(path, 0))
            return
        with self.servo_lock:
            if self.closing:
                raise ValueError('Shutting down')
            if path in ('/steer/left', '/steer/right', '/steer/center'):
                self.position('steering', {'left': -100, 'right': 100, 'center': 0}[path.split('/')[-1]])
                return
            parts = path.split('/')
            if len(parts) != 4 or parts[:2] != ['', 'camera']:
                raise ValueError('Unknown command')
            camera, action = parts[2:]
            if camera + '_pan' not in self.axes:
                raise ValueError('Unknown camera')
            if action == 'center':
                for axis in ('_pan', '_tilt'):
                    self.position(camera + axis, 0)
                return
            if action not in ('left', 'right', 'up', 'down'):
                raise ValueError('Unknown camera action')
            axis = camera + ('_pan' if action in ('left', 'right') else '_tilt')
            delta = self.step if action in ('right', 'up') else -self.step
            self.position(axis, max(-100, min(100, (self.positions[axis] or 0) + delta)))

    def status(self):
        return dict(mode='hardware' if self.hardware else 'simulation',
                    speed_percent=self.speed, commanded_positions=self.positions.copy())


class Handler(BaseHTTPRequestHandler):
    timeout = 2

    def reply(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        token = self.server.token
        if self.headers.get('Origin') or (token and not hmac.compare_digest(
                self.headers.get('Authorization', '').encode(), ('Bearer ' + token).encode())):
            self.reply(403, {'error': 'Access denied'})
            return False
        return True

    def do_GET(self):
        if self.authorized():
            if self.path == '/status':
                self.reply(200, self.server.robot.status())
            else:
                self.reply(404, {'error': 'Unknown endpoint'})

    def do_POST(self):
        if not self.authorized():
            return
        robot = self.server.robot
        try:
            robot.command(self.path)
        except ValueError as exc:
            self.reply(400, {'error': str(exc)})
        except Exception:
            robot.drive(0)
            logging.exception('Hardware failure')
            self.reply(503, {'error': 'Hardware failure'})
        else:
            self.reply(200, robot.status())


def main():
    cfg = dotenv_values(Path(__file__).with_name('.env.control'))
    host = cfg['CONTROL_HOST']
    token = os.getenv('NIGHT_GUARD_CONTROL_TOKEN', '').strip()
    if host != '127.0.0.1' and len(token) < 32:
        raise ValueError('LAN access requires NIGHT_GUARD_CONTROL_TOKEN (32+ characters)')
    if cfg['MODE'] not in ('hardware', 'simulation'):
        raise ValueError('MODE must be hardware or simulation')
    robot = Robot(cfg)
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    signal.signal(signal.SIGINT, lambda *_: done.set())
    with ThreadingHTTPServer((host, number(cfg['CONTROL_PORT'], 1, 65535)), Handler) as server:
        server.daemon_threads = False
        server.timeout = .1
        server.robot, server.token = robot, token
        if cfg['MODE'] == 'hardware':
            robot.hardware = Hardware(cfg)
        watcher = threading.Thread(target=robot.watchdog, args=(done,), daemon=True)
        watcher.start()
        print(f"Control listening on {server.server_address} in {cfg['MODE']} mode", flush=True)
        try:
            while not done.is_set() and watcher.is_alive():
                server.handle_request()
        finally:
            done.set()
            robot.closing = True
            robot.drive(0)
            watcher.join()
            with robot.servo_lock:
                if robot.hardware:
                    robot.hardware.close()


if __name__ == '__main__':
    main()
