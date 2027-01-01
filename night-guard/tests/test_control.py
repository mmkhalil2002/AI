import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
import night_guard_control_server as control


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.cfg = control.dotenv_values(Path(control.__file__).with_name('.env.control'))
        self.cfg['WATCHDOG_MS'] = '100'
        self.robot = control.Robot(self.cfg)

    def test_drive(self):
        r = self.robot
        r.command('/drive/forward')
        self.assertEqual(r.speed, r.limit)
        with self.assertRaises(ValueError):
            r.command('/drive/backward')
        self.assertEqual(r.speed, 0)
        r.command('/drive/backward')
        self.assertEqual(r.speed, -r.limit)
        r.command('/stop')
        self.assertEqual(r.speed, 0)

    def test_timeout(self):
        done = threading.Event()
        r = self.robot
        r.hardware = Mock()
        watcher = threading.Thread(target=r.watchdog, args=(done,))
        watcher.start()
        try:
            r.drive(r.limit)
            time.sleep(.3)
            self.assertEqual(r.speed, 0)
            r.hardware.stop.assert_called_once()
        finally:
            done.set()
            watcher.join()

    def test_axes(self):
        r = self.robot
        r.hardware = Mock()
        for action, value in [('left', -100), ('right', 100), ('center', 0)]:
            r.command('/steer/' + action)
            self.assertEqual(r.positions['steering'], value)
        r.hardware.servo.assert_called_with(r.axes['steering'][0], r.axes['steering'][2])
        for axis in r.axes:
            if axis == 'steering':
                continue
            camera, kind = axis.split('_')
            path = '/camera/' + camera + '/'
            for action, sign in ([('left', -1), ('right', 1)] if kind == 'pan'
                                 else [('up', 1), ('down', -1)]):
                r.command(path + 'center')
                for _ in range(110):
                    r.command(path + action)
                self.assertEqual(r.positions[axis], sign * 100)

    def test_invalid_channel(self):
        self.cfg['FRONT_PAN'] = self.cfg['STEERING']
        with self.assertRaises(ValueError):
            control.Robot(self.cfg)

    def test_http(self):
        with control.ThreadingHTTPServer(('127.0.0.1', 0), control.Handler) as server:
            server.robot = self.robot
            server.token = 'test'
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                def request(path, method='POST', token='test'):
                    url = 'http://127.0.0.1:%d%s' % (server.server_port, path)
                    req = Request(url, method=method, headers={'Authorization': 'Bearer ' + token})
                    with urlopen(req, timeout=2) as response:
                        return json.load(response)
                with self.assertRaises(HTTPError) as err:
                    request('/drive/forward', token='invalid')
                self.assertEqual(err.exception.code, 403)
                self.assertEqual(request('/status', 'GET')['speed_percent'], 0)
                self.assertGreater(request('/drive/forward')['speed_percent'], 0)
                self.assertEqual(request('/stop')['speed_percent'], 0)
                with self.assertRaises(HTTPError) as err:
                    request('/camera/front/bad')
                self.assertEqual(err.exception.code, 400)
            finally:
                server.shutdown()
                thread.join()
