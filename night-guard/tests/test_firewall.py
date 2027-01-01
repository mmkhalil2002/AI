import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'config'))
import firewall


class FirewallTests(unittest.TestCase):
    def test_port_list(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / '.env.firewall'
            path.write_text('TCP_PORTS=14095, 14100,14095 # cameras')
            self.assertEqual(firewall.read_ports(path), [14095, 14100])
            path.write_text('TCP_PORTS=')
            self.assertEqual(firewall.read_ports(path), [])
            for value in ('0', '65536', '14095,,14100', 'all', '-1', '80;echo'):
                path.write_text('TCP_PORTS=' + value)
                with self.assertRaises(ValueError):
                    firewall.read_ports(path)
            path.write_text('WRONG_KEY=80')
            with self.assertRaises(ValueError):
                firewall.read_ports(path)

    @patch('firewall.subprocess.run')
    @patch('firewall.subprocess.check_output')
    def test_sync(self, output, run):
        output.return_value = """ufw allow in proto tcp from any to any port 1234 comment 'Night Guard server'
ufw allow out proto tcp to any port 14095 comment 'Night Guard client'
ufw allow 22/tcp comment 'SSH'
"""
        with patch.dict('os.environ', NIGHT_GUARD_LAN_CIDR='192.168.12.0/24'):
            firewall.sync_ufw('server', [14095, 14100])
        calls = [call.args[0] for call in run.call_args_list]
        self.assertEqual(len(calls), 3)
        self.assertIn('delete', calls[0])
        self.assertIn('1234', calls[0])
        for args, port in zip(calls[1:], ['14095', '14100']):
            self.assertIn('192.168.12.0/24', args)
            self.assertIn(port, args)
            self.assertEqual(args[-1], 'Night Guard server')
        run.reset_mock()
        firewall.sync_ufw('client', [14095])
        run.assert_not_called()
        firewall.sync_ufw('client', [])
        run.assert_called_once()
        self.assertIn('delete', run.call_args.args[0])
        self.assertEqual(run.call_args.args[0][-1], 'Night Guard client')
