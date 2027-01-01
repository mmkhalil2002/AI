"""Read Night Guard firewall settings and manage role-specific Ubuntu rules."""
import argparse
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

CONFIG = Path(__file__).resolve().parents[1] / 'python' / '.env.firewall'


def read_ports(path):
    from dotenv import dotenv_values

    with path.open(encoding='utf-8-sig') as stream:
        value = dotenv_values(stream=stream, interpolate=False).get('TCP_PORTS')
    if value is None:
        raise ValueError('Missing TCP_PORTS in .env.firewall')
    if not value.strip():
        return []
    ports = set()
    for part in value.split(','):
        part = part.strip()
        if not re.fullmatch('[0-9]{1,5}', part) or not 1 <= int(part) <= 65535:
            raise ValueError(f'Invalid TCP_PORTS entry {part!r}. Expected 1 through 65535.')
        ports.add(int(part))
    return sorted(ports)


def sync_ufw(role, ports):
    comment = f'Night Guard {role}'
    prefix = ['sudo', 'ufw']
    listing = subprocess.check_output(prefix + ['show', 'added'], text=True)
    existing = []
    for line in listing.splitlines():
        if not line.startswith('ufw allow '):
            continue
        args = shlex.split(line)[1:]
        if args[-2:] == ['comment', comment]:
            existing.append(args)
    if role == 'server':
        network = os.environ.get('NIGHT_GUARD_LAN_CIDR') or 'any'
        rule = ['allow', 'in', 'proto', 'tcp', 'from', network]
    else:
        rule = ['allow', 'out', 'proto', 'tcp']
    desired = [rule + ['to', 'any', 'port', str(port), 'comment', comment] for port in ports]
    for args in existing:
        if args not in desired:
            subprocess.run(prefix + ['--force', 'delete', *args], check=True)
    for args in desired:
        if args not in existing:
            subprocess.run(prefix + args, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('ports', 'apply', 'remove'))
    parser.add_argument('role', choices=('client', 'server'))
    args = parser.parse_args()
    # Removal also works after a configuration file was deleted or damaged.
    if args.action == 'remove':
        if shutil.which('ufw'):
            sync_ufw(args.role, [])
        return
    try:
        ports = read_ports(CONFIG)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.action == 'ports':
        for port in ports:
            print(port)
    else:
        sync_ufw(args.role, ports)
        print(f'Night Guard {args.role} TCP firewall ports: {ports}')


if __name__ == '__main__':
    main()
