#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$script_dir/.." && pwd)"

if [[ ${SUDO_USER:-$(id -un)} == root ]]; then
    echo 'Run this script from the Ubuntu account that should run Night Guard.' >&2
    exit 1
fi

# Install system and Python dependencies and configure the server firewall.
bash "$script_dir/init-camera-server-ubuntu.sh"

unit=night_guard_camera_server.service
if [[ $root == *$'\n'* || $root == *$'\r'* ]]; then
    echo 'The project path must fit on one line.' >&2
    exit 1
fi
unit_root=${root//\\/\\\\}
unit_root=${unit_root//\"/\\\"}
unit_root=${unit_root//%/%%}
service_user=${SUDO_USER:-$(id -un)}
unit_file="$(mktemp)"
trap 'rm -f -- "$unit_file"' EXIT
cat > "$unit_file" <<UNIT
[Unit]
Description=Night Guard camera server
After=network-online.target
Wants=network-online.target

[Service]
Type=exec
User=$service_user
SupplementaryGroups=video
ExecStart=:/usr/bin/python3 -u "${unit_root}/python/night_guard_camera_server.py"
Restart=on-failure
RestartSec=5s

[Install]
WantedBy=multi-user.target
UNIT

sudo install -m 0644 "$unit_file" "/etc/systemd/system/$unit"
sudo systemctl daemon-reload

# Retire the older unit name if this checkout was previously installed with it.
legacy_unit=night-guard-server.service
if [[ -e /etc/systemd/system/$legacy_unit || -L /etc/systemd/system/$legacy_unit ]]; then
    sudo systemctl disable --now "$legacy_unit"
fi

sudo systemctl enable "$unit"
sudo systemctl restart "$unit"
echo "Night Guard server installed as $unit and enabled at boot."
