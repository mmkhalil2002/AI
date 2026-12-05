#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unit=night_guard_camera_server.service
if ! systemctl cat "$unit" >/dev/null 2>&1; then
    echo "The $unit system service is not installed; installing it now."
    bash "$root/config/install-ubuntu.sh"
fi

if [[ ${SUDO_USER:-$(id -un)} == root ]]; then
    echo 'Run this script from the Ubuntu account that installed Night Guard.' >&2
    exit 1
fi

sudo systemctl enable "$unit"
sudo systemctl restart "$unit"
echo "Night Guard server is running as a system service and enabled at boot. View its log with journalctl -u $unit."
