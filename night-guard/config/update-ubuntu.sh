#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$script_dir/.." && pwd)"

if [[ ${SUDO_USER:-$(id -un)} == root ]]; then
    echo 'Run this script from the Ubuntu account that installed Night Guard.' >&2
    exit 1
fi

python3 "$root/config/generate_requirements.py" server
python3 -m pip install --user --break-system-packages --upgrade -r "$root/requirements-server.txt"

unit=night_guard_camera_server.service
if systemctl cat "$unit" >/dev/null 2>&1; then
    # Reinstall refreshes the unit path/user and restarts the service.
    bash "$script_dir/install-ubuntu.sh"
else
    echo "Dependencies updated. No $unit service is installed; run config/install-ubuntu.sh to install it."
fi
