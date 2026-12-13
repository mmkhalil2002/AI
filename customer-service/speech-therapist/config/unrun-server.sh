#!/usr/bin/env bash
set -euo pipefail
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

unit=speech-therapist.service
if state=$(systemctl show --property=LoadState --value "$unit" 2>/dev/null) &&
    [[ "$state" == loaded ]]; then
    elevate=()
    if (( EUID != 0 )); then
        elevate=(sudo)
    fi
    "${elevate[@]}" systemctl disable --now "$unit"
fi

if [[ -x /usr/bin/python3 ]]; then
    exec /usr/bin/python3 -B config/init_app.py --stop-server
fi
