#!/usr/bin/env bash
set -euo pipefail
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if service_root=$(systemctl show --property=WorkingDirectory --value speech-therapist.service 2>/dev/null) &&
    [[ "$service_root" == "$PWD" ]]; then
    bash config/unrun-server.sh
fi
if [[ -x /usr/bin/python3 ]]; then
    exec /usr/bin/python3 -B config/init_app.py --stop-all
fi
