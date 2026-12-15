#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ -x /usr/bin/python3 ]]; then
    exec /usr/bin/python3 -B config/init_app.py --stop-ollama
fi
