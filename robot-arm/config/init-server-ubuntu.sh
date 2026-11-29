#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
env_dir=${ARM_SERVER_ENV:-"${XDG_DATA_HOME:-$HOME/.local/share}/robot-arm/server-env"}
if [ ! -x "$env_dir/bin/python" ]; then
    "${ARM_PYTHON:-python3}" -m venv "$env_dir"
fi
exec "$env_dir/bin/python" -m pip install -r requirements-server.txt
