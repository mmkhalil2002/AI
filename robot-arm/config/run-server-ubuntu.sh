#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")/.."
env_dir=${ARM_SERVER_ENV:-"${XDG_DATA_HOME:-$HOME/.local/share}/robot-arm/server-env"}
if [ ! -x "$env_dir/bin/python" ]; then
    printf '%s\n' 'Run sh config/init-server-ubuntu.sh first.' >&2
    exit 1
fi
exec "$env_dir/bin/python" -B python/robotic_arm_server.py
