#!/usr/bin/env sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)
cd "$repo_dir"

data_home=${XDG_DATA_HOME:-"$HOME/.local/share"}
env_dir=${ARM_SERVER_ENV:-"$data_home/robot-arm/server-env"}
if [ ! -x "$env_dir/bin/python" ]; then
    sh "$script_dir/init-server-ubuntu.sh"
fi
if [ ! -x "$env_dir/bin/python" ]; then
    printf 'Server Python environment was not created at %s\n' "$env_dir" >&2
    exit 1
fi
exec "$env_dir/bin/python" -B python/robotic_arm_server.py
