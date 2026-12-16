#!/usr/bin/env sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)
cd "$repo_dir"

service_name=robot-arm-server.service
unit_path=/etc/systemd/system/$service_name
data_home=${XDG_DATA_HOME:-"$HOME/.local/share"}
env_dir=${ARM_SERVER_ENV:-"$data_home/robot-arm/server-env"}

if [ "${1:-}" = "stop" ]; then
    if [ "$#" -ne 1 ]; then
        printf 'Usage: sh config/run-server-ubuntu.sh [stop|--foreground]\n' >&2
        exit 2
    fi
    if [ "$(id -u)" -eq 0 ]; then
        printf 'Run this script as the normal service user, without sudo.\n' >&2
        exit 1
    fi
    if ! command -v systemctl >/dev/null 2>&1; then
        printf 'systemctl is not available; this Ubuntu run mode requires systemd.\n' >&2
        exit 1
    fi
    if ! sudo systemctl is-active --quiet "$service_name"; then
        printf 'The %s service is not running.\n' "$service_name"
        exit 0
    fi
    sudo systemctl stop "$service_name"
    printf 'The %s service has stopped.\n' "$service_name"
    exit 0
fi

if [ "${1:-}" = "--foreground" ]; then
    if [ "$#" -ne 1 ]; then
        printf 'Usage: sh config/run-server-ubuntu.sh [stop|--foreground]\n' >&2
        exit 2
    fi
    if command -v systemctl >/dev/null 2>&1 && sudo systemctl is-active --quiet "$service_name"; then
        printf 'The %s service is active. Stop it before starting a foreground server.\n' "$service_name" >&2
        exit 1
    fi
    if [ ! -x "$env_dir/bin/python" ]; then
        sh "$script_dir/init-server-ubuntu.sh"
    fi
    if [ ! -x "$env_dir/bin/python" ]; then
        printf 'Server Python environment was not created at %s\n' "$env_dir" >&2
        exit 1
    fi
    exec "$env_dir/bin/python" -B python/robotic_arm_server.py
fi

if [ "$#" -ne 0 ]; then
    printf 'Usage: sh config/run-server-ubuntu.sh [stop|--foreground]\n' >&2
    exit 2
fi

if [ "$(id -u)" -eq 0 ]; then
    printf 'Run this script as the normal service user, without sudo.\n' >&2
    exit 1
fi
if ! command -v systemctl >/dev/null 2>&1; then
    printf 'systemctl is not available; this Ubuntu run mode requires systemd.\n' >&2
    exit 1
fi

# Register the server with systemd on first run by using the same installer
# that creates the runtime environment and service unit.
if [ ! -f "$unit_path" ]; then
    printf 'The %s service is not installed; installing it now.\n' "$service_name"
    sh "$script_dir/install-ubuntu.sh"
fi
if [ ! -f "$unit_path" ]; then
    printf 'The service unit was not created at %s\n' "$unit_path" >&2
    exit 1
fi
sudo systemctl daemon-reload

# Ensure the environment exists even when the service unit was installed earlier.
if [ ! -x "$env_dir/bin/python" ]; then
    sh "$script_dir/init-server-ubuntu.sh"
fi
if [ ! -x "$env_dir/bin/python" ]; then
    printf 'Server Python environment was not created at %s\n' "$env_dir" >&2
    exit 1
fi

secret_file=${XDG_CONFIG_HOME:-"$HOME/.config"}/robot-arm/server.env
if [ ! -f "$secret_file" ] || ! grep -Eq '^ARM_TOKEN=[A-Za-z0-9_-]{16,}$' "$secret_file"; then
    printf 'Set ARM_TOKEN to a shared secret of at least 16 letters, numbers, underscores, or hyphens in:\n%s\n' "$secret_file" >&2
    printf 'Then start the service with: sudo systemctl enable --now %s\n' "$service_name" >&2
    exit 1
fi

if sudo systemctl is-active --quiet "$service_name"; then
    printf 'The %s service is already running.\n' "$service_name"
    exit 0
fi

sudo systemctl enable --now "$service_name"
printf 'The %s service is enabled and running.\n' "$service_name"
