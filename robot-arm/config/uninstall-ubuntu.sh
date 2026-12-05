#!/usr/bin/env sh
# Remove only the Ubuntu server's dedicated Python virtual environment.
# System packages, project source, settings, and other environments are kept.
set -eu

# Resolve the repository root for path safety checks, regardless of launch cwd.
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd -P)
cd "$repo_dir"

# Remove the systemd service created by install-ubuntu.sh, but keep the user's
# protected server.env file so its shared secret is not deleted with the app.
service_file=/etc/systemd/system/robot-arm-server.service
if [ -f "$service_file" ]; then
    if ! command -v sudo >/dev/null 2>&1; then
        printf '%s\n' 'sudo is required to remove the installed systemd service.' >&2
        exit 1
    fi
    sudo systemctl disable --now robot-arm-server.service
    sudo rm -f "$service_file"
    sudo systemctl daemon-reload
    printf '%s\n' 'Ubuntu systemd service removed; user server.env was kept.'
fi

# Match install-ubuntu.sh's default and its supported custom environment path.
data_home=${XDG_DATA_HOME:-"$HOME/.local/share"}
env_dir=${ARM_SERVER_ENV:-"$data_home/robot-arm/server-env"}

# A missing target is already uninstalled; it requires no filesystem changes.
if [ ! -e "$env_dir" ]; then
    printf '%s\n' 'No Ubuntu server environment was found.'
    exit 0
fi

# Reject symlinks, files, or directories without a standard venv marker. The
# marker protects source and arbitrary data folders from recursive deletion.
if [ -L "$env_dir" ] || [ ! -d "$env_dir" ] || [ ! -f "$env_dir/pyvenv.cfg" ]; then
    printf 'Refusing to remove a path that is not a normal Python virtual environment: %s\n' "$env_dir" >&2
    exit 1
fi

# Resolve the final target and refuse broad paths even if accidentally selected.
env_real=$(CDPATH= cd -- "$env_dir" && pwd -P)
if [ "$env_real" = / ] || [ "$env_real" = "$HOME" ] || [ "$env_real" = "$repo_dir" ]; then
    printf 'Refusing unsafe uninstall target: %s\n' "$env_real" >&2
    exit 1
fi

# Delete the validated app venv only. No apt or system-Python uninstall is run.
rm -rf -- "$env_real"
printf 'Ubuntu server environment removed: %s\n' "$env_real"
printf '%s\n' 'System packages and project files were kept.'
