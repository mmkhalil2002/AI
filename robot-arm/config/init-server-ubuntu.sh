#!/usr/bin/env sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)
cd "$repo_dir"

python_bin=${ARM_PYTHON:-python3}
if ! command -v "$python_bin" >/dev/null 2>&1; then
    printf 'Python executable not found: %s\n' "$python_bin" >&2
    printf '%s\n' 'Install Python 3.11 or newer with venv support, or set ARM_PYTHON.' >&2
    exit 1
fi
if ! "$python_bin" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
    printf 'Python 3.11 or newer is required; found: %s\n' "$python_bin" >&2
    exit 1
fi

data_home=${XDG_DATA_HOME:-"$HOME/.local/share"}
env_dir=${ARM_SERVER_ENV:-"$data_home/robot-arm/server-env"}
if [ ! -x "$env_dir/bin/python" ]; then
    "$python_bin" -m venv "$env_dir" || {
        printf 'Could not create virtual environment at %s\n' "$env_dir" >&2
        printf '%s\n' 'On Ubuntu, install python3-venv and retry.' >&2
        exit 1
    }
fi
if ! "$env_dir/bin/python" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
    printf 'Existing environment uses Python older than 3.11: %s\n' "$env_dir" >&2
    printf '%s\n' 'Set ARM_SERVER_ENV to a new path to keep the old environment and create a compatible one.' >&2
    exit 1
fi
"$env_dir/bin/python" -m pip install --upgrade pip
"$env_dir/bin/python" -m pip install -r requirements-server.txt
printf 'Server environment ready: %s\n' "$env_dir"
