#!/usr/bin/env sh
# Install the Ubuntu server's runtime requirements into its dedicated venv.
# No system Python packages are removed or modified.
set -eu

# Find this script's directory and repository root so invocation works from
# any current directory, not only when launched from the repository root.
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd -P)
cd "$repo_dir"

# Allow an explicitly chosen Python executable but require version 3.11+.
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

# Follow the XDG per-user data convention unless an environment path override
# is supplied. This keeps application modules out of system Python.
data_home=${XDG_DATA_HOME:-"$HOME/.local/share"}
env_dir=${ARM_SERVER_ENV:-"$data_home/robot-arm/server-env"}
export ARM_SERVER_ENV="$env_dir"

# Reuse the repo's server setup, which creates a virtual environment if needed
# and installs only the entries in requirements-server.txt.
sh "$script_dir/init-server-ubuntu.sh"
env_python=$env_dir/bin/python

# Check that server, servo-board, camera, and tracking modules really import.
# This also catches missing native OpenCV libraries before setup reports success.
"$env_python" -c 'import adafruit_servokit, cv2, numpy, websockets.asyncio.server, dotenv.parser'

printf 'Ubuntu server runtime installed in: %s\n' "$env_dir"
printf '%s\n' 'Start the server with: sh config/run-server-ubuntu.sh'
