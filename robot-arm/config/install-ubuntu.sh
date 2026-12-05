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

# Install a systemd unit so the server can start at boot and be managed by systemctl.
if [ "$(id -u)" -eq 0 ]; then
    printf '%s\n' 'Run install-ubuntu.sh as the normal server user; it uses sudo only for the systemd unit.' >&2
    exit 1
fi
if ! command -v systemctl >/dev/null 2>&1 || ! command -v sudo >/dev/null 2>&1; then
    printf '%s\n' 'systemctl and sudo are required to install the Ubuntu server service.' >&2
    exit 1
fi

service_user=$(id -un)
secret_dir=${XDG_CONFIG_HOME:-"$HOME/.config"}/robot-arm
secret_file=$secret_dir/server.env
mkdir -p "$secret_dir"
chmod 700 "$secret_dir"
if [ -L "$secret_file" ] || { [ -e "$secret_file" ] && [ ! -f "$secret_file" ]; }; then
    printf 'Refusing to use a non-regular server secret file: %s\n' "$secret_file" >&2
    exit 1
fi
if [ ! -e "$secret_file" ]; then
    umask 077
    if [ -n "${ARM_TOKEN:-}" ]; then
        case "$ARM_TOKEN" in
            *[!A-Za-z0-9_-]*)
                printf '%s\n' 'For the system service, ARM_TOKEN may contain only letters, numbers, underscores, and hyphens.' >&2
                exit 1
                ;;
        esac
        if [ "${#ARM_TOKEN}" -lt 16 ]; then
            printf '%s\n' 'ARM_TOKEN must contain at least 16 characters.' >&2
            exit 1
        fi
        printf 'ARM_TOKEN=%s\n' "$ARM_TOKEN" > "$secret_file"
    else
        printf '%s\n' '# Add ARM_TOKEN=<shared-secret-of-at-least-16-characters>' > "$secret_file"
    fi
fi
chmod 600 "$secret_file"

# Accept only the simple secret-file format described in the installation guide.
token_ready=false
if grep -Eq '^ARM_TOKEN=[A-Za-z0-9_-]{16,}$' "$secret_file"; then
    token_ready=true
fi

supplementary_groups=
for group in i2c video; do
    if getent group "$group" >/dev/null 2>&1; then
        if [ -n "$supplementary_groups" ]; then
            supplementary_groups="$supplementary_groups $group"
        else
            supplementary_groups=$group
        fi
    fi
done
groups_setting=
if [ -n "$supplementary_groups" ]; then
    groups_setting="SupplementaryGroups=$supplementary_groups"
fi

unit_file=$(mktemp)
trap 'rm -f "$unit_file"' EXIT HUP INT TERM
cat > "$unit_file" <<EOF
[Unit]
Description=Robotic Arm Control Server
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User=$service_user
WorkingDirectory="$repo_dir"
Environment="ARM_SERVER_ENV=$env_dir"
EnvironmentFile="$secret_file"
$groups_setting
ExecStart="$env_dir/bin/python" -B "$repo_dir/python/robotic_arm_server.py"
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
UMask=0077

[Install]
WantedBy=multi-user.target
EOF

sudo -v
sudo install -o root -g root -m 644 "$unit_file" /etc/systemd/system/robot-arm-server.service
rm -f "$unit_file"
trap - EXIT HUP INT TERM
sudo systemctl daemon-reload
printf '%s\n' 'Installed systemd unit: robot-arm-server.service'

if [ "$token_ready" = true ]; then
    sudo systemctl enable robot-arm-server.service
    if sudo systemctl is-active --quiet robot-arm-server.service; then
        sudo systemctl restart robot-arm-server.service
    else
        sudo systemctl start robot-arm-server.service
    fi
    printf '%s\n' 'Server service enabled and started.'
else
    printf 'Server secret file needs ARM_TOKEN: %s\n' "$secret_file"
    printf '%s\n' 'Add ARM_TOKEN=<shared-secret-of-at-least-16-characters>, then run:'
    printf '%s\n' 'sudo systemctl enable --now robot-arm-server.service'
fi
