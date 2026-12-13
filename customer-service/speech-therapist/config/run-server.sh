#!/usr/bin/env bash
set -euo pipefail
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

mkdir -p error
exec 2> >(tee -a error/server-error.log >&2)

if [[ ! -x /usr/bin/python3 ]]; then
    echo "Run bash config/init.sh before starting the server." >&2
    exit 1
fi

unit=speech-therapist.service
if ! state=$(systemctl show --property=LoadState --value "$unit"); then
    echo "Starting the server at boot requires a running systemd manager." >&2
    exit 1
fi

elevate=()
setup_user=()
service_user=$(id -un)
if (( EUID != 0 )); then
    elevate=(sudo)
elif [[ -n "${SUDO_USER:-}" && "$SUDO_USER" != root ]]; then
    service_user=$SUDO_USER
    setup_user=(runuser -u "$service_user" --)
fi

# Quote arguments and escape systemd specifiers in project paths.
if [[ "$PWD" == *$'\n'* || "$PWD" == *$'\r'* ]]; then
    echo "The project path cannot contain line breaks in a systemd unit." >&2
    exit 1
fi
unit_root=${PWD//%/%%}
exec_root=${unit_root//\\/\\\\}
exec_root=${exec_root//\"/\\\"}
if [[ "$state" == not-found ]]; then
    "${setup_user[@]}" /usr/bin/python3 -B config/init_app.py --stop-server

    unit_dir=$(mktemp -d)
    trap 'rm -f -- "$unit_dir/$unit"; rmdir -- "$unit_dir"' EXIT
    cat > "$unit_dir/$unit" <<EOF
[Unit]
Description=Speech therapist chat receptionist
Wants=network-online.target
After=network-online.target ollama.service

[Service]
Type=exec
User=$service_user
WorkingDirectory=$unit_root
ExecStart=:/usr/bin/python3 -u -B "$exec_root/config/init_app.py" --serve
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
    "${elevate[@]}" install -m 0644 "$unit_dir/$unit" "/etc/systemd/system/$unit"
elif [[ "$state" != loaded ]]; then
    echo "$unit has systemd load state '$state'." >&2
    exit 1
elif [[ $(systemctl show --property=WorkingDirectory --value "$unit") != "$PWD" ]]; then
    echo "$unit belongs to a different project directory." >&2
    exit 1
fi

encoding_dir="/etc/systemd/system/$unit.d"
encoding_file="$encoding_dir/python-output.conf"
encoding_config=$(printf '[Service]\nEnvironment=PYTHONIOENCODING=utf-8\nStandardError=append:%s/error/server-error.log\nExecStart=\nExecStart=:/usr/bin/python3 -u -B "%s/config/init_app.py" --serve\n' "$unit_root" "$exec_root")
if [[ ! -f "$encoding_file" || $(<"$encoding_file") != "$encoding_config" ]]; then
    "${elevate[@]}" install -d -m 0755 "$encoding_dir"
    printf '%s\n' "$encoding_config" | "${elevate[@]}" tee "$encoding_file" >/dev/null
    "${elevate[@]}" chmod 0644 "$encoding_file"
    "${elevate[@]}" systemctl daemon-reload
    if [[ "$state" == loaded ]]; then
        "${elevate[@]}" systemctl try-restart "$unit"
    fi
elif [[ "$state" == not-found ]]; then
    "${elevate[@]}" systemctl daemon-reload
fi

"${elevate[@]}" systemctl enable --now "$unit"

if [[ -f config/.env-common || -f config/.env-config ]]; then
    "${setup_user[@]}" mkdir -p .runtime/linux
    "${setup_user[@]}" flock .runtime/linux/ngrok.lock \
        /usr/bin/python3 -B config/ngrok_tunnel.py
fi
