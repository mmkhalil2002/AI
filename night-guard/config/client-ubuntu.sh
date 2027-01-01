#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
app="$root/python/night_guard_client.py"
log="${XDG_STATE_HOME:-$HOME/.local/state}/night-guard/client.log"

usage() {
    cat <<'HELP'
Night Guard desktop client
Usage: bash config/client-ubuntu.sh -command
  -install     Install dependencies and configure the desktop client
  -start       Open the client
  -stop        Close the client from this project
  -restart     Close and reopen the client with fresh settings
  -status      Show whether the client is running
  -update      Upgrade client dependencies and refresh setup
  -uninstall   Stop the client and remove setup, keeping files and settings
  -debug       Show current status and recent launch logs
  -help        Print this list without making changes
HELP
}

install_client() {
    local upgrade=()
    if [[ $action == update ]]; then upgrade=(--upgrade); fi
sudo apt-get update
sudo apt-get install -y python3 python3-pip ufw libegl1 libgl1 libxkbcommon-x11-0 libxcb-cursor0 \
    libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 \
    libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libdbus-1-3 libfontconfig1
python3 "$root/config/generate_requirements.py" client
python3 -m pip install --user --break-system-packages "${upgrade[@]}" -r "$root/requirements-client.txt"

python3 - "$root/python/client.env" <<'PYTHON'
import sys
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

path = Path(sys.argv[1])
defaults = """SERVER_URL=http://127.0.0.1:14095
# Show 1-4 cameras in order: Front, Back, Left Side, Right Side.
CAMERA_COUNT=2
GUI_TITLE=Night Guard
GUI_WIDTH=880
GUI_HEIGHT=620
WIDTH=480
HEIGHT=320
CONTROL_PANEL_WIDTH=200
"""
try:
    with path.open("x", encoding="utf-8") as config:
        config.write(defaults)
except FileExistsError:
    pass

try:
    settings = dotenv_values(path)
    address = (settings.get("SERVER_URL") or "").strip() or "http://127.0.0.1:14095"
    explicit_scheme = "://" in address
    parsed = urlsplit(address if explicit_scheme else "http://" + address)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Invalid SERVER_URL")
    port = parsed.port
    if port is None:
        port = 14095
    if not 1 <= port <= 65535:
        raise ValueError("Port must be from 1 to 65535")
except (TypeError, ValueError) as exc:
    sys.exit(f"{path.name}: {exc}")
PYTHON
python3 "$root/config/firewall.py" apply client
ufw_status="$(sudo ufw status)"
if [[ $ufw_status == 'Status: inactive'* ]]; then
    echo 'UFW is inactive. The rule is saved and will apply when UFW is enabled.'
fi
echo "Night Guard client setup complete."
}

uninstall_client() {

# Older launchers installed a service in the desktop user's home directory.
unit=night-guard-client.service
unit_file="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$unit"
if [[ -e $unit_file || -L $unit_file ]]; then
    systemctl --user disable --now "$unit"
    rm -- "$unit_file"
    systemctl --user daemon-reload
fi

python3 "$root/config/firewall.py" remove client
echo 'Night Guard client uninitialization complete.'
}

client_pids() {
    local proc
    local -a argv
    for proc in /proc/[0-9]*; do
        [[ -O $proc && -r $proc/cmdline ]] || continue
        mapfile -d '' -t argv 2>/dev/null < "$proc/cmdline" || continue
        [[ ${argv[0]:-} =~ (^|/)python(3(\.[0-9]+)?)?$ ]] || continue
        if [[ ${argv[1]:-} == "$app" || ( ${argv[1]:-} == -u && ${argv[2]:-} == "$app" ) ]]; then
            echo "${proc##*/}"
        fi
    done
}

client_status() {
    local ids
    ids=$(client_pids)
    if [[ -n $ids ]]; then echo "Client running (PID $ids)"; else echo 'Client stopped'; fi
}

start_client() {
    if [[ -n $(client_pids) ]]; then client_status; return; fi
    mkdir -p "$(dirname "$log")"
    nohup python3 -u "$app" </dev/null >>"$log" 2>&1 &
    local pid=$!
    sleep 1
    if ! kill -0 "$pid" 2>/dev/null; then tail -n 15 "$log" >&2; exit 1; fi
    echo "Client started (PID $pid)"
}

stop_client() {
    local pid
    while read -r pid; do
        kill -TERM "$pid" 2>/dev/null || true
    done < <(client_pids)
    for ((i=0; i<50; i++)); do
        if [[ -z $(client_pids) ]]; then echo 'Client stopped'; return; fi
        sleep .1
    done
    echo 'Client did not stop within 5 seconds.' >&2
    exit 1
}

if (( $# > 1 )); then usage >&2; exit 2; fi
action=${1:-help}
action=${action#--}
action=${action#-}
case "$action" in
    help|h) usage ;;
    install|update) install_client ;;
    start) start_client ;;
    stop) stop_client ;;
    restart) stop_client; start_client ;;
    status) client_status ;;
    debug) client_status; if [[ -f $log ]]; then tail -n 20 "$log"; fi ;;
    uninstall) stop_client; uninstall_client ;;
    *) usage >&2; exit 2 ;;
esac
