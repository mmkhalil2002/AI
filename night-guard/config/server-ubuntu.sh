#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
units=(night_guard_control_server.service night_guard_camera_server.service)

usage() {
    cat <<'HELP'
Night Guard - camera and control servers
Usage: bash config/server-ubuntu.sh -command
  -install     Install, enable and start both services
  -start       Start both services, installing if needed
  -stop        Stop both servers
  -restart     Restart both services and reread settings
  -status      Show both service states
  -update      Upgrade dependencies and reinstall both services
  -uninstall   Remove both services and firewall rules, keep settings
  -debug       Open camera diagnostics (optional video port)
  -help        Show this list without changing anything
HELP
}

write_unit() {
    local role=$1 groups=$2
    local unit="night_guard_${role}_server.service"
    local environment=''
    if [[ $role == control ]]; then
        environment='EnvironmentFile=-/etc/night-guard-control.env'
    fi
    cat > "$unit_file" <<UNIT
[Unit]
Description=Night Guard $role server
After=network-online.target
Wants=network-online.target

[Service]
Type=exec
User=$service_user
SupplementaryGroups=$groups
$environment
ExecStart=:/usr/bin/python3 -u "${unit_root}/python/night_guard_${role}_server.py"
Restart=on-failure
RestartSec=5s

[Install]
WantedBy=multi-user.target
UNIT
    sudo install -m 0644 "$unit_file" "/etc/systemd/system/$unit"
}

install_servers() {
    if (( EUID == 0 )); then
        echo 'Run as the robot user without sudo.' >&2
        exit 1
    fi
    local upgrade=() control_groups='' mode
    if [[ $1 == update ]]; then upgrade=(--upgrade); fi
    for file in .env.control night_guard_camera_server.py night_guard_control_server.py; do
        [[ -r "$root/python/$file" ]] || { echo "Missing python/$file" >&2; exit 1; }
    done
    sudo apt-get update
    sudo apt-get install -y python3 python3-pip ufw v4l-utils libgl1 libglib2.0-0t64
    python3 "$root/config/generate_requirements.py" server
    python3 -m pip install --user --break-system-packages "${upgrade[@]}" -r "$root/requirements-server.txt" -r "$root/requirements-control.txt"
    mode=$(python3 -c 'from dotenv import dotenv_values; import sys; print(dotenv_values(sys.argv[1])["MODE"])' "$root/python/.env.control")
    case "$mode" in
        hardware)
            sudo apt-get install -y python3-lgpio
            for group in gpio i2c; do
                getent group "$group" >/dev/null || { echo "Missing device group $group" >&2; exit 1; }
            done
            control_groups='gpio i2c' ;;
        simulation) ;;
        *) echo "Invalid control MODE: $mode" >&2; exit 1 ;;
    esac
    configure_video
    if [[ $root == *$'\n'* || $root == *$'\r'* ]]; then
        echo 'The project path must fit on one line.' >&2
        exit 1
    fi
    unit_root=${root//\\/\\\\}
    unit_root=${unit_root//\"/\\\"}
    unit_root=${unit_root//%/%%}
    service_user=${SUDO_USER:-$(id -un)}
    unit_file="$(mktemp)"
    trap 'rm -f -- "$unit_file"' EXIT
    write_unit camera video
    write_unit control "$control_groups"
    sudo systemctl daemon-reload
    if [[ -e /etc/systemd/system/night-guard-server.service ]]; then
        sudo systemctl disable --now night-guard-server.service
    fi
    sudo systemctl enable "${units[@]}"
    sudo systemctl restart "${units[@]}"
}

configure_video() {
python3 - "$root/python/.env.camera" <<'PYTHON'
import sys
from pathlib import Path

from dotenv import dotenv_values

path = Path(sys.argv[1])
defaults = """CAMERA_COUNT=2
FRONT_CAMERA=auto
BACK_CAMERA=auto
LEFT_CAMERA=auto
RIGHT_CAMERA=auto
# Use positive dimensions supported by all enabled cameras, e.g. 640x480 or 1280x720.
# Ubuntu only: set WIDTH=0 and HEIGHT=0 together to select the lowest common resolution.
WIDTH=640
HEIGHT=480
# Requested frame rate: 1-120 FPS. Choose a rate supported by your cameras, e.g. 10, 15, or 30.
FPS=10
# MJPEG (or MJPG) requests compressed capture. AUTO uses automatic format selection.
VIDEO_FORMAT=MJPEG
JPEG_QUALITY=80
SERVER_HOST=127.0.0.1
SERVER_PORT=14095
"""
try:
    with path.open("x", encoding="utf-8") as config:
        config.write(defaults)
except FileExistsError:
    pass

try:
    settings = dotenv_values(path)
    port = int(settings.get("SERVER_PORT", 14095))
    if not 1 <= port <= 65535:
        raise ValueError("Port must be from 1 to 65535")
except (TypeError, ValueError) as exc:
    sys.exit(f"{path.name}: {exc}")
PYTHON
python3 "$root/config/firewall.py" apply server
ufw_status="$(sudo ufw status)"
if [[ $ufw_status == 'Status: inactive'* ]]; then
    echo 'UFW is inactive. The rule is saved and will apply when UFW is enabled.'
fi
echo "Night Guard server setup complete."
}

stop_manual_servers() {
    local server
    for server in "$root/python/night_guard_control_server.py" "$root/python/night_guard_camera_server.py"; do
sudo python3 - "$server" <<'PYTHON'
import os
from pathlib import Path
import re
import select
import signal
import sys

target = Path(sys.argv[1]).resolve()
for process in Path("/proc").iterdir():
    if not process.name.isdecimal():
        continue
    try:
        pid = int(process.name)
        executable = (process / "exe").resolve(strict=True)
        if not re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", executable.name):
            continue
        arguments = (process / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        for argument in arguments[1:]:
            if argument.startswith((b"-c", b"-m")):
                break
            if argument.startswith(b"-"):
                continue
            script = process / "cwd" / os.fsdecode(argument)
            if script.resolve() == target:
                fd = os.pidfd_open(pid)
                try:
                    # Recheck after opening the descriptor in case the PID was reused.
                    if (process / "cmdline").read_bytes().rstrip(b"\0").split(b"\0") != arguments:
                        break
                    print(f"Stopping manually launched Night Guard server (PID {pid}).", flush=True)
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
                    wait = select.poll()
                    wait.register(fd, select.POLLIN)
                    if not wait.poll(15000):
                        sys.exit(f"Night Guard server PID {pid} did not exit within 15 seconds.")
                finally:
                    os.close(fd)
            break
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        continue
PYTHON
    done
}

uninstall_servers() {
    local unit
    for unit in "${units[@]}"; do
        if [[ -e /etc/systemd/system/$unit || -L /etc/systemd/system/$unit ]]; then
            sudo systemctl disable --now "$unit"
            sudo rm -- "/etc/systemd/system/$unit"
        fi
    done
    sudo systemctl daemon-reload
    python3 "$root/config/firewall.py" remove server
}

action=${1:-help}
action=${action#--}
action=${action#-}
if (( $# > 1 )) && [[ $action != debug ]]; then usage >&2; exit 2; fi
case "$action" in
    install|update) install_servers "$action" ;;
    start)
        if systemctl cat "${units[0]}" >/dev/null 2>&1 && systemctl cat "${units[1]}" >/dev/null 2>&1; then
            sudo systemctl start "${units[@]}"
        else
            install_servers install
        fi ;;
    restart) sudo systemctl restart "${units[@]}" ;;
    stop) sudo systemctl stop "${units[@]}"; stop_manual_servers ;;
    status) systemctl --no-pager status "${units[@]}" ;;
    uninstall) uninstall_servers ;;
    debug) shift; set +e ;;
    help|h) usage ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $action != debug ]]; then exit 0; fi

# Read-only camera and server diagnostics. Run as the account that starts Night Guard.
set -uo pipefail
shopt -s nullglob
export LC_ALL=C

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unit=night_guard_camera_server.service

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: bash config/server-ubuntu.sh -debug [video-port]'
    echo 'Interactive camera diagnostics; select a question or the full report.'
    exit 0
fi
if [[ $(uname -s) != Linux ]]; then
    echo 'Run this diagnostic on the Ubuntu machine with the cameras attached.' >&2
    exit 1
fi

# Read only SERVER_PORT with the same dotenv parser as the server. Never source
# the .env file as shell code. A positional port overrides it for a server run with -p.
port=${1:-}
if [[ -z $port ]] && command -v python3 >/dev/null; then
    port="$(python3 -c 'import sys; from dotenv import dotenv_values; print(dotenv_values(sys.argv[1]).get("SERVER_PORT") or 14095)' "$root/python/.env.camera" 2>/dev/null)"
fi
port=${port:-14095}
if [[ $# -gt 1 || ! $port =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
    echo 'Provide one TCP port from 1 through 65535.' >&2
    exit 2
fi
port=$((10#$port))

section() { printf '\n=== %s ===\n' "$1"; }


usb_nodes() {
    local n path
    for n in /dev/video[0-9]*; do
        path="$(readlink -f "/sys/class/video4linux/${n##*/}/device")"
        [[ $path == *usb* ]] && printf '%s\n' "$n"
    done
}
detect() {
    section 'Are USB cameras detected?'
    v4l2-ctl --list-devices
    local n
    while read -r n; do
        printf 'USB node: %s (%s)\n' "$n" "$(cat "/sys/class/video4linux/${n##*/}/name" 2>/dev/null)"
    done < <(usb_nodes)
    echo 'Detection alone does not prove video delivery.'
}
owners() {
    section 'Which cameras are open and by whom?'
    local n ids pid
    while read -r n; do
        ids="$(fuser "$n" 2>/dev/null)"
        if [[ -n $ids ]]; then
            echo "$n: OPEN (visible process owners)"
            for pid in $ids; do ps -p "$pid" -o pid,user,args; done
        else
            echo "$n: No visible owner (permissions may hide owners)."
        fi
    done < <(usb_nodes)
}
status_check() {
    section 'Are cameras connected to Night Guard?'
    local data
    if data="$(curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:$port/status")"; then
        printf '%s\n' "$data" | python3 -m json.tool || printf '%s\n' "$data"
        printf '%s\n' "$data" | python3 -c '
import json,sys
def walk(x,path=""):
    if isinstance(x,dict):
        if "connected" in x or "enabled" in x:
            e=x.get("enabled"); c=x.get("connected")
            print(path or "camera",":", "DISABLED" if e is False else "CONNECTED (server reported)" if c is True else "OFFLINE" if c is False else "UNKNOWN")
        for k,v in x.items():
            if isinstance(v,(dict,list)): walk(v,path+"/"+str(k))
    elif isinstance(x,list):
        for i,v in enumerate(x): walk(v,path+"/"+str(i))
try: walk(json.load(sys.stdin))
except ValueError: print("Status is not valid JSON.")
'
        echo 'Fresh video frames are not independently verified by connected status.'
    else
        echo "FAIL: Local HTTP status unavailable on port $port."
    fi
}
network() {
    section 'Can the remote client connect?'
    hostname -I
    ss -ltnp "sport = :$port"
    echo '0.0.0.0 means all IPv4 interfaces; 127.0.0.1 means local only.'
    if command -v ufw >/dev/null; then sudo -n ufw status || echo 'Firewall status unavailable; run sudo ufw status manually.'; fi
    status_check
    echo "On Windows PowerShell run: Test-NetConnection -ComputerName <Ubuntu-IP> -Port $port"
    echo 'Local checks cannot prove remote connectivity.'
}
frames() {
    section 'Which USB camera nodes actually generate frames?'
    echo 'Direct tests are skipped for devices with visible owners. No server is stopped.'
    local n info out rc
    while read -r n; do
        info="$(timeout 5 v4l2-ctl -d "$n" -D 2>&1)"
        if ! grep -Eq 'Video Capture' <<< "$info"; then
            echo "$n: SKIPPED (not a confirmed capture node)"
            continue
        fi
        if fuser "$n" >/dev/null 2>&1; then
            echo "$n: BUSY — use server status; direct frames not verified."
            continue
        fi
        out="$(timeout 12 v4l2-ctl -d "$n" --stream-mmap --stream-count=30 --stream-to=/dev/null 2>&1)"
        rc=$?
        printf '%s\n' "$out"
        if (( rc == 0 )); then echo "$n: PASS — 30-frame capture completed."
        elif grep -qi 'busy' <<< "$out"; then echo "$n: BUSY — frame test inconclusive."
        elif (( rc == 124 )); then echo "$n: TIMEOUT — capture did not complete."
        else echo "$n: FAIL — capture error ($rc)."; fi
    done < <(usb_nodes)
}
service_check() {
    section 'Is Night Guard running?'
    systemctl show "$unit" -p ActiveState -p SubState -p MainPID
    ps -eo pid,user,args | grep '[n]ight_guard_camera_server.py' || echo 'No matching process found.'
    ss -ltnp "sport = :$port"
}
quick() {
    detect
    owners
    service_check
    network
    frames
}

full_report() {
section 'Host and permissions'
# uname prints the running kernel. id shows whether this session already has
# the video group. Device ACLs can also grant access without video membership.
uname -sr
id

section 'USB devices and topology'
# lsusb lists devices that successfully enumerated. lsusb -t shows the parent
# hub/root bus, loaded drivers (look for uvcvideo), and negotiated link speeds.
# Compare upstream paths as well as port numbers when testing multiple hubs.
if command -v lsusb >/dev/null; then
    lsusb
    lsusb -t
else
    echo 'lsusb is unavailable. Ubuntu provides it in the usbutils package.'
fi

section 'V4L2 device nodes and stable names'
# A physical webcam can expose multiple /dev/video nodes, including metadata.
# The by-id and by-path links show which node each stable name currently targets.
nodes=(/dev/video[0-9]*)
if (( ${#nodes[@]} )); then
    ls -l -- "${nodes[@]}"
else
    echo 'No /dev/video* nodes were found. Check whether lsusb sees the cameras and uvcvideo is bound.'
fi
for directory in /dev/v4l/by-id /dev/v4l/by-path; do
    if [[ -d $directory ]]; then
        ls -l -- "$directory"
    fi
done

section 'V4L2 capabilities and advertised modes'
# --list-devices groups nodes by device. --all reports capabilities, controls,
# and the current/default format visible to v4l2-ctl. --list-formats-ext reports
# advertised formats (such as MJPG and YUYV), sizes, and frame intervals.
# These queries do not capture frames or confirm the live server's exact mode.
if command -v v4l2-ctl >/dev/null; then
    timeout 10s v4l2-ctl --list-devices
    for node in "${nodes[@]}"; do
        printf '\n--- %s ---\n' "$node"
        if [[ ! -r $node || ! -w $node ]]; then
            echo 'Current account lacks read or write access. Compare its groups with the device owner and service user.'
        fi
        timeout 8s v4l2-ctl -d "$node" --all ||
            echo 'Capability query failed or timed out.'
        timeout 8s v4l2-ctl -d "$node" --list-formats-ext ||
            echo 'Mode query failed or timed out. This can also happen on a metadata node.'
    done
else
    echo 'v4l2-ctl is unavailable. Ubuntu provides it in the v4l-utils package.'
fi

section 'Recent USB and camera kernel messages'
# sudo dmesg -T | grep -Ei 'uvc|bandwidth|usb.*reset|usb.*error|not enough' | tail -50
# dmesg reads the kernel ring buffer. -T renders approximate wall-clock times.
# grep keeps USB/UVC warnings of interest. tail limits the report to 50 lines.
# Capture dmesg first so permission failures are distinguishable from no matches.
if messages="$(sudo dmesg -T)"; then
    relevant="$(printf '%s\n' "$messages" |
        grep -Ei 'uvc|bandwidth|usb.*reset|usb.*error|not enough' | tail -50)"
    if [[ -n $relevant ]]; then
        printf '%s\n' "$relevant"
        if grep -Eiq 'not enough|insufficient|no space left|bandwidth.*(fail|exceed)' <<< "$relevant"; then
            echo 'Possible resource or bandwidth failure. Compare the timestamps with when the camera failed.'
        fi
        if grep -Eiq 'usb.*reset|usb.*error' <<< "$relevant"; then
            echo 'USB resets or errors were reported. Check whether they coincide with the failed camera start.'
        fi
    else
        echo 'No matching messages in the current kernel buffer.'
    fi
else
    echo 'Could not read kernel messages. Check sudo access and dmesg permissions.'
fi

section 'Processes using camera nodes'
# fuser -v lists processes with each node open. Night Guard itself is expected
# while it is streaming. Another capture process can make a camera busy.
if (( ${#nodes[@]} )) && command -v fuser >/dev/null; then
    if ! sudo fuser -v "${nodes[@]}"; then
        echo 'No camera owners were reported, or the process query failed.'
    fi
elif ! command -v fuser >/dev/null; then
    echo 'fuser is unavailable. Ubuntu provides it in the psmisc package.'
fi

section 'Night Guard service and local listener'
# systemctl show reports the current state and configured user/groups.
# journalctl prints the most recent messages for the unit in this boot.
if command -v systemctl >/dev/null; then
    systemctl show "$unit" -p LoadState -p ActiveState -p SubState -p MainPID -p User -p SupplementaryGroups
fi
if command -v journalctl >/dev/null; then
    sudo journalctl -b -u "$unit" -n 50 --no-pager ||
        echo 'Could not read the service journal.'
fi

# ss lists listening TCP sockets on the video port. curl tests the local
# /status endpoint, which distinguishes connected, offline, and disabled slots.
if command -v ss >/dev/null; then
    ss -ltn "sport = :$port"
fi
if command -v curl >/dev/null; then
    if status="$(curl --noproxy '*' --fail --silent --show-error --max-time 4 "http://127.0.0.1:$port/status")"; then
        printf 'Night Guard /status: %s\n' "$status"
        echo 'Connected is server-reported status; it does not independently prove fresh frames.'
    else
        echo "Could not reach /status on localhost:$port. Check the listener, bind address, and video port above."
    fi
else
    echo 'curl is unavailable. Install it to include the local /status check.'
fi

}


run_check() {
    local rc
    timeout 12 "$@"; rc=$?
    if ((rc)); then echo "Check returned $rc; inspect output (124 means timeout)."; fi
}
node_query() {
    local n
    while read -r n; do echo "--- $n ---"; run_check v4l2-ctl -d "$n" "$@"; done < <(usb_nodes)
}
kernel_check() {
    local data
    data=$(dmesg -T 2>/dev/null) || data=$(sudo -n dmesg -T 2>/dev/null) || { echo 'UNKNOWN: kernel log permission denied; run sudo dmesg -T.'; return; }
    local matches
    matches=$(grep -Ei "$1" <<< "$data" | tail -40)
    if [[ -n $matches ]]; then printf '%s\n' "$matches"; echo 'WARNING: matching historical events found; compare timestamps with failure.'; else echo 'No matching events in accessible kernel buffer.'; fi
}
http_check() {
    curl --noproxy '*' -sS --max-time 5 -o /dev/null -w 'HTTP %{http_code}; connect %{time_connect}s; total %{time_total}s\n' "http://127.0.0.1:$port/status" || echo 'FAIL: HTTP request failed.'
}
config_check() {
    python3 - "$root" <<'PYCFG'
import pathlib,sys,re
root=pathlib.Path(sys.argv[1]); found=False
for name in ('python/.env.camera','python/.env','config/.env.camera','config/.env'):
 p=root/name
 if not p.is_file(): continue
 found=True; print(p)
 for line in p.read_text(errors='replace').splitlines():
  m=re.match(r'\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)',line)
  if not m: continue
  k,v=m.groups()
  if re.search(r'TOKEN|KEY|SECRET|PASS|AUTH|CREDENTIAL',k,re.I): continue
  if re.fullmatch(r'SERVER_(PORT|HOST|BIND|ADDRESS)|(?:FRONT|BACK|LEFT|RIGHT)(?:_CAMERA)?_(?:DEVICE|ENABLED|WIDTH|HEIGHT|FPS|FORMAT)|CAMERA_(?:FRONT|BACK|LEFT|RIGHT)(?:_DEVICE|_ENABLED)?',k): print(k+'='+v)
if not found: print('No expected configuration files found.')
PYCFG
    echo 'Displayed settings are a limited allowlist, not proof of effective runtime configuration.'
}
check() {
    section "${questions[$1]}"
    case "$1" in
    1) detect;; 2) owners;; 3) frames;; 4) status_check;; 5) service_check;; 6) network;; 7) quick;; 8) full_report;;
    9) run_check lsusb;;
    10) run_check lsusb -t; echo '480M indicates USB 2.0; shared hubs share upstream capacity.';;
    11) node_query -D; echo 'Use Video Capture device capabilities, not metadata-only nodes.';;
    12) node_query --list-formats-ext;;
    13) node_query --get-fmt-video --get-parm; echo 'Configured format/FPS is not measured FPS.';;
    14) ls -l /dev/v4l/by-id /dev/v4l/by-path 2>/dev/null || echo 'Some stable-name directories unavailable.';;
    15) id; while read -r n; do ls -l "$n"; if [[ -r $n && -w $n ]]; then echo 'Current user has read/write access'; else echo 'WARNING: access missing'; fi; done < <(usb_nodes);;
    16) kernel_check 'bandwidth|not enough|no space left|altsetting';;
    17) kernel_check 'usb.*(disconnect|reset|error)|uvc.*(fail|error)';;
    18) kernel_check 'over.current|under.voltage|undervoltage';;
    19) run_check lsmod | grep -E 'uvcvideo|videodev' || echo 'Modules not listed; may be built in.';;
    20) systemctl show "$unit" -p LoadState -p ActiveState -p SubState -p MainPID -p Result -p NRestarts -p ExecMainStatus;;
    21) journalctl -b -u "$unit" -n 60 --no-pager;;
    22) journalctl -b -u "$unit" -p warning -n 50 --no-pager;;
    23) systemctl is-enabled "$unit";;
    24) ps -eo pid,ppid,user,etime,%cpu,%mem,comm,args | grep '[n]ight_guard_camera_server.py' || echo 'No matching process visible.';;
    25) ss -ltnp "sport = :$port"; echo 'Check local-only versus all-interface binding and owner.';;
    26) http_check;;
    27) ip -br addr;;
    28) ip route; ip -6 route;;
    29) ss -tnp "sport = :$port"; echo 'ESTAB indicates TCP connection, not video delivery.';;
    30) if command -v ufw >/dev/null; then sudo -n ufw status verbose || echo 'UNKNOWN: run sudo ufw status verbose'; else echo 'UFW not installed; other firewall rules may exist.'; fi;;
    31) local target; read -r -p 'Windows client IP: ' target; if [[ $target =~ ^[0-9a-fA-F:.]+$ ]]; then ping -c 3 -W 2 -- "$target" || echo 'Ping failed; ICMP may be blocked.'; else echo 'Enter a numeric IP address.'; fi;;
    32) echo 'Run on Windows PowerShell:'; for a in $(hostname -I); do [[ $a == *:* ]] || echo "Test-NetConnection -ComputerName $a -Port $port"; done; echo 'TcpTestSucceeded True confirms TCP reachability only.';;
    33) config_check;;
    34) uptime; free -h; df -h /; ps -eo pid,comm,%cpu,%mem --sort=-%cpu | head -12;;
    35) local t; for t in /sys/class/thermal/thermal_zone*/temp; do echo "$t: $(awk '{print $1/1000 " C"}' "$t")"; done; if command -v vcgencmd >/dev/null; then vcgencmd get_throttled; else echo 'vcgencmd unavailable; power throttling not verified.'; fi;;
    36) uname -a; cat /etc/os-release; python3 --version; for t in v4l2-ctl lsusb curl fuser ss ffmpeg; do command -v "$t" || echo "Missing: $t"; done;;
    37) local dest; dest=$(mktemp "$HOME/night-guard-debug-XXXXXX.log") || return; chmod 600 "$dest"; (quick; for i in 10 16 17 18 20 26 29 34 35; do check "$i"; done) > "$dest" 2>&1; echo "Saved report: $dest (review for IPs and process details before sharing).";;
    38) local i; for i in 1 2 4 5 10 16 17 18 20 25 26 29 34 35; do check "$i"; done;;
    esac
}
questions=(Exit 'Are USB cameras detected?' 'Which cameras are open and who owns them?' 'Which cameras generate video frames?' 'Are cameras connected to Night Guard?' 'Is the server running?' 'Why can the Windows client not connect?' 'Run all quick checks' 'Full original diagnostic report' 'Which USB devices are attached?' 'Are cameras sharing USB bandwidth?' 'Which nodes support video capture?' 'Which resolutions and formats are supported?' 'What format and FPS are configured?' 'What are the stable camera device names?' 'Does my account have camera permissions?' 'Are there USB bandwidth errors?' 'Are there USB resets or disconnects?' 'Are there power or overcurrent warnings?' 'Are camera kernel modules loaded?' 'Is the systemd service healthy?' 'What are the recent server logs?' 'Are there server warnings or errors?' 'Does the service start at boot?' 'Which server processes are running?' 'Which address and port are listening?' 'Does local HTTP respond and how fast?' 'What are the network interfaces and IPs?' 'What are the network routes?' 'Are remote TCP clients connected?' 'Is UFW blocking connections?' 'Can Ubuntu ping the Windows client?' 'How do I test connectivity from Windows?' 'What camera and server settings are configured?' 'Are CPU RAM or disk overloaded?' 'Is the Pi hot or throttled?' 'Are required diagnostic tools installed?' 'Save a diagnostic report to a file' 'Run extended non-capture diagnostics')
while true; do
    printf '\n========== NIGHT GUARD CAMERA DEBUG =========='
    for ((i=1;i<${#questions[@]};i++)); do printf '\n%2d. %s' "$i" "${questions[i]}"; done
    printf '\n 0. Exit\n'
    read -r -p 'Select an option: ' choice || break
    case "$choice" in 0) break;; [1-9]|[12][0-9]|3[0-8]) check "$choice";; *) echo 'Invalid option.';; esac
done
