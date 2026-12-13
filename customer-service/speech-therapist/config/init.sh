#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

apt_install() {
    local elevate=()
    if (( EUID != 0 )); then
        elevate=(sudo)
    fi
    "${elevate[@]}" apt-get update
    "${elevate[@]}" apt-get install -y "$@"
}

install_ngrok() (
    if command -v ngrok >/dev/null 2>&1; then
        return
    fi
    if ! command -v curl >/dev/null 2>&1; then
        apt_install curl
    fi

    local elevate=()
    if (( EUID != 0 )); then
        elevate=(sudo)
    fi
    local package_files
    package_files=$(mktemp -d)
    trap 'rm -f -- "$package_files/ngrok.asc" "$package_files/ngrok.list"; rmdir -- "$package_files"' EXIT
    curl -fsSL https://ngrok-agent.s3.amazonaws.com/ngrok.asc -o "$package_files/ngrok.asc"
    printf '%s\n' 'deb [signed-by=/etc/apt/keyrings/ngrok.asc] https://ngrok-agent.s3.amazonaws.com bookworm main' > "$package_files/ngrok.list"
    "${elevate[@]}" install -d -m 0755 /etc/apt/keyrings
    "${elevate[@]}" install -m 0644 "$package_files/ngrok.asc" /etc/apt/keyrings/ngrok.asc
    "${elevate[@]}" install -m 0644 "$package_files/ngrok.list" /etc/apt/sources.list.d/ngrok.list
    apt_install ngrok
)

install_ngrok

if ! /usr/bin/python3 -m pip --version >/dev/null 2>&1; then
    apt_install python3 python3-pip
fi

if ! command -v ollama >/dev/null 2>&1; then
    if ! command -v curl >/dev/null 2>&1 || ! command -v zstd >/dev/null 2>&1; then
        apt_install curl zstd
    fi
    installer=$(mktemp)
    trap 'rm -f -- "$installer"' EXIT
    curl -fsSL https://ollama.com/install.sh -o "$installer"
    sh "$installer"
    rm -f -- "$installer"
    trap - EXIT
fi

if (( $# == 0 )); then
    set -- --prepare-server
fi
if (( EUID == 0 )) && [[ -n "${SUDO_USER:-}" && "$SUDO_USER" != root ]]; then
    exec runuser -u "$SUDO_USER" -- /usr/bin/python3 -B config/init_app.py "$@"
fi
exec /usr/bin/python3 -B config/init_app.py "$@"
