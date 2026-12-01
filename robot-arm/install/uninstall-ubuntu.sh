#!/usr/bin/env sh
set -eu

install_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
server_env=$install_dir/.server-env
if [ -L "$server_env" ]; then
    printf 'Expected a local server environment directory at %s\n' "$server_env" >&2
    exit 1
fi
rm -rf -- "$server_env"
printf '%s\n' 'Ubuntu server dependencies have been removed.'
