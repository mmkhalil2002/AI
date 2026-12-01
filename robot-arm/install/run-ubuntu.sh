#!/usr/bin/env sh
set -eu

install_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
export ARM_SERVER_ENV="$install_dir/.server-env"
if [ ! -x "$ARM_SERVER_ENV/bin/python" ]; then
    printf '%s\n' 'Install the server first with sh install/install-ubuntu.sh.' >&2
    exit 1
fi
exec sh "$install_dir/../config/run-server-ubuntu.sh"
