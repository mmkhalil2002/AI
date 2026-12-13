#!/usr/bin/env bash
set -euo pipefail
config_dir=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bash "$config_dir/unrun-server.sh"
exec bash "$config_dir/run-server.sh"
