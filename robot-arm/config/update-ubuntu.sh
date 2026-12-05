#!/usr/bin/env sh
# Fast-forward the source checkout, refresh runtime packages, and update the
# installed systemd service without changing system Python packages.
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd -P)
cd "$repo_dir"

if ! command -v git >/dev/null 2>&1; then
    printf '%s\n' 'Git is required to download software updates.' >&2
    exit 1
fi

# Protect tracked local edits from being overwritten by a source update.
if ! git diff --quiet || ! git diff --cached --quiet; then
    printf '%s\n' 'Tracked local changes were found. Commit or stash them before updating.' >&2
    exit 1
fi

# Fast-forward only: stop safely if the checkout has diverged from its remote.
git pull --ff-only

# The installer refreshes requirements and the systemd service. If a valid
# server secret file exists, it also restarts the service after the update.
sh "$script_dir/install-ubuntu.sh"

printf '%s\n' 'Ubuntu server software update completed.'
