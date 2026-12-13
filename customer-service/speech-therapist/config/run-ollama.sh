#!/usr/bin/env bash
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/init.sh" --ollama-only
