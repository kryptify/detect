#!/usr/bin/env bash
# Run the project CLI with the project's .venv:  ./detect.sh <command> [options]
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    echo ".venv not found. Run: bash $ROOT/scripts/setup_pi.sh" >&2
    exit 1
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$ROOT/.venv/bin/python" -m detect "$@"
