#!/usr/bin/env bash
# The standard Ultralytics "yolo" command, kept offline and inside this project:  ./yolo.sh predict model=... source=...
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "$ROOT/.venv/bin/yolo" ]]; then
    echo ".venv not found. Run: bash $ROOT/scripts/setup_pi.sh" >&2
    exit 1
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$ROOT/.venv/bin/python" -c "from detect.env import configure; configure()" || exit 1
export YOLO_CONFIG_DIR="$ROOT/vendor"
export YOLO_OFFLINE="${YOLO_OFFLINE:-true}"
export YOLO_AUTOINSTALL="${YOLO_AUTOINSTALL:-false}"
exec "$ROOT/.venv/bin/yolo" "$@"
