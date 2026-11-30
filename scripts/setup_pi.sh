#!/usr/bin/env bash
# Create .venv on a Raspberry Pi (64-bit Raspberry Pi OS) from the bundled wheels. Works offline.
#
#   bash scripts/setup_pi.sh            # create or update .venv
#   bash scripts/setup_pi.sh --recreate # delete and recreate .venv
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_FILE="$ROOT/vendor/wheels/pi-target.txt"
PYTHON="${PYTHON:-python3}"

if [[ ! -f "$TARGET_FILE" ]]; then
    echo "No Raspberry Pi bundle found. Run scripts/prepare_offline.ps1 on a PC with internet first." >&2
    exit 1
fi
TARGET="$(tr -d '[:space:]' < "$TARGET_FILE")"
WHEELS="$ROOT/vendor/wheels/$TARGET"
LOCK="$ROOT/requirements/lock/$TARGET.txt"
NEED_TAG="${TARGET##*-py}"                       # e.g. 313
NEED_VERSION="${NEED_TAG:0:1}.${NEED_TAG:1}"

if [[ "$(uname -m)" != "aarch64" ]]; then
    echo "This bundle is for 64-bit ARM (aarch64). This system is $(uname -m)." >&2
    echo "Install the 64-bit Raspberry Pi OS." >&2
    exit 1
fi

HAVE_VERSION="$("$PYTHON" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
if [[ "$HAVE_VERSION" != "$NEED_VERSION" ]]; then
    echo "The bundle was built for Python $NEED_VERSION but $PYTHON is Python $HAVE_VERSION." >&2
    echo "Rebuild it on the online PC with:  scripts\\prepare_offline.ps1 -Targets pi -PiPython $HAVE_VERSION" >&2
    exit 1
fi

if [[ "${1:-}" == "--recreate" ]]; then rm -rf "$ROOT/.venv"; fi
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    echo "Creating .venv with Python $HAVE_VERSION"
    # System site packages give access to Picamera2 (the Raspberry Pi camera library preinstalled by the OS).
    "$PYTHON" -m venv --system-site-packages "$ROOT/.venv"
fi

echo "Installing $TARGET from vendor/wheels (offline)"
"$ROOT/.venv/bin/python" -m pip install --no-index --find-links "$WHEELS" -r "$LOCK" --disable-pip-version-check

echo
echo "Environment check:"
cd "$ROOT"
"$ROOT/.venv/bin/python" -m detect check
echo
echo "Ready. Run commands with:  ./detect.sh <command>   (see docs/MANUAL.md)"
