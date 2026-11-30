#!/usr/bin/env bash
# Create .venv on a Raspberry Pi (64-bit Raspberry Pi OS) from the bundled wheels. Works offline.
#
#   bash scripts/setup_pi.sh            # create or update .venv
#   bash scripts/setup_pi.sh --recreate # delete and recreate .venv
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
VENV="$ROOT/.venv"

if [[ "$(uname -m)" != "aarch64" ]]; then
    echo "This bundle is for 64-bit ARM (aarch64). This system is $(uname -m)." >&2
    echo "Install the 64-bit Raspberry Pi OS." >&2
    exit 1
fi

HAVE_VERSION="$("$PYTHON" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
TARGET="pi-aarch64-py${HAVE_VERSION/./}"
WHEELS="$ROOT/vendor/wheels/$TARGET"
LOCK="$ROOT/requirements/lock/$TARGET.txt"
if [[ ! -d "$WHEELS" || ! -f "$LOCK" ]]; then
    echo "No bundle for Python $HAVE_VERSION. Bundled Raspberry Pi targets:" >&2
    ls -1 "$ROOT/vendor/wheels" | grep '^pi-' >&2 || echo "  (none)" >&2
    echo "Use a Raspberry Pi OS release with a matching Python (Trixie = 3.13, Bookworm = 3.11)." >&2
    exit 1
fi

# A clone made without Git LFS has small text pointers instead of the wheels and weights.
lfs_pointers() {
    { find "$1" -maxdepth 1 -name "$2" -size -2k -exec grep -l '^version https://git-lfs' {} + 2>/dev/null || true; }
}
POINTERS="$(lfs_pointers "$WHEELS" '*.whl' | wc -l)"
if [[ "$POINTERS" -gt 0 ]]; then
    echo "$POINTERS wheels in vendor/wheels/$TARGET are Git LFS pointers, not the real files." >&2
    echo "Run 'sudo apt install git-lfs', then 'git lfs install && git lfs pull' in the project folder" >&2
    echo "(needs internet once), or copy the full folder instead." >&2
    exit 1
fi
WEIGHT_POINTERS="$(lfs_pointers "$ROOT/weights" '*.pt' | xargs -r -n1 basename | tr '\n' ' ')"
if [[ -n "$WEIGHT_POINTERS" ]]; then
    echo "WARNING: not downloaded (Git LFS pointers, unusable): $WEIGHT_POINTERS" >&2
fi

if [[ "${1:-}" == "--recreate" ]]; then rm -rf "$VENV"; fi
if [[ -x "$VENV/bin/python" ]] && ! "$VENV/bin/python" -c "import sys" 2>/dev/null; then
    echo "Existing .venv is broken (folder moved or Python changed); recreating it"
    rm -rf "$VENV"
fi
if [[ ! -x "$VENV/bin/python" ]]; then
    echo "Creating .venv with Python $HAVE_VERSION"
    # System site packages give access to Picamera2 (the Raspberry Pi camera library preinstalled by the OS).
    "$PYTHON" -m venv --system-site-packages "$VENV"
fi

echo "Installing $TARGET from vendor/wheels (offline)"
"$VENV/bin/python" -m pip install --no-index --find-links "$WHEELS" -r "$LOCK" --disable-pip-version-check --quiet
echo "$TARGET" > "$VENV/detect-bundle.txt"

echo
echo "Environment check:"
cd "$ROOT"
"$VENV/bin/python" -m detect check
echo
echo "Ready. Run commands with:  ./detect.sh <command>   (see docs/MANUAL.md)"
