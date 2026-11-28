#!/usr/bin/env bash
# Build the single-file executable: dist/sr (Linux/macOS) / dist/sr.exe (Windows)
set -euo pipefail
cd "$(dirname "$0")"

if command -v pyinstaller >/dev/null 2>&1; then
    pyinstaller --noconfirm sr.spec
elif command -v uv >/dev/null 2>&1; then
    uv run pyinstaller --noconfirm sr.spec
else
    echo "error: need pyinstaller (pip install pyinstaller) or uv" >&2
    exit 1
fi

echo "built: dist/sr"
