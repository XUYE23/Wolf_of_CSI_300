#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="${1:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$APP_ROOT"

PYTHON_BIN="${PYTHON:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  if [ -x /d/Anaconda/python.exe ]; then
    PYTHON_BIN=/d/Anaconda/python.exe
  elif [ -x /mnt/d/Anaconda/python.exe ]; then
    PYTHON_BIN=/mnt/d/Anaconda/python.exe
  else
    echo "[VERIFY] FAIL: python interpreter not found" >&2
    exit 1
  fi
fi

mkdir -p output
"$PYTHON_BIN" code/src/test.py --app-root .
before="$("$PYTHON_BIN" code/test/md5_result.py output/result.csv)"
"$PYTHON_BIN" code/src/test.py --app-root .
after="$("$PYTHON_BIN" code/test/md5_result.py output/result.csv)"

if [ "$before" != "$after" ]; then
  echo "[VERIFY] FAIL: md5 mismatch before=$before after=$after" >&2
  exit 1
fi

echo "[VERIFY] OK $after"
