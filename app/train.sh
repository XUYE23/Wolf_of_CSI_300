#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python code/src/featurework.py --app-root .
python code/src/train.py --app-root .
