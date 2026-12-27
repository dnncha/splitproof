#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -fsSL "https://github.com/dnncha/splitproof/releases/download/v0.2.1/splitproof-0.2.1-py3-none-any.whl" -o "$work/base.whl"
python - "$work" <<'PY'
import hashlib
import sys
import zipfile
from pathlib import Path

root = Path(sys.argv[1])
wheel = root / "base.whl"
if hashlib.sha256(wheel.read_bytes()).hexdigest() != "9451bd7096604a82dd4ba5f03827beff236ffdb30d1a34171fc2317265090e25":
    raise ValueError("unexpected reference wheel")
zipfile.ZipFile(wheel).extractall(root)
PY
suite=${1:-dev}
echo "Reference v0.2.1"
PYTHONPATH="$work" python benchmarks/run.py --suite "$suite" --candidate-only --save "$work/ref.json"
echo "Current checkout"
PYTHONPATH=src python benchmarks/run.py --suite "$suite" --compare "$work/ref.json" "${@:2}"
