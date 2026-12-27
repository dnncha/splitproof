#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -fsSL "https://github.com/dnncha/splitproof/releases/download/v0.3.0/splitproof-0.3.0-py3-none-any.whl" -o "$work/base.whl"
python - "$work" <<'PY'
import hashlib
import sys
import zipfile
from pathlib import Path

root = Path(sys.argv[1])
wheel = root / "base.whl"
if hashlib.sha256(wheel.read_bytes()).hexdigest() != "30bcbef641b281dc27610587695ff15046a41b8a2b7a480aae6830d315de8ee0":
    raise ValueError("unexpected reference wheel")
zipfile.ZipFile(wheel).extractall(root)
PY
suite=${1:-dev}
echo "Reference v0.3.0"
PYTHONPATH="$work" python benchmarks/run.py --suite "$suite" --candidate-only --save "$work/ref.json"
echo "Current checkout"
PYTHONPATH=src python benchmarks/run.py --suite "$suite" --compare "$work/ref.json" "${@:2}"
