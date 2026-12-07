#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install uv
fi
uv sync --frozen
uv run python -m ipykernel install --user --name wandb-lab-6 --display-name "W&B Lab 6 (Python 3.11)"
