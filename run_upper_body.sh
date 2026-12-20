#!/usr/bin/env bash
# Use PYTHON_BIN=/path/to/python to select a prepared analysis environment.
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${PYTHON_BIN:-}" ]]; then
    analysis_python="$PYTHON_BIN"
elif [[ -x "$repo_dir/.venv-analysis-gpu/bin/python" ]]; then
    analysis_python="$repo_dir/.venv-analysis-gpu/bin/python"
elif [[ -x "$repo_dir/.venv-analysis/bin/python" ]]; then
    analysis_python="$repo_dir/.venv-analysis/bin/python"
else
    analysis_python=python3
fi

exec "$analysis_python" "$repo_dir/scripts/analyze_upper_body.py" "$@"
