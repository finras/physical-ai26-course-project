#!/usr/bin/env bash
# Add the missing RDF tools without installing into the simulator environment.
set -euo pipefail
cup_v4_setup_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$cup_v4_setup_root"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--dry-run" ) ]]; then
    echo "Usage: bash scripts/setup_cup_v4_tools.sh [--dry-run]" >&2
    exit 2
fi
cup_v4_setup_candidates=("$cup_v4_setup_root/.venv/bin/python" python python3)
if [[ -n "${GENERAL_PYTHON:-}" ]]; then
    cup_v4_setup_candidates=("$GENERAL_PYTHON")
fi
cup_v4_setup_python=""
for cup_v4_setup_candidate in "${cup_v4_setup_candidates[@]}"; do
    if command -v "$cup_v4_setup_candidate" >/dev/null 2>&1; then
        cup_v4_setup_python="$(command -v "$cup_v4_setup_candidate")"
        break
    fi
done
if [[ -z "$cup_v4_setup_python" ]]; then
    echo 'No Python found. Set GENERAL_PYTHON to the container Python executable.' >&2
    exit 2
fi
cup_v4_setup_target="$cup_v4_setup_root/outputs/cup-v4-tools/site-packages"
cup_v4_setup_command=(
    "$cup_v4_setup_python" -m pip install --upgrade
    --target "$cup_v4_setup_target"
    -r "$cup_v4_setup_root/requirements-cup-v4-tools.txt"
)
printf '%q ' "${cup_v4_setup_command[@]}"
printf '\n'
if [[ "${1:-}" == "--dry-run" ]]; then
    exit 0
fi
"${cup_v4_setup_command[@]}"
GENERAL_PYTHON="$cup_v4_setup_python" bash scripts/build_cup_v4.sh --check-env
