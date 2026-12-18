#!/usr/bin/env bash
# Run after BOTH collection processes have exited and finalized their datasets.
set -euo pipefail
cup_v4_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$cup_v4_root"
export HF_HUB_OFFLINE=1
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$cup_v4_root/outputs/cache/huggingface-datasets}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/cup-v4-matplotlib}"
# The simulator container mounts an empty .venv and may not have installed the
# local verification package. Import it from this checkout with either Python.
export PYTHONPATH="$cup_v4_root/packages/data_verification/src:$cup_v4_root/outputs/cup-v4-tools/site-packages${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--check-only" && "$1" != "--verify-only" && "$1" != "--check-env" ) ]]; then
    echo "Usage: bash scripts/build_cup_v4.sh [--check-only|--verify-only|--check-env]" >&2
    exit 2
fi
cup_v4_candidates=("$cup_v4_root/.venv/bin/python" python python3)
if [[ -n "${GENERAL_PYTHON:-}" ]]; then
    # An explicit interpreter is authoritative; never silently replace it.
    cup_v4_candidates=("$GENERAL_PYTHON")
fi
cup_v4_python=""
cup_v4_probe_errors=""
for cup_v4_candidate in "${cup_v4_candidates[@]}"; do
    if ! command -v "$cup_v4_candidate" >/dev/null 2>&1; then
        cup_v4_probe_errors+="$cup_v4_candidate: executable not found"$'\n'
        continue
    fi
    if cup_v4_probe_output="$("$cup_v4_candidate" - "${1:-}" 2>&1 <<'PY'
import importlib.util
import sys

required = ["numpy", "pyarrow", "rdflib", "pyshacl", "rich", "matplotlib", "data_verification"]
if sys.argv[1] not in ("--verify-only", "--check-only"):
    required.append("lerobot")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    sys.exit("Missing packages: " + ", ".join(missing))
PY
    )"; then
        cup_v4_python="$(command -v "$cup_v4_candidate")"
        break
    fi
    cup_v4_probe_errors+="$cup_v4_candidate: $cup_v4_probe_output"$'\n'
done
if [[ -z "$cup_v4_python" ]]; then
    printf 'No usable Python environment found:\n%s' "$cup_v4_probe_errors" >&2
    echo 'If rdflib/pyshacl are missing in the simulator container, run: bash scripts/setup_cup_v4_tools.sh' >&2
    echo 'Set GENERAL_PYTHON to an interpreter with the required packages, e.g. GENERAL_PYTHON=python bash scripts/build_cup_v4.sh --check-env' >&2
    exit 2
fi
echo "Python: $cup_v4_python"
if [[ "${1:-}" == "--check-env" ]]; then
    echo "Python dependencies are available. No dataset was written."
    exit 0
fi
if [[ "${1:-}" == "--check-only" ]]; then
    exec "$cup_v4_python" scripts/merge_cup_v4.py --check-only
fi
if [[ "${1:-}" != "--verify-only" ]]; then
    "$cup_v4_python" scripts/merge_cup_v4.py
fi

"$cup_v4_python" scripts/store.py ingest --dataset datasets/HappyEvan/cup-v4
cup_v4_verify_status=0
"$cup_v4_python" scripts/store.py verify \
    --store stores/cup-v4 --spec my_specs/object_pose_eval.ttl \
    --format text --json stores/cup-v4/verification.json || cup_v4_verify_status=$?

# Still write the comparison if a coverage requirement is not met.
cup_v4_compare_status=0
"$cup_v4_python" scripts/store.py compare \
    --store stores/cup-v4 --spec my_specs/object_pose_eval.ttl \
    --rollout-log outputs/rollout/20261217-003718.jsonl \
    --format text --json stores/cup-v4/comparison_20261217-003718.json || cup_v4_compare_status=$?
"$cup_v4_python" scripts/store.py explore --store stores/cup-v4
echo "Verification exit status: $cup_v4_verify_status; comparison exit status: $cup_v4_compare_status"
if [[ "$cup_v4_verify_status" -ne 0 || "$cup_v4_compare_status" -ne 0 ]]; then
    exit 1
fi
echo "cup-v4 store and reports are ready."
echo "This rollout used a cup-v3-trained policy: the comparison measures coverage of the old conditions, not cup-v4 policy performance."
