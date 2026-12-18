#!/usr/bin/env bash
# Run in the simulator shell. --dry-run prints both commands without starting Isaac Sim.
set -euo pipefail
# Python handles Ctrl+C by cleaning up and may exit with status 0. An explicit
# parent trap prevents that clean exit from starting the next cell's process.
trap 'echo "[Collection] Interrupted; stopping all remaining cells." >&2; exit 130' INT
trap 'echo "[Collection] Terminated; stopping all remaining cells." >&2; exit 143' TERM
collection_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$collection_root"
export HF_LEROBOT_HOME="$collection_root/datasets"
collection_python="${SIM_PYTHON:-python}"
collection_dry_run=false
collection_headless=true
for collection_arg in "$@"; do
    case "$collection_arg" in
        --dry-run) collection_dry_run=true ;;
        --gui) collection_headless=false ;;
        *) echo "Usage: bash scripts/datagen/collect_cup_v3_gaps.sh [--dry-run] [--gui]" >&2; exit 2 ;;
    esac
done

for collection_cell in 0_2 1_2; do
    collection_repo="HappyEvan/cup-v3-gap-${collection_cell}"
    collection_cmd=(
        "$collection_python" scripts/datagen/generate.py
        --task HCIS-CupStacking-SingleArm-v0
        --collection_config "my_specs/collection/cup_v3_cell_${collection_cell}.json"
        --num_demos 200 --num_envs 1
        --device cuda --enable_cameras
        --record --use_lerobot_recorder
        --lerobot_dataset_repo_id "$collection_repo"
    )
    if [[ "$collection_headless" == true ]]; then
        collection_cmd+=(--headless)
    fi
    # A zero-episode initialization cannot be resumed by LeRobot: its loader
    # falls back to the Hub. Preserve it as a backup, then create a fresh dataset.
    collection_mode="$("$collection_python" - "$HF_LEROBOT_HOME/$collection_repo" "$collection_dry_run" <<'PY'
import sys
sys.path.insert(0, "scripts/datagen")
from collection_config import prepare_local_dataset
print("resume" if prepare_local_dataset(sys.argv[1], dry_run=sys.argv[2] == "true") else "create")
PY
)"
    if [[ "$collection_mode" == resume ]]; then
        collection_cmd+=(--resume)
    fi
    printf '%q ' "${collection_cmd[@]}"
    printf '\n'
    if [[ "$collection_dry_run" == false ]]; then
        "${collection_cmd[@]}"
    fi
done
