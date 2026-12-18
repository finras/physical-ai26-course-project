#!/usr/bin/env python3
"""Merge cup-v3 and the two completed gap datasets locally with LeRobot's aggregator."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import pyarrow.parquet as pq

from data_verification.dataset import read_initial_placements
from datagen.collection_config import load_collection_config

ROOT = Path(__file__).resolve().parents[1]
SOURCE_IDS = ("HappyEvan/cup-v3", "HappyEvan/cup-v3-gap-0_2", "HappyEvan/cup-v3-gap-1_2")
OUTPUT_ID = "HappyEvan/cup-v4"


def inspect_dataset(root):
    """Check finalized local episode/frame counts and referenced videos without network access."""
    root = Path(root)
    for file in ("meta/info.json", "meta/stats.json", "meta/tasks.parquet"):
        if not (root / file).is_file():
            raise ValueError(f"Missing {root / file}; finish collection and close its writer first.")
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"{root}: expected a LeRobot v3.0 dataset.")
    placements = read_initial_placements(root)
    if not placements.episode_indices or placements.episode_indices != list(range(info["total_episodes"])):
        raise ValueError(f"{root}: data episode indices disagree with meta/info.json.")
    if sum(placements.frame_counts.values()) != info["total_frames"]:
        raise ValueError(f"{root}: data frame count disagrees with meta/info.json.")
    episodes = []
    for shard in sorted((root / "meta/episodes").glob("**/*.parquet")):
        episodes.extend(pq.read_table(shard).to_pylist())
    if sorted(row["episode_index"] for row in episodes) != placements.episode_indices:
        raise ValueError(f"{root}: episode metadata incomplete; close the collection process first.")
    for row in episodes:
        if row["length"] != placements.frame_counts[row["episode_index"]]:
            raise ValueError(f"{root}: episode {row['episode_index']} has inconsistent length.")
    for key, feature in info["features"].items():
        if feature["dtype"] != "video":
            continue
        files = {(row[f"videos/{key}/chunk_index"], row[f"videos/{key}/file_index"]) for row in episodes}
        for chunk, file in files:
            video = root / info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)
            if not video.is_file() or video.stat().st_size == 0:
                raise ValueError(f"Missing or empty video: {video}")
    return info, placements


def preflight(datasets_root, config_root):
    roots = [Path(datasets_root) / repo for repo in SOURCE_IDS]
    output = Path(datasets_root) / OUTPUT_ID
    if output.exists():
        raise ValueError(f"Destination already exists: {output}. Use the store commands to reverify it; merge will not overwrite it.")
    sources = [inspect_dataset(root) for root in roots]
    reference = sources[0][0]
    for root, (info, _) in zip(roots[1:], sources[1:]):
        for field in ("fps", "robot_type", "features"):
            if info[field] != reference[field]:
                raise ValueError(f"{root}: {field} is incompatible with cup-v3.")
    for cell, root, (info, placements) in zip(("0_2", "1_2"), roots[1:], sources[1:]):
        config = load_collection_config(Path(config_root) / f"cup_v3_cell_{cell}.json")
        if info["total_episodes"] < config["target_successes"]:
            raise ValueError(f"{root}: only {info['total_episodes']} saved episodes; need {config['target_successes']}.")
        for name, axes in config["object_position"].items():
            found = [p for p in placements.placements if p.object_name == name]
            if len(found) != info["total_episodes"]:
                raise ValueError(f"{root}: missing first-frame positions for {name}.")
            outside = [p.episode_index for p in found if not (
                axes["x"][0] <= p.x <= axes["x"][1] and axes["y"][0] <= p.y <= axes["y"][1]
            )]
            if outside:
                raise ValueError(f"{root}: {name} outside its collection range in episodes {outside}.")
    for repo, (info, _) in zip(SOURCE_IDS, sources):
        print(f"{repo}: {info['total_episodes']} episodes, {info['total_frames']} frames", flush=True)
    return roots, output, [info for info, _ in sources]


def merge(datasets_root, config_root, aggregate=None):
    roots, output, infos = preflight(datasets_root, config_root)
    if aggregate is None:
        # Explicit roots and offline mode ensure this operation uses local data only.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ.setdefault("HF_DATASETS_CACHE", str(ROOT / "outputs/cache/huggingface-datasets"))
        from lerobot.datasets.aggregate import aggregate_datasets

        aggregate = aggregate_datasets
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cup-v4-merge-", dir=output.parent) as folder:
        staging = Path(folder) / "dataset"
        aggregate(repo_ids=list(SOURCE_IDS), aggr_repo_id=OUTPUT_ID, roots=roots, aggr_root=staging)
        merged, _ = inspect_dataset(staging)
        for field in ("total_episodes", "total_frames"):
            if merged[field] != sum(info[field] for info in infos):
                raise ValueError(f"Merged {field} does not equal the sum of the sources.")
        if merged["features"] != infos[0]["features"]:
            raise ValueError("Merged feature definitions differ from the sources.")
        (staging / "merge_manifest.json").write_text(json.dumps({
            "repo_id": OUTPUT_ID,
            "sources": [dict(repo_id=repo, root=str(root.resolve()),
                             total_episodes=info["total_episodes"], total_frames=info["total_frames"])
                        for repo, root, info in zip(SOURCE_IDS, roots, infos)],
        }, indent=2) + "\n")
        if output.exists():
            raise ValueError(f"Destination appeared during merge: {output}; refusing to overwrite it.")
        staging.rename(output)
    print(f"Merged into {output}: {merged['total_episodes']} episodes, {merged['total_frames']} frames.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--check-only", action="store_true", help="Validate all three sources without merging.")
    args = parser.parse_args()
    config_root = ROOT / "my_specs/collection"
    try:
        if args.check_only:
            preflight(args.datasets_root, config_root)
            print("Preflight passed. No dataset was written.")
        else:
            merge(args.datasets_root, config_root)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
