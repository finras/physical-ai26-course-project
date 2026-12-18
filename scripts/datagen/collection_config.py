"""Targeted collection settings; importable without Isaac Sim."""

import copy
import json
import math
from pathlib import Path
import sys
from uuid import uuid4


def validate_parquet_footers(root):
    """Catch unfinished recording files before the simulator is launched."""
    root = Path(root)
    files = list((root / "data").rglob("*.parquet")) + list((root / "meta").rglob("*.parquet"))
    for path in files:
        size = path.stat().st_size
        with path.open("rb") as handle:
            head = handle.read(4)
            handle.seek(max(size - 8, 0))
            tail = handle.read(8)
        if (size < 12 or head != b"PAR1" or tail[-4:] != b"PAR1"
                or not 0 < int.from_bytes(tail[:4], "little") <= size - 12):
            raise ValueError(
                f"Unfinished or damaged Parquet file: {path}. "
                "Recording was not started; preserve the dataset and recover it before resuming."
            )


def prepare_local_dataset(root, dry_run=False):
    """Return whether to resume; preserve a zero-episode initialization as a backup.

    LeRobot's loader tries the Hub when an empty recording has no episode
    files. Such a recording must be created again, rather than resumed.
    Call only after the previous recording process has stopped.
    """
    root = Path(root)
    if not root.exists():
        return False
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    count = info.get("total_episodes")
    frames = info.get("total_frames")
    if type(count) is not int or count < 0 or type(frames) is not int or frames < 0:
        raise ValueError(f"Invalid episode/frame counts in {info_path}; existing files left untouched.")
    if count > 0:
        validate_parquet_footers(root)
        return True
    saved_files = any(
        path.is_file()
        for folder in ("data", "videos", "meta/episodes")
        for path in (root / folder).rglob("*")
    )
    if frames or saved_files:
        raise ValueError(f"{root}: zero episodes but recorded data exists; existing files left untouched.")
    if dry_run:
        print(f"[Collection] Would back up empty dataset before recording: {root}", file=sys.stderr)
    else:
        backup = root.with_name(f"{root.name}.empty-backup-{uuid4().hex}")
        root.rename(backup)
        print(f"[Collection] Backed up empty dataset to {backup}; recording from scratch.", file=sys.stderr)
    return False


def load_collection_config(path):
    config = json.loads(Path(path).read_text())
    target = config.get("target_successes")
    if type(target) is not int or target < 1:
        raise ValueError("target_successes must be a positive integer (total saved episodes, including resume).")
    positions = config.get("object_position")
    if not isinstance(positions, dict) or not positions:
        raise ValueError("object_position must specify absolute XY ranges for at least one object.")
    for name, axes in positions.items():
        if not isinstance(axes, dict) or set(axes) != {"x", "y"}:
            raise ValueError(f"{name}: specify exactly x and y ranges.")
        for axis, bounds in axes.items():
            if (
                not isinstance(bounds, list) or len(bounds) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds)
                or bounds[0] >= bounds[1]
            ):
                raise ValueError(f"{name}.{axis}: expected two finite bounds with min < max.")
    return config


def apply_collection_config(env_cfg, config):
    """Override the existing separation reset event; ranges here are absolute metres."""
    events = [
        getattr(env_cfg.events, name) for name in dir(env_cfg.events) if not name.startswith("_")
    ]
    events = [
        event for event in events
        if getattr(getattr(event, "func", None), "__name__", "") == "reset_objects_apart"
    ]
    if len(events) != 1:
        raise ValueError("Targeted collection requires exactly one reset_objects_apart event.")
    event = events[0]
    params = copy.deepcopy(event.params)
    for name, axes in config["object_position"].items():
        if name not in params["pose_ranges"]:
            raise ValueError(f"{name} is not included in the object separation reset event.")
        origin = getattr(env_cfg.scene, name).init_state.pos
        for index, axis in enumerate(("x", "y")):
            params["pose_ranges"][name][axis] = tuple(v - origin[index] for v in axes[axis])
    event.params = params


def first_frame_in_ranges(buffer, positions):
    """Only count a successful episode if its first recorded positions meet the requested ranges."""
    if not buffer or buffer["size"] == 0:
        return False
    for name, axes in positions.items():
        position = buffer[f"object_position.{name}"][0]
        for index, axis in enumerate(("x", "y")):
            low, high = axes[axis]
            if not low <= float(position[index]) <= high:
                return False
    return True


def cup_motion_summary(buffer):
    """Describe recorded cup motion before a rejected episode is discarded."""
    if not buffer or not buffer["size"]:
        return None
    blue = buffer.get("object_position.blue_cup")
    pink = buffer.get("object_position.pink_cup")
    if blue is None or pink is None or len(blue) == 0 or len(pink) == 0:
        return None
    lift_cm = 100 * (max(float(p[2]) for p in blue) - float(blue[0][2]))
    delta_cm = [100 * (float(blue[-1][i]) - float(pink[-1][i])) for i in range(3)]
    return (
        f"max_lift_cm={lift_cm:.2f} "
        f"final_delta_cm=({delta_cm[0]:+.2f},{delta_cm[1]:+.2f},{delta_cm[2]:+.2f})"
    )
