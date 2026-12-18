"""Summarize cup episodes and export every numeric sample plus videos to Rerun.

Run from the repository root with the general .venv (no simulator required).
The source dataset is only read. Outputs default to outputs/cup-v0-inspection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rerun as rr
import rerun.blueprint as rrb


def read_tables(paths):
    return pa.concat_tables([pq.read_table(path) for path in sorted(paths)]).to_pydict()


def summarize(data, info):
    episodes = np.asarray(data["episode_index"])
    result = []
    vectors = [key for key, spec in info["features"].items() if len(spec["shape"]) == 1 and spec["shape"][0] > 1]
    for episode in np.unique(episodes):
        ix = np.flatnonzero(episodes == episode)
        action = np.asarray(data["action"], dtype=np.float64)[ix]
        state = np.asarray(data["observation.state"], dtype=np.float64)[ix]
        blue = np.asarray(data["object_position.blue_cup"], dtype=np.float64)[ix]
        pink = np.asarray(data["object_position.pink_cup"], dtype=np.float64)[ix]
        offset = blue[-1] - pink[-1]
        events = np.flatnonzero(np.diff(action[:, 7]) != 0) + 1
        row = {
            "episode_index": int(episode),
            "global_frame_start": int(data["index"][ix[0]]),
            "global_frame_end": int(data["index"][ix[-1]]),
            "frames": len(ix),
            "duration_s": len(ix) / info["fps"],
            "last_timestamp_s": float(data["timestamp"][ix[-1]]),
            "blue_initial_m": blue[0].tolist(),
            "pink_initial_m": pink[0].tolist(),
            "light_intensity_temperature_K": data["lighting.rect_light"][ix[0]],
            "blue_lift_max_cm": float((blue[:, 2].max() - blue[0, 2]) * 100),
            "finger_gap_min_mm": float((state[:, 7] + state[:, 8]).min() * 1000),
            "final_blue_minus_pink_cm": (offset * 100).tolist(),
            "final_geometry_pass": bool(np.all(np.abs(offset[:2]) <= 0.02) and 0.08 <= offset[2] <= 0.10),
            "gripper_events": [
                {"frame": int(data["frame_index"][ix[j]]), "timestamp_s": float(data["timestamp"][ix[j]]),
                 "command": float(action[j, 7]), "state": state[j].tolist(), "action": action[j].tolist(),
                 "blue_m": blue[j].tolist(), "pink_m": pink[j].tolist()}
                for j in events
            ],
            "features": {},
        }
        # Recompute in float64 from samples, rather than trusting float32 metadata stats.
        for key in vectors:
            values = np.asarray(data[key], dtype=np.float64)[ix]
            row["features"][key] = {"initial": values[0].tolist(), "final": values[-1].tolist(),
                                     "min": values.min(axis=0).tolist(), "max": values.max(axis=0).tolist(),
                                     "mean": values.mean(axis=0).tolist(), "std": values.std(axis=0).tolist()}
        result.append(row)
    return result


def export_rerun(root, output, data, info, metadata, include_video):
    rr.init("cup-v0-inspection", strict=True)
    rr.save(output)
    indexes = [rr.TimeColumn("dataset_frame", sequence=data["index"]),
               rr.TimeColumn("dataset_time", duration=np.asarray(data["index"]) / info["fps"])]

    def scalar(path, values):
        rr.send_columns(path, indexes=indexes, columns=rr.Scalars.columns(scalars=values))

    for key, values in data.items():
        values = np.asarray(values, dtype=np.float64)
        prefix = key.replace(".", "/")
        if values.ndim == 1:
            scalar(f"metadata/{prefix}", values)
        else:
            names = info["features"][key]["names"]
            for dim in range(values.shape[1]):
                # Match the standard LeRobot viewer's numeric action/state dimensions.
                leaf = str(dim) if key in ("action", "observation.state") else names[dim]
                scalar(f"{prefix}/{leaf}", values[:, dim])
    blue = np.asarray(data["object_position.blue_cup"], dtype=np.float64)
    pink = np.asarray(data["object_position.pink_cup"], dtype=np.float64)
    delta = blue - pink
    for dim, axis in enumerate("xyz"):
        scalar(f"derived/blue_minus_pink_cm/{axis}", delta[:, dim] * 100)
    state = np.asarray(data["observation.state"], dtype=np.float64)
    scalar("derived/finger_gap_mm", state[:, 7:9].sum(axis=1) * 1000)
    passed = np.all(np.abs(delta[:, :2]) <= 0.02, axis=1) & (delta[:, 2] >= 0.08) & (delta[:, 2] <= 0.10)
    scalar("derived/geometry_pass", passed.astype(float))

    if include_video:
        for key, spec in info["features"].items():
            if spec["dtype"] != "video":
                continue
            timestamps = np.empty(len(data["index"]), dtype=np.int64)
            entities = {}
            for ep in metadata:
                chunk, file = ep[f"videos/{key}/chunk_index"], ep[f"videos/{key}/file_index"]
                path = root / info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)
                entity = f"assets/{key}/{chunk}/{file}"
                if entity not in entities:
                    asset = rr.AssetVideo(path=path)
                    rr.log(entity, asset, static=True)
                    entities[entity] = asset.read_frame_timestamps_nanos()
                mask = np.asarray(data["episode_index"]) == ep["episode_index"]
                times = np.asarray(data["timestamp"])[mask] + ep[f"videos/{key}/from_timestamp"]
                # Use the actual MP4 presentation timestamp nearest each 60 Hz sample.
                pts = entities[entity]
                if len(pts) == 0:
                    raise ValueError(f"Video has no frames: {path}")
                wanted = np.rint(times * 1e9).astype(np.int64)
                right = np.searchsorted(pts, wanted).clip(0, len(pts) - 1)
                left = (right - 1).clip(0, len(pts) - 1)
                nearest = np.where(np.abs(pts[left] - wanted) <= np.abs(pts[right] - wanted), left, right)
                timestamps[mask] = pts[nearest]
                rr.send_columns(f"video/{key.rsplit('.', 1)[-1]}",
                                indexes=[rr.TimeColumn("dataset_frame", sequence=np.asarray(data["index"])[mask]),
                                         rr.TimeColumn("dataset_time", duration=np.asarray(data["index"])[mask] / info["fps"])],
                                columns=rr.VideoFrameReference.columns(
                                    timestamp=timestamps[mask], video_reference=[entity] * int(mask.sum())))

    plot = lambda name, contents: rrb.TimeSeriesView(name=name, contents=contents)
    grasp_views = [
        plot("Cup offset (cm)", "/derived/blue_minus_pink_cm/**"),
        plot("Gripper command: +1 open, -1 close", "/action/7"),
        plot("Finger gap (mm)", "/derived/finger_gap_mm"),
        plot("Episode / local frame / local seconds", ["/metadata/episode_index", "/metadata/frame_index", "/metadata/timestamp"]),
    ]
    if include_video:
        grasp_views = [rrb.Horizontal(rrb.Spatial2DView(origin="/video/front", name="Front"),
                                      rrb.Spatial2DView(origin="/video/wrist", name="Wrist"))] + grasp_views
    rr.send_blueprint(rrb.Blueprint(
        rrb.Tabs(
            rrb.Vertical(*grasp_views, name="Grasp & video"),
            rrb.Vertical(plot("Arm state & targets (rad)",
                              [f"/observation/state/{j}" for j in range(7)] + [f"/action/{j}" for j in range(7)]),
                         plot("Finger positions (m)", ["/observation/state/7", "/observation/state/8"]), name="Joints"),
            rrb.Vertical(plot("Blue cup root (m)", "/object_position/blue_cup/**"),
                         plot("Pink cup root (m)", "/object_position/pink_cup/**"),
                         plot("Geometry check (0/1)", "/derived/geometry_pass"), name="Objects"),
            rrb.Vertical(plot("Light intensity (USD input)", "/lighting/rect_light/intensity"),
                         plot("Color temperature (K)", "/lighting/rect_light/color_temperature"),
                         plot("Material RGB (0..1)", "/object_color/**"), name="Lighting & colors"),
        ), rrb.TimePanel(timeline="dataset_frame", sequence_cursor=0, fps=info["fps"]),
        auto_layout=False, auto_views=False,
    ))
    rr.get_global_data_recording().flush()
    rr.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/HappyEvan/cup-v0"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cup-v0-inspection"))
    parser.add_argument("--no-video", action="store_true", help="Export numeric samples only")
    args = parser.parse_args()
    info = json.loads((args.root / "meta/info.json").read_text())
    data = read_tables(args.root.glob("data/chunk-*/*.parquet"))
    # Keep timeline order stable even when storage is split across multiple files.
    order = np.argsort(data["index"])
    data = {key: [values[j] for j in order] for key, values in data.items()}
    metadata_table = read_tables(args.root.glob("meta/episodes/chunk-*/*.parquet"))
    metadata = [dict(zip(metadata_table, values)) for values in zip(*metadata_table.values())]
    summary = summarize(data, info)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "episodes.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    output = args.output_dir / "cup-v0.rrd"
    export_rerun(args.root, output, data, info, metadata, not args.no_video)
    print(f"{len(summary)} episodes, {len(data['index'])} frames; output: {args.output_dir}")


if __name__ == "__main__":
    main()
