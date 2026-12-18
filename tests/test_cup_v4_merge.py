"""Local merge preflight and real LeRobot aggregation on tiny temporary datasets."""

import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

TEST_CACHE = tempfile.TemporaryDirectory(prefix="cup-v4-test-cache-")
os.environ.setdefault("HF_DATASETS_CACHE", TEST_CACHE.name)


def tearDownModule():
    TEST_CACHE.cleanup()


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("merge_cup_v4", ROOT / "scripts/merge_cup_v4.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
CONFIGS = ROOT / "my_specs/collection"


class MergePreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for repo, count, x in zip(module.SOURCE_IDS, (1, 5, 1), (8.90, 8.8333, 8.90)):
            self.write_dataset(self.root / repo, count, x)

    def write_dataset(self, root, count, x):
        (root / "meta/episodes/chunk-000").mkdir(parents=True)
        (root / "data/chunk-000").mkdir(parents=True)
        features = {f"object_position.{name}": {"dtype": "float32", "shape": [3]}
                    for name in ("blue_cup", "pink_cup")}
        info = dict(codebase_version="v3.0", total_episodes=count, total_frames=count,
                    fps=60, robot_type="franka_panda", features=features)
        (root / "meta/info.json").write_text(json.dumps(info))
        (root / "meta/stats.json").write_text("{}")
        pq.write_table(pa.table({"task_index": [0], "task": ["stack"]}), root / "meta/tasks.parquet")
        pq.write_table(pa.table({"episode_index": list(range(count)), "length": [1] * count}),
                       root / "meta/episodes/chunk-000/file-000.parquet")
        pq.write_table(pa.table({"episode_index": list(range(count)), "frame_index": [0] * count,
                                "object_position.blue_cup": [[x, 6.5467, 0.9666]] * count,
                                "object_position.pink_cup": [[9.10, 6.48, 0.9640]] * count}),
                       root / "data/chunk-000/file-000.parquet")

    def run_preflight(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return module.preflight(self.root, CONFIGS)

    def test_valid_sources_pass_without_writing_a_destination(self):
        roots, output, infos = self.run_preflight()
        self.assertEqual(len(roots), 3)
        self.assertEqual(sum(i["total_episodes"] for i in infos), 7)
        self.assertFalse(output.exists())

    def test_missing_finalized_file_is_rejected(self):
        (self.root / module.SOURCE_IDS[1] / "meta/stats.json").unlink()
        with self.assertRaisesRegex(ValueError, "finish collection"):
            self.run_preflight()

    def test_too_few_gap_episodes_are_rejected(self):
        root = self.root / module.SOURCE_IDS[1]
        shutil.rmtree(root)
        self.write_dataset(root, 4, 8.8333)
        with self.assertRaisesRegex(ValueError, "need 5"):
            self.run_preflight()

    def test_wrong_cell_is_rejected(self):
        root = self.root / module.SOURCE_IDS[1]
        shutil.rmtree(root)
        self.write_dataset(root, 5, 8.90)
        with self.assertRaisesRegex(ValueError, "outside its collection range"):
            self.run_preflight()

    def test_incompatible_features_are_rejected(self):
        path = self.root / module.SOURCE_IDS[1] / "meta/info.json"
        info = json.loads(path.read_text())
        info["features"]["action"] = {"dtype": "float32", "shape": [8]}
        path.write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "features is incompatible"):
            self.run_preflight()

    def test_existing_destination_is_preserved(self):
        output = self.root / module.OUTPUT_ID
        output.mkdir()
        (output / "keep.txt").write_text("existing")
        with self.assertRaisesRegex(ValueError, "Destination already exists"):
            self.run_preflight()
        self.assertEqual((output / "keep.txt").read_text(), "existing")

    def test_failed_merge_does_not_leave_cup_v4_or_modify_sources(self):
        def broken_merge(**kwargs):
            kwargs["aggr_root"].mkdir()
            (kwargs["aggr_root"] / "partial").write_text("incomplete")
            raise RuntimeError("simulated merge failure")

        with self.assertRaisesRegex(RuntimeError, "simulated"), contextlib.redirect_stdout(io.StringIO()):
            module.merge(self.root, CONFIGS, aggregate=broken_merge)
        self.assertFalse((self.root / module.OUTPUT_ID).exists())
        self.assertFalse(list((self.root / "HappyEvan").glob(".cup-v4-merge-*")))
        self.run_preflight()


class RealAggregationTest(unittest.TestCase):
    def test_episode_tasks_positions_and_video_offsets_survive_real_merge(self):
        import av
        av.logging.set_level(av.logging.ERROR)
        import numpy as np
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from data_verification.dataset import read_episode_tasks

        features = {
            "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
            "action": {"dtype": "float32", "shape": (2,), "names": None},
            "object_position.blue_cup": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
            "object_position.pink_cup": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
            "observation.images.front": {"dtype": "video", "shape": (64, 64, 3), "names": ["height", "width", "channels"]},
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for source_index, (repo, count, x) in enumerate(zip(module.SOURCE_IDS, (1, 5, 1), (8.90, 8.8333, 8.90))):
                dataset = LeRobotDataset.create(repo, root=root / repo, fps=60, robot_type="franka_panda",
                                               features=copy.deepcopy(features), video_backend="pyav", vcodec="h264")
                for _ in range(count):
                    for frame in range(2):
                        dataset.add_frame({
                            "observation.state": np.array([source_index, frame], dtype=np.float32),
                            "action": np.array([source_index, frame], dtype=np.float32),
                            "object_position.blue_cup": np.array([x, 6.5467, 0.9666], dtype=np.float32),
                            "object_position.pink_cup": np.array([9.10, 6.48, 0.9640], dtype=np.float32),
                            "observation.images.front": np.full((64, 64, 3), 40 + source_index * 50, dtype=np.uint8),
                            "task": "base task" if source_index == 0 else "gap task",
                        })
                    dataset.save_episode(parallel_encoding=False)
                dataset.finalize()
            with contextlib.redirect_stdout(io.StringIO()):
                output = module.merge(root, CONFIGS)
            info, placements = module.inspect_dataset(output)
            self.assertEqual(info["total_episodes"], 7)
            self.assertEqual(info["total_frames"], 14)
            self.assertEqual(placements.episode_indices, list(range(7)))
            tasks = read_episode_tasks(output)
            self.assertEqual(tasks, {0: "base task", **{i: "gap task" for i in range(1, 7)}})
            manifest = json.loads((output / "merge_manifest.json").read_text())
            self.assertEqual([s["repo_id"] for s in manifest["sources"]], list(module.SOURCE_IDS))
            episodes = pq.read_table(output / "meta/episodes/chunk-000/file-000.parquet").to_pydict()
            self.assertGreater(episodes["videos/observation.images.front/from_timestamp"][1], 0)
            video = output / "videos/observation.images.front/chunk-000/file-000.mp4"
            with av.open(str(video)) as container:
                frames = list(container.decode(video=0))
            self.assertEqual(len(frames), 14)
            self.assertLess(float(frames[0].to_ndarray(format="rgb24").mean()),
                            float(frames[-1].to_ndarray(format="rgb24").mean()))
            self.assertEqual(module.inspect_dataset(root / module.SOURCE_IDS[0])[0]["total_episodes"], 1)


class WorkflowTests(unittest.TestCase):
    def test_failed_verify_still_runs_compare_and_returns_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "scripts").mkdir()
            shutil.copy(ROOT / "scripts/build_cup_v4.sh", root / "scripts/build_cup_v4.sh")
            fake = root / "fake-python"
            fake.write_text("#!/bin/bash\nprintf '%s\\n' \"$*\" >> \"$TRACE_FILE\"\n"
                            "if [[ \"${2:-}\" == verify ]]; then exit 1; fi\n")
            fake.chmod(0o755)
            trace = root / "trace"
            result = subprocess.run(["bash", str(root / "scripts/build_cup_v4.sh")],
                                    env=dict(os.environ, GENERAL_PYTHON=str(fake), TRACE_FILE=str(trace)),
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            calls = trace.read_text()
            self.assertIn("scripts/store.py compare", calls)
            self.assertIn("scripts/store.py explore", calls)


if __name__ == "__main__":
    unittest.main()
