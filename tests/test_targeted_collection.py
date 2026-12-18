"""Exercise quota accounting and filtering without starting Isaac Sim."""

import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("collection_config", ROOT / "scripts/datagen/collection_config.py")
config_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config_module)


class Mask(list):
    def bool(self):
        return self

    def tolist(self):
        return list(self)

    def __iand__(self, other):
        self[:] = [a and b for a, b in zip(self, other)]
        return self


def done_function():
    tree = ast.parse((ROOT / "scripts/datagen/generate.py").read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_on_episode_done")

    def terminate(env, success):
        env.pending = any(success) if isinstance(success, Mask) else success

    namespace = {"auto_terminate": terminate, "first_frame_in_ranges": config_module.first_frame_in_ranges,
                 "cup_motion_summary": config_module.cup_motion_summary}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "generate.py", "exec"), namespace)
    return namespace["_on_episode_done"]


class TargetedCollectionTests(unittest.TestCase):
    def setUp(self):
        self.config = config_module.load_collection_config(ROOT / "my_specs/collection/cup_v3_cell_0_2.json")
        self.buffer = {
            "size": 10,
            "object_position.blue_cup": [[8.8333, 6.5467, 0.9666]],
            "object_position.pink_cup": [[9.10, 6.48, 0.9640]],
        }

    def test_both_collection_boxes_stay_inside_their_spec_cells(self):
        for i, target in [(0, 5), (1, 1)]:
            config = config_module.load_collection_config(ROOT / f"my_specs/collection/cup_v3_cell_{i}_2.json")
            blue = config["object_position"]["blue_cup"]
            self.assertEqual(config["target_successes"], target)
            self.assertGreater(blue["x"][0], 8.8 + i * 0.2 / 3)
            self.assertLess(blue["x"][1], 8.8 + (i + 1) * 0.2 / 3)
            self.assertGreater(blue["y"][0], 6.38 + 2 * 0.2 / 3)
            self.assertLess(blue["y"][1], 6.58)

    def test_absolute_ranges_become_offsets_and_preserve_separation(self):
        def reset_objects_apart():
            pass

        original = {"pose_ranges": {name: {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (0, 0)}
                                    for name in ["blue_cup", "pink_cup"]}, "min_distance": 0.11}
        event = NS(func=reset_objects_apart, params=original)
        env_cfg = NS(events=NS(reset=event), scene=NS(
            blue_cup=NS(init_state=NS(pos=(8.9, 6.48, 1))),
            pink_cup=NS(init_state=NS(pos=(9.1, 6.48, 1)))))
        config_module.apply_collection_config(env_cfg, self.config)
        self.assertAlmostEqual(event.params["pose_ranges"]["blue_cup"]["x"][0], -0.095)
        self.assertAlmostEqual(event.params["pose_ranges"]["blue_cup"]["y"][1], 0.095)
        self.assertEqual(event.params["min_distance"], 0.11)
        self.assertEqual(original["pose_ranges"]["blue_cup"]["x"], (-0.1, 0.1))

    def test_invalid_bounds_and_targets_are_rejected(self):
        for field, value in [("target_successes", 0), ("target_successes", True),
                             ("object_position", {"blue_cup": {"x": [8.9, 8.8], "y": [6.4, 6.5]}})]:
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as folder:
                config = dict(self.config, **{field: value})
                path = Path(folder) / "bad.json"
                path.write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    config_module.load_collection_config(path)

    def test_out_of_range_first_frame_is_rejected_even_if_later_frames_are_inside(self):
        self.buffer["object_position.blue_cup"] = [[8.79, 6.5467, 1], [8.8333, 6.5467, 1]]
        self.assertFalse(config_module.first_frame_in_ranges(self.buffer, self.config["object_position"]))

    def test_empty_episode_is_rejected(self):
        self.assertFalse(config_module.first_frame_in_ranges(None, self.config["object_position"]))
        self.assertFalse(config_module.first_frame_in_ranges({"size": 0}, self.config["object_position"]))

    def test_motion_summary_reports_peak_lift_and_signed_final_offsets(self):
        buffer = {
            "size": 3,
            "object_position.blue_cup": [[8.8, 6.5, 0.96], [9.0, 6.5, 1.13], [9.11, 6.47, 1.05]],
            "object_position.pink_cup": [[9.1, 6.48, 0.96]] * 3,
        }
        self.assertEqual(config_module.cup_motion_summary(buffer),
                         "max_lift_cm=17.00 final_delta_cm=(+1.00,-1.00,+9.00)")

    def test_motion_summary_handles_no_lift_and_missing_data(self):
        self.assertIn("max_lift_cm=0.00", config_module.cup_motion_summary(self.buffer))
        for buffer in [None, {"size": 0}, {"size": 10}]:
            self.assertIsNone(config_module.cup_motion_summary(buffer))

    def round(self, saved=0, sm_success=True, task_success=True, exports=True, attempt=1, cap=20):
        env = NS(num_envs=1, pending=False, saved=saved)
        env.recorder_manager = NS(
            _buffers=NS(_buffers={0: self.buffer}),
            _dataset_file_handler=NS(get_num_episodes=lambda: env.saved),
            exported_successful_episode_count=0,
        )

        def reset():
            if env.pending and exports:
                env.saved += 1

        env.reset = reset
        sm = NS(success_mask=lambda env: Mask([sm_success]), reset=lambda: None)
        term = NS(func=lambda env: Mask([task_success]), params={})
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = done_function()(env, sm, NS(record=True), list(range(cap)), attempt,
                                     saved, saved, True, collection=self.config, success_term=term)
        self.round_output = output.getvalue()
        return result, env.saved

    def test_failed_attempt_does_not_meet_success_quota(self):
        result, saved = self.round(sm_success=False)
        self.assertEqual(saved, 0)
        self.assertFalse(result[3])
        self.assertEqual(result[0], 2)
        self.assertIn("state_machine=FAIL task_geometry=PASS initial_position=PASS", self.round_output)
        self.assertIn("Episode failed! rejected_by=state_machine", self.round_output)

    def test_task_success_must_pass_even_when_state_machine_claims_success(self):
        result, saved = self.round(task_success=False)
        self.assertEqual(saved, 0)
        self.assertEqual(result[-1], [False])
        self.assertIn("state_machine=PASS task_geometry=FAIL initial_position=PASS", self.round_output)
        self.assertIn("Episode failed! rejected_by=task_geometry", self.round_output)

    def test_success_outside_position_box_is_not_saved(self):
        self.buffer["object_position.blue_cup"][0][0] = 8.90
        result, saved = self.round()
        self.assertEqual(saved, 0)
        self.assertEqual(result[-1], [False])
        self.assertIn("state_machine=PASS task_geometry=PASS initial_position=FAIL", self.round_output)
        self.assertIn("Episode failed! rejected_by=initial_position", self.round_output)

    def test_resume_reaches_target_only_after_final_episode_is_exported(self):
        result, saved = self.round(saved=4)
        self.assertEqual(saved, 5)
        self.assertEqual(result[1], 5)
        self.assertTrue(result[3])

    def test_reported_success_without_export_does_not_consume_quota(self):
        result, saved = self.round(saved=4, exports=False)
        self.assertEqual(saved, 4)
        self.assertEqual(result[1], 4)
        self.assertFalse(result[3])

    def test_attempt_cap_still_stops_unsuccessful_collection(self):
        result, saved = self.round(sm_success=False, attempt=20, cap=20)
        self.assertTrue(result[3])
        self.assertLess(saved, self.config["target_successes"])


class LocalDatasetResumeTests(unittest.TestCase):
    def make_dataset(self, folder, episodes=0, frames=0):
        root = Path(folder) / "cup-gap"
        (root / "meta").mkdir(parents=True)
        (root / "meta/info.json").write_text(json.dumps({
            "total_episodes": episodes, "total_frames": frames,
        }))
        return root

    def test_new_dataset_is_created(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "new"
            self.assertFalse(config_module.prepare_local_dataset(root))
            self.assertFalse(root.exists())

    def test_empty_dataset_is_backed_up_with_unsaved_images(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.make_dataset(folder)
            (root / "images").mkdir()
            (root / "images/frame.png").write_bytes(b"unsaved")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertFalse(config_module.prepare_local_dataset(root))
            self.assertFalse(root.exists())
            backups = list(Path(folder).glob("cup-gap.empty-backup-*"))
            self.assertEqual(len(backups), 1)
            self.assertEqual((backups[0] / "images/frame.png").read_bytes(), b"unsaved")
            self.assertTrue((backups[0] / "meta/info.json").is_file())

    def test_dry_run_leaves_empty_dataset_untouched(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.make_dataset(folder)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertFalse(config_module.prepare_local_dataset(root, dry_run=True))
            self.assertTrue(root.exists())
            self.assertEqual(list(Path(folder).glob("*.empty-backup-*")), [])

    def test_successful_dataset_is_resumed_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.make_dataset(folder, episodes=1, frames=595)
            original = (root / "meta/info.json").read_bytes()
            self.assertTrue(config_module.prepare_local_dataset(root))
            self.assertEqual((root / "meta/info.json").read_bytes(), original)

    def test_unaccounted_recorded_data_is_preserved(self):
        for subfolder in ("data", "videos", "meta/episodes"):
            with self.subTest(subfolder=subfolder), tempfile.TemporaryDirectory() as folder:
                root = self.make_dataset(folder)
                payload = root / subfolder / "file-000.parquet"
                payload.parent.mkdir(parents=True)
                payload.write_bytes(b"recorded")
                with self.assertRaises(ValueError):
                    config_module.prepare_local_dataset(root)
                self.assertEqual(payload.read_bytes(), b"recorded")

    def test_nonzero_frames_with_zero_episodes_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.make_dataset(folder, frames=595)
            with self.assertRaises(ValueError):
                config_module.prepare_local_dataset(root)
            self.assertTrue(root.exists())

    def test_missing_metadata_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "partial"
            root.mkdir()
            with self.assertRaises(FileNotFoundError):
                config_module.prepare_local_dataset(root)
            self.assertTrue(root.exists())

    def test_unfinished_parquet_is_rejected_before_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.make_dataset(folder, episodes=1, frames=595)
            shard = root / "data/chunk-000/file-000.parquet"
            shard.parent.mkdir(parents=True)
            shard.write_bytes(b"PAR1unfinished data without a footer")
            with self.assertRaisesRegex(ValueError, "Unfinished or damaged Parquet"):
                config_module.prepare_local_dataset(root)
            self.assertTrue(shard.exists())


if __name__ == "__main__":
    unittest.main()
