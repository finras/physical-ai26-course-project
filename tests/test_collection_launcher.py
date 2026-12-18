"""Exercise the real launcher, with a lightweight recorder process."""

import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]


class CollectionLauncherTests(unittest.TestCase):
    def fixture(self, folder, mode):
        root = Path(folder)
        scripts = root / "scripts/datagen"
        scripts.mkdir(parents=True)
        for name in ["collect_cup_v3_gaps.sh", "collection_config.py"]:
            shutil.copy2(ROOT / "scripts/datagen" / name, scripts / name)
        stub = root / "recorder"
        stub.write_text(f"#!{sys.executable}\n" + '''
import os, signal, sys, time
from pathlib import Path
if sys.argv[1] == "-":
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
marker = Path(os.environ["CALLS"])
with marker.open("a") as handle:
    handle.write(sys.argv[sys.argv.index("--lerobot_dataset_repo_id") + 1] + "\\n")
if os.environ["MODE"] == "interrupt":
    # Match generate.py: clean up after SIGINT and return success.
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    Path(os.environ["READY"]).touch()
    while True:
        time.sleep(0.05)
sys.exit(5 if os.environ["MODE"] == "fail" else 0)
''')
        stub.chmod(0o755)
        env = dict(os.environ, SIM_PYTHON=str(stub), MODE=mode,
                   CALLS=str(root / "calls"), READY=str(root / "ready"))
        return scripts / "collect_cup_v3_gaps.sh", env

    def test_ctrl_c_does_not_start_second_cell_after_clean_child_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            script, env = self.fixture(folder, "interrupt")
            proc = subprocess.Popen(["bash", str(script), "--gui"], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, start_new_session=True)
            try:
                deadline = time.monotonic() + 10
                while not Path(env["READY"]).exists():
                    if time.monotonic() > deadline or proc.poll() is not None:
                        self.fail("Recorder did not start")
                    time.sleep(0.01)
                os.killpg(proc.pid, signal.SIGINT)
                _, stderr = proc.communicate(timeout=10)
                self.assertEqual(proc.returncode, 130)
                self.assertIn("stopping all remaining cells", stderr)
                self.assertEqual(Path(env["CALLS"]).read_text().splitlines(), ["HappyEvan/cup-v3-gap-0_2"])
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.communicate()

    def test_normal_completion_still_runs_both_cells(self):
        with tempfile.TemporaryDirectory() as folder:
            script, env = self.fixture(folder, "complete")
            subprocess.run(["bash", str(script)], env=env, capture_output=True, check=True, timeout=10)
            self.assertEqual(Path(env["CALLS"]).read_text().splitlines(),
                             ["HappyEvan/cup-v3-gap-0_2", "HappyEvan/cup-v3-gap-1_2"])

    def test_recorder_failure_stops_before_second_cell(self):
        with tempfile.TemporaryDirectory() as folder:
            script, env = self.fixture(folder, "fail")
            result = subprocess.run(["bash", str(script)], env=env, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 5)
            self.assertEqual(Path(env["CALLS"]).read_text().splitlines(), ["HappyEvan/cup-v3-gap-0_2"])


if __name__ == "__main__":
    unittest.main()
