"""Interpreter selection must work with both host venvs and container Python."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class CupV4LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "scripts").mkdir()
        shutil.copy2(ROOT / "scripts/build_cup_v4.sh", self.root / "scripts/build_cup_v4.sh")
        shutil.copy2(ROOT / "scripts/setup_cup_v4_tools.sh", self.root / "scripts/setup_cup_v4_tools.sh")
        shutil.copy2(ROOT / "requirements-cup-v4-tools.txt", self.root / "requirements-cup-v4-tools.txt")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.python = self.make_python(self.bin / "python")
        self.make_python(self.bin / "python3")
        self.env = dict(os.environ, PATH=f"{self.bin}:/usr/bin:/bin", CALLS=str(self.root / "calls"))
        self.env.pop("GENERAL_PYTHON", None)

    def make_python(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('''#!/bin/bash
printf '%s: %s\n' "$0" "$*" >> "$CALLS"
if [[ "${1:-}" == - ]]; then
    if [[ "${REJECT_PYTHON:-}" == 1 && "${0##*/}" == python ]]; then
        echo 'Missing packages: pyshacl' >&2
        exit 1
    fi
    [[ "$PYTHONPATH" == "${EXPECTED_SOURCE:-}"* ]] || exit 3
    if [[ "${REQUIRE_TOOL_TARGET:-}" == 1 ]]; then
        [[ "$PYTHONPATH" == *"$EXPECTED_TOOL_TARGET"* ]] || exit 5
    fi
fi
exit 0
''')
        path.chmod(0o755)
        return path

    def run_script(self, *args):
        env = dict(self.env, EXPECTED_SOURCE=str(self.root / "packages/data_verification/src"))
        return subprocess.run(["/bin/bash", str(self.root / "scripts/build_cup_v4.sh"), *args],
                              env=env, capture_output=True, text=True, timeout=10)

    def test_container_without_dot_venv_uses_path_python(self):
        result = self.run_script("--check-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Python: {self.python}", result.stdout)
        self.assertIn("scripts/merge_cup_v4.py --check-only", (self.root / "calls").read_text())

    def test_broken_host_symlink_uses_container_python(self):
        (self.root / ".venv/bin").mkdir(parents=True)
        (self.root / ".venv/bin/python").symlink_to(self.root / "missing-host-python")
        result = self.run_script("--check-env")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Python: {self.python}", result.stdout)

    def test_valid_host_venv_is_preferred(self):
        host_python = self.make_python(self.root / ".venv/bin/python")
        result = self.run_script("--check-env")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Python: {host_python}", result.stdout)

    def test_dependency_failure_falls_back_to_next_available_python(self):
        self.env["REJECT_PYTHON"] = "1"
        result = self.run_script("--check-env")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Python: {self.bin / 'python3'}", result.stdout)

    def test_explicit_interpreter_is_used(self):
        custom = self.make_python(self.root / "custom-python")
        self.env["GENERAL_PYTHON"] = str(custom)
        result = self.run_script("--check-env")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Python: {custom}", result.stdout)

    def test_invalid_override_fails_without_starting_merge(self):
        self.env["GENERAL_PYTHON"] = str(self.root / "missing-python")
        result = self.run_script()
        self.assertEqual(result.returncode, 2)
        self.assertIn("executable not found", result.stderr)
        self.assertFalse((self.root / "calls").exists())

    def test_environment_check_does_not_start_merge_or_store(self):
        result = self.run_script("--check-env")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.root / "calls").read_text()
        self.assertNotIn("merge_cup_v4.py", calls)
        self.assertNotIn("store.py", calls)

    def test_local_rdf_tools_are_added_to_probe_pythonpath(self):
        self.env.update(REQUIRE_TOOL_TARGET="1",
                        EXPECTED_TOOL_TARGET=str(self.root / "outputs/cup-v4-tools/site-packages"))
        result = self.run_script("--check-env")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_setup_installs_only_into_target_then_checks_environment(self):
        result = subprocess.run(["/bin/bash", str(self.root / "scripts/setup_cup_v4_tools.sh")],
                                env=self.env, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.root / "calls").read_text().splitlines()
        pip_calls = [call for call in calls if "-m pip install" in call]
        self.assertEqual(len(pip_calls), 1)
        self.assertIn(f"--target {self.root / 'outputs/cup-v4-tools/site-packages'}", pip_calls[0])
        self.assertIn(f"-r {self.root / 'requirements-cup-v4-tools.txt'}", pip_calls[0])
        self.assertIn("--check-env", calls[-1])
        self.assertFalse((self.root / "datasets").exists())

    def test_setup_dry_run_never_invokes_pip(self):
        result = subprocess.run(["/bin/bash", str(self.root / "scripts/setup_cup_v4_tools.sh"), "--dry-run"],
                                env=self.env, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--target", result.stdout)
        self.assertFalse((self.root / "calls").exists())


if __name__ == "__main__":
    unittest.main()
