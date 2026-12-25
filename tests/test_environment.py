import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from scripts.check_environment import Check, PROFILES, disk_check, main, python_check, ready, run_command


class EnvironmentTests(unittest.TestCase):
    def test_required_failure_blocks_profile(self):
        self.assertFalse(ready([Check("git", True, "available"), Check("storage", False, "insufficient")]))

    def test_optional_failure_does_not_block_cached_work(self):
        self.assertTrue(ready([Check("git", True, "available"), Check("network", False, "offline", False)]))

    def test_disk_threshold_uses_binary_gib(self):
        self.assertTrue(disk_check(3 * 1024**3, 3).passed)
        self.assertFalse(disk_check(3 * 1024**3 - 1, 3).passed)

    def test_python_version_minimum(self):
        self.assertFalse(python_check((3, 9, 18)).passed)
        self.assertTrue(python_check((3, 12, 9)).passed)

    def test_missing_executable_is_reported(self):
        passed, detail = run_command(["ai_slop_detector_test_nonexistent_executable"])
        self.assertFalse(passed)
        self.assertIn("not found", detail)

    def test_command_timeout_is_bounded(self):
        passed, detail = run_command([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.1)
        self.assertFalse(passed)
        self.assertIn("timed out", detail)

    def test_training_profile_requires_gpu_and_ml_packages(self):
        profile = PROFILES["train"]
        self.assertTrue(profile.check_gpu)
        self.assertIn("torch", profile.packages)
        self.assertIn("peft", profile.packages)
        self.assertIn("safetensors", profile.packages)
        self.assertEqual(profile.min_free_gib, 5)
        self.assertNotIn("datasets", profile.packages)

    def test_json_output_and_failure_exit_code(self):
        with patch("scripts.check_environment.inspect_environment", return_value=[Check("disk", False, "low")]):
            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = main(["--profile", "data", "--json"])
        result = json.loads(output.getvalue())
        self.assertEqual(exit_code, 1)
        self.assertFalse(result["ready"])
        self.assertEqual(result["profile"], "data")


if __name__ == "__main__":
    unittest.main()
