"""Standard-library CLI preflight tests; no model, video or network required.

Run separately from the isolated runtime suite (which needs OpenCV and YOLO).
"""

import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "local_video_demo.py"
spec = importlib.util.spec_from_file_location("fire_demo_cli_preflight", SCRIPT)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class VerificationCLITests(unittest.TestCase):
    VERIFY = ["--verify-output", "existing-output.mp4", "--expected-frames", "2"]

    def test_invalid_modes_exit_before_isolation_or_output(self):
        cases = [
            (self.VERIFY + ["--save-video"], "cannot be combined"),
            (self.VERIFY + ["--full-video"], "cannot be combined"),
            (self.VERIFY + ["--max-frames", "30"], "cannot be combined"),
            (["--expected-frames", "2"], "requires --verify-output"),
            (["--verify-output", "" ,"--expected-frames", "2"], "non-empty path"),
            (["--verify-output", "existing-output.mp4", "--expected-frames", "0"],
             "positive --expected-frames"),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags):
                # Exercise the actual public entry point in a fresh subprocess.
                result = subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), *flags],
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 2)
                self.assertIn(expected, result.stderr)
                self.assertNotIn("ISOLATION", result.stdout)
                # Also verify the conflicting flags cannot create output or start a worker.
                with mock.patch.object(launcher, "prepare_output") as output, \
                     mock.patch.object(launcher.subprocess, "Popen") as worker, \
                     mock.patch("sys.stderr"):
                    with self.assertRaises(SystemExit) as error:
                        launcher.main(flags)
                    self.assertEqual(error.exception.code, 2)
                    output.assert_not_called()
                    worker.assert_not_called()

    def test_verification_parent_does_not_add_ignored_frame_limit(self):
        with mock.patch.object(launcher, "prepare_output") as output, \
             mock.patch.object(launcher.subprocess, "Popen") as worker:
            worker.return_value.wait.return_value = 0
            self.assertEqual(launcher.main(self.VERIFY), 0)
            output.assert_not_called()
            command = worker.call_args.args[0]
            self.assertIn("--verify-output", command)
            self.assertIn("--expected-frames", command)
            self.assertNotIn("--max-frames", command)
            self.assertNotIn("--full-video", command)
            # The worker must still accept the normal hidden bootstrap flags.
            worker_args = launcher.arguments(command[4:])
            self.assertEqual(worker_args.expected_frames, 2)

    def test_inference_defaults_and_test_mode_are_preserved(self):
        default = launcher.arguments([])
        self.assertEqual(default.max_frames, 10)
        self.assertFalse(default.full_video)
        full = launcher.arguments(["--full-video", "--save-video"])
        self.assertTrue(full.full_video)
        self.assertTrue(full.save_video)
        self.assertIsNone(full.max_frames)
        self.assertTrue(launcher.arguments(["--run-tests"]).run_tests)


if __name__ == "__main__":
    unittest.main()
