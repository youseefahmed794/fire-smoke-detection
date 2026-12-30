"""EOF-accounting regression tests with an in-memory decoder substitute.

This tests the exact runtime function and launcher error mapping, not OpenCV,
inference, codec behavior, the isolation implementation or detection accuracy.
"""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
# The public launcher's -I startup normally establishes this path after isolation.
sys.path.insert(0, str(ROOT))
from src.local_video_demo import run_video

spec = importlib.util.spec_from_file_location("fire_eof_test_launcher", ROOT / "local_video_demo.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class BoundedEOFTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.directory = Path(self.directory.name)
        self.video = self.directory / "fixture.mp4"
        self.model = self.directory / "fixture.pt"
        self.screen = self.directory / "screen.pt"
        for path in (self.video, self.model, self.screen):
            path.write_bytes(b"dummy fixture only; not a real media/model file")
        self.frame = types.SimpleNamespace(size=1, shape=(1, 1, 3))
        self.cv2 = types.ModuleType("cv2")
        self.cv2.CAP_FFMPEG = 0
        self.cv2.CAP_PROP_FPS = 1
        self.cv2.CAP_PROP_FRAME_COUNT = 2
        self.capture = mock.Mock()
        self.capture.isOpened.return_value = True
        self.cv2.VideoCapture = mock.Mock(return_value=self.capture)
        self.detector = mock.Mock()
        self.detector.last_result = None
        self.detector.process_frame.side_effect = lambda frame: (frame, None)
        self.factory = mock.Mock(return_value=self.detector)
        self.enterContext(mock.patch.dict(sys.modules, {"cv2": self.cv2}))

    def set_source(self, frames, advertised):
        self.capture.read.side_effect = [(True, self.frame)] * frames + [(False, None)]
        self.capture.get.side_effect = lambda field: {
            self.cv2.CAP_PROP_FPS: 30.0,
            self.cv2.CAP_PROP_FRAME_COUNT: advertised,
        }.get(field, 0.0)

    def run_fixture(self, max_frames, **kwargs):
        return run_video(self.video, self.model, self.screen, max_frames,
                         capture_factory=lambda path: self.capture,
                         detector_factory=self.factory, **kwargs)

    def test_bounded_mismatched_eof_is_partial_and_releases_capture(self):
        self.set_source(2, 5)
        report_path = self.directory / "report.json"
        with self.assertRaisesRegex(RuntimeError, "output is partial"):
            self.run_fixture(10, report_path=report_path)
        report = json.loads(report_path.read_text())
        self.assertFalse(report["completed"])
        self.assertFalse(report["source_complete"])
        self.assertEqual(report["frames_processed"], 2)
        self.assertEqual(report["source_frame_count"], 5)
        self.assertEqual(report["stop_reason"], "error")
        self.capture.release.assert_called_once()

    def test_full_mismatched_eof_still_fails(self):
        self.set_source(2, 5)
        with self.assertRaisesRegex(RuntimeError, "output is partial"):
            self.run_fixture(None)
        self.capture.release.assert_called_once()

    def test_bounded_matching_short_eof_remains_complete(self):
        self.set_source(2, 2)
        result = self.run_fixture(10)
        self.assertTrue(result["completed"])
        self.assertTrue(result["source_complete"])
        self.assertEqual(result["stop_reason"], "end_of_video")
        self.capture.release.assert_called_once()

    def test_unknown_frame_count_retains_previous_behavior(self):
        self.set_source(2, 0)
        result = self.run_fixture(10)
        self.assertTrue(result["completed"])
        self.assertEqual(result["source_frame_count"], 0)
        self.assertEqual(result["stop_reason"], "end_of_video")
        self.capture.release.assert_called_once()

    def test_explicit_frame_limit_does_not_require_an_eof_read(self):
        self.set_source(5, 5)
        result = self.run_fixture(2)
        self.assertTrue(result["completed"])
        self.assertFalse(result["source_complete"])
        self.assertEqual(result["stop_reason"], "frame_limit")
        self.assertEqual(self.capture.read.call_count, 2)
        self.capture.release.assert_called_once()

    def test_over_advertised_count_mismatch_is_partial(self):
        self.set_source(3, 2)
        with self.assertRaisesRegex(RuntimeError, "output is partial"):
            self.run_fixture(10)
        self.capture.release.assert_called_once()

    def test_launcher_worker_maps_bounded_eof_error_to_exit_1(self):
        self.set_source(2, 5)
        service = types.ModuleType("src.services.fire_detection_service")
        service.Detector = self.factory
        flags = [
            "--isolated-worker", "--scratch", str(self.directory),
            "--video", str(self.video), "--model", str(self.model),
            "--screen-model", str(self.screen), "--max-frames", "10",
        ]
        # Stub expensive and environment-specific setup only in this unit test;
        # the actual public launcher worker/error mapping and run_video execute.
        # This is not a test of the kernel isolation/filter or real inference.
        out = io.StringIO()
        with mock.patch.dict(sys.modules, {"src.services.fire_detection_service": service}), \
             mock.patch.object(launcher, "install_isolation", return_value={}), \
             mock.patch.object(launcher, "configure_libraries"), \
             mock.patch.object(launcher.signal, "signal"), \
             mock.patch.object(sys, "path", list(sys.path)), \
             contextlib.redirect_stdout(out):
            code = launcher.main(flags)
        self.assertEqual(code, 1)
        error = json.loads(out.getvalue().splitlines()[-1])
        self.assertEqual(error["error_type"], "RuntimeError")
        self.assertIn("output is partial", error["error"])
        self.capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
