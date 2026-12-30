"""Exercise output accounting without video codecs, weights or network access."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src import demo_diagnostics as demo


class TestCompletion(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.report, self.output = root/'trace.json', root/'result.mp4'
        self.video, self.model = root/'video.mp4', root/'weights.pt'
        self.video.touch()
        self.model.touch()
        frame = SimpleNamespace(shape=(10, 20, 3))
        self.capture = Mock()
        self.capture.isOpened.return_value = True
        self.capture.get.return_value = 30.0
        self.capture.read.return_value = (True, frame)
        self.writer = Mock()
        self.writer.isOpened.return_value = True
        self.detector = Mock(min_confidence=0.4, smoke_confidence=0.4, iou_threshold=0.6,
                             flicker_threshold=0.2, flicker_buffer=SimpleNamespace(maxlen=5),
                             target_height=10)

        def process(image):
            self.detector.last_decision = dict(
                selected_status=None, selected_candidate=None, candidates=[],
                fake_suppressed_eligible_candidate=False)
            return image, None

        self.detector.process_frame.side_effect = process
        self.verify = Mock(return_value={"decoded_frames": 2})

    def run_clip(self, start=0.03, end=0.1, **options):
        with patch.dict(sys.modules, {"cv2": SimpleNamespace(CAP_PROP_FPS=5)}), \
             patch.object(demo, "diagnostic_frame", side_effect=lambda frame, record: frame), \
             patch.object(demo, "verify_video", self.verify):
            return demo.diagnose_video(
                self.video, self.model, self.model, start, end, self.output, self.report,
                capture_factory=lambda path: self.capture,
                writer_factory=lambda *args: self.writer,
                detector_factory=lambda *args, **kwargs: self.detector, **options)

    def read_report(self):
        return json.loads(self.report.read_text())

    def test_success_only_after_verification(self):
        def verify(path, count):
            self.writer.release.assert_called_once()
            self.capture.release.assert_called_once()
            self.assertFalse(self.read_report()["completed"])
            return {"decoded_frames": count}
        self.verify.side_effect = verify
        data = self.run_clip()
        self.assertTrue(data["completed"])
        self.assertEqual(data["output_verification"]["decoded_frames"], 2)
        self.assertEqual([r["frame_index"] for r in self.read_report()["frames"]], [1, 2])
        self.assertEqual(data["frames_processed_including_warmup"], 3)
        self.assertEqual(data["frames_written"], 2)

    def test_interval_between_two_frame_times(self):
        with self.assertRaisesRegex(RuntimeError, "No diagnostic"):
            self.run_clip(start=0.002, end=0.005)
        data = self.read_report()
        self.assertFalse(data["completed"])
        self.assertEqual(data["frames_written"], 0)
        self.assertIn("No diagnostic", data["error"])
        self.verify.assert_not_called()
        self.capture.release.assert_called_once()

    def test_bad_saved_video(self):
        self.verify.side_effect = RuntimeError("truncated")
        with self.assertRaisesRegex(RuntimeError, "truncated"):
            self.run_clip()
        self.assertFalse(self.read_report()["completed"])
        self.assertIn("truncated", self.read_report()["error"])

    def test_writer_failure(self):
        self.writer.write.side_effect = OSError("disk full")
        with self.assertRaisesRegex(OSError, "disk full"):
            self.run_clip()
        self.assertEqual(self.read_report()["frames_written"], 0)
        self.assertFalse(self.read_report()["completed"])
        self.verify.assert_not_called()

    def test_writer_close_failure(self):
        self.writer.release.side_effect = OSError("flush failed")
        with self.assertRaisesRegex(OSError, "flush failed"):
            self.run_clip()
        self.assertFalse(self.read_report()["completed"])
        self.assertIn("flush failed", self.read_report()["error"])
        self.capture.release.assert_called_once()
        self.verify.assert_not_called()

    def test_capture_close_failure(self):
        self.capture.release.side_effect = OSError("capture close")
        with self.assertRaisesRegex(OSError, "capture close"):
            self.run_clip()
        self.assertFalse(self.read_report()["completed"])
        self.assertIn("capture close", self.read_report()["error"])
        self.verify.assert_not_called()

    def test_incomplete_input(self):
        self.capture.read.return_value = (False, None)
        with self.assertRaisesRegex(RuntimeError, "Source ended"):
            self.run_clip()
        self.assertFalse(self.read_report()["completed"])
        self.verify.assert_not_called()

    def test_stop_preserves_incomplete_status(self):
        with self.assertRaises(TimeoutError):
            self.run_clip(should_stop=lambda: True)
        self.assertFalse(self.read_report()["completed"])
        self.capture.release.assert_called_once()
        self.verify.assert_not_called()

    def test_existing_output_is_protected(self):
        self.output.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.run_clip()
        self.assertEqual(self.output.read_bytes(), b"keep")
        self.assertFalse(self.report.exists())


if __name__ == "__main__":
    unittest.main()
