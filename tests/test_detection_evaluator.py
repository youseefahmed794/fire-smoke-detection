"""Dependency-free checks for the offline evaluator and its actual CLI."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "evaluation" / "evaluate.py"
FIXTURE = ROOT / "evaluation" / "synthetic_fixture.json"
spec = importlib.util.spec_from_file_location("fire_smoke_offline_evaluator", SCRIPT)
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


def load_fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def empty_fixture(frames=None, floor=0.0):
    return {
        "schema_version": 1,
        "fixture_kind": "synthetic",
        "coordinate_space": "resized_frame_xyxy",
        "prediction_scope": "post_nms_model_candidates",
        "source_confidence_floor": floor,
        "frames": ([{"frame_index": 0, "ground_truth": [], "predictions": []}]
                   if frames is None else frames),
    }


def cli(*args):
    return subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), *map(str, args)],
                          text=True, capture_output=True, timeout=10)


class EvaluatorTests(unittest.TestCase):
    def test_synthetic_fixture_counts(self):
        report = evaluator.evaluate(load_fixture())
        self.assertIn("NOT measured", report["scope"])
        self.assertEqual(report["frames_evaluated"], 5)
        self.assertEqual(report["frames_without_ground_truth"], 2)
        self.assertEqual(report["frames_without_ground_truth_or_predictions"], 1)
        expected = {
            "fire": (2, 2, 0, 1, 0.5, 1.0, 0.666667),
            "smoke": (1, 2, 1, 0, 0.333333, 0.5, 0.4),
        }
        keys = ("tp", "fp", "fn", "filtered_predictions", "precision", "recall", "f1")
        for label in expected:
            self.assertEqual(tuple(report["per_class"][label][key] for key in keys),
                             expected[label])
        self.assertEqual(tuple(report["micro"][key] for key in keys),
                         (3, 4, 1, 1, 0.428571, 0.75, 0.545455))
        self.assertEqual(report["macro"], {"precision": 0.416667, "recall": 0.75, "f1": 0.533333})

    def test_partial_annotation_scope_excludes_unknown_fire_labels(self):
        box = [0, 0, 10, 10]
        payload = empty_fixture([
            {"frame_index": 0, "ground_truth": [{"class": "smoke", "box": box}],
             "predictions": [{"class": "smoke", "box": box, "confidence": .9},
                             {"class": "fire", "box": box, "confidence": .8}]},
            {"frame_index": 1, "ground_truth": [],
             "predictions": [{"class": "fire", "box": box, "confidence": .1}]},
        ])
        payload["annotated_classes"] = ["smoke"]
        report = evaluator.evaluate(payload, min_confidence=.4)
        self.assertEqual(report["annotated_classes"], ["smoke"])
        self.assertEqual(report["unannotated_classes"], ["fire"])
        self.assertIn("not a joint fire/smoke score", report["scope"])
        self.assertIn("NOT measured", report["scope"])
        self.assertEqual(set(report["per_class"]), {"smoke"})
        self.assertEqual(report["micro"], report["per_class"]["smoke"])
        self.assertEqual((report["micro"]["tp"], report["micro"]["fp"],
                          report["micro"]["fn"]), (1, 0, 0))
        self.assertEqual(report["macro"], {"precision": 1.0, "recall": 1.0, "f1": 1.0})
        self.assertEqual(report["unscored_predictions"], 2)
        self.assertEqual(report["frames_without_ground_truth_or_predictions"], 1)
        self.assertEqual([r["unscored_predictions"] for r in report["frames"]], [1, 1])
        stricter = evaluator.evaluate(payload, min_confidence=.95)
        self.assertEqual(stricter["unscored_predictions"], 2)
        self.assertEqual(stricter["micro"]["fn"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "partial.json"
            data.write_text(json.dumps(payload), encoding="utf-8")
            actual = cli("--input", data)
            self.assertEqual(actual.returncode, 0, actual.stderr)
            result = json.loads(actual.stdout)
            result.pop("input_sha256")
            self.assertEqual(result, report)

    def test_unannotated_predictions_cannot_invent_perfect_or_joint_score(self):
        payload = empty_fixture([{"frame_index": 0, "ground_truth": [],
                                  "predictions": [{"class": "smoke", "box": [0, 0, 2, 2],
                                                   "confidence": .8}]}])
        payload["annotated_classes"] = ["fire"]
        report = evaluator.evaluate(payload)
        self.assertEqual(set(report["per_class"]), {"fire"})
        self.assertEqual(report["unscored_predictions"], 1)
        self.assertEqual(report["macro"], {"precision": None, "recall": None, "f1": None})
        self.assertIsNone(report["micro"]["precision"])
        self.assertEqual(report["micro"]["fp"], 0)

    def test_partial_scope_metadata_validation_and_default_compatibility(self):
        baseline = evaluator.evaluate(load_fixture())
        payload = load_fixture()
        payload["annotated_classes"] = ["smoke", "fire"]
        self.assertEqual(evaluator.evaluate(payload), baseline)
        for value in (["fire", "fire"], [], "smoke", ["unknown"], [["fire"]], None):
            invalid = empty_fixture()
            invalid["annotated_classes"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluator.evaluate(invalid)
        payload["annotated_classes"] = ["smoke"]
        with self.assertRaises(ValueError):
            evaluator.evaluate(payload)  # fixture contains fire labels; metadata is contradictory
        malformed = empty_fixture([{"frame_index": 1, "ground_truth": [],
                                    "predictions": [{"class": "unknown", "box": [0, 0, 2, 2],
                                                     "confidence": .9}]}])
        malformed["annotated_classes"] = ["smoke"]
        with self.assertRaises(ValueError):
            evaluator.evaluate(malformed)

    def test_empty_frame_has_no_invented_perfect_score(self):
        report = evaluator.evaluate(empty_fixture())
        for values in [report["micro"], *report["per_class"].values()]:
            self.assertEqual((values["tp"], values["fp"], values["fn"]), (0, 0, 0))
            self.assertIsNone(values["precision"])
            self.assertIsNone(values["recall"])
            self.assertIsNone(values["f1"])
        self.assertEqual(report["macro"], {"precision": None, "recall": None, "f1": None})

    def test_iou_math_and_inclusive_threshold(self):
        a = (0, 0, 10, 10)
        self.assertEqual(evaluator.iou(a, a), 1.0)
        self.assertEqual(evaluator.iou(a, (10, 0, 20, 10)), 0.0)
        self.assertEqual(evaluator.iou(a, (0, 0, 5, 10)), 0.5)
        self.assertAlmostEqual(evaluator.iou(a, (5, 0, 15, 10)), 1 / 3)
        normal = evaluator.evaluate(load_fixture())
        tighter = evaluator.evaluate(load_fixture(), min_iou=0.500001)
        self.assertEqual(normal["per_class"]["fire"]["tp"], 2)
        self.assertEqual(tighter["per_class"]["fire"]["tp"], 1)
        self.assertEqual(tighter["per_class"]["fire"]["fn"], 1)
        stricter = evaluator.evaluate(load_fixture(), min_confidence=0.400001)
        self.assertEqual(stricter["per_class"]["fire"]["filtered_predictions"], 2)
        self.assertEqual(stricter["per_class"]["fire"]["fp"], 1)

    def test_duplicates_and_wrong_class_are_false_positives(self):
        frames = evaluator.evaluate(load_fixture())["frames"]
        frame = frames[1]["per_class"]
        self.assertEqual((frame["fire"]["tp"], frame["fire"]["fp"]), (1, 1))
        self.assertEqual((frame["smoke"]["tp"], frame["smoke"]["fp"]), (0, 1))
        self.assertEqual(frames[2]["per_class"]["smoke"]["fn"], 1)
        self.assertEqual(frames[4]["per_class"]["smoke"]["fp"], 1)

    def test_confidence_order_and_deterministic_tie_break(self):
        # High-confidence wide box overlaps both GT boxes equally. Greedy
        # matching picks the lexically first XYXY GT. Second box then duplicates it.
        frame = {"frame_index": 7,
                 "ground_truth": [{"class": "fire", "box": [0, 0, 10, 10]},
                                  {"class": "fire", "box": [10, 0, 20, 10]}],
                 "predictions": [{"class": "fire", "box": [0, 0, 20, 10], "confidence": 0.9},
                                 {"class": "fire", "box": [0, 0, 10, 10], "confidence": 0.8}]}
        payload = empty_fixture([frame])
        first = evaluator.evaluate(payload)
        self.assertEqual(tuple(first["per_class"]["fire"][k] for k in ("tp", "fp", "fn")),
                         (1, 1, 1))
        reordered = copy.deepcopy(payload)
        reordered["frames"][0]["ground_truth"].reverse()
        reordered["frames"][0]["predictions"].reverse()
        self.assertEqual(first, evaluator.evaluate(reordered))

    def test_source_floor_and_invalid_thresholds(self):
        fixture = empty_fixture(floor=0.4)
        with self.assertRaises(ValueError):
            evaluator.evaluate(fixture, min_confidence=0.399)
        for kwargs in [{"min_iou": 0}, {"min_iou": 1.1}, {"min_iou": float("nan")},
                       {"min_confidence": True}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                evaluator.evaluate(fixture, **kwargs)

    def test_invalid_frame_and_box_records(self):
        valid = load_fixture()
        def changed(edit):
            value = copy.deepcopy(valid)
            edit(value)
            return value
        mutations = [
            lambda v: v["frames"].append(copy.deepcopy(v["frames"][0])),
            lambda v: v["frames"][0].update(frame_index=True),
            lambda v: v["frames"][0].pop("predictions"),
            lambda v: v["frames"][1]["ground_truth"][0].update(box=[0, 0, 0, 1]),
            lambda v: v["frames"][1]["ground_truth"][0].update(box=[-1, 0, 10, 10]),
            lambda v: v["frames"][1]["predictions"][0].update(confidence=float("nan")),
            lambda v: v["frames"][1]["predictions"][0].update(confidence=True),
            lambda v: v["frames"][1]["predictions"][0].update(confidence=1.1),
            lambda v: v["frames"][1]["predictions"][0].update({"class": "unknown"}),
            lambda v: v.update(frames=[]),
            lambda v: v.update(coordinate_space="original_frame"),
            lambda v: v.update(source_confidence_floor=0.4),
            lambda v: v.update(fixture_kind="reviewed_labels"),
        ]
        for index, mutation in enumerate(mutations):
            with self.subTest(index=index), self.assertRaises(ValueError):
                evaluator.evaluate(changed(mutation))

    def test_cli_deterministic_report_and_hash(self):
        first = cli("--input", FIXTURE)
        second = cli("--input", FIXTURE)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(first.stdout, second.stdout)
        report = json.loads(first.stdout)
        self.assertEqual(report["input_sha256"], hashlib.sha256(FIXTURE.read_bytes()).hexdigest())

    def test_cli_output_is_new_file_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            first = cli("--input", FIXTURE, "--output", out)
            self.assertEqual(first.returncode, 0, first.stderr)
            saved = out.read_bytes()
            second = cli("--input", FIXTURE, "--output", out)
            self.assertEqual(second.returncode, 2)
            self.assertEqual(out.read_bytes(), saved)

    def test_cli_rejects_duplicate_keys_nan_and_invalid_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            invalid = Path(tmp) / "invalid.json"
            for content in ['{"schema_version": 1, "schema_version": 1}',
                            '{"source_confidence_floor": NaN}']:
                invalid.write_text(content, encoding="utf-8")
                result = cli("--input", invalid)
                self.assertEqual(result.returncode, 2)
                self.assertIn("Evaluation failed", result.stderr)
            missing = cli("--input", Path(tmp) / "missing.json")
            self.assertEqual(missing.returncode, 2)


if __name__ == "__main__":
    unittest.main()
