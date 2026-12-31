#!/usr/bin/env python3
"""Offline Fire/Smoke box evaluator. Standard library only; no model or media I/O."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys


CLASSES = ("fire", "smoke")
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_FRAMES = 10000
MAX_BOXES = 500
MAX_COORD = 10000000.0


def number(value, location, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{location}: expected a number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{location}: number out of range") from error
    if not math.isfinite(result) or not minimum <= result <= maximum:
        raise ValueError(f"{location}: expected a finite number in [{minimum}, {maximum}]")
    return result


def require_object(value, location):
    if not isinstance(value, dict):
        raise ValueError(f"{location}: expected an object")
    return value


def require_list(value, location, maximum):
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(f"{location}: expected an array with at most {maximum} entries")
    return value


def read_box(value, location):
    sequence = require_list(value, location, 4)
    if len(sequence) != 4:
        raise ValueError(f"{location}: expected [x1, y1, x2, y2]")
    x1, y1, x2, y2 = (number(v, location, 0.0, MAX_COORD) for v in sequence)
    if not (x2 > x1 and y2 > y1 and (x2 - x1) * (y2 - y1) > 0):
        raise ValueError(f"{location}: box must have positive width and height")
    return (x1, y1, x2, y2)


def read_objects(value, location, predictions=False, confidence_floor=0.0):
    result = []
    for index, item in enumerate(require_list(value, location, MAX_BOXES)):
        where = f"{location}[{index}]"
        obj = require_object(item, where)
        label = obj.get("class")
        if not isinstance(label, str) or label.strip().casefold() not in CLASSES:
            raise ValueError(f"{where}.class: expected fire or smoke")
        record = {"class": label.strip().casefold(), "box": read_box(obj.get("box"), where + ".box")}
        if predictions:
            record["confidence"] = number(obj.get("confidence"), where + ".confidence",
                                          confidence_floor, 1.0)
        result.append(record)
    return result


def validate_fixture(payload):
    payload = require_object(payload, "fixture")
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    kind = payload.get("fixture_kind")
    if kind not in ("synthetic", "reviewed_labels"):
        raise ValueError("fixture_kind must be synthetic or reviewed_labels")
    if kind == "reviewed_labels":
        provenance = payload.get("provenance")
        if not isinstance(provenance, str) or not provenance.strip():
            raise ValueError("reviewed_labels requires a non-empty provenance note")
    if payload.get("coordinate_space") != "resized_frame_xyxy":
        raise ValueError("coordinate_space must be resized_frame_xyxy")
    if payload.get("prediction_scope") != "post_nms_model_candidates":
        raise ValueError("prediction_scope must be post_nms_model_candidates")
    floor = number(payload.get("source_confidence_floor"), "source_confidence_floor", 0.0, 1.0)
    annotated_classes = payload.get("annotated_classes", list(CLASSES))
    if (not isinstance(annotated_classes, list) or not 1 <= len(annotated_classes) <= len(CLASSES)
            or any(not isinstance(label, str) or label not in CLASSES for label in annotated_classes)
            or len(set(annotated_classes)) != len(annotated_classes)):
        raise ValueError("annotated_classes must be a non-empty array of unique fire/smoke names")
    scored_classes = tuple(label for label in CLASSES if label in annotated_classes)
    frames = require_list(payload.get("frames"), "frames", MAX_FRAMES)
    if not frames:
        raise ValueError("frames must contain at least one explicit frame (which may be empty)")
    seen = set()
    validated = []
    for index, value in enumerate(frames):
        where = f"frames[{index}]"
        frame = require_object(value, where)
        frame_index = frame.get("frame_index")
        if type(frame_index) is not int or frame_index < 0:
            raise ValueError(f"{where}.frame_index: expected a non-negative integer")
        if frame_index in seen:
            raise ValueError(f"{where}.frame_index: duplicate frame index")
        seen.add(frame_index)
        ground_truth = read_objects(frame.get("ground_truth"), where + ".ground_truth")
        if any(obj["class"] not in scored_classes for obj in ground_truth):
            raise ValueError(f"{where}.ground_truth: label is outside declared annotated_classes")
        predictions = read_objects(frame.get("predictions"), where + ".predictions",
                                   predictions=True, confidence_floor=floor)
        validated.append((frame_index, ground_truth, predictions))
    return kind, floor, sorted(validated, key=lambda frame: frame[0]), scored_classes


def iou(left, right):
    """Intersection-over-union for validated half-open XYXY boxes."""
    width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = width * height
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def metrics(counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "filtered_predictions": counts["filtered_predictions"],
        "ground_truth": tp + fn, "retained_predictions": tp + fp,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def match_frame(ground_truth, predictions, label, min_iou, min_confidence):
    truth = sorted(obj["box"] for obj in ground_truth if obj["class"] == label)
    label_predictions = [obj for obj in predictions if obj["class"] == label]
    retained = [obj for obj in label_predictions if obj["confidence"] >= min_confidence]
    # Confidence descending; box tuple supplies deterministic ties. Exact duplicate
    # box/confidence values have the same effect on aggregate counts.
    retained.sort(key=lambda obj: (-obj["confidence"], obj["box"]))
    matched = set()
    tp = fp = 0
    for prediction in retained:
        # Highest IoU to an unmatched GT; smallest sorted box/index breaks ties.
        best = None
        best_iou = 0.0
        for index, box in enumerate(truth):
            if index in matched:
                continue
            overlap = iou(prediction["box"], box)
            if overlap >= min_iou and (best is None or overlap > best_iou):
                best, best_iou = index, overlap
        if best is None:
            fp += 1
        else:
            tp += 1
            matched.add(best)
    return Counter(tp=tp, fp=fp, fn=len(truth) - tp,
                   filtered_predictions=len(label_predictions) - len(retained))


def evaluate(payload, min_iou=0.5, min_confidence=0.4):
    kind, floor, frames, scored_classes = validate_fixture(payload)
    min_iou = number(min_iou, "min_iou", 0.0, 1.0)
    if min_iou == 0:
        raise ValueError("min_iou must be greater than zero")
    min_confidence = number(min_confidence, "min_confidence", floor, 1.0)
    totals = {label: Counter() for label in scored_classes}
    partial_scope = scored_classes != CLASSES
    unscored_predictions = 0
    frame_results = []
    empty_truth_frames = 0
    empty_frames = 0
    for frame_index, ground_truth, predictions in frames:
        skipped = sum(obj["class"] not in scored_classes for obj in predictions)
        unscored_predictions += skipped
        if partial_scope:
            predictions = [obj for obj in predictions if obj["class"] in scored_classes]
        empty_truth_frames += not ground_truth
        empty_frames += not ground_truth and not predictions
        per_class = {}
        for label in scored_classes:
            counts = match_frame(ground_truth, predictions, label, min_iou, min_confidence)
            totals[label].update(counts)
            per_class[label] = metrics(counts)
        frame_result = {"frame_index": frame_index, "per_class": per_class}
        if partial_scope:
            frame_result["unscored_predictions"] = skipped
        frame_results.append(frame_result)
    aggregated = {label: metrics(totals[label]) for label in scored_classes}
    micro_counts = Counter()
    for counts in totals.values():
        micro_counts.update(counts)
    # Macro values are computed from unrounded ratios and omit undefined
    # denominators for that specific metric, not unsupported empty classes.
    def macro(field):
        pairs = {
            "precision": [(c["tp"], c["tp"] + c["fp"]) for c in totals.values()],
            "recall": [(c["tp"], c["tp"] + c["fn"]) for c in totals.values()],
            "f1": [(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]) for c in totals.values()],
        }[field]
        values = [numerator / denominator for numerator, denominator in pairs if denominator]
        return round(sum(values) / len(values), 6) if values else None
    report = {
        "schema_version": 1,
        "fixture_kind": kind,
        "scope": ("synthetic bookkeeping demonstration; NOT measured detector accuracy"
                  if kind == "synthetic" else
                  "box matching on caller-supplied labels; label quality and provenance unverified"),
        "coordinate_space": "resized_frame_xyxy",
        "prediction_scope": "post_nms_model_candidates",
        "source_confidence_floor": floor,
        "iou_threshold": min_iou,
        "confidence_threshold": min_confidence,
        "frames_evaluated": len(frames),
        "frames_without_ground_truth": empty_truth_frames,
        "frames_without_ground_truth_or_predictions": empty_frames,
        "per_class": aggregated,
        "micro": metrics(micro_counts),
        "macro": {field: macro(field) for field in ("precision", "recall", "f1")},
        "frames": frame_results,
        "limitations": [
            "Evaluator never runs a model or reads media; synthetic counts are not detector accuracy.",
            "No latency, throughput or memory measurement.",
            "One operating point; no AP/mAP or threshold-sweep inference is claimed.",
            "Ignores authenticity, screen/flicker rejection, alert logic and identity tracking.",
            "Input frame coverage, resized coordinates and labels are the caller's responsibility.",
        ],
    }
    if partial_scope:
        report["annotated_classes"] = list(scored_classes)
        report["unannotated_classes"] = [label for label in CLASSES if label not in scored_classes]
        report["unscored_predictions"] = unscored_predictions
        report["scope"] += "; partial annotation scope only, not a joint fire/smoke score"
        report["limitations"].append(
            "Micro/macro scores and empty-frame counts refer only to declared annotated classes. "
            "All candidates in unannotated classes are counted separately as unscored, "
            "regardless of confidence threshold; absence of ground truth does not imply absence of that class."
        )
    return report


def reject_constant(value):
    raise ValueError(f"non-finite JSON constant {value} is not allowed")


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_fixture(path):
    path = Path(path)
    if path.suffix.lower() != ".json" or not path.is_file():
        raise ValueError("--input must be an existing local JSON file")
    with path.open("rb") as source:
        raw = source.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("input exceeds 16 MiB limit")
    payload = json.loads(raw, parse_constant=reject_constant, object_pairs_hook=unique_keys)
    return payload, hashlib.sha256(raw).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="local labelled JSON fixture")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--output", help="new local JSON file; otherwise stdout")
    args = parser.parse_args(argv)
    try:
        payload, digest = read_fixture(args.input)
        report = evaluate(payload, args.iou, args.confidence)
        report["input_sha256"] = digest
        serialized = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output:
            path = Path(args.output)
            if path.suffix.lower() != ".json":
                raise ValueError("--output must have a .json extension")
            with path.open("x", encoding="utf-8") as output:
                output.write(serialized)
        else:
            sys.stdout.write(serialized)
    except (OSError, UnicodeError, ValueError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
