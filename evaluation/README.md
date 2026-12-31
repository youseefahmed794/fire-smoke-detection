# Offline Fire/Smoke box evaluator (synthetic demonstration)

This standard-library evaluator computes object-level box matching at one
confidence/IoU operating point. It uses **no models, media, credentials,
network, GPU, or package installation**. The included five-frame fixture is
handwritten synthetic data designed to exercise bookkeeping. Its results are
**not measured detector accuracy, throughput, or latency** and cannot establish
physical fire detection, authenticity, or safety.

## Run

From the repository root with Python 3.12:

```bash
python3.12 -I -B evaluation/evaluate.py --input evaluation/synthetic_fixture.json
python3.12 -I -B evaluation/evaluate.py --input evaluation/synthetic_fixture.json --iou 0.5 --confidence 0.4
python3.12 -I -B -m unittest discover -s tests -p test_detection_evaluator.py -v
```

The optional `--output path/to/new-report.json` writes a **new** local file and
refuses to overwrite an existing file. Without it JSON goes to stdout. Exit 0
means valid evaluation, and exit 2 means invalid arguments, malformed input or
file error. The JSON records the exact input file SHA-256. Repeated CLI runs
with identical input bytes and thresholds produce identical reports (no
timestamps, random sampling, or timing fields).

## Fixture schema (version 1)

Use a single local JSON file containing explicit labelled frames and
predictions. See [synthetic_fixture.json](synthetic_fixture.json).

- `schema_version`: integer 1.
- `fixture_kind`: `synthetic` for the included toy fixture; `reviewed_labels`
  only for independently reviewed, authorized labelled data. The latter
  requires a nonempty `provenance` note; the evaluator does not authenticate
  labels, ownership or annotation coverage.
- `coordinate_space`: `resized_frame_xyxy`; both GT and candidates are
  coordinates on the **same** resized image, not the original source image.
- `prediction_scope`: `post_nms_model_candidates`.
- `source_confidence_floor`: finite 0–1. For a real diagnostic export this is
  the source detector's minimum confidence at inference. The evaluator refuses
  a confidence threshold below this floor, since removed predictions cannot be
  recovered.
- `annotated_classes` (optional): explicitly declare the classes independently
  annotated in every supplied frame (one or both of `fire`, `smoke`, unique,
  lowercase). When omitted, both classes are assumed as in the original schema.
  A one-class scope rejects ground-truth boxes outside that declaration, scores
  only the annotated class and counts all candidates in the other class as
  `unscored_predictions` regardless of confidence. Micro/macro and empty-frame
  counts apply only to scored classes; do not interpret them as joint scores.
  This field declares scope but cannot authenticate annotation completeness.
- `frames`: nonempty array of objects with a unique nonnegative integer
  `frame_index`, explicit `ground_truth` array and explicit `predictions`
  array. Include labelled negative/empty frames, not only frames with boxes.
- Each ground-truth item has `class` and `box`; a prediction also has
  `confidence`. Only `fire` and `smoke` are supported (case-insensitive).
  `box` is `[x1,y1,x2,y2]` with finite nonnegative pixel-edge coordinates,
  positive area, and no inclusive +1 pixel convention. Confidence is finite
  in [0,1]. The schema accepts unused fields but ignores them.
- The evaluator bounds inputs to 16 MiB, 10,000 frames and 500 entries per
  ground-truth/prediction list, rejects duplicate frame indices/JSON keys,
  malformed boxes, unsupported classes, non-finite numbers and out-of-range
  thresholds. It does not verify image dimensions or coordinate calibration.

### Compatibility with the existing Fire/Smoke project

The current model-candidate diagnostic producer is
`src/services/fire_detection_service.py`: for `capture_decisions`, candidates
include `class`, `confidence`, and `box` after resizing and YOLO
post-processing. The current `src/demo_diagnostics.py` stores the source
`frame_index` on each interval record. This evaluator matches those fields.
The source snapshot reviewed for this contract is main commit
`e617c99235eedc1a74a9d0ef2ae1dde49f42af6a`; detector source blob
`d9deaea1ec043e953266428b6dfc6626ce77604e`.

For future **authorized** labelled fixtures, use the existing local-only
diagnostic JSON export on appropriately reviewed media/model assets, then
construct a JSON input combining each labelled source-frame index with the
matching diagnostic `candidates` list and independently annotated ground truth.
Supply the diagnostic `settings.min_confidence` as `source_confidence_floor`.
Do not export or include private recordings in Git. Verify label/image
coordinates match the resized diagnostic frame (including resize scale and
source frame index); the evaluator does not automatically transform original
image coordinates or join external files. Do not treat the legacy selected
status, candidate rejection, or model confidence as ground truth.

## Matching and aggregation

For each frame and class, retain predictions with confidence >= threshold.
Sort by descending confidence (box-coordinate tie-break). Match each
prediction to the highest-IoU unmatched ground-truth box of the same class
when IoU >= threshold. Sorted ground-truth box coordinates break equal-IoU
ties. Each GT can match once. This is deterministic greedy matching, not
globally optimized assignment. Duplicates and wrong-class predictions that
cannot match count as false positives; unmatched GT count as false negatives.

- Precision = TP / (TP + FP).
- Recall = TP / (TP + FN).
- F1 = 2TP / (2TP + FP + FN).
- Undefined zero-denominator values are JSON null (not 0 or 1).
- Per-class and per-frame counts, total micro counts and macro precision,
  recall and F1 are reported. Macro means omit classes with undefined
  denominators for the specific metric and average unrounded ratios before
  rounding to six decimals. Counts filtered by confidence are reported
  separately rather than classified as retained false positives.
- Empty frames are explicit; there is no true-negative box count.

### Hand-calculated expected synthetic counts

At IoU 0.5 and confidence 0.4, the deliberately constructed fixture has:

| Class | TP | FP | FN | Filtered |
| --- | ---: | ---: | ---: | ---: |
| Fire | 2 | 2 | 0 | 1 |
| Smoke | 1 | 2 | 1 | 0 |
| Micro total | 3 | 4 | 1 | 1 |

The cases include a duplicate, a wrong-class prediction, a missed smoke box,
an IoU exactly equal to 0.5, a confidence exactly equal to 0.4, a negative
frame false positive, and an empty frame. These are arithmetic regression
fixtures, **not model measurements**.

## Partial annotation safety

When only smoke is independently annotated, include `"annotated_classes":
["smoke"]` and keep all raw candidates. The evaluator validates every candidate,
but will not classify fire predictions as false positives or silently assign
fire scores. It reports the declared and unannotated classes plus unscored
candidate counts per frame and in aggregate. The original full-class fixture
and its report are unchanged. This is a label-scope guard only: no new media,
model inference, ground-truth labels, or performance measurements are provided.

## Limitations

This checks box-level arithmetic only on supplied labels and candidates. It
does not report AP/mAP, real inference accuracy, model calibration, FPS, CPU
latency, memory, or hardware performance. Candidate boxes are already observed
after the source model's confidence and NMS processing. It cannot infer
discarded predictions, detect footage poisoning, judge label quality, identify
people/vehicles, verify real/spoof fire authenticity, evaluate chemical color
claims, validate alert logic or certify a safety system. No physical or real
data validation occurred while developing the synthetic harness.
