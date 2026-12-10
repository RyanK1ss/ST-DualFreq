# Evaluation conventions

## VISO

`tools/evaluate_viso.py` uses `lib/utils/utils_eval.py` without changing the
matching algorithm. Input detections are MAT key `A`, shape N x 5, columns
`x1,y1,x2,y2,score`. Confidence filtering is strictly `score > threshold`.
Hungarian assignment maximizes summed IoU, then accepts matches with IoU strictly
greater than the specified threshold. Box areas use coordinate differences,
without an inclusive-pixel `+1`. Per-sequence recall, precision and F1 are in
percent; their unweighted mean is returned separately. All XML files in each
explicitly requested sequence are evaluated. Missing MAT files raise an error
unless `--allow-missing` is set, which counts them as empty detections and reports
the count.

The archived `tools/legacy/evaluation.py` sorted score values without reordering
detection rows before threshold masking. The new wrapper filters using each
row's own score. This correction can change historical scores for unsorted MAT
rows; compare saved predictions before claiming exact numerical reproduction.
No previously reported manuscript number has been recomputed or replaced here.

## SatMTB

Both root evaluators consume COCO ground-truth JSON and detection-list JSON with
`image_id`, `category_id`, `bbox` (xywh), and `score`. They match within each
image/category using score-ordered greedy IoU matching. See the preserved source
for threshold boundary handling. `eval_mtb_multi.py` prints per-class metrics
and overall pooled counts (micro). `eval_mtb_pr_ap.py` additionally reports a
macro category average, interpolated AP and the best F1 across prediction scores.
An IoU-0.2 AP is not COCO AP averaged over IoU 0.5:0.95. A fixed-confidence F1
must be distinguished from best-F1 selected by sweeping the evaluation scores.

The current dataset exporter rounds confidence scores and box coordinates to
two decimals. This was retained to avoid silently changing existing result
semantics; rounded scores create ties and can affect PR/AP. Preserve and record
prediction JSONs and evaluator versions for comparisons. Ground truth, prediction
coverage, category mapping, confidence threshold, IoU threshold, matching and
aggregation must all be stated together.
