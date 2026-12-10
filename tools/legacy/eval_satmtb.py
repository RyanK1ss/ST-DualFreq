
# Allow running this archived script from the repository root.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import json
import numpy as np
import os

def compute_iou(box1, box2):
    """box: [x1, y1, x2, y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

def evaluate_satmtb(gt_path, det_path, iou_th=0.5, conf_th=0.3):
    """
    gt_path:   COCO ground truth JSON (instances_SatMTB_test_3cate.json)
    det_path:  results JSON from testSaveMat.py (via run_eval)
    iou_th:    IoU threshold for matching (default 0.5, same as AP50)
    conf_th:   confidence threshold (default 0.3)
    """
    with open(gt_path) as f:
        gt = json.load(f)
    with open(det_path) as f:
        dets = json.load(f)

    # Build image_id -> category_id -> list of bboxes for ground truth
    gt_boxes = {}
    for ann in gt['annotations']:
        img_id = ann['image_id']
        cat_id = ann['category_id']
        bbox = ann['bbox']  # [x, y, w, h]
        box = [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]
        gt_boxes.setdefault(img_id, {}).setdefault(cat_id, []).append(box)

    # Build image_id -> category_id -> list of (bbox, score) for detections
    det_boxes = {}
    for d in dets:
        img_id = d['image_id']
        cat_id = d['category_id']
        bbox = d['bbox']  # [x, y, w, h]
        score = d['score']
        box = [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]
        det_boxes.setdefault(img_id, {}).setdefault(cat_id, []).append((box, score))

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for img_id in gt_boxes:
        for cat_id in gt_boxes[img_id]:
            gt_list = gt_boxes[img_id][cat_id]
            det_list = det_boxes.get(img_id, {}).get(cat_id, [])
            # Sort detections by confidence descending
            det_list = sorted(det_list, key=lambda x: -x[1])
            # Filter by confidence
            det_list = [d for d in det_list if d[1] > conf_th]

            matched_gt = set()

            for det_box, _ in det_list:
                best_iou = 0
                best_gt_idx = -1
                for i, gt_box in enumerate(gt_list):
                    if i in matched_gt:
                        continue
                    iou = compute_iou(det_box, gt_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = i

                if best_iou >= iou_th:
                    total_tp += 1
                    matched_gt.add(best_gt_idx)
                else:
                    total_fp += 1

            total_fn += len(gt_list) - len(matched_gt)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'tp': total_tp, 'fp': total_fp, 'fn': total_fn,
        'precision': precision, 'recall': recall, 'f1': f1
    }

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', type=str, required=True, help='GT JSON path')
    parser.add_argument('--det', type=str, required=True, help='Detection results JSON path')
    parser.add_argument('--conf', type=float, default=0.3, help='confidence threshold')
    parser.add_argument('--iou', type=float, default=0.5, help='IoU threshold')
    args = parser.parse_args()

    result = evaluate_satmtb(args.gt, args.det, args.iou, args.conf)
    print("=== Evaluation Results ===")
    print(f"  TP: {result['tp']}  FP: {result['fp']}  FN: {result['fn']}")
    print(f"  Precision: {result['precision']:.4f}")
    print(f"  Recall:    {result['recall']:.4f}")
    print(f"  F1:        {result['f1']:.4f}")

    # Multi-threshold sweep
    print()
    print("=== IoU Sweep (conf=0.3) ===")
    for iou_t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        r = evaluate_satmtb(args.gt, args.det, iou_t, 0.3)
        print(f"  IoU={iou_t:.1f}  P={r['precision']:.4f}  R={r['recall']:.4f}  F1={r['f1']:.4f}")

    print()
    print("=== Confidence Sweep (IoU=0.5) ===")
    for cf in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        r = evaluate_satmtb(args.gt, args.det, 0.5, cf)
        print(f"  Conf={cf:.1f}  P={r['precision']:.4f}  R={r['recall']:.4f}  F1={r['f1']:.4f}")
