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
    with open(gt_path) as f:
        gt = json.load(f)
    with open(det_path) as f:
        dets = json.load(f)

    # 获取类别映射，用于打印名字
    cat_id_to_name = {cat['id']: cat['name'] for cat in gt['categories']}
    all_cat_ids = list(cat_id_to_name.keys())

    # Build gt_boxes
    gt_boxes = {}
    for ann in gt['annotations']:
        img_id = ann['image_id']
        cat_id = ann['category_id']
        bbox = ann['bbox']
        box = [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]
        gt_boxes.setdefault(img_id, {}).setdefault(cat_id, []).append(box)

    # Build det_boxes
    det_boxes = {}
    for d in dets:
        img_id = d['image_id']
        cat_id = d['category_id']
        bbox = d['bbox']
        score = d['score']
        box = [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]
        det_boxes.setdefault(img_id, {}).setdefault(cat_id, []).append((box, score))

    # 初始化分类别的统计字典
    cat_stats = {cat_id: {'tp': 0, 'fp': 0, 'fn': 0} for cat_id in all_cat_ids}

    # ==========================================
    # 核心：完全保留你原本的循环逻辑，不增加额外的 FP 惩罚
    # 只遍历 gt_boxes 中存在的 img_id 和 cat_id
    # ==========================================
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
                    cat_stats[cat_id]['tp'] += 1
                    matched_gt.add(best_gt_idx)
                else:
                    cat_stats[cat_id]['fp'] += 1

            cat_stats[cat_id]['fn'] += len(gt_list) - len(matched_gt)

    # 汇总
    overall_tp = sum(stats['tp'] for stats in cat_stats.values())
    overall_fp = sum(stats['fp'] for stats in cat_stats.values())
    overall_fn = sum(stats['fn'] for stats in cat_stats.values())

    def calc_metrics(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return p, r, f1

    overall_p, overall_r, overall_f1 = calc_metrics(overall_tp, overall_fp, overall_fn)

    result = {
        'overall': {
            'tp': overall_tp, 'fp': overall_fp, 'fn': overall_fn,
            'precision': overall_p, 'recall': overall_r, 'f1': overall_f1
        },
        'per_category': {}
    }

    for cat_id, stats in cat_stats.items():
        # 如果这个类别在GT里根本没出现过，避免除0报错，照常计算
        p, r, f1 = calc_metrics(stats['tp'], stats['fp'], stats['fn'])
        cat_name = cat_id_to_name.get(cat_id, f"Category_{cat_id}")
        result['per_category'][cat_name] = {
            'tp': stats['tp'], 'fp': stats['fp'], 'fn': stats['fn'],
            'precision': p, 'recall': r, 'f1': f1
        }

    return result


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', type=str, required=True, help='GT JSON path')
    parser.add_argument('--det', type=str, required=True, help='Detection results JSON path')
    parser.add_argument('--conf', type=float, default=0.15, help='confidence threshold')
    parser.add_argument('--iou', type=float, default=0.2, help='IoU threshold')
    args = parser.parse_args()

    res = evaluate_satmtb(args.gt, args.det, args.iou, args.conf)

    print("\n" + "=" * 50)
    print(f"=== 总体评估结果 (Overall) | IoU={args.iou}, Conf={args.conf} ===")
    overall = res['overall']
    print(f"  TP: {overall['tp']} | FP: {overall['fp']} | FN: {overall['fn']}")
    print(f"  Precision: {overall['precision']:.4f}")
    print(f"  Recall:    {overall['recall']:.4f}")
    print(f"  F1-Score:  {overall['f1']:.4f}")

    print("\n" + "=" * 50)
    print("=== 分类别评估结果 (Per-Category) ===")
    for cat_name, metrics in res['per_category'].items():
        print(f"--- 类别: {cat_name} ---")
        print(f"  TP: {metrics['tp']:<5} | FP: {metrics['fp']:<5} | FN: {metrics['fn']:<5}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}\n")