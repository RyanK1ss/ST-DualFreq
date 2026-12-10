import json
import argparse
import numpy as np


def compute_iou(box1, box2):
    """box: [x1, y1, x2, y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def compute_ap_and_best_f1(records, total_gt):
    """
    records: list of (score, is_tp)
    total_gt: int
    返回: ap, best_f1, best_p, best_r, best_conf
    """
    if total_gt == 0 or len(records) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # 按置信度从高到低全局排序
    records = sorted(records, key=lambda x: -x[0])
    scores = np.array([r[0] for r in records], dtype=np.float64)
    tps = np.array([r[1] for r in records], dtype=np.float64)
    fps = 1.0 - tps

    tp_cum = np.cumsum(tps)
    fp_cum = np.cumsum(fps)

    recalls = tp_cum / total_gt
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    # 1. 计算标准全点插值 AP (PR-AUC)
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    # 2. 计算全阈值最优 F1 及对应工作点
    f1s = 2.0 * precisions * recalls / np.maximum(precisions + recalls, 1e-12)
    best_idx = int(np.argmax(f1s))
    return (
        ap,
        float(f1s[best_idx]),
        float(precisions[best_idx]),
        float(recalls[best_idx]),
        float(scores[best_idx]),
    )


def evaluate_satmtb_full(gt_path, det_path, iou_th=0.2, conf_th=0.15):
    with open(gt_path, 'r') as f:
        gt = json.load(f)
    with open(det_path, 'r') as f:
        dets = json.load(f)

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

    # 固定阈值统计 + 全阈值 PR/AP 记录
    cat_fixed = {cid: {'tp': 0, 'fp': 0, 'fn': 0} for cid in all_cat_ids}
    cat_records = {cid: [] for cid in all_cat_ids}
    cat_total_gt = {cid: 0 for cid in all_cat_ids}
    overall_records = []

    # 严格保留你原本的遍历与贪心匹配逻辑
    for img_id in gt_boxes:
        for cat_id in gt_boxes[img_id]:
            gt_list = gt_boxes[img_id][cat_id]
            cat_total_gt[cat_id] += len(gt_list)

            det_list = det_boxes.get(img_id, {}).get(cat_id, [])
            det_list = sorted(det_list, key=lambda x: -x[1])

            # 1) 全置信度匹配（用于 PR-AUC / AP 和 Max-F1）
            matched_gt_all = set()
            for det_box, score in det_list:
                best_iou = 0.0
                best_gt_idx = -1
                for i, gt_box in enumerate(gt_list):
                    if i in matched_gt_all:
                        continue
                    iou = compute_iou(det_box, gt_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = i

                if best_iou >= iou_th:
                    matched_gt_all.add(best_gt_idx)
                    cat_records[cat_id].append((score, 1))
                    overall_records.append((score, 1))
                else:
                    cat_records[cat_id].append((score, 0))
                    overall_records.append((score, 0))

            # 2) 固定阈值匹配（与你原脚本完全一致）
            det_list_fixed = [d for d in det_list if d[1] > conf_th]
            matched_gt_fixed = set()
            for det_box, _ in det_list_fixed:
                best_iou = 0.0
                best_gt_idx = -1
                for i, gt_box in enumerate(gt_list):
                    if i in matched_gt_fixed:
                        continue
                    iou = compute_iou(det_box, gt_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = i

                if best_iou >= iou_th:
                    cat_fixed[cat_id]['tp'] += 1
                    matched_gt_fixed.add(best_gt_idx)
                else:
                    cat_fixed[cat_id]['fp'] += 1

            cat_fixed[cat_id]['fn'] += len(gt_list) - len(matched_gt_fixed)

    def calc_prf(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return p, r, f1

    # 汇总 Overall
    ov_tp = sum(s['tp'] for s in cat_fixed.values())
    ov_fp = sum(s['fp'] for s in cat_fixed.values())
    ov_fn = sum(s['fn'] for s in cat_fixed.values())
    ov_p, ov_r, ov_f1 = calc_prf(ov_tp, ov_fp, ov_fn)
    ov_gt = sum(cat_total_gt.values())
    ov_ap, ov_bf1, ov_bp, ov_br, ov_bconf = compute_ap_and_best_f1(overall_records, ov_gt)

    per_cat = {}
    valid_aps = []
    valid_f1s = []
    valid_bf1s = []
    for cid in all_cat_ids:
        cname = cat_id_to_name[cid]
        st = cat_fixed[cid]
        p, r, f1 = calc_prf(st['tp'], st['fp'], st['fn'])
        ap, bf1, bp, br, bconf = compute_ap_and_best_f1(cat_records[cid], cat_total_gt[cid])
        per_cat[cname] = {
            'fixed_p': p, 'fixed_r': r, 'fixed_f1': f1,
            'ap': ap, 'best_f1': bf1, 'best_p': bp, 'best_r': br, 'best_conf': bconf,
        }
        if cat_total_gt[cid] > 0:
            valid_aps.append(ap)
            valid_f1s.append(f1)
            valid_bf1s.append(bf1)

    return {
        'overall': {
            'fixed_p': ov_p, 'fixed_r': ov_r, 'fixed_f1': ov_f1,
            'ap': ov_ap, 'best_f1': ov_bf1, 'best_p': ov_bp, 'best_r': ov_br, 'best_conf': ov_bconf,
        },
        'macro_avg': {
            'fixed_f1': float(np.mean(valid_f1s)) if valid_f1s else 0.0,
            'mAP': float(np.mean(valid_aps)) if valid_aps else 0.0,
            'best_f1': float(np.mean(valid_bf1s)) if valid_bf1s else 0.0,
        },
        'per_category': per_cat,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', type=str, required=True, help='GT JSON path')
    parser.add_argument('--det', type=str, required=True, help='Detection results JSON path')
    parser.add_argument('--conf', type=float, default=0.15, help='Fixed confidence threshold')
    parser.add_argument('--ious', type=float, nargs='+', default=[0.2, 0.5], help='List of IoU thresholds')
    args = parser.parse_args()

    for iou_t in args.ious:
        res = evaluate_satmtb_full(args.gt, args.det, iou_th=iou_t, conf_th=args.conf)
        print("\n" + "=" * 72)
        print(f"SatMTB-MOT Evaluation | IoU = {iou_t:.2f} | Fixed Conf = {args.conf:.2f}")
        print("=" * 72)
        for cname, m in res['per_category'].items():
            print(
                f"[{cname:<10s}] Fixed(P/R/F1): {m['fixed_p']*100:5.2f} / {m['fixed_r']*100:5.2f} / {m['fixed_f1']*100:5.2f} "
                f"| AP: {m['ap']*100:5.2f} | Best-F1: {m['best_f1']*100:5.2f} (@conf={m['best_conf']:.3f})"
            )
        ma = res['macro_avg']
        ov = res['overall']
        print("-" * 72)
        print(
            f"[Macro-Avg ] Fixed F1: {ma['fixed_f1']*100:5.2f} | mAP: {ma['mAP']*100:5.2f} | Best-F1: {ma['best_f1']*100:5.2f}"
        )
        print(
            f"[Overall   ] Fixed(P/R/F1): {ov['fixed_p']*100:5.2f} / {ov['fixed_r']*100:5.2f} / {ov['fixed_f1']*100:5.2f} "
            f"| AP: {ov['ap']*100:5.2f} | Best-F1: {ov['best_f1']*100:5.2f} (@conf={ov['best_conf']:.3f})"
        )