
# Allow running this archived script from the repository root.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import os
import cv2
import numpy as np
import scipy.io as sio
import xml.etree.ElementTree as ET
from tqdm import tqdm

# ================= 配置区域 (沿用 viz_pic.py) =================
DATA_DIR = './data_new/RsCarData/'
IMG_ROOT_TEMPLATE = os.path.join(DATA_DIR, 'images/test1024/{}/img1/')
GT_ROOT_TEMPLATE = os.path.join(DATA_DIR, 'labeleddata20230227/{}/img1/')

CONF_THRESH = 0.3
IOU_THRESH = 0.2
VIDEOS = [2, 3, 5, 6, 8, 9, 10]

MODELS_RESULTS_DIR = {
    'Ours': './multi-mat/Ours5-26_mat/',
    'CenterNet': './multi-mat/CenterNet7-23_mat/',
    'DSFNet': './multi-mat/DSFNet61_mat/',
    'MICPL': './multi-mat/MICPL6-22_mat/',
    'STFNet': './multi-mat/STFNet610_mat/',
    'DeepPro': './multi-mat/DeepPro_mat/',
}

# 分层阈值定义
TINY_AREA_THRESH = 36.0       # 极小目标面积阈值 (<= 36 px^2)
SLOW_DISP_THRESH = 1.5        # 慢速目标帧间位移阈值 (< 1.5 px)
MAX_VALID_DISP = 15.0         # 超过此位移视为新出现目标，不计入速度统计
DENSE_DIST_THRESH = 15.0      # 密集目标同帧最近邻中心距 (<= 15 px)
DIM_QUANTILE = 0.25           # 对比度最低的 25% 划为极暗弱目标
# =============================================================


def compute_iou(box1, box2):
    xx1, yy1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    xx2, yy2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def load_gt_from_xml(xml_path):
    if not os.path.exists(xml_path):
        return []
    tree = ET.parse(xml_path)
    gt_boxes = []
    for obj in tree.getroot().findall('object'):
        bbox = obj.find('bndbox')
        gt_boxes.append([
            float(bbox.find('xmin').text), float(bbox.find('ymin').text),
            float(bbox.find('xmax').text), float(bbox.find('ymax').text)
        ])
    return gt_boxes


def load_det_from_mat(mat_path, conf_thresh):
    if not os.path.exists(mat_path):
        return []
    try:
        data = sio.loadmat(mat_path)
        if 'A' not in data:
            return []
        dets = np.array(data['A'])
        if len(dets) == 0:
            return []
        valid_dets = dets[dets[:, -1] >= conf_thresh]
        valid_dets = valid_dets[valid_dets[:, -1].argsort()[::-1]]
        return valid_dets.tolist()
    except Exception:
        return []


def compute_local_contrast(gray_img, box, pad=5):
    """计算目标框与局部背景环的绝对灰度差"""
    h, w = gray_img.shape
    x1, y1, x2, y2 = int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, max(x1 + 1, x2)), min(h, max(y1 + 1, y2))

    obj_patch = gray_img[y1:y2, x1:x2]
    obj_mean = float(np.mean(obj_patch))

    bx1, by1 = max(0, x1 - pad), max(0, y1 - pad)
    bx2, by2 = min(w, x2 + pad), min(h, y2 + pad)
    bg_region = gray_img[by1:by2, bx1:bx2]

    # 排除目标框自身像素，只取外圈背景环
    bg_sum = float(np.sum(bg_region)) - float(np.sum(obj_patch))
    bg_cnt = bg_region.size - obj_patch.size
    if bg_cnt <= 0:
        return 0.0
    bg_mean = bg_sum / bg_cnt
    return abs(obj_mean - bg_mean)


def match_frame(gt_boxes, det_boxes, iou_thresh=0.2):
    """返回每个 GT 是否被召回的布尔列表，以及当前帧的 tp, fp, fn"""
    matched_gt = set()
    tp, fp = 0, 0
    for det in det_boxes:
        best_iou, best_g_idx = 0.0, -1
        for g_idx, gt in enumerate(gt_boxes):
            if g_idx in matched_gt:
                continue
            iou = compute_iou(det[:4], gt[:4])
            if iou > best_iou:
                best_iou, best_g_idx = iou, g_idx
        if best_iou >= iou_thresh:
            matched_gt.add(best_g_idx)
            tp += 1
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    gt_hit = [i in matched_gt for i in range(len(gt_boxes))]
    return gt_hit, tp, fp, fn


def calc_prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p * 100, r * 100, f1 * 100


def main():
    model_names = list(MODELS_RESULTS_DIR.keys())

    # 记录所有 GT 的物理属性与各模型命中情况
    # 每条记录: (contrast, area, disp, nn_dist, {model_name: hit_bool})
    gt_records = []

    # 场景级统计: overall, jitter(005+010), dense_seq(002)
    scene_stats = {
        m: {
            'all': [0, 0, 0],        # tp, fp, fn
            'jitter': [0, 0, 0],     # Video 005 & 010
            'v002': [0, 0, 0],       # Video 002 (高密度)
        }
        for m in model_names
    }

    for vid in VIDEOS:
        vid_str = '%03d' % vid
        img_folder = IMG_ROOT_TEMPLATE.format(vid_str)
        gt_folder = GT_ROOT_TEMPLATE.format(vid_str)
        if not os.path.exists(img_folder):
            print(f"[跳过] 找不到图片文件夹: {img_folder}")
            continue

        img_files = sorted([f for f in os.listdir(img_folder) if f.endswith(('.jpg', '.png'))])
        prev_centers = None

        for img_name in tqdm(img_files, desc=f"Video {vid_str}"):
            base_name = os.path.splitext(img_name)[0]
            img = cv2.imread(os.path.join(img_folder, img_name), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            gt_boxes = load_gt_from_xml(os.path.join(gt_folder, base_name + '.xml'))
            curr_centers = np.array([[(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0] for b in gt_boxes]) if gt_boxes else np.empty((0, 2))

            # 1. 计算当前帧每个 GT 的物理属性
            n_gt = len(gt_boxes)
            contrasts = [compute_local_contrast(img, b) for b in gt_boxes]
            areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in gt_boxes]

            # 帧间最近邻位移 (近似速度)
            disps = [-1.0] * n_gt
            if prev_centers is not None and len(prev_centers) > 0 and n_gt > 0:
                dist_mat = np.linalg.norm(curr_centers[:, None, :] - prev_centers[None, :, :], axis=-1)
                min_d = np.min(dist_mat, axis=1)
                for i in range(n_gt):
                    if min_d[i] <= MAX_VALID_DISP:
                        disps[i] = float(min_d[i])

            # 同帧最近邻中心距 (密集度)
            nn_dists = [999.0] * n_gt
            if n_gt > 1:
                self_dist = np.linalg.norm(curr_centers[:, None, :] - curr_centers[None, :, :], axis=-1)
                np.fill_diagonal(self_dist, 999.0)
                nn_dists = np.min(self_dist, axis=1).tolist()

            prev_centers = curr_centers

            # 2. 对每个模型做匹配
            frame_hits = {m: [] for m in model_names}
            for m, res_dir in MODELS_RESULTS_DIR.items():
                mat_path = os.path.join(res_dir, vid_str, base_name + '.mat')
                det_boxes = load_det_from_mat(mat_path, CONF_THRESH)
                gt_hit, tp, fp, fn = match_frame(gt_boxes, det_boxes, IOU_THRESH)
                frame_hits[m] = gt_hit

                scene_stats[m]['all'][0] += tp
                scene_stats[m]['all'][1] += fp
                scene_stats[m]['all'][2] += fn
                if vid in (5, 10):
                    scene_stats[m]['jitter'][0] += tp
                    scene_stats[m]['jitter'][1] += fp
                    scene_stats[m]['jitter'][2] += fn
                if vid == 2:
                    scene_stats[m]['v002'][0] += tp
                    scene_stats[m]['v002'][1] += fp
                    scene_stats[m]['v002'][2] += fn

            for i in range(n_gt):
                hit_dict = {m: frame_hits[m][i] for m in model_names}
                gt_records.append((contrasts[i], areas[i], disps[i], nn_dists[i], hit_dict))

    # 3. 确定全局低对比度分位阈值 (最低 25%)
    all_contrasts = np.array([r[0] for r in gt_records])
    dim_thresh = float(np.quantile(all_contrasts, DIM_QUANTILE))

    # 4. 统计各分层子集 Recall
    subsets = {
        f'Dim (Bottom 25%, ΔI≤{dim_thresh:.1f})': [r for r in gt_records if r[0] <= dim_thresh],
        f'Tiny (Area≤{int(TINY_AREA_THRESH)}px²)': [r for r in gt_records if r[1] <= TINY_AREA_THRESH],
        f'Slow (Disp<{SLOW_DISP_THRESH}px)': [r for r in gt_records if 0 <= r[2] < SLOW_DISP_THRESH],
        f'Dense (NN≤{int(DENSE_DIST_THRESH)}px)': [r for r in gt_records if r[3] <= DENSE_DIST_THRESH],
    }

    print("\n" + "=" * 90)
    print(f"目标级分层召回率对比 (Target-Level Stratified Recall, %) | IoU={IOU_THRESH}, Conf={CONF_THRESH}")
    print("=" * 90)
    header = f"{'Model':<12s} | " + " | ".join([f"{k:<24s}" for k in subsets.keys()])
    print(header)
    print("-" * len(header))
    for m in model_names:
        row_vals = []
        for k, recs in subsets.items():
            if len(recs) == 0:
                row_vals.append(f"{'N/A':<24s}")
            else:
                rec = sum(1 for r in recs if r[4][m]) / len(recs) * 100
                row_vals.append(f"{rec:6.2f}% (n={len(recs)})".ljust(24))
        print(f"{m:<12s} | " + " | ".join(row_vals))

    print("\n" + "=" * 90)
    print(f"场景级鲁棒性对比 (Scene-Level P / R / F1, %) | IoU={IOU_THRESH}, Conf={CONF_THRESH}")
    print("=" * 90)
    print(f"{'Model':<12s} | {'Overall (P / R / F1)':<24s} | {'Jitter V005+V010 (P/R/F1)':<26s} | {'Dense V002 (P/R/F1)':<24s}")
    print("-" * 90)
    for m in model_names:
        p1, r1, f1 = calc_prf(*scene_stats[m]['all'])
        p2, r2, f2 = calc_prf(*scene_stats[m]['jitter'])
        p3, r3, f3 = calc_prf(*scene_stats[m]['v002'])
        print(f"{m:<12s} | {p1:5.2f} / {r1:5.2f} / {f1:5.2f}      | {p2:5.2f} / {r2:5.2f} / {f2:5.2f}        | {p3:5.2f} / {r3:5.2f} / {f3:5.2f}")


if __name__ == '__main__':
    main()