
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

# ================= 配置区域 =================
# 1. 基础路径配置
DATA_DIR = './data_new/RsCarData/'
# 图片文件夹路径
IMG_ROOT_TEMPLATE = os.path.join(DATA_DIR, 'images/test1024/{}/img1/')
# 真实标签 XML 文件夹路径
GT_ROOT_TEMPLATE = os.path.join(DATA_DIR, 'labeleddata20230227/{}/img1/')

# 输出保存根路径 (所有结果将按模型分类存放在此目录下)
OUTPUT_DIR = './vis_separated_outputs/'

# 2. 评估阈值
CONF_THRESH = 0.3
IOU_THRESH = 0.2
VIDEOS = [2, 3, 5, 6, 8, 9, 10]

# 3. 参与对比的模型字典
MODELS_RESULTS_DIR = {
    'Ours': './multi-mat/Ours5-26_mat/',
    'CenterNet': './multi-mat/CenterNet7-23_mat/',  # 留作后续加入频域增强模型
    'DSFNet': './multi-mat/DSFNet61_mat/',  # 留作后续加入频域增强模型
    'MICPL': './multi-mat/MICPL6-22_mat/',  # 留作后续加入频域增强模型
    'STFNet': './multi-mat/STFNet610_mat/',  # 留作后续加入频域增强模型
    'DeepPro': './multi-mat/DeepPro_mat/',  # 留作后续加入频域增强模型
}


# ===========================================

def compute_iou(box1, box2):
    """计算两个框的 IoU"""
    xx1, yy1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    xx2, yy2 = min(box1[2], box2[2]), min(box1[3], box2[3])

    w, h = max(0.0, xx2 - xx1), max(0.0, yy2 - yy1)
    inter = w * h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0


def load_gt_from_xml(xml_path):
    """从 XML 加载真值 [x1, y1, x2, y2]"""
    if not os.path.exists(xml_path): return []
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
    """从 .mat 加载检测结果并过滤置信度"""
    if not os.path.exists(mat_path): return []
    try:
        data = sio.loadmat(mat_path)
        if 'A' not in data: return []
        dets = np.array(data['A'])
        if len(dets) == 0: return []

        valid_dets = dets[dets[:, -1] >= conf_thresh]
        valid_dets = valid_dets[valid_dets[:, -1].argsort()[::-1]]
        return valid_dets.tolist()
    except Exception as e:
        return []


def draw_gt_only(img, gt_boxes):
    """仅绘制 GT 图像 (全绿框，无文字)"""
    img_draw = img.copy()
    for gt in gt_boxes:
        cv2.rectangle(img_draw, (int(gt[0]), int(gt[1])), (int(gt[2]), int(gt[3])), (0, 255, 0), 2)
    return img_draw


def match_and_draw(img, gt_boxes, det_boxes):
    """匹配并绘制预测图 (绿TP, 蓝FN, 红FP，无文字)"""
    img_draw = img.copy()
    matched_gt = set()
    matched_det = set()

    # 1. 寻找 TP (绿色)
    for d_idx, det in enumerate(det_boxes):
        best_iou, best_g_idx = 0, -1
        for g_idx, gt in enumerate(gt_boxes):
            if g_idx in matched_gt: continue
            iou = compute_iou(det[:4], gt[:4])
            if iou > best_iou:
                best_iou, best_g_idx = iou, g_idx

        if best_iou >= IOU_THRESH:
            matched_gt.add(best_g_idx)
            matched_det.add(d_idx)
            # TP -> 绿框
            cv2.rectangle(img_draw, (int(det[0]), int(det[1])), (int(det[2]), int(det[3])), (0, 255, 0), 2)
        else:
            # 2. FP 错检 -> 红框
            cv2.rectangle(img_draw, (int(det[0]), int(det[1])), (int(det[2]), int(det[3])), (0, 0, 255), 2)

    # 3. FN 漏检 -> 蓝框
    for g_idx, gt in enumerate(gt_boxes):
        if g_idx not in matched_gt:
            cv2.rectangle(img_draw, (int(gt[0]), int(gt[1])), (int(gt[2]), int(gt[3])), (255, 0, 0), 2)

    return img_draw


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for vid in VIDEOS:
        vid_str = '%03d' % vid
        img_folder = IMG_ROOT_TEMPLATE.format(vid_str)
        gt_folder = GT_ROOT_TEMPLATE.format(vid_str)

        if not os.path.exists(img_folder):
            print(f"找不到图片文件夹: {img_folder}")
            continue

        # 预先为 GT 和各个模型在当前视频下建立输出子文件夹
        gt_out_dir = os.path.join(OUTPUT_DIR, 'GT', vid_str)
        os.makedirs(gt_out_dir, exist_ok=True)

        model_out_dirs = {}
        for model_name in MODELS_RESULTS_DIR.keys():
            m_dir = os.path.join(OUTPUT_DIR, model_name, vid_str)
            os.makedirs(m_dir, exist_ok=True)
            model_out_dirs[model_name] = m_dir

        img_files = sorted([f for f in os.listdir(img_folder) if f.endswith(('.jpg', '.png'))])
        print(f"Processing Video {vid_str} ...")

        for img_name in tqdm(img_files):
            base_name = os.path.splitext(img_name)[0]
            img_path = os.path.join(img_folder, img_name)
            img = cv2.imread(img_path)

            if img is None: continue

            # 加载真实框 GT
            gt_path = os.path.join(gt_folder, base_name + '.xml')
            gt_boxes = load_gt_from_xml(gt_path)

            # 1. 绘制并保存 GT 纯净图
            img_gt = draw_gt_only(img, gt_boxes)
            cv2.imwrite(os.path.join(gt_out_dir, img_name), img_gt)

            # 2. 依次加载各模型结果，绘制并保存
            for model_name, res_dir in MODELS_RESULTS_DIR.items():
                mat_path = os.path.join(res_dir, vid_str, base_name + '.mat')
                det_boxes = load_det_from_mat(mat_path, CONF_THRESH)

                img_model = match_and_draw(img, gt_boxes, det_boxes)
                cv2.imwrite(os.path.join(model_out_dirs[model_name], img_name), img_model)


if __name__ == "__main__":
    main()