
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
# 图片根目录
IMG_ROOT = './data_new/RsCarData/images/test1024'

# 1. 真值路径 (XML 格式)
# GT_ROOT_TEMPLATE = './data/RsCarData/images/test1024/{}/xml_det/'
GT_ROOT_TEMPLATE = './data_new/RsCarData/labeleddata20230227/{}/img1/'

# 2. 模型结果路径 (支持 .mat)
MODEL_DIR = './weights/rsdata/DSFNet_with_Static/results/6-22_mat/'


# 输出保存路径
OUTPUT_DIR = './vis_result_mipcl/'
CONF_THRESH = 0.3  # 置信度阈值
IOU_THRESH = 0.05  # 匹配真值的 IOU 阈值 (卫星小目标通常设低一点)


# ===========================================

def compute_iou(box1, box2):
    """计算两个框的 IoU (x1, y1, x2, y2)"""
    xx1 = max(box1[0], box2[0])
    yy1 = max(box1[1], box2[1])
    xx2 = min(box1[2], box2[2])
    yy2 = min(box1[3], box2[3])

    w = max(0.0, xx2 - xx1)
    h = max(0.0, yy2 - yy1)
    inter = w * h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    if union <= 0: return 0
    return inter / union


def load_gt_from_xml(xml_path):
    """从 XML 加载真值 [x1, y1, x2, y2]"""
    if not os.path.exists(xml_path):
        return []
    tree = ET.parse(xml_path)
    root = tree.getroot()
    gt_boxes = []
    for obj in root.findall('object'):
        bbox = obj.find('bndbox')
        x1 = float(bbox.find('xmin').text)
        y1 = float(bbox.find('ymin').text)
        x2 = float(bbox.find('xmax').text)
        y2 = float(bbox.find('ymax').text)
        gt_boxes.append([x1, y1, x2, y2])
    return gt_boxes


def load_det_from_mat(mat_path, conf_thresh):
    """从 .mat 加载检测结果 [x1, y1, x2, y2, score]"""
    if not os.path.exists(mat_path):
        return []
    try:
        data = sio.loadmat(mat_path)
        if 'A' not in data: return []
        dets = data['A']  # 假设存储在 'A' 键中
        if len(dets) == 0: return []

        # 过滤置信度
        valid_dets = []
        for det in dets:
            if det[-1] >= conf_thresh:
                valid_dets.append(det[:5])  # 取前5位
        return valid_dets
    except Exception as e:
        print(f"Error loading mat: {mat_path}, {e}")
        return []


def draw_predictions(img, gt_boxes, det_boxes, title):
    """
    核心绘制逻辑：
    - 绿色: TP (Matched)
    - 蓝色: FN (Missed GT)
    - 红色: FP (False Alarm)
    """
    img_draw = img.copy()

    matched_gt = set()
    matched_det = set()

    # 对每个 GT 找最佳匹配的 Det
    for i, gt in enumerate(gt_boxes):
        best_iou = 0
        best_idx = -1
        for j, det in enumerate(det_boxes):
            if j in matched_det: continue
            iou = compute_iou(gt, det[:4])
            if iou > best_iou:
                best_iou = iou
                best_idx = j

        if best_iou > IOU_THRESH:
            matched_gt.add(i)
            matched_det.add(best_idx)
            # 绘制 TP (绿色) - 检测框
            det_rect = det_boxes[best_idx]
            cv2.rectangle(img_draw, (int(det_rect[0]), int(det_rect[1])),
                          (int(det_rect[2]), int(det_rect[3])), (0, 255, 0), 2)

    # 2. 绘制漏检 FN (蓝色) - GT 框
    for i, gt in enumerate(gt_boxes):
        if i not in matched_gt:
            cv2.rectangle(img_draw, (int(gt[0]), int(gt[1])),
                          (int(gt[2]), int(gt[3])), (255, 0, 0), 2)

    # 3. 绘制误报 FP (红色) - 检测框
    for j, det in enumerate(det_boxes):
        if j not in matched_det:
            cv2.rectangle(img_draw, (int(det[0]), int(det[1])),
                          (int(det[2]), int(det[3])), (0, 0, 255), 2)

    # 添加标题
    cv2.putText(img_draw, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return img_draw


def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # 获取所有视频序列文件夹
    video_folders = sorted(os.listdir(IMG_ROOT))

    for vid in video_folders:
        vid_root_path = os.path.join(IMG_ROOT, vid)
        if not os.path.isdir(vid_root_path): continue

        # 探测图片是否在 'img1' 子目录下
        img_path_search = vid_root_path
        if os.path.exists(os.path.join(vid_root_path, 'img1')):
            img_path_search = os.path.join(vid_root_path, 'img1')

        print(f"Processing Video: {vid} | Image Dir: {img_path_search}")

        # 结果保存路径
        save_vid_dir = os.path.join(OUTPUT_DIR, vid)
        if not os.path.exists(save_vid_dir):
            os.makedirs(save_vid_dir)

        # 遍历该文件夹下的所有图片
        img_files = sorted([f for f in os.listdir(img_path_search) if f.endswith('.jpg')])

        if len(img_files) == 0:
            print(f"警告: 在 {img_path_search} 下没有找到 .jpg 图片，跳过该视频。")
            continue

        for img_name in tqdm(img_files):
            img_full_path = os.path.join(img_path_search, img_name)
            base_name = os.path.splitext(img_name)[0]

            # 读取图片
            img = cv2.imread(img_full_path)
            if img is None:
                print(f"无法读取图片: {img_full_path}")
                continue

            # 1. 读取真值 GT (XML)
            gt_folder = GT_ROOT_TEMPLATE.format(vid)
            gt_path = os.path.join(gt_folder, base_name + '.xml')
            gt_boxes = load_gt_from_xml(gt_path)

            # 2. 读取单模型结果 (MAT)
            mat_path = os.path.join(MODEL_DIR, vid, base_name + '.mat')
            det_boxes = load_det_from_mat(mat_path, CONF_THRESH)

            # 3. 绘制单图结果
            vis_result = draw_predictions(img, gt_boxes, det_boxes)

            # 4. 直接保存单图，不再进行拼接
            cv2.imwrite(os.path.join(save_vid_dir, img_name), vis_result)


if __name__ == "__main__":
    main()
