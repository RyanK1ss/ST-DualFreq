
# Allow running this archived script from the repository root.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import json
import os
import cv2
import numpy as np
from pycocotools.coco import COCO
from tqdm import tqdm


def generate_masks_from_json(json_path, data_root):
    """
    直接读取给定的 JSON (train 或 test/val)，并在对应图片目录下生成镜像的 mask 文件夹
    """
    coco = COCO(json_path)
    img_ids = coco.getImgIds()
    print(f"正在处理 JSON [{json_path}]，共计 {len(img_ids)} 帧...")

    for img_id in tqdm(img_ids):
        img_info = coco.loadImgs(ids=[img_id])[0]
        file_name = img_info['file_name']  # 例如: "images/train/001/img1/000001.jpg"

        height = img_info.get('height', None)
        width = img_info.get('width', None)
        img_abs_path = os.path.join(data_root, file_name)

        if height is None or width is None:
            temp_img = cv2.imread(img_abs_path)
            if temp_img is None:
                print(f"警告：未找到图像 {img_abs_path}，已跳过")
                continue
            height, width = temp_img.shape[:2]

        # 解析路径结构：将 img1 替换为 mask1 (或 img 替换为 mask)
        parts = file_name.split('/')
        frame_name = os.path.splitext(parts[-1])[0] + '.png'  # 000001.png

        parent_dir = parts[-2]
        mask_parent_dir = parent_dir.replace('img', 'mask')

        # 组装 mask 的保存目录 (保持与原本 images/train/... 或 images/test/... 结构一致)
        dir_parts = parts[:-2] + [mask_parent_dir]
        mask_save_dir = os.path.join(data_root, *dir_parts)
        os.makedirs(mask_save_dir, exist_ok=True)

        mask_save_path = os.path.join(mask_save_dir, frame_name)

        # 绘制二值 Mask
        ann_ids = coco.getAnnIds(imgIds=[img_id])
        anns = coco.loadAnns(ids=ann_ids)
        mask = np.zeros((height, width), dtype=np.uint8)

        for ann in anns:
            x1, y1, w, h = map(int, ann['bbox'])
            # 实心填充矩形为 255
            cv2.rectangle(mask, (max(0, x1), max(0, y1)),
                          (min(width, x1 + w), min(height, y1 + h)), 255, -1)

        cv2.imwrite(mask_save_path, mask)

    print(" Mask 生成完成！")


if __name__ == '__main__':
    DATA_ROOT = './data_new/RsCarData'

    # 1. 生成 Train 的 Mask
    TRAIN_JSON = './data_new/RsCarData/annotations/train_mot.json'
    generate_masks_from_json(TRAIN_JSON, DATA_ROOT)

    # 2. 生成 Test/Val 的 Mask (如果有 test_mot.json 或 val_mot.json，解开下面两行即可)
    TEST_JSON = './data_new/RsCarData/annotations/test1024_mot.json'
    generate_masks_from_json(TEST_JSON, DATA_ROOT)