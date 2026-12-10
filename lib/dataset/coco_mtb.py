from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import pycocotools.coco as coco
from pycocotools.cocoeval import COCOeval
import numpy as np
import json
import os
from collections import defaultdict

import torch.utils.data as data
import torch
import cv2
import math

from lib.utils.image import get_affine_transform, affine_transform
from lib.utils.image import gaussian_radius, draw_umich_gaussian
from lib.utils.opts import opts
from lib.utils.aug_mtb import Augmentation

# ============================================================
# SatMTB dataset category definitions.
# Annotation files instances_SatMTB_{split}_3cate.json have 3 classes:
#   0: car, 1: airplane, 2: ship
# Use --selected_cats to pick a subset (e.g. --selected_cats car ship)
# ============================================================

ALL_CLASS_NAMES = ["car", "airplane", "ship"]
ALL_VALID_IDS   = [0, 1, 2]


class COCO(data.Dataset):
    """
    SatMTB satellite image multi-object detection dataset reader.

    Key design:
    - Multi-frame input format (same as rscardata): [C, SeqLen, H, W]
    - No tracking outputs (no pre_anns / dis / hm_seq)
    - Training: aspect-ratio-preserving resize + center zero-pad to fixed size (default 512x512)
    - Testing: keep original image size
    - Supports category subset selection via opt.selected_cats
    - ret dict structure matches rscardata
    """

    class_name = ALL_CLASS_NAMES
    _valid_ids = ALL_VALID_IDS
    num_classes = len(ALL_VALID_IDS)

    reg_offset = True
    dense_wh   = False

    mean = np.array([0.49965, 0.49965, 0.49965],
                    dtype=np.float32).reshape(1, 1, 3)
    std  = np.array([0.08255, 0.08255, 0.08255],
                    dtype=np.float32).reshape(1, 1, 3)
    def __init__(self, opt, split):
        super(COCO, self).__init__()

        self.opt   = opt
        self.split = split

        self.img_dir0 = opt.data_dir
        self.img_dir  = os.path.join(opt.data_dir, split, "")

        self.annot_path = os.path.join(
            self.img_dir0,
            "instances_SatMTB_{}_3cate.json".format(split)
        )

        self.down_ratio = opt.down_ratio
        self.max_objs   = opt.K
        self.seqLen     = opt.seqLen

        # (resize params removed - crop handled by DetectionCrop in augmentations.py)

        # ---- Sync category config (for multi-process safety) ----
        if hasattr(opt, "selected_cats") and opt.selected_cats:
            use_names = [c for c in opt.selected_cats if c in ALL_CLASS_NAMES]
        else:
            use_names = ALL_CLASS_NAMES

        if not use_names:
            raise ValueError("No valid selected categories; choose from {}".format(ALL_CLASS_NAMES))

        self.class_name  = use_names
        self._valid_ids  = [ALL_VALID_IDS[ALL_CLASS_NAMES.index(n)] for n in use_names]
        self.num_classes = len(self._valid_ids)
        self.cat_ids = {v: i for i, v in enumerate(self._valid_ids)}

        print("==> initializing SatMTB {} data.".format(split))
        print("    using classes: {} ({} classes)".format(self.class_name, self.num_classes))

        self.coco = coco.COCO(self.annot_path)

        # Only load images that contain at least one selected-category object
        if self._valid_ids:
            img_id_set = set()
            for cat_id in self._valid_ids:
                img_id_set.update(self.coco.getImgIds(catIds=[cat_id]))
            self.images = sorted(list(img_id_set))
        else:
            self.images = self.coco.getImgIds()

        self.num_samples = len(self.images)
        print("    loaded {} {} samples".format(split, self.num_samples))

        if split == "train":
            self.aug = Augmentation()
        else:
            self.aug = None
    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def _to_float(self, x):
        return float("{:.2f}".format(x))

    def _coco_box_to_bbox(self, box):
        """COCO [x, y, w, h] -> [x1, y1, x2, y2]"""
        bbox = np.array(
            [box[0], box[1], box[0] + box[2], box[1] + box[3]],
            dtype=np.float32
        )
        return bbox

    # ------------------------------------------------------------------
    # Evaluation methods (rscardata-compatible interface)
    # ------------------------------------------------------------------

    def convert_eval_format(self, all_bboxes):
        detections = []
        for image_id in all_bboxes:
            for cls_ind in all_bboxes[image_id]:
                category_id = self._valid_ids[cls_ind - 1]
                for bbox in all_bboxes[image_id][cls_ind]:
                    bbox[2] -= bbox[0]
                    bbox[3] -= bbox[1]
                    score    = bbox[4]
                    bbox_out = list(map(self._to_float, bbox[0:4]))
                    detection = {
                        "image_id":    int(image_id),
                        "category_id": int(category_id),
                        "bbox":        bbox_out,
                        "score":       float("{:.2f}".format(score))
                    }
                    detections.append(detection)
        return detections

    def __len__(self):
        return self.num_samples

    def save_results(self, results, save_dir, time_str):
        out_path = "{}/results_{}.json".format(save_dir, time_str)
        json.dump(self.convert_eval_format(results), open(out_path, "w"))
        print("results saved to", out_path)

    def run_eval(self, results, save_dir, time_str):
        self.save_results(results, save_dir, time_str)
        coco_dets  = self.coco.loadRes("{}/results_{}.json".format(save_dir, time_str))
        coco_eval  = COCOeval(self.coco, coco_dets, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        return coco_eval.stats, coco_eval.eval["precision"]

    def run_eval_just(self, save_dir, time_str, iouth):
        coco_dets  = self.coco.loadRes("{}/{}".format(save_dir, time_str))
        coco_eval  = COCOeval(self.coco, coco_dets, "bbox", iouth=iouth)
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        return coco_eval.stats, coco_eval.eval["precision"]
    # ------------------------------------------------------------------
    # Core data loading logic
    # ------------------------------------------------------------------

    def __getitem__(self, index):

        # ---- 1. Data lookup ----
        img_id    = self.images[index]
        file_name = self.coco.loadImgs(ids=[img_id])[0]["file_name"]

        ann_ids  = self.coco.getAnnIds(imgIds=[img_id])
        anns     = self.coco.loadAnns(ids=ann_ids)
        anns     = [a for a in anns if a["category_id"] in self.cat_ids]
        num_objs = min(len(anns), self.max_objs)

        # ---- 2. Multi-frame image reading ----
        seq_num = self.seqLen

        # Parse frame index and path prefix from file_name
        # e.g. "img/airplane/11/000006.png" -> idx=6, prefix="img/airplane/11/"
        imIdex  = int(file_name.split(".")[0].split("/")[-1])
        _file_parts = file_name.split("/")
        if len(_file_parts) >= 3 and len(_file_parts[-2]) == 1:
            _file_parts[-2] = "0" + _file_parts[-2]
        imf = "/".join(_file_parts[:-1]) + "/"
        _img_file_name = "/".join(_file_parts)
        del _file_parts
        imtype  = "." + file_name.split(".")[-1]

        im0 = cv2.imread(self.img_dir + _img_file_name)
        if im0 is None:
            # 标注的后缀可能和磁盘不匹配（如.jpg实际是.png）
            _base = _img_file_name.rsplit('.', 1)[0]
            _alt_ext = '.png' if _img_file_name.endswith('.jpg') else '.jpg'
            _alt_path = self.img_dir + _base + _alt_ext
            im0 = cv2.imread(_alt_path)
            if im0 is not None:
                _img_file_name = _base + _alt_ext
        assert im0 is not None, "Cannot read image: {}".format(self.img_dir + _img_file_name)

        img = np.zeros([im0.shape[0], im0.shape[1], 3, seq_num], dtype=np.float32)

        for ii in range(seq_num):
            imIndexNew = "%06d" % max(imIdex - ii, 1)
            imName     = imf + imIndexNew + imtype
            im = cv2.imread(self.img_dir + imName)
            if im is None:
                # 尝试另一种扩展名（标注可能有.jpg/.png不一致）
                _base = imName.rsplit('.', 1)[0]
                _alt_ext = '.png' if imtype == '.jpg' else '.jpg'
                imName2 = _base + _alt_ext
                im = cv2.imread(self.img_dir + imName2)
            if im is None:
                im = im0.copy()
            if ii == 0:
                imgOri = im.copy()
            inp_i = (im.astype(np.float32) / 255.)
            inp_i = (inp_i - self.mean) / self.std
            img[:, :, :, ii] = inp_i

        # ---- 3. Collect bboxes and class IDs ----
        bbox_tol   = []
        cls_id_tol = []
        for k in range(num_objs):
            ann = anns[k]
            bbox_tol.append(self._coco_box_to_bbox(ann["bbox"]))
            cls_id_tol.append(self.cat_ids[ann["category_id"]])

        # ---- 4. Data augmentation (training only) ----
        if self.aug is not None and num_objs > 0:
            bbox_tol   = np.array(bbox_tol)
            cls_id_tol = np.array(cls_id_tol)
            img, bbox_tol, cls_id_tol = self.aug(img, bbox_tol, cls_id_tol)
            bbox_tol   = bbox_tol.tolist()
            cls_id_tol = cls_id_tol.tolist()
            num_objs   = len(bbox_tol)

        # ---- 4.5 Align to 32-multiple for model stride compatibility ----
        h_aligned = img.shape[0] - img.shape[0] % 32
        w_aligned = img.shape[1] - img.shape[1] % 32
        if h_aligned != img.shape[0] or w_aligned != img.shape[1]:
            img = img[:h_aligned, :w_aligned, :, :]

        # ---- 5. Transpose to (C, Seq, H, W) ----
        inp = img.transpose(2, 3, 0, 1).astype(np.float32)

        # ---- 6. Construct detection targets (heatmap, wh, reg, ...) ----
        height = img.shape[0]
        width  = img.shape[1]
        c = np.array([width / 2., height / 2.], dtype=np.float32)
        s = max(height, width) * 1.0

        output_h     = height // self.down_ratio
        output_w     = width  // self.down_ratio
        trans_output = get_affine_transform(c, s, 0, [output_w, output_h])

        hm       = np.zeros((self.num_classes, output_h, output_w), dtype=np.float32)
        wh       = np.zeros((self.max_objs, 2), dtype=np.float32)
        reg      = np.zeros((self.max_objs, 2), dtype=np.float32)
        ind      = np.zeros((self.max_objs,), dtype=np.int64)
        reg_mask = np.zeros((self.max_objs,), dtype=np.uint8)

        gt_det = []
        for k in range(num_objs):
            bbox   = np.array(bbox_tol[k], dtype=np.float32)
            cls_id = int(cls_id_tol[k])

            bbox[:2] = affine_transform(bbox[:2], trans_output)
            bbox[2:] = affine_transform(bbox[2:], trans_output)

            h = np.clip(bbox[3] - bbox[1], 0, output_h - 1)
            w = np.clip(bbox[2] - bbox[0], 0, output_w - 1)

            if h > 0 and w > 0:
                radius = gaussian_radius((math.ceil(h), math.ceil(w)))
                radius = max(0, int(radius))

                ct = np.array(
                    [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2],
                    dtype=np.float32
                )
                ct[0]  = np.clip(ct[0], 0, output_w - 1)
                ct[1]  = np.clip(ct[1], 0, output_h - 1)
                ct_int = ct.astype(np.int32)

                draw_umich_gaussian(hm[cls_id], ct_int, radius)

                wh[k]       = 1. * w, 1. * h
                ind[k]      = ct_int[1] * output_w + ct_int[0]
                reg[k]      = ct - ct_int
                reg_mask[k] = 1

                gt_det.append([
                    ct[0] - w / 2, ct[1] - h / 2,
                    ct[0] + w / 2, ct[1] + h / 2,
                    1, cls_id
                ])

        # ---- 7. Pad bbox list to max_objs ----
        for kkk in range(num_objs, self.max_objs):
            bbox_tol.append([])

        # ---- 8. Build return dict ----
        ret = {
            "input":    inp,
            "hm":       hm,
            "reg_mask": reg_mask,
            "ind":      ind,
            "wh":       wh,
        }
        if self.split != "train":
            ret["imgOri"] = imgOri

        if self.reg_offset:
            ret.update({"reg": reg})

        ret["file_name"] = file_name

        return img_id, ret