from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

# Allow running this archived script from the repository root.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import os
import time
import cv2
import torch
import numpy as np
import scipy.io as scio
from progress.bar import Bar

from lib.utils.opts import opts
from lib.models.stNet import get_det_net, load_model
from lib.dataset.coco import COCO
from lib.external.nms import soft_nms
from lib.utils.decode import ctdet_decode
from lib.utils.post_process import ctdet_post_process

CONFIDENCE_thres = 0.3
COLORS = [(255, 0, 0)]
FONT = cv2.FONT_HERSHEY_SIMPLEX

# 统一的 mat 汇总根目录（与 eval/viz 脚本对齐）
MAT_ROOT_DIR = './mat-save'


def cv2_demo(frame, detections):
    det = []
    for i in range(detections.shape[0]):
        if detections[i, 4] >= CONFIDENCE_thres:
            pt = detections[i, :]
            cv2.rectangle(frame, (int(pt[0]) - 4, int(pt[1]) - 4), (int(pt[2]) + 4, int(pt[3]) + 4), COLORS[0], 2)
            cv2.putText(frame, f"{pt[4]:.2f}", (int(pt[0]), int(pt[1])), FONT, 1, (0, 255, 0), 1)
            det.append([int(pt[0]), int(pt[1]), int(pt[2]), int(pt[3]), detections[i, 4]])
    return frame, det


def process(model, image, return_time):
    with torch.no_grad():
        output = model(image)[-1]
        hm = output['hm'].sigmoid_()
        wh = output['wh']
        reg = output['reg']
        torch.cuda.synchronize()
        forward_time = time.time()
        dets = ctdet_decode(hm, wh, reg=reg)
    if return_time:
        return output, dets, forward_time
    else:
        return output, dets


def post_process(dets, meta, num_classes=1, scale=1):
    dets = dets.detach().cpu().numpy()
    dets = dets.reshape(1, -1, dets.shape[2])
    dets = ctdet_post_process(
        dets.copy(), [meta['c']], [meta['s']],
        meta['out_height'], meta['out_width'], num_classes)
    for j in range(1, num_classes + 1):
        dets[0][j] = np.array(dets[0][j], dtype=np.float32).reshape(-1, 5)
        dets[0][j][:, :4] /= scale
    return dets[0]


def pre_process(image, scale=1, down_ratio=1):
    height, width = image.shape[2:4]
    new_height = int(height * scale)
    new_width = int(width * scale)

    c = np.array([new_width / 2., new_height / 2.], dtype=np.float32)
    s = max(height, width) * 1.0
    out_height = height // down_ratio
    out_width = width // down_ratio

    meta = {
        'c': c,
        's': s,
        'out_height': out_height,
        'out_width': out_width
    }
    return meta


def merge_outputs(detections, num_classes, max_per_image):
    results = {}
    for j in range(1, num_classes + 1):
        results[j] = np.concatenate(
            [detection[j] for detection in detections], axis=0).astype(np.float32)
        soft_nms(results[j], Nt=0.5, method=2)

    scores = np.hstack([results[j][:, 4] for j in range(1, num_classes + 1)])
    if len(scores) > max_per_image:
        kth = len(scores) - max_per_image
        thresh = np.partition(scores, kth)[kth]
        for j in range(1, num_classes + 1):
            keep_inds = (results[j][:, 4] >= thresh)
            results[j] = results[j][keep_inds]
    return results


def parse_video_and_mat_name(file_path):
    """
    健壮提取视频文件夹名与 mat 文件名，兼容 Windows/Linux 路径：
    例如 '.../002/img1/000001.jpg' -> ('002', '000001.mat')
    例如 '.../002/000001.png'      -> ('002', '000001.mat')
    """
    norm_path = file_path.replace('\\', '/')
    parts = [p for p in norm_path.split('/') if p]
    base_name = os.path.splitext(parts[-1])[0]
    mat_name = base_name + '.mat'

    if len(parts) >= 3 and parts[-2].lower() == 'img1':
        video_folder = parts[-3]
    elif len(parts) >= 2:
        video_folder = parts[-2]
    else:
        video_folder = 'default_video'

    return video_folder, mat_name


def test(opt, split, modelPath, show_flag, results_name, saveMat=True):
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpus_str
    opt.device = torch.device('cuda' if opt.gpus[0] >= 0 else 'cpu')

    print(f"[Model] {opt.model_name} | [Weight] {modelPath}")

    dataset = COCO(opt, split)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1, shuffle=False, num_workers=1, pin_memory=True)

    model = get_det_net({'hm': dataset.num_classes, 'wh': 2, 'reg': 2}, opt.model_name)
    model = load_model(model, modelPath)
    model = model.cuda()
    model.eval()

    results = {}
    return_time = False
    scale = 1
    num_classes = dataset.num_classes
    max_per_image = opt.K

    # 统一规范的 mat 保存路径: ./multi-mat/<datasetname>/<model_name>_<weight_name>_mat/
    save_mat_path_upper = None
    if saveMat:
        mat_exp_folder = f"{opt.model_name}_{results_name}_mat"
        save_mat_path_upper = os.path.join(MAT_ROOT_DIR, opt.datasetname, mat_exp_folder)
        os.makedirs(save_mat_path_upper, exist_ok=True)
        print(f"[Mat Output Dir] {save_mat_path_upper}")

    num_iters = len(data_loader)
    bar = Bar('processing', max=num_iters)
    for ind, (img_id, pre_processed_images) in enumerate(data_loader):
        if ind > num_iters:
            break

        bar.suffix = '[{0}/{1}]|Tot: {total:} |ETA: {eta:} '.format(
            ind, num_iters, total=bar.elapsed_td, eta=bar.eta_td
        )

        detection = []
        meta = pre_process(pre_processed_images['input'], scale, opt.down_ratio)
        image = pre_processed_images['input'].cuda()
        img = pre_processed_images['imgOri'].squeeze().numpy()

        output, dets = process(model, image, return_time)
        dets = post_process(dets, meta, num_classes)
        detection.append(dets)
        ret = merge_outputs(detection, num_classes, max_per_image)

        if show_flag:
            frame, _ = cv2_demo(img, dets[1])
            cv2.imshow('frame', frame)
            cv2.waitKey(5)
            hm1 = output['hm'].squeeze(0).squeeze(0).cpu().detach().numpy()
            cv2.imshow('hm', hm1)
            cv2.waitKey(5)

        if saveMat:
            file_name = pre_processed_images['file_name'][0]
            video_folder_name, mat_name = parse_video_and_mat_name(file_name)
            save_mat_folder = os.path.join(save_mat_path_upper, video_folder_name)
            os.makedirs(save_mat_folder, exist_ok=True)

            matsaveName = os.path.join(save_mat_folder, mat_name)
            A = np.array(ret[1])
            scio.savemat(matsaveName, {'A': A})

        results[img_id.numpy().astype(np.int32)[0]] = ret
        bar.next()

    bar.finish()
    dataset.run_eval(results, opt.save_results_dir, results_name)

    print("\n" + "=" * 60)
    print(f"JSON Results Dir : {opt.save_results_dir}")
    if saveMat:
        print(f"MAT  Results Dir : {save_mat_path_upper}")
    print("=" * 60)


if __name__ == '__main__':
    opt = opts().parse()
    split = 'test'
    show_flag = False
    save_flag = True

    opt.save_dir = os.path.join(opt.save_dir, opt.datasetname, opt.model_name)
    opt.save_results_dir = os.path.join(opt.save_dir, 'results')
    os.makedirs(opt.save_results_dir, exist_ok=True)

    # 优先使用终端传入的 --load_model
    if not opt.load_model:
        raise ValueError("请通过终端参数 --load_model 指定待测试的权重路径！")
    modelPath = opt.load_model

    # 兼容 Windows 和 Linux 的权重文件名提取
    results_name = os.path.splitext(os.path.basename(modelPath))[0]

    test(opt, split, modelPath, show_flag, results_name, save_flag)