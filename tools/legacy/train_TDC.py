from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

# Allow running this archived script from the repository root.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import os

import torch
import torch.utils.data
from lib.utils.opts import opts
from lib.utils.logger import Logger
from datetime import datetime

from lib.models.stNet import get_det_net, load_model, save_model
from lib.dataset.coco_rsdata import COCO
# from lib.dataset.coco_icpr import COCO
from lib.Trainer.ctdet import CtdetTrainer


# =========================================================================
# 新增辅助函数：混合权重加载 & 骨干冻结
# =========================================================================

def load_mixed_weights(model, baseline_path, tdc_path):
    """
    混合加载策略：
    1. 从 Baseline (DSFNet_mat) 加载 2D 和 3D 分支
    2. 从 V2 (TDC2CR) 加载 TDC 分支
    """
    print(f"==> Starting Mixed Weight Loading...")
    model_state = model.state_dict()

    # --- 1. 加载 2D & 3D 权重 ---
    if os.path.isfile(baseline_path):
        print(f"    Loading Static(2D) & Dynamic(3D) from: {baseline_path}")
        checkpoint_base = torch.load(baseline_path, map_location='cpu')
        # 兼容包含 'state_dict' 键或直接是 dict 的情况
        state_dict_base = checkpoint_base['state_dict'] if 'state_dict' in checkpoint_base else checkpoint_base

        loaded_base = 0
        for k, v in state_dict_base.items():
            k = k.replace('module.', '')  # 去掉 DDP 前缀
            # 筛选条件：包含 base (2D), dla_up (2D上采样), base3d (3D)
            if ('base.' in k or 'dla_up.' in k or 'base3d.' in k) and k in model_state:
                if model_state[k].shape == v.shape:
                    model_state[k] = v
                    loaded_base += 1
        print(f"    -> Loaded {loaded_base} layers from Baseline.")
    else:
        print(f"    [Warning] Baseline path not found: {baseline_path}")

    # --- 2. 加载 TDC 权重 ---
    if os.path.isfile(tdc_path):
        print(f"    Loading Motion(TDC) from: {tdc_path}")
        checkpoint_tdc = torch.load(tdc_path, map_location='cpu')
        state_dict_tdc = checkpoint_tdc['state_dict'] if 'state_dict' in checkpoint_tdc else checkpoint_tdc

        loaded_tdc = 0
        for k, v in state_dict_tdc.items():
            k = k.replace('module.', '')
            # 筛选条件：只加载 TDC 分支
            if 'base_tdc.' in k and k in model_state:
                if model_state[k].shape == v.shape:
                    model_state[k] = v
                    loaded_tdc += 1
        print(f"    -> Loaded {loaded_tdc} layers from TDC V2.")
    else:
        print(f"    [Warning] TDC path not found: {tdc_path}")

    model.load_state_dict(model_state)
    print("==> Mixed Weight Loading Complete.")
    return model


def freeze_backbones(model):
    """
    冻结策略：
    冻结 2D, 3D, TDC 三大骨干，
    只训练：
    1. 预处理层 (pre_convs) -> 必须训练！因为它是新加的，且随机初始化的
    2. 融合层 (fusion_layers / TDCSTA)
    3. 头 (Heads)
    """
    print("==> Freezing Backbones (2D, 3D, TDC)...")

    modules_to_freeze = []

    # 冻结三大骨干
    if hasattr(model, 'base'): modules_to_freeze.append(model.base)
    if hasattr(model, 'dla_up'): modules_to_freeze.append(model.dla_up)
    if hasattr(model, 'base3d'): modules_to_freeze.append(model.base3d)
    if hasattr(model, 'base_tdc'): modules_to_freeze.append(model.base_tdc)

    # ❌ [删除或注释掉这行] 不要冻结 pre_convs！它是新的连接层，必须训练！
    # if hasattr(model, 'pre_convs'): modules_to_freeze.append(model.pre_convs)

    frozen_params = 0
    for module in modules_to_freeze:
        for param in module.parameters():
            param.requires_grad = False
            frozen_params += 1

    print(f"==> Frozen {frozen_params} parameters.")
    print("==> Training ONLY: Pre-convs, Fusion Layers (TDCSTA) & Heads.")


# =========================================================================

def main(opt):
    torch.manual_seed(opt.seed)

    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpus_str
    opt.device = torch.device('cuda' if opt.gpus[0] >= 0 else 'cpu')

    val_intervals = opt.val_intervals

    DataVal = COCO(opt, 'test')

    val_loader = torch.utils.data.DataLoader(
        DataVal,
        batch_size=1,
        shuffle=False,
        num_workers=opt.num_workers,
        pin_memory=True
    )

    DataTrain = COCO(opt, 'train')

    base_s = DataTrain.coco

    train_loader = torch.utils.data.DataLoader(
        DataTrain,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.num_workers,
        pin_memory=True,
        drop_last=True
    )

    print('Creating model...')
    head = {'hm': DataTrain.num_classes, 'wh': 2, 'reg': 2}
    model = get_det_net(head, opt.model_name)  # 建立模型

    print(opt.model_name)

    # =========================================================================
    # 修改点 1: 在初始化优化器之前，加载混合权重并冻结骨干
    # =========================================================================

    # 请在这里填入你实际的权重路径！！！
    # 建议直接用绝对路径，或者确保相对路径正确
    BASELINE_PATH = './checkpoints/DSFNet.pth'
    TDC_PATH = './checkpoints/model_bestTDC2CR.pth'

    # 只有当不是 Resume 模式（即没有指定 opt.load_model）时，才执行混合加载
    # 如果指定了 opt.load_model，说明你在继续训练这个三流网络，就用下面的 load_model 加载
    if opt.load_model == '':
        print("No resume model specified, initializing with Mixed Pre-trained Weights strategy...")
        model = load_mixed_weights(model, BASELINE_PATH, TDC_PATH)
        freeze_backbones(model)
    else:
        print(f"Resuming from {opt.load_model}, skipping mixed weight loading.")
        # 如果是 Resume，通常也需要保持冻结状态，除非你想解冻
        # 这里默认 Resume 也冻结，保证一致性
        freeze_backbones(model)

    # =========================================================================
    # 修改点 2: 优化器只训练 requires_grad=True 的参数
    # =========================================================================
    # 过滤掉被冻结的参数，这样优化器不会去更新它们，节省显存和计算
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.Adam(trainable_params, opt.lr)

    start_epoch = 0

    if (not os.path.exists(opt.save_dir)):
        os.mkdir(opt.save_dir)

    if (not os.path.exists(opt.save_results_dir)):
        os.mkdir(opt.save_results_dir)

    logger = Logger(opt)

    if opt.load_model != '':
        # 注意：这里的 load_model 可能会覆盖上面的冻结状态，所以上面在 else 里也加了 freeze
        model, optimizer, start_epoch = load_model(
            model, opt.load_model, optimizer, opt.resume, opt.lr, opt.lr_step)

        # 再次确保冻结（防止 load_model 内部重置了状态）
        freeze_backbones(model)

    trainer = CtdetTrainer(opt, model, optimizer)
    trainer.set_device(opt.gpus, opt.device)

    print('Starting training...')

    best = -1

    for epoch in range(start_epoch + 1, opt.num_epochs + 1):

        log_dict_train, _ = trainer.train(epoch, train_loader)

        logger.write('epoch: {} |'.format(epoch))

        save_model(os.path.join(opt.save_dir, 'model_last.pth'),
                   epoch, model, optimizer)

        for k, v in log_dict_train.items():
            logger.write('{} {:8f} | '.format(k, v))
        if val_intervals > 0 and epoch % val_intervals == 0:
            save_model(os.path.join(opt.save_dir, 'model_{}.pth'.format(epoch)),
                       epoch, model, optimizer)
            with torch.no_grad():
                log_dict_val, preds, stats = trainer.val(epoch, val_loader, base_s, DataVal)
            for k, v in log_dict_val.items():
                logger.write('{} {:8f} | '.format(k, v))
            logger.write('eval results: ')
            for k in stats.tolist():
                logger.write('{:8f} | '.format(k))
            if log_dict_val['ap50'] > best:
                best = log_dict_val['ap50']
                save_model(os.path.join(opt.save_dir, 'model_best.pth'),
                           epoch, model)
        else:
            save_model(os.path.join(opt.save_dir, 'model_last.pth'),
                       epoch, model, optimizer)
        logger.write('\n')
        if epoch in opt.lr_step:
            save_model(os.path.join(opt.save_dir, 'model_{}.pth'.format(epoch)),
                       epoch, model, optimizer)
            lr = opt.lr * (0.1 ** (opt.lr_step.index(epoch) + 1))
            print('Drop LR to', lr)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
    logger.close()


if __name__ == '__main__':
    opt = opts().parse()
    main(opt)