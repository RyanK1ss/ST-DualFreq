
# Allow running this archived script from the repository root.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import numpy as np
import scipy.io as sio
import os
import matplotlib.pyplot as plt
from lib.utils.utils_eval import eval_metric


def plot_curves(precisions, recalls, f1_scores, confs, save_dir, iou_th):
    """绘制并保存 P-R 曲线和 F1-Confidence 曲线"""
    # 1. 绘制 P-R 曲线
    plt.figure(figsize=(10, 6))
    plt.plot(recalls, precisions, marker='.', label=f'IoU={iou_th}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve (IoU={iou_th})')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(save_dir, f'PR_Curve_IoU_{iou_th}.png'))
    plt.close()

    # 2. 绘制 F1-Confidence 曲线 (这是你最需要的)
    plt.figure(figsize=(10, 6))
    plt.plot(confs, f1_scores, color='red', marker='o', label='F1 Score')
    plt.xlabel('Confidence Threshold')
    plt.ylabel('F1 Score')
    plt.title(f'F1 Score vs Confidence (IoU={iou_th})')
    plt.grid(True)

    # 标出最佳点
    best_idx = np.argmax(f1_scores)
    best_f1 = f1_scores[best_idx]
    best_conf = confs[best_idx]
    plt.annotate(f'Best F1: {best_f1:.3f}\n@ Conf: {best_conf:.2f}',
                 xy=(best_conf, best_f1),
                 xytext=(best_conf, best_f1 - 0.1),
                 arrowprops=dict(facecolor='black', shrink=0.05))

    plt.savefig(os.path.join(save_dir, f'F1_Conf_Curve_IoU_{iou_th}.png'))
    plt.close()


if __name__ == '__main__':
    # ================= 配置区域 =================
    eval_mode_metric = 'iou'
    dis_th = [5]
    iou_th_list = [0.05, 0.1, 0.2]  # IoU 阈值列表

    # 关键修改：不再是一个固定的数，而是一个范围
    conf_thresh_range = np.arange(0.05, 0.96, 0.05)

    dataName = [3, 5, 2, 8, 10, 6, 9]
    ANN_PATH0 = './data/RsCarData/images/test1024/'

    # results_dir_tol = [
    #     './weights/rsdata/DSFNet_with_Static/results/Staticb2_mat/',
    # ]
    results_dir_tol = [
        './weights/rsdata/DSFNet/results/nScor_mat/',
    ]
    # ===========================================



    for results_dir0 in results_dir_tol:
        print(f"Processing Model: {results_dir0}")

        # --- 步骤 1: 数据预加载 (缓存到内存，极大加速后续的多阈值评估) ---
        print("Pre-loading data into memory to speed up evaluation...")
        data_cache = {}  # 结构: {folder_id: {file_name: {'gt': gt, 'det': det_raw}}}

        # 只需要初始化一次 metric 用于读取 GT
        temp_metric = eval_metric(dis_th=5, iou_th=0.5, eval_mode='iou')

        for datafolder in dataName:
            data_cache[datafolder] = {}
            ANN_PATH = ANN_PATH0 + '%03d' % datafolder + '/xml_det/'
            results_dir = results_dir0 + '%03d/' % (datafolder)

            if not os.path.exists(ANN_PATH): continue

            anno_files = os.listdir(ANN_PATH)
            for file_name in anno_files:
                if not file_name.endswith('.xml'): continue

                # Load GT
                annName = ANN_PATH + file_name
                if not os.path.exists(annName): continue
                gt_t = temp_metric.getGtFromXml(annName)

                # Load Detection (Raw Data, NO filtering yet)
                matname = results_dir + file_name.replace('.xml', '.mat')
                if os.path.exists(matname):
                    det_ori = sio.loadmat(matname)['A']
                    det_raw = np.array(det_ori)
                    if len(det_raw) > 0:
                        # 确保是二维数组
                        if det_raw.ndim == 1: det_raw = det_raw[np.newaxis, :]
                    else:
                        det_raw = np.empty([0, 4])  # 假设格式是 x1,y1,x2,y2,score? 或者是 [0,5]
                else:
                    det_raw = np.empty([0, 5])  # 默认为空

                data_cache[datafolder][file_name] = {'gt': gt_t, 'det': det_raw}

        print("Data loaded. Starting Threshold Sweep...")

        # --- 步骤 2: 遍历 IoU 和 Confidence ---

        for iou_target in iou_th_list:
            # 设置评估参数
            if eval_mode_metric == 'dis':
                dis_th_cur = iou_target  # 这里逻辑沿用你之前的，虽然变量名有点混淆
                iou_th_cur = 0.05
            else:
                dis_th_cur = 5
                iou_th_cur = iou_target

            # 用于绘图的列表
            curve_prec = []
            curve_rec = []
            curve_f1 = []

            # 创建结果文件
            txt_name = f'eval_result_IoU_{iou_target}.txt'
            fid = open(os.path.join(results_dir0, txt_name), 'w+')
            fid.write('Conf_Thresh\tRecall\tPrecision\tF1\n')

            print(f"\n--- Evaluating IoU Threshold: {iou_target} ---")

            # 遍历置信度阈值 (这是解决你困惑的核心)
            for conf in conf_thresh_range:
                # 初始化评估器
                det_metric = eval_metric(dis_th=dis_th_cur, iou_th=iou_th_cur, eval_mode=eval_mode_metric)

                # 遍历所有数据 (从内存缓存读取)
                results_temp = []  # 存储每个文件夹的结果

                for datafolder in dataName:
                    det_metric.reset()  # 每个文件夹重置一次，或者是全部重置？通常是reset accumulators
                    # 注意：如果 eval_metric 是累积型的，需要在处理所有图片前 reset 一次
                    # 如果它是按文件夹统计的，那现在的逻辑是对的。
                    # 这里假设 eval_metric 内部有 accumulator

                    folder_data = data_cache.get(datafolder, {})

                    for fname, data_item in folder_data.items():
                        gt = data_item['gt']
                        det_raw = data_item['det']

                        # 动态过滤置信度
                        if len(det_raw) > 0:
                            # 假设最后一列是分数 score = det[:,-1]
                            # 如果你的mat文件格式不同，请在这里修改
                            try:
                                scores = det_raw[:, -1]
                                inds = np.argsort(-scores)
                                det_sorted = det_raw[inds]
                                # 核心过滤：
                                det_filtered = det_sorted[det_sorted[:, -1] > conf]
                                # 去掉分数只留坐标用于评估 (根据 eval_metric 的要求调整)
                                # 如果 eval_metric 需要分数，就传 det_filtered
                                # 如果只需要坐标，传 det_filtered[:, 0:4]
                                # 这里沿用你原来的：det = det[score>conf_thresh]
                                det_final = det_filtered
                            except:
                                det_final = np.empty([0, 4])
                        else:
                            det_final = np.empty([0, 4])

                        det_metric.update(gt, det_final)

                    # 这一层循环结束是一个文件夹
                    # 但为了算全局的 AP/F1，通常应该把所有图片都 update 完再 get_result
                    # 如果你的库支持全局统计，这里应该只 update。
                    # 为了兼容你原来的逻辑（按文件夹平均），我们先算出这个文件夹的

                    res = det_metric.get_result()
                    results_temp.append([res['recall'], res['prec'], res['f1']])

                # 计算所有文件夹的平均值 (Global Average at this Conf Threshold)
                results_np = np.array(results_temp)
                avg_res = np.mean(results_np, axis=0)  # [mean_R, mean_P, mean_F1]

                curve_rec.append(avg_res[0])
                curve_prec.append(avg_res[1])
                curve_f1.append(avg_res[2])

                log_str = f'Conf={conf:.2f} | Recall={avg_res[0]:.3f} | Prec={avg_res[1]:.3f} | F1={avg_res[2]:.3f}'
                print(log_str)
                fid.write(f'{conf:.2f}\t{avg_res[0]:.3f}\t{avg_res[1]:.3f}\t{avg_res[2]:.3f}\n')

            fid.close()

            # --- 步骤 3: 绘制并保存曲线 ---
            plot_curves(curve_prec, curve_rec, curve_f1, conf_thresh_range, results_dir0, iou_target)

            # --- 步骤 4: 报告最佳结果 ---
            best_idx = np.argmax(curve_f1)
            print(
                f"\n[Result] Best F1 for IoU {iou_target}: {curve_f1[best_idx]:.4f} at Confidence Threshold {conf_thresh_range[best_idx]:.2f}")
            print(f"Check plots in: {results_dir0}\n")