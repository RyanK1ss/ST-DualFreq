
# Allow running this archived script from the repository root.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import numpy as np
import scipy.io as sio
import os
import matplotlib.pyplot as plt
from lib.utils.utils_eval import eval_metric

if __name__ == '__main__':

    data_dir = './data_new/RsCarData/'

    # eval func
    eval_mode_metric = 'iou'
    # 距离阈值
    dis_th = [5]

    # 1. 释放完整的 iou 阈值数组 (20个采样点)
    iou_th = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95,
              1.0]

    # 置信度阈值
    conf_thresh = 0.3
    dataName = [3, 5, 2, 8, 10, 6, 9]

    # specify results path (你可以以字典形式配置多个模型，方便图例显示)
    # key 为模型名称 (如 'DSFNet', 'Ours'), value 为预测结果 mat 文件路径
    models_results_dir = {
        'Ours': './multi-mat/Ours5-26_mat/',
        'CenterNet': './multi-mat/CenterNet7-23_mat/',  # 留作后续加入频域增强模型
        'DSFNet': './multi-mat/DSFNet61_mat/',  # 留作后续加入频域增强模型
        'MICPL': './multi-mat/MICPL6-22_mat/',  # 留作后续加入频域增强模型
        'STFNet': './multi-mat/STFNet610_mat/',  # 留作后续加入频域增强模型
        'DeepPro': './multi-mat/DeepPro_mat/',  # 留作后续加入频域增强模型
    }

    methods_results = {}

    # 2. 用于存储画图数据的字典 {model_name: [f1_at_0.05, f1_at_0.1, ...]}
    plot_data_f1 = {model_name: [] for model_name in models_results_dir.keys()}

    for model_name, results_dir0 in models_results_dir.items():
        print(f"Evaluating Model: {model_name} | Path: {results_dir0}")

        txt_name = 'new_reuslts_%s_%.2f.txt' % (eval_mode_metric, conf_thresh)
        fid = open(results_dir0 + txt_name, 'w+')
        fid.write(results_dir0 + '(recall,precision,F1)\n')
        fid.write(eval_mode_metric + '\n')

        thres = iou_th
        thresh_results = {}

        for thre in thres:
            dis_th_cur = 5
            iou_th_cur = thre

            det_metric = eval_metric(dis_th=dis_th_cur, iou_th=iou_th_cur, eval_mode=eval_mode_metric)
            fid.write('conf_thresh=%.2f,thresh=%.2f\n' % (conf_thresh, thre))
            print('conf_thresh=%.2f,thresh=%.2f' % (conf_thresh, thre))

            results_temp = {}
            for datafolder in dataName:
                det_metric.reset()
                ANN_PATH = data_dir + 'labeleddata20230227/' + '%03d' % datafolder + '/img1/'
                results_dir = results_dir0 + '%03d/' % (datafolder)

                # start eval
                if not os.path.exists(ANN_PATH):
                    print(f"Warning: {ANN_PATH} does not exist.")
                    continue

                anno_dir = os.listdir(ANN_PATH)
                num_images = len(anno_dir)
                for index in range(num_images):
                    file_name = anno_dir[index]
                    # load gt
                    if not file_name.endswith('.xml'):
                        continue
                    annName = ANN_PATH + file_name
                    if not os.path.exists(annName):
                        continue
                    gt_t = det_metric.getGtFromXml(annName)

                    # load det
                    matname = results_dir + file_name.replace('.xml', '.mat')
                    if os.path.exists(matname):
                        det_ori = sio.loadmat(matname)['A']
                        det = np.array(det_ori)
                        score = det[:, -1]
                        inds = np.argsort(-score)
                        score = score[inds]
                        det = det[score > conf_thresh]
                    else:
                        det = np.empty([0, 4])
                    # eval
                    det_metric.update(gt_t, det)

                # get results
                result = det_metric.get_result()
                fid.write('&%.2f\t&%.2f\t&%.2f\n' % (result['recall'], result['prec'], result['f1']))
                # print('%s, evalmode=%s, thre=%0.2f, conf_th=%0.2f, re=%0.3f, prec=%0.3f, f1=%0.3f' % (
                # '%03d' % datafolder, eval_mode_metric, thre, conf_thresh, result['recall'], result['prec'], result['f1']))
                results_temp[datafolder] = result

            # avg results
            meatri = [[v['recall'], v['prec'], v['f1']] for k, v in results_temp.items()]
            meatri = np.array(meatri)
            avg_results = np.mean(meatri, 0)
            print('avg result for thresh=%.2f:  %s' % (thre, avg_results))

            fid.write('&%.2f\t&%.2f\t&%.2f\n' % (avg_results[0], avg_results[1], avg_results[2]))
            results_temp['avg'] = {
                'recall': avg_results[0],
                'prec': avg_results[1],
                'f1': avg_results[2],
            }
            thresh_results[thre] = results_temp

            # === 记录当前模型在当前阈值下的 F1 分数 ===
            current_f1 = avg_results[2]

            # 直接无条件转换为 0~1 的小数
            current_f1 = current_f1 / 100.0

            plot_data_f1[model_name].append(current_f1)

        methods_results[model_name] = thresh_results
        fid.close()

    # ==========================================
    # 3. 绘制 F1-score vs IoU Threshold 曲线图
    # ==========================================
    print("Evaluating finished. Generating Plot...")
    plt.figure(figsize=(8, 6))

    # 预设一些不同的标记样式，以便区分不同模型
    markers = ['-o', '-s', '-^', '-d', '-v']

    for idx, (model_name, f1_scores) in enumerate(plot_data_f1.items()):
        marker = markers[idx % len(markers)]
        plt.plot(iou_th, f1_scores, marker, label=model_name, linewidth=2, markersize=6)

    plt.title('F1-score curves under different IoU thresholds', fontsize=14)
    plt.xlabel('IoU Threshold', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)

    # 设置网格，参照论文格式
    plt.grid(True, linestyle='-', alpha=0.7)

    # 设置坐标轴范围
    plt.xlim(0.0, 1.05)
    plt.ylim(-0.05, 0.9)
    # --- 新增：强制设置 Y 轴刻度，步长为 0.1 ---
    plt.yticks(np.arange(0.0, 0.9, 0.1))
    plt.legend(loc='upper right', fontsize=11)

    # 保存与展示
    save_path = './f1_iou_curve.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved successfully to {save_path}")