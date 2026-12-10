
# Allow running this archived script from the repository root.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import scipy.io as sio

# 1. 读取 DSFNet 原厂能跑通的 .mat
mat_ddd=sio.loadmat('./weights/rsdata/DSFNet_with_Static/results/6-22_mat/002/000001.mat')
mat_dsf = sio.loadmat('./weights/rsdata/DSFNet_with_Static/results/6-22_mat/002/000001.mat')['A']
print("DSFNet .mat Shape:", mat_dsf.shape)
print("DSFNet .mat 前2行数据:\n", mat_dsf[:2])
print("你文件里的所有变量名:", mat_ddd.keys())
print("-" * 50)
import scipy.io as sio

mat_data = sio.loadmat('E:/DeepPro-main/eval_results/DeepPro_mat/002/000001.mat')
print("你文件里的所有变量名:", mat_data.keys())

# 2. 读取你生成的 .mat
mat_mine = sio.loadmat('E:/DeepPro-main/eval_results/DeepPro_mat/002/000001.mat')['A']
print("你的 .mat Shape:", mat_mine.shape)
print("你的 .mat 前2行数据:\n", mat_mine[:2])