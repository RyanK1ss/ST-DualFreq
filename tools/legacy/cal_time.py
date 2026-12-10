
# Allow running this archived script from the repository root.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import torch
import time
import numpy as np
from thop import profile
from thop import clever_format

# 导入你现有的模型构建函数
from lib.models.stNet import get_det_net


def analyze_model_efficiency():
    # 可在此处手动修改设备编号（0,1,2...）
    DEVICE_ID = 0  # 改为你想要的GPU编号
    DEVICE = torch.device(f'cuda:{DEVICE_ID}' if torch.cuda.is_available() else 'cpu')

    # 如果使用CPU则跳过后续CUDA相关操作
    if DEVICE.type == 'cuda':
        # 检查设备是否存在
        if DEVICE_ID >= torch.cuda.device_count():
            raise RuntimeError(f"GPU {DEVICE_ID} 不存在，当前仅有 {torch.cuda.device_count()} 块GPU")
        torch.cuda.set_device(DEVICE)  # 设置当前设备

    MODEL_NAME = 'DSFNet_with_Static'

    # 严格对齐论文测试标准的输入参数
    BATCH_SIZE = 1
    CHANNELS = 3
    SEQ_LEN = 5
    HEIGHT = 1024
    WIDTH = 1024

    print(f"[{MODEL_NAME}] 正在初始化模型与输入张量...")
    heads = {'hm': 1, 'wh': 2, 'reg': 2}
    model = get_det_net(heads, MODEL_NAME).to(DEVICE)
    model.eval()

    dummy_input = torch.randn(BATCH_SIZE, CHANNELS, SEQ_LEN, HEIGHT, WIDTH).to(DEVICE)

    # 确保所有CUDA操作在正确的设备上进行
    with torch.cuda.device(DEVICE):
        # 重置显存峰值统计
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(DEVICE)

        # ---------------------------------------------------------
        # 1. GPU 预热与显存测算
        # ---------------------------------------------------------
        print("\n[1/3] 正在进行 GPU 预热并测算显存...")
        with torch.no_grad():
            for _ in range(50):
                _ = model(dummy_input)
        # 同步确保预热完成，然后读取显存峰值
        torch.cuda.synchronize(DEVICE)

        if torch.cuda.is_available():
            max_mem_mb = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
            print(f"峰值显存消耗 (Memory): {max_mem_mb:.2f} MB")

        # ---------------------------------------------------------
        # 2. 计算实际推理速度 (Event 计时器)
        # ---------------------------------------------------------
        print("\n[2/3] 正在测试 100 次迭代的平均推理速度...")
        iterations = 100
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        timings = np.zeros((iterations, 1))

        with torch.no_grad():
            for i in range(iterations):
                starter.record()
                _ = model(dummy_input)
                ender.record()
                torch.cuda.synchronize(DEVICE)
                curr_time = starter.elapsed_time(ender)
                timings[i] = curr_time

        avg_time_s = (np.sum(timings) / iterations) / 1000.0
        fps = 1.0 / avg_time_s

        print(f"单次推理时间 (Inference Time): {avg_time_s:.3f} s")
        print(f"理论吞吐量 (FPS): {fps:.2f} 帧/秒")

        # ---------------------------------------------------------
        # 3. 最后计算理论复杂度 (FLOPs 和 Params)
        # ---------------------------------------------------------
        print("\n[3/3] 正在计算 FLOPs 和 Params (可能需要几秒钟)...")
        with torch.no_grad():
            macs, params = profile(model, inputs=(dummy_input,), verbose=False)

        macs_str, params_str = clever_format([macs, params], "%.2f")
        print(f"理论计算量 (MACs/FLOPs): {macs_str}")
        print(f"模型参数量 (Params): {params_str}")


if __name__ == '__main__':
    try:
        analyze_model_efficiency()
    except RuntimeError as e:
        print(f"运行时错误: {e}")
    except Exception as e:
        print(f"未知错误: {e}")