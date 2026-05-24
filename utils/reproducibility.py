"""实验复现相关工具。

本文件用于统一设置 Python、NumPy 和 PyTorch 的随机种子，让数据划分、
数据增强和模型训练在相同配置下尽量得到可重复的结果。
"""

import random

import numpy as np
import torch


def set_seed(seed):
    """固定项目中常用随机源的随机种子。

    Args:
        seed (int): 随机种子。相同 seed 通常会产生相同的数据划分和初始化结果。
    """
    # Python 标准库 random 的随机种子。
    random.seed(seed)
    # NumPy 随机种子。
    np.random.seed(seed)
    # PyTorch CPU 随机种子。
    torch.manual_seed(seed)
    # PyTorch 所有 CUDA 设备随机种子。
    torch.cuda.manual_seed_all(seed)

    # 使用确定性 cuDNN 算法，提升复现实验结果的稳定性。
    torch.backends.cudnn.deterministic = True
    # 关闭 cuDNN 自动寻找最快算法，避免不同运行间选择不同算法。
    torch.backends.cudnn.benchmark = False
