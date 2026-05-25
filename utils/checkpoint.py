"""训练断点保存与恢复工具。

checkpoint 和普通模型权重文件不同：
- 普通权重通常只保存 model.state_dict()，只能恢复模型参数。
- checkpoint 会额外保存 optimizer、epoch、最佳指标、随机数状态等训练现场信息，
  因此可以从上一次完整保存的位置继续训练。
"""

import random
from pathlib import Path

import numpy as np
import torch


def _capture_rng_state():
    """记录当前随机数状态，让续训更接近一次连续训练。

    训练里有随机数据增强、DataLoader shuffle、随机初始化等操作。
    如果只恢复模型和优化器，不恢复随机数状态，续训仍然可以跑，
    但后续 batch 顺序和增强结果可能与不中断训练略有差异。
    """
    checkpoint = {
        # Python 标准库 random 的状态。
        "python_rng_state": random.getstate(),
        # NumPy 全局随机数状态。
        "numpy_rng_state": np.random.get_state(),
        # PyTorch CPU 随机数状态。注意它必须保持为 CPU ByteTensor。
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        # 所有 CUDA 设备的随机数状态，用于恢复 GPU 上的随机行为。
        checkpoint["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return checkpoint


def _restore_rng_state(checkpoint):
    """恢复 checkpoint 中的随机数状态。

    这里显式调用 .cpu() 是为了兼容 CUDA 训练场景：
    torch.set_rng_state() 只接受 CPU 上的 torch.ByteTensor。
    如果 torch.load 时把它映射到了 CUDA，就会触发 TypeError。
    """
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state_all" in checkpoint:
        torch.cuda.set_rng_state_all(
            [rng_state.cpu() for rng_state in checkpoint["cuda_rng_state_all"]]
        )


def save_checkpoint(
    path,
    model,
    optimizer,
    completed_epoch,
    best_val_f1,
    extra=None,
):
    """保存从下一个 epoch 继续训练所需的完整状态。

    Args:
        path: checkpoint 文件路径。
        model: 当前训练中的模型。
        optimizer: 当前优化器。Adam 这类优化器内部有动量/二阶矩估计，
            续训时必须一起恢复，否则虽然模型参数恢复了，优化器状态却断了。
        completed_epoch: 已经完整训练结束的 epoch 数。例如保存 3 表示下次从第 4 轮开始。
        best_val_f1: 历史最佳验证 F1，用于续训后继续正确维护 best_model.pth。
        extra: 可选的附加信息，例如模型名、类别数等，方便人工排查 checkpoint 来源。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        # 用“已完成 epoch 数”而不是“当前 epoch 下标”，续训逻辑更直观。
        "completed_epoch": completed_epoch,
        # 模型参数。
        "model_state_dict": model.state_dict(),
        # 优化器内部状态，包括学习率、动量、Adam 的一阶/二阶矩等。
        "optimizer_state_dict": optimizer.state_dict(),
        # 当前历史最佳指标。
        "best_val_f1": best_val_f1,
        # 其他不参与恢复计算、但方便追踪的信息。
        "extra": extra or {},
    }
    checkpoint.update(_capture_rng_state())

    # 先写临时文件，再替换正式 checkpoint。
    # 这样如果程序在保存中途被杀掉，不容易破坏上一份可用 checkpoint。
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(path, model, optimizer=None, device="cpu", restore_rng=True):
    """加载 checkpoint，并把训练状态恢复到 model/optimizer。

    checkpoint 统一先加载到 CPU：
    - CPU checkpoint 可以加载到 CUDA 模型；
    - CUDA checkpoint 也可以加载到 CPU 环境；
    - 随机数状态不会被错误映射到 CUDA，避免 torch.set_rng_state 报错。

    Args:
        path: checkpoint 文件路径。
        model: 已经创建好的模型结构，类别数和网络结构必须与 checkpoint 匹配。
        optimizer: 已经创建好的优化器；传入时会恢复优化器状态。
        device: 保留该参数是为了调用处语义清晰。当前实现会先读到 CPU，
            再由 PyTorch 在 load_state_dict 时把参数放到已有模型所在设备。
        restore_rng: 是否恢复随机数状态。一般训练续跑建议保持 True。

    Returns:
        dict: 包含 completed_epoch、best_val_f1、extra，供训练循环决定从哪一轮继续。
    """
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    # 只要 model 已经 .to(device)，CPU state_dict 也可以正确加载到该模型设备上。
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if restore_rng:
        _restore_rng_state(checkpoint)

    return {
        "completed_epoch": checkpoint.get("completed_epoch", 0),
        "best_val_f1": checkpoint.get("best_val_f1", 0.0),
        "extra": checkpoint.get("extra", {}),
    }
