"""数据预处理和数据划分工具。

本文件放置和数据准备直接相关的函数，包括图像增强/归一化流程，
以及训练集和验证集索引划分逻辑。
"""

import numpy as np
from torchvision import transforms

import configs


def get_transforms():
    """构建训练集和验证集使用的图像变换流程。

    训练集会加入随机水平翻转和随机旋转，以提升模型泛化能力；
    验证集只做确定性的缩放、张量转换和归一化，保证评估结果稳定。

    Returns:
        tuple: (train_transform, val_transform)，分别用于训练集和验证集。
    """
    train_transform = transforms.Compose(
        [
            # 将所有图片统一缩放到模型输入尺寸。
            transforms.Resize((configs.IMAGE_SIZE, configs.IMAGE_SIZE)),
            # 以 50% 概率水平翻转，模拟皮损在不同方向下的外观。
            transforms.RandomHorizontalFlip(p=0.5),
            # 小角度旋转图片，fill 用黑色填充旋转后空出的区域。
            transforms.RandomRotation(degrees=15, fill=(0, 0, 0)),
            # 将 PIL 图片转换为 PyTorch Tensor，像素范围变为 [0, 1]。
            transforms.ToTensor(),
            # 按 ImageNet 预训练模型习惯进行标准化。
            transforms.Normalize(mean=configs.MEAN, std=configs.STD),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((configs.IMAGE_SIZE, configs.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=configs.MEAN, std=configs.STD),
        ]
    )

    return train_transform, val_transform


def split_train_val_indices(num_samples, val_ratio, seed):
    """按照比例随机划分训练集和验证集索引。

    Args:
        num_samples (int): 样本总数。
        val_ratio (float): 验证集比例，例如 0.2 表示 20% 样本作为验证集。
        seed (int): 随机种子，用于保证每次划分结果一致。

    Returns:
        tuple: (train_indices, val_indices)，分别是训练集和验证集的样本索引列表。
    """
    # 先生成 0 到 num_samples - 1 的完整索引。
    indices = np.arange(num_samples)

    # 使用独立随机数生成器，避免影响全局随机状态。
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    # 根据比例计算验证集大小，并切分索引。
    val_size = int(num_samples * val_ratio)
    val_indices = indices[:val_size].tolist()
    train_indices = indices[val_size:].tolist()

    return train_indices, val_indices
