"""数据可视化工具。

本文件主要用于展示数据增强后的训练图片，帮助检查 transform 是否符合预期，
例如图片大小、颜色归一化还原、标签对应关系是否正确。
"""

import numpy as np
import torch
import matplotlib.pyplot as plt

import configs


def show_augmented_images(dataset, num_images=100, seed=configs.SEED):
    """随机展示数据集中的若干张图片。

    函数会从数据集中随机抽样，反归一化后用 matplotlib 显示出来。
    适合在训练前人工检查数据增强和标签是否正常。

    Args:
        dataset (Dataset): 返回 (image, label) 的图像分类数据集。
        num_images (int): 最多展示多少张图片。
        seed (int): 抽样随机种子，保证展示样本可复现。

    Returns:
        matplotlib.figure.Figure: 创建出的图像窗口对象。
    """
    # 展示数量不能超过数据集实际长度。
    num_images = min(num_images, len(dataset))
    rng = np.random.default_rng(seed)
    sample_indices = rng.choice(len(dataset), size=num_images, replace=False)

    # 反归一化使用的均值和标准差，形状调整为 [C, 1, 1] 方便广播。
    mean = torch.tensor(configs.MEAN).view(3, 1, 1)
    std = torch.tensor(configs.STD).view(3, 1, 1)

    # 每行最多显示 5 张图，行数根据展示数量自动计算。
    cols = min(5, num_images)
    rows = int(np.ceil(num_images / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).reshape(rows, cols)

    for ax in axes.ravel():
        ax.axis("off")

    for ax, index in zip(axes.ravel(), sample_indices):
        image, label = dataset[int(index)]

        # 将 Normalize 后的 Tensor 还原到 [0, 1]，方便 matplotlib 正确显示颜色。
        image = (image * std + mean).clamp(0, 1)
        # matplotlib 需要 [H, W, C]，而 PyTorch Tensor 通常是 [C, H, W]。
        image = image.permute(1, 2, 0).cpu().numpy()

        ax.imshow(image)
        ax.set_title(dataset.idx_to_class[int(label)], fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.show()
    return fig
