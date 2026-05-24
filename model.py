"""模型构建与模型权重读写。

本文件负责创建图像分类模型，并提供保存/加载模型参数的工具函数。
当前支持 torchvision 中的 ResNet18 和 ResNet50，并会把最后的全连接层
替换成适合 HAM10000 类别数量的分类头。
"""

import os

import torch
from torch import nn
from torchvision import models


def get_model(num_classes, model_name="resnet50", pretrained=True, freeze_backbone=False):
    """根据模型名称创建图像分类模型。

    Args:
        num_classes (int): 输出类别数，也就是最后一层分类头的输出维度。
        model_name (str): 模型名称，目前支持 "resnet50" 和 "resnet18"。
        pretrained (bool): 是否加载 ImageNet 预训练权重。
        freeze_backbone (bool): 是否冻结骨干网络参数。当前保留该参数，方便后续扩展。

    Returns:
        torch.nn.Module: 已替换分类头的 PyTorch 模型。

    Raises:
        ValueError: 当 model_name 不在支持列表中时抛出。
    """
    # 统一转成小写，避免用户传入 "ResNet50" 这类大小写差异导致匹配失败。
    model_name = model_name.lower()

    if model_name == "resnet50":
        # pretrained=True 时使用 torchvision 推荐的默认预训练权重。
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)

        # ResNet 的最后一层是全连接层 fc，需要替换成当前任务的类别数。
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

        # 如果后续需要冻结骨干网络，可在这里启用 requires_grad 控制逻辑。
        # 当前项目保持原有行为，不主动冻结参数。
        return model

    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)

        # 替换 ResNet18 的分类头，让输出维度等于数据集类别数。
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

        return model

    raise ValueError(f"Unsupported model_name: {model_name}")


def save_model(model, save_path):
    """保存模型参数到指定路径。

    这里只保存 state_dict，也就是模型权重参数；再次加载时需要先创建相同结构
    的模型，再调用 load_model 载入权重。

    Args:
        model (torch.nn.Module): 需要保存参数的模型。
        save_path (str | pathlib.Path): 权重文件保存路径。
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)


def load_model(model, model_path, device):
    """把保存的权重加载到已经创建好的模型中。

    Args:
        model (torch.nn.Module): 已经创建好的模型结构。
        model_path (str | pathlib.Path): 权重文件路径。
        device (torch.device): 权重加载到的设备，CPU 或 CUDA。

    Returns:
        torch.nn.Module: 已载入权重的模型对象。
    """
    # map_location 确保即使权重在 GPU 上保存，也可以在 CPU 环境中加载。
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    return model


if __name__ == "__main__":
    # 简单自测：创建一个 ResNet18，并检查最后分类头和输出形状是否正确。
    model = get_model(176, model_name="resnet18", freeze_backbone=True)
    print(model.fc)

    # 打印仍然参与训练的参数名称，方便检查冻结策略是否生效。
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name)

    x = torch.randn(2, 3, 224, 224)
    y = model(x)

    print("input shape:", x.shape)
    print("output shape:", y.shape)
