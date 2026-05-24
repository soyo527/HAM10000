"""训练和验证循环。

本文件封装单个 epoch 的训练逻辑和验证逻辑，让 train.py 专注于组织流程：
准备数据、创建模型、设置损失函数和优化器、保存最优模型。
"""

import torch

from utils.logging_utils import make_progress_bar
from utils.metrics import calculate_accuracy, calculate_metrics_from_confusion_matrix


def train_one_epoch(
    model,
    data_loader,
    criterion,
    optimizer,
    device,
    epoch=None,
    num_epochs=None,
    num_classes=None,
    metrics=None,
):
    """训练模型一个 epoch，并返回指定指标。

    Args:
        model (torch.nn.Module): 待训练的模型。
        data_loader (DataLoader): 训练集数据加载器。
        criterion (Callable): 损失函数，例如 nn.CrossEntropyLoss。
        optimizer (torch.optim.Optimizer): 优化器，例如 Adam。
        device (torch.device): 训练设备。
        epoch (int | None): 当前 epoch 编号，仅用于进度条显示。
        num_epochs (int | None): 总 epoch 数，仅用于进度条显示。
        num_classes (int): 类别数量，用于创建混淆矩阵。
        metrics (list[str] | None): 需要返回的指标名称列表。

    Returns:
        dict: 当前 epoch 的训练指标。
    """
    # 切换到训练模式，启用 Dropout、BatchNorm 的训练行为。
    model.train()

    total_loss = 0.0
    total_samples = 0
    total_correct = 0.0
    avg_loss = None
    avg_accuracy = None

    # 混淆矩阵用于累计整个 epoch 的分类结果。
    confusion_matrix = torch.zeros(num_classes, num_classes, device=device)

    for images, labels in make_progress_bar(data_loader, f"Train Epoch [{epoch}/{num_epochs}]"):
        images = images.to(device)
        labels = labels.to(device)

        # 前向传播得到每个类别的 logits。
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 标准反向传播流程：清梯度、反传、更新参数。
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 用 batch_size 加权累计 loss，保证最后的平均值按样本数计算。
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

        # 更新混淆矩阵：行是真实类别，列是预测类别。
        for true_label, pred_label in zip(labels, outputs.argmax(dim=1)):
            confusion_matrix[true_label, pred_label] += 1

        avg_loss = total_loss / total_samples
        avg_accuracy = total_correct / total_samples

    result = {}
    if metrics is None:
        metrics = []

    # 只返回用户在 configs 中要求的指标。
    if "loss" in metrics:
        result["loss"] = avg_loss
    if "accuracy" in metrics:
        result["accuracy"] = avg_accuracy

    result.update(calculate_metrics_from_confusion_matrix(confusion_matrix, metrics=metrics))

    return result


def validate(model, data_loader, criterion, device, epoch=None, num_epochs=None, num_classes=None, metrics=None):
    """在验证集上评估模型，并返回指定指标。

    Args:
        model (torch.nn.Module): 待评估的模型。
        data_loader (DataLoader): 验证集数据加载器。
        criterion (Callable): 损失函数。
        device (torch.device): 评估设备。
        epoch (int | None): 当前 epoch 编号，仅用于进度条显示。
        num_epochs (int | None): 总 epoch 数，仅用于进度条显示。
        num_classes (int): 类别数量，用于创建混淆矩阵。
        metrics (list[str] | None): 需要返回的指标名称列表。

    Returns:
        dict: 当前 epoch 的验证指标。
    """
    # 切换到评估模式，固定 Dropout、BatchNorm 行为。
    model.eval()

    total_loss = 0.0
    total_accuracy = 0.0
    total_samples = 0
    confusion_matrix = torch.zeros(num_classes, num_classes, device=device)

    # 验证阶段不需要梯度，关闭梯度能减少显存占用并加快速度。
    with torch.no_grad():
        for images, labels in make_progress_bar(data_loader, f"Val   Epoch [{epoch}/{num_epochs}]"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            accuracy = calculate_accuracy(outputs, labels)

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_accuracy += accuracy * batch_size
            total_samples += batch_size

            for true_label, pred_label in zip(labels, outputs.argmax(dim=1)):
                confusion_matrix[true_label, pred_label] += 1

    avg_loss = total_loss / total_samples
    avg_accuracy = total_accuracy / total_samples

    result = {}
    if metrics is None:
        metrics = []

    if "loss" in metrics:
        result["loss"] = avg_loss
    if "accuracy" in metrics:
        result["accuracy"] = avg_accuracy

    result.update(calculate_metrics_from_confusion_matrix(confusion_matrix, metrics=metrics))

    return result
