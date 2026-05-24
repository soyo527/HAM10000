"""模型评估指标计算工具。

本文件包含 batch 级准确率计算，以及基于混淆矩阵的多分类指标计算。
训练和验证循环会调用这些函数生成 loss 之外的评估结果。
"""


def calculate_accuracy(outputs, labels):
    """计算一个 batch 的分类准确率。

    Args:
        outputs (torch.Tensor): 模型输出的 logits，形状通常为 [batch_size, num_classes]。
        labels (torch.Tensor): 真实标签下标，形状通常为 [batch_size]。

    Returns:
        float: 当前 batch 中预测正确样本数除以样本总数。
    """
    # argmax(dim=1) 取每个样本 logit 最大的类别作为预测类别。
    predictions = outputs.argmax(dim=1)
    correct = (predictions == labels).sum().item()
    total = labels.size(0)
    return correct / total


def calculate_metrics_from_confusion_matrix(confusion_matrix, eps=1e-8, metrics=None):
    """根据混淆矩阵计算多分类宏平均指标。

    混淆矩阵中，行表示真实类别，列表示预测类别。函数会先为每个类别计算
    TP、FP、FN、TN，再根据 metrics 参数返回指定指标。

    Args:
        confusion_matrix (torch.Tensor): 形状为 [num_classes, num_classes] 的混淆矩阵。
        eps (float): 防止除以 0 的极小值。
        metrics (list[str] | None): 需要计算的指标名称列表。

    Returns:
        dict: 指标名到指标值的映射，例如 {"precision": 0.8, "f1": 0.75}。
    """
    if metrics is None:
        metrics = []

    # 每个类别的真正例：真实是该类，预测也是该类。
    TP = confusion_matrix.diag()
    # 每个类别的假正例：真实不是该类，但预测成该类。
    FP = confusion_matrix.sum(dim=0) - TP
    # 每个类别的假负例：真实是该类，但预测成其他类。
    FN = confusion_matrix.sum(dim=1) - TP

    # 每个类别的真负例：既不是真实该类，也没有预测成该类。
    total = confusion_matrix.sum()
    TN = total - TP - FP - FN

    result = {}
    precision_per_class = None
    recall_per_class = None
    specificity_per_class = None

    if "precision" in metrics:
        precision_per_class = TP / (TP + FP + eps)
        result["precision"] = precision_per_class.mean().item()

    if "recall" in metrics:
        recall_per_class = TP / (TP + FN + eps)
        result["recall"] = recall_per_class.mean().item()

    if "f1" in metrics:
        if precision_per_class is None:
            precision_per_class = TP / (TP + FP + eps)
        if recall_per_class is None:
            recall_per_class = TP / (TP + FN + eps)
        f1_per_class = 2 * precision_per_class * recall_per_class / (
            precision_per_class + recall_per_class + eps
        )
        result["f1"] = f1_per_class.mean().item()

    if "specificity" in metrics:
        specificity_per_class = TN / (TN + FP + eps)
        result["specificity"] = specificity_per_class.mean().item()

    if "balanced_accuracy" in metrics:
        if recall_per_class is None:
            recall_per_class = TP / (TP + FN + eps)
        if specificity_per_class is None:
            specificity_per_class = TN / (TN + FP + eps)
        balanced_accuracy_per_class = (recall_per_class + specificity_per_class) / 2
        result["balanced_accuracy"] = balanced_accuracy_per_class.mean().item()

    return result
