"""训练日志和进度条工具。

本文件把 tqdm 进度条、训练指标表格和日志输出封装起来，避免训练脚本中
混入太多显示层面的代码。
"""

import sys

from tqdm import tqdm


def print_table(train_result, val_result, epoch, print_fn=print):
    """以表格形式打印单个 epoch 的训练和验证指标。

    Args:
        train_result (dict): 训练阶段指标结果，例如 {"loss": 0.5, "f1": 0.7}。
        val_result (dict): 验证阶段指标结果。
        epoch (int): 当前 epoch 下标，通常从 0 开始。
        print_fn (Callable): 实际输出函数，默认使用 print；训练时可传入 log_message。
    """
    # 指标 key 是代码内部字段名，展示名是控制台中更短的列名。
    metric_names = [
        ("loss", "Loss"),
        ("accuracy", "Acc"),
        ("precision", "Prec"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("specificity", "Spec"),
        ("balanced_accuracy", "BalAcc"),
    ]

    # 第一列固定展示 epoch，从 1 开始显示更符合训练日志习惯。
    columns = [("epoch", "Epoch", epoch + 1)]

    # 只展示 result 字典中实际包含的指标，方便通过 configs 控制输出内容。
    for key, name in metric_names:
        if key in train_result:
            columns.append((key, f"Train {name}", train_result[key]))

    for key, name in metric_names:
        if key in val_result:
            columns.append((key, f"Val {name}", val_result[key]))

    # 每列固定宽度，保证多轮日志对齐。
    header = "".join(f"{name:^12}" for _, name, _ in columns)
    row = "".join(
        f"{value:^12}" if key == "epoch" else f"{value:^12.4f}"
        for key, _, value in columns
    )

    print_fn(header)
    print_fn(row)


def make_progress_bar(data_loader, desc):
    """为 DataLoader 创建 tqdm 进度条。

    Args:
        data_loader (DataLoader): 训练或验证数据加载器。
        desc (str): 显示在进度条左侧的描述文本。

    Returns:
        tqdm: 包装后的可迭代对象。
    """
    return tqdm(
        data_loader,
        desc=desc,
        leave=False,
        dynamic_ncols=True,
        file=sys.stdout,
    )


def log_message(message):
    """在使用 tqdm 进度条时安全打印日志。

    Args:
        message (str): 需要输出到控制台的文本。
    """
    tqdm.write(message, file=sys.stdout)
