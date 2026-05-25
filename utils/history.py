"""训练历史 JSON 读写工具。

这个模块只负责一件事：把每个 epoch 的训练结果保存成结构稳定的 JSON 文件。
这样后续不管是人工检查，还是用 matplotlib / pandas 画曲线，都可以直接读取同一个文件。
"""

import json
from datetime import datetime
from pathlib import Path


def _to_json_value(value):
    """把常见训练指标转换成 JSON 能保存的普通 Python 类型。

    PyTorch / NumPy 里的标量有时不是 Python 原生 float 或 int。
    json.dump 不能直接处理这类对象，所以这里统一做一次轻量转换。
    """
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, dict):
        return {key: _to_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_value(item) for item in value]
    return value


def _atomic_write_json(path, data):
    """先写临时文件，再替换正式 JSON，降低中途退出导致文件损坏的概率。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")
    tmp_path.replace(path)


def create_history(metadata=None):
    """创建一个新的训练历史对象。

    Args:
        metadata: 本次训练的基本信息，比如模型名、学习率、batch size 等。

    Returns:
        dict: 可以继续追加 epoch 记录的历史对象。
    """
    return {
        "metadata": _to_json_value(metadata or {}),
        "epochs": [],
    }


def load_history(path, metadata=None):
    """读取已有历史文件；如果文件不存在，就创建一个新的历史对象。

    续训时通常会调用这个函数，这样新 epoch 的结果会接在旧记录后面。
    """
    path = Path(path)
    if not path.exists():
        return create_history(metadata=metadata)

    with path.open("r", encoding="utf-8") as file:
        history = json.load(file)

    history.setdefault("metadata", {})
    history.setdefault("epochs", [])

    if metadata:
        # 保留旧 metadata，同时用当前配置补充或覆盖关键信息。
        history["metadata"].update(_to_json_value(metadata))

    return history


def trim_history(history, completed_epoch):
    """把历史记录修剪到 checkpoint 已完成的 epoch。

    例如 checkpoint 记录 completed_epoch=3，就只保留 epoch<=3 的 JSON 记录。
    这样续训重新写第 4 轮时，不会留下重复或比 checkpoint 更新的旧记录。
    """
    history["epochs"] = [
        record for record in history.get("epochs", [])
        if record.get("epoch", 0) <= completed_epoch
    ]
    return history


def append_epoch_result(
    history,
    epoch,
    train_result,
    val_result,
    best_val_f1,
    learning_rate,
):
    """向历史对象追加一轮训练结果。

    Args:
        history: load_history 或 create_history 返回的历史对象。
        epoch: 当前 epoch 编号，使用从 1 开始的人类可读编号。
        train_result: train_one_epoch 返回的训练指标字典。
        val_result: validate 返回的验证指标字典。
        best_val_f1: 截止当前 epoch 的历史最佳验证 F1。
        learning_rate: 当前优化器学习率，后续画学习率曲线时会用到。
    """
    record = {
        "epoch": epoch,
        "train": _to_json_value(train_result),
        "val": _to_json_value(val_result),
        "best_val_f1": _to_json_value(best_val_f1),
        "learning_rate": _to_json_value(learning_rate),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }

    history.setdefault("epochs", []).append(record)
    return history


def save_history(path, history):
    """把完整训练历史保存到 JSON 文件。"""
    _atomic_write_json(path, _to_json_value(history))
