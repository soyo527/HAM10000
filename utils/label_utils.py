"""标签映射读写工具。

训练时会把字符串类别名映射为数字下标；预测时又需要把数字下标还原为
类别名。本文件负责把这两种映射关系保存到 JSON，并在预测阶段重新读取。
"""

import json
import os


def save_label_mapping(class_to_idx, save_path):
    """保存类别名到类别下标的映射关系。

    Args:
        class_to_idx (dict): 类别名到数字下标的映射，例如 {"mel": 0, "nv": 1}。
        save_path (str | pathlib.Path): JSON 文件保存路径。
    """
    # 确保输出目录存在，否则写文件会失败。
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # JSON 的 key 必须稳定可序列化，所以这里把数字下标转成字符串。
    idx_to_class = {
        str(class_index): class_name
        for class_name, class_index in class_to_idx.items()
    }

    mapping = {
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
    }

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)


def load_label_mapping(mapping_path):
    """从 JSON 文件中加载类别映射关系。

    Args:
        mapping_path (str | pathlib.Path): 由 save_label_mapping 保存的 JSON 路径。

    Returns:
        tuple: (class_to_idx, idx_to_class)，分别用于编码标签和解码预测结果。
    """
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    # 读取 JSON 后，类别下标可能是字符串，这里统一转回 int。
    class_to_idx = {
        class_name: int(class_index)
        for class_name, class_index in mapping["class_to_idx"].items()
    }
    idx_to_class = {
        int(class_index): class_name
        for class_index, class_name in mapping["idx_to_class"].items()
    }

    return class_to_idx, idx_to_class
