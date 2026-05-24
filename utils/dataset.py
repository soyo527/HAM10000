"""HAM10000 图像分类数据集定义。

本文件把 CSV 中的图片文件名和标签转换成 PyTorch Dataset 可读取的格式。
训练/验证阶段返回 (image, label)，预测阶段返回 (image, image_name)。
"""

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

import configs


class ImageClassificationDataset(Dataset):
    """通用图像分类数据集。

    支持两种 CSV 格式：
    训练/验证 CSV 需要包含 image 和 label 两列；
    测试 CSV 至少需要包含 image 列，且可以没有 label。
    """

    def __init__(self, csv_file, image_dir, transform=None, class_to_idx=None, has_label=True, verbose=False):
        """初始化数据集并建立标签映射。

        Args:
            csv_file (str | pathlib.Path): CSV 文件路径。
            image_dir (str | pathlib.Path): 图片所在目录。
            transform (Callable | None): 图像预处理或数据增强函数。
            class_to_idx (dict | None): 已有的类别名到下标映射；验证集应复用训练集映射。
            has_label (bool): 当前 CSV 是否包含标签列。
            verbose (bool): 是否打印 CSV 预览和类别映射，便于调试。
        """
        # 保存初始化参数，后续 __getitem__ 会用到。
        self.csv_file = csv_file
        self.image_dir = image_dir
        self.transform = transform
        self.has_label = has_label

        # 读取 CSV。后续通过 iloc[index] 获取某一行样本。
        self.df = pd.read_csv(self.csv_file)
        if verbose:
            print(self.df.head())

        # 所有模式都必须包含 image 列，因为它用于定位图片文件。
        if "image" not in self.df.columns:
            raise ValueError(f"{self.csv_file} must contain an 'image' column.")

        # 训练和验证模式必须包含 label 列。
        if self.has_label and "label" not in self.df.columns:
            raise ValueError(f"{self.csv_file} must contain a 'label' column.")

        self.class_to_idx = class_to_idx
        self.idx_to_class = None

        if self.has_label:
            # 标签缺失会导致 CrossEntropyLoss 无法计算，所以提前报错。
            if self.df["label"].isnull().any():
                raise ValueError("The label column contains missing values.")

            # 统一转为字符串，避免数字标签和字符串标签混用导致映射不稳定。
            self.df["label"] = self.df["label"].astype(str)

            # 如果没有传入类别映射，就从当前 CSV 自动生成。
            if self.class_to_idx is None:
                class_names = sorted(self.df["label"].unique().tolist())
                self.class_to_idx = {
                    class_name: class_index
                    for class_index, class_name in enumerate(class_names)
                }

                if verbose:
                    print(self.class_to_idx)

            # 验证集复用训练集映射时，检查是否出现训练集未见过的类别。
            unknown_labels = sorted(set(self.df["label"]) - set(self.class_to_idx))
            if unknown_labels:
                raise ValueError(f"Found labels not in class_to_idx: {unknown_labels}")

            # 反向映射用于展示或预测结果解码。
            self.idx_to_class = {
                class_index: class_name
                for class_name, class_index in self.class_to_idx.items()
            }

    def __len__(self):
        """返回数据集中样本数量。

        Returns:
            int: CSV 中的行数，也就是可读取的样本数。
        """
        return len(self.df)

    def __getitem__(self, index):
        """根据索引读取一条样本。

        Args:
            index (int): 样本下标。

        Returns:
            tuple: 训练/验证时返回 (image, label)，预测时返回 (image, image_name)。
        """
        # 读取图片文件名，并拼接出完整路径。
        image_name = str(self.df.iloc[index]["image"])
        image_path = self.image_dir / image_name

        # 统一转成 RGB 三通道，避免灰度图或带透明通道图片造成输入维度不一致。
        image = Image.open(image_path).convert("RGB")

        # 按传入的 transform 做缩放、增强、归一化等处理。
        if self.transform is not None:
            image = self.transform(image)

        if self.has_label:
            # 把字符串标签转换成类别下标，并转为 CrossEntropyLoss 需要的 long 类型。
            label_name = self.df.iloc[index]["label"]
            label_index = self.class_to_idx[label_name]
            label = torch.tensor(label_index, dtype=torch.long)
            return image, label

        # 测试集没有标签，返回图片名以便后续生成提交文件。
        return image, image_name


if __name__ == "__main__":
    # 简单调试入口：读取训练 CSV 并打印前几行和类别映射。
    train_dataset = ImageClassificationDataset(
        csv_file=configs.TRAIN_VAL_CSV,
        image_dir=configs.IMAGE_DIR,
        has_label=True,
        verbose=True,
    )
