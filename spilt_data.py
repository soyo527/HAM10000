"""生成训练/验证和测试 CSV 的数据划分脚本。

本文件读取元数据表，检查图片文件是否存在，然后按 lesion 分组进行分层划分。
这样同一个 lesion 对应的多张图片不会同时出现在训练集和测试集中，能减少数据泄漏。

注意：文件名保留为项目原来的 spilt_data.py，没有重命名为 split_data.py。
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import configs


def load_metadata(metadata_csv):
    """读取元数据 CSV。

    Args:
        metadata_csv (str | pathlib.Path): 元数据文件路径。

    Returns:
        pandas.DataFrame: 原始元数据表。
    """
    df = pd.read_csv(metadata_csv)

    # 打印基本信息，方便确认读取的文件是否正确。
    print("原始 metadata 行数:", len(df))
    print("原始 metadata 列名:", df.columns.tolist())

    return df


def build_basic_dataframe(df, image_dir):
    """从元数据表构建项目训练所需的数据表。

    输入数据需要至少包含 image、label、lesion 三列：
    image 用于生成图片文件名，label 是分类标签，lesion 用于按病灶分组划分。

    Args:
        df (pandas.DataFrame): 原始元数据表。
        image_dir (str | pathlib.Path): 图片所在目录。

    Returns:
        tuple: (df, ldf)。df 是图片级数据表，ldf 是 lesion 级去重表。
    """
    image_dir = Path(image_dir)

    # 根据 image 列生成图片文件名，例如 ISIC_xxxxxxx -> ISIC_xxxxxxx.jpg。
    df["image"] = df["image"].astype(str) + ".jpg"

    # lesion 用于分组划分，统一转为字符串避免类型混乱。
    df["lesion"] = df["lesion"].astype(str)

    # 检查每张图片文件是否真的存在。
    df["image_path"] = df["image"].apply(lambda name: image_dir / name)
    df["exists"] = df["image_path"].apply(lambda path: path.exists())

    missing_count = (~df["exists"]).sum()
    print("找不到的图片数量:", missing_count)

    # 只保留真实存在的图片，避免训练时读取文件失败。
    df = df[df["exists"]].copy()

    # 训练 Dataset 需要 image 和 label；划分时还需要 lesion。
    df = df[["image", "label", "lesion"]]

    # 每个 lesion 只保留一行，用于按 lesion 做 train/test 划分。
    ldf = df[["lesion", "label"]].drop_duplicates(subset=["lesion"])

    print("有效数据行数:", len(df))
    print("类别分布:")
    print(df["label"].value_counts())

    return df, ldf


def split_dataset(df, ldf, test_ratio, seed):
    """按 lesion 分组并按类别分层划分训练验证集和测试集。

    Args:
        df (pandas.DataFrame): 图片级数据表，包含 image、label、lesion。
        ldf (pandas.DataFrame): lesion 级数据表，每个 lesion 只出现一次。
        test_ratio (float): 测试集 lesion 占比。
        seed (int): 随机种子，保证划分可复现。

    Returns:
        tuple: (train_val_images, test_images)，两者都只包含 image 和 label 两列。
    """
    print(ldf.head())

    # 先在 lesion 级别划分，stratify 保持各类别比例尽量一致。
    train_val_df, test_df = train_test_split(
        ldf,
        test_size=test_ratio,
        random_state=seed,
        stratify=ldf["label"],
    )

    # 再把 lesion 级划分结果映射回图片级数据。
    train_val_lesions = train_val_df["lesion"]
    test_lesions = test_df["lesion"]

    train_val_images = df[df["lesion"].isin(train_val_lesions)].copy()
    test_images = df[df["lesion"].isin(test_lesions)].copy()

    # 最终 CSV 只保留 Dataset 需要的两列。
    train_val_images = train_val_images[["image", "label"]]
    test_images = test_images[["image", "label"]]

    return train_val_images, test_images


def save_splits(train_val_df, test_df, output_dir):
    """保存划分后的 train_val.csv 和 test.csv。

    Args:
        train_val_df (pandas.DataFrame): 训练/验证数据表。
        test_df (pandas.DataFrame): 测试数据表。
        output_dir (str | pathlib.Path): CSV 输出目录。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train_val.csv"
    test_path = output_dir / "test.csv"

    train_val_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("保存完成:")
    print(train_path)
    print(test_path)


def print_split_info(train_val_df, test_df):
    """打印数据划分结果，方便人工检查类别分布。

    Args:
        train_val_df (pandas.DataFrame): 训练/验证数据表。
        test_df (pandas.DataFrame): 测试数据表。
    """
    print("\n数据集数量:")
    print("train_val:", len(train_val_df))
    print("test:", len(test_df))

    print("\ntrain_val 类别分布:")
    print(train_val_df["label"].value_counts())

    print("\ntest 类别分布:")
    print(test_df["label"].value_counts())


def main():
    """执行从元数据读取到 CSV 保存的完整划分流程。"""
    test_ratio = 0.1

    # 1. 读取 metadata。
    metadata_df = load_metadata(configs.CSV)

    # 2. 构造 image、label、lesion 格式的数据表。
    df, ldf = build_basic_dataframe(metadata_df, configs.IMAGE_DIR)

    # 3. 按 lesion 分组，并按 label 分层划分。
    train_val_df, test_df = split_dataset(
        df,
        ldf,
        test_ratio=test_ratio,
        seed=configs.SEED,
    )

    # 4. 保存划分结果 CSV。
    save_splits(train_val_df, test_df, configs.DATA_DIR)

    # 5. 打印检查信息。
    print_split_info(train_val_df, test_df)


if __name__ == "__main__":
    main()
