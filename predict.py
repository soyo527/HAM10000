"""模型预测入口脚本。

运行本文件会加载训练阶段保存的最佳模型和标签映射，对测试 CSV 中的图片
逐批预测类别，并把结果保存为提交文件。
"""

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

import configs
from utils.dataset import ImageClassificationDataset
from utils.label_utils import load_label_mapping
from model import get_model, load_model


def get_test_transform():
    """构建测试集图像预处理流程。

    测试阶段不做随机增强，只做和验证集一致的缩放、转 Tensor 和归一化，
    这样可以保证同一张图片每次预测结果稳定。

    Returns:
        torchvision.transforms.Compose: 测试图片预处理流水线。
    """
    return transforms.Compose(
        [
            transforms.Resize((configs.IMAGE_SIZE, configs.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=configs.MEAN, std=configs.STD),
        ]
    )


def main():
    """加载模型并对测试集生成预测结果。"""
    # 确保输出目录存在，预测结果会写入该目录。
    configs.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(configs.DEVICE)
    print(f"Using device: {device}")

    # 读取训练时保存的标签映射，用于确定类别数并解码预测下标。
    class_to_idx, idx_to_class = load_label_mapping(configs.LABEL_MAPPING_PATH)
    num_classes = len(class_to_idx)

    # 预测时先创建同样结构的模型，再加载训练好的权重。
    model = get_model(
        num_classes=num_classes,
        model_name=configs.MODEL_NAME,
        pretrained=False,
    )
    model = load_model(model, configs.BEST_MODEL_PATH, device)
    model = model.to(device)
    model.eval()

    # 测试集没有标签，因此 has_label=False，Dataset 会返回图片和文件名。
    test_dataset = ImageClassificationDataset(
        csv_file=configs.TEST_CSV,
        image_dir=configs.IMAGE_DIR,
        transform=get_test_transform(),
        has_label=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=configs.BATCH_SIZE,
        shuffle=False,
        num_workers=configs.NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    results = []

    # 预测阶段不需要梯度，关闭梯度可以减少显存占用并提升速度。
    with torch.no_grad():
        for images, image_names in test_loader:
            images = images.to(device)

            # outputs 的形状为 [batch_size, num_classes]，每行表示一张图片的类别 logits。
            outputs = model(images)
            predicted_indices = outputs.argmax(dim=1).cpu().tolist()

            # 把类别下标还原成原始类别名。
            predicted_labels = [
                idx_to_class[predicted_index]
                for predicted_index in predicted_indices
            ]

            # 保存每张图片对应的预测标签，后续写入 CSV。
            for image_name, predicted_label in zip(image_names, predicted_labels):
                results.append(
                    {
                        "image": image_name,
                        "label": predicted_label,
                    }
                )

    submission = pd.DataFrame(results, columns=["image", "label"])
    submission.to_csv(configs.SUBMISSION_PATH, index=False)

    print(f"Saved submission to: {configs.SUBMISSION_PATH}")


if __name__ == "__main__":
    main()
