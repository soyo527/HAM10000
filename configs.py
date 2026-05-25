"""项目全局配置文件。

这个文件集中管理数据路径、训练超参数、模型参数、评估指标和运行设备。
其他脚本通过导入本文件，避免把路径和超参数散落在不同代码里。
"""

from pathlib import Path

import torch


# =========================
# 路径配置
# =========================
# 项目根目录：当前 configs.py 所在的文件夹。
BASE_DIR = Path(__file__).resolve().parent

# 数据目录以及原始图片目录。
DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = DATA_DIR / "image"

# 原始 HAM10000 元数据表，以及划分后生成的训练/验证、测试 CSV。
CSV = DATA_DIR / "HAM10000_metadata.csv"
TRAIN_VAL_CSV = DATA_DIR / "train_val.csv"
TEST_CSV = DATA_DIR / "test.csv"

# 输出目录：保存模型权重、标签映射等训练产物。
OUTPUT_DIR = BASE_DIR / "outputs"
BEST_MODEL_PATH = OUTPUT_DIR / "best_model.pth"
LABEL_MAPPING_PATH = OUTPUT_DIR / "label_mapping.json"
CHECKPOINT_PATH = OUTPUT_DIR / "latest_checkpoint.pth"
# 每轮训练/验证指标会保存到这个 JSON 文件，方便后续检查和画曲线。
TRAIN_HISTORY_PATH = OUTPUT_DIR / "train_history.json"


# =========================
# 图像预处理配置
# =========================
# 输入模型前统一缩放到 IMAGE_SIZE x IMAGE_SIZE。
IMAGE_SIZE = 224

# ImageNet 预训练模型常用的归一化均值和标准差。
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# =========================
# 训练超参数
# =========================
# 固定随机种子，方便复现实验结果。
SEED = 42

# 每个 batch 读取的图片数量。
BATCH_SIZE = 64

# 完整训练轮数。
NUM_EPOCHS = 50

# 是否从 CHECKPOINT_PATH 继续训练。为 True 时，如果 checkpoint 不存在会直接报错。
RESUME_FROM_CHECKPOINT = True

# Adam 优化器的学习率和权重衰减系数。
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0

# 从 train_val.csv 中继续划出验证集的比例。
VAL_RATIO = 0.2

# DataLoader 使用的子进程数量。
NUM_WORKERS = 2


# =========================
# 模型配置
# =========================
# 当前支持 resnet18 和 resnet50，具体实现见 model.py。
MODEL_NAME = "resnet50"

# 是否加载 torchvision 提供的 ImageNet 预训练权重。
PRETRAINED = True

# 是否冻结特征提取骨干网络。当前 model.py 中保留该参数，方便后续扩展。
FREEZE_BACKBONE = True


# =========================
# 数据集和调试配置
# =========================
# HAM10000 当前任务的类别数量。
NUM_CLASSES = 7

# 为 True 时，训练前展示一批增强后的图片，方便检查数据增强效果。
TEST = False


# =========================
# 指标配置
# =========================
# 训练阶段输出的指标。
TRAIN_METRICS = [
    "loss",
    "accuracy",
    "f1",
]

# 验证阶段输出的指标。
VAL_METRICS = [
    "loss",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
    "balanced_accuracy",
]


# =========================
# 设备配置
# =========================
# 如果有 CUDA，就优先使用 GPU；否则回退到 CPU。
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
