"""模型训练入口脚本。

运行本文件会完成一次完整训练流程：设置随机种子、读取数据、划分训练/验证集、
创建模型、训练多个 epoch、在验证集上评估，并保存验证 F1 最好的模型权重。
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

import configs
from utils.data_utils import get_transforms, split_train_val_indices
from utils.dataset import ImageClassificationDataset
from utils.label_utils import save_label_mapping
from utils.logging_utils import log_message, print_table
from model import get_model, save_model
from utils.reproducibility import set_seed
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.history import (
    append_epoch_result,
    create_history,
    load_history,
    save_history,
    trim_history,
)
from utils.train_utils import train_one_epoch, validate
from utils.visualization import show_augmented_images


def main():
    """组织并执行完整训练流程。"""
    # 固定随机种子，尽量保证数据划分和训练过程可复现。
    set_seed(configs.SEED)

    # 确保输出目录存在，用于保存模型权重和标签映射。
    configs.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 根据 configs.DEVICE 选择 CPU 或 GPU。
    device = torch.device(configs.DEVICE)
    log_message(f"Using device: {device}")

    # 构建训练和验证使用的图像预处理流程。
    train_transform, val_transform = get_transforms()

    # 读取完整训练数据。训练集使用带随机增强的 transform。
    train_full_dataset = ImageClassificationDataset(
        csv_file=configs.TRAIN_VAL_CSV,
        image_dir=configs.IMAGE_DIR,
        transform=train_transform,
        has_label=True,
    )

    # 调试模式下展示增强后的图片，方便人工检查数据是否正常。
    if configs.TEST:
        show_augmented_images(dataset=train_full_dataset)

    # 从训练数据中获取类别映射和类别数量。
    class_to_idx = train_full_dataset.class_to_idx
    num_classes = len(class_to_idx)

    # 如果配置中写死了类别数量，则检查它和 CSV 中实际类别数是否一致。
    if configs.NUM_CLASSES is not None and configs.NUM_CLASSES != num_classes:
        raise ValueError(
            f"configs.NUM_CLASSES={configs.NUM_CLASSES}, but train.csv has {num_classes} classes."
        )

    # 保存标签映射，预测脚本需要用它把模型输出下标还原成类别名。
    save_label_mapping(class_to_idx, configs.LABEL_MAPPING_PATH)

    # 验证集使用确定性的 transform，并复用训练集类别映射。
    val_full_dataset = ImageClassificationDataset(
        csv_file=configs.TRAIN_VAL_CSV,
        image_dir=configs.IMAGE_DIR,
        transform=val_transform,
        class_to_idx=class_to_idx,
        has_label=True,
    )

    # 从同一个 train_val.csv 中划分训练和验证索引。
    train_indices, val_indices = split_train_val_indices(
        num_samples=len(train_full_dataset),
        val_ratio=configs.VAL_RATIO,
        seed=configs.SEED,
    )

    # Subset 根据索引从完整数据集中取出训练子集和验证子集。
    train_dataset = Subset(train_full_dataset, train_indices)
    val_dataset = Subset(val_full_dataset, val_indices)

    # DataLoader 负责按 batch 读取数据，并在训练集上打乱样本顺序。
    train_loader = DataLoader(
        train_dataset,
        batch_size=configs.BATCH_SIZE,
        shuffle=True,
        num_workers=configs.NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=configs.BATCH_SIZE,
        shuffle=False,
        num_workers=configs.NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    # 创建模型并移动到指定设备。
    model = get_model(
        num_classes=num_classes,
        model_name=configs.MODEL_NAME,
        pretrained=configs.PRETRAINED,
        freeze_backbone=configs.FREEZE_BACKBONE,
    )
    model = model.to(device)

    # 多分类任务使用交叉熵损失；优化器使用 Adam。
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=configs.LEARNING_RATE,
        weight_decay=configs.WEIGHT_DECAY,
    )

    # 用验证集 F1 选择最佳模型。
    best_val_f1 = 0.0
    start_epoch = 0

    log_message(
        f"Resume enabled: {configs.RESUME_FROM_CHECKPOINT}; "
        f"checkpoint path: {configs.CHECKPOINT_PATH}; "
        f"exists: {configs.CHECKPOINT_PATH.exists()}"
    )

    # 训练历史 JSON 的元信息只保存和本次实验配置直接相关的内容。
    # 真正每轮变化的 loss、accuracy、F1 等指标，会在每个 epoch 结束后追加到 epochs 列表。
    history_metadata = {
        "model_name": configs.MODEL_NAME,
        "num_classes": num_classes,
        "batch_size": configs.BATCH_SIZE,
        "num_epochs": configs.NUM_EPOCHS,
        "learning_rate": configs.LEARNING_RATE,
        "weight_decay": configs.WEIGHT_DECAY,
        "seed": configs.SEED,
        "train_history_path": str(configs.TRAIN_HISTORY_PATH),
    }

    # 如果是续训，就读取已有 JSON，让后续 epoch 接在旧记录后面。
    # 如果不是续训，就创建新的历史对象，避免把上一次实验的曲线混到这一次里面。
    if configs.RESUME_FROM_CHECKPOINT:
        history = load_history(
            path=configs.TRAIN_HISTORY_PATH,
            metadata=history_metadata,
        )
    else:
        history = create_history(metadata=history_metadata)

    if configs.RESUME_FROM_CHECKPOINT and configs.CHECKPOINT_PATH.exists():
        checkpoint_info = load_checkpoint(
            path=configs.CHECKPOINT_PATH,
            model=model,
            optimizer=optimizer,
            device=device,
        )
        start_epoch = checkpoint_info["completed_epoch"]
        best_val_f1 = checkpoint_info["best_val_f1"]
        log_message(
            f"Resumed from checkpoint: {configs.CHECKPOINT_PATH} "
            f"(completed_epoch={start_epoch}, best_val_f1={best_val_f1:.4f})"
        )
        # checkpoint 以 completed_epoch 为准，历史 JSON 也修剪到同一个位置。
        # 这样即使之前 JSON 里残留了更后面的记录，续训时也不会出现重复或错位。
        history = trim_history(history, completed_epoch=start_epoch)
    elif configs.RESUME_FROM_CHECKPOINT:
        raise FileNotFoundError(
            f"RESUME_FROM_CHECKPOINT=True, but checkpoint does not exist: {configs.CHECKPOINT_PATH}"
        )

    if start_epoch >= configs.NUM_EPOCHS:
        log_message(
            f"Checkpoint already completed {start_epoch} epochs; "
            f"NUM_EPOCHS={configs.NUM_EPOCHS}. Nothing to train."
        )
        return

    for epoch in range(start_epoch, configs.NUM_EPOCHS):
        train_result = train_one_epoch(
            model=model,
            data_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch + 1,
            num_epochs=configs.NUM_EPOCHS,
            num_classes=configs.NUM_CLASSES,
            metrics=configs.TRAIN_METRICS,
        )

        val_result = validate(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch + 1,
            num_epochs=configs.NUM_EPOCHS,
            num_classes=configs.NUM_CLASSES,
            metrics=configs.VAL_METRICS,
        )

        # 打印当前 epoch 的训练和验证指标。
        print_table(train_result, val_result, epoch, print_fn=log_message)

        # 如果当前验证 F1 更高，就覆盖保存最佳模型权重。
        if val_result["f1"] > best_val_f1:
            best_val_f1 = val_result["f1"]
            save_model(model, configs.BEST_MODEL_PATH)
            log_message(f"Saved best model to: {configs.BEST_MODEL_PATH}")

        log_message(
            "Current val F1: {:.4f}".format(val_result["f1"])
            + "\tBest val F1: {:.4f}".format(best_val_f1)
            + "\n"
        )

        # 每个 epoch 结束后，把训练集和验证集指标一起追加到 JSON。
        # JSON 文件是给后续检查和画图用的；checkpoint 文件是给恢复训练用的。
        current_lr = optimizer.param_groups[0]["lr"]
        history = append_epoch_result(
            history=history,
            epoch=epoch + 1,
            train_result=train_result,
            val_result=val_result,
            best_val_f1=best_val_f1,
            learning_rate=current_lr,
        )
        save_history(configs.TRAIN_HISTORY_PATH, history)
        log_message(f"Saved training history to: {configs.TRAIN_HISTORY_PATH}")

        save_checkpoint(
            path=configs.CHECKPOINT_PATH,
            model=model,
            optimizer=optimizer,
            completed_epoch=epoch + 1,
            best_val_f1=best_val_f1,
            extra={
                "model_name": configs.MODEL_NAME,
                "num_classes": num_classes,
            },
        )
        log_message(f"Saved checkpoint to: {configs.CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
