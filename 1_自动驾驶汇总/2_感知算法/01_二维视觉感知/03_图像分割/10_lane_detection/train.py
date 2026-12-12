"""使用 SegFormer 在 TuSimple 数据集上训练车道线分割

用法:
    python train.py                      # 训练 + 测试
    python train.py --mode train         # 只训练
    python train.py --mode eval          # 只评估(需要已有权重)
    python train.py --mode visualize     # 查看数据与检测结果

环境: torch 2.13 + CUDA(8GB 显存), 因此默认在 360x640 的缩小尺寸上训练。

--------------------------------------------------------------------------
[AI-ADDED 2026-09-16] 本文件中由 AI 助手新增/修改的内容说明
--------------------------------------------------------------------------
本文件是在原有手写训练脚本基础上, 由 AI 助手补充得到的。新增内容如下:

1. 文件头用法说明 + 默认配置常量 (DEFAULT_*), 便于命令行覆盖参数。
2. load_model / save_model: 统一权重存取, 兼容 "只存 state_dict" 与
   "dict 里带 model_state_dict" 两种 checkpoint 格式。
3. SegLoss: 损失函数, 背景占比过高(车道线像素仅约 3%), 纯 CE 容易退化成
   全预测背景, 所以按经验加了 dice_weight 参数, 让车道线梯度有足够权重。
   若需要复现原始纯 CrossEntropy 行为, 用 --dice-weight 0 即可。
4. _run_epoch / _compute_metrics: 训练与评估共用的单轮循环, 同时统计
   loss / pixel_acc / iou / f1。
5. train / eval / visualize_sample 三个入口函数及其 CLI 参数
   (--mode/--batch-size/--epochs/--height/--width/--lr/--dice-weight 等)。
6. visualize_sample 中的 output_dir 支持, 用于把可视化结果存到指定目录。

注意: 模型结构本身 (segformer_model/) 不属于本次新增范围,
其中 TransformerBlock 的注意力实现改动另见该文件内的 [AI-MODIFIED] 标记。
--------------------------------------------------------------------------
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

from dataloader import (
    DEFAULT_ROOT,
    IGNORE_INDEX,
    NUM_CLASSES,
    TuSimpleDataset,
    TuSimpleDataLoader,
    build_tusimple_samples,
)

from segformer_model import SegFormer


# 默认配置(显存 8GB, 输入按 1/2 缩放)
DEFAULT_BATCH_SIZE = 2
DEFAULT_EPOCHS = 30
DEFAULT_IMAGE_SIZE = (360, 640)          # (H, W)
DEFAULT_SAVE_DIR = "./saved_models"


def load_model(load_file=None, num_classes=NUM_CLASSES):
    """加载模型

    参数:
        load_file: None 表示只创建模型不加载参数(随机初始化), 否则从该文件加载权重
    返回:
        SegFormer 模型(在 CPU 上)
    """
    model = SegFormer(num_classes=num_classes)
    if load_file is None:
        print("未指定权重文件, 使用随机初始化")
        return model
    if not os.path.exists(load_file):
        raise FileNotFoundError(f"权重文件不存在: {load_file}")

    checkpoint = torch.load(load_file, map_location="cpu")
    # 兼容两种保存格式: 只存 state_dict, 或者 dict 里带 model_state_dict
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    print(f"已从 {load_file} 加载模型权重")
    return model


def save_model(model, output_file, extra=None):
    """保存模型

    参数:
        model: 要保存的模型
        output_file: 保存路径, 目录不存在会自动创建
        extra: 额外的训练信息(epoch, 准确率等), 会一起保存
    """
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    checkpoint = {"model_state_dict": model.state_dict()}
    if extra is not None:
        checkpoint.update(extra)
    torch.save(checkpoint, output_file)
    print(f"模型已保存到 {output_file}")


class SegLoss(nn.Module):
    """交叉熵 + Dice 损失

    TuSimple 里车道线像素只占图像的 3% 左右, 只用交叉熵容易全预测成背景,
    加入 Dice 损失后模型会更关注车道线本身。
    """

    def __init__(self, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX,
                 dice_weight=1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.dice_weight = dice_weight

    def forward(self, logits, mask):
        ce_loss = self.ce(logits, mask)

        # Dice 只在非忽略区域上计算; 第 0 类是背景, 不参与 dice,
        # 否则背景面积远大于车道线, 会把车道线的梯度淹没
        valid = mask != self.ignore_index
        probabilities = torch.softmax(logits, dim=1)
        dice_loss = logits.new_zeros(())
        for class_index in range(1, self.num_classes):
            prediction = probabilities[:, class_index][valid]
            target = (mask == class_index)[valid].to(prediction.dtype)
            intersection = (prediction * target).sum()
            dice_loss = dice_loss + 1 - (2 * intersection + 1.0) / (
                prediction.sum() + target.sum() + 1.0
            )
        dice_loss = dice_loss / (self.num_classes - 1)
        return ce_loss + self.dice_weight * dice_loss


def compute_metrics(logits, mask, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX):
    """计算像素准确率和车道线的 IoU / F1

    返回:
        dict: pixel_acc, iou(class 1), f1(class 1), loss 由调用方补充
    """
    prediction = torch.argmax(logits, dim=1)
    valid = mask != ignore_index

    pixel_acc = (
        (prediction[valid] == mask[valid]).float().mean().item() if valid.any() else 0.0
    )

    # 只统计车道线(类别 1)的指标
    lane_prediction = (prediction == 1) & valid
    lane_target = (mask == 1) & valid
    intersection = (lane_prediction & lane_target).sum().item()
    union = (lane_prediction | lane_target).sum().item()
    target_sum = lane_target.sum().item()
    prediction_sum = lane_prediction.sum().item()

    iou = intersection / union if union > 0 else 0.0
    f1 = (
        2 * intersection / (target_sum + prediction_sum)
        if (target_sum + prediction_sum) > 0
        else 0.0
    )
    return {"pixel_acc": pixel_acc, "iou": iou, "f1": f1}


def _create_loaders(batch_size, num_workers, image_size, train_ratio=0.9):
    """创建数据加载器(训练集带数据增强, 验证集不带)"""
    return TuSimpleDataLoader(
        root=DEFAULT_ROOT,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        train_ratio=train_ratio,
    )


def _run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None,
               max_grad_norm=1.0, log_interval=50, desc="train"):
    """跑一个 epoch, 返回平均 loss 和各项指标"""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_metrics = {"pixel_acc": 0.0, "iou": 0.0, "f1": 0.0}
    num_batch = 0
    start_time = time.time()

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for step, (images, masks) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, masks)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            metrics = compute_metrics(logits.detach(), masks)
            total_loss += loss.item()
            for key in total_metrics:
                total_metrics[key] += metrics[key]
            num_batch += 1

            if log_interval and (step + 1) % log_interval == 0:
                lr = optimizer.param_groups[0]["lr"] if is_train else 0.0
                print(
                    f"  [{desc}] step {step + 1}/{len(loader)} "
                    f"loss {total_loss / num_batch:.4f} "
                    f"iou {total_metrics['iou'] / num_batch:.4f} "
                    f"lr {lr:.2e} "
                    f"({time.time() - start_time:.1f}s)"
                )

    average_loss = total_loss / max(1, num_batch)
    average_metrics = {k: v / max(1, num_batch) for k, v in total_metrics.items()}
    average_metrics["loss"] = average_loss
    return average_metrics


def train(batch_size=DEFAULT_BATCH_SIZE, epochs=DEFAULT_EPOCHS,
          image_size=DEFAULT_IMAGE_SIZE, num_workers=4, lr=6e-5,
          weight_decay=0.01, load_file=None, save_dir=DEFAULT_SAVE_DIR,
          dice_weight=1.0):
    """训练主函数

    参数:
        batch_size: 批大小
        epochs: 训练轮数
        image_size: (H, W) 输入尺寸
        num_workers: DataLoader 进程数
        lr: 峰值学习率
        weight_decay: AdamW 的权重衰减
        load_file: 预训练权重, None 表示从头训练
        save_dir: 权重保存目录
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}, 输入尺寸: {image_size}")

    loaders = _create_loaders(batch_size, num_workers, image_size)
    train_loader = loaders.get_train_loader()
    val_loader = loaders.get_val_loader()

    model = load_model(load_file).to(device)
    criterion = SegLoss(dice_weight=dice_weight).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999)
    )
    # 在 SegFormer 的原始实现中, 学习率使用多项式衰减(poly, power=1.0)
    total_step = max(1, len(train_loader) * epochs)
    scheduler = torch.optim.lr_scheduler.PolynomialLR(
        optimizer, total_iters=total_step, power=1.0
    )

    best_iou = 0.0
    history = []
    for epoch in range(epochs):
        print(f"\n===== Epoch {epoch + 1}/{epochs} =====")
        train_metrics = _run_epoch(
            model, train_loader, criterion, device,
            optimizer=optimizer, scheduler=scheduler, desc="train",
        )
        val_metrics = _run_epoch(model, val_loader, criterion, device, desc="val")

        print(
            f"Epoch {epoch + 1}: "
            f"train loss {train_metrics['loss']:.4f} "
            f"iou {train_metrics['iou']:.4f} f1 {train_metrics['f1']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} "
            f"acc {val_metrics['pixel_acc']:.4f} "
            f"iou {val_metrics['iou']:.4f} f1 {val_metrics['f1']:.4f}"
        )
        history.append({"epoch": epoch + 1, "train": train_metrics, "val": val_metrics})

        # 用验证集 IoU 挑选最好的模型
        if val_metrics["iou"] >= best_iou:
            best_iou = val_metrics["iou"]
            save_model(
                model,
                os.path.join(save_dir, "segformer_tusimple_best.pth"),
                extra={
                    "epoch": epoch + 1,
                    "val_metrics": val_metrics,
                    "image_size": image_size,
                    "num_classes": NUM_CLASSES,
                },
            )

    save_model(
        model,
        os.path.join(save_dir, "segformer_tusimple_last.pth"),
        extra={"epoch": epochs, "history": history, "image_size": image_size},
    )
    print(f"\n训练结束, 最佳验证集 IoU: {best_iou:.4f}")
    return model, loaders


def eval(load_file, image_size=DEFAULT_IMAGE_SIZE, batch_size=DEFAULT_BATCH_SIZE,
         num_workers=4, split="val", dice_weight=1.0):
    """评估模型

    参数:
        load_file: 权重文件路径
        split: 'val' 使用训练集里划分出来的验证集, 'test' 使用官方测试集
               (test_set 没有公开标注, 只能看 loss/指标不可信, 建议配合 visualize 看效果)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    loaders = _create_loaders(batch_size, num_workers, image_size)
    loader = loaders.get_val_loader() if split == "val" else loaders.get_test_loader()

    model = load_model(load_file).to(device)
    criterion = SegLoss(dice_weight=dice_weight).to(device)

    metrics = _run_epoch(model, loader, criterion, device, desc=f"eval-{split}")
    print(
        f"[{split}] loss {metrics['loss']:.4f} "
        f"pixel_acc {metrics['pixel_acc']:.4f} "
        f"iou {metrics['iou']:.4f} f1 {metrics['f1']:.4f}"
    )
    return metrics


def visualize_sample(random_sample=False, num=10, load_file=None,
                     image_size=DEFAULT_IMAGE_SIZE, num_workers=0,
                     output_dir="./visualize"):
    """挑选一定数量的图片查看原始数据或者检测结果

    参数:
        random_sample: True 随机挑选, False 按顺序取前 num 张
        num: 图片数量
        load_file: 有值时同时展示模型预测结果, None 时只展示原始图片和标注
        output_dir: 结果图片保存目录
    """
    import matplotlib.pyplot as plt

    samples = build_tusimple_samples(DEFAULT_ROOT, split="train", verbose=False)
    if random_sample:
        import random as random_module
        random_module.Random(int(time.time())).shuffle(samples)
    samples = samples[:num]

    dataset = TuSimpleDataset(samples, image_size=image_size, augment=False)
    os.makedirs(output_dir, exist_ok=True)

    model = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if load_file is not None:
        model = load_model(load_file).to(device).eval()

    for index in range(len(dataset)):
        image, mask = dataset[index]
        image_np = np.clip(image.permute(1, 2, 0).numpy() * 0.5 + 0.5, 0, 1)
        mask_np = mask.numpy().astype(np.float32)
        mask_np[mask_np == IGNORE_INDEX] = 2      # 忽略区域用第 3 种颜色显示

        columns = 3 if model is not None else 2
        figure, axes = plt.subplots(1, columns, figsize=(6 * columns, 5))
        axes[0].imshow(image_np)
        axes[0].set_title("image")
        axes[1].imshow(mask_np, cmap="viridis", vmin=0, vmax=2)
        axes[1].set_title("mask (0/1/2, 2=ignore)")

        if model is not None:
            with torch.no_grad():
                logits = model(image.unsqueeze(0).to(device))
                prediction = torch.argmax(logits, dim=1)[0].cpu().numpy()
            axes[2].imshow(image_np)
            axes[2].imshow(np.ma.masked_where(prediction == 0, prediction),
                           cmap="jet", alpha=0.7)
            axes[2].set_title("prediction")

        for axis in axes:
            axis.axis("off")
        plt.tight_layout()
        save_path = os.path.join(output_dir, f"sample_{index:03d}.png")
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close(figure)
        print(f"已保存 {save_path}")

    print(f"共保存 {len(dataset)} 张可视化结果到 {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="SegFormer + TuSimple 车道线分割")
    parser.add_argument("--mode", default="all",
                        choices=["all", "train", "eval", "visualize"],
                        help="all: 训练+测试, train: 只训练, eval: 只评估, visualize: 数据可视化")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--height", type=int, default=DEFAULT_IMAGE_SIZE[0])
    parser.add_argument("--width", type=int, default=DEFAULT_IMAGE_SIZE[1])
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--load-file", default=None, help="预训练权重路径")
    parser.add_argument("--save-dir", default=DEFAULT_SAVE_DIR)
    parser.add_argument("--num", type=int, default=10, help="visualize 模式的图片数量")
    parser.add_argument("--random", action="store_true", help="visualize 模式随机挑选图片")
    parser.add_argument("--output-dir", default="./visualize", help="visualize 模式结果保存目录")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    image_size = (args.height, args.width)

    if args.mode in ("all", "train"):
        model, loaders = train(
            batch_size=args.batch_size,
            epochs=args.epochs,
            image_size=image_size,
            num_workers=args.num_workers,
            lr=args.lr,
            weight_decay=args.weight_decay,
            load_file=args.load_file,
            save_dir=args.save_dir,
            dice_weight=args.dice_weight,
        )
        if args.mode == "all":
            # 训练结束后用最好的权重在验证集上跑一次
            eval(
                load_file=os.path.join(args.save_dir, "segformer_tusimple_best.pth"),
                image_size=image_size,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
    elif args.mode == "eval":
        if args.load_file is None:
            args.load_file = os.path.join(args.save_dir, "segformer_tusimple_best.pth")
        eval(
            load_file=args.load_file,
            image_size=image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    else:
        visualize_sample(
            random_sample=args.random,
            num=args.num,
            load_file=args.load_file,
            image_size=image_size,
            num_workers=args.num_workers,
            output_dir=args.output_dir,
        )
