"""
================================================================================
 Faster R-CNN (torchvision API) 训练 + 评估 参考实现
================================================================================
 使用 torchvision 自带的 fasterrcnn_resnet50_fpn + FastRCNNPredictor
 完成 car object detection 的训练和评估。

 与手写 Fast R-CNN 的核心区别：
   1. RPN (Region Proposal Network) 替代 Selective Search 生成候选框
   2. RoIAlign 替代 RoIPool（更精确，无量化误差）
   3. 损失函数（分类 + 回归 + RPN）由 API 内部自动计算
   4. 推理时 API 自动做 NMS 后处理，直接输出最终框

 用法：
   python reference.py --train --epochs 10 --batch_size 2
   python reference.py --eval --checkpoint ./model/faster_rcnn_api.pth
================================================================================
"""

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.onnx
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.transforms import functional as F_tv
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou

import cv2
import pandas as pd
from PIL import Image

# ------------------------------------------------------------------------------
# 配置
# ------------------------------------------------------------------------------
DATASET_DIR = "/home/user-g463/Code/LocalNote/percept/03_car_object_detection/data"
IMAGE_DIR = os.path.join(DATASET_DIR, "training_images")
LABEL_FILE = os.path.join(DATASET_DIR, "train_solution_bounding_boxes (1).csv")
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

NUM_CLASSES = 2          # 背景(0) + car(1)
TRAIN_NUM = 800          # 前 800 张训练
VAL_NUM = 200            # 后 200 张评估（与手写版一致）

# 类别名（用于可视化）
CLASS_NAMES = {0: "background", 1: "car"}


# ------------------------------------------------------------------------------
# 1. 数据集
# ------------------------------------------------------------------------------
class CarDataset(Dataset):
    """
    torchvision 检测 API 要求 Dataset 返回 (image, target)：
      image : PIL Image 或 Tensor (C, H, W)，值域 [0, 1]
      target: dict，包含
        boxes     : (N, 4) float32, [x1, y1, x2, y2] 原图坐标
        labels    : (N,)   int64,  类别 id（1 开始，0 是背景）
        image_id  : 标量，图片索引
        area      : (N,)   float32, 每个框的面积
        iscrowd   : (N,)   uint8,   全 0（表示不是人群/密集目标）
    """
    def __init__(self, img_dir, label_file, transform=None):
        self.img_dir = Path(img_dir)
        self.image_files = sorted([f for f in self.img_dir.glob("*.jpg")])
        print(f"共有图片 {len(self.image_files)}")

        # 解析 CSV 标注
        self.annotations = {}
        df = pd.read_csv(label_file)
        print(f"标注文件加载成功，共有 {len(df)} 行数据")
        for image_name, group in df.groupby('image'):
            boxes = []
            for _, row in group.iterrows():
                xmin = float(row["xmin"])
                ymin = float(row["ymin"])
                xmax = float(row["xmax"])
                ymax = float(row["ymax"])
                boxes.append([xmin, ymin, xmax, ymax])
            self.annotations[image_name] = boxes

        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = str(self.image_files[idx])
        img = Image.open(img_path).convert("RGB")   # 用 PIL 读取，方便转 Tensor
        file_name = img_path.split('/')[-1]

        # 构造 target
        boxes = self.annotations.get(file_name, [])
        if len(boxes) == 0:
            # 没有标注的图片：给一个空框（面积 0），避免训练报错
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            area_tensor = torch.zeros((0,), dtype=torch.float32)
        else:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.ones((len(boxes),), dtype=torch.int64)  # 全是 car
            area_tensor = (boxes_tensor[:, 3] - boxes_tensor[:, 1]) * \
                          (boxes_tensor[:, 2] - boxes_tensor[:, 0])

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([idx]),
            "area": area_tensor,
            "iscrowd": torch.zeros((len(boxes_tensor),), dtype=torch.uint8),
        }

        if self.transform is not None:
            img, target = self.transform(img, target)

        return img, target


# ------------------------------------------------------------------------------
# 2. 数据增强（随机水平翻转，需同步翻转 boxes）
# ------------------------------------------------------------------------------
class RandomHorizontalFlip:
    """随机水平翻转图片和对应的 boxes"""
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, image, target):
        if random.random() < self.prob:
            w, h = image.size
            image = F_tv.hflip(image)
            boxes = target["boxes"]
            if len(boxes) > 0:
                # 翻转后 x 坐标：x_new = w - x_old
                boxes = boxes.clone()
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
                target["boxes"] = boxes
        return image, target


class ToTensor:
    """PIL -> Tensor，值域 [0,1]"""
    def __call__(self, image, target):
        image = F_tv.to_tensor(image)
        return image, target


class Compose:
    """
    自定义 Compose：torchvision 的 transforms.Compose 只支持单参数变换，
    但检测任务需要同时变换 (image, target)，所以自己实现一个。
    """
    def __init__(self, transforms_list):
        self.transforms = transforms_list

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


# ------------------------------------------------------------------------------
# 3. collate_fn：检测任务每张图框数不同，不能直接 stack，需自定义
# ------------------------------------------------------------------------------
def collate_fn(batch):
    """
    batch: list of (image, target)
    返回 (images, targets)：
      images : list of Tensor (C, H, W)   —— 注意是 list，不是 stack
      targets: list of dict
    """
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


# ------------------------------------------------------------------------------
# 4. 模型构建
# ------------------------------------------------------------------------------
def get_model(num_classes=NUM_CLASSES, pretrained=True):
    """
    构建 Faster R-CNN 模型：
      1. 加载预训练 fasterrcnn_resnet50_fpn
      2. 用 FastRCNNPredictor 替换分类头（因为预训练是 91 类，我们只要 2 类）
    """
    if pretrained:
        model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    else:
        model = fasterrcnn_resnet50_fpn(weights=None)

    # 获取分类头的输入特征维度
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    # 替换为新的分类头（num_classes 类）
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


# ------------------------------------------------------------------------------
# 5. 训练一个 epoch
# ------------------------------------------------------------------------------
def train_one_epoch(model, dataloader, optimizer, device, epoch, lr_scheduler=None):
    model.train()
    total_loss = 0.0
    total_loss_classifier = 0.0
    total_loss_box_reg = 0.0
    total_loss_objectness = 0.0
    total_loss_rpn_box_reg = 0.0
    num_batches = 0

    start_time = time.time()

    for batch_idx, (images, targets) in enumerate(dataloader):
        # 移到设备
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # 前向传播（训练模式下返回 loss dict）
        loss_dict = model(images, targets)

        # 汇总各项损失
        losses = sum(loss for loss in loss_dict.values())

        # 反向传播
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        # 记录
         

        if (batch_idx + 1) % 10 == 0:
            print(f"  [Epoch {epoch}] batch {batch_idx+1}/{len(dataloader)} "
                  f"loss={losses.item():.4f} "
                  f"cls={loss_dict.get('loss_classifier', torch.tensor(0.0)).item():.4f} "
                  f"reg={loss_dict.get('loss_box_reg', torch.tensor(0.0)).item():.4f}")

        # 释放显存
        del images, targets, loss_dict, losses
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 学习率调度
    if lr_scheduler is not None:
        lr_scheduler.step()

    avg_loss = total_loss / max(num_batches, 1)
    avg_cls = total_loss_classifier / max(num_batches, 1)
    avg_reg = total_loss_box_reg / max(num_batches, 1)
    avg_obj = total_loss_objectness / max(num_batches, 1)
    avg_rpn_reg = total_loss_rpn_box_reg / max(num_batches, 1)

    elapsed = time.time() - start_time
    print(f"Epoch {epoch} 完成: Loss={avg_loss:.4f}, "
          f"Cls={avg_cls:.4f}, BoxReg={avg_reg:.4f}, "
          f"Obj={avg_obj:.4f}, RPNReg={avg_rpn_reg:.4f}, "
          f"耗时 {elapsed:.1f}s")

    return avg_loss


# ------------------------------------------------------------------------------
# 6. 评估（推理 + IoU 匹配 GT，计算 Precision/Recall/F1）
# ------------------------------------------------------------------------------
def evaluate(model, dataloader, device, conf_thresh=0.5, iou_thresh=0.5):
    """
    在测试集上评估：
      - 模型推理输出 (boxes, labels, scores)，已含 NMS
      - 用 IoU 匹配 GT，统计 TP/FP/FN
      - 计算 Precision / Recall / F1
    """
    model.eval()
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt = 0

    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(dataloader):
            images = [img.to(device) for img in images]
            # 推理模式：只传 images，返回预测结果
            predictions = model(images)

            for pred, target in zip(predictions, targets):
                gt_boxes = target["boxes"].cpu().numpy()   # (N, 4)
                pred_boxes = pred["boxes"].cpu().numpy()   # (M, 4)
                pred_scores = pred["scores"].cpu().numpy() # (M,)
                pred_labels = pred["labels"].cpu().numpy() # (M,)

                # 过滤低置信度预测
                keep = pred_scores >= conf_thresh
                pred_boxes = pred_boxes[keep]
                pred_scores = pred_scores[keep]

                total_gt += len(gt_boxes)

                if len(gt_boxes) == 0:
                    total_fp += len(pred_boxes)
                    continue

                if len(pred_boxes) == 0:
                    total_fn += len(gt_boxes)
                    continue

                # 计算预测框与 GT 的 IoU 矩阵
                iou_matrix = box_iou(
                    torch.tensor(pred_boxes, dtype=torch.float32),
                    torch.tensor(gt_boxes, dtype=torch.float32),
                ).numpy()  # (M, N)

                gt_matched = [False] * len(gt_boxes)

                # 按置信度从高到低匹配
                order = np.argsort(pred_scores)[::-1]
                for idx in order:
                    best_iou = 0
                    best_gt = -1
                    for gi in range(len(gt_boxes)):
                        if not gt_matched[gi] and iou_matrix[idx, gi] > best_iou:
                            best_iou = iou_matrix[idx, gi]
                            best_gt = gi
                    if best_iou >= iou_thresh and best_gt != -1:
                        total_tp += 1
                        gt_matched[best_gt] = True
                    else:
                        total_fp += 1

                total_fn += sum(1 for m in gt_matched if not m)

            if (batch_idx + 1) % 20 == 0:
                print(f"  评估进度 {batch_idx+1}/{len(dataloader)}")

    precision = total_tp / (total_tp + total_fp + 1e-6)
    recall = total_tp / (total_tp + total_fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)

    print(f"\n评估结果 (conf_thresh={conf_thresh}, iou_thresh={iou_thresh}):")
    print(f"   Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"   Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"   F1:        {f1:.4f}")
    print(f"   TP={total_tp}, FP={total_fp}, FN={total_fn}, GT总数={total_gt}")

    return precision, recall, f1


# ------------------------------------------------------------------------------
# 7. 可视化检测结果
# ------------------------------------------------------------------------------
def visualize_predictions(model, dataloader, device, num_images=4, conf_thresh=0.5):
    """可视化模型检测结果（画框 + 置信度）"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    model.eval()
    count = 0

    with torch.no_grad():
        for images, targets in dataloader:
            images = [img.to(device) for img in images]
            predictions = model(images)

            for img_tensor, pred in zip(images, predictions):
                if count >= num_images:
                    return

                # 转回 numpy 显示
                img_np = img_tensor.cpu().permute(1, 2, 0).numpy()
                img_np = np.clip(img_np, 0, 1)

                plt.figure(figsize=(10, 8))
                plt.imshow(img_np)
                ax = plt.gca()

                # 画 GT 框（绿色）
                for target in targets:
                    for box in target["boxes"].cpu().numpy():
                        x1, y1, x2, y2 = box
                        rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                                         fill=False, edgecolor='green', linewidth=2)
                        ax.add_patch(rect)

                # 画预测框（红色）
                boxes = pred["boxes"].cpu().numpy()
                scores = pred["scores"].cpu().numpy()
                labels = pred["labels"].cpu().numpy()
                for box, score, label in zip(boxes, scores, labels):
                    if score < conf_thresh:
                        continue
                    x1, y1, x2, y2 = box
                    rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                                     fill=False, edgecolor='red', linewidth=2)
                    ax.add_patch(rect)
                    ax.text(x1, y1 - 5, f"{CLASS_NAMES.get(int(label), '?')} {score:.2f}",
                            color='red', fontsize=10, bbox=dict(facecolor='white', alpha=0.7))

                plt.axis('off')
                plt.title(f"Image {count+1} (绿=GT, 红=预测)")
                plt.show()
                count += 1

# ------------------------------------------------------------------------------
# 8. 导出
# ------------------------------------------------------------------------------
def export(model, dummy_input, save_path, device='cpu'):
    model.to(device)
    model.eval()
    torch.onnx.export(
        model, dummy_input, save_path,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )


# ------------------------------------------------------------------------------
# 8. 主函数
# ------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Faster R-CNN (API) 训练与评估")
    parser.add_argument("--train", action="store_true", help="执行训练")
    parser.add_argument("--eval", action="store_true", help="执行评估")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size")
    parser.add_argument("--lr", type=float, default=0.005, help="初始学习率")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="模型权重路径（评估时必填，训练时可选续训）")
    parser.add_argument("--visualize", action="store_true", help="可视化检测结果")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader 线程数")
    parser.add_argument("--export", action="store_true", help="导出")
    args = parser.parse_args()

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 数据集
    # 注意：这里用自定义的 Compose（支持 (image, target) 双参数变换），
    # 不能用 torchvision 的 transforms.Compose（只支持单参数）
    transform = Compose([RandomHorizontalFlip(0.5), ToTensor()])
    full_dataset = CarDataset(IMAGE_DIR, LABEL_FILE, transform=transform)

    # 划分训练/验证集（前 TRAIN_NUM 训练，后 VAL_NUM 评估）
    train_dataset = Subset(full_dataset, range(TRAIN_NUM))
    val_dataset = Subset(full_dataset, range(TRAIN_NUM, TRAIN_NUM + VAL_NUM))
    print(f"训练集: {len(train_dataset)} 张, 验证集: {len(val_dataset)} 张")

    # 模型
    model = get_model(num_classes=NUM_CLASSES, pretrained=True)
    model.to(device)

    # 加载已有权重（续训或评估）
    if args.checkpoint and os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        print(f"已加载权重: {args.checkpoint}")

    # ============ 训练 ============
    if args.train:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                                  shuffle=True, num_workers=args.num_workers,
                                  collate_fn=collate_fn)

        # 优化器：Faster R-CNN 官方推荐 SGD + momentum + weight_decay
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)

        # 学习率调度：每 3 个 epoch 衰减为原来的 0.1
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

        os.makedirs(MODEL_DIR, exist_ok=True)

        for epoch in range(1, args.epochs + 1):
            print(f"\n========== Epoch {epoch}/{args.epochs} ==========")
            avg_loss = train_one_epoch(model, train_loader, optimizer, device,
                                       epoch, lr_scheduler)

            # 每个 epoch 保存一次
            ckpt_path = os.path.join(MODEL_DIR, f"faster_rcnn_api_{epoch}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"模型已保存: {ckpt_path}")

        # 保存最终模型
        final_path = os.path.join(MODEL_DIR, "faster_rcnn_api_final.pth")
        torch.save(model.state_dict(), final_path)
        print(f"最终模型已保存: {final_path}")

    # ============ 评估 ============
    if args.eval:
        if not args.checkpoint:
            # 默认用最终模型
            args.checkpoint = os.path.join(MODEL_DIR, "faster_rcnn_api_final.pth")
            if not os.path.exists(args.checkpoint):
                print("错误: 未找到模型权重，请用 --checkpoint 指定")
                return
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        print(f"已加载权重: {args.checkpoint}")

        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                                num_workers=args.num_workers, collate_fn=collate_fn)

        # 在不同置信度阈值下评估
        for conf in [0.3, 0.5, 0.7]:
            evaluate(model, val_loader, device, conf_thresh=conf, iou_thresh=0.5)

        # 可视化
        if args.visualize:
            visualize_predictions(model, val_loader, device, num_images=4)

    if args.export:
        if not args.checkpoint:
            print(f"错误: 未找到模型权重，请用 --checkpoint 指定")
        model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))

        batch_size = 1
        

if __name__ == "__main__":
    main()
