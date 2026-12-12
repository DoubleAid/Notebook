import decimal
import os
import time
import random
import argparse
from typing import Any

from attr import assoc
from cv2 import transform
from flask import config
from gpg import Data
from jwt import decode
import numpy as np
import pandas as pd
from scipy import spatial
from sympy import posify
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms, models
from torchvision.transforms import functional

from pathlib import Path
from PIL import Image
from matplotlib.font_manager import weight_dict


SPATIAL_SCALE = 1 / 32

# 锚点生成器
class AnchorGenerator:
    """
    生成特征图上每个位置对应的锚点框
    """
    def __init__(self, strides=[16], sizes=[32, 64, 128], ratios=[0.5, 1.0, 2.0]):
        """
        
        """
        self.strides = strides
        self.sizes = sizes
        self.ratios = ratios

    def generate_anchors(self, feature_map_size):
        """
        feature_map_size: (H, W)
        返回: (H * W * num_anchors, 4) 每个锚点的 [x1, y1, x2, y2]
        """
        H, W = feature_map_size
        num_anchors = len(self.sizes) * len(self.ratios)
        anchors = []

        for stride in self.strides:
            for y in range(0, H * stride, stride):
                for x in range(0, W * stride, stride):
                    center_x = x + stride // 2
                    center_y = y + stride // 2

                    for size in self.sizes:
                        for ratio in self.ratios:
                            # 计算宽和高 w : h = ratio
                            w = size * np.sqrt(ratio)
                            h = size / np.sqrt(ratio)

                            x1 = center_x - w / 2
                            y1 = center_y - h / 2
                            x2 = center_x + w / 2
                            y2 = center_y + h / 2
                            anchors.append([x1, y1, x2, y2])
        return torch.tensor(anchors, dtype=torch.float32)

# 构建 RPN 网络
# RPN 网络很简单，一个卷积层和两个并行分支
class RPN(nn.Module):
    """
    区域提议网络 (Region Proposal Network)

    in_channels: 输入的通道数
    """
    def __init__(self, in_channels, num_anchors=9):
        super().__init__()
        # 1. 中间卷积层
        # 输入 (N C H W) 输出 (N 256 H W)
        self.conv = nn.Conv2d(in_channels, 256, kernel_size=3, padding=1)

        # 2. 分类分支, 判断锚点是否包含物体 2 classes: bg / fg
        # 输入 (N C H W) 输出 (N 18 H W)
        self.cls_score = nn.Conv2d(256, num_anchors * 2, kernel_size=1)

        # 3. 回归分支： 微调锚点位置 4个坐标偏移
        # 输入 (N C H W) 输出 (N 36 H W)
        self.bbox_pred = nn.Conv2d(256, num_anchors * 4, kernel_size=1)

        # 初始化
        # 用均值为0, 标准差为0.01的正态分布随机填充
        nn.init.normal_(self.cls_score.weight, std=0.01)
        nn.init.normal_(self.bbox_pred.weight, std=0.01)
        # 将 cls_score 层的偏置 初始化为 0
        nn.init.constant_(self.cls_score.bias, 0)
        nn.init.constant_(self.bbox_pred.bias, 0)

    def forward(self, x):
        """
        x: 特征图 (N, C, H, W)
        returns:
            rpn_cls: (N, num_anchors * 2, H, W)  每个锚点的前景/背景分数
            rpn_reg: (N, num_anchors * 4, H, W)  每个锚点的坐标偏移
        """
        x = torch.relu(self.conv(x))
        rpn_cls = self.cls_score(x)
        rpn_reg = self.bbox_pred(x)
        return rpn_cls, rpn_reg


# 数据增强部分
class RandomHorizontalFlip:
    """随机水平翻转图片和对应的 boxes"""
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, image, target):
        if random.random() < self.prob:
            w, h = image.size
            image = functional.hflip(image)
            boxes = target["boxes"]
            if len(boxes) > 0:
                boxes = boxes.clone()
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
                target["boxes"] = boxes
        return image, target


class ToTensor:
    """
    PIL -> Tensor，值域 [0,1]
    """
    def __call__(self, image, target):
        image = functional.to_tensor(image)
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


class CarDataset(Dataset):
    """
    Returns:
        image: PIL Image 或 Tensor (C, H, W)
        target: dict
            boxes: (N, 4) 原图真实框
            labels: (N, ) 类别 id (1 车辆， 0 背景)
            image_id: 标量，图片索引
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
            # 没有标注的图片：给一个空框，避免训练报错
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.ones((len(boxes),), dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([idx]),
        }

        if self.transform is not None:
            img, target = self.transform(img, target)
        return img, target


def compute_iou_matrix(boxes1, boxes2):
    """
    计算两组框的 IoU 矩阵
    boxes1: (N, 4) [x1, y1, x2, y2]
    boxes2: (M, 4)
    返回: (N, M)
    """
    if len(boxes1) == 0 or len(boxes2) == 0:
        return torch.zeros((len(boxes1), len(boxes2)), dtype=torch.float32)
    boxes1 = boxes1.float()
    boxes2 = boxes2.float()

    # 扩展维度
    b1_x1 = boxes1[:, 0].unsqueeze(1)
    b1_y1 = boxes1[:, 1].unsqueeze(1)
    b1_x2 = boxes1[:, 2].unsqueeze(1)
    b1_y2 = boxes1[:, 3].unsqueeze(1)

    b2_x1 = boxes2[:, 0].unsqueeze(0)
    b2_y1 = boxes2[:, 1].unsqueeze(0)
    b2_x2 = boxes2[:, 2].unsqueeze(0)
    b2_y2 = boxes2[:, 3].unsqueeze(0)

    inter_x1 = torch.max(b1_x1, b2_x1)
    inter_y1 = torch.max(b1_y1, b2_y1)
    inter_x2 = torch.min(b1_x2, b2_x2)
    inter_y2 = torch.min(b1_y2, b2_y2)

    mask = (inter_x2 <= inter_x1) | (inter_y2 <= inter_y1)
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    inter_area[mask] = 0.0

    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union = area1 + area2 - inter_area
    iou = inter_area / (union + 1e-6)

    return iou


def encode_bbox(anchors, gt_boxes):
    """
    计算回归目标（编码）：把 GT 框相对于锚点的偏移量算出来
    anchors: (N, 4) [x1, y1, x2, y2]
    gt_boxes: (N, 4) 与 anchors 一一对应
    返回: (N, 4) [dx, dy, dw, dh]
    """
    a_w = anchors[:, 2] - anchors[:, 0]
    a_h = anchors[:, 3] - anchors[:, 1]
    a_cx = (anchors[:, 0] + anchors[:, 2]) / 2
    a_cy = (anchors[:, 1] + anchors[:, 3]) / 2

    g_w = gt_boxes[:, 2] - gt_boxes[:, 0]
    g_h = gt_boxes[:, 3] - gt_boxes[:, 1]
    g_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2
    g_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2

    dx = (g_cx - a_cx) / a_w
    dy = (g_cy - a_cy) / a_h
    dw = torch.log(g_w / a_w + 1e-6)
    dh = torch.log(g_h / a_h + 1e-6)

    return torch.stack([dx, dy, dw, dh], dim=1)


def decode_bbox(anchors, deltas):
    """
    解码：把 RPN 预测的偏移量应用到锚点上，得到候选框
    anchors: (N, 4) [x1, y1, x2, y2]
    deltas: (N, 4) [dx, dy, dw, dh]
    返回: (N, 4) 解码后的框
    """
    a_w = anchors[:, 2] - anchors[:, 0]
    a_h = anchors[:, 3] - anchors[:, 1]
    a_cx = (anchors[:, 0] + anchors[:, 2]) / 2
    a_cy = (anchors[:, 1] + anchors[:, 3]) / 2

    dx = deltas[:, 0]
    dy = deltas[:, 1]
    dw = deltas[:, 2]
    dh = deltas[:, 3]

    g_cx = dx * a_w + a_cx
    g_cy = dy * a_h + a_cy
    g_w = torch.exp(dw) * a_w
    g_h = torch.exp(dh) * a_h

    x1 = g_cx - g_w / 2
    y1 = g_cy - g_h / 2
    x2 = g_cx + g_w / 2
    y2 = g_cy + g_h / 2
    
    return torch.stack([x1, y1, x2, y2], dim=1)


def nms(boxes, scores, iou_threshold=0.7):
    """
    非极大值抑制（NMS）
    boxes: (N, 4) [x1, y1, x2, y2]
    scores: (N,) 置信度
    iou_threshold: IoU 阈值，高于此值的重叠框被抑制
    返回: 保留的索引列表
    """
    if len(boxes) == 0:
        return []

    boxes = boxes.float()
    scores = scores.float()

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    # 按置信度从高到低排序
    order = scores.argsort(descending=True)
    keep = []

    while order.numel() > 0:
        i = order[0]
        keep.append(i.item())

        if order.numel() == 1:
            break

        # 计算当前框与其余框的 IoU
        xx1 = torch.maximum(x1[i], x1[order[1:]])
        yy1 = torch.maximum(y1[i], y1[order[1:]])
        xx2 = torch.minimum(x2[i], x2[order[1:]])
        yy2 = torch.minimum(y2[i], y2[order[1:]])
        w = torch.clamp(xx2 - xx1, min=0.0)
        h = torch.clamp(yy2 - yy1, min=0.0)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        # 保留 IoU 低于阈值的框
        inds = torch.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def assign_rpn_labels(anchors, gt_boxes, iou_thres_high=0.7, iou_thres_low=0.3):
    """
    为每个锚点分配标签和回归目标

    Args:
        anchors: (N, 4) 所有锚点框
        gt_boxes: (N, 4) 真实框
        iou_thres_high: IoU > 此值为正样本
        iou_thres_low: IoU < 此值为负样本
    
    Returns:
        labels: (N,) 1 foreground 0 background -1 ignore
        targets: (N, 4) 回归目标
    """
    N = len(anchors)
    M = len(gt_boxes)

    # 与 anchors 保持同一设备（anchors 可能在 GPU 上）
    device = anchors.device
    # 填充 labels 为 -1, 表示丢弃
    labels = torch.full((N,), -1, dtype=torch.int64, device=device) # 默认 ignore
    targets = torch.zeros((N, 4), dtype=torch.float32, device=device)

    if M == 0:
        # 没有 GT，全部是背景
        labels.fill_(0)
        return labels, targets

    # 计算 IoU 矩阵 (N, M) 每个 anchors 对应的每一个 gt_boxes 的评分
    iou_matrix = compute_iou_matrix(anchors, gt_boxes)

    # 每个锚点与所有 GT 的最大 IoU 及对应 GT 索引
    # 每一个框对应的最大值，以及对应的 gt
    max_iou, max_iou_idx = iou_matrix.max(dim=1)

    # 正样本：IoU > high 阈值
    pos_mask = max_iou >= iou_thres_high
    labels[pos_mask] = 1

    # 负样本：IoU < low 阈值
    neg_mask = max_iou < iou_thres_low
    labels[neg_mask] = 0

    # 额外规则：每个 GT 至少匹配一个锚点（IoU 最大的那个锚点强制为正样本）
    # 防止某些 GT 没有正样本锚点
    gt_max_iou, gt_max_idx = iou_matrix.max(dim=0)
    for gi in range(M):
        labels[gt_max_idx[gi]] = 1

    # 计算回归目标（只对正样本）
    pos_anchors = anchors[pos_mask]
    pos_gt = gt_boxes[max_iou_idx[pos_mask]]
    if len(pos_anchors) > 0:
        targets[pos_mask] = encode_bbox(pos_anchors, pos_gt)

    return labels, targets


def collate_fn(batch):
    """
    dataloader 转化成 tensor
    args:
        batch: list of (image, target)
    returns:
        images: list of Tensor (C, H, W)
        target: list of dict
    """
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def sample_rpn_anchors(labels, num_samples=256, pos_ratio=0.5):
    """
    平衡采样 RPN 锚点：
        每图采样 num_samples 个，
        正负样本比例 pos_ratio
        labels: (N,) 1 正样本, 0 负样本, -1 ignore
    返回: 采样后的索引
    """
    pos_idx = torch.where(labels == 1)[0]
    neg_idx = torch.where(labels == 0)[0]

    num_pos = min(len(pos_idx), int(num_samples * pos_ratio))
    num_neg = min(len(neg_idx), num_samples - num_pos)

    # 如果正样本不够，用负样本补足
    # if len(pos_idx) < num_pos:
    #     num_neg = min(len(neg_idx), num_samples - len(pos_idx))

    if len(pos_idx) > 0:
        pos_selected = pos_idx[torch.randperm(len(pos_idx))[:num_pos]]
    else:
        pos_selected = torch.tensor([], dtype=torch.int64, device=labels.device)

    if len(neg_idx) > 0:
        neg_selected = neg_idx[torch.randperm(len(neg_idx))[:num_neg]]
    else:
        neg_selected = torch.tensor([], dtype=torch.int64, device=labels.device)

    return torch.cat([pos_selected, neg_selected])


def rpn_losses(rpn_cls, rpn_reg, anchors, gt_boxes, device):
    """
    计算 RPN 的损失
    
    rpn_cls: (N, num_anchors*2, H, W) 前景/背景分数
    rpn_reg: (N, num_anchors*4, H, W) 坐标偏移
    anchors: (num_anchors*H*W, 4) 所有锚点
    gt_boxes: list of (M, 4) 每张图的真实框
    
    返回: (loss_objectness, loss_rpn_box_reg)
    """
    N = rpn_cls.shape[0]
    num_anchors = rpn_cls.shape[1] // 2
    H, W = rpn_cls.shape[2], rpn_cls.shape[3]

    # 调整形状: (N, num_anchors*2, H, W)
    #       -> (N, H, W, num_anchors*2)
    #       -> (N*H*W*num_anchors, 2)
    rpn_cls = rpn_cls.permute(0, 2, 3, 1).contiguous().view(-1, 2)

    # 调整形状: (N, num_anchors*4, H, W)
    #       -> (N, H, W, num_anchors*4)
    #       -> (N*H*W*num_anchors, 4)
    rpn_reg = rpn_reg.permute(0, 2, 3, 1).contiguous().view(-1, 4)

    total_loss_objectness = torch.tensor(0.0, device=device)
    total_loss_rpn_box_reg = torch.tensor(0.0, device=device)

    for i in range(N):
        # 该图的锚点标签
        labels, targets = assign_rpn_labels(anchors, gt_boxes[i])
        labels = labels.to(device)
        targets = targets.to(device)

        # 平衡采样
        sampled_idx = sample_rpn_anchors(labels)
        if len(sampled_idx) == 0:
            continue

        sampled_labels = labels[sampled_idx]
        sampled_cls = rpn_cls[i * H * W * num_anchors + sampled_idx]
        sampled_targets = targets[sampled_idx]
        sampled_reg = rpn_reg[i * H * W * num_anchors + sampled_idx]

        # 分类损失（CrossEntropy，前景/背景）
        loss_objectness = F.cross_entropy(sampled_cls, sampled_labels)

        # 回归损失（只对正样本）
        pos_mask = sampled_labels == 1
        if pos_mask.sum() > 0:
            loss_rpn_box_reg = F.smooth_l1_loss(
                sampled_reg[pos_mask], sampled_targets[pos_mask], reduction='sum')
            loss_rpn_box_reg = loss_rpn_box_reg / sampled_labels.numel()
        else:
            loss_rpn_box_reg = torch.tensor(0.0, device=device)

        total_loss_objectness = total_loss_objectness + loss_objectness
        total_loss_rpn_box_reg = total_loss_rpn_box_reg + loss_rpn_box_reg

    return total_loss_objectness / N, total_loss_rpn_box_reg / N


def generate_proposals(rpn_cls, rpn_reg, anchors, image_size, device,
                       pre_nms_top_n = 2000, post_nms_top_n = 2000,
                       nms_thresh=0.7, min_size=16):
    """
    从 RPN 输出生成候选框（proposals）

    rpn_cls: (N, num_anchors*2, H, W)   第二维是分数
    rpn_reg: (N, num_anchors*4, H, W)
    anchors: (num_anchors*H*W, 4)
    image_size: (H_img, W_img) 原图尺寸
    
    返回: list of (K, 4) 每张图的候选框（原图坐标）
    """
    N = rpn_cls.shape[0]
    num_anchors = rpn_cls.shape[1] // 2
    H, W = rpn_cls.shape[2], rpn_cls.shape[3]
    img_h, img_w = image_size

    # 前景分数: (N, num_anchors, H, W)
    #            -> (N, H, W, num_anchors)
    #            -> (N, num_anchors*H*W)
    rpn_cls = rpn_cls.permute(0, 2, 3, 1).contiguous()
    rpn_cls = rpn_cls.view(N, H*W, num_anchors, 2)
    objectness = rpn_cls[..., 1]    # 前景分数
    objectness = objectness.permute(0, 2, 1).contiguous().view(N, -1)

    # 回归: (N, num_anchors*4, H, W) 
    #       -> (N, num_anchors*H*W, 4)
    rpn_reg = rpn_reg.permute(0, 2, 3, 1).contiguous()
    rpn_reg = rpn_reg.view(N, H * W, num_anchors, 4)
    # (N, num_anchors*H*W, 4)
    rpn_reg = rpn_reg.permute(0, 2, 1, 3).contiguous().view(N, -1, 4)

    proposals_list = []

    for i in range(N):
        scores = objectness[i]
        deltas = rpn_reg[i]

        # 解码锚点 获得 候选框
        boxes = decode_bbox(anchors, deltas)

        # 裁剪到图像边界
        boxes[:, 0].clamp_(min=0, max=img_w)
        boxes[:, 1].clamp_(min=0, max=img_h)
        boxes[:, 2].clamp_(min=0, max=img_w)
        boxes[:, 3].clamp_(min=0, max=img_h)

        # 过滤过小的框
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]
        keep_size = (w >= min_size) & (h >= min_size)
        boxes = boxes[keep_size]
        scores = scores[keep_size]

        if len(boxes) == 0:
            proposals_list.append(torch.zeros((0, 4), device=device))
            continue

        # 按分数排序，取 top pre_nms_top_n
        num_boxes = min(len(boxes), pre_nms_top_n)
        scores_sorted, order = scores.sort(descending=True)
        order = order[:num_boxes]
        boxes = boxes[order]
        scores = scores_sorted[:num_boxes]

        # NMS
        keep = nms(boxes, scores, iou_threshold=nms_thresh)
        boxes = boxes[keep]

        # 取 top post_nms_top_n
        if len(boxes) > post_nms_top_n:
            boxes = boxes[:post_nms_top_n]

        proposals_list.append(boxes)
    return proposals_list


def assign_roi_labels(proposals, gt_boxes, pos_iou_thresh=0.5, neg_iou_thresh=0.3):
    """
    为每个候选框分配标签和回归目标

    proposals: (K, 4)
    gt_boxes: (M, 4)

    返回:
        labels: (K,) 1 正样本, 0 负样本, -1 ignore
        targets: (K, 4) 回归目标
    """
    K = len(proposals)
    M = len(gt_boxes)

    # 与 proposals 保持同一设备（proposals 可能在 GPU 上）
    device = proposals.device
    labels = torch.full((K,), -1, dtype=torch.int64, device=device)
    targets = torch.zeros((K, 4), dtype=torch.float32, device=device)

    if M == 0:
        labels.fill_(0)
        return labels, targets

    # 计算 IoU 矩阵 (K, M)
    iou_matrix = compute_iou_matrix(proposals, gt_boxes)
    max_iou, max_iou_idx = iou_matrix.max(dim=1)
    
    # 正样本：IoU > 0.5
    pos_mask = max_iou >= pos_iou_thresh
    labels[pos_mask] = 1

    # 负样本：IoU < 0.3
    neg_mask = max_iou < neg_iou_thresh
    labels[neg_mask] = 0

    # 计算回归目标（只对正样本）
    pos_proposals = proposals[pos_mask]
    pos_gt = gt_boxes[max_iou_idx[pos_mask]]
    if len(pos_proposals) > 0:
        targets[pos_mask] = encode_bbox(pos_proposals, pos_gt)

    return labels, targets


def sample_rois(labels, num_samples=512, pos_ratio=0.25):
    """
    平衡采样 RoI：每图采样 num_samples 个，正样本比例 pos_ratio
    labels: (K,) 1 正样本, 0 负样本, -1 ignore
    返回: 采样后的索引
    """
    pos_idx = torch.where(labels == 1)[0]
    neg_idx = torch.where(labels == 0)[0]

    num_pos = min(len(pos_idx), int(num_samples * pos_ratio))
    num_neg = min(len(neg_idx), num_samples - num_pos)

    # 如果正样本不够，用负样本补足
    if len(pos_idx) < num_pos:
        num_neg = min(len(neg_idx), num_samples - len(pos_idx))

    if len(pos_idx) > 0:
        pos_selected = pos_idx[torch.randperm(len(pos_idx))[:num_pos]]
    else:
        pos_selected = torch.tensor([], dtype=torch.int64, device=labels.device)

    if len(neg_idx) > 0:
        neg_selected = neg_idx[torch.randperm(len(neg_idx))[:num_neg]]
    else:
        neg_selected = torch.tensor([], dtype=torch.int64, device=labels.device)

    return torch.cat([pos_selected, neg_selected])


def roi_losses(cls_scores, bbox_preds, proposals, gt_boxes, device):
    """
    计算 RoI Head 的损失

    cls_scores: (total_rois, num_classes) 每张图所有候选框的分类分数
    bbox_preds: (total_rois, num_classes*4) 每张图所有候选框的回归
    proposals: (K, 4) 该图的候选框
    gt_boxes: (M, 4) 该图的真实框

    返回: (loss_classifier, loss_box_reg)
    """
    # 分配标签（labels/targets 在 CPU 上生成，需移到 device）
    labels, targets = assign_roi_labels(proposals, gt_boxes)
    labels = labels.to(device)
    targets = targets.to(device)

    # 平衡采样
    sampled_idx = sample_rois(labels)
    if len(sampled_idx) == 0:
        return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)

    sampled_labels = labels[sampled_idx]
    sampled_cls = cls_scores[sampled_idx]
    sampled_targets = targets[sampled_idx]
    sampled_reg = bbox_preds[sampled_idx]

    # 分类损失（CrossEntropy，num_classes 类）
    loss_classifier = F.cross_entropy(sampled_cls, sampled_labels)

    # 回归损失（只对正样本，且只取对应类别的回归）
    pos_mask = sampled_labels == 1
    if pos_mask.sum() > 0:
        # 取 car 类（label=1）对应的回归输出
        pos_reg = sampled_reg[pos_mask, 1 * 4: 1 * 4 + 4]
        pos_targets = sampled_targets[pos_mask]
        loss_box_reg = F.smooth_l1_loss(pos_reg, pos_targets, reduction='sum')
        loss_box_reg = loss_box_reg / sampled_labels.numel()
    else:
        loss_box_reg = torch.tensor(0.0, device=device)

    return loss_classifier, loss_box_reg


class RoiPool(nn.Module):
    """
    RoI Pooling：把任意大小的候选框在特征图上对应的区域，池化成固定尺寸
    输入：
        feature_maps: (N, C, H, W)
        rois: (total_rois, 5)  [batch_idx, x1, y1, x2, y2] 原图坐标
    输出：
        (total_rois, C, output_size, output_size)
    """
    def __init__(self, output_size=(7, 7), spatial_scale=SPATIAL_SCALE):
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale

    def forward(self, feature_maps, rois):
        B, C, H, W = feature_maps.shape
        outputs = []

        for roi in rois:
            batch_idx = int(roi[0].item())
            x1 = int(roi[1].item() * self.spatial_scale)
            y1 = int(roi[2].item() * self.spatial_scale)
            x2 = int(roi[3].item() * self.spatial_scale)
            y2 = int(roi[4].item() * self.spatial_scale)

            # 边界保护
            x1 = max(0, min(x1, W - 1))
            x2 = max(0, min(x2, W - 1))
            y1 = max(0, min(y1, H - 1))
            y2 = max(0, min(y2, H - 1))

            if x1 >= x2 or y1 >= y2:
                feat = torch.zeros(C, *self.output_size).to(feature_maps.device)
            else:
                feat = feature_maps[batch_idx, :, y1:y2, x1:x2]
                feat = F.adaptive_max_pool2d(feat.unsqueeze(0), self.output_size).squeeze(0)
            outputs.append(feat)
        return torch.stack(outputs) # (total_rois, C, 7, 7)


class RoIHead(nn.Module):
    """
    检测头：对每个候选框做分类和回归
    """
    def __init__(self, in_channels=512, roi_size=7, num_classes=2):
        super().__init__()
        self.num_classes = num_classes
        self.roi_size = roi_size

        # 两个全连接层降维
        self.fc1 = nn.Linear(in_channels * roi_size * roi_size, 4096)
        self.fc2 = nn.Linear(4096, 4096)

        # 分类头：num_classes 类（背景 + car）
        self.cls_score = nn.Linear(4096, num_classes)
        # 回归头：每个类别 4 个坐标偏移
        self.bbox_pred = nn.Linear(4096, num_classes * 4)

        # 初始化
        nn.init.normal_(self.cls_score.weight, std=0.01)
        nn.init.normal_(self.bbox_pred.weight, std=0.01)
        nn.init.constant_(self.cls_score.bias, 0)
        nn.init.constant_(self.bbox_pred.bias, 0)

    def forward(self, roi_feats):
        """
        roi_feats: (total_rois, C, 7, 7)
        返回:
            cls_scores: (total_rois, num_classes)
            bbox_preds: (total_rois, num_classes * 4)
        """
        x = roi_feats.view(roi_feats.size(0), -1)  # (total_rois, C*7*7)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        cls_scores = self.cls_score(x)
        bbox_preds = self.bbox_pred(x)

        return cls_scores, bbox_preds


class FasterRCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        # 1. backbone 和之前一样 ResNet18 去掉最后两层（avgpool + fc）
        #    输出特征图 stride=32，通道数 512
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(model.children())[:-2])

        # 2. RPN
        self.rpn = RPN(in_channels=512, num_anchors=9)
        self.anchor_generator = AnchorGenerator(strides=[32])

        # 3. Roi Pooling
        self.roi_pooling = RoiPool(output_size=(7, 7), spatial_scale=SPATIAL_SCALE)

        # 4. RoI Head（检测头）
        self.roi_head = RoIHead(in_channels=512, roi_size=7, num_classes=num_classes)
    
    def forward(self, images, targets):
        """
        images: list of Tensor (C, H, W) 或 (N, C, H, W)
        targets: list of dict（训练时提供）

        训练模式返回 loss dict：
            loss_objectness, loss_rpn_box_reg, loss_classifier, loss_box_reg
        推理模式返回 list of dict：
            boxes, labels, scores
        """
        # 1. 特征提取
        images_tensor = torch.stack(images, dim=0)      # (B, 3, 380 676)
        feature_map = self.backbone(images_tensor)      # (B, 512, 12, 22)

        # 2. RPN 前向传播
        rpn_cls, rpn_reg = self.rpn(feature_map)

        # 生成锚点
        anchors = self.anchor_generator.generate_anchors(feature_map.shape[2:])
        anchors = anchors.to(feature_map.device)

        # 原图尺寸
        img_h, img_w = images_tensor.shape[2], images_tensor.shape[3]

        if self.training:
            # 提取每张图的 GT boxes
            gt_boxes_list = [t["boxes"].to(feature_map.device) for t in targets]

            # RPN 损失
            loss_objectness, loss_rpn_box_reg = rpn_losses(
                rpn_cls, rpn_reg, anchors, gt_boxes_list,feature_map.device)

            # 生成候选框
            proposals_list = generate_proposals(
                rpn_cls, rpn_reg, anchors, (img_h, img_w), feature_map.device,
                pre_nms_top_n=2000, post_nms_top_n=2000)

            # RoI Pooling + RoI head
            total_loss_classifier = torch.tensor(0.0, device=feature_map.device)
            total_loss_box_reg = torch.tensor(0.0, device=feature_map.device)

            for i in range(len(proposals_list)):
                proposals = proposals_list[i]
                if len(proposals) == 0:
                    continue

                # 构造 rois: [batch_idx, x1, y1, x2, y2]
                batch_idx = torch.full((len(proposals), 1), i, dtype=torch.float32,
                                       device=feature_map.device)
                rois = torch.cat([batch_idx, proposals], dim=1)

                # RoI Pooling
                roi_feats = self.roi_pooling(feature_map, rois)

                # RoI Head
                cls_scores, bbox_preds = self.roi_head(roi_feats)

                # RoI 损失
                loss_cls, loss_reg = roi_losses(cls_scores, bbox_preds, proposals, gt_boxes_list[i],
                                                feature_map.device)
                total_loss_classifier = total_loss_classifier + loss_cls
                total_loss_box_reg = total_loss_box_reg + loss_reg

            total_loss_classifier = total_loss_classifier / len(proposals_list)
            total_loss_box_reg = total_loss_box_reg / len(proposals_list)

            return {
                'loss_classifier': total_loss_classifier,
                'loss_box_reg': total_loss_box_reg,
                'loss_objectness': loss_objectness,
                'loss_rpn_box_reg': loss_rpn_box_reg
            }
            
        else:
            # 推理模式：从 RPN 输出生成候选框
            proposals_list = generate_proposals(rpn_cls, rpn_reg, anchors,
                                                (img_h, img_w), feature_map.device,
                                                pre_nms_top_n=1000, post_nms_top_n=1000)

            predictions = []
            for i in range(len(proposals_list)):
                proposals = proposals_list[i]
                if len(proposals) == 0:
                    predictions.append({
                        "boxes": torch.zeros((0, 4), device=feature_map.device),
                        "labels": torch.zeros((0,), dtype=torch.int64, device=feature_map.device),
                        "scores": torch.zeros((0,), device=feature_map.device),
                    })
                    continue

                # 构造 rois
                batch_idx = torch.full((len(proposals), 1), i, dtype=torch.float32,
                                       device=feature_map.device)
                rois = torch.cat([batch_idx, proposals], dim=1)

                # RoI Pooling + RoI Head
                roi_feats = self.roi_pooling(feature_map, rois)
                cls_scores, bbox_preds = self.roi_head(roi_feats)

                # 分类分数 -> 概率
                probs = F.softmax(cls_scores, dim=1)  # (K, num_classes)

                # 取 car 类（label=1）的分数和回归
                car_scores = probs[:, 1]
                car_reg = bbox_preds[:, 1 * 4: 1 * 4 + 4]

                # 解码回归 -> 最终框
                boxes = decode_bbox(proposals, car_reg)

                # 裁剪到图像边界
                boxes[:, 0].clamp_(min=0, max=img_w)
                boxes[:, 1].clamp_(min=0, max=img_h)
                boxes[:, 2].clamp_(min=0, max=img_w)
                boxes[:, 3].clamp_(min=0, max=img_h)

                # 过滤低置信度
                keep_conf = car_scores >= 0.05
                boxes = boxes[keep_conf]
                car_scores = car_scores[keep_conf]

                if len(boxes) == 0:
                    predictions.append({
                        "boxes": torch.zeros((0, 4), device=feature_map.device),
                        "labels": torch.zeros((0,), dtype=torch.int64, device=feature_map.device),
                        "scores": torch.zeros((0,), device=feature_map.device),
                    })
                    continue

                # NMS
                keep = nms(boxes, car_scores, iou_threshold=0.5)
                boxes = boxes[keep]
                car_scores = car_scores[keep]

                labels = torch.ones(len(boxes), dtype=torch.int64, device=feature_map.device)

                predictions.append({
                    "boxes": boxes,
                    "labels": labels,
                    "scores": car_scores,
                })
            return predictions


def get_model(num_classes=2, pretrained=True):
    """
    构建 Faster R-CNN 模型：
    """
    model = FasterRCNN(num_classes)
    return model


# ------------------------------------------------------------------------------
# ONNX 导出（方案 A：只导出可静态追踪的稠密计算部分）
# ------------------------------------------------------------------------------
class FasterRCNNExportNet(nn.Module):
    """
    ONNX 导出用的包装子模块。

    只暴露 backbone + RPN 的稠密卷积计算，这些部分可以被 torch.onnx
    静态追踪并导出。而 RPN 解码/NMS、RoiPool 的动态坐标切片、最终 NMS
    等后处理属于动态图逻辑，无法（也不便于）导出到静态 ONNX 图，因此
    由 ONNX 下游自行实现。

    输入: x (1, 3, H, W)  原始图像（[0,1]，CHW，不需要传入 batch 列表）
    输出:
        feature_map (1, C, H/32, W/32)  主干特征图
        rpn_cls     (1, 2*A, H/32, W/32) RPN 分类 logits（A 为每位置锚点数）
        rpn_reg     (1, 4*A, H/32, W/32) RPN 回归 deltas（A 为每位置锚点数）
    """

    def __init__(self, rpn_in_channels=512, rpn_num_anchors=9):
        super().__init__()
        # 直接复用 FasterRCNN 中的 backbone 与 rpn 结构，保证权重命名/结构一致
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(model.children())[:-2])
        self.rpn = RPN(in_channels=rpn_in_channels, num_anchors=rpn_num_anchors)

    def forward(self, x):
        feature_map = self.backbone(x)
        rpn_cls, rpn_reg = self.rpn(feature_map)
        return feature_map, rpn_cls, rpn_reg

    @classmethod
    def from_checkpoint(cls, full_state_dict):
        """
        根据 checkpoint 中 RPN 的实际通道/锚点数构建导出子网（兼容不同配置），
        并自动加载权重。
        full_state_dict 的 key 形如: backbone.0.weight / rpn.conv.weight ...
        """
        if not any(k.startswith("rpn.") for k in full_state_dict):
            raise RuntimeError("checkpoint 中缺少 rpn 权重，请传入手写 Faster R-CNN 的权重")
        conv_w = full_state_dict["rpn.conv.weight"]   # (out, in, 3, 3)
        cls_w = full_state_dict["rpn.cls_score.weight"]  # (2*A, in, 1, 1)
        rpn_in_channels = conv_w.shape[1]
        rpn_num_anchors = cls_w.shape[0] // 2
        net = cls(rpn_in_channels=rpn_in_channels, rpn_num_anchors=rpn_num_anchors)
        net.load_state_dict_from(full_state_dict)
        return net

    def load_state_dict_from(self, full_state_dict):
        """
        从完整 FasterRCNN 模型的 state_dict 中提取本子网络对应的权重加载。
        full_state_dict 的 key 形如: backbone.0.weight / rpn.conv.weight ...
        """
        filtered = {k: v for k, v in full_state_dict.items()
                    if k.startswith("backbone.") or k.startswith("rpn.")}
        own_state = self.state_dict()
        missing = [k for k in own_state if k not in filtered]
        unexpected = [k for k in filtered if k not in own_state]
        if missing:
            raise RuntimeError(f"导出子网络缺少权重参数: {missing}")
        if unexpected:
            print(f"[导出] 忽略不属于导出子网络的权重: {unexpected[:10]} ...")
        self.load_state_dict(filtered, strict=True)


def export_to_onnx(checkpoint_path, save_path, img_size=(380, 676),
                   num_classes=2, opset_version=18):
    """
    把 Faster R-CNN 的 backbone+RPN 子网络导出为 ONNX。

    Args:
        checkpoint_path: 训练好的 .pth 权重（model.state_dict()）。
        save_path:       导出 ONNX 文件路径。
        img_size:        输入图 (H, W)，默认 380x676（与训练一致）。
        num_classes:     类别数，导出网络只用到 RPN(2 类)，此参数保留兼容。
        opset_version:   ONNX opset 版本。
    """
    state = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    net = FasterRCNNExportNet.from_checkpoint(state)
    net.eval()

    # 构造 dummy 输入（固定尺寸，与训练一致）
    H, W = img_size
    dummy_input = torch.randn(1, 3, H, W)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    torch.onnx.export(
        net,
        dummy_input,
        save_path,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["feature_map", "rpn_cls", "rpn_reg"],
        # 注：backbone+RPN 为稠密卷积计算，理论上可支持任意 batch；
        # 但保持固定 batch=1 可避免 torch.onnx 的动态形状告警，且检测
        # 推理通常逐图进行（batch=1），如需多图再调整即可。
    )
    print(f"ONNX 模型已导出: {save_path}")

    # 简单验证：确认输出张量能通过导出模型计算
    with torch.no_grad():
        out = net(dummy_input)
    print("[导出] 输出示例 shapes:")
    for name, t in zip(["feature_map", "rpn_cls", "rpn_reg"], out):
        print(f"    {name}: {tuple(t.shape)}")
    print(f"[导出] checkpoint 来源: {checkpoint_path}")
    return save_path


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

        # 向前传播 （训练模式下返回 loss dict）
        loss_dict = model(images, targets)

        # 汇总各项损失
        losses = sum(loss for loss in loss_dict.values())

        # 反向传播
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        # 记录
        total_loss += losses.item()
        # 检测头的分类损失（多分类）
        # 判断一个候选框里的物体具体属于哪一类（如汽车、行人、背景）。
        total_loss_classifier += loss_dict.get('loss_classifier', torch.tensor(0.0)).item()
        # 检测头的回归损失
        # 对检测头分类为正样本的框，进一步微调其位置，让检测框更加精准。
        total_loss_box_reg += loss_dict.get('loss_box_reg', torch.tensor(0.0)).item()
        # RPN 的分类损失（二分类）
        # 判断一个锚点框是否包含物体（是前景还是背景）。
        total_loss_objectness += loss_dict.get('loss_objectness', torch.tensor(0.0)).item()
        # RPN 的回归损失（边界框回归）
        # 对 RPN 判断为“前景”的锚点框，微调其位置，使其更贴近真实的物体边界。
        total_loss_rpn_box_reg += loss_dict.get('loss_rpn_box_reg', torch.tensor(0.0)).item()
        num_batches += 1

        if (batch_idx + 1) % 10 == 0:
            print(f"\r[Epoch] {epoch} batch {batch_idx+1}/{len(dataloader)} ", end="")
            print(f"loss={losses.item():.4f} ", end="")
            print(f"cls={loss_dict.get('loss_classifier', torch.tensor(0.0)).item():.4f} ", end="")
            print(f"reg={loss_dict.get('loss_box_reg', torch.tensor(0.0)).item():.4f}")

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
                gt_boxes = target["boxes"].cpu().numpy()
                pred_boxes = pred["boxes"]


def visualize_predictions(model, dataloader, device, num_images=4, conf_thresh=0.5):
    """可视化模型检测结果（画框 + 置信度）"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    model.eval()
    count = 0


def main():
    parser = argparse.ArgumentParser(description="Faster R-CNN 训练和测试评估")
    parser.add_argument("--train", action="store_true", help="执行训练")
    parser.add_argument("--eval", action="store_true", help="执行评估")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--lr", type=float, default=0.005, help="初始学习率")
    parser.add_argument("--visualize", action="store_true", help="可视化检测结果")
    parser.add_argument("--checkpoint", type=str, default=None, help="模型权重路径（评估时必填，训练时可选续训）")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader 线程数")
    parser.add_argument("--export", action="store_true", help="导出")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    DATASET_DIR = "/home/user-g463/Code/LocalNote/percept/03_car_object_detection/data"
    IMAGE_DIR = os.path.join(DATASET_DIR, "training_images")
    LABEL_FILE = os.path.join(DATASET_DIR, "train_solution_bounding_boxes (1).csv")
    MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

    NUM_CLASSES = 2         # 背景(0) + car(1)
    TRAIN_NUM = 800         # 前 800 张训练
    EVAL_NUM = 200          # 后 200 张评估

    # 类别名
    CLASS_NAMES = {0: "background", 1: "car"}

    # 数据集
    transform = Compose([RandomHorizontalFlip(0.5), ToTensor()])
    full_dataset = CarDataset(IMAGE_DIR, LABEL_FILE, transform=transform)

    # 划分训练/验证集
    train_dataset = Subset(full_dataset, range(TRAIN_NUM))
    eval_dataset = Subset(full_dataset, range(TRAIN_NUM, TRAIN_NUM + EVAL_NUM))
    print(f"训练集: {len(train_dataset)} 张，验证集: {len(eval_dataset)} 张")

    # 模型
    model = get_model(num_classes=NUM_CLASSES, pretrained=True)

    # ============= train ================
    if args.train:
        model.to(device)

        # 加载已有权重（续训或评估）
        if args.checkpoint and os.path.exists(args.checkpoint):
            model.load_state_dict(torch.load(args.checkpoint, map_location=device))
            print(f"已加载权重: {args.checkpoint}")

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
            avg_loss = train_one_epoch(model, train_loader, optimizer,
                                       device, epoch, lr_scheduler)

            # 每个 epoch 保存一次
            ckpt_path = os.path.join(MODEL_DIR, f"faster_rcnn_{epoch}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"模型已保存: {ckpt_path}")

        # 保存最终模型
        final_path = os.path.join(MODEL_DIR, "faster_rcnn_final.pth")
        torch.save(model.state_dict(), final_path)
        print(f"最终模型已保存: {final_path}")

    # ============= evaluate ================
    elif args.eval:
        model.to(device)

        if not args.checkpoint:
            args.checkpoint = os.path.join(MODEL_DIR, "faster_rcnn_ref_final.pth")
            if not os.path.exists(args.checkpoint):
                print("错误: 未找到模型权重，请用 --checkpoint 指定")
                return
            model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        else:
            model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        print(f"已加载权重: {args.checkpoint}")
        
        eval_loader = DataLoader(eval_dataset, batch_size=1, shuffle=False,
                                 num_workers=args.num_workers, collate_fn=collate_fn)

        # 在不同置信度阈值下评估
        for conf in [0.3, 0.5, 0.7]:
            evaluate(model, eval_loader, device, conf_thresh=conf, iou_thresh=0.5)

        if args.visualize:
            visualize_predictions(model, eval_loader, device, num_images=4)

    elif args.export:
        # 导出 ONNX（只导出 backbone + RPN 子网络）
        if not args.checkpoint:
            args.checkpoint = os.path.join(MODEL_DIR, "faster_rcnn_ref_final.pth")
        if not os.path.exists(args.checkpoint):
            print(f"错误: 未找到模型权重 {args.checkpoint}，请用 --checkpoint 指定")
            return

        save_path = os.path.join(MODEL_DIR, "faster_rcnn_export.onnx")
        export_to_onnx(args.checkpoint, save_path, num_classes=NUM_CLASSES)


if __name__ == "__main__":
    main()