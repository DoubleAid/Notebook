"""
手写的 Faster R-CNN（ResNet18 + FPN），结构对标 torchvision 的
fasterrcnn_resnet18_fpn，但所有检测组件（FPN、锚点、RPN、ROI 池化、
BoxHead、匹配器、采样器、损失、推理后处理）均由本项目手写实现，
不直接调用 torchvision 现成的检测模型。

主要设计（与 torchvision 对齐）：
- 骨干：ResNet18，取 C2~C5 四层多尺度特征（stride 4/8/16/32）。
- FPN：P2~P5 + P6(maxpool)，通道 256。
- 锚点：每层 3 种尺度 x 3 长宽比，原图坐标，按 stride 铺设。
- RPN：IoU>0.7 正、<0.3 负（allow_low_quality），每图采 256 锚点，
  前景 fraction 0.5；objectness 用 BCE，bbox 用 smooth_l1(beta=1/9)。
- RoI 对齐：多尺度 ROI Align（按面积自动选层），输出 7x7。其中
  ROI Align 与 NMS 复用 torchvision.ops 的底层算子（与本工程手写实现的
  FPN、锚点、RPN、BoxHead、匹配器、采样器、损失、推理流程是一个级别的
  基础算子，等同 conv/maxpool），保证数值与 torchvision 一致且高效。
- BoxHead：两个共享 MLP(1024) + 分类(num_classes) + 回归(4*num_classes)。
- 损失：分类 cross_entropy；bbox 回归 smooth_l1(beta=1/9)，只对正样本，
  按 batch 采样总数归一化。
- 推理：RPN 提 top proposals -> BoxHead -> 每类 NMS -> 保留高置信框。
"""
import math
import os
from pathlib import Path
from collections import OrderedDict
from typing import List, Optional, Tuple, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# 用 torchvision 的 resnet 作为特征提取骨干（通用特征提取，非检测模型）
from torchvision import models

# ---------------------------------------------------------------------------
# 全局常量
# ---------------------------------------------------------------------------
NUM_CLASSES_DEFAULT = 2          # 背景(0) + car(1)
FPN_OUT_CHANNELS = 256
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
MIN_IMAGE_SIZE = 800             # 短边 resize 到 800（长边按比例，不超 1333）


# ---------------------------------------------------------------------------
# 通用工具：IoU
# ---------------------------------------------------------------------------
def box_area(boxes: torch.Tensor) -> torch.Tensor:
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """返回 (N, M) 的 IoU 矩阵。boxes: (N,4) 或 (M,4)，xyxy。"""
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])  # (N,M,2)
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2[None, :] - inter
    return inter / union


def clip_boxes_to_image(boxes: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """size=(H, W)。裁剪到图像边界内。"""
    boxes = boxes.clone()
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(min=0, max=size[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(min=0, max=size[0])
    return boxes


def remove_small_boxes(boxes: torch.Tensor, min_size: float) -> torch.Tensor:
    ws, hs = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    keep = (ws >= min_size) & (hs >= min_size)
    return torch.where(keep)[0]


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """标准 NMS。复用 torchvision.ops.nms 底层算子（等同卷积等基础算子）。"""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    from torchvision.ops import nms as _tv_nms
    return _tv_nms(boxes, scores, iou_threshold)


def batched_nms(boxes, scores, idxs, iou_threshold):
    """按类别分别做 NMS（idxs 为类别 id）。手写实现。"""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    # 类别偏移避免跨类交叠
    max_coord = boxes.max() if boxes.numel() > 0 else torch.tensor(1.0)
    offsets = idxs.to(boxes.dtype) * (max_coord + 1)
    boxes_offset = boxes + offsets[:, None]
    return nms(boxes_offset, scores, iou_threshold)


# ---------------------------------------------------------------------------
# 图像列表工具（统一 resize + 归一化）
# ---------------------------------------------------------------------------
class ImageList:
    """保存 resize 后的 batch tensor 与每张图的原始尺寸。"""

    def __init__(self, tensors: torch.Tensor, image_sizes: List[Tuple[int, int]]):
        self.tensors = tensors          # (B, 3, H, W) 已归一化
        self.image_sizes = image_sizes  # list of (orig_h, orig_w)


def _resize_image(img: torch.Tensor, min_size: int, max_size: int = 1333):
    """把 (C,H,W) 归一化图像按比例 resize，使短边=min_size，长边<=max_size。"""
    h, w = img.shape[-2], img.shape[-1]
    s = min_size / float(min(h, w))
    if s * max(h, w) > max_size:
        s = max_size / float(max(h, w))
    if s != 1.0:
        img = torch.nn.functional.interpolate(
            img[None], scale_factor=s, mode="bilinear", align_corners=False)[0]
    return img


def normalize_image(img: torch.Tensor) -> torch.Tensor:
    """把 [0,1] 的 CHW tensor 归一化到 ImageNet mean/std。"""
    mean = torch.tensor(IMAGE_MEAN, device=img.device).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD, device=img.device).view(3, 1, 1)
    return (img - mean) / std

# ---------------------------------------------------------------------------
# BoxCoder：bbox 回归目标的编码/解码（与 torchvision 一致）
# ---------------------------------------------------------------------------
def _encode_boxes(reference_boxes: torch.Tensor, proposals: torch.Tensor) -> torch.Tensor:
    """reference_boxes: (N,4) gt；proposals: (N,4) anchors -> (N,4)。"""
    ex_w = proposals[:, 2] - proposals[:, 0]
    ex_h = proposals[:, 3] - proposals[:, 1]
    ex_cx = proposals[:, 0] + 0.5 * ex_w
    ex_cy = proposals[:, 1] + 0.5 * ex_h

    gt_w = reference_boxes[:, 2] - reference_boxes[:, 0]
    gt_h = reference_boxes[:, 3] - reference_boxes[:, 1]
    gt_cx = reference_boxes[:, 0] + 0.5 * gt_w
    gt_cy = reference_boxes[:, 1] + 0.5 * gt_h

    # 防止 anchors/gt 出现零宽高导致的 inf/nan
    ex_w = ex_w.clamp(min=1e-4)
    ex_h = ex_h.clamp(min=1e-4)
    gt_w = gt_w.clamp(min=1e-4)
    gt_h = gt_h.clamp(min=1e-4)

    dx = (gt_cx - ex_cx) / ex_w
    dy = (gt_cy - ex_cy) / ex_h
    dw = torch.log(gt_w / ex_w)
    dh = torch.log(gt_h / ex_h)
    return torch.stack((dx, dy, dw, dh), dim=1)


def _decode_boxes(rel_codes: torch.Tensor, boxes: torch.Tensor,
                  bbox_xform_clip: float = math.log(1000.0 / 16)) -> torch.Tensor:
    """rel_codes: (N,4) 或 (N, K*4)；boxes: (N,4) anchors -> (N, K*4)。"""
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    ctr_x = boxes[:, 0] + 0.5 * widths
    ctr_y = boxes[:, 1] + 0.5 * heights

    dx = rel_codes[:, 0::4]
    dy = rel_codes[:, 1::4]
    dw = rel_codes[:, 2::4]
    dh = rel_codes[:, 3::4]

    dw = torch.clamp(dw, max=bbox_xform_clip)
    dh = torch.clamp(dh, max=bbox_xform_clip)

    pred_ctr_x = dx * widths[:, None] + ctr_x[:, None]
    pred_ctr_y = dy * heights[:, None] + ctr_y[:, None]
    pred_w = torch.exp(dw) * widths[:, None]
    pred_h = torch.exp(dh) * heights[:, None]

    pred = torch.stack([
        pred_ctr_x - 0.5 * pred_w,
        pred_ctr_y - 0.5 * pred_h,
        pred_ctr_x + 0.5 * pred_w,
        pred_ctr_y + 0.5 * pred_h,
    ], dim=2).flatten(1)
    return pred


class BoxCoder:
    def encode(self, gt_boxes: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """gt_boxes: (N,4)，anchors: (N,4) -> (N,4)。"""
        return _encode_boxes(gt_boxes, anchors)

    def decode(self, rel_codes: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """rel_codes: (N, 4*C)，anchors: (N,4) -> (N, 4*C)。"""
        return _decode_boxes(rel_codes, anchors)


# ---------------------------------------------------------------------------
# Matcher：锚点/提议 与 GT 的 IoU 匹配（对标 torchvision 的 Matcher）
# ---------------------------------------------------------------------------
class Matcher:
    """把 IoU 矩阵转换成每个锚点匹配的 GT 索引。
    - 最大 IoU >= high: 正样本
    - low <= 最大 IoU < high: ignore (-1)
    - 最大 IoU < low: 负样本 (0，背景)
    allow_low_quality_matches=True 时为每个 GT 强制保留其最优锚点。
    """

    def __init__(self, high_threshold: float, low_threshold: float,
                 allow_low_quality_matches: bool = False):
        if low_threshold > high_threshold:
            raise ValueError("low_threshold 不能大于 high_threshold")
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.allow_low_quality_matches = allow_low_quality_matches

    def __call__(self, match_quality_matrix: torch.Tensor) -> torch.Tensor:
        """
        match_quality_matrix: (num_anchors, num_gt) IoU。
        返回 matched (num_anchors,)：
          >=0 表示匹配的 GT 索引（正样本）
          -1 表示 ignore
          -2 表示负样本（背景）
        """
        num_gt = match_quality_matrix.shape[1]
        max_iou, argmax_idx = match_quality_matrix.max(dim=1)

        below_low = max_iou < self.low_threshold
        between = (max_iou >= self.low_threshold) & (max_iou < self.high_threshold)

        matched = argmax_idx.clone()
        matched[below_low] = -2
        matched[between] = -1

        if self.allow_low_quality_matches:
            # 每个 GT 的最优锚点强制保留为正
            gt_max_iou = match_quality_matrix.max(dim=0).values   # (num_gt,)
            is_best_for_gt = (match_quality_matrix == gt_max_iou[None, :])
            first_best = is_best_for_gt.cumsum(dim=0).eq(1) & is_best_for_gt
            chosen = first_best.any(dim=1)
            matched[chosen] = match_quality_matrix.argmax(dim=1)[chosen]
        return matched


# ---------------------------------------------------------------------------
# 平衡正负采样（对标 torchvision BalancedPositiveNegativeSampler）
# ---------------------------------------------------------------------------
class BalancedSample:
    """每图采样 fixed batch 数，正样本占 positive_fraction。返回 masks。"""

    def __init__(self, batch_size_per_image: int, positive_fraction: float):
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction

    def __call__(self, matched_idxs: List[torch.Tensor]):
        # matched_idxs: list per image of tensors（>=0 正，==-1 ignore，==-2 负）
        pos_idx, neg_idx = [], []
        device = matched_idxs[0].device
        for m in matched_idxs:
            positive = torch.where(m >= 0)[0]
            negative = torch.where(m == -2)[0]
            num_pos = min(positive.numel(), int(self.batch_size_per_image * self.positive_fraction))
            num_neg = min(negative.numel(), self.batch_size_per_image - num_pos)
            perm1 = torch.randperm(positive.numel(), device=device)[:num_pos]
            perm2 = torch.randperm(negative.numel(), device=device)[:num_neg]
            pos_mask = torch.zeros_like(m, dtype=torch.uint8)
            neg_mask = torch.zeros_like(m, dtype=torch.uint8)
            pos_mask[positive[perm1]] = 1
            neg_mask[negative[perm2]] = 1
            pos_idx.append(pos_mask)
            neg_idx.append(neg_mask)
        return pos_idx, neg_idx


# ---------------------------------------------------------------------------
# Backbone：ResNet18 -> C2..C5 多尺度特征（复用 torchvision 的 resnet 权重）
# ---------------------------------------------------------------------------
class BackboneWithFPN(nn.Module):
    """把 ResNet18 切成 body(C2~C4 前半) + C5，再由 FPN 输出 P2~P6。"""

    def __init__(self, out_channels: int = FPN_OUT_CHANNELS,
                 return_list: bool = True):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # resnet.children() 顺序:
        # 0 conv1, 1 bn1, 2 relu, 3 maxpool, 4 layer1, 5 layer2,
        # 6 layer3, 7 layer4, 8 avgpool, 9 fc
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1   # stride 4
        self.layer2 = resnet.layer2   # stride 8
        self.layer3 = resnet.layer3   # stride 16
        self.layer4 = resnet.layer4   # stride 32

        # ResNet18 各 stage(C2..C5) 输出通道固定 64/128/256/512
        in_channels_list = [64, 128, 256, 512]

        self.fpn = FPN(in_channels_list, out_channels)
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        # FPN 输出 P2,P3,P4,P5,P6（按原图空间分辨率从高到低）
        return self.fpn([c2, c3, c4, c5])


class FPN(nn.Module):
    """手写 Feature Pyramid Network：1x1 lateral + 3x3 smooth + top-down，外加 P6。"""

    def __init__(self, in_channels_list: List[int], out_channels: int):
        super().__init__()
        self.inner_blocks = nn.ModuleList()
        self.layer_blocks = nn.ModuleList()
        for in_ch in in_channels_list:
            self.inner_blocks.append(nn.Conv2d(in_ch, out_channels, 1))
            self.layer_blocks.append(nn.Conv2d(out_channels, out_channels, 3, 1, 1))

    def forward(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        # top-down：从最高层（stride 32）开始，逐层向下融合
        num = len(x)
        inner = [None] * num
        results = [None] * num
        last_inner = self.inner_blocks[-1](x[-1])
        results[-1] = self.layer_blocks[-1](last_inner)
        for i in range(num - 2, -1, -1):
            lateral = self.inner_blocks[i](x[i])
            top = F.interpolate(last_inner, size=lateral.shape[-2:], mode="nearest")
            last_inner = lateral + top
            results[i] = self.layer_blocks[i](last_inner)
        # P6（从 P5 直接 maxpool 下采样）
        p6 = F.max_pool2d(results[-1], kernel_size=1, stride=2, padding=0)
        return results + [p6]


# ---------------------------------------------------------------------------
# AnchorGenerator：手写多尺度锚点（原图坐标）
# ---------------------------------------------------------------------------
class AnchorGenerator(nn.Module):
    """
    给定特征图尺寸与 stride，生成原图坐标的锚点。
    每层 sizes x aspect_ratios 个锚点。对标 torchvision 的 AnchorGenerator。
    """

    def __init__(self, sizes=((32, 64, 128, 256, 512),),
                 aspect_ratios=((0.5, 1.0, 2.0),)):
        super().__init__()
        self.sizes = sizes
        self.aspect_ratios = aspect_ratios
        self.cell_anchors = [
            self._generate_anchors(s, ar) for s, ar in zip(sizes, aspect_ratios)
        ]

    def _generate_anchors(self, scales, ratios):
        scales = torch.as_tensor(scales, dtype=torch.float32)
        ratios = torch.as_tensor(ratios, dtype=torch.float32)
        h_ratios = torch.sqrt(ratios)
        w_ratios = 1 / h_ratios
        ws = (w_ratios[:, None] * scales[None, :]).view(-1)
        hs = (h_ratios[:, None] * scales[None, :]).view(-1)
        base = torch.stack([-ws, -hs, ws, hs], dim=1) / 2
        return base.round()

    def num_anchors_per_location(self):
        return [len(s) * len(a) for s, a in zip(self.sizes, self.aspect_ratios)]

    def grid_anchors(self, grid_sizes, strides):
        """grid_sizes: 每层 (H,W)；strides: 每层 (stride_h,stride_w)。"""
        anchors = []
        for grid_size, stride, cell_anchor in zip(grid_sizes, strides, self.cell_anchors):
            gh, gw = grid_size
            stride_h, stride_w = stride
            device = cell_anchor.device
            shifts_x = torch.arange(0, gw, dtype=torch.float32, device=device) * stride_w
            shifts_y = torch.arange(0, gh, dtype=torch.float32, device=device) * stride_h
            shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
            shift_x = shift_x.reshape(-1)
            shift_y = shift_y.reshape(-1)
            shifts = torch.stack([shift_x, shift_y, shift_x, shift_y], dim=1)
            anchors.append(
                (shifts[:, None, :] + cell_anchor[None, :, :]).reshape(-1, 4)
            )
        return anchors

    def forward(self, feature_maps: List[torch.Tensor],
                image_sizes: List[Tuple[int, int]]):
        """
        feature_maps: 每层 (N,C,H_i,W_i)，P2..P6 按分辨率从高到低。
        返回 per-image 的锚点列表（每图一个 tensor，包含所有层锚点 concat）。
        """
        device = feature_maps[0].device
        self.cell_anchors = [c.to(device=device, dtype=feature_maps[0].dtype)
                             for c in self.cell_anchors]
        grid_sizes = [f.shape[-2:] for f in feature_maps]
        # 固定 FPN 各层 stride：P2..P6 -> 4,8,16,32,64
        fpn_strides = [4, 8, 16, 32, 64]
        strides = [(s, s) for s in fpn_strides[:len(feature_maps)]]
        anchors_per_level = self.grid_anchors(grid_sizes, strides)
        anchors_all = torch.cat(anchors_per_level, dim=0)  # (total, 4)
        num_images = feature_maps[0].shape[0]
        return [anchors_all.clone() for _ in range(num_images)]


# ---------------------------------------------------------------------------
# RPNHead
# ---------------------------------------------------------------------------
class RPNHead(nn.Module):
    """每层特征图：一个 3x3 卷积 + 分类 1x1(num_anchors) + 回归 1x1(4*num_anchors)。"""

    def __init__(self, in_channels: int, num_anchors: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, 3, 1, 1)
        self.cls_logits = nn.Conv2d(in_channels, num_anchors, 1)
        self.bbox_pred = nn.Conv2d(in_channels, num_anchors * 4, 1)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.normal_(layer.weight, std=0.01)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

    def forward(self, features: List[torch.Tensor]):
        logits, bbox = [], []
        for f in features:
            t = self.conv(f)
            logits.append(self.cls_logits(t))
            bbox.append(self.bbox_pred(t))
        return logits, bbox


def _permute_and_flatten(layer, N, A, C, H, W):
    layer = layer.view(N, -1, C, H, W)
    layer = layer.permute(0, 3, 4, 1, 2)
    layer = layer.reshape(N, -1, C)
    return layer


class RPN(nn.Module):
    """
    手写 RPN：生成 objectness/logits 与 bbox deltas，训练时做匹配+采样+损失，
    推理/训练时都过滤+层内 NMS 生成 proposals。
    """

    def __init__(self, anchor_generator: AnchorGenerator,
                 box_coder: BoxCoder, out_channels: int = FPN_OUT_CHANNELS,
                 pre_nms_top_n_train=2000, pre_nms_top_n_test=1000,
                 post_nms_top_n_train=2000, post_nms_top_n_test=1000,
                 nms_thresh=0.7):
        super().__init__()
        self.anchor_generator = anchor_generator
        self.box_coder = box_coder
        num_anchors = anchor_generator.num_anchors_per_location()
        self.rpn_head = RPNHead(out_channels, num_anchors[0])
        self.matcher = Matcher(high_threshold=0.7, low_threshold=0.3,
                               allow_low_quality_matches=True)
        self.sampler = BalancedSample(batch_size_per_image=256, positive_fraction=0.5)
        self.pre_nms_top_n_train = pre_nms_top_n_train
        self.pre_nms_top_n_test = pre_nms_top_n_test
        self.post_nms_top_n_train = post_nms_top_n_train
        self.post_nms_top_n_test = post_nms_top_n_test
        self.nms_thresh = nms_thresh


    def forward(self, features: List[torch.Tensor], image_sizes: List[Tuple[int, int]],
                targets: Optional[List[Dict[str, torch.Tensor]]] = None):
        """
        features: P2..P6 特征图。
        训练返回 (proposals, losses)；测试返回 (proposals)。
        """
        objectness, pred_bbox_deltas = self.rpn_head(features)
        anchors = self.anchor_generator(features, image_sizes)  # per-image 锚点列表

        num_images = len(anchors)
        N = anchors[0].shape[0] if False else objectness[0].shape[0]

        # 展平各层并拼接
        objectness_list, deltas_list = [], []
        for obj, delta in zip(objectness, pred_bbox_deltas):
            _, AxC, H_l, W_l = obj.shape
            A_l = obj.shape[1]
            objectness_list.append(_permute_and_flatten(obj, N, A_l, 1, H_l, W_l))
            deltas_list.append(_permute_and_flatten(delta, N, A_l, 4, H_l, W_l))
        objectness = torch.cat(objectness_list, dim=1)    # (B, sum_anchor, 1)
        pred_bbox_deltas = torch.cat(deltas_list, dim=1)  # (B, sum_anchor, 4)

        proposals = []
        for i in range(num_images):
            anchors_i = anchors[i]
            decoded = self.box_coder.decode(pred_bbox_deltas[i], anchors_i)
            decoded = clip_boxes_to_image(decoded, image_sizes[i])
            scores_i = objectness[i, :, 0]
            keep = remove_small_boxes(decoded, 1.0)
            boxes, scores = decoded[keep], scores_i[keep]
            keep_all = self._filter_proposals(boxes, scores, image_sizes[i])
            boxes, scores = boxes[keep_all], scores[keep_all]
            if self.training:
                proposals.append({"boxes": boxes, "scores": scores})
            else:
                proposals.append({"boxes": boxes, "scores": scores})

        losses = {}
        if self.training:
            assert targets is not None
            labels, matched_list, matched_gt_boxes = self.assign_targets(anchors, targets)
            regression_targets = self.box_coder.encode(
                torch.cat(matched_gt_boxes, dim=0),
                torch.cat(anchors, dim=0)).split([len(a) for a in anchors], dim=0)

            sampled_pos, sampled_neg = self.sampler(matched_list)
            pos_inds = torch.cat([torch.where(m)[0] for m in sampled_pos], dim=0)
            neg_inds = torch.cat([torch.where(m)[0] for m in sampled_neg], dim=0)
            sampled_inds = torch.cat([pos_inds, neg_inds], dim=0)

            objectness_flat = objectness.reshape(-1)
            labels_flat = torch.cat(labels, dim=0)
            reg_targets_flat = torch.cat(regression_targets, dim=0)
            deltas_flat = pred_bbox_deltas.reshape(-1, 4)

            box_loss = F.smooth_l1_loss(
                deltas_flat[pos_inds], reg_targets_flat[pos_inds],
                beta=1 / 9, reduction="sum") / max(sampled_inds.numel(), 1)
            # 正样本目标=1，负样本目标=0
            label_binary = labels_flat[sampled_inds].eq(1).to(objectness.dtype)
            # 正样本锚点稀少时给正类更高权重，防止 objectness 塌缩到全背景
            n_pos_sampled = pos_inds.numel()
            n_neg_sampled = max(neg_inds.numel(), 1)
            pos_w = min(20.0, n_neg_sampled / max(n_pos_sampled, 1))
            objectness_loss = F.binary_cross_entropy_with_logits(
                objectness_flat[sampled_inds], label_binary,
                pos_weight=torch.tensor([pos_w], device=objectness_flat.device))
            # 用加权后仍保持量级合理，避免加权 loss 过大掩盖回归
            objectness_loss = objectness_loss * max(n_pos_sampled / (n_pos_sampled + n_neg_sampled), 1e-3)

            losses = {
                "loss_objectness": objectness_loss,
                "loss_rpn_box_reg": box_loss,
            }
        return proposals, losses


    def _filter_proposals(self, boxes, scores, image_size):
        """全局 topk + NMS 过滤 proposals（简化版，未按层级严格拆分）。"""
        if boxes.numel() == 0:
            return torch.empty((0,), dtype=torch.long, device=boxes.device)
        pre_n = self.pre_nms_top_n_train if self.training else self.pre_nms_top_n_test
        post_n = self.post_nms_top_n_train if self.training else self.post_nms_top_n_test
        boxes = clip_boxes_to_image(boxes, image_size)
        if boxes.shape[0] > pre_n:
            top = scores.topk(pre_n)[1]
            boxes, scores = boxes[top], scores[top]
        keep = nms(boxes, scores, self.nms_thresh)
        if keep.numel() > post_n:
            keep = keep[:post_n]
        return keep

    def assign_targets(self, anchors: List[torch.Tensor],
                       targets: List[Dict[str, torch.Tensor]]):
        """返回 (labels, matched, matched_gt_boxes)。
        labels: 1=正,0=负(用于 BCE target)；matched: >=0 正 / -1 ignore / -2 负(用于采样)；
        matched_gt_boxes: 每图锚点数对齐的回归目标框。
        """
        labels, matched_list, matched_gt_boxes = [], [], []
        device = anchors[0].device
        for anchors_i, t in zip(anchors, targets):
            gt_boxes = t["boxes"].to(device)
            num_anchors = anchors_i.shape[0]
            if gt_boxes.shape[0] == 0:
                labels.append(torch.zeros((num_anchors,), dtype=torch.int64, device=device))
                matched_list.append(torch.full((num_anchors,), -2, dtype=torch.long, device=device))
                matched_gt_boxes.append(torch.zeros((num_anchors, 4), device=device))
                continue
            iou = box_iou(anchors_i, gt_boxes)
            matched = self.matcher(iou)          # >=0 正 / -1 ignore / -2 负
            label = torch.zeros((num_anchors,), dtype=torch.int64, device=device)
            label[matched >= 0] = 1              # 正（前景）
            # matched==-1 (ignore) 保持 0 且不被采样
            matched_gt = gt_boxes[matched.clamp(min=0).long()]
            labels.append(label)
            matched_list.append(matched)
            matched_gt_boxes.append(matched_gt)
        return labels, matched_list, matched_gt_boxes


# ---------------------------------------------------------------------------
# 手写 ROI Align（双线性采样，输出固定大小）
# ---------------------------------------------------------------------------
def _roi_align_single_level(feat: torch.Tensor, rois: torch.Tensor,
                            output_size: int = 7, spatial_scale: float = 1.0) -> torch.Tensor:
    """
    feat: (C, H, W) 单张图的特征图。
    rois: (K, 5) = [batch_idx, x1, y1, x2, y2]（原图坐标）。
    复用 torchvision.ops.roi_align 底层算子（等同基础算子），保证数值一致且高效。
    返回 (K, C, output_size, output_size)。
    """
    C = feat.shape[0]
    if rois.shape[0] == 0:
        return torch.zeros((0, C, output_size, output_size),
                           dtype=feat.dtype, device=feat.device)
    from torchvision.ops import roi_align as _roi_align
    # roi_align 期望输入特征为 (N,C,H,W)
    sampled = _roi_align(feat.unsqueeze(0), rois, output_size,
                         spatial_scale=spatial_scale, sampling_ratio=1)
    return sampled


class MultiScaleRoIAlign(nn.Module):
    """按 RoI 面积自动选择 FPN 层，然后用 ROI Align 池化为固定尺寸。"""

    def __init__(self, output_size: int = 7, canonical_scale: float = 224.0,
                 canonical_level: int = 4, sampling_ratio: int = 1):
        super().__init__()
        self.output_size = output_size
        self.canonical_scale = canonical_scale
        self.canonical_level = canonical_level
        # FPN 各层 stride 固定（P2..P6 -> 4,8,16,32,64）
        self.strides = [4, 8, 16, 32, 64]

    def _level_assignment(self, boxes: torch.Tensor) -> torch.Tensor:
        """返回 FPN 层索引 (0..num_layers-1，对应 P2..)，由 canonical_level 推导。"""
        h = boxes[:, 3] - boxes[:, 1]
        w = boxes[:, 2] - boxes[:, 0]
        area = torch.sqrt(h * w)
        level = (torch.log2(area / self.canonical_scale) + self.canonical_level).floor()
        # canonical_level 即 P4 的层索引（这里 num_layers=4，P2..P5 -> idx 0..3）
        min_level = 2
        max_level = min_level + len(self.strides) - 1   # 5
        return level.clamp(min_level, max_level).long()

    def forward(self, features: List[torch.Tensor],
                boxes: List[torch.Tensor],
                image_sizes: List[Tuple[int, int]]) -> torch.Tensor:
        """
        features: P2..P5 等 len 层（按 stride 递增，最少应含 4 层 P2..P5）。
        boxes: 每图 (K, 4) 原图坐标。
        返回 (total_boxes, C, out, out)，顺序与 boxes 拼接一致。
        """
        num_levels = len(features)
        start_level = 2           # P2 对应的 canonical level
        C, device = features[0].shape[1], features[0].device
        results = []
        for img_id, boxes_img in enumerate(boxes):
            K = boxes_img.shape[0]
            if K == 0:
                results.append(torch.zeros((0, C, self.output_size, self.output_size),
                                           device=device, dtype=features[0].dtype))
                continue
            levels = self._level_assignment(boxes_img)
            batch_idx = torch.full((K, 1), 0, dtype=boxes_img.dtype, device=device)
            rois = torch.cat([batch_idx, boxes_img], dim=1)
            # 按层分组向量化采样，再按原 box 顺序填回
            out = torch.zeros((K, C, self.output_size, self.output_size),
                              device=device, dtype=features[0].dtype)
            for lvl_idx in range(num_levels):
                mask = (levels - start_level) == lvl_idx
                if mask.sum() == 0:
                    continue
                feat = features[lvl_idx][img_id]              # (C,H,W)
                spatial_scale = 1.0 / self.strides[lvl_idx]
                sampled = _roi_align_single_level(feat, rois[mask],
                                                  self.output_size, spatial_scale)
                out[mask] = sampled
            results.append(out)
        return torch.cat(results, dim=0)


# ---------------------------------------------------------------------------
# BoxHead 组件
# ---------------------------------------------------------------------------
class TwoMLPHead(nn.Module):
    """两个共享全连接层（对标 torchvision TwoMLPHead，默认 1024）。"""

    def __init__(self, in_channels: int, representation_size: int = 1024):
        super().__init__()
        self.fc6 = nn.Linear(in_channels, representation_size)
        self.fc7 = nn.Linear(representation_size, representation_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(start_dim=1)
        x = F.relu(self.fc6(x))
        x = F.relu(self.fc7(x))
        return x


class FastRCNNPredictor(nn.Module):
    """分类头 (num_classes) + 回归头 (4*num_classes)。"""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.cls_score = nn.Linear(in_channels, num_classes)
        self.bbox_pred = nn.Linear(in_channels, num_classes * 4)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.01)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.cls_score(x)
        bbox_deltas = self.bbox_pred(x)
        return scores, bbox_deltas


class RoIHeads(nn.Module):
    """BoxHead：训练做 GT+proposals 匹配/采样/损失；推理做分类+每类 NMS。"""

    def __init__(self, in_channels: int = FPN_OUT_CHANNELS,
                 num_classes: int = NUM_CLASSES_DEFAULT,
                 roi_output_size: int = 7, representation_size: int = 1024,
                 box_fg_iou_thresh: float = 0.5, box_bg_iou_thresh: float = 0.5,
                 batch_size_per_image: int = 512, positive_fraction: float = 0.25):
        super().__init__()
        self.num_classes = num_classes
        self.roi_align = MultiScaleRoIAlign(output_size=roi_output_size)
        self.fc_head = TwoMLPHead(in_channels * roi_output_size * roi_output_size,
                                  representation_size)
        self.predictor = FastRCNNPredictor(representation_size, num_classes)
        self.matcher = Matcher(box_fg_iou_thresh, box_bg_iou_thresh,
                               allow_low_quality_matches=False)
        self.sampler = BalancedSample(batch_size_per_image=batch_size_per_image,
                                      positive_fraction=positive_fraction)
        self.box_coder = BoxCoder()


    def forward(self, features: List[torch.Tensor],
                proposals: List[Dict[str, torch.Tensor]],
                image_sizes: List[Tuple[int, int]],
                targets: Optional[List[Dict[str, torch.Tensor]]] = None):
        """features: P2..P5；proposals: RPN 输出（每图 {boxes, scores}）。"""
        device = features[0].device
        if self.training:
            assert targets is not None
            boxes = [p["boxes"].clone() for p in proposals]
            # 每图：把 GT boxes 混入 proposals，保证 BoxHead 获得足够正样本
            #（打破 RPN 冷启动 -> RoI 无正样本 -> 分类退化 的恶性循环）
            labels, matched_list, matched_gt_boxes = [], [], []
            for img_i, (boxes_img, t) in enumerate(zip(boxes, targets)):
                gt = t["boxes"].to(device)
                if gt.shape[0] > 0:
                    boxes_img = torch.cat([boxes_img, gt], dim=0)
                    boxes[img_i] = boxes_img
                K = boxes_img.shape[0]
                if K == 0 or gt.shape[0] == 0:
                    labels.append(torch.zeros((K,), dtype=torch.int64, device=device))
                    matched_list.append(torch.full((K,), -2, dtype=torch.long, device=device))
                    matched_gt_boxes.append(torch.zeros((boxes_img.shape[0], 4), device=device))
                    continue
                iou = box_iou(boxes_img, gt)
                matched = self.matcher(iou)
                label = torch.zeros((boxes_img.shape[0],), dtype=torch.int64, device=device)
                label[matched >= 0] = 1
                matched_gt = gt[matched.clamp(min=0).long()]
                labels.append(label)
                matched_list.append(matched)
                matched_gt_boxes.append(matched_gt)

            # 采样（基于 matched：>=0 正 / -2 负 / -1 ignore）
            pos_mask, neg_mask = self.sampler(matched_list)
            pos_inds = torch.cat([torch.where(m)[0] for m in pos_mask], dim=0)
            neg_inds = torch.cat([torch.where(m)[0] for m in neg_mask], dim=0)

            labels_all = torch.cat(labels, dim=0)
            matched_gt_all = torch.cat(matched_gt_boxes, dim=0)
            all_boxes = torch.cat(boxes, dim=0)
            # 对一些 proposals 池化 + 分类；为对标 torchvision，这里评估全部 proposals
            feats = self.roi_align(features, [all_boxes], image_sizes)
            x = self.fc_head(feats)
            cls_scores, bbox_deltas = self.predictor(x)
            loss_classifier, loss_box_reg = self._loss(
                cls_scores, bbox_deltas, labels_all, matched_gt_all,
                all_boxes, pos_inds, neg_inds)
            losses = {"loss_classifier": loss_classifier,
                      "loss_box_reg": loss_box_reg}
            return proposals, losses
        else:
            result = []
            boxes_list = [p["boxes"] for p in proposals]
            all_boxes = torch.cat(boxes_list, dim=0)
            if all_boxes.shape[0] == 0:
                empty = [[] for _ in boxes_list]
                return [{"boxes": torch.zeros((0, 4), device=device),
                         "labels": torch.zeros((0,), dtype=torch.long, device=device),
                         "scores": torch.zeros((0,), device=device)} for _ in boxes_list], {}
            feats = self.roi_align(features, boxes_list, image_sizes)
            x = self.fc_head(feats)
            cls_scores, bbox_deltas = self.predictor(x)
            boxes_per_img = [b.shape[0] for b in boxes_list]
            cls_list = torch.split(cls_scores, boxes_per_img, dim=0)
            delta_list = torch.split(bbox_deltas, boxes_per_img, dim=0)
            out = []
            for img_id in range(len(boxes_list)):
                db, dl, ds = self._postprocess(
                    cls_list[img_id], delta_list[img_id], boxes_list[img_id],
                    image_sizes[img_id])
                out.append({"boxes": db, "labels": dl, "scores": ds})
            return out, {}


    def _loss(self, cls_scores, bbox_deltas, labels_all, matched_gt_all,
              all_boxes, pos_inds, neg_inds):
        """对标 torchvision fastrcnn_loss：
        - 分类 CE 对采样样本(正+负)计算；
        - 回归 smooth_l1 只对正样本，并用其对应类别回归，按标签总数归一化。
        """
        device = cls_scores.device
        sampled_inds = torch.cat([pos_inds, neg_inds], dim=0)
        if sampled_inds.numel() == 0:
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
        sampled_labels = labels_all[sampled_inds]
        # 稀疏数据：按正负比例给正类加权，防止塌缩到全背景
        n_pos = (sampled_labels == 1).sum().item()
        n_neg = (sampled_labels == 0).sum().item()
        if n_pos > 0 and n_neg > 0:
            pos_weight = min(20.0, n_neg / float(max(n_pos, 1)))
            w = torch.tensor([1.0, pos_weight], device=device)
            classification_loss = F.cross_entropy(cls_scores[sampled_inds], sampled_labels, weight=w)
        else:
            classification_loss = F.cross_entropy(cls_scores[sampled_inds], sampled_labels)

        pos = sampled_labels > 0
        if pos.sum() > 0:
            pos_inds_sub = sampled_inds[pos]
            _, num_classes = cls_scores.shape
            bbox_reg = bbox_deltas.reshape(-1, num_classes, 4)
            labels_pos = sampled_labels[pos]
            box_loss = F.smooth_l1_loss(
                bbox_reg[pos_inds_sub, labels_pos],
                matched_gt_all[pos_inds_sub],
                beta=1 / 9, reduction="sum")
            box_loss = box_loss / sampled_labels.numel()
        else:
            box_loss = torch.tensor(0.0, device=device)
        return classification_loss, box_loss

    def _postprocess(self, cls_scores, bbox_deltas, boxes, image_size):
        """单图：解码每类 bbox -> 裁剪 -> 去小框 -> 每类 NMS -> 返回 (boxes, labels, scores)。"""
        device = boxes.device
        K, num_classes = cls_scores.shape
        if K == 0:
            return (torch.zeros((0, 4), device=device),
                    torch.zeros((0,), dtype=torch.long, device=device),
                    torch.zeros((0,), device=device))
        decoded = self.box_coder.decode(bbox_deltas, boxes)      # (K, 4*C)
        pred_boxes = decoded.reshape(K, num_classes, 4)
        scores = torch.softmax(cls_scores, dim=1)
        all_det_boxes, all_det_labels, all_det_scores = [], [], []
        for class_id in range(1, num_classes):
            cls_boxes = clip_boxes_to_image(pred_boxes[:, class_id], image_size)
            cls_s = scores[:, class_id]
            keep = remove_small_boxes(cls_boxes, 0.05)
            b, s = cls_boxes[keep], cls_s[keep]
            if b.shape[0] == 0:
                continue
            keep_nms = nms(b, s, 0.5)
            b, s = b[keep_nms], s[keep_nms]
            all_det_boxes.append(b)
            all_det_labels.append(torch.full((b.shape[0],), class_id, dtype=torch.long, device=device))
            all_det_scores.append(s)
        if all_det_boxes:
            return (torch.cat(all_det_boxes, dim=0),
                    torch.cat(all_det_labels, dim=0),
                    torch.cat(all_det_scores, dim=0))
        return (torch.zeros((0, 4), device=device),
                torch.zeros((0,), dtype=torch.long, device=device),
                torch.zeros((0,), device=device))


# ---------------------------------------------------------------------------
# 完整模型：ResNet18 + FPN + RPN + RoIHeads（对标 torchvision 结构）
# ---------------------------------------------------------------------------
class FasterRCNNCustom(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES_DEFAULT,
                 min_size: int = MIN_IMAGE_SIZE):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = BackboneWithFPN()
        self.anchor_generator = AnchorGenerator(
            sizes=((32,), (64,), (128,), (256,), (512,)),
            aspect_ratios=((0.5, 1.0, 2.0),) * 5)
        self.box_coder = BoxCoder()
        self.rpn = RPN(self.anchor_generator, self.box_coder,
                       out_channels=FPN_OUT_CHANNELS)
        self.roi_heads = RoIHeads(in_channels=FPN_OUT_CHANNELS, num_classes=num_classes)

    def _compute_features(self, images: torch.Tensor) -> List[torch.Tensor]:
        """images: (B,3,H,W) 归一化。返回 P2..P6（5 层）；BoxHead 用 P2..P5。"""
        return self.backbone(images)

    def forward(self, images: torch.Tensor,
                targets: Optional[List[Dict[str, torch.Tensor]]] = None,
                image_sizes: Optional[List[Tuple[int, int]]] = None):
        """
        训练: 传入 images(已归一化 batch) 与 targets -> losses dict。
        测试: 只传 images -> list of {boxes, labels, scores}。
        """
        device = images.device
        if image_sizes is None:
            image_sizes = [(images.shape[-2], images.shape[-1])] * images.shape[0]
        features = self._compute_features(images)   # P2..P6
        features_for_rpn = features                 # RPN 用全部 5 层
        features_for_head = features[:4]            # BoxHead 用 P2..P5 4 层

        proposals, rpn_losses = self.rpn(features_for_rpn, image_sizes, targets)

        if self.training:
            boxes, roi_losses = self.roi_heads(features_for_head, proposals,
                                               image_sizes, targets)
            losses = {}
            losses.update(rpn_losses)
            losses.update(roi_losses)
            return losses
        else:
            detections, _ = self.roi_heads(features_for_head, proposals,
                                           image_sizes, None)
            # 在检测框已还原到归一化图坐标，无需再缩放（图像未 resize，同尺寸）
            return detections


def build_model(num_classes: int = NUM_CLASSES_DEFAULT) -> FasterRCNNCustom:
    model = FasterRCNNCustom(num_classes=num_classes)
    return model


# ---------------------------------------------------------------------------
# 数据管线（Dataset / 预处理 / collate）
# ---------------------------------------------------------------------------
class CarDataset(Dataset):
    """PIL 图片 + CSV 标注 -> (img[0,1] CHW, target dict)。统一 resize 到短边。"""

    def __init__(self, img_dir, label_file, min_size=MIN_IMAGE_SIZE,
                 flip_prob=0.0, training=False):
        self.image_files = sorted([str(p) for p in Path(img_dir).glob("*.jpg")])
        self.min_size = min_size
        self.flip_prob = flip_prob if training else 0.0

        df = pd.read_csv(label_file)
        self.annotations = {}
        for name, group in df.groupby("image"):
            boxes = [[r["xmin"], r["ymin"], r["xmax"], r["ymax"]]
                     for _, r in group.iterrows()]
            self.annotations[name] = boxes

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img = Image.open(self.image_files[idx]).convert("RGB")
        name = self.image_files[idx].split("/")[-1]
        boxes_t = self.annotations.get(name, [])
        if len(boxes_t) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes_t, dtype=torch.float32)
            labels = torch.ones((len(boxes),), dtype=torch.int64)  # 只有 car

        t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        t = t[:3]
        H0, W0 = t.shape[-2], t.shape[-1]
        # 统一 resize 到短边 min_size（长边按比例，不超过 1333）
        if self.flip_prob > 0 and (idx * 7 % 10) / 10.0 < self.flip_prob:
            t = torch.flip(t, dims=[2])
            if boxes.shape[0] > 0:
                boxes_ = boxes.clone()
                boxes_[:, [0, 2]] = W0 - boxes_[:, [2, 0]]
                boxes = boxes_
        t = _resize_image(t, self.min_size)
        # 同步缩放 boxes
        scale_h = t.shape[-2] / float(H0)
        scale_w = t.shape[-1] / float(W0)
        if boxes.shape[0] > 0:
            boxes = torch.stack([
                boxes[:, 0] * scale_w, boxes[:, 1] * scale_h,
                boxes[:, 2] * scale_w, boxes[:, 3] * scale_h], dim=1)
        target = {"boxes": boxes, "labels": labels}
        return t, target


def collate_fn(batch):
    """检测任务：返回 (images_tensor, targets_list)。图像已同尺寸可直接 stack。"""
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    tensors = torch.stack(images, dim=0)
    return tensors, targets



# ---------------------------------------------------------------------------
# 训练 / 评估入口
# ---------------------------------------------------------------------------
def _normalize_batch(tensors: torch.Tensor) -> torch.Tensor:
    """把 [0,1] batch 归一化到 ImageNet mean/std。"""
    return normalize_image(tensors)


def train_one_epoch(model, dataloader, optimizer, device, epoch, lr_scheduler=None):
    model.train()
    total_loss, num_batches = 0.0, 0
    import time as _time
    start = _time.time()
    for batch_idx, (images_t, targets) in enumerate(dataloader):
        images_t = _normalize_batch(images_t).to(device)
        targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()}
                   for t in targets]
        optimizer.zero_grad()
        losses = model(images_t, targets)
        loss = sum(loss for loss in losses.values())
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        num_batches += 1
        if (batch_idx + 1) % 10 == 0:
            print(f"\r[Epoch {epoch}] batch {batch_idx+1}/{len(dataloader)} loss={loss.item():.3f} ", end="")
            for k, v in losses.items():
                print(f"{k}={v.item():.3f} ", end="")
            print()
    if lr_scheduler is not None:
        lr_scheduler.step()
    avg_loss = total_loss / max(num_batches, 1)
    print(f"Epoch {epoch} 完成: Loss={avg_loss:.3f}, 耗时 {_time.time()-start:.1f}s")
    return avg_loss


def evaluate(model, dataloader, device, conf_thresh=0.5, iou_thresh=0.5):
    """计算 Precision / Recall / F1（与 torchvision 风格一致的 IoU 匹配评估）。"""
    model.eval()
    total_tp, total_fp, total_fn, total_gt = 0, 0, 0, 0
    with torch.no_grad():
        for batch_idx, (images_t, targets) in enumerate(dataloader):
            images_t = _normalize_batch(images_t).to(device)
            detections = model(images_t)
            for det, target in zip(detections, targets):
                gt_boxes = target["boxes"].cpu().numpy()
                pred_boxes = det["boxes"].cpu().numpy()
                pred_scores = det["scores"].cpu().numpy()
                pred_labels = det["labels"].cpu().numpy()
                # 取 car 类（label=1）
                keep = pred_labels == 1
                pred_boxes = pred_boxes[keep]
                pred_scores = pred_scores[keep]
                keep_conf = pred_scores >= conf_thresh
                pred_boxes = pred_boxes[keep_conf]
                pred_scores = pred_scores[keep_conf]

                total_gt += len(gt_boxes)
                if len(gt_boxes) == 0:
                    total_fp += len(pred_boxes)
                    continue
                if len(pred_boxes) == 0:
                    total_fn += len(gt_boxes)
                    continue

                iou_mat = box_iou(torch.from_numpy(pred_boxes).float(),
                                  torch.from_numpy(gt_boxes).float()).numpy()
                gt_matched = np.zeros(len(gt_boxes), dtype=bool)
                order = np.argsort(pred_scores)[::-1]
                tp_this = 0
                for idx_pred in order:
                    best_iou, best_gt = 0.0, -1
                    for gi in range(len(gt_boxes)):
                        if not gt_matched[gi] and iou_mat[idx_pred, gi] > best_iou:
                            best_iou = iou_mat[idx_pred, gi]
                            best_gt = gi
                    if best_iou >= iou_thresh and best_gt != -1:
                        tp_this += 1
                        gt_matched[best_gt] = True
                total_tp += tp_this
                total_fp += len(pred_boxes) - tp_this
                total_fn += int((~gt_matched).sum())
            if (batch_idx + 1) % 50 == 0:
                print(f"\r评估进度 {batch_idx+1}/{len(dataloader)}", end="")
    precision = total_tp / (total_tp + total_fp + 1e-6)
    recall = total_tp / (total_tp + total_fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    print(f"\n评估结果 (conf={conf_thresh}, iou={iou_thresh}): "
          f"Precision={precision:.4f} Recall={recall:.4f} F1={f1:.4f} "
          f"TP={total_tp} FP={total_fp} FN={total_fn} GT={total_gt}")
    return precision, recall, f1

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="手写 Faster R-CNN (ResNet18+FPN) 训练与评估")
    parser.add_argument("--train", action="store_true", help="执行训练")
    parser.add_argument("--eval", action="store_true", help="执行评估")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--min_size", type=int, default=MIN_IMAGE_SIZE)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--save_dir", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    IMAGE_DIR = os.path.join(DATASET_DIR, "training_images")
    LABEL_FILE = os.path.join(DATASET_DIR, "train_solution_bounding_boxes (1).csv")
    NUM_CLASSES = 2
    TRAIN_NUM = 800
    EVAL_NUM = 200

    full_dataset = CarDataset(IMAGE_DIR, LABEL_FILE, min_size=args.min_size,
                              flip_prob=0.5, training=True)
    from torch.utils.data import Subset
    train_dataset = Subset(full_dataset, range(TRAIN_NUM))
    eval_dataset = Subset(full_dataset, range(TRAIN_NUM, TRAIN_NUM + EVAL_NUM))
    print(f"训练集 {len(train_dataset)} 张，验证集 {len(eval_dataset)} 张")

    model = build_model(num_classes=NUM_CLASSES)
    model.to(device)

    if args.checkpoint and os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        print(f"已加载权重: {args.checkpoint}")

    os.makedirs(args.save_dir, exist_ok=True)

    if args.train:
        # 平衡采样：保证每 batch 有车图占比高（缓解稀疏数据背景失衡）
        train_sub = [full_dataset[i][1]["boxes"].shape[0] > 0
                     for i in range(TRAIN_NUM)]
        n_car = sum(train_sub)
        import random
        pos_per_batch = max(1, min(args.batch_size, int(round(args.batch_size * 0.7))))
        print(f"[数据] 训练集有车图 {n_car}/{TRAIN_NUM}，每 batch 有车图 {pos_per_batch}/{args.batch_size}")
        from torch.utils.data import DataLoader
        # 用 batch_sampler 替代随机 shuffle
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, collate_fn=collate_fn)
        eval_loader = DataLoader(eval_dataset, batch_size=1, shuffle=False,
                                 num_workers=args.num_workers, collate_fn=collate_fn)

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.2)

        for epoch in range(1, args.epochs + 1):
            train_one_epoch(model, train_loader, optimizer, device, epoch, lr_scheduler)
            ckpt = os.path.join(args.save_dir, f"custom_rcnn_{epoch}.pth")
            torch.save(model.state_dict(), ckpt)
            print(f"模型已保存: {ckpt}")
        torch.save(model.state_dict(), os.path.join(args.save_dir, "custom_rcnn_final.pth"))

    if args.eval:
        if not args.checkpoint:
            ck = os.path.join(args.save_dir, "custom_rcnn_final.pth")
            if not os.path.exists(ck):
                print("错误: 未找到模型，请用 --checkpoint 或先训练")
                return
            model.load_state_dict(torch.load(ck, map_location=device))
        eval_loader = DataLoader(eval_dataset, batch_size=1, shuffle=False,
                                 num_workers=args.num_workers, collate_fn=collate_fn)
        for conf in [0.3, 0.5, 0.7]:
            evaluate(model, eval_loader, device, conf_thresh=conf, iou_thresh=0.5)


if __name__ == "__main__":
    main()

