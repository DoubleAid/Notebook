import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import os
import pandas as pd
from torchvision import transforms, models
import torch
import torch.nn as nn
import torch.nn.functional as F

# 还是要使用数据增强增加正样本
from PIL import Image
import random

# resolution = 224      # 使用小分辨率会导致输出的tensor过小，rect 趋近于 0
resolution = 800        # 使用大分辨率

class CarDataset(Dataset):
    def __init__(self, img_dir, label_file):
        self.img_dir = Path(img_dir)
        self.label_file = Path(label_file)
        self.image_files = sorted([f for f in self.img_dir.glob("*.jpg")])
        print(f"共有图片 {len(self.image_files)}")
        
        self.annotations = {}
        df = pd.read_csv(self.label_file)
        print(f"标注文件加载成功，共有 {len(df)} 行数据")
        
        for image_name, group in df.groupby('image'):
            boxes = []
            for _, row in group.iterrows():
                xmin = int(row["xmin"])
                ymin = int(row["ymin"])
                xmax = int(row["xmax"])
                ymax = int(row["ymax"])
                boxes.append([xmin, ymin, xmax, ymax])
            self.annotations[image_name] = boxes

        self.transforms = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((resolution, resolution)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet 标准均值
                                std=[0.229, 0.224, 0.225])   # ImageNet 标准标准差
        ])
    
    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # 读取图片
        img_path = str(self.image_files[idx])
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        file_name = img_path.split('/')[-1]
        boxes = self.annotations.get(file_name, [])
        return self.transforms(img_rgb), img_rgb, boxes
    
    def show(self, idx):
        img_tensor, img_rgb, boxes = self.__getitem__(idx)
        for box in boxes:
            xmin, ymin, xmax, ymax = box
            cv2.rectangle(img_rgb, (xmin, ymin), (xmax, ymax), color=(255, 0, 0), thickness=2)
            cv2.putText(img_rgb, "car", (xmin, ymin-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        plt.figure(figsize=(10, 8))
        plt.imshow(img_rgb)
        plt.axis('off')
        plt.show()


class RoiPool(nn.Module):
    """
    RoI Pooling：合并版
    输入：
      feature_maps: (N, C, H, W)
      rois: (total_rois, 5)  [batch_idx, x1, y1, x2, y2]
    输出：
      (total_rois, C, 7, 7)
    """
    def __init__(self, output_size=(7, 7), spatial_scale=1/32):
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale

    def forward(self, feature_maps, rois):
        N, C, H, W = feature_maps.shape
        outputs = []

        for roi in rois:
            batch_idx = int(roi[0].item())
            x1 = int(roi[1].item() * self.spatial_scale)
            y1 = int(roi[2].item() * self.spatial_scale)
            x2 = int(roi[3].item() * self.spatial_scale)
            y2 = int(roi[4].item() * self.spatial_scale)

            # 边界保护
            x1 = max(0, min(x1, W-1))
            x2 = max(0, min(x2, W-1))
            y1 = max(0, min(y1, H-1))
            y2 = max(0, min(y2, H-1))

            if x1 >= x2 or y1 >= y2:
                feat = torch.zeros(C, *self.output_size).to(feature_maps.device)
            else:
                feat = feature_maps[batch_idx, :, y1:y2, x1:x2]
                feat = F.adaptive_max_pool2d(feat.unsqueeze(0), self.output_size).squeeze(0)
            outputs.append(feat)
        return torch.stack(outputs) # (total_rois, C, 7, 7)


class FastRCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # 1. 共享卷积骨干（Backbone）
        # 还是使用 R-CNN 里的 ResNet18 前半部分来用
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(model.children())[:-2])

        # 2. RoI Pooling 层（核心改进！）
        # 作用：将任意大小的候选框在特征图上对应的区域，池化成固定尺寸（如 7x7）
        self.roi_pooling = RoiPool(output_size=(7, 7), spatial_scale=1/32)

        # 两个全连接层降维
        self.fc1 = nn.Linear(512 * 7 * 7, 4096)
        self.fc2 = nn.Linear(4096, 4096)

        self.cls_score = nn.Linear(4096, 1)
        self.bbox_pred = nn.Linear(4096, 4)

    def forward(self, images, rois):
        """
        images: (N, 3, H, W)
        rois: (total_num, 5)  [batch_idx, x1, y1, x2, y2]
        """
        # 1. 整张图过一次 CNN -> 共享特征图
        feature_map = self.backbone(images)  # (N, 512, H', W')

        # 2. RoI Pooling
        roi_feats = self.roi_pooling(feature_map, rois)  # (total_num, 512, 7, 7)

        # 3. 展平
        roi_feats = roi_feats.view(roi_feats.size(0), -1) # (total_num, 25088)

        # 4. 降维
        x = F.relu(self.fc1(roi_feats))
        x = F.relu(self.fc2(x))

        cls_scores = torch.sigmoid(self.cls_score(x))
        bbox_preds = self.bbox_pred(x)

        return cls_scores, bbox_preds


class FastRCNNLoss(nn.Module):
    def __init__(self, lambda_reg=1.0):
        super().__init__()
        self.lambda_reg = lambda_reg

    def forward(self, cls_pred, bbox_pred, roi_labels, roi_targets, sample_weights):
        """
        cls_pred: (total_rois, 1)
        bbox_pred: (total_rois, 4)
        roi_labels: (total_rois,) 1=汽车, 0=背景
        roi_targets: (total_rois, 4)
        sample_weights: (total_rois,) 1=有效, 0=丢弃
        """
        # 只考虑有效样本
        valid_mask = sample_weights == 1
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, requires_grad=True)
        
        cls_pred = cls_pred[valid_mask].squeeze(1)
        bbox_pred = bbox_pred[valid_mask]
        roi_labels = roi_labels[valid_mask]
        roi_targets = roi_targets[valid_mask]

        # 分类损失（二元交叉熵）
        cls_loss = F.binary_cross_entropy(cls_pred, roi_labels.float())

        # 回归损失（只对正样本）
        pos_mask = roi_labels == 1
        if pos_mask.sum() > 0:
            bbox_pred_pos = bbox_pred[pos_mask]
            roi_targets_pos = roi_targets[pos_mask]
            reg_loss = F.smooth_l1_loss(bbox_pred_pos, roi_targets_pos, reduction='mean')
        else:
            reg_loss = torch.tensor(0.0, device=bbox_pred.device)

        total_loss = cls_loss + self.lambda_reg * reg_loss
        return total_loss, cls_loss, reg_loss


# 把其他辅助的函数都添加上
def selective_search(img, mode='fast', max_proposals=500):
    """生成候选区域"""
    cv2.setUseOptimized(True)
    cv2.setNumThreads(0)

    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    if mode == "fast":
        ss.switchToSelectiveSearchFast()
    else:
        ss.switchToSelectiveSearchQuality()
    rects = ss.process()
    # 限制数量，并过滤太小的框
    proposals = []
    for rect in rects[:max_proposals]:
        x, y, w, h = rect
        proposals.append([x, y, x+w, y+h])
    return np.array(proposals)

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    inter = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union

def compute_iou_matrix(boxes1, boxes2):
    N = len(boxes1)
    M = len(boxes2)
    if N == 0 or M == 0:
        return torch.zeros((N, M))
    
    boxes1 = torch.tensor(boxes1, dtype=torch.float32)
    boxes2 = torch.tensor(boxes2, dtype=torch.float32)
    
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

def compute_bbox_regression_target(roi, gt_box):
    roi_x1, roi_y1, roi_x2, roi_y2 = roi
    gt_x1, gt_y1, gt_x2, gt_y2 = gt_box
    
    roi_cx = (roi_x1 + roi_x2) / 2
    roi_cy = (roi_y1 + roi_y2) / 2
    roi_w = roi_x2 - roi_x1
    roi_h = roi_y2 - roi_y1
    
    gt_cx = (gt_x1 + gt_x2) / 2
    gt_cy = (gt_y1 + gt_y2) / 2
    gt_w = gt_x2 - gt_x1
    gt_h = gt_y2 - gt_y1
    
    dx = (gt_cx - roi_cx) / roi_w
    dy = (gt_cy - roi_cy) / roi_h
    dw = np.log(gt_w / roi_w + 1e-6)
    dh = np.log(gt_h / roi_h + 1e-6)
    
    return [dx, dy, dw, dh]

def assign_labels_to_rois(rois, gt_boxes, pos_iou_thresh=0.5, neg_iou_thresh=0.3):
    """
    Return:
        roi_labels:     标记候选框是正样本还是负样本
        roi_targets:    候选框对应的真实框和候选框的差值
        sample_weights: 该框是否是有效样本 1 有效, 0抛弃
    """
    total_rois = len(rois)
    num_gt = len(gt_boxes)
    
    if total_rois == 0:
        return [], [], []
    
    # 计算 IoU 矩阵
    if num_gt > 0:
        iou_matrix = compute_iou_matrix(rois, gt_boxes)
        max_iou, max_iou_idx = iou_matrix.max(dim=1)
        max_iou = max_iou.numpy()
        max_iou_idx = max_iou_idx.numpy()
    else:
        max_iou = np.zeros(total_rois)
        max_iou_idx = np.zeros(total_rois, dtype=np.int64)
    
    # 分配标签
    roi_labels = np.zeros(total_rois, dtype=np.int64)
    sample_weights = np.ones(total_rois, dtype=np.float32)
    
    pos_mask = max_iou > pos_iou_thresh
    roi_labels[pos_mask] = 1
    
    neg_mask = max_iou < neg_iou_thresh
    roi_labels[neg_mask] = 0
    
    discard_mask = (max_iou >= neg_iou_thresh) & (max_iou <= pos_iou_thresh)
    sample_weights[discard_mask] = 0
    
    # 计算回归目标
    roi_targets = np.zeros((total_rois, 4), dtype=np.float32)
    for i in range(total_rois):
        if sample_weights[i] == 1 and roi_labels[i] == 1:
            gt_box = gt_boxes[max_iou_idx[i]]
            target = compute_bbox_regression_target(rois[i], gt_box)
            roi_targets[i] = np.array(target).flatten()
    
    return roi_labels, roi_targets, sample_weights


def assign_labels_to_rois_with_sampling(roi_rects, gt_boxes, pos_iou_thresh=0.5, neg_iou_thresh=0.3, pos_sample_ratio=0.3):
    """
    Return:
        roi_rects:      更新后的候选框
        roi_labels:     标记候选框是正样本还是负样本
        roi_targets:    候选框对应的真实框和候选框的差值
    """
    roi_labels, roi_targets, sample_weights = assign_labels_to_rois(roi_rects, gt_boxes, pos_iou_thresh, neg_iou_thresh)
    valid_mask = sample_weights == 1
    if valid_mask.sum() == 0:
        return [], [], []
    
    roi_rects = roi_rects[valid_mask]
    roi_labels = roi_labels[valid_mask]
    roi_targets = roi_targets[valid_mask]

    pos_idx = np.where(roi_labels == 1)[0]
    neg_idx = np.where(roi_labels == 0)[0]
    if len(pos_idx) > 0:
        # 计算需要的负样本数量
        n_neg = int(len(pos_idx) * (1 - pos_sample_ratio) / pos_sample_ratio)

        # 如果负样本不够，全部保留，否则随机采样
        if n_neg >= len(neg_idx):
            selected_neg_idx = neg_idx
        else:
            selected_neg_idx = np.random.choice(neg_idx, n_neg, replace=False)

        # 更新正负样本
        balanced_idx = np.concatenate([pos_idx, selected_neg_idx])
        np.random.shuffle(balanced_idx)

        roi_rects = roi_rects[balanced_idx]
        roi_labels = roi_labels[balanced_idx]
        roi_targets = roi_targets[balanced_idx]
    else:
        print("没有正样本，无法平衡")
    return roi_rects, roi_labels, roi_targets


# 2. 数据增强，图片翻转，旋转，候选框偏移，增大或者缩小，增加正样本的数量
def augment_positive_samples(img_shape, gt_boxes, num_aug_per_box=10):
    """
    对真实框进行数据增强，生成更多正样本

    Args:
        image: 原始图片 (RGB)
        gt_boxes: 真实边界框列表
        num_aug_per_box: 每个真实框生成多少个增强样本
    
    Returns:
        augmented_features: 增强后的特征
        augmented_labels: 对应的标签 (全部为1)
    """
    augmented = []
    h, w = img_shape[:2]

    gt_boxes = np.array(gt_boxes, dtype=np.float32)
    if gt_boxes.ndim == 3:
        gt_boxes = gt_boxes.reshape(-1, 4)
    
    for x1, y1, x2, y2 in gt_boxes:
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        bw = x2 - x1
        bh = y2 - y1

        augmented.append([x1, y1, x2, y2])

        # 生成多个增强样本
        for _ in range(num_aug_per_box):
            # 1. 随机偏移 (±10%)
            dx = int(random.uniform(-0.1, 0.1) * bw)
            dy = int(random.uniform(-0.1, 0.1) * bh)
            dw = np.random.uniform(0.9, 1.1)
            dh = np.random.uniform(0.9, 1.1)

            new_x1 = max(0, cx - bw/2 * dw + dx)
            new_y1 = max(0, cy - bh/2 * dh + dy)
            new_x2 = min(w, cx + bw/2 * dw + dx)
            new_y2 = min(h, cy + bh/2 * dh + dy)

            augmented.append([new_x1, new_y1, new_x2, new_y2])
    return np.array(augmented, dtype=np.float32)

def nms(boxes, scores, iou_threshold=0.5):
    """
    非极大值抑制（NMS）
    boxes: (N, 4) [x1, y1, x2, y2] 原图坐标
    scores: (N,) 置信度
    iou_threshold: IoU 阈值，高于此值的重叠框被抑制
    返回: 保留的索引列表
    """
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes, dtype=np.float32)
    scores = np.array(scores, dtype=np.float32)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    # 按置信度从高到低排序
    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)

        # 计算当前框与其余框的 IoU
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        # 保留 IoU 低于阈值的框
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


def apply_bbox_regression(rois, bbox_preds):
    """
    应用边界框回归，把候选框修正到更精确的位置
    rois: (N, 4) [x1, y1, x2, y2] 原图坐标
    bbox_preds: (N, 4) [dx, dy, dw, dh]
    返回: 修正后的框 (N, 4)
    """
    rois = np.array(rois, dtype=np.float32)
    bbox_preds = np.array(bbox_preds, dtype=np.float32)

    x1 = rois[:, 0]
    y1 = rois[:, 1]
    x2 = rois[:, 2]
    y2 = rois[:, 3]
    w = x2 - x1
    h = y2 - y1
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    dx, dy, dw, dh = bbox_preds[:, 0], bbox_preds[:, 1], bbox_preds[:, 2], bbox_preds[:, 3]
    new_cx = cx + dx * w
    new_cy = cy + dy * h
    new_w = w * np.exp(dw)
    new_h = h * np.exp(dh)

    new_x1 = new_cx - new_w / 2
    new_y1 = new_cy - new_h / 2
    new_x2 = new_cx + new_w / 2
    new_y2 = new_cy + new_h / 2
    return np.stack([new_x1, new_y1, new_x2, new_y2], axis=1)


from torch.utils.data import Subset


DATASET_DIR = "/home/user-g463/Code/LocalNote/percept/03_car_object_detection/data"
image_dir = os.path.join(DATASET_DIR, "training_images")
label_file = os.path.join(DATASET_DIR, "train_solution_bounding_boxes (1).csv")
car_dataset = CarDataset(image_dir, label_file)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# subset = Subset(car_dataset, range(701, 1000))
subset = Subset(car_dataset, range(100))

dataloader = DataLoader(subset, batch_size=1, shuffle=True, num_workers=0)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FastRCNN().to(device)

model.load_state_dict(torch.load("./model/fast_rcnn_10.pth", map_location=device))

model.eval()

# 计算缩放比例
_, img_rgb, _ = car_dataset[0]
img_h, img_w = img_rgb.shape[:2]
scale_x = resolution / img_w
scale_y = resolution / img_h

# ============ 真正的目标检测评估（NMS + IoU 匹配 GT） ============
CONF_THRESH = 0.5      # 置信度阈值
IOU_THRESH = 0.5       # 判定 TP 的 IoU 阈值
NMS_THRESH = 0.5       # NMS 抑制阈值
USE_REGRESSION = True  # 是否应用 bbox 回归

total_tp = 0
total_fp = 0
total_fn = 0
total_gt = 0

with torch.no_grad():
    for batch_idx, (img_tensor, img_rgb, gt_boxes) in enumerate(dataloader):
        print(f"\rprocess {batch_idx}/{len(dataloader)}", end="")

        # 生成候选区域（原图坐标）
        img_rgb = img_rgb.squeeze(0).cpu().numpy()
        roi_rects = selective_search(img_rgb, max_proposals=500)  # (N, 4) 原图坐标
        if len(roi_rects) == 0:
            total_fn += len(gt_boxes)
            total_gt += len(gt_boxes)
            continue

        # 缩放到输入空间
        rot_rects_scaled = roi_rects.astype(np.float32)
        rot_rects_scaled[:, [0, 2]] = rot_rects_scaled[:, [0, 2]] * scale_x
        rot_rects_scaled[:, [1, 3]] = rot_rects_scaled[:, [1, 3]] * scale_y
        roi_rects_scaled = np.clip(rot_rects_scaled, 0, resolution)

        # 构造 roi
        batch_indices = np.full((len(roi_rects_scaled), 1), 0, dtype=np.float32)
        rois = np.concatenate([batch_indices, roi_rects_scaled], axis=1)
        rois = torch.tensor(rois, dtype=torch.float32).to(device)

        # 前向传播
        img_tensor = img_tensor.to(device)
        cls_scores, bbox_preds = model(img_tensor, rois)
        cls_scores = cls_scores.squeeze(1).cpu().numpy()
        bbox_preds = bbox_preds.cpu().numpy()

        # 1. 筛选置信度 > 阈值的候选框
        pos_mask = cls_scores > CONF_THRESH
        if pos_mask.sum() == 0:
            total_fn += len(gt_boxes)
            total_gt += len(gt_boxes)
            continue

        pos_boxes = roi_rects[pos_mask]          # 原图坐标
        pos_scores = cls_scores[pos_mask]
        pos_preds = bbox_preds[pos_mask]

        # 2. 应用 bbox 回归（在原图坐标上修正框位置）
        if USE_REGRESSION:
            pos_boxes = apply_bbox_regression(pos_boxes, pos_preds)

        # 3. NMS 去重（消除同一目标的多个重叠框）
        keep = nms(pos_boxes, pos_scores, iou_threshold=NMS_THRESH)
        final_boxes = pos_boxes[keep]

        # 4. 用 IoU 匹配 GT，统计 TP/FP/FN
        gt_boxes = np.array(gt_boxes, dtype=np.float32).reshape(-1, 4)
        gt_matched = [False] * len(gt_boxes)

        for box in final_boxes:
            best_iou = 0
            best_idx = -1
            for gi, gt_box in enumerate(gt_boxes):
                iou = compute_iou(box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gi
            # IoU > 阈值 且 该 GT 未被匹配 -> TP，否则 FP
            if best_iou >= IOU_THRESH and not gt_matched[best_idx]:
                total_tp += 1
                gt_matched[best_idx] = True
            else:
                total_fp += 1

        # 未被匹配的 GT 记为 FN
        total_fn += sum(1 for m in gt_matched if not m)
        total_gt += len(gt_boxes)

precision = total_tp / (total_tp + total_fp + 1e-6)
recall = total_tp / (total_tp + total_fn + 1e-6)
f1 = 2 * precision * recall / (precision + recall + 1e-6)

print(f"\n测试结果 (NMS + IoU 匹配 GT):")
print(f"   Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"   Recall:    {recall:.4f} ({recall*100:.2f}%)")
print(f"   F1:        {f1:.4f}")
print(f"   TP={total_tp}, FP={total_fp}, FN={total_fn}, GT总数={total_gt}")

