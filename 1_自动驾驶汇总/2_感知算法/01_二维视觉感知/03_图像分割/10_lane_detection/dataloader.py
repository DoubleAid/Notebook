"""TuSimple 车道线数据集读取

数据集目录结构(通过 kagglehub 下载 manideep1108/tusimple, 见 download.py):

    <root>/train_set/
        clips/<clip>/<frame_id>/<1..20>.jpg     # 每段 clip 20 帧, 只有第 20 帧有标注
        label_data_0313.json / label_data_0531.json / label_data_0601.json
        seg_label/<clip>/<frame_id>/20.png      # 官方实例标注, 像素值 0/1/2/3/4/5
    <root>/test_set/
        clips/...
        test_tasks_0627.json

真实数据情况(实测):
    train_set 一共 3626 段序列(0313-1: 1355, 0313-2: 1503, 0531: 358, 0601: 410),
    label_data_*.json 一帧一行共 3626 行, seg_label 里只有 20.png 一共 6408 个
    (多出来的属于 test_set 的那部分), 所以训练样本数就是 3626 张带标注的图。

两种标注都能转成 SegFormer 需要的语义分割 mask:

1. seg_label 的实例 png
   - 1/2/3/4 -> 车道线(当前视图最多 4 条)
   - 5       -> 换道场景出现的第 5 条车道线, 按官方 readme 归为忽略区域
2. label_data_xxxx.json 的折线点(seg_label 缺失时的兜底方案)
   - 用 (x, h_sample) 折线画出车道线点, 再按车道线宽度膨胀成 mask

注意: 输入尺寸按 (宽, 高) 记录在 origin_size / image_size 中, 但所有 Tensor 都按
PyTorch 的 (H, W) 排布, 避免 (H, W) 与 (W, H) 混淆。
"""

import json
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF


# 数据集根目录(kagglehub 的缓存目录)
DEFAULT_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "datasets/manideep1108/tusimple/versions/5/TUSimple",
)

# num_classes = 3 时: 0 背景, 1 车道线, 2 忽略区域(损失里不参与计算)
IGNORE_INDEX = 255
NUM_CLASSES = 3

# 每个序列(clip)只有第 20 帧有标注, seg_label 里的实例标注也是 20.png
LABEL_FRAME = 20

# 车道线在原始 1280x720 图像上的像素宽度, 用来把折线膨胀成 mask
LANE_DRAW_WIDTH = 9


def _read_label_dict(label_file):
    """读取 label_data_xxxx.json, 返回 {raw_file: label_dict}"""
    labels = {}
    with open(label_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            label = json.loads(line)
            labels[label["raw_file"]] = label
    return labels
def _draw_lane_mask(label, image_size, origin_size=None):
    """把 label_data 中的车道线折线画成 mask

    参数:
        label: 一行 label_data, 包含 lanes 和 h_samples
        image_size: (H, W) 输出 mask 的大小
        origin_size: (W, H) 标注所在的原始图像大小, 用于把坐标缩放到 image_size,
                     None 表示不缩放
    返回:
        mask: np.ndarray (H, W), 取值 0 或 1, dtype 为 uint8
    """
    height, width = image_size
    mask = np.zeros((height, width), dtype=np.uint8)

    if origin_size is not None:
        scale_x = width / origin_size[0]
        scale_y = height / origin_size[1]
    else:
        scale_x = scale_y = 1.0

    for lane in label["lanes"]:
        # -2 表示该 h_sample 上没有车道线, 只保留有效点
        points = [
            (x, h)
            for x, h in zip(lane, label["h_samples"])
            if x != -2 and x > 0 and h != -2
        ]
        if len(points) < 2:
            continue
        points = [(int(round(x * scale_x)), int(round(h * scale_y))) for x, h in points]

        # 用上一点和下一点连成的线段判断当前点的方向:
        # 竖直方向的车道线直接按宽度画, 倾斜(远处接近水平)时按斜率补偿宽度
        for index in range(1, len(points) - 1):
            previous_x, previous_h = points[index - 1]
            current_x, current_h = points[index]
            next_x, next_h = points[index + 1]

            dy1 = current_h - previous_h
            dy2 = next_h - current_h
            if dy1 == 0 or dy2 == 0:
                half_width = max(1, LANE_DRAW_WIDTH // 2)
            else:
                slope1 = abs((current_x - previous_x) / dy1)
                slope2 = abs((next_x - current_x) / dy2)
                half_width = int(round(LANE_DRAW_WIDTH / (slope1 + slope2 + 1e-6))) + 1

            row_start = max(0, min(previous_h, current_h) + 1)
            row_end = min(height, max(previous_h, current_h))
            for h in range(row_start, row_end):
                mask[h, max(0, current_x - half_width):max(0, current_x + half_width + 1)] = 1

        # 折线的两个端点单独补一次
        for x, h in (points[0], points[-1]):
            row_start = max(0, h - LANE_DRAW_WIDTH // 2)
            row_end = min(height, h + LANE_DRAW_WIDTH // 2 + 1)
            col_start = max(0, x - LANE_DRAW_WIDTH // 2)
            col_end = min(width, x + LANE_DRAW_WIDTH // 2 + 1)
            mask[row_start:row_end, col_start:col_end] = 1

    return mask


def _frame_number(name):
    return int(os.path.splitext(name)[0])


def build_tusimple_samples(
    root,
    split="train",
    label_files=("label_data_0313.json", "label_data_0531.json", "label_data_0601.json"),
    test_task_file="test_tasks_0627.json",
    verbose=True,
):
    """构建样本列表, 每个元素是一个描述单张图的字典

    split='train': 遍历 label_data_xxxx.json, 每个序列(clip)的最后一帧带实例分割标注
    split='test' : 只有图片, 用于可视化推理结果
    """
    train_set = os.path.join(root, "train_set")
    test_set = os.path.join(root, "test_set")
    samples = []

    if split == "test":
        task_file = os.path.join(test_set, test_task_file)
        with open(task_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                label = json.loads(line)
                image_path = os.path.join(test_set, label["raw_file"])
                if os.path.exists(image_path):
                    samples.append(
                        {
                            "image": image_path,
                            "label": label,
                            "origin_size": (1280, 720),
                            "seg_png": None,
                        }
                    )
        if verbose:
            print(f"[TuSimple] split=test, 共 {len(samples)} 个样本")
        return samples

    # ---------------------------------------------------------------
    # 遍历所有标注文件, 每行对应一段 clip 的最后一帧
    # ---------------------------------------------------------------
    samples = []
    missing_mask = 0
    for label_file in label_files:
        path = os.path.join(train_set, label_file)
        if not os.path.exists(path):
            continue
        for raw_file, label in _read_label_dict(path).items():
            image_path = os.path.join(train_set, raw_file)
            if not os.path.exists(image_path):
                continue
            # raw_file 形如 'clips/0313-1/6040/20.jpg'
            parts = raw_file.replace("\\", "/").split("/")
            mask_path = os.path.join(
                train_set, "seg_label", parts[1], parts[2], f"{LABEL_FRAME}.png"
            )
            if not os.path.exists(mask_path):
                missing_mask += 1
                mask_path = None
            samples.append(
                {
                    "image": image_path,
                    "label": label,
                    "origin_size": (1280, 720),   # (W, H) 原始图片大小
                    "seg_png": mask_path,         # 实例标注, 可能为 None
                    "clip": parts[1],             # 序列名, 用于划分训练/验证
                    "frame_id": parts[2],
                }
            )

    if verbose:
        print(
            f"[TuSimple] split={split}, 共 {len(samples)} 个样本, "
            f"{len(label_files)} 个标注文件, 其中 {missing_mask} 个样本缺少实例标注"
        )
    return samples


class TuSimpleDataset(Dataset):
    """TuSimple 车道线数据集, 输出 (image, mask)

    image: torch.float32 (3, H, W), 归一化到 [-1, 1]
    mask:  torch.int64 (H, W), 取值 0(背景) / 1(车道线) / 255(忽略)
    """

    def __init__(self, samples, image_size=(720, 1280), augment=False):
        """
        参数:
            samples: build_tusimple_samples 的输出
            image_size: (H, W), 默认保持原图 720x1280
            augment: 是否使用数据增强(仅训练集)
        """
        self.samples = samples
        self.image_size = image_size
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def _load_mask(self, sample):
        """读取 mask, 返回 np.ndarray (H, W) uint8, 取值 0/1/255"""
        if sample["seg_png"] is not None:
            # 官方实例标注: 1-4 是当前视图的车道线, 5 是换道时的额外车道线(忽略)
            instance = np.array(Image.open(sample["seg_png"]).convert("L"), dtype=np.uint8)
            mask = np.zeros(instance.shape, dtype=np.uint8)
            mask[(instance >= 1) & (instance <= 4)] = 1
            mask[instance == 5] = IGNORE_INDEX
            return mask
        # 折线标注: 先按原图分辨率画出来, 后面统一缩放
        return _draw_lane_mask(sample["label"], (720, 1280), sample["origin_size"])

    def __getitem__(self, index):
        sample = self.samples[index]
        image = Image.open(sample["image"]).convert("RGB")
        mask = self._load_mask(sample)

        image = TF.resize(image, self.image_size, interpolation=TF.InterpolationMode.BILINEAR)
        # mask 用最近邻插值, 避免缩放时把忽略区域和 0/1 混在一起
        mask = TF.resize(
            Image.fromarray(mask), self.image_size,
            interpolation=TF.InterpolationMode.NEAREST,
        )

        if self.augment:
            # 车道线任务不做水平翻转(翻转后左右车道线语义会改变), 只做颜色扰动和随机裁剪
            if random.random() < 0.5:
                image = TF.adjust_brightness(image, 1.2)
            if random.random() < 0.5:
                image = TF.adjust_contrast(image, 1.2)
            if random.random() < 0.5:
                image = TF.adjust_saturation(image, 1.2)
            if random.random() < 0.3:
                image, mask = self._random_crop(image, mask)

        image = TF.to_tensor(image)                      # (3, H, W), [0, 1]
        image = (image - 0.5) / 0.5                      # [-1, 1]
        mask = torch.from_numpy(np.array(mask, dtype=np.int64))
        return image, mask

    def _random_crop(self, image, mask, scale=(0.85, 1.0)):
        """随机裁剪一小块区域再缩放回原尺寸"""
        width, height = image.size
        ratio = random.uniform(*scale)
        crop_h = int(height * ratio)
        crop_w = int(width * ratio)
        top = random.randint(0, height - crop_h)
        left = random.randint(0, width - crop_w)
        image = TF.resized_crop(image, top, left, crop_h, crop_w, (height, width))
        mask = TF.resized_crop(
            mask, top, left, crop_h, crop_w, (height, width),
            interpolation=TF.InterpolationMode.NEAREST,
        )
        return image, mask

    def visualize(self, index, save_path=None):
        """把某张样本的图片和 mask 画在一起, 用于检查数据是否正常"""
        import matplotlib.pyplot as plt

        image, mask = self.__getitem__(index)
        image_np = np.clip(image.permute(1, 2, 0).numpy() * 0.5 + 0.5, 0, 1)

        mask_np = mask.numpy().astype(np.float32)
        mask_np[mask_np == IGNORE_INDEX] = 2  # 忽略区域用第 3 种颜色显示

        figure, axes = plt.subplots(1, 3, figsize=(18, 5))
        axes[0].imshow(image_np)
        axes[0].set_title("image")
        axes[1].imshow(mask_np, cmap="viridis", vmin=0, vmax=2)
        axes[1].set_title("mask (0/1/2, 2=ignore)")
        axes[2].imshow(image_np)
        axes[2].imshow(np.ma.masked_where(mask_np == 0, mask_np), cmap="jet", alpha=0.7)
        axes[2].set_title("overlay")
        for axis in axes:
            axis.axis("off")
        plt.tight_layout()
        if save_path is not None:
            plt.savefig(save_path, dpi=120, bbox_inches="tight")
            plt.close(figure)
            print(f"可视化结果已保存到 {save_path}")
        else:
            plt.show()


class TuSimpleDataLoader:
    """TuSimple 数据加载器, 用法与 Cifar10DataLoader 保持一致"""

    def __init__(self, root=DEFAULT_ROOT, batch_size=4, num_workers=4,
                 image_size=(720, 1280), train_ratio=0.9):
        self.train_samples, self.val_samples = self._split_train_val(root, train_ratio)
        self.test_samples = build_tusimple_samples(root, split="test", verbose=False)

        print(
            f"[TuSimple] 训练样本 {len(self.train_samples)} 个, "
            f"验证样本 {len(self.val_samples)} 个, 测试样本 {len(self.test_samples)} 个"
        )

        self.train_dataset = TuSimpleDataset(
            self.train_samples, image_size=image_size, augment=True
        )
        self.val_dataset = TuSimpleDataset(
            self.val_samples, image_size=image_size, augment=False
        )
        self.test_dataset = TuSimpleDataset(
            self.test_samples, image_size=image_size, augment=False
        )

        self.train_loader = DataLoader(
            self.train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True, drop_last=True,
        )
        self.val_loader = DataLoader(
            self.val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        )
        self.test_loader = DataLoader(
            self.test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        )

    @staticmethod
    def _split_train_val(root, train_ratio):
        """按序列(clip)划分训练/验证, 同一段序列不能同时出现在两边"""
        samples = build_tusimple_samples(root, split="train", verbose=False)
        clips = sorted({sample["clip"] for sample in samples})
        random.Random(0).shuffle(clips)
        num_val = max(1, int(len(clips) * (1 - train_ratio)))
        val_clips = set(clips[:num_val])
        train_samples = [s for s in samples if s["clip"] not in val_clips]
        val_samples = [s for s in samples if s["clip"] in val_clips]
        print(
            f"[TuSimple] 共 {len(clips)} 段序列, 训练 {len(clips) - num_val} 段, "
            f"验证 {num_val} 段"
        )
        return train_samples, val_samples

    def get_train_loader(self):
        return self.train_loader

    def get_val_loader(self):
        return self.val_loader

    def get_test_loader(self):
        return self.test_loader

    def get_train_dataset(self):
        return self.train_dataset

    def get_val_dataset(self):
        return self.val_dataset

    def get_test_dataset(self):
        return self.test_dataset


if __name__ == "__main__":
    samples = build_tusimple_samples(DEFAULT_ROOT, split="train")
    dataset = TuSimpleDataset(samples[:2], image_size=(368, 640))

    image, mask = dataset[0]
    print("image", image.shape, image.dtype, float(image.min()), float(image.max()))
    print("mask ", mask.shape, mask.dtype, torch.unique(mask))

    seg_samples = [s for s in samples if s["seg_png"] is not None]
    print("使用实例标注的样本数量", len(seg_samples))
    if seg_samples:
        dataset = TuSimpleDataset(seg_samples[:2], image_size=(368, 640))
        image, mask = dataset[0]
        print("实例标注样本 image", image.shape)
        print("实例标注样本 mask ", torch.unique(mask))
