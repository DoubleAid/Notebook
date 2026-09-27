import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import numpy as np
from model.VisionTransformer import VITClassifier


class Cifar10DataLoader:
    def __init__(self, batch_size=64):
        self.train_transforms = transforms.Compose([
            transforms.RandomCrop(32, padding=4),           # 随机裁剪
            transforms.RandomHorizontalFlip(),              # 随机翻转
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # 颜色抖动
            
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        self.test_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        self.train_data = datasets.CIFAR10(root="./data", train=True, download=True, transform=self.train_transforms)
        self.test_data = datasets.CIFAR10(root="./data", train=False, download=True, transform=self.test_transforms)

        
        self.train_loader = DataLoader(self.train_data, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
        self.test_loader = DataLoader(self.test_data, batch_size=batch_size, shuffle=True)
    
    def get_train_loader(self):
        return self.train_loader
    
    def get_test_loader(self):
        return self.test_loader

    def get_yolo_train_dataset(self):
        return Cifar10YoloAdapter(self.train_data)

    def get_yolo_test_dataset(self):
        return Cifar10YoloAdapter(self.test_data)

    def convert_cifar10_to_yolo_format(self, output_dir="./cifar10_yolo"):
        """将 CIFAR-10 转换为 YOLO 分类目录格式"""
        classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                    'dog', 'frog', 'horse', 'ship', 'truck']
        for split, is_train in [('train', True), ('val', False)]:
            print(f"正在处理 {split} 集...")
            dataset = datasets.CIFAR10(root="./data", train=is_train, download=True)
            for idx, (img, label) in enumerate(dataset):
                # 创建类别目录
                class_dir = os.path.join(output_dir, split, classes[label])
                os.makedirs(class_dir, exist_ok=True)

                # 保存图片 (img 已经是 PIL Image)
                img.save(os.path.join(class_dir, f"{idx:05d}.png"))

                # 每处理1000张打印进度
                if (idx + 1) % 1000 == 0:
                    print(f"  已处理 {idx + 1}/{len(dataset)} 张图片")
        print(f"\n✅ 数据集已保存到 {output_dir}")
        print(f"训练集路径: {os.path.join(output_dir, 'train')}")
        print(f"验证集路径: {os.path.join(output_dir, 'val')}")

    def display_samples(self):
        # 按类别显示（每个类别展示3张）
        print("\n" + "="*50)
        print("按类别显示（每个类别展示3张）")
        print("="*50)

        classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
           'dog', 'frog', 'horse', 'ship', 'truck']

        # 统计每个类别的索引位置
        class_indices = {cls: [] for cls in range(10)}
        for idx, (_, label) in enumerate(self.train_data):
            if len(class_indices[label]) < 3:  # 每个类别只取前3张
                class_indices[label].append(idx)

        # 创建3行10列的网格（3张 x 10个类别）
        fig, axes = plt.subplots(3, 10, figsize=(15, 5))

        for cls in range(10):
            for row in range(3):
                img_idx = class_indices[cls][row]
                image_tensor, _ = self.train_data[img_idx]

                image_np = image_tensor.permute(1, 2, 0).numpy()
                image_np = np.clip(image_np, 0, 1)

                axes[row, cls].imshow(image_np)
                if row == 0:  # 只在第一行显示类别名称
                    axes[row, cls].set_title(classes[cls], fontsize=10)
                axes[row, cls].axis('off')

        plt.tight_layout()
        plt.suptitle("CIFAR-10: 3 Samples per Class", y=1.02, fontsize=14)
        plt.show()


class Cifar10Classifier(nn.Module):
    """
    CIFAR-10 分类器
    """
    def __init__(self, image_size, patch_size, 
                 embed_dim, depth, num_heads, num_classes=10):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.num_classes = num_classes

        self.classifier = VITClassifier(image_size=image_size, patch_size=patch_size,
                                        in_channels=3, embed_dim=embed_dim, depth=depth,
                                        num_heads=num_heads, num_classes=self.num_classes)

    def forward(self, x, return_attention=False):
        if return_attention:
            output, attentions = self.classifier(x, return_attention=True)
            return output, attentions
        else:
            output = self.classifier(x)
            return output

class Cifar10YoloAdapter(Dataset):
    """将 CIFAR-10 数据适配为 YOLO 分类格式"""
    def __init__(self, cifar_dataset):
        """
        cifar_dataset: 从你的 Cifar10DataLoader 中获取的 train_data 或 test_data
        """
        self.cifar_dataset = cifar_dataset

    def __len__(self):
        return len(self.cifar_dataset)
    
    def __getitem__(self, idx):
        # 获取图片 tensor 和标签
        img_tensor, label = self.cifar_dataset[idx]
        # 将 tensor 转换为 numpy array (H, W, C) 格式，YOLO 需要这种格式
        # 当前格式是 (C, H, W)，需要转换
        img_np = img_tensor.permute(1, 2, 0).numpy()
        
        # YOLO 分类任务期望返回 (image, label)
        return img_np, label

def save_model(model, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'image_size': model.image_size,
            'patch_size': model.patch_size,
            'embed_dim': model.embed_dim,
            'depth': model.depth,
            'num_heads': model.num_heads,
            'num_classes': model.num_classes,
        }
    }, file_path)
    print(f"Model saved to {file_path}")


def load_model(file_path=None):
    if file_path is None:
        model = Cifar10Classifier(
            image_size=(32, 32),
            patch_size=4, 
            embed_dim=256,
            depth=5,
            num_heads=4,
            num_classes=10
        )
        return model
    checkpoint = torch.load(file_path, map_location='cpu')
    model = Cifar10Classifier(
        image_size=checkpoint['model_config']['image_size'],
        patch_size=checkpoint['model_config']['patch_size'],
        embed_dim=checkpoint['model_config']['embed_dim'],
        depth=checkpoint['model_config']['depth'],
        num_heads=checkpoint['model_config']['num_heads'],
        num_classes=checkpoint['model_config']['num_classes']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Model loaded from {file_path}")
    return model

