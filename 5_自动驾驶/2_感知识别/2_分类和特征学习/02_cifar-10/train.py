import os
import torch
import torch.optim as optim
import torch.nn as nn

from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR

from CIFAR10Classifier import Cifar10DataLoader, load_model, save_model
# from percept.lane_detection import dataloader

from ultralytics import YOLO
from ultralytics.data import build_dataloader
from ultralytics.engine.trainer import BaseTrainer


def vit_train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    dataloader = Cifar10DataLoader()
    train_loader = dataloader.get_train_loader()

    model = load_model()
    model = model.to(device)
    model.train() # 设置为训练模式

    epochs = 100

    # 优化器和损失函数
    optimizer = optim.AdamW(model.parameters(), weight_decay=0.02, betas=(0.9, 0.999))

    total_step = len(train_loader) * epochs
    scheduler = OneCycleLR(
        optimizer,
        max_lr=0.003,               # 峰值学习率
        total_steps=total_step,
        pct_start=0.3,              # 前30%的步数用于预热（从0.005/25开始升到0.005）
        anneal_strategy='cos',      # 余弦退火
        div_factor=25,  # max_lr / div_factor = 初始学习率 = 0.005/25 = 0.0002
        final_div_factor=100  # max_lr / final_div_factor = 最终学习率 = 0.005/100 = 0.00005
    )

    # scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)


    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # 5. 训练循环
    for epoch in range(epochs):
        running_loss = 0.0
        for images, labels in train_loader:
            # 移动数据到设备
            images, labels = images.to(device), labels.to(device)

            # 向前传播
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
        avg_loss = running_loss / len(train_loader)
        # scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Epoch {epoch + 1}, Loss: {loss.item():.4f} AvgLoss: {avg_loss:.4f} LearnRate: {current_lr}')
    
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0

    test_loader = dataloader.get_test_loader()

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            test_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_test_loss = test_loss / len(test_loader)
    accuracy = correct / total * 100

    save_path = os.path.join("./saved_models", f"cifar_classifier_{int(accuracy*100)}.pth")

    save_model(model, save_path)
    print(f'Test Loss: {avg_test_loss:.4f}, Accuracy: {accuracy:.2f}%')


def yolo_train():
    data_dir = "./cifar10_yolo"
    data_loader = Cifar10DataLoader(batch_size=64)
    data_loader.convert_cifar10_to_yolo_format()

    model = YOLO("yolo11n-cls.pt")
    # 获取适配后的数据集
    data_loader = Cifar10DataLoader(batch_size=64)

    results = model.train(
        data=data_dir,  # 直接传入自定义 Dataset
        epochs=100,
        imgsz=32,
        batch=64,
        workers=4,           # 数据加载线程数
        device='cuda' if torch.cuda.is_available() else 'cpu',  # 自动选择设备
        save=True,           # 保存模型（默认就是True）
        save_period=10,      # 每10个epoch保存一次checkpoint
        project='yolo_cifar10',  # 保存路径前缀
        name='yolo_cifar10_exp',         # 本次实验名称
        exist_ok=True,       # 允许覆盖同名文件夹
        verbose=True         # 打印详细信息
    )
    print(f"\n✅ 训练完成！模型保存在: yolo_cifar10/yolo_cifar10_exp/weights/best.pt")

if __name__ == "__main__":
    # vit_train()
    yolo_train()