from MNISTClassifier import MNISTDataLoader, load_model, save_model
import os
import torch
import torch.optim as optim
import torch.nn as nn


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    dataloader = MNISTDataLoader()
    train_loader = dataloader.get_train_loader()

    model = load_model()
    model = model.to(device)
    model.train() # 设置为训练模式

    # 优化器和损失函数
    # optimizer = optim.Adam(model.parameters(), lr=0.001)
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    epochs = 20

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
            optimizer.step()

            running_loss += loss.item()
        avg_loss = running_loss / len(train_loader)
        print(f'Epoch {epoch + 1}, Loss: {loss.item():.4f} AvgLoss: {avg_loss:.4f}')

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
    accuracy = 100 * correct / total
    
    save_path = os.path.join("/home/user-g463/Code/RosTool/notebook/percept/mnist", f"vitclassifier_{int(accuracy*100)}.pth")
    
    save_model(model, save_path)
    print(f"avg test loss is {avg_test_loss} accuracy is {accuracy}")


if __name__ == "__main__":
    train()
