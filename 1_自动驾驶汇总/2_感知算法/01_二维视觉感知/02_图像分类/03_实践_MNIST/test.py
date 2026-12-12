from MNISTClassifier import load_model, MNISTDataLoader
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
import torch
import torch.optim as optim
import torch.nn as nn
import shutil


def test():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    dataloader = MNISTDataLoader()
    test_loader = dataloader.get_test_loader()

    model = load_model("vitclassifier_9822.pth")
    model = model.to(device)
    model.eval()

    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    avg_test_loss = test_loss / len(test_loader)
    accuracy = 100 * correct / total
    
    print(f"avg test loss is {avg_test_loss} accuracy is {accuracy}")


def visualize_attention_map(model, image, device, layer_idx=-1, head_idx=0, save_path=None):
    """
    可视化单个注意力图
    
    参数:
        model: 训练好的模型
        image: 输入图片 (1, 1, 28, 28) 或 (28, 28)
        device: 设备
        layer_idx: 要可视化的层索引 (-1 表示最后一层)
        head_idx: 要可视化的注意力头索引
        save_path: 保存路径（可选）
    """
    model.eval()

    # 预处理图片
    if isinstance(image, np.ndarray):
        image = torch.from_numpy(image).float()
    if len(image.shape) == 2:
        image = image.unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)
    elif len(image.shape) == 3:
        image = image.unsqueeze(0)
    
    image = image.to(device)

    # 获取注意力权重
    with torch.no_grad():
        output, attentions = model(image, return_attention=True)
        prediction = torch.argmax(output, dim=1).item()
        probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
    
    # 获取指定层的注意力
    if layer_idx < 0:
        layer_idx = len(attentions) + layer_idx
    
    attention = attentions[layer_idx]  # (B, num_heads, N, N)
    attention = attention[0, head_idx].cpu().numpy()  # (N, N)

    # 获取patch信息
    patch_size = model.patch_size

    num_patches = 28 // patch_size  # 7x7 = 49
    num_patches_total = num_patches ** 2
    
    # CLS token的注意力（对所有patch的注意力）
    cls_attention = attention[0, 1:num_patches_total+1]  # 忽略对CLS自身的注意
    cls_attention = cls_attention.reshape(num_patches, num_patches)
    
    # 归一化
    cls_attention = (cls_attention - cls_attention.min()) / (cls_attention.max() - cls_attention.min() + 1e-8)
    
    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    # 原图
    original_img = image[0, 0].cpu().numpy()
    axes[0].imshow(original_img, cmap='gray')
    axes[0].set_title(f'Original Image\nPredicted: {prediction}')
    axes[0].axis('off')
    
    # 注意力热力图
    im = axes[1].imshow(cls_attention, cmap='hot', interpolation='bilinear')
    axes[1].set_title(f'Attention Map (Layer {layer_idx}, Head {head_idx})')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1])
    
    # 叠加图
    attention_resized = Image.fromarray((cls_attention * 255).astype(np.uint8)).resize((28, 28), Image.Resampling.BILINEAR)
    attention_resized = np.array(attention_resized) / 255.0
    
    axes[2].imshow(original_img, cmap='gray')
    axes[2].imshow(attention_resized, cmap='hot', alpha=0.5)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    # 添加概率信息
    text = f"Digit {prediction} ({probabilities[prediction]:.2f})"
    fig.suptitle(text, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    # plt.show()
    
    return attention, prediction, probabilities


def visualize_all_heads(model, image, device, layer_idx=-1, save_path=None):
    """
    可视化所有注意力头
    
    参数:
        layer_idx: 要可视化的层索引
    """
    model.eval()
    
    if isinstance(image, np.ndarray):
        image = torch.from_numpy(image).float()
    if len(image.shape) == 2:
        image = image.unsqueeze(0).unsqueeze(0)
    
    image = image.to(device)
    
    with torch.no_grad():
        output, attentions = model(image, return_attention=True)
        prediction = torch.argmax(output, dim=1).item()
    
    if layer_idx < 0:
        layer_idx = len(attentions) + layer_idx
    
    attention = attentions[layer_idx][0].cpu().numpy()  # (num_heads, N, N)
    num_heads = attention.shape[0]
    
    patch_size = model.patch_size
    num_patches = 28 // patch_size
    num_patches_total = num_patches ** 2
    
    # 计算每个头的注意力
    heads_attention = []
    for h in range(num_heads):
        cls_attn = attention[h, 0, 1:num_patches_total+1]
        cls_attn = cls_attn.reshape(num_patches, num_patches)
        cls_attn = (cls_attn - cls_attn.min()) / (cls_attn.max() - cls_attn.min() + 1e-8)
        heads_attention.append(cls_attn)
    
    # 可视化
    cols = min(4, num_heads)
    rows = (num_heads + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3, rows*3))
    axes = axes.flatten() if rows > 1 else [axes] if cols == 1 else axes.flatten()
    
    for h in range(num_heads):
        axes[h].imshow(heads_attention[h], cmap='hot')
        axes[h].set_title(f'Head {h}')
        axes[h].axis('off')
    
    for h in range(num_heads, len(axes)):
        axes[h].axis('off')
    
    fig.suptitle(f'All Attention Heads - Layer {layer_idx} - Predicted: {prediction}')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    # plt.show()


def visualize_multiple_layers(model, image, device, layers=[0, 2, 4], head_idx=0, save_path=None):
    """
    可视化不同层的注意力图
    
    参数:
        layers: 要可视化的层索引列表
        head_idx: 要可视化的注意力头
    """
    model.eval()
    
    if isinstance(image, np.ndarray):
        image = torch.from_numpy(image).float()
    if len(image.shape) == 2:
        image = image.unsqueeze(0).unsqueeze(0)
    
    image = image.to(device)
    
    with torch.no_grad():
        output, attentions = model(image, return_attention=True)
        prediction = torch.argmax(output, dim=1).item()
    
    patch_size = model.patch_size
    num_patches = 28 // patch_size
    num_patches_total = num_patches ** 2
    
    fig, axes = plt.subplots(1, len(layers), figsize=(4*len(layers), 4))
    if len(layers) == 1:
        axes = [axes]
    
    for idx, layer_idx in enumerate(layers):
        if layer_idx < 0:
            layer_idx = len(attentions) + layer_idx
        
        attention = attentions[layer_idx][0, head_idx].cpu().numpy()
        cls_attn = attention[0, 1:num_patches_total+1]
        cls_attn = cls_attn.reshape(num_patches, num_patches)
        cls_attn = (cls_attn - cls_attn.min()) / (cls_attn.max() - cls_attn.min() + 1e-8)
        
        axes[idx].imshow(cls_attn, cmap='hot')
        axes[idx].set_title(f'Layer {layer_idx}')
        axes[idx].axis('off')
    
    fig.suptitle(f'Different Layers - Head {head_idx} - Predicted: {prediction}')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    # plt.show()



def visualize_batch_attention(model, data_loader, device, num_samples=5, save_dir='attention_samples'):
    """
    可视化一批样本的注意力图
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    
    samples = []
    for images, labels in data_loader:
        for i in range(min(num_samples, len(images))):
            samples.append((images[i:i+1], labels[i].item()))
        break
    
    for idx, (image, label) in enumerate(samples):
        image = image.to(device)
        
        with torch.no_grad():
            output, attentions = model(image, return_attention=True)
            prediction = torch.argmax(output, dim=1).item()
        
        # 使用最后一层，第一个头的注意力
        attention = attentions[0][0, 0].cpu().numpy()
        patch_size = model.patch_size
        num_patches = 28 // patch_size
        cls_attn = attention[0, 1:num_patches*num_patches+1].reshape(num_patches, num_patches)
        
        # 归一化
        cls_attn = (cls_attn - cls_attn.min()) / (cls_attn.max() - cls_attn.min() + 1e-8)
        
        # 可视化
        fig, axes = plt.subplots(1, 3, figsize=(12, 3))
        
        # 原图
        original = image[0, 0].cpu().numpy()
        axes[0].imshow(original, cmap='gray')
        axes[0].set_title(f'True: {label}, Pred: {prediction}')
        axes[0].axis('off')
        
        # 注意力图
        axes[1].imshow(cls_attn, cmap='hot')
        axes[1].set_title('Attention Map')
        axes[1].axis('off')
        
        # 叠加图
        attn_resized = Image.fromarray((cls_attn * 255).astype(np.uint8)).resize((28, 28))
        attn_resized = np.array(attn_resized) / 255.0
        axes[2].imshow(original, cmap='gray')
        axes[2].imshow(attn_resized, cmap='hot', alpha=0.5)
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/sample_{idx}_true{label}_pred{prediction}.png', dpi=150)
        plt.close()
    
    print(f"Saved {len(samples)} attention visualizations to {save_dir}/")


def visiual_test():
    if os.path.exists("./output/"):
        shutil.rmtree("./output/")
    os.mkdir("./output/")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    dataloader = MNISTDataLoader()
    test_loader = dataloader.get_test_loader()

    model = load_model("vitclassifier_9822.pth")
    model = model.to(device)

    # visualize_batch_attention(model, test_loader, device, 20, "./output/")

    test_images, test_labels = next(iter(test_loader))
    idx = 0
    image = test_images[idx: idx+1]
    true_label = test_labels[idx: idx+1]

    print(f"Visualizing digit {true_label}...")
    visualize_attention_map(model, image, device,
                            layer_idx=-1, head_idx=0,
                            save_path="./output/visual_attention_map.png")

    for i in range(4):
        visualize_multiple_layers(model, image, device,
                                layers=[0, 2, 4, -1], head_idx=i,
                                save_path=f"./output/attention_layers_{i}.png")
    
    visualize_all_heads(model, image, device,
                        layer_idx=-1, save_path="./output/attention_all_head.png")


if __name__ == "__main__":
    visiual_test()