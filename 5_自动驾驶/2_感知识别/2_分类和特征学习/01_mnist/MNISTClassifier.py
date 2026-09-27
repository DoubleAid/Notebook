from model.VisionTransformer import VITClassifier

import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


class MNISTDataLoader:
    def __init__(self, batch_size=64):
        self.transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5), (0.5,))
        ])
        self.train_data = datasets.MNIST(root="./data", train=True, download=True, transform=self.transforms)
        self.train_loader = DataLoader(self.train_data, batch_size=batch_size, shuffle=True)
        self.test_data = datasets.MNIST(root="./data", train=False, download=True, transform=self.transforms)
        self.test_loader = DataLoader(self.test_data, batch_size=batch_size, shuffle=False)
    
    def get_train_loader(self):
        return self.train_loader
    
    def get_test_loader(self):
        return self.test_loader


class MNISTClassifier(nn.Module):
    """
    MNIST 分类器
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
                                        embed_dim=embed_dim, depth=depth,
                                        num_heads=num_heads, num_classes=self.num_classes)

    def forward(self, x, return_attention=False):
        if return_attention:
            output, attentions = self.classifier(x, return_attention=True)
            return output, attentions
        else:
            output = self.classifier(x)
            return output
    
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
        model = VITClassifier(
            image_size=(28, 28),
            patch_size=4, 
            embed_dim=192,
            depth=5,
            num_heads=4,
            num_classes=10
        )
        return model
    checkpoint = torch.load(file_path, map_location='cpu')
    model = VITClassifier(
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
