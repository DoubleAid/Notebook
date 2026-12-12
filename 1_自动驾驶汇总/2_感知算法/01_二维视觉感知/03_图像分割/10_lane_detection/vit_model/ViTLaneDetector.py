from IPython import embed
import torch
import torch.nn as nn
from .VisionTransformer import ViTEncoder
from einops.layers.torch import Rearrange


class ViTLaneDetector(nn.Module):
    """
    基于ViT的车道线检测模型
    """
    def __init__(self, image_size=(640, 480), patch_size=16, num_lanes=4,
                 embed_dim=768, depth=12, num_heads=12, num_points=72):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_lanes = num_lanes
        self.num_points = num_points
        self.embed_dim = embed_dim

        self.encoder = ViTEncoder(image_size=image_size, patch_size=patch_size, embed_dim=embed_dim, depth=depth, num_heads=num_heads)

        self.num_patches = (image_size[0] // patch_size) * (image_size[1] // patch_size)

        # 1. 车道线检测头
        # CLS token聚合了全局信息，知道整张图的内容，就像看完一张图后回答"图里有几条车道线"
        # 输入： CLS token (B, 768)
        # 输出：(B, 4)  # 每条车道线存在的概率 [0-1]
        self.lane_existence_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim // 2, num_lanes),
            nn.Sigmoid()
        )

        # 2. 车道线关键点预测
        # 预测车道线的形状和位置，解决"在哪里"的问题
        # 输入: CLS token (B, 768)
        # 输出: (B, 4, 72, 2)  # [batch, 车道线, 点数, (x,y)]
        # 72个点从近到远描述车道线形状
        self.lane_points_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, num_lanes * num_points * 2) # 每条线num_points个点，每个点有x和y两个坐标
        )

        # 3. 车道线分割头
        # 对每个像素进行分类，解决"每个像素是什么"的问题
        # 输入: Patch tokens (B, 1200, 768)  1200个patch，保留空间信息
        # 输出: (B, 4, 640, 480)  # 每个像素属于哪类车道线
        self.segmentation_head = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * 4)),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(int(embed_dim * 4), num_lanes * patch_size * patch_size),
        )
        print("初始化完成")

    def forward(self, x):
        batch_size = x.shape[0]

        # 编码
        features = self.encoder(x) # (B, num_patches + 1, embed_dim)

        # 使用 CLS token 进行车道线存在性预测
        cls_token = features[:, 0] # (B, embed_dim)
        patch_tokens = features[:, 1:] # (B, num_patches, embed_dim)

        # 车道线存在性预测
        lane_existence = self.lane_existence_head(cls_token) # (B, num_lanes)

        # 车道线关键点预测
        points_flat = self.lane_points_head(cls_token) # (B, num_lanes * num_points * 2)
        lane_points = points_flat.view(batch_size, self.num_lanes, self.num_points, 2)
        lane_points = torch.sigmoid(lane_points) # 将坐标归一化到0-1之间

        # 车道线分割预测
        segmentation = self.segmentation_head(patch_tokens) # (B, H, W)

        return {
            'lane_existence': lane_existence,
            'lane_points': lane_points,
            'segmentation': segmentation
        }
    

class ViTLaneDetectorSegmentation(nn.Module):
    """
    基于ViT的车道线分割模型
    """
    def __init__(self, image_size=(640, 480), patch_size=16, in_channels=3,
                 embed_dim=768, depth=12, num_heads=12, num_classes=2):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size

        # ViT编码器
        self.encoder = ViTEncoder(image_size, patch_size, in_channels, embed_dim, depth, num_heads)

        # 解码器 - 上采样到原始分辨率
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 512, kernel_size=2, stride=2),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, num_classes, kernel_size=1)
        )

        self.rearrange = Rearrange('b (h w) e -> b e h w',
                                   h=image_size[0]//patch_size, w=image_size[1]//patch_size)
    
    def forward(self, x):
        features = self.encoder(x)

        # 去除 CLS token，只保留patch特征
        patch_features = features[:, 1:, :]

        # 重塑为特征图
        feature_map = self.rearrange(patch_features)

        # 解码到原始分辨率
        output = self.decoder(feature_map)

        # 调整到与输入图像相同的分辨率
        output = nn.functional.interpolate(output, size=self.image_size, mode='bilinear', align_corners=False)

        return output

if __name__ == "__main__":
    model = ViTLaneDetector(
        image_size=(640, 480),
        patch_size=16,
        num_lanes=4,
        embed_dim=768,
        depth=6,
        num_heads=8,
        num_points=72
    )

    # 测试输入
    x = torch.randn(2, 3, 640, 480) # (B, C, H, W)

    # 前向传播
    outputs = model(x)

    print("Input shape:", x.shape)
    print("\nOutput shapes:")
    print("Lane existence:", outputs['lane_existence'].shape) # (B, num_lanes)
    print("Lane points:", outputs['lane_points'].shape) # (B, num_lanes, num_points, 2)
    print("Segmentation:", outputs['segmentation'].shape) # (B, H, W)

