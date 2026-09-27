from IPython import embed

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class PatchEmbeding(nn.Module):
    """
    将图像分割成patches并进行嵌入

    参数: 
        image_size: 图像的大小
        patch_size: 图像块的大小
        in_channels: 输入的channel
        embed_dim: 层数
    
    输入: B(batch) C(channel) H(height) W(width)
    输出: (B, num_patches + 1, embed_dim)

    1. 首先使用 patch_size 大小的卷积核 进行 enbed_dim 次卷积;
    2. 得到一个 (B, embed_dim, num_patch_h, num_patch_w) 的特征图;
    3. 然后使用 Rearrange 将其重排成 (B, num_patches, embed_dim),
    4. 最后添加一个 cls_token 和位置编码，得到 (B, num_patches + 1, embed_dim) 的输出
    """
    def __init__(self, image_size, patch_size, in_channels=3, embed_dim=768):
        super().__init__()
        self.image_size = image_size
        self.pathc_size = patch_size
        self.num_patch_h = image_size[0] // patch_size
        self.num_patch_w = image_size[1] // patch_size
        self.num_patches = self.num_patch_h * self.num_patch_w

        self.proj = nn.Sequential(
            # 输入是 in_channels 层，输出是 embed_dim 层，输入的图像大小是 image_size
            # 输出是 self.num_patch_h*self.num_patch_w
            nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size),
            Rearrange('b e h w -> b (h w) e')
        )

        # 创建 cls [B 1 embed_dim]
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches+1, embed_dim))

    def forward(self, x):
        b = x.shape[0]
        x = self.proj(x)
        cls_token = repeat(self.cls_token, '1 1 e -> b 1 e', b=b)
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.pos_embed
        return x


class MultiHeadAttention(nn.Module):
    """
    多头自注意力机制

    参数:
    embed_dim: 嵌入维度,图像中每个patch的特征维度,输入的维度为(B, num_patches + 1, embed_dim)
    num_heads: 注意力头的数量,通常是8或12,每个头的维度为 embed_dim // num_heads
    dropout: 注意力权重的dropout率,通常是0.1

    输入: (B, num_patches + 1, embed_dim)
    输出: (B, num_patches + 1, embed_dim)

    首先通过一个线性层将输入的维度扩大三倍,分别作为 Q、K、V 的输入
    计算公式 softmax(Q*K/(dim//head_num)**0.5) * V 
    """
    def __init__(self, embed_dim=768, num_heads=12, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(dropout)
    
    def forward(self, x, return_attention=False):
        B, N, D = x.shape

        qkv = self.qkv(x)
        # 按照最后一个维度分成三份，分别是 Q、K、V
        # 每份维度为 (B, num_patches + 1, embed_dim)
        q, k, v = qkv.chunk(3, dim=-1)
        q = rearrange(q, 'b n (h d) -> b h n d', h = self.num_heads)
        k = rearrange(k, 'b n (h d) -> b h n d', h = self.num_heads)
        v = rearrange(v, 'b n (h d) -> b h n d', h = self.num_heads)
        # k.transpose(-2, -1) 交换最后两个维度
        # 输出为(B, head_num, num_patches+1, num_patches+1)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)

        attention_weight = attn if return_attention else None

        # 输入 (B, head_num, num_patches+1, num_patches+1) @ 
        #     (B, head_num, num_patches+1, head_dim)
        # 输出(B, head_num, num_patches+1, head_dim)
        out = torch.matmul(attn, v)
        # (B, num_patches + 1, embed_dim)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.proj(out)
        out = self.proj_drop(out)
        
        if return_attention:
            return out, attention_weight
        return out


class TransformerBlock(nn.Module):
    """
    Transformer 块，包含多头自注意力和前馈网络

    参数:
        embed_dim: 嵌入维度,也就是图像中每一个patch的
        num_heads: 注意力头的数量,通常是8或12
        mlp_ratio: 前馈网络中隐藏层的维度与输入维度的比例,通常是4.0,即隐藏层的维度为 embed_dim * mlp_ratio
        dropout: 注意力权重和前馈网络的dropout率,通常是0.1

    输入: (B, num_patches + 1, embed_dim)
    输出: (B, num_patches + 1, embed_dim)

    1. 对输入进行归一化，让输入标准化
    2. 利用多头注意力机制进行信息重组
    3. 再次对数据进行归一化
    4. 通过一次升维 + 非线性变换 + 降维
    """
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, return_attention=False):
        if return_attention:
            attn_out, attention = self.attn(self.norm1(x), return_attention=True)
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
            return x, attention
        else:
            x = x + self.attn(self.norm1(x))
            x = x + self.mlp(self.norm2(x))
            return x


class ViTEncoder(nn.Module):
    """
    ViT编码器
    
    一个PatchEmbeding层和多个TransformerBlock层
    """
    def __init__(self, image_size, patch_size=16,
                in_channels=3, embed_dim=768, depth=12,
                num_heads=12, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbeding(image_size, patch_size, in_channels, embed_dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x, return_attention=False):
        x = self.patch_embed(x)
        
        attentions = []

        for block in self.blocks:
            if return_attention:
                x, attn = block(x, return_attention=True)
                attentions.append(attn)
            else:
                x = block(x)
        x = self.norm(x)

        if return_attention:
            return x, attentions
        return x


class VITClassifier(nn.Module):
    """
    VIT 分类器
    """
    def __init__(self, image_size, patch_size, in_channels, 
                 embed_dim, depth, num_heads, num_classes):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.num_classes = num_classes

        self.encoder = ViTEncoder(image_size, patch_size, in_channels=in_channels,
                                  embed_dim=embed_dim, depth=depth,
                                  num_heads=num_heads)
        # 分类头：先升维再降维
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim*4),  # 升维
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim * 4, num_classes)
        )

    def forward(self, x, return_attention=False):
        if return_attention:
            features, attentions = self.encoder(x, return_attention=True)
            cls_token = features[:, 0]
            output = self.classifier(cls_token)
            return output, attentions
        else:
            features = self.encoder(x)
            cls_token = features[:, 0]
            output = self.classifier(cls_token)
            return output