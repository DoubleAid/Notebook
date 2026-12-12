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

    首先使用 patch_size 大小的卷积核 进行 enbed_dim 次卷积,
    得到一个 (B, embed_dim, num_patch_h, num_patch_w) 的特征图,
    然后使用 Rearrange 将其重排成 (B, num_patches, embed_dim),
    最后添加一个 cls_token 和位置编码，得到 (B, num_patches + 1, embed_dim) 的输出
    """
    def __init__(self, image_size, patch_size, in_channels=3, embed_dim=768):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patch_h = image_size[0] // patch_size
        self.num_patch_w = image_size[1] // patch_size
        self.num_patches = self.num_patch_h * self.num_patch_w

        self.proj = nn.Sequential(
            # 使用 patch 大小的卷积核生成一个 num_patch_h x num_patch_w 的特征图，重复 embed_dim
            # out: (B, embed_dim, num_patch_h, num_patch_w)
            nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size),
            Rearrange('b e h w -> b (h w) e')
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, embed_dim))

    def forward(self, x):
        b = x.shape[0]
        x = self.proj(x) # (B, num_patches_size(h w), embed_dim)
        cls_tokens = repeat(self.cls_token, '1 1 e -> b 1 e', b=b) # (B, 1, embed_dim)
        x = torch.cat([cls_tokens, x], dim=1) # (B, num_patches + 1, embed_dim)
        x = x + self.pos_embedding # 添加位置编码
        return x


class MultiHeadAttention(nn.Module):
    """
    多头自注意力机制
    
    参数:
    embed_dim: 嵌入维度,也就是图像中每一个patch的特征维度,输入的维度为(B, num_patches + 1, embed_dim)
    num_heads: 注意力头的数量,通常是8或12,每个头的维度为 embed_dim // num_heads
    dropout: 注意力权重的dropout率,通常是0.1

    输入: (B, num_patches + 1, embed_dim)
    输出: (B, num_patches + 1, embed_dim)

    首先通过一个线性层将输入的维度扩大三倍,分别作为 Q、K、V 的输入
    然后将它们重排成 (B, num_heads, num_patches + 1, head_dim) 的形状,
    其实就是将 embed_dim 分成 num_heads 份,每份的维度为 head_dim = embed_dim // num_heads
    
    并将 Q 和 K 进行矩阵乘法,得到注意力权重,再通过 softmax 进行归一化,最后与 V 进行矩阵乘法得到输出
    """
    def __init__(self, embed_dim=768, num_heads=12, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # 输出 是 embed_dim * 3 的线性层，用于生成 Q、K、V， 即一层是 Q，一层是 K，一层是 V
        self.qkv = nn.Linear(embed_dim, embed_dim * 3) 
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x):
        b, n, e = x.shape
        qkv = self.qkv(x)
        qkv = qkv.chunk(3, dim=-1) # 将最后一个维度分成三份，分别是 Q、K、V， 每份的维度为 (B, num_patches + 1, embed_dim)
        # map(函数，序列) 将函数作用于序列的每个元素，并返回一个迭代器
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads), qkv)
        # k.transpose(-2, -1) 交换最后两个维度
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, v) # (B, num_heads, num_patches + 1, head_dim)
        out = rearrange(out, 'b h n d -> b n (h d)') # (B, num_patches + 1, embed_dim)
        out = self.proj(out) # (B, num_patches + 1, embed_dim)
        out = self.proj_drop(out)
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

    首先对输入进行 LayerNorm 归一化,然后通过多头自注意力机制得到一个新的特征图,并与输入进行残差连接
    接着再进行一次 LayerNorm 归一化,通过一个两层的前馈网络得到一个新的特征图,并与之前的特征图进行残差连接
    """
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        # multi-layer perception 就是两层全连接层
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViTEncoder(nn.Module):
    """
    ViT编码器，包含一个PatchEmbeding层和多个TransformerBlock层
    """
    def __init__(self, image_size=(640, 480), patch_size=16, in_channels=3,
                 embed_dim=768, depth=12, num_heads=12, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbeding(image_size, patch_size, in_channels, embed_dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        
    def forward(self, x):
        x = self.patch_embed(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x
