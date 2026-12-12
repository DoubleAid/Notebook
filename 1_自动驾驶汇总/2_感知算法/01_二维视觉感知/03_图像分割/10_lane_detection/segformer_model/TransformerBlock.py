from IPython import embed

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class PatchEmbeding(nn.Module):
    """
    将图片分割成patches并进行嵌入

    参数:
        image_size: 图像的大小
        patch_size: 图像块的大小
        in_channels: 输入的图片的通道数
        embed_dim: 单个patch的长度

    输入: B(batch) C(channel) H(height) W(width)
    输出: (B, num_patch+1, embed_dim)

    1. 首先使用 patch_size 大小的卷积核进行 embed_dim 次卷积
    2. 得到一个 (B, embed_dim, num_patch_h, num_patch_w)
    3. 使用 Rearrange 将其重新排成 (B, num_patch, embed_dim)
    4. 最后添加一个 cls_token (B, 1, embed_dim), 作用是作为整个图片的整体信息
    5. 每个Batch都添加一个相同的随机序列 (1, num_patch, embed_dim), 目的是建立各个 patch 之间的联系
    """
    def __init__(self, image_size, patch_size, in_channels=3, embed_dim=768):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patch_h = image_size[0] / patch_size
        self.num_patch_w = image_size[1] / patch_size
        self.num_patch = self.num_patch_h * self.num_patch_w

        self.proj = nn.Sequential(
            # 输入是 in_channels 层，输出是 embed_dim 层，输入的图像大小是 image_size
            # 输出是 self.num_patch_h*self.num_patch_w
            nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size),
            Rearrange('b e h w -> b (h w) e')
        )

        # 创建 cls (1 1 embed_dim)，每个图片添加一个，后面再重复 B 次就好了
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        # 创建位置编码 pos (1, patch_num+1, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patch+1, embed_dim))

    def forward(self, x):
        b = x.shape[0]
        x = self.proj(x)
        cls_token = repeat(self.cls_token, '1 1 e -> b 1 e', b = b)
        x = torch.cat([cls_token, x], dim = 1)
        x = x + self.pos_embed
        return x


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制

    头的含义，

    参数:
    embed_dim: 单个patch的语义向量维度
    num_head: 头的数量, 通常是8或者12, 每个头的维度是 embed_dim // num_heads
    dropout: 注意力权重的dropout 通常是 0.1

    输入: (B, num_patch+1, embed_dim) 这里简单记为 (B channel embed_dim)
    输出: (B, num_patch+1, embed_dim)
    
    首先是训练一个全链接层将整体的输入维度扩大三倍，其实是将输入的图片的语义分成了三份
    每一份的侧重点不同，可以看作是 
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
        B, C, D = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        # 将 q k v 按照头的数量分成多个部分
        q = rearrange(q, 'b n (h d) -> b h n d', h = self.num_heads)
        k = rearrange(k, 'b n (h d) -> b h n d', h = self.num_heads)
        v = rearrange(v, 'b n (h d) -> b h n d', h = self.num_heads)

        # 计算注意力
        # [AI-MODIFIED 2026-09-16] 原本这里是显式的 softmax(Q K^T / sqrt(d)) V,
        # 需要把完整的注意力矩阵 (B, h, N, N) 物化到显存。
        # 车道线分割输入分辨率大: 360x640 时 stage1 的 patch 数
        # N = (360//4) * (640//4) = 90 * 160 = 14400,
        # batch=2、单头时该矩阵就有 2*1*14400*14400*4B ≈ 1.66 GB, 8G 显存放不下。
        # 因此改用 PyTorch 自带的 scaled_dot_product_attention, 它内部走融合算子
        # (FlashAttention / MemoryEfficientAttention), 不需要把注意力矩阵写进显存。
        #
        # 注: 这里曾短暂存在过一个 attention_mode 开关(efficient/vanilla/auto),
        # 后来发现 auto 在此分辨率下必然判成 efficient, 即实际执行路径与这里写死
        # 的代码完全一致, 所以该开关已被移除, 连同 train.py 的 --attention-mode。
        # 移除前后权重可严格(strict=True)互载, 评估指标逐位一致, 无需重训。
        #
        # 代价: 该算子只返回输出、不返回注意力权重, 因此 return_attention=True 时
        # attn 恒为 None, 无法用这条路径做注意力热力图可视化。
        attn = None
        out = F.scaled_dot_product_attention(q, k, v)

        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.proj(out)
        out = self.proj_drop(out)

        if return_attention:
            return out, attn
        return out


class TransformerBlock(nn.Module):
    """
    Transformer Block: 包含多头注意力和前馈网络

    参数:
    embed_dim: 嵌入维度,也就是图像中每一个patch的语义向量
    num_heads: 注意力头的数量,通常是8或12
    mlp_ratio: 前馈网络中隐藏层的维度与输入维度的比例,通常是4.0,
               即隐藏层的维度为 embed_dim * mlp_ratio
    dropout: 注意力权重和前馈网络的dropout率,通常是0.1

    输入: (B, num_patch+1, embed_dim)
    输出: (B, num_patch+1, embed_dim)

    1. 对输入进行归一化，让输入标准化
    2. 利用多头注意力机制进行信息重组
    3. 再次对数据进行归一化
    4. 通过一次升维 + 非线性变换 + 降维
    """
    def __init__(self, embed_dim=768, num_head=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_head, dropout)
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