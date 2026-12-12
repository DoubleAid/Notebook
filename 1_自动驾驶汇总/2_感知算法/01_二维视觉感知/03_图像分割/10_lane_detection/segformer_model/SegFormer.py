import torch
import torch.nn as nn
import torch.nn.functional as F

from .TransformerBlock import TransformerBlock
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


def _to_pair(value):
    """把 int 或 (h, w) 统一成二元组"""
    if isinstance(value, (tuple, list)):
        return int(value[0]), int(value[1])
    return int(value), int(value)


class SegFormerStage(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=3, stride=1,
                 padding=1, num_blocks=1, num_head=12, mlp_ratio=4.0):
        super().__init__()
        # 1. Overlap Patch Embedding（卷积完成下采样 + 嵌入）
        self.patch_embed = nn.Conv2d(
            in_channel, out_channel,
            kernel_size=kernel_size, stride=stride, padding=padding
        )
        self.norm = nn.LayerNorm(out_channel)

        # 多个 Transformer Block
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim=out_channel, num_head=num_head,
                             mlp_ratio=mlp_ratio)
            for _ in range(num_blocks)
        ])

    def forward(self, x):
        # x: (B C H W)
        x = self.patch_embed(x) # 输出 (B C_out H/stride W/stride)

        # layerNorm 在通道维度上归一化
        B, C, H, W = x.shape
        x = rearrange(x, 'b c h w -> b (h w) c')
        x = self.norm(x)
        for block in self.blocks:
            x = block(x)
        x = rearrange(x, 'b (h w) c -> b c h w', h = H, w = W)
        return x


class SegFormerEncoder(nn.Module):
    def __init__(self, embed_dims=(32, 64, 160, 256), depths=(1, 1, 1, 1),
                 num_heads=(1, 2, 5, 8), mlp_ratio=4.0):
        super().__init__()

        self.stage1 = SegFormerStage(in_channel=3, out_channel=embed_dims[0], kernel_size=7,
                                     stride=4, padding=3, num_head=num_heads[0],
                                     num_blocks=depths[0],
                                     mlp_ratio=mlp_ratio)
        self.stage2 = SegFormerStage(in_channel=embed_dims[0], out_channel=embed_dims[1],
                                     kernel_size=3, stride=2, padding=1, num_head=num_heads[1],
                                     num_blocks=depths[1],
                                     mlp_ratio=mlp_ratio)
        self.stage3 = SegFormerStage(in_channel=embed_dims[1], out_channel=embed_dims[2],
                                     kernel_size=3, stride=2, padding=1, num_head=num_heads[2],
                                     num_blocks=depths[2],
                                     mlp_ratio=mlp_ratio)
        self.stage4 = SegFormerStage(in_channel=embed_dims[2], out_channel=embed_dims[3],
                                     kernel_size=3, stride=2, padding=1, num_head=num_heads[3],
                                     mlp_ratio=mlp_ratio)

    def forward(self, x):
        out1 = self.stage1(x)       # (B, 32, H/4, W/4)
        out2 = self.stage2(out1)    # (B, 64, H/8, W/8)
        out3 = self.stage3(out2)    # (B, 160, H/16, W/16)
        out4 = self.stage4(out3)    # (B, 256, H/32, W/32)
        return out1, out2, out3, out4


class SegFormerDecoder(nn.Module):
    def __init__(self, embed_dims=(32, 64, 160, 256), num_classes=150, decoder_dim=256):
        super().__init__()
        embed_dims = tuple(embed_dims)
        # 1. 对每个尺度的特征图进行 MLP 处理，统一通道数
        self.linear_c = nn.ModuleList([
            nn.Linear(dim, decoder_dim) for dim in embed_dims
        ])

        # 2. 最终分类头 (将融合后的特征映射到类别数)
        self.classifier = nn.Sequential(
            nn.Linear(decoder_dim, decoder_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(decoder_dim, num_classes)
        )

    def forward(self, features):
        c1, c2, c3, c4 = features
        target_size = c1.shape[2:]
        outs = []
        for feature, linear in zip((c1, c2, c3, c4), self.linear_c):
            b, c, h, w = feature.shape
            feature = rearrange(feature, 'b c h w -> b (h w) c')
            feature = linear(feature)     # (B, H*W, decoder_dim)
            feature = rearrange(feature, 'b (h w) c -> b c h w', h=h, w=w)
            outs.append(feature)

        # 3. 用双线性插值把 c2, c3, c4 都上采样到 c1 的尺寸 (H/4, W/4)
        outs = [outs[0]] + [
            F.interpolate(feature, size=target_size, mode='bilinear', align_corners=False)
            for feature in outs[1:]
        ]

        fused = sum(outs)   #  (B, decoder_dim, H/4, W/4)
        b, c, h, w = fused.shape
        fused = rearrange(fused, 'b c h w -> b (h w) c')
        output = self.classifier(fused)
        output = rearrange(output, 'b (h w) c -> b c h w', h=h, w=w)
        return output


class SegFormer(nn.Module):
    """完整的 SegFormer: Encoder(MiT) + 轻量 All-MLP Decoder

    参数:
        num_classes: 分割类别数
        in_channels: 输入通道数
        embed_dims: 4 个 stage 的通道数
        depths: 4 个 stage 的 Transformer Block 数量
        num_heads: 4 个 stage 的注意力头数
        mlp_ratio: FFN 的隐层扩张倍数

    说明:
        注意力统一使用 F.scaled_dot_product_attention 融合算子实现,
        详见 TransformerBlock.MultiHeadAttention.forward 的注释。

    [AI-MODIFIED 2026-09-16]
        本类曾有一个 attention_mode('efficient'/'vanilla'/'auto') 参数和配套的
        efficient_threshold / _apply_attention_mode, 由 AI 助手加在
        SegFormerStage / SegFormerEncoder / SegFormer 三层并逐级透传,
        配合 train.py 的 --attention-mode 暴露到命令行。
        因 auto 在 360x640 下必然选择 efficient(即实际执行的唯一路径),
        且 nn.Module 的非张量属性不进入 state_dict、不影响权重兼容性,
        现已整体移除, 模型回归单一注意力实现。
    """

    def __init__(self, num_classes=150, in_channels=3, embed_dims=(32, 64, 160, 256),
                 depths=(1, 1, 1, 1), num_heads=(1, 2, 5, 8), mlp_ratio=4.0):
        super().__init__()
        self.in_channels = in_channels

        self.encoder = SegFormerEncoder(
            embed_dims=embed_dims, depths=depths, num_heads=num_heads,
            mlp_ratio=mlp_ratio,
        )
        # 第一层 patch embedding 的输入通道可能不是 3
        if in_channels != 3:
            self.encoder.stage1.patch_embed = nn.Conv2d(
                in_channels, embed_dims[0], kernel_size=7, stride=4, padding=3
            )
        self.decoder = SegFormerDecoder(num_classes=num_classes,
                                        embed_dims=embed_dims)

    def forward(self, x):
        bi, ci, hi, wi = x.shape
        features = self.encoder(x)
        out = self.decoder(features)
        out = F.interpolate(out, size=(hi, wi), mode='bilinear', align_corners=False)
        return out
