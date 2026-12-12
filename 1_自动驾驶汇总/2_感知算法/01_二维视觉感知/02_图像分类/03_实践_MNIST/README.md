更复杂的数据集 - CIFAR-10（彩色图片，10类）

不同的ViT变体 - Swin Transformer, DeiT

可视化注意力图 - 看看模型在看哪里

模型剪枝和量化 - 减小模型大小

```python
# 可视化注意力权重的简单示例
def visualize_attention(model, image):
    model.eval()
    with torch.no_grad():
        # 获取注意力权重
        attentions = model.encoder.get_attention()  # 需要修改forward返回attention
        # 可视化...
```

再次恭喜！这是一个很好的里程碑。如果遇到其他问题或想进一步优化，随时问我！🚀