3.1 图像分割（Segmentation）
这是你接下来最应该学习的内容。

分割主要有三个方向：










① 语义分割（Semantic Segmentation）

对每个像素分类，例如道路、天空、汽车、行人。

重点模型：
- FCN
- U-Net
- DeepLabV3+
- PSPNet
- SegFormer













② 实例分割（Instance Segmentation）

不仅知道哪些像素属于汽车，还能区分每一辆汽车。

重点模型：
- Mask R-CNN
- YOLACT
- SOLO
- Mask2Former













③ 全景分割（Panoptic Segmentation）

把语义分割和实例分割结合起来，统一理解整个场景。

重点模型：
- Panoptic FPN
- Panoptic-DeepLab
- Mask2Former



我的建议是按照这个顺序：
1. U-Net：理解 Encoder-Decoder 结构。
2. DeepLabV3+：理解空洞卷积、多尺度特征。
3. Mask R-CNN：理解检测与实例分割的结合。
4. SegFormer：理解 Transformer 在分割任务中的应用。
5. Mask2Former：了解统一分割框架。
不需要每个都实现。挑 U-Net、DeepLabV3+ 和 SegFormer 实现即可，其他模型重点读论文和架构。
3.2 视觉基础模型（Vision Foundation Models）
这是近几年非常值得关注的方向。

传统模型通常需要针对特定任务训练，比如检测模型负责检测，分割模型负责分割。

而视觉基础模型希望通过大规模预训练，得到可以迁移到不同任务的通用视觉能力。

建议了解下面几个：










SAM / SAM 2

通用分割模型。给定点、框或其他提示，生成对应物体的分割掩码。












DINOv2

自监督视觉预训练，学习具有较强迁移能力的视觉特征。












CLIP

学习图像和文本之间的语义对应关系，是视觉语言模型的重要基础。












Grounding DINO

开放词汇目标检测，可以根据文本提示检测指定物体。

这一部分建议先了解原理，重点看 SAM、DINOv2、CLIP。
这一阶段的数据集
数据集	主要任务	推荐程度
COCO	检测、实例分割	必学
Cityscapes	道路场景语义分割	必学
ADE20K	通用场景分割	推荐
BDD100K	自动驾驶检测、分割、跟踪	必学

其中 Cityscapes 特别值得你学习，它非常适合道路场景分割。
Building Vision AI+1


阶段实践项目：

用 SegFormer 训练一个道路场景语义分割模型，实现：
- 道路、车辆、行人、建筑、天空分割。
- 计算 mIoU。
- 比较 CNN 和 Transformer 分割模型的效果。
完成这个项目，就可以进入三维感知。