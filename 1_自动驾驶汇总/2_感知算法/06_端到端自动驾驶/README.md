端到端自动驾驶（End-to-End Driving）
建议学习时间：3～4 周。

到这里，你会发现传统自动驾驶系统通常是模块化的：
Perception

检测、分割、3D场景理解


Prediction

预测其他交通参与者的未来轨迹


Planning

规划车辆行驶轨迹


Control

方向盘、油门、刹车


端到端自动驾驶希望通过一个统一模型，直接从传感器输入学习驾驶行为，或者联合优化感知、预测和规划。

推荐了解：
模型	重点
UniAD	统一自动驾驶感知、预测、规划
VAD	向量化场景表示与规划
TransFuser	Camera 与 LiDAR 特征融合及驾驶
BEV-Planner	BEV 表示与规划

建议重点看 UniAD 和 VAD。

这里需要理解一个概念：

End-to-End 并不意味着不需要感知，而是感知特征可以直接服务于后续规划，不一定需要传统模块之间的显式接口。