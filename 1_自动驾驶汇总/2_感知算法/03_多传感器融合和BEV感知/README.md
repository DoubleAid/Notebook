多传感器融合与 BEV 感知
建议学习时间：4～6 周。

这一部分我认为是连接 2D 视觉与自动驾驶系统的关键。
5.1 多传感器融合
首先理解各种传感器的特点：










Camera

语义信息丰富，成本低，但深度估计存在歧义。












LiDAR

提供直接的三维几何测量，但点云稀疏，远距离和反射率也会影响测量。












Radar

可以测量距离和径向速度，对恶劣天气具有一定适应性。












IMU

提供角速度和加速度信息，用于运动估计。












Wheel Odometry

提供车轮运动信息，可辅助估计车辆行驶距离。



要学习三个层次的融合：
1. Early Fusion：原始数据层融合。
2. Feature Fusion：特征层融合。
3. Late Fusion：检测结果层融合。
建议阅读的模型：
- MVX-Net
- PointPainting
- TransFusion
- BEVFusion
其中 BEVFusion 很值得重点研究。
5.2 BEV 感知（Bird's Eye View）








juejin.cn


BEV 可以理解为把不同摄像头、不同传感器的信息统一转换到鸟瞰空间。

例如，车辆前、后、左、右的摄像头，最终都转换到车辆坐标系下的 BEV 特征图。

这样就可以统一进行：
- 3D目标检测。
- 车道线检测。
- 道路分割。
- Occupancy Prediction。
- 运动预测。
重点模型：
模型	主要学习内容
Lift-Splat-Shoot	从 Camera 特征提升到 BEV
BEVDet	Camera-only BEV 3D检测
BEVDepth	利用深度监督增强 BEV
BEVFormer	Transformer 时空 BEV 特征
BEVFusion	多模态 BEV 融合
StreamPETR	时序 3D 目标检测

建议重点看 Lift-Splat-Shoot、BEVDepth、BEVFormer、BEVFusion。

这一阶段的实践项目：

用 nuScenes 跑通一个 BEV 3D 检测模型，理解：
1. 多摄像头图像如何提取特征。
2. 如何将图像特征转换为 BEV。
3. 如何引入深度信息。
4. 如何融合 LiDAR 特征。
5. 如何预测 3D Bounding Box。