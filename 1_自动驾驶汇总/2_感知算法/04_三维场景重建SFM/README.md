SLAM、定位与三维场景重建
建议学习时间：4～6 周。

这里开始进入机器人感知的另一个重要分支。

前面学习的 3D Detection、BEV 主要关注环境中有什么。

而 SLAM 关注的是：

我在哪里？周围环境是什么样的？我如何持续构建和更新地图？

建议补充以下知识：
技术	主要解决的问题	代表方法
Visual Odometry	相机运动估计	ORB-SLAM、DSO
Visual SLAM	定位与建图	ORB-SLAM3
LiDAR SLAM	激光雷达定位建图	LOAM、LeGO-LOAM
Visual-Inertial SLAM	视觉与 IMU 融合	VINS-Mono、VINS-Fusion
多传感器定位	多源信息融合	FAST-LIO2、LIO-SAM

这里还需要学习：
- 坐标系变换。
- SO(3)、SE(3)。
- 四元数与旋转矩阵。
- PnP、Essential Matrix。
- Bundle Adjustment。
- EKF、因子图优化。
- IMU 预积分。
- 回环检测。
这些知识对理解机器人感知非常重要。
重点：3DGS 与 NeRF






















11











你之前已经关注过前馈式 3DGS，以及多传感器输入如何解决尺度问题。

我建议把 3DGS 放在这一阶段学习，而不是放在普通图像分割之后。

需要区分：
- 3D Detection：识别物体的三维位置。
- Occupancy：描述三维空间占据状态。
- SLAM：估计位姿并构建地图。
- NeRF / 3DGS：表示和重建三维场景。
它们之间有联系，但解决的问题不完全一样。

建议学习：
1. NeRF 基础原理。
2. 3D Gaussian Splatting。
3. 3DGS 与传统 SLAM 的结合。
4. 在线 3DGS。
5. Feed-forward 3DGS。
6. 多传感器约束下的几何重建。
结合你之前提出的思路，我建议未来可以尝试一条研究路线：
多传感器几何约束的前馈式 3DGS
Camera

RGB 图像与语义


Depth / Stereo

深度与真实尺度约束


LiDAR

三维几何约束


IMU / Wheel

运动与尺度辅助约束




Geometry-aware Feature Fusion

多模态特征提取、坐标对齐、时序融合


Feed-forward 3DGS

预测 Gaussian 的位置、尺度、旋转、不透明度与颜色


Metric-scale Local 3D Map

具有真实尺度的局部三维地图，可进一步服务于定位和导航


这可以作为一个长期研究项目。

不过需要注意：IMU 和轮速主要提供运动约束，并不直接等价于绝对尺度测量。实际系统还需要考虑传感器外参、时间同步、漂移和尺度可观性。