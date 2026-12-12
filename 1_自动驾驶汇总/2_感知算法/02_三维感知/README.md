第二阶段：三维感知（3D Perception）
建议学习时间：6～8 周。

这是我认为你最应该重点投入的部分。

因为在自动驾驶、机器人中，我们最终不是只想知道图像中有一辆车，而是需要知道：
- 车距离我多远？
- 车在我的什么方向？
- 车的长宽高是多少？
- 车在三维空间中的位置是什么？
- 它相对于我的运动方向是什么？
这就从 2D 感知进入 3D 感知。
4.1 深度估计（Depth Estimation）
首先要解决的问题是：如何从图像获得距离信息？

需要学习三类方法：
方法	核心思想	代表模型
单目深度	一张图估计深度	MiDaS、Depth Anything
双目深度	左右图像视差估计深度	PSMNet、RAFT-Stereo、IGEV-Stereo
多视角深度	多视角几何约束估计深度	MVSNet、Cascade-MVSNet

这里有一个非常重要的知识：

单目深度估计不天然具有真实的绝对尺度。

很多单目模型可以得到相对深度，但并不意味着输出的 5 米就一定是真实的 5 米。

这也解释了为什么双目、LiDAR、IMU 等传感器在机器人系统中很重要。

建议重点学习：
1. 相机内参、外参。
2. 针孔相机模型。
3. 双目视差与深度计算。
4. 深度图到点云的转换。
5. 深度估计网络。
4.2 点云处理（Point Cloud Processing）
接下来学习 LiDAR。

点云与图像有很大区别：
- 图像是规则的二维网格。
- 点云是无序的三维点集合。
- 点云具有真实的空间几何信息，但密度不均匀。
建议按这个顺序：
模型	需要理解的内容
PointNet	直接处理无序点云
PointNet++	局部区域特征学习
VoxelNet	点云体素化
SECOND	稀疏卷积处理点云
PointPillars	Pillar 表示与高效检测
CenterPoint	基于中心点的 3D 检测

重点是理解三种点云表示：
- Point-based：直接使用点。
- Voxel-based：体素化。
- BEV/Pillar-based：投影到鸟瞰平面。
不必全部实现，建议实现 PointPillars 或使用 OpenPCDet 跑通 SECOND。
4.3 3D 目标检测（3D Object Detection）


这里要学习的是如何从图像或点云中检测三维物体。

重点模型：
模型	输入	主要特点
Frustum PointNet	RGB + LiDAR	先 2D 检测，再提取 3D 点云
PointPillars	LiDAR	高效点云检测
SECOND	LiDAR	Voxel + Sparse Conv
CenterPoint	LiDAR	中心点检测
FCOS3D	Camera	单目 3D 检测
BEVDet	多摄像头	相机 BEV 检测

建议重点理解 PointPillars、CenterPoint 和 BEVDet。
4.4 3D Occupancy Prediction
这是近年来自动驾驶非常重要的方向。

传统 3D 检测只输出几个物体的 3D Bounding Box。

但是实际道路环境非常复杂，很多东西无法简单地用一个框描述。

例如：
- 道路边缘。
- 隔离带。
- 树木。
- 墙壁。
- 不规则障碍物。
- 可行驶空间。
Occupancy 希望直接回答：

三维空间中的每个位置被什么占据？


推荐了解：
- SurroundOcc
- TPVFormer
- OccFormer
- OpenOccupancy
- Occ3D
这个方向和传统检测有很大区别，也是从物体级感知走向空间级感知的重要一步。
4.5 这一阶段的数据集
数据集	数据类型	主要任务
KITTI	Camera + LiDAR + GPS/IMU	3D检测、双目、里程计
nuScenes	6 Camera + LiDAR + Radar + GPS/IMU	3D检测、跟踪、多传感器融合
Waymo Open Dataset	多 Camera + 多 LiDAR	3D检测、跟踪、分割
Argoverse 2	多 Camera + LiDAR	3D检测、运动预测
SemanticKITTI	LiDAR	点云语义分割

我建议学习顺序是：
1. KITTI：先理解数据格式和 3D 几何。
2. nuScenes：学习多传感器和多摄像头。
3. Waymo：进一步学习大规模 3D 感知。
nuScenes 包含 6 路相机、LiDAR、Radar、GPS 和 IMU，非常适合研究多传感器感知。