时序感知、目标跟踪与运动预测
建议学习时间：3～4 周。

到这里，你已经学会单帧图像和单帧点云感知。

但是自动驾驶不是只看一张图片。

比如一辆车：
- 当前在哪里？
- 过去几秒在哪里？
- 当前速度是多少？
- 接下来会往哪里走？
这就涉及 Tracking 和 Prediction。
7.1 多目标跟踪（MOT）
重点模型：
模型	主要特点
SORT	Kalman Filter + 匈牙利匹配
DeepSORT	增加外观特征
ByteTrack	高低置信度检测框关联
CenterTrack	检测与跟踪结合
AB3DMOT	3D目标跟踪

建议先理解 SORT 和 DeepSORT，再看 ByteTrack、AB3DMOT。
7.2 运动预测（Motion Forecasting）








ai.stanford.edu


需要学习：
- 车辆运动模型。
- Kalman Filter。
- LSTM / GRU 轨迹预测。
- Transformer 轨迹预测。
- 多模态轨迹预测。
- Map-aware Prediction。
代表模型：
- Social-LSTM
- VectorNet
- TNT
- MTR
- Wayformer
数据集：
- nuScenes Prediction
- Argoverse 2 Motion Forecasting
- Waymo Motion Dataset
Waymo Motion Dataset 尤其适合研究车辆、行人和骑行者之间的交互及运动预测。