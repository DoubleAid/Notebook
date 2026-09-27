# VIW 视觉 IMU 轮速计里程计

## 概述

VIW 融合 视觉 IMU 轮速计 三种传感器，可以支持单目双目两种模式，在 VINS-MONO 的基础上添加了轮速计融合，白天/黑夜模式， 打滑检测

## 整体流程

### 输出

| topic | 类型 | 含义 |
| ---- | ---- | ---- |
| wheel_parallax_slip   | CustomData<int>   | 是否打滑 1 打滑 0 未打滑    |
| /viw/keypoints        | PointCloudData    | 输出特征点的3D坐标          |
| /viw/odometry         | OdometryData      | 当前帧的位姿               |
| /viw/keyframe_pose    | OdometryData      | 关键帧的位姿               |
| /viw/extrinsic        | OdometryData      | 相机和IMU之间的外參，固定输出|

## 传感器丢失机制

VIW 组件内置了完善的传感器丢失检测机制：

1. **检测原理**：根据传感器频率计算理论时间间隔，若实际间隔超过理论值的 1.5 倍，则认为数据丢失
2. **丢失计数**：每次丢失递增计数，丢失次数越多，检测间隔越长（避免频繁告警）
3. **异常标志**：IMU 丢失设置 `imu_abnormal=1`，轮速丢失设置 `wheel_abnormal=1`
4. **数据恢复**：传感器数据恢复时重置计数，记录恢复日志
5. **缓存清理**：每 100ms 清空 IMU/轮速时间戳缓存

## 打滑检测

打滑检测有两套机制，两套机制是互斥的，`USE_SLIP_DETECTION_IN_ESTIMATOR` 控制使用哪一套

+ 一套是 SlipDetector (外部模式): 在 `inputImage()` 中调用，__早于优化__。此时还没有优化后的位姿，只能基于原始传感器数据做快速判断。它的目的&#x662F;__&#x5C3D;早发现打滑__，在优化之前就上报给上层融合模块，让上层提前知道轮子可能打滑了。

+ 另一套是 __Estimator内部（内部模式）__：在 `processImage()` 中调用，__在优化之前__（注意看代码位置，它在 `optimization()` 之前）。它利用的&#x662F;__&#x9884;积分的结果__（`delta_p`、`wheel_angular_z_buf` 等）。它的目的&#x662F;__&#x5728;优化过程中使用__，比如控制轮速计内参是否标定、控制预积分中轮速计数据的权重。

### SlipDetector 类（外部模式）

#### 特征提取层（`slipDetection()` 中）

- __IMU 特征__：`calculateImuSlipInfoFromInterval()` → 计算 `mean_gyr_angular_velocity_`（IMU 偏航角速度均值）

- __轮速计特征__：`calculateWheelSlipInfoFromInterval()` → 计算：

  - `mean_wheel_linear_velocity_`（轮子线速度均值）
  - `mean_wheel_angular_velocity_`（轮子角速度均值）
  - `mean_left_wheel_omega_` / `mean_right_wheel_omega_`（左右轮转速均值，基于差速轮模型）

- __轮-IMU 角度差__：`calculateAngleDiffWheel2GYR()` → 计算低速时轮子角速度与 IMU 角速度的积分差

- __视觉特征__：`calculateMeanParallax()` → 计算特征点平均视差

#### 单帧判断层（getWheelSlippingState()）

| 条件 | 状态 |
| ---- | ---- |
| 轮子运动 && 视差很小 | 	严重打滑 (3)
轮子旋转 && IMU不转 && 角速度比过大 | 严重打滑 (3)
轮子缓慢运动 && 视差变化很小 | 轻微打滑 (2)
其他 | 未打滑 (0)

#### 滑动窗口累积层（`isWheelTotalRotatingEnough()`）

- 维护 `slip_window_` 滑动窗口（大小 = `use_num_total_threshold`）
- 统计窗口内打滑状态总和 `slip_sum`
- 累计左右轮转角 `total_left_wheel_theta_` / `total_right_wheel_theta_`
- 触发条件：`slip_sum >= use_num_threshold * 3` __或__ `isWheelImuAngleDiffEnoughInLowAngularSpeed()`

### Estimator 内部打滑检测（内部模式）

当 `USE_SLIP_DETECTION_IN_ESTIMATOR == true` 时使用，在 `processImage()` 中每帧执行。

#### 特征提取

+ 轮速线速度：wheel_linear_velocity = delta_p / sum_dt（从轮速预积分中获取）
+ 轮速角速度：wheel_angular_velocity（从 wheel_angular_z_buf 取平均）
+ IMU 角速度：imu_angular_velocity（从 gyr_buf 取平均）
+ 视觉视差：parallax（从 addFeatureCheckParallax() 获取）

#### 多级阈值判断

| 条件 | 标志 |
| ---- | ---- |
轮速线速度大 && 视差小 && 视差有效 | flag=3
轮速角速度大 && IMU角速度小	| flag=3
轮速角速度中等 && IMU角速度中等 && 轮速线速度小	 | flag=2
轮速线速度中等 && 视差小 && 视差有效 | flag=2
其他 | flag=0

#### 滑动窗口累积

+ 维护 viw_slip_window 滑动窗口（大小 = use_num_total_threshold）
+ 累计左右轮转角 total_wheel_theta_r / total_wheel_theta_l
+ 触发条件：slip_sum >= use_num_threshold * 3 且 max(theta_r, theta_l) > use_total_wheel_theta_threshold * 2π

#### 回调上报

通过 `callback_` 上报 `wheel_parallax_slip` 给上层融合模块

+ 触发时上报 wheel_parallax_slip = 1
+ 未触发时上报 wheel_parallax_slip = 0

### 两套机制的对比

特性 | SlipDetector（外部）| Estimator内部（内部）
| ---- | ---- | ---- |
调用位置 | inputImage() | processImage()
调用频率 | 每 0.15s	| 每帧
数据来源 | 独立缓冲区 | 预积分结果
视差计算 | 独立计算	| 复用 addFeatureCheckParallax()
左右轮转角 | 基于差速轮模型	| 基于预积分 theta_r/theta_l
触发条件 | slip_sum >= use_num_threshold*3 或 角度差 | slip_sum >= use_num_threshold*3 且 转角阈值


