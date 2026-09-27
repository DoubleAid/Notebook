# IMU 标定方案

IMU的标定方案我自己尝试了两种

+ 第一种是自己实现，计算相机相邻两帧之间标定板的位姿，计算出相邻两帧的位姿变化，imu积分计算出这两帧之间的位姿变化，进而求出cam到imu的外参，通过多帧构建一个全局优化，得出最终的外參

+ 第二种是使用Kalibr进行标定，它不把运动看成“离散”的，而是用 B-Spline 曲线拟合出设备在任意时刻的精确位姿，这能更好地利用 IMU 的高频数据，抑制噪声。它解决了你代码里最核心的缺失——时间偏移的估计

## IMU 参数

使用 Allan 方差分析工具

+ gyroscope_noise_density	陀螺仪白噪声 (角度随机游走)
+ accelerometer_noise_density	加速度计白噪声 (速度随机游走)
+ gyroscope_random_walk	陀螺仪偏置随机游走
+ accelerometer_random_walk	加速度计偏置随机游走

