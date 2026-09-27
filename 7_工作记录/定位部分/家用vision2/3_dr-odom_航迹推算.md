# dr-odom 航迹推算

## 输入

| topic | 数据类型 | 变量名称 | 含义 |
| ---- | ---- | ---- | ---- |
| `/bias` | `IMUData` |  | `IMU零偏/偏置` |
| `/imu0` | `IMUData` | `imu_data_topic_` | |
| `/Ser_odom` | `WheelEncoderData` | `wheel_data_topic_` |
| `/anomaly/arithmetic` | `CustomData<int>` |  | `算法异常通知` |
| `wheel_parallax_slip` | `CustomData<int>` |  | `车轮是否打滑 1 打滑 0 未打滑` |

## 输出

| topic | 数据类型 | 含义 |
| ---- | ---- | ---- |
| `/dr/odometry` | OdometryData | dr 计算出来的位姿 |

## 流程

```
processWheel()  ← 主入口，驱动整个流程
    │
    ├── processImu()  →  updateIMU()    ← 只处理 IMU，输出姿态 (roll, pitch, yaw)
    │                                       使用 Mahony 互补滤波
    │
    └── 轮速直接积分                        ← 使用轮速，计算位置
         last_R_ = eulerAnglesToRotationMatrix(last_rqy_)  ← 从 IMU 获取姿态
         world_vel_vec = last_R_ * local_vel_vec           ← 用姿态将轮速转到世界系
         last_P_ += world_vel_vec * dt                     ← 积分得到位置
```