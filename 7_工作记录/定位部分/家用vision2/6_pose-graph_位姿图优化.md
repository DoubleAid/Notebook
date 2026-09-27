# pose-graph 位姿图优化

## 输入

| topic | 数据类型 | 变量名 | 含义 |
| ---- | ---- | ---- | ---- |
| `/imu0` |  | imu_data_topic_ | imu数据 |
| `/viw/odometry` |  | viw_odom_topic_ | viw 发布的里程计信息 |
| `/viw/extrinsic` || viw_extrinsic_topic_ | 固定输出，相机到车轮的外參 |
| `/viw/keypoints` || viw_keypoint_topic_ | viw光流点输出 |
| `/viw/keyframe_pose` || viw_keyframe_pose_topic_ | viw 最新的关键帧位姿 |