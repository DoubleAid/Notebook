# vision-tag 二维码检测

## 输出

| topic | 数据类型 | 含义 |
| ---- | ---- | ---- |
| location/tag | OdometryData | 检测到的二维码的位姿 |

如果检测失败，发布无效位姿（值为15表示无效）

```cpp
std::make_shared<common::OdometryData>(image_time_stamp,
                                        published_tag_topic_,
                                        Eigen::Vector3d(15, 15, 15),
                                        Eigen::Quaterniond(15,15,15,15));
```

