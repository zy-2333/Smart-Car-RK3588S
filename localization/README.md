# AprilTag 场外定位

[项目首页](../README.md) · [监控接收端](../vehicle/Smart-Car-RK3588S-Final/tools/monitor/) · [定位参数](config.json)

场外相机同时观察场地参考标签和车体标签，计算车辆在场地中的位置与朝向。此路径可以独立于车载前视巡线运行，适合在回放时比较车辆轨迹与前方画面。

## 从相机到位姿

| 环节 | 实现 | 应关注的变量 |
| --- | --- | --- |
| 启动与选相机 | [main.cpp](src/app/main.cpp) · [camera_selection.cpp](src/io/camera_selection.cpp) | 相机编号、可用设备和画面方向 |
| 标签检测 | [apriltag_detector.cpp](src/core/apriltag_detector.cpp) | 启用的标签族、允许的 ID、汉明距离与决策裕量 |
| 坐标映射 | [coordinate_mapper.cpp](src/core/coordinate_mapper.cpp) | 标定点的 ID、实际坐标和车体标签角点顺序 |
| 时序与多相机融合 | [detector_runtime.cpp](src/core/detector_runtime.cpp) | 历史位姿、短时预测、每路最新测量和发送频率 |
| 输出与显示 | [network_sender.cpp](src/io/network_sender.cpp) · [visualization.cpp](src/core/visualization.cpp) | 目标端口、朝向角单位与叠加画面 |

参考配置中车体 ID 为 4，参考点为 0、1、2、3，最少需要 4 个参考点。代码也有恰好 3 点时的仿射分支，是否能到达该分支受最少参考点设置影响。4 点及以上走单应矩阵路径。场地更换后要重新标定，避免沿用旧坐标。

## 坐标与消息

多相机融合对位置求均值，对朝向先平均正弦和余弦，再用 `atan2` 恢复角度。这样可处理角度跨越 ±180° 的情况。发送端把内部 `(x, y)` 放到消息中的 `[y, 0.16, x]`，航向角由弧度转为度后放入 `euler[1]`。

**当前两个程序的默认端口不同。** 本目录的 `network.send.port` 为 9005，电脑监控的 `ROBOT_POSITION_LISTEN_PORT` 为 9009。直连演示需在实验配置副本中统一目标 IP 和端口，或确认现场转发链路。调试模式还会追加时间信息，接入前用 JSON 解析器检查实际报文边界。

## 构建环境

先在仓库根目录按[定位依赖清单](../docs/dependencies.md#场外定位)准备 AprilTag 和 nlohmann/json。[CMakeLists.txt](CMakeLists.txt) 使用 C++20 和 OpenCV。Windows 网络发送需要 Winsock。若 CMake 无法找到 OpenCV，在配置命令中加上 `-DOpenCV_DIR=<包含 OpenCVConfig.cmake 的目录>` 并确认编译器 ABI 匹配。

```bash
cmake -S localization -B localization/build
cmake --build localization/build --config Release
```

当前保留的是归档工作树中的实现。原始拍摄场地、多机位标定与实际发送链路未在此次发布中重新验证。
