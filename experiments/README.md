# 算法实验

[项目首页](../README.md) · [车载决策](../vehicle/Smart-Car-RK3588S-Final/src/tasks/task_decision.cpp) · [视觉模型](../vision/)

这里记录传统巡线、神经网络分割和板端部署的不同实验。各目录对应不同阶段，参数、标签和模型不能直接混用。

| 问题 | 实验入口 |
| --- | --- |
| 用透视变换和边界跟踪能否提取路线？ | [选取变换点](traditional_cv/src/pick_ipm_points.py) · [提取边线](traditional_cv/src/boundary_pipeline.py) |
| 路面分割怎样接入实时画面？ | [U-Net 共享内存推理](unet/early_rk_test/rk_unet_shm_seg_infer.py) · [ROS 分割节点](unet/ros/src/unet_ros_node.py) |
| 多批标注如何合并为训练集？ | [目标检测数据合并](yolo_detection/merge_datasets.py) · [分割标注转换](yolo_segmentation/convert_100withtag_to_yolov8_seg.py) |
| 板端推理结果与电脑端不同时，如何定位差异？ | [量化对照](quantization/) · [分割后处理](yolo_segmentation/rknn_yolov8_seg_postprocess.py) |

历史脚本需要单独准备训练数据、模型与设备环境。执行前先检查脚本内的输入输出路径。ROS 使用的外部工具见[依赖清单](../docs/dependencies.md#训练和实验)。
