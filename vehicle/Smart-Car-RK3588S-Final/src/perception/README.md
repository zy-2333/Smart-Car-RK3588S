# 视觉推理与道路几何

[源码导读](../README.md) · [训练与移植](../../../../vision/)

| 文件 | 输入 | 输出与检查点 |
| --- | --- | --- |
| [rknn_ppyoloe_pool.cpp](rknn_ppyoloe_pool.cpp) | 图像和检测权重 | 从多尺度回归、分类和得分分支解码候选框，再执行 NMS。类别数来自标签文件的行数。 |
| [unet_seg_async.cpp](unet_seg_async.cpp) | 同一编号的图像 | 道路掩码，决策侧查找类名 `road`。模型输出含义和阈值需要一起核对。 |
| [rknn_ocr.cpp](rknn_ocr.cpp) | 路牌图像、检测和识别权重、字典 | 检出文字区域后识别字符序列，由路牌任务组合文本。 |
| [sideline.cpp](sideline.cpp) | 已变换到俯视坐标的掩码 | 从底部有效区域找种子，沿轮廓追踪边线，平滑、按弧长重采样并按偏移量构造候选中线。 |

透视变换在[决策循环](../tasks/task_decision.cpp)中完成。`warpPerspective` 处理掩码，`perspectiveTransform` 将选中的路径点投回图像。检查弯道误差时，建议依次比较原掩码、俯视边线、候选中线和回投影结果。
