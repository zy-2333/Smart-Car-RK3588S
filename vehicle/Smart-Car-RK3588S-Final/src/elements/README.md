# 赛道元素与避让策略

[源码导读](../README.md) · [元素调度](elements.cpp) · [配置结构](decision_config.hpp)

检测与路径匹配成功后，`updateAllElements` 依次更新车辆、行人、金币和路牌。各模块读取彼此的活跃状态，决定是否调整偏移量、速度或行驶方向。理解一次动作要同时看检测结果、车辆当前阶段和上一帧留下的状态。

| 元素 | 处理机制 | 调试入口 |
| --- | --- | --- |
| [车辆](element_car.cpp) | 经过 `Idle → Prepare → AvoidStart → AvoidIn` 等阶段，结合道路与车辆相对位置决定避让方向。支持从道路掩码去除车体区域。 | 检查目标连续性、方向投票、左右偏移和退出条件。 |
| [行人](element_people_onlystop.cpp) | 使用 `Idle、Prepare、Danger、Stop、Go` 状态，依据危险程度停车等待或恢复。 | 检查类别名 `people`、危险区域和消失计数。无道路分支也会查询行人建议速度。 |
| [金币](element_coin.cpp) | 在俯视图里按沿路距离筛选目标，结合已有跟踪结果和允许的偏移范围选点。 | 查看 `collectCoinCandidates` 与 `shouldMakeLine`，区分常规偏移和近距离改线。 |
| [路牌](element_sign.cpp) | 结合检测框、蓝色区域与面积门限减速或停车。首次有效方向可启动后续交替策略。 | 对照 [OCR 与文本推理](../tasks/task_sign_recognition.cpp)、冷却时间和分岔检测。 |
| [起停标志](element_go_and_stop.cpp) | 通过独立入口接收检测结果，服务起步与停止阶段。 | 快照中的 `go_and_stop.enable` 关闭，阅读时区分实现与实际开关。 |

车辆、行人、金币、路牌在默认配置中开启，石块和起停策略关闭。标签表中存在某个类别，并不代表程序已启用相应策略。
