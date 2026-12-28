# 目标检测 · 10 张图与 43 个框

[样本总览](../README.md) · [训练与车端标签对照](../../vision/ppyoloe/)

每个 JSON 的 `labels` 是目标数组。`x1, y1` 表示左上角，`x2, y2` 表示右下角，原点在左上，单位为像素。以 [new_00044](new_00044.json) 的车辆框为例。

```json
{"name":"car","x1":198,"y1":286,"x2":448,"y2":552}
```

| 图片 | 场景 | 框数 | 标注 |
| --- | --- | ---: | --- |
| [new_00044](new_00044.jpg) | 大面积车辆与远处路牌 | 4 | [JSON](new_00044.json) |
| [new_00027](new_00027.jpg) | 近车遮挡与远处金币 | 2 | [JSON](new_00027.json) |
| [new2_00026](new2_00026.jpg) | 文字中的概率比较、分岔和远车 | 5 | [JSON](new2_00026.json) |
| [new2_00028](new2_00028.jpg) | 画面边缘的部分路牌 | 6 | [JSON](new2_00028.json) |
| [set2_000032](set2_000032.jpg) | 左侧行人和连续金币 | 5 | [JSON](set2_000032.json) |
| [set2_000141](set2_000141.jpg) | 带反问句的路牌 | 5 | [JSON](set2_000141.json) |
| [road_sign_speed_000064](road_sign_speed_000064.jpg) | 限速牌、信号灯、门架与金币 | 4 | [JSON](road_sign_speed_000064.json) |
| [big_stone_000054](big_stone_000054.jpg) | 石块、左道封闭、门架与金币 | 5 | [JSON](big_stone_000054.json) |
| [traffic_lights_000083](traffic_lights_000083.jpg) | 绿灯与斑马线 | 5 | [JSON](traffic_lights_000083.json) |
| [door_000188](door_000188.jpg) | 近距离门架与 STOP 标记 | 2 | [JSON](door_000188.json) |

标注数量为 `coin` 25、`sign` 4、`car` 4、`door` 3、`traffif_light` 2，其余 `stone`、`ban`、`go_and_stop`、`speed`、`human` 各 1。保留了原数据中的拼写和边界框，画面中可见的所有目标未必都有框。
