# 双路视频、定位和历史回放

[启动只读查看器](../../../Final-Local/) · [接口表](../../../../docs/interfaces.md)

[udp_receiver.py](udp_receiver.py) 管理两路视频和一路位置数据。[app.py](app.py) 提供 Flask 页面，使用 [实时模板](templates/index.html) 与 [回放模板](templates/history.html)。端口和超时在 [config.py](config.py) 中定义。

| 输入 | 默认端口 | 页面如何使用 |
| --- | --- | --- |
| 车载 UDP | 9008 | 重组 JPEG，由 `/video/car` 输出 MJPEG，`/api/car/online` 查询在线状态 |
| 定位画面 UDP | 9006 | 独立重组 JPEG，由 `/video/loc` 输出 |
| 位姿 UDP | 9009 | 解析 `robot_position`，`/api/loc` 提供平面坐标、角度和接收时间 |

视频分片带 12 字节小端头，按 `<IHHI` 解包。字段依次为帧号、从 0 开始的分片索引、总片数和整帧 JPEG 字节数。接收器按索引组装，丢弃重复片并检查总长度，默认重组超时为 0.1 秒。只发送一段裸 JPEG 无法通过此协议。

定位消息示例取自接口结构。前端使用 `pos[0]`、`pos[2]` 和 `euler[1]`。

```json
{"type":"robot_position","pos":[1.2,0.16,3.4],"euler":[0,30,0]}
```

历史页从 `/api/history/files` 获取 MP4，按修改时间倒序显示。原始入口可使用 [video_saver.py](video_saver.py) 录像。只读启动器仅展示已有文件。
