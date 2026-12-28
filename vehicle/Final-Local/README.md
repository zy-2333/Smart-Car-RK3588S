# 只读监控与录像回放

[车载工程与监控](../README.md) · [UDP 分片格式](../Smart-Car-RK3588S-Final/tools/monitor/)

[启动器](start_monitor.py)复用团队的 Flask 页面。网页始终只绑定本机回环地址，默认也只接收本机发来的 UDP 数据。启动器没有创建自动录像任务，并在 Flask 处理请求前拦截 GET、HEAD、OPTIONS 以外的方法。

## 首次启动

在 Windows 的仓库根目录运行。依赖版本来自本次测试环境。

```powershell
py -3.11 -m venv vehicle\Final-Local\.venv
.\vehicle\Final-Local\.venv\Scripts\python.exe -m pip install -r vehicle\Final-Local\requirements.txt
.\vehicle\启动决赛监控.cmd
```

以后可直接双击上一级的启动脚本。默认地址为 [本地监控](http://127.0.0.1:5000)，按 `Ctrl+C` 退出。

| 场景 | 操作与预期 |
| --- | --- |
| 只看回放 | 自行建立 `recordings/`，放入能在浏览器播放的 MP4，打开 `/history`。目录以本启动器所在位置为准。 |
| 接车载和定位画面 | 在可信局域网内运行 `.\vehicle\启动决赛监控.cmd --lan-input`，允许所需 UDP 端口入站。网页仍只在本机可访问。 |
| 5000 被占用 | 使用 `--port 5050` 切换网页端口。UDP 端口不随此参数改变。 |
| 不自动打开浏览器 | 使用 `--no-browser`。 |
| 控制按钮返回 403 | 查看器已拦截写操作。可正常使用视频、定位和历史查询。 |
| 画面显示未连接 | 查看 `/api/car/online` 和 `/api/loc`，再检查发送目标、端口与分片格式。 |

`tools/run_monitor.py` 是原始监控入口，具有指令发送和录像能力。演示、查阅和离线复盘请使用本目录的启动器。
