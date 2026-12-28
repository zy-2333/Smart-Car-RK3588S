# 车载主程序与电脑端监控

[返回项目首页](../README.md) · [系统接口](../docs/interfaces.md)

这里保留了两套运行环境。`Smart-Car-RK3588S-Final` 面向车载 Linux 开发板，负责感知、决策和指令发送。`Final-Local` 在电脑上加载同一套监控页面，只接收画面和定位数据。

| 入口 | 运行位置 | 适合做什么 |
| --- | --- | --- |
| [启动决赛监控.cmd](启动决赛监控.cmd) | Windows | 使用本目录下的独立 Python 环境打开查看器 |
| [Final-Local](Final-Local/) | 电脑 | 配置回放文件、局域网输入和页面端口 |
| [车载工程](Smart-Car-RK3588S-Final/) | RK3588S | 构建 `smart-car`，准备模型和外部共享内存 |
| [源码目录](Smart-Car-RK3588S-Final/src/) | 阅读与调试 | 按调度、感知、元素、控制和通信逐层跟踪 |
| [工具目录](Smart-Car-RK3588S-Final/tools/) | 配套调试 | 理解原始监控、视频接收与 GLB 文字提取工具的用途 |

启动器用相对路径查找 `Final-Local/.venv` 和相邻的 `Smart-Car-RK3588S-Final/tools`。复制工程时保留这一层目录关系。启动查看器不需要板端权重或 API 密钥。
