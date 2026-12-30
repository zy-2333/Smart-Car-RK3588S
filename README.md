# RK3588S 智能车 · 视觉感知与自主决策

![C++17](https://img.shields.io/badge/C%2B%2B17-车载决策-00599C) ![Python](https://img.shields.io/badge/Python-视觉训练与部署-3776AB) ![C](https://img.shields.io/badge/C-TC264%20控制-455A64) ![RKNN](https://img.shields.io/badge/RKNN-RK3588S-087F72)

**第 21 届全国大学生智能汽车竞赛 · 人工智能模型组 · 南工绝影战队**

车载程序从 AR 共享内存读取赛道画面，同时回答两个问题。**路在哪里？** U-Net 分割出道路，巡线算法在俯视图里提取中线。**路上有什么？** PP-YOLOE+ 找到车辆、行人、金币和路牌。两路结果按帧号会合，决策模块调整目标路径和速度，最后通过串口把转向与速度发给下位机。

[车载程序](vehicle/) · [视觉模型](vision/) · [模型下载](weights/) · [带标注样本](samples/) · [下位机](embedded/) · [场外定位](localization/) · [算法实验](experiments/) · [联调记录](docs/)

| 弯道与金币 | 近距离车辆 | 路牌与分岔 |
| :---: | :---: | :---: |
| [![弯道与金币](samples/segmentation/images/000032.jpg)](samples/segmentation/masks/000032.png) | [![车辆和金币](samples/detection/new_00044.jpg)](samples/detection/new_00044.json) | [![比较左右路线概率的路牌](samples/detection/new2_00026.jpg)](samples/detection/new2_00026.json) |
| 看道路掩码 | 看目标框 | 看路牌框 |

## 核心实现

| 模块 | 代码入口 | 关注点 |
| --- | --- | --- |
| C++ · 车载感知与决策 | [异步分割](vehicle/Smart-Car-RK3588S-Final/src/perception/unet_seg_async.cpp) → [帧匹配](vehicle/Smart-Car-RK3588S-Final/src/tasks/task_decision.cpp) → [转向控制](vehicle/Smart-Car-RK3588S-Final/src/control/control.cpp) | 当检测结果晚于道路分割返回时，如何找到同一时刻的候选路径 |
| Python · 训练与移植 | [道路分割训练](vision/unet/road_unet_pipeline/train_road_unet.py) · [目标检测流水线](vision/ppyoloe/pipeline/) · [量化实验](experiments/quantization/) | 从标注、模型训练到 RKNN 部署，怎样对齐输出张量和类别 |
| C · 底盘控制 | [指令解析](embedded/tc264-v0.0.9/code/parser.c) → [周期任务](embedded/tc264-v0.0.9/user/cpu0_main.c) → [双轮 PID](embedded/tc264-v0.0.9/code/motor.c) | 如何把串口指令转成速度与转向目标，再用编码器反馈修正输出 |

## 项目导览

| 任务 | 从这里开始 | 读完可以回答 |
| --- | --- | --- |
| 看一次完整决策 | [从一帧图像到串口指令](docs/frame-walkthrough.md) | 两个模型异步返回，车辆如何避免使用过期路径 |
| 看实际代码 | [车载源码导读](vehicle/Smart-Car-RK3588S-Final/src/) | 从 `main` 开始应当依次读哪些文件 |
| 做模型训练与移植 | [目标检测](vision/ppyoloe/) · [道路分割](vision/unet/) · [路牌 OCR](vision/ocr/) | 输入怎么组织，导出后要检查哪些张量和标签 |
| 取权重与样本 | [4 个 RKNN 模型](weights/) · [4 个 ONNX 模型](https://github.com/zy-2333/Smart-Car-RK3588S/releases/tag/v1.0.0) · [16 组样本](samples/) | 哪些可以在电脑上验证，哪些需要开发板 |
| 看避障与巡线 | [元素决策](vehicle/Smart-Car-RK3588S-Final/src/elements/) · [转向控制](vehicle/Smart-Car-RK3588S-Final/src/control/) | 路牌、行人、车辆与金币如何改变行驶轨迹 |
| 做硬件联调 | [TC264 车控](embedded/) · [AprilTag 定位](localization/) · [接口核对表](docs/interfaces.md) | 为什么串口收到数据却没有转向，或定位端发包而地图不动 |
| 在电脑上打开监控 | [只读启动器](vehicle/Final-Local/) · [视频协议与回放](vehicle/Smart-Car-RK3588S-Final/tools/monitor/) | 怎样查看双路视频、定位和历史录像 |

## 系统如何运行

```mermaid
flowchart TD
    F["AR 共享内存 · RGB"] --> R["读取与编号"]
    R --> D["PP-YOLOE+ 目标检测"]
    R --> U["U-Net 道路分割"]
    U --> L["透视变换与边线跟踪"]
    L --> P["候选中线与路径缓存"]
    P --> M["按帧号匹配"]
    D --> M
    M --> E["车辆 / 行人 / 金币 / 路牌"]
    E -->|路牌区域| O["OCR → 文本推理"]
    O -->|选择方向| E
    E -->|偏移与目标速度| C["路径采样与非线性 PD"]
    P --> C
    C --> T["UART → 下位机"]
    L -.-> V["车载叠加画面"]
    E -.-> V
    V -->|UDP| W["电脑端监控和回放"]
    A["场外 AprilTag 定位"] -.->|需核对接收端口| W
```

检测分支按队列取结果，分割分支优先返回新结果。默认配置给检测和分割分别分配 2 个、3 个工作线程。路径缓存保留最多 20 份快照，检测与路径允许相差 1 帧。这个设计让巡线可以持续更新，检测匹配失败时丢弃该次元素更新。[查看决策循环](vehicle/Smart-Car-RK3588S-Final/src/tasks/task_decision.cpp)

## 不接车也能开始

### 1. 下载项目

```bash
git clone --filter=blob:none https://github.com/zy-2333/Smart-Car-RK3588S.git
cd Smart-Car-RK3588S
```

[主线权重](weights/)包含 4 个板端模型。[早期七类检测](vision/ppyoloe/standalone_7cls/)另存一份实验模型。样本包括 10 张目标检测图与 43 个框、6 张道路图及对应掩码。完整训练集、录像、个人配置、虚拟环境和厂商运行库未打包。电脑推理用的 ONNX 文件可[单独下载](weights/README.md)。

下载后，可在仓库根目录用 Linux 终端或 Git Bash 核对[样本清单](samples/SHA256SUMS)中的 32 个文件。全部显示 `OK`，说明图片和标注都与仓库记录一致。

```bash
sha256sum -c samples/SHA256SUMS
```

### 2. 用一个路口理解整套算法

打开[这一帧](samples/detection/new2_00026.jpg)和[对应标注](samples/detection/new2_00026.json)。蓝牌给出两个百分比，前方还有一辆车和金币。车辆框交给避障模块，路牌框用于截取文字区域，金币能否拾取还取决于当前避障状态。路牌由 OCR 读字，文本推理模块再给出选道结果。阅读[这个例子的完整过程](docs/frame-walkthrough.md)。

### 3. 在 Windows 打开只读监控

在仓库根目录的 PowerShell 中运行以下命令。首次运行需安装 Python 3.11。

```powershell
py -3.11 -m venv vehicle\Final-Local\.venv
.\vehicle\Final-Local\.venv\Scripts\python.exe -m pip install -r .\vehicle\Final-Local\requirements.txt
.\vehicle\启动决赛监控.cmd
```

浏览器打开 [http://127.0.0.1:5000](http://127.0.0.1:5000)。没有视频源时显示未连接。此入口关闭自动录像，拒绝控制类 POST 请求。需要回放时，把本地 MP4 放入 `vehicle/Final-Local/recordings/`，再打开[历史页](http://127.0.0.1:5000/history)。

### 4. 准备板端环境

先按[依赖清单](docs/dependencies.md)准备外部组件。再按[构建与部署说明](vehicle/Smart-Car-RK3588S-Final/)准备 Linux AArch64、OpenCV、libcurl 和 RKNN Runtime。先核对模型、外部帧源、串口协议和控制权，再进行台架联调。启动车载程序会尝试向下位机申请控制权。

## 版本与复现边界

| 项目 | 本次整理的版本与已知差异 |
| --- | --- |
| 车载程序 | 采用团队仓库 `main` 的 `1622d06` 作为决赛参考快照。该提交更新了回放页，车载源码和配置与 `155c3c9` 一致。未找到能独立确认实车烧录状态的全国决赛标签。 |
| 模型 | 归档里有可供测试的检测、分割和 OCR 模型。未找到配置中同名的 `model-7-10.rknn` 和 `model-7-6.rknn`，两个候选模型都保留原名。[查看对应关系](weights/) |
| 下位机 | 保留 TC264 v0.0.9 的车控应用代码。它使用 `-yaw.set`，本版上位机发送 `-angle.set`。两者不能据此认定为实车配套版本。 |
| 验证范围 | 已做电脑端 ONNX 前向推理、样本检查、监控页面与本机 UDP 测试。RK3588S 的 NPU 推理、实车闭环和场外多相机定位仍需对应硬件验证。[查看验证细节](docs/verification.md) |

## 项目来源

这是南工绝影战队竞赛项目的个人整理版。车载代码来自团队的 [Smart-Car-RK3588S](https://github.com/HITSZ-NGJY-AIModel-1/Smart-Car-RK3588S/commit/1622d06bc74e2c0e7ad70d48dc311ef2f0c37b6b) 参考快照，视觉训练、定位和下位机材料来自同期项目归档。团队仓库有访问限制，本页的代码阅读和样本链接都指向当前仓库。

各组件的来源、第三方许可和未纳入材料见[来源说明](docs/sources.md)。请勿在项目内提交个人接口密钥、设备登录信息或现场录像。
