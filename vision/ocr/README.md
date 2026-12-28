# 路牌 OCR 与方向推理

[视觉总览](../README.md) · [路牌状态机](../../vehicle/Smart-Car-RK3588S-Final/src/elements/element_sign.cpp) · [文字任务](../../vehicle/Smart-Car-RK3588S-Final/src/tasks/task_sign_recognition.cpp)

路牌有两层检测。PP-YOLOE+ 先在整帧里定位蓝色牌面，文字检测模型再从牌面里找文字区域。识别模型输出字符序列，字典映射后得到中文文本。选道还需要理解句意，例如[数字比较](../../samples/detection/new2_00026.jpg)和[带反问的提示牌](../../samples/detection/set2_000141.jpg)。

| 环节 | 文件 | 需要核对 |
| --- | --- | --- |
| PC 转换 | [convert_official_onnx.py](x86_convert/convert_official_onnx.py) | 文字检测输入 `1×3×480×480`，识别输入 `1×3×48×320`。该路径关闭 INT8 量化。 |
| 板端验证 | [Python](rk_test_ocr/infer.py) · [C++](rk_test_ocr/infer.cpp) · [编译脚本](rk_test_ocr/build.sh) | `det.rknn`、`rec.rknn` 和 [字典](../../vehicle/Smart-Car-RK3588S-Final/models/ocr/ppocr_keys_v1.txt) 应成套使用。 |
| Orange Pi 实验 | [main.py](orangepi_deploy/main.py) · [ocr_rknn.py](orangepi_deploy/ocr_rknn.py) | 独立脚本有自己的模型与字典路径，先检查文件常量。 |
| 车载集成 | [rknn_ocr.cpp](../../vehicle/Smart-Car-RK3588S-Final/src/perception/rknn_ocr.cpp) | 文字区域、置信度、字典索引、拼接顺序和空结果处理。 |

## 单独测试 OCR

在安装好板端 RKNN Lite、NumPy 与 OpenCV 的环境中，从仓库根目录执行。这里直接输入整张路牌场景图，车辆运行时会先截取路牌区域。

```bash
cd vision/ocr/rk_test_ocr
mkdir -p models
cp ../../../weights/ocr/*.rknn models/
cp ../../../vehicle/Smart-Car-RK3588S-Final/models/ocr/ppocr_keys_v1.txt models/
python3 infer.py --image ../../../samples/detection/new2_00026.jpg
```

## 文字如何影响车辆

`sign_recognition` 拼接 OCR 文本后按 [prompt.md](../../vehicle/Smart-Car-RK3588S-Final/prompt.md) 请求方向判断。`Y` 对应右道，`N` 对应左道。没有提取到有效方向且达到重试上限时，代码回退到 `N`。默认打开 `enable_alternate`，首次有效识别后可能采用交替策略。

单独测试 OCR 不需要外部服务。车端在线推理需要自行配置本地 `env.json`，切勿把真实凭据放入示例、截图或日志。
