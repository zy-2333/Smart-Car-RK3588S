# 模型路径和字典

程序从运行目录解析模型相对路径。下表假定工作目录为车载工程的 `build/`，所有权重见[下载与校验](../../../weights/)。

| 模块 | 本目录已有文件 | 默认配置还需的文件 |
| --- | --- | --- |
| 检测 | [10 行车端标签](ppyoloe_s/label_list.txt) | `ppyoloe_s/model-7-10.rknn` |
| 分割 | [道路类别](unet_seg/coco.names) | `unet_seg/model-7-6.rknn` |
| OCR | [字符字典](ocr/ppocr_keys_v1.txt) | `ocr/det.rknn` 和 `ocr/rec.rknn` |

OCR 可从本目录执行 `cp ../../../weights/ocr/*.rknn ocr/` 配齐两个文件。训练侧与车端的检测标签存在命名差异，参看[逐行对照](../../../vision/ppyoloe/)。没有证据表明改名即可让检测和分割候选模型与原参数匹配。
