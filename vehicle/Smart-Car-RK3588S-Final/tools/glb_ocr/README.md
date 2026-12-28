# 从 GLB 纹理整理路牌示例

[工具总览](../README.md) · [路牌识别任务](../../src/tasks/task_sign_recognition.cpp)

该工具独立于行车程序。它从 [GLB 解析器](glb_parser.hpp) 提取纹理，调用车端 OCR 读取其中的文字，再以 [extra_prompt.md](extra_prompt.md) 约束文本服务的输出。[main.cpp](main.cpp) 会把结果追加到配置指定的提示词文件。

准备时先查看 [setting_example.json](setting_example.json)，按开发板实际目录填写 GLB、字典、模型和输出地址。程序从可执行文件所在目录读取私有的 `setting.json`，相对路径也据此解析。建议使用独立输出副本，核对追加的示例后再决定是否采用。不要上传 `setting.json` 或包含真实认证信息的运行记录。

工具的 [CMake 工程](CMakeLists.txt) 复用主项目的 OCR 实现和 RKNN 运行库。仅读取已有路牌样本时无需构建本工具。
