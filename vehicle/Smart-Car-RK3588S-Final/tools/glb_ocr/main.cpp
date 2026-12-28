/**
 * @file main.cpp
 * @brief GLB 纹理 OCR + LLM 生成 → 追加 prompt.md 独立工具
 *
 * 主程序外的独立小程序，不依赖主程序运行（运行于 Linux RK3588S）。
 *
 * 处理流程（对每个目标 GLB 依次处理，全部完成后退出）：
 *   1. 读取可执行文件同目录的 setting.json：
 *      GLB 文件夹 / 目标 GLB 文件名列表 / extra_prompt.md 路径 /
 *      大模型 API 配置 / 本地 OCR 模型路径 / 目标 prompt.md 路径
 *   2. 解析 GLB → 提取全部纹理贴图
 *   3. 每张纹理单独 OCR 识别 → 文字非空则调用大模型 API
 *      （system=extra_prompt.md 全文，user=OCR 文字）
 *   4. API 返回与 prompt.md 示例同结构的三行文本 →
 *      追加到 prompt.md 尾部（先补换行再追加，格式与已有示例一致）
 *   5. 处理下一个 GLB，直到全部处理完退出
 *
 * 启动参数：--debug / -d 启用调试模式（打印全部日志），
 *   缺省为静默运行（不打印任何输出，仅以退出码表示成败）。
 *
 * API 调用：每次请求只携带 system + 当前纹理 OCR 文字，
 *   不带历史消息，天然每次开新对话窗口（chat/completions 无会话状态）。
 *
 * 失败处理（fast fail，无兜底）：配置文件缺失/GLB 不存在或解析失败/
 * OCR 初始化失败/API 重试仍失败 → 立即报错退出（非 0 返回码），
 * 不静默跳过，保证所有目标 GLB 都被处理。
 */

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "glb_parser.hpp"
#include "nlohmann/json.hpp"
#include "openai/openai.hpp"
#include "rknn_ocr.hpp"

namespace {

// ============================================================
// 调试模式开关（--debug / -d 启动参数控制）
// 缺省静默运行：不打印任何输出，仅以退出码表示成败
// ============================================================
bool g_debug = false;

// ============================================================
// 日志宏（仅调试模式打印，风格与主程序 [INFO]/[WARN] 一致）
// ============================================================
#define GLOG(msg) do { if (g_debug) std::cout << "[GLB_OCR] " << msg << std::endl; } while (0)
#define GERR(msg) do { if (g_debug) std::cerr << "[GLB_OCR][ERROR] " << msg << std::endl; } while (0)

// ============================================================
// 配置（setting.json，与可执行文件同目录）
// ============================================================
struct AppConfig {
    // ---- 输入输出 ----
    std::string glbFolder;              // GLB 文件夹（相对可执行文件目录）
    std::vector<std::string> glbFiles;  // 目标 GLB 文件名列表（按顺序处理）
    std::string extraPromptPath;        // 配套提示词文件路径（相对可执行文件目录）
    std::string promptMdPath;           // 目标 prompt.md 路径（相对可执行文件目录）

    // ---- 大模型 API ----
    std::string baseUrl = "https://qianfan.baidubce.com/v2/";
    std::string apiKey;
    std::string model = "ernie-4.5-turbo-32k";
    int maxTokens = 256;                   // max_tokens，控制回复长度
    double temperature = 0.1;              // 采样温度
    bool thinking = true;                  // 是否启用思考模式（reasoning_content）
    std::string reasoning_effort = "high";  // 思考强度（low/medium/high）
    int maxRetryRounds = 3;                // API 失败最大重试轮数，超过报错退出

    // ---- 本地 OCR ----
    ocr::OcrEngine::Config ocrConfig;
};

// ============================================================
// 工具函数
// ============================================================

/**
 * @brief 日志静默器（RAII）：静默模式下重定向 cout/cerr 到 /dev/null
 *
 * 复用模块（rknn_ocr.cpp 等）内部日志为硬编码 cout/cerr，无法按开关关闭，
 * 通过替换流缓冲整体静默。析构时恢复原缓冲，保证任何退出路径（含异常）安全。
 * 仅在 Linux 运行（/dev/null），Windows 仅静态检查。
 */
class LogSilencer {
 public:
    explicit LogSilencer(bool silent) : silent_(silent)
    {
        if (silent_) {
            null_.open("/dev/null");
            oldCout_ = std::cout.rdbuf(null_.rdbuf());
            oldCerr_ = std::cerr.rdbuf(null_.rdbuf());
        }
    }
    ~LogSilencer()
    {
        if (silent_) {
            std::cout.rdbuf(oldCout_);
            std::cerr.rdbuf(oldCerr_);
        }
    }

 private:
    bool silent_;
    std::ofstream null_;
    std::streambuf* oldCout_ = nullptr;
    std::streambuf* oldCerr_ = nullptr;
};

/** @brief 获取可执行文件所在目录（setting.json 与之同目录） */
std::string getExecutableDir()
{
#ifdef _WIN32
    char buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n == 0) return ".";
    return std::filesystem::path(buf).parent_path().string();
#else
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return ".";
    buf[n] = '\0';
    return std::filesystem::path(buf).parent_path().string();
#endif
}

/** @brief 读取整个文件内容，失败返回 false */
bool readFileToString(const std::string& path, std::string& out)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    std::stringstream ss;
    ss << ifs.rdbuf();
    out = ss.str();
    return true;
}

/**
 * @brief 追加文本到文件尾部（先换行再追加）
 *
 * 检查文件末尾是否有换行符，无则先补 "\n"，保证新内容
 * 与已有内容、以及后续多次追加之间都各自成段。
 *
 * @param path 目标文件路径
 * @param text 要追加的文本（原样写入，不加工）
 * @return true 成功
 */
bool appendTextToFile(const std::string& path, const std::string& text)
{
    // ---- 检查末尾是否有换行符 ----
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    ifs.seekg(0, std::ios::end);
    const std::streampos endPos = ifs.tellg();
    bool needsNewline = false;
    if (endPos > 0) {
        ifs.seekg(-1, std::ios::end);
        char lastCh = '\0';
        ifs.read(&lastCh, 1);
        needsNewline = (lastCh != '\n');
    }
    ifs.close();

    // ---- 追加（文件不存在时 ofstream app 会自动创建，但此处要求文件已存在） ----
    std::ofstream ofs(path, std::ios::app | std::ios::binary);
    if (!ofs.is_open()) return false;
    if (needsNewline) ofs << "\n\n";
    ofs << text;
    return true;
}

// ============================================================
// 配置加载
// ============================================================

/**
 * @brief 从 setting.json 解析配置
 *
 * 字段命名风格与主程序 config.json 一致（snake_case + _说明 注释）。
 */
AppConfig loadAppConfig(const nlohmann::json& root)
{
    AppConfig cfg;
    cfg.glbFolder = root.value("glb_folder", "");
    cfg.extraPromptPath = root.value("extra_prompt_path", "");
    cfg.promptMdPath = root.value("prompt_md_path", "");

    if (root.contains("glb_files") && root["glb_files"].is_array()) {
        for (const auto& f : root["glb_files"]) {
            cfg.glbFiles.push_back(f.get<std::string>());
        }
    }

    if (root.contains("api") && root["api"].is_object()) {
        const auto& api = root["api"];
        cfg.baseUrl = api.value("base_url", cfg.baseUrl);
        cfg.apiKey = api.value("api_key", cfg.apiKey);
        cfg.model = api.value("model", cfg.model);
        cfg.maxTokens = api.value("max_tokens", cfg.maxTokens);
        cfg.temperature = api.value("temperature", cfg.temperature);
        cfg.thinking = api.value("thinking", cfg.thinking);
        cfg.reasoning_effort = api.value("reasoning_effort", cfg.reasoning_effort);
        cfg.maxRetryRounds = api.value("max_retry_rounds", cfg.maxRetryRounds);
    }

    if (root.contains("ocr") && root["ocr"].is_object()) {
        const auto& ocr = root["ocr"];
        auto& o = cfg.ocrConfig;
        o.detModelPath = ocr.value("det_model_path", o.detModelPath);
        o.recModelPath = ocr.value("rec_model_path", o.recModelPath);
        o.dictPath     = ocr.value("dict_path", o.dictPath);
        o.detThresh    = ocr.value("det_thresh", o.detThresh);
        o.detMinArea   = ocr.value("det_min_area", o.detMinArea);
        o.detBoxExpand = ocr.value("det_box_expand", o.detBoxExpand);
        o.detCore      = ocr.value("det_core", o.detCore);
        o.recCore      = ocr.value("rec_core", o.recCore);
        o.preprocessEnable   = ocr.value("preprocess_enable", o.preprocessEnable);
        o.preprocessSMax     = ocr.value("preprocess_s_max", o.preprocessSMax);
        o.preprocessBlurSize = ocr.value("preprocess_blur_size", o.preprocessBlurSize);
    }
    return cfg;
}

// ============================================================
// 大模型 API 调用
// ============================================================

/**
 * @brief 调用大模型 API（system=extra_prompt.md 全文，user=OCR 文字）
 *
 * 要求返回与 prompt.md 示例相同结构的三行文本
 * （说话人：… / 真实意图：… / 输出：{X}），由 extra_prompt.md 约束。
 * 失败按 max_retry_rounds 重试，仍失败抛出异常（fast fail）。
 *
 * @param client     持久化 OpenAI 客户端（程序生命周期内复用）
 * @param cfg        API 配置
 * @param extraPrompt extra_prompt.md 全文（system 提示词）
 * @param ocrText    OCR 识别出的文字（user 内容）
 * @return API 返回的文本（非空）
 */
std::string callLlm(openai::_detail::OpenAI& client, const AppConfig& cfg,
                    const std::string& extraPrompt, const std::string& ocrText)
{
    for (int round = 0; round < cfg.maxRetryRounds; ++round) {
        try {
            openai::_detail::Json messages = openai::_detail::Json::array({
                {{"role", "system"}, {"content", extraPrompt}},
                {{"role", "user"},   {"content", ocrText}}
            });
            openai::_detail::Json request = {
                {"model", cfg.model},
                {"messages", messages},
                {"temperature", cfg.temperature},
                {"max_tokens", cfg.maxTokens},
                {"thinking.type", cfg.thinking},
                {"reasoning_effort", cfg.reasoning_effort}
            };

            openai::_detail::Json response = client.chat.create(request);

            // ---- 解析响应：content / reasoning_content（思考内容）/ finish_reason ----
            std::string reply, reasoningContent, finishReason;
            if (response.contains("choices") && !response["choices"].empty()
                && response["choices"][0].contains("message")) {
                const auto& msg = response["choices"][0]["message"];
                if (msg.contains("content") && msg["content"].is_string()) {
                    reply = msg["content"].get<std::string>();
                }
                if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string()) {
                    reasoningContent = msg["reasoning_content"].get<std::string>();
                }
                if (response["choices"][0].contains("finish_reason")
                    && response["choices"][0]["finish_reason"].is_string()) {
                    finishReason = response["choices"][0]["finish_reason"].get<std::string>();
                }
            }
            if (!reply.empty()) return reply;

            // ---- content 为空：诊断原因后重试（思考中 / 思考被截断 / 其他异常） ----
            GERR("LLM 返回 content 为空: finish_reason="
                 << (finishReason.empty() ? "?" : finishReason)
                 << " reasoning_content_len=" << reasoningContent.size());
            if (finishReason == "length") {
                // max_tokens 不足，思考被截断 → 提示调大配置
                GERR("响应被 max_tokens 截断（finish_reason=length），"
                     << "可调大 api.max_tokens（当前 " << cfg.maxTokens << "）");
            } else if (!reasoningContent.empty()) {
                // 模型思考中/只输出思考未输出答案
                GERR("模型处于思考状态，未输出最终答案，按重试处理");
            }
        } catch (const std::exception& e) {
            GERR("LLM 调用失败: " << e.what());
        }
        if (round + 1 < cfg.maxRetryRounds) {
            GLOG("重试第 " << (round + 2) << "/" << cfg.maxRetryRounds << " 轮...");
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    }
    throw std::runtime_error("LLM 调用失败，重试 " + std::to_string(cfg.maxRetryRounds)
                             + " 轮仍失败");
}

}  // namespace

// ============================================================
// 程序入口
// ============================================================
int main(int argc, char** argv)
{
    try {
        // ---- 0. 解析启动参数：--debug / -d 启用调试模式，缺省静默 ----
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--debug" || arg == "-d") {
                g_debug = true;
            }
        }
        // 静默模式：重定向 cout/cerr 到 /dev/null（屏蔽复用模块内部日志），
        // 仅保留退出码语义；调试模式正常打印
        LogSilencer silencer(!g_debug);
        if (g_debug) {
            GLOG("调试模式已启用");
        }

        // ---- 1. 解析可执行文件同目录 + 读取 setting.json ----
        const std::string exeDir = getExecutableDir();
        const std::string settingPath = exeDir + "/setting.json";
        GLOG("配置目录: " << exeDir);
        std::string settingContent;
        if (!readFileToString(settingPath, settingContent)) {
            GERR("无法读取配置文件: " << settingPath);
            return 1;
        }
        const nlohmann::json root = nlohmann::json::parse(settingContent);
        const AppConfig cfg = loadAppConfig(root);

        // ---- 2. 配置完整性校验（fast fail） ----
        if (cfg.glbFolder.empty() || cfg.glbFiles.empty()) {
            GERR("配置错误: glb_folder / glb_files 不能为空");
            return 1;
        }
        if (cfg.extraPromptPath.empty() || cfg.promptMdPath.empty()) {
            GERR("配置错误: extra_prompt_path / prompt_md_path 不能为空");
            return 1;
        }
        if (cfg.apiKey.empty()) {
            GERR("配置错误: api.api_key 不能为空");
            return 1;
        }
        GLOG("目标 GLB 数量: " << cfg.glbFiles.size());

        // ---- 3. 读取配套提示词（API system 内容） ----
        const std::string extraPromptPath = exeDir + "/" + cfg.extraPromptPath;
        std::string extraPrompt;
        if (!readFileToString(extraPromptPath, extraPrompt) || extraPrompt.empty()) {
            GERR("无法读取 extra_prompt.md: " << extraPromptPath);
            return 1;
        }

        // ---- 4. 初始化 OCR 引擎（一次初始化，全部 GLB 复用） ----
        ocr::OcrEngine ocrEngine;
        if (!ocrEngine.init(cfg.ocrConfig)) {
            GERR("OCR 引擎初始化失败");
            return 1;
        }
        GLOG("OCR 引擎初始化完成");

        // ---- 5. 创建持久化 OpenAI 客户端（程序生命周期内复用） ----
        // Session 析构时调用 curl_global_cleanup()，必须只调用一次
        openai::_detail::OpenAI client(cfg.apiKey, "", true, cfg.baseUrl);

        // ---- 6. 逐个处理目标 GLB ----
        int appendedCount = 0;   // 成功追加到 prompt.md 的次数
        int skippedCount = 0;    // OCR 无文字跳过的纹理数
        for (const auto& glbName : cfg.glbFiles) {
            const std::string glbPath = exeDir + "/" + cfg.glbFolder + "/" + glbName;
            GLOG("===== 处理 GLB: " << glbPath << " =====");

            // ---- 6.1 解析 GLB 提取全部纹理（失败抛异常 → fast fail） ----
            std::vector<glb_ocr::GlbTexture> textures =
                glb_ocr::extractTextures(glbPath);
            if (textures.empty()) {
                GLOG("该 GLB 无可用纹理，跳过");
                continue;
            }
            GLOG("提取纹理 " << textures.size() << " 张");

            // ---- 6.2 每张纹理单独 OCR → API → 追加 prompt.md ----
            for (size_t ti = 0; ti < textures.size(); ++ti) {
                const auto& tex = textures[ti];
                GLOG("--- 纹理 #" << ti << " (images[" << tex.index << "], "
                      << tex.image.cols << "x" << tex.image.rows << ") ---");

                // ---- OCR 识别（引擎按从上到下顺序返回文字框） ----
                std::vector<ocr::OcrTextBox> ocrResults =
                    ocrEngine.recognize(tex.image);
                std::string ocrText;
                for (size_t j = 0; j < ocrResults.size(); ++j) {
                    if (j > 0) ocrText += " ";
                    ocrText += ocrResults[j].text;
                }
                if (ocrText.empty()) {
                    GLOG("纹理 #" << ti << " OCR 未识别到文字，跳过");
                    ++skippedCount;
                    continue;
                }
                GLOG("纹理 #" << ti << " OCR 文字: " << ocrText);

                // ---- 调用大模型 API（失败抛异常 → fast fail） ----
                const std::string reply =
                    callLlm(client, cfg, extraPrompt, ocrText);
                GLOG("纹理 #" << ti << " LLM 返回: " << reply);

                // ---- 追加到 prompt.md 尾部（先补换行，格式与已有示例一致） ----
                const std::string promptMdPath = exeDir + "/" + cfg.promptMdPath;
                if (!appendTextToFile(promptMdPath, reply)) {
                    GERR("无法追加到 prompt.md: " << promptMdPath);
                    return 1;
                }
                ++appendedCount;
                GLOG("纹理 #" << ti << " 已追加到 prompt.md");
            }
        }

        // ---- 7. 汇总退出 ----
        GLOG("全部处理完成: GLB=" << cfg.glbFiles.size()
             << " 追加=" << appendedCount
             << " 跳过(OCR无文字)=" << skippedCount);
        return 0;

    } catch (const std::exception& e) {
        // 统一错误出口：任何环节失败立即报错退出（fast fail，非兜底恢复）
        GERR("程序异常退出: " << e.what());
        return 1;
    }
}
