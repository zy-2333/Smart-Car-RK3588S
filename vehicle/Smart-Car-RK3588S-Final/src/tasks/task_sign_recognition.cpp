/**
 * @file task_sign_recognition.cpp
 * @brief 路牌识别任务
 *
 * 独立线程：阻塞等待 signImageQueue 中的路牌裁剪图像，
 * OCR 识别文字 → 调用大模型 API →
 * 解析 Y/N → 写入共享状态供 sign 元素的 update() 读取。
 *
 * 大模型调用特性：
 *   - 超时保护：curl 层设置请求总超时（request_timeout_ms）与连接超时
 *     （connect_timeout_ms），API 挂起时该 key 本轮按失败处理，不阻塞识别流程。
 *   - 多 key 并发：env.json 的 api_key.active 支持 int / int 数组，
 *     数组内每个下标对应的 key 均为活跃 key，并发发送同一请求，
 *     先返回且能提取出 Y/N 的结果被采纳（其余 key 结果丢弃）。
 * API 调用全部失败时自动循环重试（从队列取下一帧继续）。
 * OpenAI 客户端在识别线程内持久化复用，避免多次 curl_global_cleanup。
 */

#include "tasks.hpp"

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "nlohmann/json.hpp"

#include "app/app_config.hpp"
#include "app/app_context.hpp"
#include "openai/openai.hpp"
#include "perception/rknn_ocr.hpp"

namespace {

// ============================================================
// 路牌识别配置（仅识别线程使用，从 tasks.sign_recognition 加载）
// ============================================================
struct SignRecognitionConfig {
    std::string baseUrl = "https://api.openai.com/v1/";
    std::string model = "ernie-lite-pro-128k";
    std::string systemPrompt = "";
    std::string userPromptPrefix = "";
    std::string placeholderText = "";

    // ---- OCR 引擎配置（从 tasks.sign_recognition.ocr 加载） ----
    bool enableOcr = false;
    ocr::OcrEngine::Config ocrConfig;

    // ---- OCR 调试模式：跳过 LLM，持续 OCR 并保存结果 ----
    bool ocrDebugMode = false;

    // ---- OCR 采集帧数：收集多少帧 OCR 结果后合并发给 LLM ----
    // 1 = 每帧单独发送（旧行为），>1 = 采集多帧提高识别鲁棒性
    int ocrCollectFrames = 1;

    // ---- 大模型 API 参数 ----
    int maxTokens = 64;           // max_tokens，控制回复长度
    int maxRetryRounds = 3;       // 连续未找到 Y/N 的最大重试轮数，超时默认选左道(N)
    long requestTimeoutMs = 5000; // 单次大模型请求总超时（毫秒），0 = 不限制
    long connectTimeoutMs = 2000; // TCP 连接超时（毫秒），0 = 不限制
};

/**
 * @brief 从 env.json 读取全部活跃 api_key
 *
 * 使用与 config.json 相同的向上查找策略：从当前工作目录向上最多查找 3 层。
 * env.json 格式：
 *   新格式：{ "api_key": { "active": [0, 2], "list": ["key1", "key2", ...] } }
 *           active 为下标数组 → 数组内每个下标对应的 key 均为活跃 key（并发调用）
 *   兼容格式：{ "api_key": { "active": 0, "list": [...] } } — active 为 int（单个活跃 key）
 *   旧格式：{ "api_key": "..." }  — 字符串，兼容旧版
 *
 * @return 活跃 key 列表（空字符串项过滤），读取失败返回空向量
 */
std::vector<std::string> loadApiKeyFromEnv()
{
    std::vector<std::string> keys;
    try {
        std::string envPath = findConfigFile("env.json", 3);
        if (envPath.empty()) {
            std::cerr << "[WARN] sign_recognition: 未找到 env.json（向上查找 3 层）" << std::endl;
            return keys;
        }
        std::ifstream ifs(envPath);
        nlohmann::json env = nlohmann::json::parse(ifs);

        if (!env.contains("api_key")) {
            return keys;
        }

        const auto& ak = env["api_key"];

        // 旧格式兼容：api_key 为字符串，直接返回
        if (ak.is_string()) {
            const std::string key = ak.get<std::string>();
            if (!key.empty()) keys.push_back(key);
            return keys;
        }

        // 新格式：{ "active": 下标或下标数组, "list": ["...", "..."] }
        if (ak.is_object()) {
            // list 必须为非空字符串数组
            if (!ak.contains("list") || !ak["list"].is_array() || ak["list"].empty()) {
                std::cerr << "[WARN] sign_recognition: api_key.list 缺失、非数组或为空" << std::endl;
                return keys;
            }
            const auto& list = ak["list"];

            // active 解析为下标列表：int → 单元素；int 数组 → 多元素并发
            const auto& active = ak["active"];
            std::vector<int> activeIndices;
            if (active.is_number_integer()) {
                activeIndices.push_back(active.get<int>());
            } else if (active.is_array()) {
                for (const auto& idx : active) {
                    if (idx.is_number_integer()) activeIndices.push_back(idx.get<int>());
                }
            } else {
                std::cerr << "[WARN] sign_recognition: api_key.active 必须是 int 或 int 数组" << std::endl;
                return keys;
            }

            for (int idx : activeIndices) {
                if (idx < 0 || static_cast<size_t>(idx) >= list.size()) {
                    std::cerr << "[WARN] sign_recognition: api_key.active 下标 " << idx
                              << " 越界，跳过" << std::endl;
                    continue;
                }
                if (!list[idx].is_string()) {
                    std::cerr << "[WARN] sign_recognition: api_key.list[" << idx
                              << "] 非字符串，跳过" << std::endl;
                    continue;
                }
                const std::string key = list[idx].get<std::string>();
                if (key.empty()) {
                    std::cerr << "[WARN] sign_recognition: api_key.list[" << idx
                              << "] 为空字符串，跳过" << std::endl;
                    continue;
                }
                keys.push_back(key);
            }
            return keys;
        }

        return keys;
    } catch (const std::exception& e) {
        std::cerr << "[WARN] sign_recognition: 解析 env.json 失败: " << e.what() << std::endl;
        return keys;
    }
}

/**
 * @brief 从任务 json 加载识别配置
 */
SignRecognitionConfig loadRecognitionConfig(const nlohmann::json& task)
{
    SignRecognitionConfig cfg;
    cfg.baseUrl = task.value("base_url", cfg.baseUrl);
    // model 支持两种格式：
    //   新格式：{ "active": 0, "list": ["model1", "model2", ...] }
    //   旧格式："model_name"  — 字符串，兼容旧版
    {
        const auto& m = task.value("model", nlohmann::json(cfg.model));
        if (m.is_string()) {
            cfg.model = m.get<std::string>();
        } else if (m.is_object()) {
            int active = m.value("active", 0);
            const auto& list = m["list"];
            if (list.is_array() && active >= 0
                && static_cast<size_t>(active) < list.size()) {
                cfg.model = list[active].get<std::string>();
            }
        }
    }
    // 从配置读取 system_prompt 文件路径，并加载文件内容
    std::string systemPromptPath = task.value("system_prompt", std::string(""));
    if (!systemPromptPath.empty()) {
        std::ifstream ifs(systemPromptPath);
        if (ifs.is_open()) {
            std::stringstream ss;
            ss << ifs.rdbuf();
            cfg.systemPrompt = ss.str();
        } else {
            std::cerr << "[WARN] sign_recognition: 无法打开 system_prompt 文件: "
                      << systemPromptPath << std::endl;
            cfg.systemPrompt = "";
        }
    }
    cfg.userPromptPrefix = task.value("user_prompt_prefix", cfg.userPromptPrefix);
    cfg.placeholderText = task.value("placeholder_text", cfg.placeholderText);

    // ---- 加载 OCR 任务级参数（从 tasks.sign_recognition 直接读取） ----
    cfg.ocrDebugMode = task.value("debug_mode", false);
    cfg.ocrCollectFrames = task.value("ocr_collect_frames", 1);
    if (cfg.ocrCollectFrames < 1) cfg.ocrCollectFrames = 1;  // 下限保护

    // ---- 加载大模型 API 参数 ----
    cfg.maxTokens = task.value("max_tokens", 64);
    cfg.maxRetryRounds = task.value("max_retry_rounds", 3);
    if (cfg.maxRetryRounds < 1) cfg.maxRetryRounds = 1;  // 下限保护
    // 请求超时（毫秒），0 = 不限制（不设置 curl 超时，保持旧行为）
    cfg.requestTimeoutMs = task.value("request_timeout_ms", 5000);
    cfg.connectTimeoutMs = task.value("connect_timeout_ms", 2000);

    // ---- 加载 OCR 引擎配置（从 tasks.sign_recognition.ocr 子对象） ----
    if (task.contains("ocr") && task["ocr"].is_object()) {
        const auto& ocrJson = task["ocr"];
        cfg.enableOcr = ocrJson.value("enable", false);
        if (cfg.enableOcr) {
            cfg.ocrConfig.detModelPath = ocrJson.value("det_model_path", std::string("models/ocr/det.rknn"));
            cfg.ocrConfig.recModelPath = ocrJson.value("rec_model_path", std::string("models/ocr/rec.rknn"));
            cfg.ocrConfig.dictPath     = ocrJson.value("dict_path", std::string("models/ocr/ppocr_keys_v1.txt"));
            cfg.ocrConfig.detThresh    = ocrJson.value("det_thresh", 0.3f);
            cfg.ocrConfig.detMinArea   = ocrJson.value("det_min_area", 100);
            cfg.ocrConfig.detBoxExpand = ocrJson.value("det_box_expand", 0.05f);
            cfg.ocrConfig.detCore      = ocrJson.value("det_core", 0);
            cfg.ocrConfig.recCore      = ocrJson.value("rec_core", 1);
            cfg.ocrConfig.debugVisualize = ocrJson.value("debug_visualize", false);
            cfg.ocrConfig.debugOutputDir = ocrJson.value("debug_output_dir", std::string("output"));
            // ---- 加载预处理配置 ----
            cfg.ocrConfig.preprocessEnable   = ocrJson.value("preprocess_enable", false);
            cfg.ocrConfig.preprocessSMax     = ocrJson.value("preprocess_s_max", 60);
            cfg.ocrConfig.preprocessBlurSize = ocrJson.value("preprocess_blur_size", 3);
        }
    }

    return cfg;
}

/**
 * @brief 从 LLM 回复中提取 Y/N 方向（纯函数，无副作用）
 *
 * 解析规则（与旧逻辑一致）：
 *   - 只含 Y/y → "Y"（右道）
 *   - 只含 N/n → "N"（左道）
 *   - 同时含 Y 和 N → 取先出现字符之后的那个（旧行为"取最后一个"）：
 *     先出现 Y → 取 "N"；先出现 N → 取 "Y"
 *
 * @param reply LLM 回复文本
 * @return 提取结果（"Y" / "N"），无法提取出唯一方向时返回空字符串
 */
std::string extractDirection(const std::string& reply)
{
    bool hasY = false, hasN = false;
    for (char c : reply) {
        if (c == 'Y' || c == 'y') hasY = true;
        if (c == 'N' || c == 'n') hasN = true;
    }

    if (hasY && !hasN) return "Y";
    if (hasN && !hasY) return "N";
    if (hasY && hasN) {
        const size_t yPos = reply.find_first_of("Yy");
        const size_t nPos = reply.find_first_of("Nn");
        return (yPos < nPos) ? "N" : "Y";
    }
    return "";  // 未找到 Y/N
}

/**
 * @brief 路牌识别工作线程主函数
 *
 * 线程启动时创建持久化 OpenAI 客户端（每个活跃 key 一个），整个运行期间复用。
 * 阻塞等待路牌裁剪图像 → OCR 识别文字 → 调用大模型 API →
 * 解析 Y/N → 写入共享状态。失败时循环取下一帧重试。
 *
 * @param ctx     应用上下文（访问 signImageQueue、共享状态）
 * @param apiKeys 大模型活跃 API key 列表（从 env.json 读取，可能多个）
 * @param rcfg    识别配置（从 tasks.sign_recognition 加载）
 */
void signRecognitionWorker(AppContext* ctx,
                           const std::vector<std::string>& apiKeys,
                           const SignRecognitionConfig& rcfg)
{
    auto& dc = ctx->decisionContext;

    // ---- 创建持久化 OpenAI 客户端（线程生命周期内复用） ----
    // Session 析构时调用 curl_global_cleanup()，必须只调用一次。
    // 客户端在 worker 函数栈上，线程退出时自动析构，避免多次 curl_global_cleanup 的未定义行为。
    // 每个活跃 key 一个独立客户端，识别时并发发送同一请求，先返回者胜出。
    // 客户端不可拷贝/移动（Session 持有 curl handle），用 unique_ptr 持有。
    std::vector<std::unique_ptr<openai::_detail::OpenAI>> clients;
    for (const auto& key : apiKeys) {
        auto client = std::make_unique<openai::_detail::OpenAI>(key, "", true, rcfg.baseUrl);
        // 应用请求超时（毫秒）：0 = 不限制（不设置 curl 超时，保持旧行为）
        if (rcfg.requestTimeoutMs > 0 || rcfg.connectTimeoutMs > 0) {
            client->setTimeout(rcfg.requestTimeoutMs, rcfg.connectTimeoutMs);
        }
        clients.push_back(std::move(client));
    }

    // ---- 初始化 OCR 引擎（线程生命周期内复用） ----
    // OCR 引擎在识别线程内持有，避免多线程竞争。
    // 识别线程独占 OCR 引擎，按需调用 recognize() 即可。
    ocr::OcrEngine ocrEngine;
    if (rcfg.enableOcr) {
        if (ocrEngine.init(rcfg.ocrConfig)) {
            std::cout << "[INFO] sign_recognition: OCR 引擎初始化成功" << std::endl;
        } else {
            std::cerr << "[WARN] sign_recognition: OCR 引擎初始化失败，回退到 placeholder 占位文字"
                      << std::endl;
        }
    }

    std::cout << "[INFO] sign_recognition: 识别线程启动"
              << " (OCR=" << (ocrEngine.isInitialized() ? "ON" : "OFF") << ")"
              << " keys=" << clients.size()
              << " timeout=" << rcfg.requestTimeoutMs
              << "/" << rcfg.connectTimeoutMs << "ms"
              << (rcfg.ocrDebugMode ? " [DEBUG]" : "")
              << std::endl;

    // ---- 预先创建 debug 输出目录（支持多级路径，后续 debug_mode / debug_visualize 共用） ----
    if (!rcfg.ocrConfig.debugOutputDir.empty()) {
        std::filesystem::create_directories(rcfg.ocrConfig.debugOutputDir);
    }

    // ---- OCR 调试模式：创建文本日志文件（每次程序运行一个） ----
    std::ofstream ocrDebugLog;
    if (rcfg.ocrDebugMode) {
        std::time_t now = std::time(nullptr);
        char tsBuf[32];
        std::strftime(tsBuf, sizeof(tsBuf), "%m%d_%H%M%S", std::localtime(&now));
        std::string logPath = rcfg.ocrConfig.debugOutputDir + "/ocr_log_" + tsBuf + ".txt";
        ocrDebugLog.open(logPath, std::ios::app);
        if (ocrDebugLog.is_open()) {
            ocrDebugLog << "# OCR 调试日志 - 启动时间: " << tsBuf << std::endl;
            ocrDebugLog << "# 格式: 时间戳 | 识别文字" << std::endl;
            std::cout << "[INFO] sign_recognition: OCR调试 日志文件: " << logPath << std::endl;
        }
    }

    // ---- 连续未找到 Y/N 的重试计数器 ----
    int noYnRetryCount = 0;

    while (ctx->isRunning.load(std::memory_order_acquire)) {

        // ---- 上一轮结果尚未被 sign 元素消费，跳过并清空残留帧 ----
        if (dc.signRecognitionDone.load(std::memory_order_acquire)) {
            cv::Mat stale;
            dc.signImageQueue.try_dequeue(stale);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        // ================================================================
        // 收集 N 帧 OCR 识别结果，合并后一次性发给 LLM
        //
        // ocrCollectFrames=1 → 旧行为（每帧单独发 LLM）
        // OCR 未初始化 → 仅取 1 帧用 placeholder 占位
        // 首帧超时 1s，后续帧超时 200ms（路牌消失时快速退出）
        // ================================================================
        const int needFrames = ocrEngine.isInitialized() ? rcfg.ocrCollectFrames : 1;
        std::vector<std::string> ocrTexts;
        int collected = 0;

        while (collected < needFrames) {
            const int timeoutUs = (collected == 0) ? 1000000 : 200000;

            cv::Mat signRoi;
            if (!dc.signImageQueue.wait_dequeue_timed(signRoi, timeoutUs)) {
                break;
            }
            if (signRoi.empty()) {
                continue;
            }

            // ---- OCR 识别 ----
            std::string ocrText;
            if (ocrEngine.isInitialized()) {
                long long startTime = std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch()).count();
                std::vector<ocr::OcrTextBox> ocrResults = ocrEngine.recognize(signRoi);
                long long endTime = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch()).count();
                std::cout << "[INFO] sign_recognition: OCR 耗时 "<< (endTime - startTime) << " ms"
                          << " (第" << (collected + 1) << "帧)" << std::endl;
                for (size_t j = 0; j < ocrResults.size(); ++j) {
                    if (j > 0) ocrText += " ";
                    ocrText += ocrResults[j].text;
                }
                if (ocrText.empty()) {
                    continue;  // 未识别到文字，不计入有效帧
                }
                std::cout << "[INFO] sign_recognition: OCR 识别文字"
                          << " (第" << (collected + 1) << "帧): " << ocrText << std::endl;
            } else {
                ocrText = rcfg.placeholderText;
            }

            // ---- OCR 调试模式：逐帧保存 ----
            if (rcfg.ocrDebugMode) {
                std::string safeText = ocrText;
                for (char& c : safeText) {
                    if (c == '/' || c == '\\' || c == ':' || c == '*' ||
                        c == '?' || c == '"' || c == '<' || c == '>' || c == '|')
                        c = '_';
                }
                std::time_t now = std::time(nullptr);
                char tsBuf[32];
                std::strftime(tsBuf, sizeof(tsBuf), "%m%d_%H%M%S", std::localtime(&now));
                std::string debugPath = rcfg.ocrConfig.debugOutputDir + "/ocr_"
                                      + tsBuf + "_" + safeText + ".png";
                cv::imwrite(debugPath, signRoi);
                std::cout << "[INFO] sign_recognition: OCR调试 已保存: " << debugPath << std::endl;
                if (ocrDebugLog.is_open()) {
                    ocrDebugLog << tsBuf << " | " << ocrText << std::endl;
                }
            }

            ocrTexts.push_back(ocrText);
            ++collected;
        }

        // ---- 无有效结果：队列空或全部 OCR 为空，回到外层循环继续等 ----
        if (ocrTexts.empty()) {
            continue;
        }

        // ---- OCR 调试模式：已逐帧保存，跳过 LLM ----
        if (rcfg.ocrDebugMode) {
            continue;
        }

        // ---- 合并多帧 OCR 文本 ----
        std::string combinedText;
        if (ocrTexts.size() == 1) {
            combinedText = ocrTexts[0];
        } else {
            for (size_t i = 0; i < ocrTexts.size(); ++i) {
                combinedText += "第" + std::to_string(i + 1) + "次: " + ocrTexts[i];
                if (i + 1 < ocrTexts.size()) combinedText += "\n";
            }
        }
        std::cout << "[INFO] sign_recognition: 合并 " << ocrTexts.size()
                  << " 帧 OCR → LLM: " << combinedText << std::endl;

        // ---- 构造大模型请求 ----
        openai::_detail::Json messages = openai::_detail::Json::array({
            {{"role", "system"}, {"content", rcfg.systemPrompt}},
            {{"role", "user"},   {"content", rcfg.userPromptPrefix + combinedText}}
        });

        openai::_detail::Json request = {
            {"model", rcfg.model},
            {"messages", messages},
            {"temperature", 0.1},
            {"max_tokens", rcfg.maxTokens},
            {"reasoning_effort", "high"}
        };

        // ---- 调用大模型 API（多 key 并发，先返回且能提取 Y/N 者胜出） ----
        // 并发语义：
        //   1. 所有活跃 key 同时发送同一请求（各自独立客户端/curl handle，互不阻塞）
        //   2. 主线程轮询（20ms 间隔），先返回的回复先判定：
        //      能提取出 Y/N → 立即采纳并结束本轮；无法提取（或异常/超时）→ 该 key 本轮无效，继续等其余 key
        //   3. 等所有 key 结束后才进入下一轮（curl 超时保证任务必然在 request_timeout_ms 内结束，不悬挂）
        // 单 key 时退化为旧的串行调用行为（多超时保护）。
        // 每个 key 任务内自行捕获异常/超时，返回空字符串表示本轮无效。
        std::vector<std::future<std::string>> futures;
        futures.reserve(clients.size());
        for (size_t i = 0; i < clients.size(); ++i) {
            futures.push_back(std::async(std::launch::async,
                [client = clients[i].get(), i, request]() -> std::string {
                    try {
                        openai::_detail::Json response = client->chat.create(request);
                        return response["choices"][0]["message"]["content"].get<std::string>();
                    } catch (const std::exception& e) {
                        std::cerr << "[WARN] sign_recognition: key" << i
                                  << " API 调用失败: " << e.what() << std::endl;
                        return "";
                    }
                }));
        }

        // ---- 轮询等待最先返回的有效结果（先返回且能提取 Y/N 者胜出） ----
        std::vector<bool> finished(clients.size(), false);
        size_t finishedCount = 0;
        std::string adoptedResult;  // 已采纳的 Y/N（空 = 本轮尚无有效结果）
        while (finishedCount < clients.size() && adoptedResult.empty()) {
            for (size_t i = 0; i < futures.size(); ++i) {
                if (finished[i]) continue;
                if (futures[i].wait_for(std::chrono::milliseconds(0))
                    != std::future_status::ready) {
                    continue;
                }
                finished[i] = true;
                ++finishedCount;
                const std::string reply = futures[i].get();
                if (reply.empty()) {
                    std::cerr << "[WARN] sign_recognition: key" << i
                              << " 返回为空（失败/超时），本轮无效" << std::endl;
                    continue;
                }
                std::cout << "[INFO] sign_recognition: key" << i
                          << " LLM 返回: " << reply << std::endl;
                const std::string dir = extractDirection(reply);
                if (dir.empty()) {
                    std::cerr << "[WARN] sign_recognition: key" << i
                              << " 响应中未找到 Y/N，本轮无效" << std::endl;
                    continue;
                }
                // 先返回且能提取出 Y/N → 采纳，其余 key 结果丢弃
                adoptedResult = dir;
                std::cout << "[INFO] sign_recognition: key" << i
                          << " 先返回有效结果 → 采纳 " << dir << std::endl;
                break;
            }
            if (finishedCount < clients.size() && adoptedResult.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }

        // ---- 采纳结果（若有）：写入共享状态 ----
        if (!adoptedResult.empty()) {
            noYnRetryCount = 0;
            dc.signRecognitionResult = adoptedResult;
            dc.signRecognitionDone.store(true, std::memory_order_release);
            std::cout << "[INFO] sign_recognition: 识别完成 → "
                      << (adoptedResult == "Y" ? "右道(Y)" : "左道(N)")
                      << std::endl;
        } else {
            ++noYnRetryCount;
            std::cerr << "[WARN] sign_recognition: 本轮全部 key 均无效（"
                      << noYnRetryCount << "/" << rcfg.maxRetryRounds
                      << "）" << std::endl;
        }

        // ---- 收集剩余 future 结果（丢弃），确保所有并发任务结束再进入下一轮 ----
        // std::async 的 future 析构会阻塞等待任务完成，必须先收完所有结果；
        // curl 超时保证任务必然在 request_timeout_ms 内结束，不会无限阻塞。
        for (size_t i = 0; i < futures.size(); ++i) {
            if (!finished[i]) {
                futures[i].wait();
            }
        }
        if (noYnRetryCount >= rcfg.maxRetryRounds) {
            // 超过最大重试轮数，默认选左道(N)
            dc.signRecognitionResult = "N";
            dc.signRecognitionDone.store(true, std::memory_order_release);
            std::cout << "[INFO] sign_recognition: " << noYnRetryCount
                        << " 轮未找到 Y/N，默认 → 左道(N)" << std::endl;
        }
    }

    std::cout << "[INFO] sign_recognition: 识别线程退出" << std::endl;
}

}  // namespace

// ============================================================
// 任务初始化入口
// ============================================================
void initTask_sign_recognition(AppContext& ctx, const nlohmann::json& task)
{
    // enable=false 或缺省配置时跳过初始化
    if (!task.value("enable", false)) {
        std::cerr << "[WARN] Task disabled: sign_recognition" << std::endl;
        return;
    }

    // api_key 从 env.json 读取（可能多个活跃 key），识别参数从 tasks.sign_recognition 配置读取
    const std::vector<std::string> apiKeys = loadApiKeyFromEnv();
    if (apiKeys.empty()) {
        std::cerr << "[WARN] sign_recognition: api_key 为空，识别线程仍将启动但 API 调用可能失败"
                  << std::endl;
    } else {
        std::cout << "[INFO] sign_recognition: 活跃 api_key " << apiKeys.size() << " 个"
                  << (apiKeys.size() > 1 ? "（并发调用，先返回且有效者胜出）" : "")
                  << std::endl;
    }

    const SignRecognitionConfig rcfg = loadRecognitionConfig(task);

    ctx.threads.emplace_back(signRecognitionWorker, &ctx, apiKeys, rcfg);
}
