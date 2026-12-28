/**
 * @file glb_parser.hpp
 * @brief GLB（二进制 glTF 2.0）纹理提取 header-only 解析器
 *
 * GLB 文件结构（glTF 2.0 二进制容器）：
 *   12 字节文件头: magic(0x46546C67 "glTF") + version(2) + length(整个文件字节数)
 *   Chunk 列表（每 chunk: length(4B，含 4 字节对齐 padding) + type(4B) + data）:
 *     - JSON chunk: type=0x4E4F534A ("JSON")，含 images/textures/bufferViews 描述
 *     - BIN chunk:  type=0x004E4942 ("BIN\0")，二进制数据（贴图像素等）
 *
 * 纹理数据来源（images[i]）三种：
 *   1. bufferView → bufferViews[].byteOffset/byteLength → BIN chunk 切片（最常见）
 *   2. uri 为 data:image/...;base64,... → base64 解码
 *   3. uri 为普通路径 → 相对 GLB 文件所在目录读取外部文件
 * 按 mimeType（image/png / image/jpeg）用 OpenCV imdecode 解码为 BGR 图。
 *
 * 失败处理：任何解析错误抛出 std::runtime_error（fast fail），由调用方统一报错退出。
 */

#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "nlohmann/json.hpp"

namespace glb_ocr {

/** @brief GLB 中一张纹理：图像 + 在 images[] 中的下标（用于日志定位） */
struct GlbTexture {
    cv::Mat image;
    int index = 0;
};

namespace {

/** @brief 从文件读取全部字节，失败抛异常 */
std::vector<unsigned char> readFileBytes(const std::string& path)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("无法打开文件: " + path);
    }
    ifs.seekg(0, std::ios::end);
    const std::streampos size = ifs.tellg();
    if (size <= 0) {
        throw std::runtime_error("文件为空: " + path);
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<unsigned char> data(static_cast<size_t>(size));
    ifs.read(reinterpret_cast<char*>(data.data()), size);
    return data;
}

/** @brief 小端读取 4 字节无符号整数（GLB 为小端格式） */
uint32_t readU32(const unsigned char* p)
{
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

/** @brief base64 解码（标准表 + URL 安全变体 -_ 兼容），失败抛异常 */
std::vector<unsigned char> base64Decode(const std::string& in)
{
    static const char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    // 反向映射表（首次调用时构建，-1=非法字符）
    static int rev[256];
    static bool inited = false;
    if (!inited) {
        std::memset(rev, -1, sizeof(rev));
        for (int i = 0; i < 64; ++i) {
            rev[static_cast<unsigned char>(kTable[i])] = i;
        }
        rev[static_cast<unsigned char>('-')] = 62;  // URL 安全变体
        rev[static_cast<unsigned char>('_')] = 63;
        inited = true;
    }

    std::vector<unsigned char> out;
    out.reserve(in.size() * 3 / 4);
    int val = 0, bits = 0;
    for (unsigned char c : in) {
        if (c == '=' || c == '\n' || c == '\r') continue;  // 忽略 padding 与换行
        if (rev[c] < 0) {
            throw std::runtime_error("base64 解码失败: 非法字符");
        }
        val = (val << 6) | rev[c];
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<unsigned char>((val >> bits) & 0xFF));
        }
    }
    return out;
}

}  // namespace

/**
 * @brief 从 GLB 文件提取全部纹理贴图
 *
 * @param glbPath GLB 文件路径
 * @return 纹理列表（每张纹理一张 BGR 图），GLB 无贴图时返回空列表
 * @throw std::runtime_error 文件缺失 / 头部非法 / JSON 结构异常 / 解码失败
 */
std::vector<GlbTexture> extractTextures(const std::string& glbPath)
{
    const std::vector<unsigned char> file = readFileBytes(glbPath);

    // ---- 1. 校验 12 字节文件头 ----
    if (file.size() < 12) {
        throw std::runtime_error("GLB 文件过小: " + glbPath);
    }
    if (readU32(file.data()) != 0x46546C67u) {  // "glTF"
        throw std::runtime_error("不是合法的 GLB 文件（magic 错误）: " + glbPath);
    }
    if (readU32(file.data() + 4) != 2u) {
        throw std::runtime_error("不支持的 GLB 版本（需为 2）: " + glbPath);
    }

    // ---- 2. 遍历 chunk，提取 JSON 与 BIN 数据 ----
    // chunk length 已含 4 字节对齐 padding，pos 直接 += len 跳到下一 chunk
    std::string jsonData;
    std::vector<unsigned char> binData;
    size_t pos = 12;
    while (pos + 8 <= file.size()) {
        const uint32_t len = readU32(file.data() + pos);
        const uint32_t type = readU32(file.data() + pos + 4);
        pos += 8;
        if (pos + len > file.size()) {
            throw std::runtime_error("GLB chunk 长度越界: " + glbPath);
        }
        if (type == 0x4E4F534Au) {  // "JSON"
            jsonData.assign(reinterpret_cast<const char*>(file.data() + pos), len);
        } else if (type == 0x004E4942u) {  // "BIN\0"
            binData.assign(file.begin() + static_cast<long>(pos),
                           file.begin() + static_cast<long>(pos + len));
        }
        pos += len;
    }
    if (jsonData.empty()) {
        throw std::runtime_error("GLB 缺少 JSON chunk: " + glbPath);
    }

    // ---- 3. 解析 JSON，遍历 images 提取纹理 ----
    const nlohmann::json root = nlohmann::json::parse(jsonData);
    if (!root.contains("images") || !root["images"].is_array()) {
        return {};  // 无贴图，合法场景
    }

    std::vector<GlbTexture> textures;
    const auto& images = root["images"];
    for (size_t i = 0; i < images.size(); ++i) {
        const auto& img = images[i];

        // ---- 3.1 定位像素数据（bufferView / data URI / 外部文件） ----
        std::vector<unsigned char> bytes;
        if (img.contains("bufferView")) {
            const int bvIdx = img["bufferView"].get<int>();
            if (!root.contains("bufferViews") || !root["bufferViews"].is_array()
                || bvIdx < 0
                || static_cast<size_t>(bvIdx) >= root["bufferViews"].size()) {
                throw std::runtime_error("images[" + std::to_string(i)
                                         + "] bufferView 越界");
            }
            const auto& bv = root["bufferViews"][bvIdx];
            if (bv.value("buffer", 0) != 0) {
                throw std::runtime_error("images[" + std::to_string(i)
                                         + "] 只支持单一 BIN chunk (buffer=0)");
            }
            const size_t offset = bv.value("byteOffset", 0);
            const size_t len = bv["byteLength"].get<size_t>();
            if (offset >= binData.size() || offset + len > binData.size()) {
                throw std::runtime_error("images[" + std::to_string(i)
                                         + "] BIN 数据越界");
            }
            bytes.assign(binData.begin() + static_cast<long>(offset),
                         binData.begin() + static_cast<long>(offset + len));
        } else if (img.contains("uri")) {
            const std::string uri = img["uri"].get<std::string>();
            if (uri.rfind("data:", 0) == 0) {
                // 形如 data:image/png;base64,xxxx
                const size_t comma = uri.find(',');
                if (comma == std::string::npos) {
                    throw std::runtime_error("images[" + std::to_string(i)
                                             + "] data URI 格式错误");
                }
                bytes = base64Decode(uri.substr(comma + 1));
            } else {
                // 外部文件：相对 GLB 文件所在目录
                const std::filesystem::path glbDir =
                    std::filesystem::path(glbPath).parent_path();
                bytes = readFileBytes((glbDir / uri).string());  // 失败抛异常
            }
        } else {
            throw std::runtime_error("images[" + std::to_string(i)
                                     + "] 缺少 bufferView/uri");
        }
        if (bytes.empty()) continue;

        // ---- 3.2 按 mimeType 解码为 BGR 图像 ----
        const std::string mime = img.value("mimeType", std::string(""));
        cv::Mat decoded = cv::imdecode(
            cv::Mat(1, static_cast<int>(bytes.size()), CV_8UC1, bytes.data()),
            cv::IMREAD_COLOR);
        if (decoded.empty()) {
            throw std::runtime_error("images[" + std::to_string(i)
                                     + "] 图像解码失败 (mimeType=" + mime + ")");
        }
        textures.push_back({decoded, static_cast<int>(i)});
    }
    return textures;
}

}  // namespace glb_ocr
