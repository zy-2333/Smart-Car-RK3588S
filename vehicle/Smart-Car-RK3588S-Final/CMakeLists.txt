cmake_minimum_required(VERSION 3.10)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE INTERNAL "")
project(smart-car)

# ---------- 编译加速 ----------
# ccache：缓存编译产物，增量构建 10-20x 加速
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    message(STATUS "ccache found, enabled as compiler launcher")
else()
    message(STATUS "ccache not found, install: sudo apt install ccache")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 调试符号
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0")
endif()

set(CMAKE_BUILD_TYPE Release)
# O3 + 平台本机指令集（RK3588S 上自动启用 ARMv8.2-A + NEON + FP16）
# -march=native 在 A76 上解析为 armv8.2-a+crypto+fp16+...+simd，满足 FloatToHalfBatch 所需的 vcvt_f16_f32 指令
# 若工具链未能自动启用 fp16，可注释下一行并显式指定：-march=armv8.2-a+fp16
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native")
# 链接时优化：跨翻译单元内联 + 死代码消除
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
# GCC LTO 默认串行执行 LTRANS，添加 -flto=auto 让 lto-wrapper 自动并行
# 解决 "using serial compilation of N LTRANS jobs" 警告
if(CMAKE_COMPILER_IS_GNUCXX)
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -flto=auto")
    # Gold 链接器：比 GNU ld 快 1.5-3x，配合 LTO 效果更显著
    find_program(GOLD_LINKER ld.gold)
    if(GOLD_LINKER)
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fuse-ld=gold")
        message(STATUS "gold linker found and enabled")
    else()
        message(STATUS "gold linker (ld.gold) not found, using default ld")
    endif()
endif()

# 禁用 Clang-Tidy 检查
set(CMAKE_CLANG_TIDY "")

# ---------- 源文件 配置 ----------
file(GLOB_RECURSE DIR_SRCS CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/src/*.cpp"
)
list(FILTER DIR_SRCS EXCLUDE REGEX ".*/src/legacy/.*\\.cpp$")

set(APP_TARGET smart-car)
add_executable(${APP_TARGET} ${DIR_SRCS})

# ---------- 库 配置 ----------
# 强制 CSerialPort 构建为动态库（.so），便于部署时复制到可执行文件目录
set(BUILD_SHARED_LIBS ON CACHE BOOL "Build shared libraries" FORCE)
add_subdirectory(third_party/CSerialPort)
target_include_directories(${APP_TARGET} PRIVATE
    ${CMAKE_SOURCE_DIR}/third_party/CSerialPort/include
    ${CMAKE_SOURCE_DIR}/third_party/rknn_api/include
    ${CMAKE_SOURCE_DIR}/third_party/nlohmann
    ${CMAKE_SOURCE_DIR}/third_party/openai
    ${CMAKE_SOURCE_DIR}/third_party
    ${CMAKE_SOURCE_DIR}/src
    ${CURL_INCLUDE_DIRS}
)

# OpenCV（通过 apt 安装或源码编译）
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(OpenCV QUIET opencv4 opencv)
endif()
find_package(OpenCV REQUIRED)
target_include_directories(${APP_TARGET} PRIVATE ${OpenCV_INCLUDE_DIRS})

# libcurl（openai.hpp HTTP 请求依赖）
find_package(CURL REQUIRED)

# librknnrt（RKNN 推理运行时），定位实际路径用于 post-build 复制部署
find_library(RKNN_API_LIB rknnrt PATHS ${CMAKE_SOURCE_DIR}/third_party/rknn_api/lib/aarch64 NO_DEFAULT_PATH)
if(NOT RKNN_API_LIB)
    message(WARNING "librknnrt.so 未找到，post-build 将跳过复制")
endif()

# ---------- 链接 配置 ----------
target_link_libraries(${APP_TARGET} PRIVATE
    libcserialport
    ${OpenCV_LIBS}
    ${CURL_LIBRARIES}
    ${RKNN_API_LIB}
    pthread       # 线程库
    rt            # 实时库
    dl            # 动态链接库
)

# 可执行文件属性
set_target_properties(${APP_TARGET} PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "$ORIGIN/"
)

# ---------- 编译选项 配置 ----------

# GCC 编译选项
if(CMAKE_COMPILER_IS_GNUCXX)
    # -ffast-math: 放宽 IEEE 浮点运算规则，允许结合/重排，巡线/控制中精度可接受
    # -funroll-loops: 展开小循环（巡线算法中大量固定次数循环），增大代码体积换 IPC 提升
    target_compile_options(${APP_TARGET} PRIVATE
        -Wall
        -Wno-unused-variable
        -Wno-unused-parameter
        -fPIC
        -funroll-loops
    )
endif()

# ---------- 部署：将动态库复制到可执行文件目录 ----------
# 运行时 RPATH 为 $ORIGIN/，加载器将在可执行文件同目录查找 .so

# 1) 复制 libcserialport.so（由 CSerialPort 子项目构建）
add_custom_command(TARGET ${APP_TARGET} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:libcserialport>"
        "$<TARGET_FILE_DIR:${APP_TARGET}>"
    COMMENT "Deploy libcserialport.so"
    VERBATIM
)

# 2) 复制 librknnrt.so（RKNN 推理运行时，仅在 find_library 找到时）
if(RKNN_API_LIB)
    add_custom_command(TARGET ${APP_TARGET} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${RKNN_API_LIB}"
            "$<TARGET_FILE_DIR:${APP_TARGET}>"
        COMMENT "Deploy librknnrt.so"
        VERBATIM
    )
endif()

# 输出编译信息
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "OpenCV Include: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV Libs: ${OpenCV_LIBS}")
message(STATUS "Target OS: ${CMAKE_SYSTEM_NAME}")
