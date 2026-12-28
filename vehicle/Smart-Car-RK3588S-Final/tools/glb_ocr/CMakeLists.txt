cmake_minimum_required(VERSION 3.10)
project(glb_ocr)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------- 编译选项 ----------
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

# 项目根目录（本文件位于 tools/glb_ocr/）
set(PROJ_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

# ---------- 源码配置 ----------
# 工具主流程 + 复用主项目 OCR 引擎（独立模块，仅依赖 rknn_api/OpenCV/标准库，
# 不依赖主程序其他代码，编译进本工具不影响主程序）
add_executable(glb_ocr
    ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp
    ${PROJ_ROOT}/src/perception/rknn_ocr.cpp
)

target_include_directories(glb_ocr PRIVATE
    ${PROJ_ROOT}
    ${PROJ_ROOT}/src/perception
    ${PROJ_ROOT}/third_party
    ${PROJ_ROOT}/third_party/rknn_api/include
    ${CURL_INCLUDE_DIRS}
)

# ---------- 库配置 ----------
# OpenCV（与主程序一致，apt 安装或源码编译）
find_package(OpenCV REQUIRED)
target_include_directories(glb_ocr PRIVATE ${OpenCV_INCLUDE_DIRS})

# libcurl（openai.hpp HTTP 请求依赖）
find_package(CURL REQUIRED)

# librknnrt（RKNN 推理运行时）
find_library(RKNN_API_LIB rknnrt PATHS ${PROJ_ROOT}/third_party/rknn_api/lib/aarch64 NO_DEFAULT_PATH)
if(NOT RKNN_API_LIB)
    message(WARNING "librknnrt.so 未找到，post-build 将跳过复制")
endif()

target_link_libraries(glb_ocr PRIVATE
    ${OpenCV_LIBS}
    ${CURL_LIBRARIES}
    ${RKNN_API_LIB}
    pthread
    dl
)

# 可执行文件属性（运行时 RPATH=$ORIGIN/，与主程序一致）
set_target_properties(glb_ocr PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "$ORIGIN/"
)

# ---------- 部署：将 librknnrt.so 复制到可执行文件目录 ----------
if(RKNN_API_LIB)
    add_custom_command(TARGET glb_ocr POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${RKNN_API_LIB}"
            "$<TARGET_FILE_DIR:glb_ocr>"
        COMMENT "Deploy librknnrt.so"
        VERBATIM
    )
endif()

message(STATUS "glb_ocr: Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "glb_ocr: OpenCV Include: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "glb_ocr: OpenCV Libs: ${OpenCV_LIBS}")
