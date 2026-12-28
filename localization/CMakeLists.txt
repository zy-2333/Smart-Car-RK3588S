# 1. 指定CMake的最低版本要求（根据你的CMake版本调整，比如3.10/3.15）
cmake_minimum_required(VERSION 3.12)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(BUILD_SHARED_LIBS OFF)  # 强制静态编译Apriltag，无需DLL

# 2. 设置项目名称（可自定义，比如opencv_test）
project(apriltag-localization)

# 3. 指定C++标准（项目要求的 C++20）
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)  # 强制使用指定的C++标准

# 设置OpenCV路径
set(OpenCV_DIR "E:/app/opencv/OpenCV-MinGW-Build-OpenCV-4.5.2-x64/x64/mingw/lib")

# 增加全局编译选项以处理 MinGW 的警告和宏问题
if(MINGW)
    add_compile_options(-w)
    add_definitions(-D_WIN32_WINNT=0x0601) # 兼容 Windows 7+
endif()

add_subdirectory(apriltag build_apriltag)

set(SOURCES
    src/app/main.cpp
    src/io/camera_selection.cpp
    src/io/config.cpp
    src/io/network_sender.cpp
    src/core/detector_runtime.cpp
    src/core/apriltag_detector.cpp
    src/core/coordinate_mapper.cpp
    src/core/visualization.cpp
)

add_executable(${PROJECT_NAME} ${SOURCES})

# 4. 查找已安装的OpenCV库（核心步骤）
#    CMake会自动查找系统中的OpenCVConfig.cmake文件，定位头文件和库文件
find_package(OpenCV REQUIRED)

# 指定头文件搜索路径 - 改进AprilTag头文件路径配置
target_include_directories(${PROJECT_NAME} PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/apriltag
    ${CMAKE_CURRENT_SOURCE_DIR}/apriltag/common
)

# 7. 将OpenCV的链接库关联到可执行程序（核心步骤，缺一不可）
target_link_libraries(${PROJECT_NAME} 
    PRIVATE 
    ${OpenCV_LIBS}
    apriltag
)

# Windows 下 MinGW 编译网络功能需要链接 ws2_32
if(MINGW)
    target_link_libraries(${PROJECT_NAME} PRIVATE ws2_32)
endif()

# MSVC 特有编译选项（仅Windows）
if(MSVC)
    # 禁用 C4996 警告（sprintf等函数的安全警告）
    target_compile_options(${PROJECT_NAME} PRIVATE /wd4996)
    # 设置 UTF-8 编码（避免中文乱码）
    target_compile_options(${PROJECT_NAME} PRIVATE /utf-8)
    # Debug 模式下禁用增量链接（加快编译速度）
    set_target_properties(${PROJECT_NAME} PROPERTIES LINK_FLAGS_DEBUG "/INCREMENTAL:NO")
    # 禁用 MSVC 安全检查（可选，避免部分第三方库兼容问题）
    target_compile_options(${PROJECT_NAME} PRIVATE /sdl-)
endif()

# 构建后复制配置文件到可执行文件目录（兼容 Debug/Release）
# add_custom_command(
#     TARGET ${PROJECT_NAME} POST_BUILD
#     COMMAND ${CMAKE_COMMAND} -E copy_if_different
#             ${CMAKE_CURRENT_SOURCE_DIR}/config.json
#             $<TARGET_FILE_DIR:${PROJECT_NAME}>/config.json
#     COMMENT "Copying config.json to output directory"
# )