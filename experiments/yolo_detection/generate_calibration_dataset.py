import os
import random
import shutil

# ========================================
# 文件功能说明
# 1. 递归扫描指定目录中的图像文件。
# 2. 随机抽取指定数量图像，生成 RKNN 量化所需的校准数据清单。
# 3. 输出 cal_dataset.txt，每行一个图像绝对路径。
# ========================================

# ========================================
# 参数修改区
# ========================================
# 源图像目录
SOURCE_DIRECTORY = './datasets/official_video/images'
# 校准数据集输出文件
CALIBRATION_FILE = './cal_dataset.txt'
# 采样图像数量
NUM_IMAGES = 100
# 可识别图像扩展名
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
# 随机种子（None 表示每次随机不同）
RANDOM_SEED = None

# 终端展示的示例路径（仅用于打印说明）
PREVIEW_EXAMPLES = [
    'E:\\yolo_v8\\datasets\\official_video\\images\\001001.jpg',
    'E:\\yolo_v8\\datasets\\official_video\\images\\001002.jpg',
    'E:\\yolo_v8\\datasets\\official_video\\images\\001003.jpg',
]


def generate_calibration_dataset(
    source_dir,
    output_file,
    num_images=NUM_IMAGES,
    extensions=IMAGE_EXTENSIONS,
    random_seed=RANDOM_SEED,
):
    """
    从源目录中随机选择图像，生成校准数据集文件
    
    :param source_dir: 源图像目录
    :param output_file: 输出的校准数据集文件路径
    :param num_images: 要选择的图像数量
    :param extensions: 图像文件扩展名
    :param random_seed: 随机种子，None 表示每次随机不同
    """

    if random_seed is not None:
        random.seed(random_seed)
    
    # 获取所有图像文件
    image_files = []
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if file.lower().endswith(extensions):
                image_files.append(os.path.join(root, file))
    
    if len(image_files) < num_images:
        print(f"警告: 找到的图像数量({len(image_files)})少于请求的数量({num_images})，将使用全部图像")
        num_images = len(image_files)
    
    # 随机选择图像
    selected_images = random.sample(image_files, num_images)
    
    # 写入校准数据集文件
    with open(output_file, 'w') as f:
        for image_path in selected_images:
            f.write(image_path + '\n')
    
    print(f"校准数据集已生成: {output_file}")
    print(f"包含 {len(selected_images)} 张图像")


if __name__ == '__main__':
    # 使用“修改区”中的配置生成校准数据集
    generate_calibration_dataset(
        source_dir=SOURCE_DIRECTORY,
        output_file=CALIBRATION_FILE,
        num_images=NUM_IMAGES,
        extensions=IMAGE_EXTENSIONS,
        random_seed=RANDOM_SEED,
    )

    print(f"\n校准数据集已保存到: {CALIBRATION_FILE}")
    print("内容格式示例:")
    for example_path in PREVIEW_EXAMPLES:
        print(example_path)
    print("...")