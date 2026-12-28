import json
import os
import shutil
from PIL import Image


def extract_categories(annotations_path):
    """从标注文件中提取所有唯一的类别"""
    with open(annotations_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    categories = set()
    images_data = data['imgs']
    
    for img_id, img_data in images_data.items():
        for obj in img_data.get('objects', []):
            categories.add(obj['category'])
    
    # 创建类别到数字ID的映射
    categories_map = {cat: idx for idx, cat in enumerate(sorted(categories))}
    print(f"Found {len(categories_map)} categories")
    print(f"Categories mapping: {categories_map}")
    return categories_map


def convert_bbox_to_yolo(bbox, img_width, img_height):
    """将边界框从原始格式转换为YOLO格式（归一化中心点坐标和宽高）"""
    xmin = bbox['xmin']
    ymin = bbox['ymin']
    xmax = bbox['xmax']
    ymax = bbox['ymax']
    
    # 计算中心点坐标
    x_center = (xmin + xmax) / 2.0
    y_center = (ymin + ymax) / 2.0
    
    # 计算宽度和高度
    width = xmax - xmin
    height = ymax - ymin
    
    # 归一化
    x_center /= img_width
    y_center /= img_height
    width /= img_width
    height /= img_height
    
    return x_center, y_center, width, height


def process_image_annotations(img_id, img_data, base_path, categories_map):
    """处理单张图片的标注信息"""
    img_path = os.path.join(base_path, img_data['path'])
    
    # 获取图像尺寸
    with Image.open(img_path) as img:
        img_width, img_height = img.size
    
    labels = []
    for obj in img_data.get('objects', []):
        category = obj['category']
        if category not in categories_map:
            continue
        
        class_id = categories_map[category]
        bbox = obj['bbox']
        
        try:
            x_center, y_center, width, height = convert_bbox_to_yolo(
                bbox, img_width, img_height
            )
            
            # 确保坐标在有效范围内
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            width = max(0, min(1, width))
            height = max(0, min(1, height))
            
            labels.append(f"{class_id} {x_center} {y_center} {width} {height}")
        except Exception as e:
            print(f"Error processing bbox for image {img_id}: {e}")
    
    return labels


def copy_images_and_create_labels(annotations_path, dataset_base_path, categories_map):
    """复制图像到新目录并为每张图像创建YOLO格式的标签"""
    with open(annotations_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    images_data = data['imgs']
    print("Processing images and annotations...")
    
    for img_id, img_data in images_data.items():
        # 获取原始图像路径
        original_img_path = os.path.join(dataset_base_path, img_data['path'])
        
        if not os.path.exists(original_img_path):
            print(f"Warning: Image not found: {original_img_path}")
            continue
        
        # 确定图像应该属于哪个集合（train/val/test）
        subset = img_data['path'].split('/')[0]  # train, test, or other
        if subset == 'other':
            # 将'other'子集随机分配给train或val
            import random
            subset = 'train' if random.random() > 0.2 else 'val'
        
        # 创建目标图像路径
        img_filename = os.path.basename(img_data['path'])
        target_img_path = os.path.join(dataset_base_path, 'images', subset, img_filename)
        
        # 确保目标目录存在
        os.makedirs(os.path.dirname(target_img_path), exist_ok=True)
        
        # 复制图像
        shutil.copy2(original_img_path, target_img_path)
        
        # 获取图像尺寸
        with Image.open(original_img_path) as img:
            width, height = img.size
        
        # 创建标签文件
        label_filename = os.path.splitext(img_filename)[0] + '.txt'
        target_label_path = os.path.join(dataset_base_path, 'labels', subset, label_filename)
        
        # 确保标签目录存在
        os.makedirs(os.path.dirname(target_label_path), exist_ok=True)
        
        # 写入YOLO格式的标签
        with open(target_label_path, 'w', encoding='utf-8') as label_file:
            for obj in img_data.get('objects', []):
                category = obj['category']
                bbox = obj['bbox']
                
                if category not in categories_map:
                    print(f"Warning: Unknown category '{category}' in image {img_id}")
                    continue
                
                class_id = categories_map[category]
                
                # 转换边界框格式 (xmin, ymin, xmax, ymax) -> (x_center, y_center, width, height)
                x_center = (bbox['xmin'] + bbox['xmax']) / 2.0 / width
                y_center = (bbox['ymin'] + bbox['ymax']) / 2.0 / height
                box_width = (bbox['xmax'] - bbox['xmin']) / width
                box_height = (bbox['ymax'] - bbox['ymin']) / height
                
                # 防止坐标超出边界
                x_center = max(0.0, min(1.0, x_center))
                y_center = max(0.0, min(1.0, y_center))
                box_width = max(0.0, min(1.0, box_width))
                box_height = max(0.0, min(1.0, box_height))
                
                # 写入标签
                label_file.write(f"{class_id} {x_center} {y_center} {box_width} {box_height}\n")


def create_yaml_config(dataset_base_path, categories_map):
    """创建YOLO训练配置文件"""
    yaml_path = os.path.join(dataset_base_path, 'tt100k_2021.yaml')
    
    with open(yaml_path, 'w', encoding='utf-8') as yaml_file:
        yaml_file.write("path: .\n")
        yaml_file.write("train: images/train\n")
        yaml_file.write("val: images/val\n")
        yaml_file.write("test: images/test\n\n")
        
        yaml_file.write(f"nc: {len(categories_map)}\n")
        yaml_file.write(f"names: {list(categories_map.keys())}\n")


def main():
    dataset_base_path = r"f:\yolo_v8\datasets\tt100k_2021"
    annotations_path = os.path.join(dataset_base_path, 'annotations_all.json')
    
    if not os.path.exists(annotations_path):
        print(f"Annotations file does not exist: {annotations_path}")
        return
    
    print("Creating YOLO dataset structure...")
    # 确保输出目录存在
    for subset in ['train', 'val', 'test']:
        img_dir = os.path.join(dataset_base_path, 'images', subset)
        label_dir = os.path.join(dataset_base_path, 'labels', subset)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(label_dir, exist_ok=True)
    
    print("Extracting categories...")
    categories_map = extract_categories(annotations_path)
    
    copy_images_and_create_labels(annotations_path, dataset_base_path, categories_map)
    
    print("Creating YAML config...")
    create_yaml_config(dataset_base_path, categories_map)
    
    print("Conversion completed successfully!")


if __name__ == "__main__":
    main()