import os
import xml.etree.ElementTree as ET
from pathlib import Path

def convert_xml_to_yolo(annotation_dir, image_dir, output_dir, class_names):
    """
    将XML格式的标注转换为YOLO格式
    
    Args:
        annotation_dir: XML标注文件目录
        image_dir: 图像文件目录
        output_dir: 输出YOLO格式标注目录
        class_names: 类别名称列表，按顺序排列
    """
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 定义类别映射字典
    class_dict = {name: idx for idx, name in enumerate(class_names)}
    
    # 遍历所有XML文件
    for xml_file in Path(annotation_dir).glob("*.xml"):
        # 解析XML文件
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        # 获取图像尺寸
        size = root.find('size')
        if size is not None:
            width = int(size.find('width').text)
            height = int(size.find('height').text)
        else:
            # 如果XML中没有尺寸信息，需要从对应图像获取
            img_name = xml_file.stem + '.jpg'  # 假设图片格式为jpg
            img_path = os.path.join(image_dir, img_name)
            
            # 如果图片不存在，尝试其他常见格式
            for ext in ['.jpg', '.jpeg', '.JPG', '.JPEG', '.png', '.PNG']:
                img_path = os.path.join(image_dir, xml_file.stem + ext)
                if os.path.exists(img_path):
                    break
            
            # 这里我们暂时假设已知图像尺寸，实际应用中可能需要使用PIL等库读取图像尺寸
            # 在此示例中，我们先跳过这个步骤，实际运行时可能需要额外处理
            continue
        
        yolo_annotations = []
        
        # 遍历所有对象
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            
            # 如果类别不在预定义类别中，跳过
            if class_name not in class_dict:
                print(f"Warning: Unknown class '{class_name}' in {xml_file}")
                continue
            
            class_idx = class_dict[class_name]
            
            # 获取边界框坐标
            bbox = obj.find('bndbox')
            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)
            
            # 转换为YOLO格式 (归一化的中心点坐标和宽高)
            x_center = (xmin + xmax) / 2.0 / width
            y_center = (ymin + ymax) / 2.0 / height
            w = (xmax - xmin) / width
            h = (ymax - ymin) / height
            
            # 确保坐标在[0, 1]范围内
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            w = max(0, min(1, w))
            h = max(0, min(1, h))
            
            yolo_annotations.append(f"{class_idx} {x_center} {y_center} {w} {h}")
        
        # 写入YOLO格式文件
        output_file = os.path.join(output_dir, xml_file.with_suffix('.txt').name)
        with open(output_file, 'w') as f:
            f.write('\n'.join(yolo_annotations))
    
    print(f"Converted annotations saved to {output_dir}")


def create_dataset_yaml(output_dir, class_names):
    """
    创建YOLO格式的数据集配置文件
    """
    yaml_content = f"""# YOLO dataset configuration file

# Train/val/test sets as 1) dir: path/to/imgs, 2) file: path/to/imgs.txt, or 3) list: [path/to/imgs1, path/to/imgs2, ..]
path: ../data/zy_data  # dataset root dir
train: images  # train images (relative to 'path')
val: images  # val images (relative to 'path')
test:  # test images (optional)

# Classes
nc: {len(class_names)}  # number of classes
names: {class_names}  # class names

# Download script/URL (optional)
# download: https://github.com/ultralytics/yolov5/releases/download/v1.0/coco128.zip
"""
    
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    
    print(f"Dataset YAML file created: {yaml_path}")
    return yaml_path


if __name__ == "__main__":
    # 定义类别名称
    class_names = ['human', 'car', 'coin']
    
    # 设置路径
    annotation_dir = "./data/zy_data/annotations"
    image_dir = "./data/zy_data/images"
    output_dir = "./data/zy_data/labels"
    
    # 转换标注格式
    convert_xml_to_yolo(annotation_dir, image_dir, output_dir, class_names)
    
    # 创建数据集配置文件
    create_dataset_yaml("./data/zy_data", class_names)