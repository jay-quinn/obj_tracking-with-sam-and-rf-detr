#!/usr/bin/env python3
"""
使用 Supervision 库将 YOLO 格式转换为 Roboflow COCO 格式
"""

import supervision as sv
from pathlib import Path
import os

# 配置路径
YOLO_ROOT = "/home/nosudo/qianyj/rfdetr_ningde/dataset_split_new"
COCO_ROOT = "/home/nosudo/qianyj/rfdetr_ningde/dataset_coco"
DATA_YAML = os.path.join(YOLO_ROOT, "data.yaml")

print("=" * 70)
print("YOLO to Roboflow COCO 转换工具 (使用 Supervision)")
print("=" * 70)
print(f"输入目录: {YOLO_ROOT}")
print(f"输出目录: {COCO_ROOT}")
print("=" * 70)

# 为 train 和 val 分别转换
for split in ['train', 'val']:
    print(f"\n处理 {split} 集...")

    # 1. 加载 YOLO 格式数据集
    images_dir = os.path.join(YOLO_ROOT, "images", split)
    labels_dir = os.path.join(YOLO_ROOT, "labels", split)

    if not os.path.exists(images_dir):
        print(f"警告: {images_dir} 不存在，跳过")
        continue

    dataset = sv.DetectionDataset.from_yolo(
        images_directory_path=images_dir,
        annotations_directory_path=labels_dir,
        data_yaml_path=DATA_YAML
    )

    print(f"  - 加载了 {len(dataset)} 张图片")

    # 2. 创建输出目录
    output_split_dir = os.path.join(COCO_ROOT, split)
    os.makedirs(output_split_dir, exist_ok=True)

    # 3. 导出为 COCO 格式（Roboflow风格）
    # Roboflow格式：每个split目录下有 _annotations.coco.json
    dataset.as_coco(
        images_directory_path=output_split_dir,
        annotations_path=os.path.join(output_split_dir, "_annotations.coco.json")
    )

    print(f"✓ {split}集转换完成")
    print(f"  - 输出目录: {output_split_dir}")
    print(f"  - 标注文件: {split}/_annotations.coco.json")

# 4. 创建 rfdetr 需要的符号链接
coco_path = Path(COCO_ROOT)
valid_link = coco_path / 'valid'
test_link = coco_path / 'test'
val_dir = coco_path / 'val'

# 创建 valid -> val 符号链接
if not valid_link.exists() and val_dir.exists():
    valid_link.symlink_to('val')
    print(f"\n✓ 创建符号链接: valid -> val")

# 创建 test -> val 符号链接
if not test_link.exists() and val_dir.exists():
    test_link.symlink_to('val')
    print(f"✓ 创建符号链接: test -> val")

print("\n" + "=" * 70)
print("转换完成！")
print("=" * 70)
print("\n生成的目录结构:")
print("dataset_coco/")
print("├── train/")
print("│   ├── _annotations.coco.json")
print("│   └── [图片文件]")
print("├── val/")
print("│   ├── _annotations.coco.json")
print("│   └── [图片文件]")
print("├── valid -> val  (符号链接)")
print("└── test -> val   (符号链接)")
print("=" * 70)
