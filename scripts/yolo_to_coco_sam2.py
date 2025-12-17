#!/usr/bin/env python3
"""
将YOLO格式标注转换为COCO JSON格式（用于SAM2追踪）

YOLO格式: class_id center_x center_y width height (归一化坐标 0-1)
COCO格式: [x, y, width, height] (像素坐标)
"""

import json
import argparse
from pathlib import Path
import cv2

# 类别映射
CATEGORIES = {
    0: 'bedrock',
    1: 'flag',
    2: 'sand',
    3: 'rock',
    4: 'gravel',
    5: 'sky'
}


def yolo_to_coco_bbox(yolo_bbox, img_width, img_height):
    """
    将YOLO格式的bbox转换为COCO格式

    Args:
        yolo_bbox: [class_id, center_x, center_y, width, height] (归一化坐标)
        img_width: 图像宽度
        img_height: 图像高度

    Returns:
        [x, y, width, height] (像素坐标)
    """
    class_id, center_x, center_y, width, height = yolo_bbox

    # 转换为像素坐标
    center_x_px = center_x * img_width
    center_y_px = center_y * img_height
    width_px = width * img_width
    height_px = height * img_height

    # 计算左上角坐标
    x = center_x_px - width_px / 2
    y = center_y_px - height_px / 2

    return [x, y, width_px, height_px]


def load_yolo_annotation(yolo_txt_path):
    """
    加载YOLO格式的标注文件

    Returns:
        list of [class_id, center_x, center_y, width, height]
    """
    annotations = []

    with open(yolo_txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) != 5:
                continue

            class_id = int(parts[0])
            center_x = float(parts[1])
            center_y = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])

            annotations.append([class_id, center_x, center_y, width, height])

    return annotations


def convert_single_frame(yolo_txt_path, image_path, output_json_path,
                        filter_classes=None, min_area=0, img_size=None):
    """
    将单帧的YOLO标注转换为COCO JSON格式

    Args:
        yolo_txt_path: YOLO标注文件路径
        image_path: 对应的图像文件路径（可选，如果指定了img_size）
        output_json_path: 输出JSON路径
        filter_classes: 要保留的类别ID列表（None表示保留所有）
        min_area: 最小bbox面积阈值（像素，过滤太小的物体）
        img_size: 图像尺寸 [width, height]（如果不提供，则从image_path读取）
    """
    # 获取图像尺寸
    if img_size is not None:
        # 使用指定的尺寸
        img_width, img_height = img_size
        image_filename = Path(image_path).name if image_path else "00000.jpeg"
        print(f"使用指定的图像尺寸: {img_width} x {img_height}")
    else:
        # 从图像文件读取尺寸
        if image_path is None:
            print(f"错误: 必须提供 image_path 或 img_size")
            return False

        img = cv2.imread(str(image_path))
        if img is None:
            print(f"错误: 无法读取图像 {image_path}")
            return False

        img_height, img_width = img.shape[:2]
        image_filename = Path(image_path).name
        print(f"从图像读取尺寸: {img_width} x {img_height}")

    # 加载YOLO标注
    yolo_annotations = load_yolo_annotation(yolo_txt_path)
    print(f"原始标注数量: {len(yolo_annotations)}")

    # 构建COCO格式数据
    coco_data = {
        "info": {
            "description": "SAM2 tracking annotations converted from YOLO format",
            "version": "1.0",
            "year": 2024
        },
        "images": [
            {
                "id": 1,
                "file_name": image_filename,
                "width": img_width,
                "height": img_height
            }
        ],
        "annotations": [],
        "categories": []
    }

    # 添加类别信息
    category_ids_used = set()

    # 转换每个标注
    annotation_id = 1
    filtered_count = 0

    for yolo_bbox in yolo_annotations:
        class_id = int(yolo_bbox[0])

        # 类别过滤
        if filter_classes is not None and class_id not in filter_classes:
            filtered_count += 1
            continue

        # 转换bbox
        coco_bbox = yolo_to_coco_bbox(yolo_bbox, img_width, img_height)
        x, y, w, h = coco_bbox

        # 面积过滤
        area = w * h
        if area < min_area:
            filtered_count += 1
            continue

        # 添加annotation
        coco_data["annotations"].append({
            "id": annotation_id,
            "image_id": 1,
            "category_id": class_id,
            "bbox": [float(x), float(y), float(w), float(h)],
            "area": float(area),
            "iscrowd": 0
        })

        category_ids_used.add(class_id)
        annotation_id += 1

    # 添加使用到的类别
    for cat_id in sorted(category_ids_used):
        coco_data["categories"].append({
            "id": cat_id,
            "name": CATEGORIES.get(cat_id, f"class_{cat_id}"),
            "supercategory": "object"
        })

    # 保存JSON
    with open(output_json_path, 'w') as f:
        json.dump(coco_data, f, indent=2)

    print(f"✓ 转换完成")
    print(f"  - 保留标注数量: {len(coco_data['annotations'])}")
    print(f"  - 过滤标注数量: {filtered_count}")
    print(f"  - 类别数量: {len(coco_data['categories'])}")
    print(f"  - 输出文件: {output_json_path}")

    # 打印类别统计
    class_counts = {}
    for ann in coco_data["annotations"]:
        cat_id = ann["category_id"]
        class_counts[cat_id] = class_counts.get(cat_id, 0) + 1

    print(f"\n类别统计:")
    for cat_id, count in sorted(class_counts.items()):
        cat_name = CATEGORIES.get(cat_id, f"class_{cat_id}")
        print(f"  - {cat_name} (ID {cat_id}): {count} 个")

    return True


def batch_convert(yolo_dir, image_dir, output_dir, pattern="*.txt",
                 filter_classes=None, min_area=0):
    """
    批量转换YOLO标注文件

    Args:
        yolo_dir: YOLO标注文件目录
        image_dir: 图像文件目录
        output_dir: 输出JSON目录
        pattern: YOLO文件匹配模式
        filter_classes: 要保留的类别ID列表
        min_area: 最小bbox面积阈值
    """
    yolo_dir = Path(yolo_dir)
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 查找所有YOLO标注文件
    yolo_files = sorted(yolo_dir.glob(pattern))
    print(f"找到 {len(yolo_files)} 个YOLO标注文件")

    success_count = 0

    for yolo_file in yolo_files:
        # 查找对应的图像文件
        base_name = yolo_file.stem

        # 尝试常见图像扩展名
        image_file = None
        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
            candidate = image_dir / f"{base_name}{ext}"
            if candidate.exists():
                image_file = candidate
                break

        if image_file is None:
            print(f"⚠️ 警告: 找不到对应的图像文件: {base_name}")
            continue

        # 输出JSON路径
        output_json = output_dir / f"{base_name}.json"

        print(f"\n处理: {yolo_file.name}")

        # 转换
        if convert_single_frame(yolo_file, image_file, output_json,
                               filter_classes, min_area):
            success_count += 1

    print(f"\n" + "=" * 70)
    print(f"批量转换完成")
    print(f"  - 成功: {success_count}/{len(yolo_files)}")
    print(f"=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='将YOLO格式标注转换为COCO JSON格式（用于SAM2追踪）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:

1. 转换单个文件（使用图像文件）:
   python yolo_to_coco_sam2.py \\
     --yolo-txt frame_00001.txt \\
     --image frame_00001.jpg \\
     --output annotations.json

2. 转换单个文件（指定尺寸，无需图像文件）:
   python yolo_to_coco_sam2.py \\
     --yolo-txt frame_00001.txt \\
     --output annotations.json \\
     --width 1920 \\
     --height 1080

3. 过滤特定类别（只保留bedrock和rock）:
   python yolo_to_coco_sam2.py \\
     --yolo-txt frame_00001.txt \\
     --output annotations.json \\
     --width 1920 --height 1080 \\
     --filter-classes 0 3

4. 设置最小面积阈值（过滤小物体）:
   python yolo_to_coco_sam2.py \\
     --yolo-txt frame_00001.txt \\
     --output annotations.json \\
     --width 1920 --height 1080 \\
     --min-area 1000

5. 批量转换:
   python yolo_to_coco_sam2.py \\
     --batch \\
     --yolo-dir ./labels \\
     --image-dir ./images \\
     --output-dir ./coco_annotations

类别ID映射:
  0: bedrock
  1: flag
  2: sand
  3: rock
  4: gravel
  5: sky
        """
    )

    # 单文件转换参数
    parser.add_argument('--yolo-txt', type=str,
                       help='YOLO标注文件路径')
    parser.add_argument('--image', type=str,
                       help='对应的图像文件路径（或使用--width和--height指定尺寸）')
    parser.add_argument('--output', type=str,
                       help='输出JSON文件路径')

    # 图像尺寸参数（无需图像文件时使用）
    parser.add_argument('--width', type=int,
                       help='图像宽度（像素）。如果指定，可以不提供--image')
    parser.add_argument('--height', type=int,
                       help='图像高度（像素）。如果指定，可以不提供--image')

    # 批量转换参数
    parser.add_argument('--batch', action='store_true',
                       help='批量转换模式')
    parser.add_argument('--yolo-dir', type=str,
                       help='YOLO标注文件目录（批量模式）')
    parser.add_argument('--image-dir', type=str,
                       help='图像文件目录（批量模式）')
    parser.add_argument('--output-dir', type=str,
                       help='输出JSON目录（批量模式）')
    parser.add_argument('--pattern', type=str, default='*.txt',
                       help='YOLO文件匹配模式（批量模式，默认: *.txt）')

    # 过滤参数
    parser.add_argument('--filter-classes', type=int, nargs='+',
                       help='要保留的类别ID列表（例如: 0 3 表示只保留bedrock和rock）')
    parser.add_argument('--min-area', type=float, default=0,
                       help='最小bbox面积阈值（像素，默认: 0，不过滤）')

    args = parser.parse_args()

    print("=" * 70)
    print("YOLO to COCO JSON 转换工具（用于SAM2追踪）")
    print("=" * 70)
    print("\n类别映射:")
    for cat_id, cat_name in CATEGORIES.items():
        print(f"  {cat_id}: {cat_name}")
    print("=" * 70 + "\n")

    if args.batch:
        # 批量转换模式
        if not args.yolo_dir or not args.image_dir or not args.output_dir:
            print("错误: 批量模式需要指定 --yolo-dir, --image-dir, --output-dir")
            return

        batch_convert(
            args.yolo_dir,
            args.image_dir,
            args.output_dir,
            args.pattern,
            args.filter_classes,
            args.min_area
        )
    else:
        # 单文件转换模式
        if not args.yolo_txt or not args.output:
            print("错误: 单文件模式需要指定 --yolo-txt 和 --output")
            return

        # 检查图像尺寸来源
        img_size = None
        if args.width and args.height:
            # 使用命令行指定的尺寸
            img_size = [args.width, args.height]
            print(f"使用指定尺寸: {args.width}x{args.height}")
        elif not args.image:
            print("错误: 必须提供 --image 或者同时指定 --width 和 --height")
            return

        if args.filter_classes:
            print(f"过滤条件: 只保留类别 {args.filter_classes}")
        if args.min_area > 0:
            print(f"过滤条件: bbox面积 >= {args.min_area} 像素")
        print()

        convert_single_frame(
            args.yolo_txt,
            args.image,
            args.output,
            args.filter_classes,
            args.min_area,
            img_size
        )


if __name__ == '__main__':
    main()
