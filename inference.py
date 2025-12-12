#!/usr/bin/env python3
"""
RF-DETR 推理脚本
从验证集中抽取图像进行测试并可视化结果
"""

import argparse
import os
import random
from pathlib import Path
import cv2
import supervision as sv
from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge, RFDETRBase


# 模型映射
MODEL_CLASSES = {
    'nano': RFDETRNano,
    'small': RFDETRSmall,
    'medium': RFDETRMedium,
    'large': RFDETRLarge,
    'base': RFDETRBase,
}


def load_class_names(data_yaml_path):
    """从 data.yaml 读取类别名称"""
    import yaml
    with open(data_yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    return data.get('names', [])


def get_random_image(valid_dir):
    """从验证集中随机选择一张图像"""
    valid_path = Path(valid_dir)

    # 支持的图像格式
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']

    # 获取所有图像文件
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(valid_path.glob(f'*{ext}')))
        image_files.extend(list(valid_path.glob(f'*{ext.upper()}')))

    if not image_files:
        raise FileNotFoundError(f"在 {valid_dir} 中没有找到图像文件")

    # 随机选择一张
    selected_image = random.choice(image_files)
    return str(selected_image)


def visualize_detections(image_path, detections, class_names, output_path, confidence_threshold=0.0):
    """
    可视化检测结果

    Args:
        image_path: 输入图像路径
        detections: supervision.Detections 对象
        class_names: 类别名称列表
        output_path: 输出图像路径
        confidence_threshold: 置信度阈值，低于此值的不显示
    """
    # 读取图像
    image = cv2.imread(image_path)

    # 过滤低置信度的检测结果
    if confidence_threshold > 0:
        mask = detections.confidence >= confidence_threshold
        detections = detections[mask]

    # 创建标注器
    bounding_box_annotator = sv.BoxAnnotator(
        thickness=2
    )

    label_annotator = sv.LabelAnnotator(
        text_scale=0.5,
        text_padding=5
    )

    # 准备标签（类别名 + 置信度）
    labels = []
    for class_id, confidence in zip(detections.class_id, detections.confidence):
        class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
        labels.append(f"{class_name} {confidence:.2f}")

    # 绘制边界框和标签
    annotated_image = bounding_box_annotator.annotate(
        scene=image.copy(),
        detections=detections
    )
    annotated_image = label_annotator.annotate(
        scene=annotated_image,
        detections=detections,
        labels=labels
    )

    # 保存结果
    cv2.imwrite(output_path, annotated_image)

    return annotated_image, len(detections)


def main():
    parser = argparse.ArgumentParser(description='RF-DETR 推理和可视化')

    # 模型参数
    parser.add_argument('--model', type=str, default='nano',
                       choices=['nano', 'small', 'medium', 'large', 'base'],
                       help='模型大小')
    parser.add_argument('--weights', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/output_rfdetr_nano/checkpoint_best_ema.pth',
                       help='模型权重路径')

    # 输入输出
    parser.add_argument('--image', type=str, default=None,
                       help='输入图像路径（如果不指定，从验证集随机选择）')
    parser.add_argument('--valid-dir', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/dataset_coco/valid',
                       help='验证集目录')
    parser.add_argument('--output-dir', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/inference_results',
                       help='输出目录')
    parser.add_argument('--data-yaml', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/dataset_split_new/data.yaml',
                       help='data.yaml 路径（用于读取类别名）')

    # 推理参数
    parser.add_argument('--threshold', type=float, default=0.3,
                       help='检测置信度阈值')
    parser.add_argument('--num-samples', type=int, default=1,
                       help='随机抽取的图像数量')
    parser.add_argument('--device', type=str, default='cuda',
                       help='设备 (cuda 或 cpu)')

    args = parser.parse_args()

    print("=" * 70)
    print("RF-DETR 推理和可视化工具")
    print("=" * 70)

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载类别名称
    print(f"\n加载类别名称: {args.data_yaml}")
    class_names = load_class_names(args.data_yaml)
    print(f"类别数量: {len(class_names)}")
    print(f"类别: {', '.join(class_names)}")

    # 加载模型
    print(f"\n加载模型: {args.model}")
    print(f"权重路径: {args.weights}")

    model_class = MODEL_CLASSES[args.model]
    model = model_class(pretrain_weights=args.weights)

    print(f"✓ 模型加载成功")

    # 准备图像列表
    if args.image:
        # 使用指定的图像
        image_paths = [args.image]
        print(f"\n使用指定图像: {args.image}")
    else:
        # 从验证集随机选择
        print(f"\n从验证集随机选择 {args.num_samples} 张图像...")
        print(f"验证集目录: {args.valid_dir}")

        image_paths = []
        for i in range(args.num_samples):
            try:
                img_path = get_random_image(args.valid_dir)
                image_paths.append(img_path)
                print(f"  [{i+1}] {Path(img_path).name}")
            except FileNotFoundError as e:
                print(f"错误: {e}")
                return

    # 对每张图像进行推理
    print(f"\n开始推理...")
    print(f"置信度阈值: {args.threshold}")
    print("=" * 70)

    for idx, image_path in enumerate(image_paths, 1):
        print(f"\n[{idx}/{len(image_paths)}] 处理: {Path(image_path).name}")

        # 推理
        print(f"  - 推理中...")
        results = model.predict(image_path, threshold=args.threshold)

        # 统计信息
        num_detections = len(results)
        print(f"  - 检测到 {num_detections} 个目标")

        if num_detections > 0:
            # 统计每个类别的数量
            class_counts = {}
            for class_id, conf in zip(results.class_id, results.confidence):
                class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
                if class_name not in class_counts:
                    class_counts[class_name] = 0
                class_counts[class_name] += 1

            print(f"  - 类别统计:")
            for class_name, count in class_counts.items():
                print(f"    • {class_name}: {count}")

            # 置信度统计
            confidences = results.confidence
            print(f"  - 置信度范围: {confidences.min():.3f} - {confidences.max():.3f}")
            print(f"  - 平均置信度: {confidences.mean():.3f}")

        # 可视化
        print(f"  - 可视化结果...")
        output_filename = f"{Path(image_path).stem}_result.jpg"
        output_path = output_dir / output_filename

        annotated_image, num_visible = visualize_detections(
            image_path=image_path,
            detections=results,
            class_names=class_names,
            output_path=str(output_path),
            confidence_threshold=0.0  # 已经在 model.predict 中过滤了
        )

        print(f"  ✓ 保存到: {output_path}")

        # 显示图像信息
        h, w = annotated_image.shape[:2]
        print(f"  - 图像尺寸: {w}x{h}")

    print("\n" + "=" * 70)
    print("推理完成！")
    print("=" * 70)
    print(f"\n结果保存在: {output_dir}")
    print(f"共处理 {len(image_paths)} 张图像")

    # 显示输出文件
    print("\n输出文件:")
    for f in sorted(output_dir.glob('*_result.jpg')):
        print(f"  - {f.name}")
"""
  # 完整参数示例
  python inference.py \
      --model nano \
      --weights output_rfdetr_nano/checkpoint_best_ema.pth \
      --threshold 0.5 \
      --num-samples 5 \
      --output-dir my_results
"""

if __name__ == '__main__':
    main()
