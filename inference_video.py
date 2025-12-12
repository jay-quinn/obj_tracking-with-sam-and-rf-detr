#!/usr/bin/env python3
"""
RF-DETR 视频推理脚本
处理视频文件并进行目标检测可视化
"""

import argparse
import os
from pathlib import Path
import numpy as np
import supervision as sv
from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge, RFDETRBase
from tqdm import tqdm
import logging

# 配置logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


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


def process_video(
    model,
    class_names,
    input_video_path,
    output_video_path,
    threshold=0.5,
    show_progress=True
):
    """
    处理视频文件并添加目标检测可视化

    Args:
        model: RF-DETR 模型实例
        class_names: 类别名称列表
        input_video_path: 输入视频路径
        output_video_path: 输出视频路径
        threshold: 检测置信度阈值
        show_progress: 是否显示进度条
    """
    logging.info("进入 process_video 函数")

    # 创建标注器
    logging.info("创建标注器...")
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_padding=5)
    logging.info("标注器创建成功")

    # 统计信息
    frame_count = 0
    total_detections = 0

    def callback(frame: np.ndarray) -> np.ndarray:
        """
        处理每一帧的回调函数

        Args:
            frame: 输入帧 (numpy array, shape: [H, W, C], BGR格式)

        Returns:
            annotated_frame: 标注后的帧
        """
        nonlocal frame_count, total_detections

        logging.debug(f"处理第 {frame_count + 1} 帧, shape: {frame.shape}")

        # RF-DETR 使用 RGB 格式，需要转换
        # 使用 copy() 避免负步长问题
        rgb_frame = frame[:, :, ::-1].copy()

        logging.debug("开始模型推理...")
        results = model.predict(rgb_frame, threshold=threshold)
        logging.debug(f"推理完成，检测到 {len(results)} 个目标")

        # 统计信息
        frame_count += 1
        num_detections = len(results)
        total_detections += num_detections

        # 准备标签（类别名 + 置信度）
        labels = []
        for class_id, confidence in zip(results.class_id, results.confidence):
            class_name = class_names[class_id] if class_id < len(class_names) else f"class_{class_id}"
            labels.append(f"{class_name} {confidence:.2f}")

        logging.debug("开始绘制标注...")
        # 绘制边界框和标签
        annotated_frame = box_annotator.annotate(
            scene=frame.copy(),
            detections=results
        )
        annotated_frame = label_annotator.annotate(
            scene=annotated_frame,
            detections=results,
            labels=labels
        )
        logging.debug("标注完成")

        return annotated_frame

    # 处理视频
    print(f"\n处理视频: {input_video_path}")
    print(f"输出路径: {output_video_path}")
    print(f"置信度阈值: {threshold}")
    print("-" * 70)

    # 使用 OpenCV 直接处理视频（替代 sv.process_video，因为其在某些环境下会卡住）
    logging.info("使用 OpenCV 处理视频...")
    logging.info(f"输入路径: {input_video_path}")
    logging.info(f"输出路径: {output_video_path}")

    try:
        import cv2

        # 打开输入视频
        logging.info("打开输入视频...")
        cap = cv2.VideoCapture(str(input_video_path))

        if not cap.isOpened():
            raise RuntimeError(f"无法打开输入视频: {input_video_path}")

        # 获取视频属性
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logging.info(f"视频属性: {width}x{height} @ {fps:.2f} FPS, 总帧数: {total_frames}")

        # 创建输出视频写入器
        logging.info("创建输出视频写入器...")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

        if not out.isOpened():
            raise RuntimeError(f"无法创建输出视频: {output_video_path}")

        logging.info("开始处理视频帧...")

        # 使用 tqdm 显示进度
        from tqdm import tqdm
        pbar = tqdm(total=total_frames, desc="处理视频", unit="帧")

        # 逐帧处理
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 调用callback处理帧
            processed_frame = callback(frame)

            # 写入输出视频
            out.write(processed_frame)

            pbar.update(1)

        pbar.close()

        # 释放资源
        logging.info("释放视频资源...")
        cap.release()
        out.release()
        logging.info("视频处理完成")

    except Exception as e:
        logging.error(f"处理视频时出错: {e}", exc_info=True)
        raise

    # 输出统计信息
    print("-" * 70)
    print(f"✓ 视频处理完成!")
    print(f"  - 总帧数: {frame_count}")
    print(f"  - 总检测数: {total_detections}")
    if frame_count > 0:
        print(f"  - 平均每帧检测数: {total_detections / frame_count:.2f}")


def main():
    parser = argparse.ArgumentParser(description='RF-DETR 视频推理和可视化')

    # 模型参数
    parser.add_argument('--model', type=str, default='nano',
                       choices=['nano', 'small', 'medium', 'large', 'base'],
                       help='模型大小')
    parser.add_argument('--weights', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/output_rfdetr_nano/checkpoint_best_ema.pth',
                       help='模型权重路径')

    # 输入输出
    parser.add_argument('--input', type=str, required=True,
                       help='输入视频路径')
    parser.add_argument('--output', type=str, default=None,
                       help='输出视频路径（默认在 inference_results/ 目录）')
    parser.add_argument('--output-dir', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/inference_results',
                       help='输出目录')
    parser.add_argument('--data-yaml', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/dataset_split_new/data.yaml',
                       help='data.yaml 路径（用于读取类别名）')

    # 推理参数
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='检测置信度阈值')
    parser.add_argument('--device', type=str, default='cuda',
                       help='设备 (cuda 或 cpu)')

    args = parser.parse_args()

    print("=" * 70)
    print("RF-DETR 视频推理和可视化工具")
    print("=" * 70)

    # 检查输入文件
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误: 输入视频不存在: {input_path}")
        return

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 确定输出路径
    if args.output:
        output_path = Path(args.output)
    else:
        # 默认输出路径：output_dir / input_filename_result.mp4
        output_filename = input_path.stem + "_result" + input_path.suffix
        output_path = output_dir / output_filename

    # 加载类别名称
    print(f"\n加载类别名称: {args.data_yaml}")
    class_names = load_class_names(args.data_yaml)
    print(f"类别数量: {len(class_names)}")
    print(f"类别: {', '.join(class_names)}")

    # 加载模型
    print(f"\n加载模型: {args.model}")
    print(f"权重路径: {args.weights}")

    logging.info("开始加载模型...")
    model_class = MODEL_CLASSES[args.model]
    model = model_class(pretrain_weights=args.weights)
    logging.info("模型实例化完成")

    print(f"✓ 模型加载成功")
    logging.info("准备开始处理视频")

    # 处理视频
    process_video(
        model=model,
        class_names=class_names,
        input_video_path=input_path,
        output_video_path=output_path,
        threshold=args.threshold,
        show_progress=True
    )

    print(f"\n✓ 处理完成!")
    print(f"输出视频: {output_path}")
    print(f"文件大小: {output_path.stat().st_size / (1024*1024):.2f} MB")
    print("=" * 70)


if __name__ == '__main__':
    main()

"""
使用示例:

# 基础用法 - 处理单个视频
python inference_video.py --input /path/to/video.mp4

# 指定输出路径
python inference_video.py --input /path/to/video.mp4 --output result.mp4

# 调整置信度阈值
python inference_video.py --input /path/to/video.mp4 --threshold 0.3

# 使用不同的权重
python inference_video.py \
    --input /path/to/video.mp4 \
    --weights output_rfdetr_nano/checkpoint_best_regular.pth

# 完整参数示例
python inference_video.py \
    --model nano \
    --weights output_rfdetr_nano/checkpoint_best_ema.pth \
    --input /path/to/video.mp4 \
    --output /path/to/output.mp4 \
    --threshold 0.5 \
    --data-yaml dataset_split_new/data.yaml
"""
