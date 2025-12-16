#!/usr/bin/env python3
"""
RF-DETR/YOLO + SAM2 视频追踪脚本
使用 RF-DETR 或 YOLO 检测第一帧的目标，然后使用 SAM2 进行视频追踪
"""

import argparse
import os
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import supervision as sv
from tqdm import tqdm
import tempfile
import shutil

# RF-DETR 导入
from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge, RFDETRBase

# YOLO 导入
from ultralytics import YOLO

# SAM2 导入
sys.path.append('/home/nosudo/qianyj/rfdetr_ningde/sam2')
from sam2.build_sam import build_sam2_video_predictor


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


def extract_video_frames(video_path, frames_dir):
    """
    从视频中提取帧并保存为 JPEG

    Args:
        video_path: 视频路径
        frames_dir: 帧保存目录

    Returns:
        video_info: 视频信息
        num_frames: 帧数
    """
    print(f"提取视频帧到: {frames_dir}")

    # 创建目录
    os.makedirs(frames_dir, exist_ok=True)

    # 提取帧
    frames_generator = sv.get_video_frames_generator(video_path)
    video_info = sv.VideoInfo.from_video_path(video_path)

    sink = sv.ImageSink(
        target_dir_path=frames_dir,
        image_name_pattern="{:05d}.jpeg"
    )

    num_frames = 0
    with sink:
        for frame in tqdm(frames_generator, total=video_info.total_frames, desc="提取帧"):
            sink.save_image(frame)
            num_frames += 1

    print(f"✓ 提取了 {num_frames} 帧")
    return video_info, num_frames


def detect_first_frame(model, frames_dir, threshold=0.5, detector_type='rfdetr'):
    """
    使用 RF-DETR 或 YOLO 检测第一帧的目标

    Args:
        model: RF-DETR 或 YOLO 模型
        frames_dir: 帧目录
        threshold: 检测阈值
        detector_type: 检测器类型 ('rfdetr' 或 'yolo')

    Returns:
        detections: supervision.Detections 对象
    """
    print(f"\n使用 {detector_type.upper()} 检测第一帧...")

    # 读取第一帧
    first_frame_path = Path(frames_dir) / "00000.jpeg"
    if not first_frame_path.exists():
        raise FileNotFoundError(f"第一帧不存在: {first_frame_path}")

    # 推理
    if detector_type == 'rfdetr':
        results = model.predict(str(first_frame_path), threshold=threshold)
    elif detector_type == 'yolo':
        # YOLO 推理
        yolo_results = model(str(first_frame_path), conf=threshold, verbose=False)[0]

        # 转换 YOLO 结果为 supervision.Detections 格式
        results = sv.Detections.from_ultralytics(yolo_results)
    else:
        raise ValueError(f"不支持的检测器类型: {detector_type}")

    num_detections = len(results)
    print(f"✓ 检测到 {num_detections} 个目标")

    if num_detections > 0:
        print(f"  - 置信度范围: {results.confidence.min():.3f} - {results.confidence.max():.3f}")
        print(f"  - 平均置信度: {results.confidence.mean():.3f}")

    return results


def convert_detections_to_prompts(detections):
    """
    将 RF-DETR 的检测结果转换为 SAM2 的提示
    直接使用 bbox 作为提示（更准确）

    Args:
        detections: supervision.Detections 对象

    Returns:
        prompts: list of dict，每个 dict 包含 box, obj_id, class_id
    """
    prompts = []

    for idx, (bbox, class_id, confidence) in enumerate(
        zip(detections.xyxy, detections.class_id, detections.confidence)
    ):
        # 直接使用 bbox 作为提示
        x1, y1, x2, y2 = bbox

        # 创建提示（使用bbox）
        prompt = {
            'box': np.array([x1, y1, x2, y2], dtype=np.float32),  # SAM2接受 [x1, y1, x2, y2] 格式
            'obj_id': idx + 1,  # SAM2 的 object ID 从 1 开始
            'class_id': int(class_id),
            'confidence': float(confidence),
            'bbox': bbox
        }

        prompts.append(prompt)

    return prompts


def track_with_sam2(
    sam2_model,
    frames_dir,
    prompts,
    video_info,
    class_names,
    output_path,
    show_masks=True,
    show_boxes=True
):
    """
    使用 SAM2 进行视频追踪

    Args:
        sam2_model: SAM2 视频预测器
        frames_dir: 帧目录
        prompts: 提示列表
        video_info: 视频信息
        class_names: 类别名称列表
        output_path: 输出视频路径
        show_masks: 是否显示掩码
        show_boxes: 是否显示边界框
    """
    print("\n初始化 SAM2 视频追踪...")

    # 初始化推理状态（使用CPU offload来减少GPU内存使用）
    inference_state = sam2_model.init_state(
        video_path=frames_dir,
        offload_video_to_cpu=True,  # 将视频帧卸载到CPU内存
        offload_state_to_cpu=True   # 将推理状态卸载到CPU内存
    )

    # 添加提示（在第一帧）
    print(f"添加 {len(prompts)} 个目标的提示...")
    for prompt in prompts:
        _, _, _ = sam2_model.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=0,  # 第一帧
            obj_id=prompt['obj_id'],
            box=prompt['box'],  # 使用bbox作为提示
        )

        class_name = class_names[prompt['class_id']] if prompt['class_id'] < len(class_names) else f"class_{prompt['class_id']}"
        print(f"  - 目标 {prompt['obj_id']}: {class_name} (置信度: {prompt['confidence']:.3f})")

    # 创建标注器
    mask_annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.TRACK) if show_masks else None
    box_annotator = sv.BoxAnnotator(thickness=2, color_lookup=sv.ColorLookup.TRACK) if show_boxes else None
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_padding=5, color_lookup=sv.ColorLookup.TRACK)
    trace_annotator = sv.TraceAnnotator(
        color_lookup=sv.ColorLookup.TRACK,
        position=sv.Position.CENTER,
        trace_length=30,  # 显示最近30帧的轨迹
        thickness=2
    )

    # 创建目标 ID 到类别信息的映射
    obj_id_to_info = {
        prompt['obj_id']: {
            'class_id': prompt['class_id'],
            'class_name': class_names[prompt['class_id']] if prompt['class_id'] < len(class_names) else f"class_{prompt['class_id']}",
            'confidence': prompt['confidence']
        }
        for prompt in prompts
    }

    # 获取所有帧的路径
    frames_paths = sorted(sv.list_files_with_extensions(
        directory=frames_dir,
        extensions=["jpeg"]
    ))

    print("\n开始视频追踪...")

    # 处理视频并保存
    with sv.VideoSink(output_path, video_info=video_info) as sink:
        for frame_idx, object_ids, mask_logits in tqdm(
            sam2_model.propagate_in_video(inference_state),
            total=video_info.total_frames,
            desc="追踪"
        ):
            # 读取帧
            frame = cv2.imread(frames_paths[frame_idx])

            # 处理掩码
            masks = (mask_logits > 0.0).cpu().numpy()

            # SAM2 返回的 masks shape: (N, 1, H, W)
            # 需要转换为 (N, H, W)
            if masks.ndim == 4:
                masks = masks.squeeze(1)

            # 从掩码生成 bounding boxes
            xyxy = sv.mask_to_xyxy(masks=masks)

            # 创建 Detections 对象
            detections = sv.Detections(
                xyxy=xyxy,
                mask=masks,
                tracker_id=np.array(object_ids, dtype=int)
            )

            # 准备标签（使用原始检测的类别信息）
            labels = []
            for obj_id in object_ids:
                if obj_id in obj_id_to_info:
                    info = obj_id_to_info[obj_id]
                    labels.append(f"{info['class_name']} {info['confidence']:.2f}")
                else:
                    labels.append(f"Object {obj_id}")

            # 绘制掩码
            if show_masks and mask_annotator:
                frame = mask_annotator.annotate(frame, detections)

            # 绘制边界框
            if show_boxes and box_annotator:
                frame = box_annotator.annotate(frame, detections)

            # 绘制标签
            frame = label_annotator.annotate(frame, detections, labels=labels)

            # 绘制轨迹
            frame = trace_annotator.annotate(frame, detections)

            # 写入帧
            sink.write_frame(frame)

    print(f"\n✓ 视频追踪完成！")


def main():
    parser = argparse.ArgumentParser(
        description='RF-DETR/YOLO + SAM2 视频追踪',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用 RF-DETR
  python rfdetr_sam2_tracking.py --detector rfdetr --input dataset/example.mp4 --output result.mp4

  # 使用 YOLO
  python rfdetr_sam2_tracking.py --detector yolo --input dataset/example.mp4 --output result.mp4

  # 自定义参数
  python rfdetr_sam2_tracking.py --detector yolo --input dataset/example.mp4 --threshold 0.3 --show-masks --show-boxes
        """
    )

    # 检测器选择
    parser.add_argument('--detector', type=str, default='rfdetr',
                       choices=['rfdetr', 'yolo'],
                       help='选择检测器: rfdetr 或 yolo (默认: rfdetr)')

    # RF-DETR 参数
    parser.add_argument('--model', type=str, default='nano',
                       choices=['nano', 'small', 'medium', 'large', 'base'],
                       help='RF-DETR 模型大小 (仅当 --detector=rfdetr 时使用)')
    parser.add_argument('--weights', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/output_rfdetr_nano/checkpoint_best_ema.pth',
                       help='RF-DETR 权重路径 (仅当 --detector=rfdetr 时使用)')

    # YOLO 参数
    parser.add_argument('--yolo-weights', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/arm_detect_model_1201_16/weights/best.pt',
                       help='YOLO 权重路径 (仅当 --detector=yolo 时使用)')

    # 通用参数
    parser.add_argument('--data-yaml', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/dataset_split_new/data.yaml',
                       help='data.yaml 路径（用于读取类别名）')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='检测置信度阈值')

    # SAM2 参数
    parser.add_argument('--sam2-checkpoint', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/sam2_logs/coco_finetune/checkpoints/checkpoint_40.pt',
                       help='SAM2 权重路径（已修改为微调后的checkpoint）')
    parser.add_argument('--sam2-config', type=str,
                       default='sam2_hiera_s.yaml',
                       help='SAM2 配置文件（使用小模型配置）')

    # 输入输出
    parser.add_argument('--input', type=str, required=True,
                       help='输入视频路径')
    parser.add_argument('--output', type=str, default=None,
                       help='输出视频路径（默认在 inference_results/ 目录）')
    parser.add_argument('--output-dir', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/inference_results',
                       help='输出目录')

    # 可视化参数
    parser.add_argument('--show-masks', action='store_true',
                       help='显示分割掩码')
    parser.add_argument('--show-boxes', action='store_true',
                       help='显示边界框')
    parser.add_argument('--keep-frames', action='store_true',
                       help='保留提取的帧（默认删除）')

    args = parser.parse_args()

    # 如果没有指定显示选项，默认两者都显示
    if not args.show_masks and not args.show_boxes:
        args.show_masks = True
        args.show_boxes = True

    print("=" * 70)
    print("RF-DETR/YOLO + SAM2 视频追踪")
    print("=" * 70)
    print(f"检测器: {args.detector.upper()}")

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
        output_filename = input_path.stem + "_tracked" + input_path.suffix
        output_path = output_dir / output_filename

    # 创建临时目录用于存储帧
    frames_dir = tempfile.mkdtemp(prefix="sam2_frames_")
    print(f"\n临时帧目录: {frames_dir}")

    try:
        # Step 1: 提取视频帧
        print("\n" + "=" * 70)
        print("步骤 1: 提取视频帧")
        print("=" * 70)
        video_info, num_frames = extract_video_frames(args.input, frames_dir)
        print(f"  - 视频尺寸: {video_info.width}x{video_info.height}")
        print(f"  - 帧率: {video_info.fps}")
        print(f"  - 总帧数: {num_frames}")

        # Step 2: 加载检测器并检测第一帧
        print("\n" + "=" * 70)
        print(f"步骤 2: {args.detector.upper()} 检测第一帧")
        print("=" * 70)

        # 加载类别名称
        print(f"加载类别名称: {args.data_yaml}")
        class_names = load_class_names(args.data_yaml)
        print(f"类别数量: {len(class_names)}")
        print(f"类别: {', '.join(class_names)}")

        # 加载检测器模型
        if args.detector == 'rfdetr':
            print(f"\n加载 RF-DETR 模型: {args.model}")
            print(f"权重路径: {args.weights}")
            model_class = MODEL_CLASSES[args.model]
            detector_model = model_class(pretrain_weights=args.weights)
            print("✓ RF-DETR 模型加载成功")
        elif args.detector == 'yolo':
            print(f"\n加载 YOLO 模型")
            print(f"权重路径: {args.yolo_weights}")
            detector_model = YOLO(args.yolo_weights)
            print("✓ YOLO 模型加载成功")
        else:
            raise ValueError(f"不支持的检测器类型: {args.detector}")

        # 检测第一帧
        detections = detect_first_frame(
            detector_model,
            frames_dir,
            threshold=args.threshold,
            detector_type=args.detector
        )

        if len(detections) == 0:
            print("\n警告: 第一帧没有检测到任何目标！")
            print("请尝试降低 --threshold 参数")
            return

        # 转换为 SAM2 提示
        prompts = convert_detections_to_prompts(detections)

        # Step 3: 加载 SAM2 并进行视频追踪
        print("\n" + "=" * 70)
        print("步骤 3: SAM2 视频追踪")
        print("=" * 70)

        # 加载 SAM2 模型
        print(f"加载 SAM2 模型...")
        print(f"配置: {args.sam2_config}")
        print(f"权重: {args.sam2_checkpoint}")

        sam2_model = build_sam2_video_predictor(
            args.sam2_config,
            args.sam2_checkpoint
        )
        print("✓ SAM2 模型加载成功")

        # 进行视频追踪
        track_with_sam2(
            sam2_model=sam2_model,
            frames_dir=frames_dir,
            prompts=prompts,
            video_info=video_info,
            class_names=class_names,
            output_path=str(output_path),
            show_masks=args.show_masks,
            show_boxes=args.show_boxes
        )

        # 显示结果
        print("\n" + "=" * 70)
        print("完成！")
        print("=" * 70)
        print(f"输出视频: {output_path}")
        print(f"文件大小: {output_path.stat().st_size / (1024*1024):.2f} MB")

    finally:
        # 清理临时目录
        if not args.keep_frames:
            print(f"\n清理临时帧目录: {frames_dir}")
            shutil.rmtree(frames_dir, ignore_errors=True)
        else:
            print(f"\n保留帧目录: {frames_dir}")

"""
测试运行代码

# 使用 RF-DETR
python rfdetr_sam2_tracking.py \
  --detector rfdetr \
  --input dataset/example_10s.mp4 \
  --sam2-config sam2_hiera_t.yaml \
  --sam2-checkpoint /home/nosudo/qianyj/rfdetr_ningde/sam2/sam2/checkpoints/sam2_hiera_tiny.pt \
  --threshold 0.3 \
  --show-masks \
  --show-boxes

# 使用 YOLO
python rfdetr_sam2_tracking.py \
  --detector yolo \
  --yolo-weights /home/nosudo/qianyj/rfdetr_ningde/arm_detect_model_1201_16/weights/best.pt \
  --input dataset/example_10s.mp4 \
  --sam2-config sam2_hiera_t.yaml \
  --sam2-checkpoint /home/nosudo/qianyj/rfdetr_ningde/sam2/sam2/checkpoints/sam2_hiera_tiny.pt \
  --threshold 0.3 \
  --show-masks \
  --show-boxes
"""

if __name__ == '__main__':
    main()
