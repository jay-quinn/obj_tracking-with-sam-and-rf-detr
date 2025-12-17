#!/usr/bin/env python3
"""
纯SAM2视频目标追踪脚本
- 支持命令行指定bbox
- 支持交互式GUI选择bbox
- 输出带有掩码和边界框的追踪视频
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
import json

# SAM2 导入
sys.path.append('/home/nosudo/qianyj/rfdetr_ningde/sam2')
from sam2.build_sam import build_sam2_video_predictor


# ============= COCO格式解析 =============

def load_bboxes_from_coco(coco_json_path, image_name=None, frame_idx=0):
    """
    从COCO格式的JSON文件中加载bbox

    Args:
        coco_json_path: COCO JSON文件路径
        image_name: 图像文件名（可选，如果不指定则使用frame_idx）
        frame_idx: 帧索引（默认为0，第一帧）

    Returns:
        bboxes: bbox列表，格式为 [[x1, y1, x2, y2], ...]
        categories: 类别信息字典
    """
    print(f"\n从COCO格式文件加载bbox: {coco_json_path}")

    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)

    # 构建类别ID到名称的映射
    categories = {}
    if 'categories' in coco_data:
        for cat in coco_data['categories']:
            categories[cat['id']] = cat.get('name', f"class_{cat['id']}")

    # 找到目标图像
    target_image = None
    if image_name:
        # 通过文件名查找
        for img in coco_data.get('images', []):
            if img.get('file_name') == image_name:
                target_image = img
                break
    else:
        # 使用frame_idx（假设图像按顺序排列）
        images = coco_data.get('images', [])
        if frame_idx < len(images):
            target_image = images[frame_idx]

    if target_image is None:
        print(f"⚠️ 警告: 未找到目标图像（image_name={image_name}, frame_idx={frame_idx}）")
        print(f"将使用所有标注（假设它们都在第一帧）")
        # 如果没有找到特定图像，使用所有annotations
        annotations = coco_data.get('annotations', [])
    else:
        # 找到该图像的所有annotations
        image_id = target_image['id']
        annotations = [ann for ann in coco_data.get('annotations', [])
                      if ann.get('image_id') == image_id]
        print(f"✓ 找到图像: {target_image.get('file_name', 'N/A')} (ID: {image_id})")

    # 提取bbox并转换格式
    bboxes = []
    bbox_info = []

    for ann in annotations:
        # COCO格式: [x, y, width, height]
        bbox_coco = ann.get('bbox', [])
        if len(bbox_coco) != 4:
            continue

        x, y, w, h = bbox_coco
        # 转换为 [x1, y1, x2, y2]
        x1, y1 = x, y
        x2, y2 = x + w, y + h

        bboxes.append([int(x1), int(y1), int(x2), int(y2)])

        # 记录类别信息
        category_id = ann.get('category_id', 0)
        category_name = categories.get(category_id, f"class_{category_id}")
        bbox_info.append({
            'category_id': category_id,
            'category_name': category_name,
            'bbox': [int(x1), int(y1), int(x2), int(y2)]
        })

    print(f"✓ 从COCO文件加载了 {len(bboxes)} 个bbox")
    for idx, info in enumerate(bbox_info):
        print(f"  - Object {idx+1}: {info['category_name']} "
              f"bbox={info['bbox']}")

    return bboxes, bbox_info


# ============= 交互式Bbox选择 =============

class BboxSelector:
    """交互式bbox选择器"""

    def __init__(self, image, window_name="Select Bounding Boxes"):
        self.image = image.copy()
        self.display_image = image.copy()
        self.window_name = window_name
        self.bboxes = []
        self.current_bbox = None
        self.drawing = False
        self.start_point = None

        # 颜色列表（用于区分不同物体）
        self.colors = [
            (255, 0, 0),    # 蓝色
            (0, 255, 0),    # 绿色
            (0, 0, 255),    # 红色
            (255, 255, 0),  # 青色
            (255, 0, 255),  # 品红
            (0, 255, 255),  # 黄色
        ]

    def mouse_callback(self, event, x, y, flags, param):
        """鼠标回调函数"""
        if event == cv2.EVENT_LBUTTONDOWN:
            # 开始绘制
            self.drawing = True
            self.start_point = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE:
            # 绘制过程中
            if self.drawing:
                self.display_image = self.image.copy()
                # 绘制已有的bbox
                for idx, bbox in enumerate(self.bboxes):
                    color = self.colors[idx % len(self.colors)]
                    cv2.rectangle(self.display_image,
                                (bbox[0], bbox[1]),
                                (bbox[2], bbox[3]),
                                color, 2)
                    cv2.putText(self.display_image, f"Object {idx+1}",
                              (bbox[0], bbox[1]-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # 绘制当前正在绘制的bbox
                cv2.rectangle(self.display_image,
                            self.start_point,
                            (x, y),
                            (0, 255, 0), 2)

        elif event == cv2.EVENT_LBUTTONUP:
            # 完成绘制
            if self.drawing:
                self.drawing = False
                x1, y1 = self.start_point
                x2, y2 = x, y

                # 确保坐标顺序正确
                x1, x2 = min(x1, x2), max(x1, x2)
                y1, y2 = min(y1, y2), max(y1, y2)

                # 检查bbox是否有效（至少10x10像素）
                if (x2 - x1) > 10 and (y2 - y1) > 10:
                    self.bboxes.append([x1, y1, x2, y2])
                    print(f"✓ 已添加 Object {len(self.bboxes)}: [{x1}, {y1}, {x2}, {y2}]")

                # 重新绘制所有bbox
                self.display_image = self.image.copy()
                for idx, bbox in enumerate(self.bboxes):
                    color = self.colors[idx % len(self.colors)]
                    cv2.rectangle(self.display_image,
                                (bbox[0], bbox[1]),
                                (bbox[2], bbox[3]),
                                color, 2)
                    cv2.putText(self.display_image, f"Object {idx+1}",
                              (bbox[0], bbox[1]-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    def select_bboxes(self):
        """启动交互式选择"""
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)

        print("\n" + "=" * 70)
        print("交互式Bbox选择")
        print("=" * 70)
        print("操作说明:")
        print("  1. 按住鼠标左键拖动，框选目标物体")
        print("  2. 可以框选多个物体")
        print("  3. 按 'r' 键删除上一个bbox")
        print("  4. 按 'c' 键清除所有bbox")
        print("  5. 按 'Enter' 或 'Space' 确认并继续")
        print("  6. 按 'q' 或 'Esc' 退出")
        print("=" * 70 + "\n")

        while True:
            cv2.imshow(self.window_name, self.display_image)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('r'):  # 删除最后一个bbox
                if self.bboxes:
                    removed = self.bboxes.pop()
                    print(f"✗ 已删除 Object {len(self.bboxes)+1}")
                    # 重新绘制
                    self.display_image = self.image.copy()
                    for idx, bbox in enumerate(self.bboxes):
                        color = self.colors[idx % len(self.colors)]
                        cv2.rectangle(self.display_image,
                                    (bbox[0], bbox[1]),
                                    (bbox[2], bbox[3]),
                                    color, 2)
                        cv2.putText(self.display_image, f"Object {idx+1}",
                                  (bbox[0], bbox[1]-10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            elif key == ord('c'):  # 清除所有bbox
                self.bboxes = []
                self.display_image = self.image.copy()
                print("✗ 已清除所有bbox")

            elif key in [13, 32]:  # Enter 或 Space
                if len(self.bboxes) > 0:
                    break
                else:
                    print("⚠️ 请至少框选一个物体！")

            elif key in [ord('q'), 27]:  # q 或 Esc
                print("已取消")
                cv2.destroyAllWindows()
                return None

        cv2.destroyAllWindows()
        print(f"\n✓ 共选择了 {len(self.bboxes)} 个目标物体")
        return self.bboxes


# ============= SAM2追踪 =============

def extract_video_frames(video_path, frames_dir):
    """从视频中提取所有帧"""
    print(f"\n提取视频帧到: {frames_dir}")
    os.makedirs(frames_dir, exist_ok=True)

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


def track_with_sam2(
    sam2_model,
    frames_dir,
    bboxes,
    video_info,
    output_path,
    show_masks=True,
    show_boxes=True,
    show_labels=True
):
    """使用SAM2进行视频追踪"""
    print("\n" + "=" * 70)
    print("初始化 SAM2 视频追踪")
    print("=" * 70)

    # 初始化推理状态
    inference_state = sam2_model.init_state(
        video_path=frames_dir,
        offload_video_to_cpu=True,
        offload_state_to_cpu=True
    )

    # 添加提示（在第一帧）
    print(f"\n添加 {len(bboxes)} 个目标的bbox提示...")
    for idx, bbox in enumerate(bboxes):
        obj_id = idx + 1
        x1, y1, x2, y2 = bbox
        box_array = np.array([x1, y1, x2, y2], dtype=np.float32)

        _, _, _ = sam2_model.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=0,  # 第一帧
            obj_id=obj_id,
            box=box_array,
        )
        print(f"  - Object {obj_id}: bbox=[{x1}, {y1}, {x2}, {y2}]")

    # 创建标注器
    mask_annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.TRACK) if show_masks else None
    box_annotator = sv.BoxAnnotator(thickness=2, color_lookup=sv.ColorLookup.TRACK) if show_boxes else None
    label_annotator = sv.LabelAnnotator(
        text_scale=0.5,
        text_padding=5,
        color_lookup=sv.ColorLookup.TRACK
    ) if show_labels else None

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

            # SAM2 返回的 masks shape: (N, 1, H, W) -> (N, H, W)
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

            # 准备标签
            labels = [f"Object {obj_id}" for obj_id in object_ids]

            # 绘制掩码
            if show_masks and mask_annotator:
                frame = mask_annotator.annotate(frame, detections)

            # 绘制边界框
            if show_boxes and box_annotator:
                frame = box_annotator.annotate(frame, detections)

            # 绘制标签
            if show_labels and label_annotator:
                frame = label_annotator.annotate(frame, detections, labels=labels)

            # 写入帧
            sink.write_frame(frame)

    print(f"\n✓ 视频追踪完成！")


# ============= 主函数 =============

def parse_bbox_string(bbox_str):
    """解析bbox字符串"""
    try:
        parts = bbox_str.strip().split()
        if len(parts) != 4:
            raise ValueError
        return [int(x) for x in parts]
    except:
        raise ValueError(f"无效的bbox格式: {bbox_str}. 应该是 'x1 y1 x2 y2'")


def main():
    parser = argparse.ArgumentParser(
        description='纯SAM2视频目标追踪',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:

1. 交互式选择bbox（推荐）:
   python sam2_track_only.py \\
     --input video.mp4 \\
     --output tracked.mp4

2. 使用COCO格式JSON文件（推荐用于远程服务器）:
   python sam2_track_only.py \\
     --input video.mp4 \\
     --output tracked.mp4 \\
     --coco-json annotations.json

3. 命令行指定单个bbox:
   python sam2_track_only.py \\
     --input video.mp4 \\
     --output tracked.mp4 \\
     --bbox "100 100 300 300"

4. 命令行指定多个bbox:
   python sam2_track_only.py \\
     --input video.mp4 \\
     --output tracked.mp4 \\
     --bbox "100 100 300 300" \\
     --bbox "400 200 600 400"

5. 自定义显示选项:
   python sam2_track_only.py \
     --input video.mp4 \
     --output tracked.mp4 \
     --coco-json annotations.json \
     --show-masks \
     --show-boxes \
     --no-labels

Bbox格式: x1 y1 x2 y2 (左上角和右下角坐标)

COCO JSON格式示例:
{
  "images": [{"id": 1, "file_name": "frame_0.jpg", "width": 1920, "height": 1080}],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [100, 150, 200, 250]},
    {"id": 2, "image_id": 1, "category_id": 2, "bbox": [500, 200, 180, 220]}
  ],
  "categories": [
    {"id": 1, "name": "person"},
    {"id": 2, "name": "car"}
  ]
}

注意: COCO格式的bbox是 [x, y, width, height]，脚本会自动转换
        """
    )

    # 输入输出
    parser.add_argument('--input', type=str, required=True,
                       help='输入视频路径')
    parser.add_argument('--output', type=str, default=None,
                       help='输出视频路径（默认在 inference_results/ 目录）')
    parser.add_argument('--output-dir', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/inference_results',
                       help='输出目录')

    # Bbox 输入
    parser.add_argument('--bbox', type=str, action='append',
                       help='目标物体的bbox（格式: "x1 y1 x2 y2"）。可多次指定此参数来添加多个物体。如果不指定，将启动交互式选择')
    parser.add_argument('--coco-json', type=str,
                       help='COCO格式的JSON标注文件路径。如果指定，将从该文件读取第一帧的bbox')
    parser.add_argument('--frame-name', type=str,
                       help='COCO JSON中的图像文件名（可选，默认使用第一张图像）')
    parser.add_argument('--interactive', action='store_true',
                       help='强制使用交互式bbox选择（即使指定了--bbox或--coco-json）')

    # SAM2 参数
    parser.add_argument('--sam2-checkpoint', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/sam2_logs/coco_finetune/checkpoints/checkpoint_40.pt',
                       help='SAM2 权重路径')
    parser.add_argument('--sam2-config', type=str,
                       default='sam2_hiera_s.yaml',
                       help='SAM2 配置文件')

    # 可视化参数
    parser.add_argument('--show-masks', action='store_true',
                       help='显示分割掩码')
    parser.add_argument('--show-boxes', action='store_true',
                       help='显示边界框')
    parser.add_argument('--no-labels', action='store_true',
                       help='不显示标签')
    parser.add_argument('--keep-frames', action='store_true',
                       help='保留提取的帧（默认删除）')

    args = parser.parse_args()

    # 默认显示设置
    if not args.show_masks and not args.show_boxes:
        args.show_masks = True
        args.show_boxes = True
    show_labels = not args.no_labels

    print("=" * 70)
    print("SAM2 视频目标追踪")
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
        output_filename = input_path.stem + "_sam2_tracked" + input_path.suffix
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

        # Step 2: 获取第一帧并选择/输入bbox
        print("\n" + "=" * 70)
        print("步骤 2: 获取目标物体的Bbox")
        print("=" * 70)

        first_frame_path = Path(frames_dir) / "00000.jpeg"
        first_frame = cv2.imread(str(first_frame_path))

        bboxes = None
        bbox_info_list = None

        # 优先级: 1. 交互式 2. COCO JSON 3. 命令行bbox
        if args.interactive:
            # 强制交互式选择
            # 保存第一帧供用户查看
            first_frame_save_path = output_dir / f"{input_path.stem}_first_frame.jpg"
            cv2.imwrite(str(first_frame_save_path), first_frame)
            print(f"\n✓ 第一帧已保存到: {first_frame_save_path}")

            # 尝试交互式选择
            try:
                selector = BboxSelector(first_frame, "选择要追踪的目标物体")
                bboxes = selector.select_bboxes()

                if bboxes is None:
                    print("已取消操作")
                    return
            except Exception as e:
                print(f"\n⚠️  无法启动交互式GUI界面（可能因为没有显示器）")
                print(f"错误: {e}")
                print(f"\n请按以下步骤操作:")
                print(f"  1. 第一帧已保存到: {first_frame_save_path}")
                print(f"  2. 下载到本地查看这个图像")
                print(f"  3. 确定目标物体的bbox坐标 (x1 y1 x2 y2)")
                print(f"  4. 重新运行脚本并使用 --bbox 参数")
                print(f"\n示例:")
                print(f"  python sam2_track_only.py \\")
                print(f"    --input {args.input} \\")
                print(f"    --output {args.output or 'result.mp4'} \\")
                print(f"    --bbox \"100 150 300 400\"")
                print(f"\n提示: 你可以使用在线工具或本地图像查看器来确定坐标")
                return

        elif args.coco_json:
            # 从COCO JSON文件加载
            if not Path(args.coco_json).exists():
                print(f"错误: COCO JSON文件不存在: {args.coco_json}")
                return

            bboxes, bbox_info_list = load_bboxes_from_coco(
                args.coco_json,
                image_name=args.frame_name,
                frame_idx=0
            )

            if len(bboxes) == 0:
                print("错误: COCO JSON文件中没有找到任何bbox")
                return

        elif args.bbox:
            # 从命令行参数解析bbox
            bboxes = []
            for bbox_str in args.bbox:
                bbox = parse_bbox_string(bbox_str)
                bboxes.append(bbox)
                print(f"✓ Object {len(bboxes)}: {bbox}")

        else:
            # 默认：尝试交互式，失败则保存第一帧并提示用户
            first_frame_save_path = output_dir / f"{input_path.stem}_first_frame.jpg"
            cv2.imwrite(str(first_frame_save_path), first_frame)
            print(f"\n✓ 第一帧已保存到: {first_frame_save_path}")

            try:
                selector = BboxSelector(first_frame, "选择要追踪的目标物体")
                bboxes = selector.select_bboxes()

                if bboxes is None:
                    print("已取消操作")
                    return
            except Exception as e:
                print(f"\n⚠️  无法启动交互式GUI界面（可能因为没有显示器）")
                print(f"错误: {e}")
                print(f"\n请按以下步骤操作:")
                print(f"  1. 第一帧已保存到: {first_frame_save_path}")
                print(f"  2. 准备COCO格式的JSON标注文件，或查看图像确定bbox坐标")
                print(f"\n方式1 - 使用COCO JSON文件:")
                print(f"  python sam2_track_only.py \\")
                print(f"    --input {args.input} \\")
                print(f"    --output {args.output or 'result.mp4'} \\")
                print(f"    --coco-json annotations.json")
                print(f"\n方式2 - 手动指定bbox坐标:")
                print(f"  python sam2_track_only.py \\")
                print(f"    --input {args.input} \\")
                print(f"    --output {args.output or 'result.mp4'} \\")
                print(f"    --bbox \"100 150 300 400\"")
                return

        if len(bboxes) == 0:
            print("错误: 没有指定任何目标物体")
            return

        # Step 3: 加载 SAM2 并进行视频追踪
        print("\n" + "=" * 70)
        print("步骤 3: SAM2 视频追踪")
        print("=" * 70)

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
            bboxes=bboxes,
            video_info=video_info,
            output_path=str(output_path),
            show_masks=args.show_masks,
            show_boxes=args.show_boxes,
            show_labels=show_labels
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


if __name__ == '__main__':
    main()
