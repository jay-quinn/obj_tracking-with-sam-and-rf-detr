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


#==================中文字体==============
from PIL import Image, ImageDraw, ImageFont

def draw_labels_pil(
    frame_bgr,
    xyxy,
    labels,
    colors,
    font_path="./new_SimHei.ttf",
    font_size=22,
    pad=2
):
    """
    在 BGR(frame) 上用 PIL 画中文 labels
    - xyxy: (N,4) numpy, [x1,y1,x2,y2]
    - labels: list[str], len=N
    """
    # BGR -> RGB
    img = Image.fromarray(frame_bgr[:, :, ::-1])
    draw = ImageDraw.Draw(img)

    # 加载字体
    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception as e:
        # 没字体就用默认字体（默认字体通常不支持中文，会变成方块/问号）
        font = ImageFont.load_default()

    for (x1, y1, x2, y2), text in zip(xyxy, labels):
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        # 文本尺寸
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

        # 放在框的左上角上方；如果越界就放在框内
        tx = x1
        ty = y1 - th - 2 * pad
        if ty < 0:
            ty = y1 + 2

        # 画背景框（红底）
        draw.rectangle([tx, ty, tx + tw + 2 * pad, ty + th + 2 * pad], fill=tuple(colors))
        # 画文字（白字）
        draw.text((tx + pad, ty + pad), text, font=font, fill=(200, 0, 0))

    # RGB -> BGR
    return np.array(img)[:, :, ::-1]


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
    show_labels=True,
    traj_json_path=None,
    max_frames=200,
):
    
    

    """使用SAM2进行视频追踪"""
    print("\n" + "=" * 70)
    print("初始化 SAM2 视频追踪")
    print("=" * 70)

    id2zh = {
    1: "黄爪",
    2: "白爪",
    3: "出口",
    4: "轨道",
    }



    #新增目标路径
    if traj_json_path is None:
        base, _ = os.path.splitext(output_path)
        traj_json_path = base + ".json"
    trajectories = {}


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
        #初始化每个obj_id的轨迹列表
        trajectories[int(obj_id)] = []


    # 创建标注器
    mask_annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.TRACK) if show_masks else None
    box_annotator = sv.BoxAnnotator(thickness=2, color_lookup=sv.ColorLookup.TRACK) if show_boxes else None
    # sv的label标注器
    # label_annotator = sv.LabelAnnotator(
    #     text_scale=0.5,
    #     text_padding=5,
    #     color_lookup=sv.ColorLookup.TRACK
    # ) if show_labels else None

    # 获取所有帧的路径
    frames_paths = sorted(sv.list_files_with_extensions(
        directory=frames_dir,
        extensions=["jpeg"]
    ))

    print("\n开始视频追踪...")



    total_frames = min(int(video_info.total_frames), int(max_frames)) if max_frames is not None else int(video_info.total_frames)
    # 处理视频并保存
    with sv.VideoSink(output_path, video_info=video_info) as sink:
        for frame_idx, object_ids, mask_logits in tqdm(
            sam2_model.propagate_in_video(inference_state),
            # total=video_info.total_frames,
            total=total_frames,
            desc="追踪"
        ):
            
            if max_frames is not None and frame_idx >= max_frames:
                break
            # 读取帧
            frame = cv2.imread(frames_paths[frame_idx])

            # 处理掩码
            masks = (mask_logits > 0.0).cpu().numpy()

            # SAM2 返回的 masks shape: (N, 1, H, W) -> (N, H, W)
            if masks.ndim == 4:
                masks = masks.squeeze(1)

            # 从掩码生成 bounding boxes
            xyxy = sv.mask_to_xyxy(masks=masks)


            # 记录中心点
            for obj_id, box in zip(object_ids, xyxy):
                obj_id = int(obj_id)
                x1,y1,x2,y2 = box.tolist()
                # 如果某帧该目标没有有效box（极少数情况下可能出现），就跳过或写 None
                if np.any(np.isnan([x1, y1, x2, y2])):
                    trajectories.setdefault(obj_id, []).append(
                        {"frame": int(frame_idx), "cx": None, "cy": None}
                    )
                    continue
                cx = float((x1 + x2) /2)
                cy = float((y1 + y2) /2)
                trajectories.setdefault(obj_id, []).append(
                    {"frame": int(frame_idx), "cx": cx, "cy": cy}
                )


            # 创建 Detections 对象
            detections = sv.Detections(
                xyxy=xyxy,
                mask=masks,
                tracker_id=np.array(object_ids, dtype=int)
            )

            colors = [
                sv.ColorLookup.TRACK.resolve(obj_id) for obj_id in object_ids
            ]

            # 准备标签
            # labels = [f"Object {obj_id}" for obj_id in object_ids]
            labels = [id2zh.get(int(obj_id), f"未知{int(obj_id)}") for obj_id in object_ids]

            # 绘制掩码
            if show_masks and mask_annotator:
                frame = mask_annotator.annotate(frame, detections)

            # 绘制边界框
            if show_boxes and box_annotator:
                frame = box_annotator.annotate(frame, detections)

            # 绘制标签
            # if show_labels and label_annotator:
            #     frame = label_annotator.annotate(frame, detections, labels=labels)
            if show_labels :
                frame = draw_labels_pil(
                frame_bgr=frame,
                xyxy=xyxy,
                labels=labels,
                colors=colors,
                font_path="./new_SimHei.ttf",  # ← 换成你机器上真实存在的字体路径
                font_size=22
                )

            # 写入帧
            sink.write_frame(frame)
    with open(traj_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "frames_dir": frames_dir,
                "video_total_frames": int(video_info.total_frames),
                "trajectories": trajectories,  # {obj_id: [{frame,cx,cy},...]}
            },
            f,
            ensure_ascii=False,
            indent=2
            )
        

    print(f"\n✓ 视频追踪完成！")
    print(f"✓ 轨迹已保存到: {traj_json_path}")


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
        description='SAM2视频目标追踪测试',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
    示例用法:

    1. 使用COCO格式JSON文件（推荐用于远程服务器）:
    python sam2_track_only.py \\
        --input video.mp4 \\
        --output tracked.mp4 \\
        --coco-json annotations.json

    2. 命令行指定单个bbox:
    python sam2_track_only.py \\
        --input video.mp4 \\
        --output tracked.mp4 \\
        --bbox "100 100 300 300"

    3. 命令行指定多个bbox:
    python sam2_track_only.py \\
        --input video.mp4 \\
        --output tracked.mp4 \\
        --bbox "100 100 300 300" \\
        --bbox "400 200 600 400"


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
                       default='/home/nosudo/huqk/CATL/jicheng/sam2_hiera_small.pt',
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

        # 优先级: 1. COCO JSON 2. 命令行bbox
        if args.coco_json:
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

        else:
            # 从命令行参数解析bbox
            bboxes = []
            for bbox_str in args.bbox:
                bbox = parse_bbox_string(bbox_str)
                bboxes.append(bbox)
                print(f"✓ Object {len(bboxes)}: {bbox}")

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