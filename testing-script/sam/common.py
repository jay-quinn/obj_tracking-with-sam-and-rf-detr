import json
import os
from pathlib import Path
import cv2
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import supervision as sv
import numpy as np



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