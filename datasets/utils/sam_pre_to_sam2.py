#!/usr/bin/env python3
"""
将 datasets/sam_pre 中的 images + per-image JSON 标注，转换为 SAM2 适配格式：
- 图像 letterbox 到 1024x1024，灰色 padding
- 同步变换 segmentation（RLE 或 polygon）和 bbox
- 规范化重命名（去掉文件名中的点，添加索引后缀）
- 输出到 datasets/sam2/{images,annotations}
- 生成 datasets/sam2/train_list.txt（基名列表）

输入假设：
- 每张图像有一个同名 .json 标注文件（与 preprocess_coco_data.py 一致的 COCO-like 结构）：
  {
    "image": {...},                # 可选
    "annotations": [
       {
         "segmentation": <RLE dict 或 polygon 列表>,
         "bbox": [x,y,w,h],
         ...
       }, ...
    ]
  }

输出 JSON（每图一 JSON）示例：
{
  "image": {
    "image_id": <idx>,
    "file_name": "<sanitized_name>.jpg",
    "height": 1024,
    "width": 1024,
    "date_captured": "...(可选)"
  },
  "annotations": [
    {
      "id": <ann idx>,
      "bbox": [x,y,w,h],
      "area": w*h,
      "segmentation": <RLE dict>
    }, ...
  ]
}
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Union
import cv2
import numpy as np
from pycocotools import mask as mask_utils
from tqdm import tqdm


def letterbox_resize(image: np.ndarray, target_size: int = 1024) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    将图像按最长边等比缩放至不超过 target_size，并在 1024x1024 画布中央填充（灰色 114）。
    返回：
      - resized_image: (target_size, target_size, 3) RGB
      - scale: 缩放比例
      - pad: (pad_top, pad_left)
    """
    h, w = image.shape[:2]
    scale = min(target_size / w, target_size / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)

    pad_top = (target_size - new_h) // 2
    pad_left = (target_size - new_w) // 2

    canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
    return canvas, scale, (pad_top, pad_left)


def scale_bbox(bbox: List[float], scale: float, pad: Tuple[int, int]) -> List[float]:
    """
    将原图坐标系中的 bbox=[x,y,w,h] 变换到 letterbox 后的坐标系。
    """
    x, y, w, h = bbox
    pad_top, pad_left = pad
    new_x = x * scale + pad_left
    new_y = y * scale + pad_top
    new_w = w * scale
    new_h = h * scale
    return [float(new_x), float(new_y), float(new_w), float(new_h)]


def rle_to_mask(rle: Dict) -> np.ndarray:
    """
    将 RLE 转为二值 mask(H,W)
    """
    mask = mask_utils.decode(rle)  # (H, W) uint8 {0,1}
    # 有时 decode 返回 (H, W, 1)，统一 squeeze
    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[:, :, 0]
    return (mask > 0).astype(np.uint8)


def polygons_to_rle(segmentation: Union[List, Dict], height: int, width: int) -> Dict:
    """
    将 polygon segmentation 转为 RLE（使用 pycocotools.frPyObjects + merge）
    segmentation: list of polygons（每个 polygon: [x1,y1,x2,y2,...]）
    """
    if isinstance(segmentation, dict) and 'counts' in segmentation and 'size' in segmentation:
        return segmentation  # 已经是 RLE
    if not isinstance(segmentation, list) or len(segmentation) == 0:
        # 返回空 mask 的 RLE
        empty = np.zeros((height, width), dtype=np.uint8)
        rle = mask_utils.encode(np.asfortranarray(empty))
        if isinstance(rle['counts'], bytes):
            rle['counts'] = rle['counts'].decode('utf-8')
        return rle
    rles = mask_utils.frPyObjects(segmentation, height, width)
    rle = mask_utils.merge(rles)
    if isinstance(rle['counts'], bytes):
        rle['counts'] = rle['counts'].decode('utf-8')
    return rle


def resize_rle_mask_any(segmentation: Union[Dict, List], orig_size: Tuple[int, int],
                        target_size: int, scale: float, pad: Tuple[int, int]) -> Dict:
    """
    支持 RLE 或 polygon segmentation 的掩码变换：
    - 若为 polygon：先转为 RLE
    - 解码为 mask -> 按同样 letterbox 缩放与填充 -> 重新编码为 RLE
    """
    orig_h, orig_w = orig_size
    # 统一为 RLE
    if isinstance(segmentation, dict) and 'counts' in segmentation and 'size' in segmentation:
        rle = segmentation
    else:
        rle = polygons_to_rle(segmentation, orig_h, orig_w)

    mask = rle_to_mask(rle)  # (H, W) uint8

    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)
    mask_resized = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    mask_canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    pad_top, pad_left = pad
    mask_canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = mask_resized

    rle_new = mask_utils.encode(np.asfortranarray(mask_canvas))
    if isinstance(rle_new['counts'], bytes):
        rle_new['counts'] = rle_new['counts'].decode('utf-8')
    return rle_new


def sanitize_filename(filename: str, index: int) -> str:
    """
    将文件名中的点替换为下划线（保留扩展名），并追加索引 5 位零填充：
    例如：
      'frame_11_jpg.rf.bb18ed3b...cfa06.jpg'
    -> 'frame_11_jpg_rf_bb18ed3b...cfa06_00000.jpg'
    """
    base, ext = os.path.splitext(filename)
    sanitized_base = base.replace('.', '_')
    new_name = f"{sanitized_base}_{index:05d}{ext.lower()}"
    return new_name


def process_dataset(input_dir: str, output_dir: str, target_size: int = 1024):
    """
    将 sam_pre 数据处理为 SAM2 适配格式，并输出到 datasets/sam2。
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    out_images = output_path / 'images'
    out_ann = output_path / 'annotations'
    out_images.mkdir(parents=True, exist_ok=True)
    out_ann.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        list(input_path.glob('*.jpg')) +
        list(input_path.glob('*.jpeg')) +
        list(input_path.glob('*.png')) +
        list(input_path.glob('*.JPG')) +
        list(input_path.glob('*.JPEG')) +
        list(input_path.glob('*.PNG'))
    )

    print(f"Found {len(image_files)} images in {input_dir}")

    train_list = []

    for idx, img_path in enumerate(tqdm(image_files, desc="Processing")):
        json_path = img_path.with_suffix('.json')
        if not json_path.exists():
            print(f"Warning: No JSON found for {img_path.name}, skip.")
            continue

        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            print(f"Warning: Fail to read {img_path.name}, skip.")
            continue

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = image_rgb.shape[:2]

        resized_image, scale, pad = letterbox_resize(image_rgb, target_size)

        with open(json_path, 'r', encoding='utf-8') as f:
            try:
                src = json.load(f)
            except Exception as e:
                print(f"Warning: JSON parse error {json_path.name}: {e}, skip.")
                continue

        new_filename = sanitize_filename(img_path.name, idx)
        new_basename = os.path.splitext(new_filename)[0]

        # 保存图像
        dst_img_path = out_images / new_filename
        cv2.imwrite(str(dst_img_path), cv2.cvtColor(resized_image, cv2.COLOR_RGB2BGR))

        # 处理标注
        anns = []
        src_anns = src.get('annotations', [])
        for a_idx, ann in enumerate(src_anns):
            if ('bbox' not in ann) and ('segmentation' not in ann):
                continue

            new_seg = None
            if 'segmentation' in ann and ann['segmentation'] is not None:
                new_seg = resize_rle_mask_any(
                    ann['segmentation'],
                    (orig_h, orig_w),
                    target_size,
                    scale,
                    pad
                )

            new_bbox = None
            if 'bbox' in ann and ann['bbox'] is not None:
                new_bbox = scale_bbox(ann['bbox'], scale, pad)
                area = float(new_bbox[2] * new_bbox[3])
            else:
                # 若无 bbox，尝试从 seg 生成 area（可选）
                area = None

            anns.append({
                'id': a_idx,
                'bbox': new_bbox if new_bbox is not None else [0.0, 0.0, 0.0, 0.0],
                'area': area if area is not None else 0.0,
                'segmentation': new_seg if new_seg is not None else {"counts": "", "size": [target_size, target_size]}
            })

        # 组装输出 JSON
        new_json = {
            'image': {
                'image_id': idx,
                'file_name': new_filename,
                'height': target_size,
                'width': target_size,
                'date_captured': src.get('image', {}).get('date_captured', '')
            },
            'annotations': anns
        }

        dst_json_path = out_ann / f"{new_basename}.json"
        with open(dst_json_path, 'w', encoding='utf-8') as f:
            json.dump(new_json, f, indent=2, ensure_ascii=False)

        train_list.append(new_basename)

    # 写出 train_list.txt
    train_list_path = output_path / 'train_list.txt'
    with open(train_list_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(train_list))

    print("\nDone.")
    print(f"  Images: {len(train_list)}")
    print(f"  Output: {output_path}")
    print(f"  Train list: {train_list_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert sam_pre into SAM2-adapted dataset")
    parser.add_argument("--input-dir", type=str, default="datasets/sam_pre", help="输入目录（含图片与同名 JSON）")
    parser.add_argument("--output-dir", type=str, default="datasets/sam2", help="输出目录（images/ 和 annotations/）")
    parser.add_argument("--target-size", type=int, default=1024, help="目标边长（正方形）")
    args = parser.parse_args()

    process_dataset(args.input_dir, args.output_dir, args.target_size)


if __name__ == "__main__":
    main()
