#!/usr/bin/env python3
"""
Preprocess COCO-format dataset for SAM2 fine-tuning.

This script:
1. Resizes images from 1920x1080 to 1024x1024 (letterbox with padding)
2. Sanitizes filenames (replaces dots with underscores, adds indices)
3. Converts annotations (resizes RLE masks, scales bboxes)
4. Creates train_list.txt for SAM2 training
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from tqdm import tqdm


def letterbox_resize(image: np.ndarray, target_size: int = 1024) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Resize image to target_size x target_size with letterbox padding.

    Returns:
        resized_image: (target_size, target_size, 3) RGB image
        scale: scaling factor applied
        pad: (pad_top, pad_left) padding offsets
    """
    h, w = image.shape[:2]

    # Calculate scale to fit within target_size
    scale = min(target_size / w, target_size / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # Resize image
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Create padded canvas
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)  # Gray padding

    # Calculate padding to center the image
    pad_top = (target_size - new_h) // 2
    pad_left = (target_size - new_w) // 2

    # Place resized image on canvas
    canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized

    return canvas, scale, (pad_top, pad_left)


def resize_rle_mask(rle: Dict, orig_size: Tuple[int, int], target_size: int = 1024,
                    scale: float = 1.0, pad: Tuple[int, int] = (0, 0)) -> Dict:
    """
    Resize RLE-encoded mask using same letterbox transform as image.

    Args:
        rle: RLE dict with 'counts' and 'size' [height, width]
        orig_size: Original image size (height, width)
        target_size: Target size (square)
        scale: Scaling factor from letterbox_resize
        pad: (pad_top, pad_left) from letterbox_resize

    Returns:
        New RLE dict with updated 'counts' and 'size'
    """
    # Decode RLE to binary mask
    mask = mask_utils.decode(rle)  # (H, W) binary

    # Resize mask using same scale
    orig_h, orig_w = orig_size
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)
    mask_resized = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    # Create padded canvas
    mask_canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    pad_top, pad_left = pad
    mask_canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = mask_resized

    # Re-encode to RLE (fortran order required by pycocotools)
    rle_new = mask_utils.encode(np.asfortranarray(mask_canvas))

    # Convert bytes to string for JSON serialization
    if isinstance(rle_new['counts'], bytes):
        rle_new['counts'] = rle_new['counts'].decode('utf-8')

    return rle_new


def scale_bbox(bbox: List[float], scale: float, pad: Tuple[int, int]) -> List[float]:
    """
    Scale bounding box [x, y, w, h] using letterbox transform.

    Args:
        bbox: [x, y, width, height] in original coordinates
        scale: Scaling factor
        pad: (pad_top, pad_left) padding offsets

    Returns:
        Scaled bbox [x, y, width, height]
    """
    x, y, w, h = bbox
    pad_top, pad_left = pad

    # Scale and shift
    new_x = x * scale + pad_left
    new_y = y * scale + pad_top
    new_w = w * scale
    new_h = h * scale

    return [new_x, new_y, new_w, new_h]


def sanitize_filename(filename: str, index: int) -> str:
    """
    Sanitize filename: replace dots with underscores (except extension), add index.

    Example:
        'frame_1031_jpg.rf.2bcaa837c15f74b55f7c44e6a7749366.jpg'
        -> 'frame_1031_jpg_rf_2bcaa837c15f74b55f7c44e6a7749366_00000.jpg'
    """
    base, ext = os.path.splitext(filename)
    # Replace all dots in base name with underscores
    sanitized_base = base.replace('.', '_')
    # Add zero-padded index
    new_name = f"{sanitized_base}_{index:05d}{ext}"
    return new_name


def process_dataset(input_dir: str, output_dir: str, target_size: int = 1024):
    """
    Process entire COCO dataset for SAM2 training.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # Create output directories
    output_images = output_path / 'images'
    output_annotations = output_path / 'annotations'
    output_images.mkdir(parents=True, exist_ok=True)
    output_annotations.mkdir(parents=True, exist_ok=True)

    # Find all image files
    image_files = sorted(list(input_path.glob('*.jpg')) + list(input_path.glob('*.jpeg')) + list(input_path.glob('*.png')))

    print(f"Found {len(image_files)} images in {input_dir}")

    train_list = []

    for idx, img_path in enumerate(tqdm(image_files, desc="Processing images")):
        # Find corresponding JSON file
        json_path = img_path.with_suffix('.json')
        if not json_path.exists():
            print(f"Warning: No JSON found for {img_path.name}, skipping...")
            continue

        # Load image
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Warning: Failed to load {img_path.name}, skipping...")
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = image_rgb.shape[:2]

        # Resize image with letterbox
        resized_image, scale, pad = letterbox_resize(image_rgb, target_size)

        # Load COCO JSON
        with open(json_path, 'r') as f:
            coco_data = json.load(f)

        # Sanitize filename
        new_filename = sanitize_filename(img_path.name, idx)
        new_basename = os.path.splitext(new_filename)[0]

        # Save resized image
        output_img_path = output_images / new_filename
        resized_image_bgr = cv2.cvtColor(resized_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_img_path), resized_image_bgr)

        # Process annotations
        new_annotations = []
        for ann_idx, ann in enumerate(coco_data.get('annotations', [])):
            # Skip invalid annotations
            if 'segmentation' not in ann or 'bbox' not in ann:
                continue

            # Resize RLE mask
            rle = ann['segmentation']
            new_rle = resize_rle_mask(rle, (orig_h, orig_w), target_size, scale, pad)

            # Scale bbox
            new_bbox = scale_bbox(ann['bbox'], scale, pad)

            # Calculate new area
            new_area = new_bbox[2] * new_bbox[3]

            # Create new annotation
            new_ann = {
                'id': ann_idx,
                'bbox': new_bbox,
                'area': new_area,
                'segmentation': new_rle
            }
            new_annotations.append(new_ann)

        # Create new COCO JSON
        new_coco_data = {
            'image': {
                'image_id': idx,
                'file_name': new_filename,
                'height': target_size,
                'width': target_size,
                'date_captured': coco_data.get('image', {}).get('date_captured', '')
            },
            'annotations': new_annotations
        }

        # Save new JSON
        output_json_path = output_annotations / (new_basename + '.json')
        with open(output_json_path, 'w') as f:
            json.dump(new_coco_data, f, indent=2)

        # Add to train list (basename without extension)
        train_list.append(new_basename)

    # Save train_list.txt
    train_list_path = output_path / 'train_list.txt'
    with open(train_list_path, 'w') as f:
        f.write('\n'.join(train_list))

    print(f"\nProcessing complete!")
    print(f"  Images: {len(train_list)}")
    print(f"  Output: {output_path}")
    print(f"  Train list: {train_list_path}")


def main():
    parser = argparse.ArgumentParser(description='Preprocess COCO dataset for SAM2 fine-tuning')
    parser.add_argument('--input_dir', type=str, default='/home/nosudo/qianyj/rfdetr_ningde/train',
                        help='Input directory with COCO images and JSONs')
    parser.add_argument('--output_dir', type=str, default='/home/nosudo/qianyj/rfdetr_ningde/processed_train',
                        help='Output directory for processed data')
    parser.add_argument('--target_size', type=int, default=1024,
                        help='Target image size (square)')

    args = parser.parse_args()

    process_dataset(args.input_dir, args.output_dir, args.target_size)


if __name__ == '__main__':
    main()
