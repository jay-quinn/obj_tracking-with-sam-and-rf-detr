#!/usr/bin/env python3
"""
将 YOLO 数据集（train/val/test 子目录，含 images/ 与 labels/）转换为 COCO 结构：
datasets/coco/<split>/images/
datasets/coco/<split>/annotations/_annotations.coco.json

YOLO 标注格式：<class> <cx> <cy> <w> <h> （归一化 0-1）
COCO bbox 格式： [x, y, w, h] 像素坐标
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_classes(path: Optional[Path]) -> Dict[int, str]:
    if path is None:
        return {}
    names = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return {i: name for i, name in enumerate(names)}


def parse_yolo_line(line: str) -> Optional[Tuple[int, float, float, float, float]]:
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    try:
        cls = int(parts[0])
        cx, cy, w, h = map(float, parts[1:])
    except ValueError:
        return None
    return cls, cx, cy, w, h


def yolo_to_coco_bbox(cls: int, cx: float, cy: float, w: float, h: float, img_w: int, img_h: int):
    cx_px, cy_px = cx * img_w, cy * img_h
    w_px, h_px = w * img_w, h * img_h
    x1, y1 = cx_px - w_px / 2, cy_px - h_px / 2
    return cls, x1, y1, w_px, h_px, w_px * h_px


def collect_images(images_dir: Path) -> List[Path]:
    files: List[Path] = []
    for ext in IMG_EXTS:
        files.extend(images_dir.rglob(f"*{ext}"))
    return sorted(files)


def convert_split(split: str, yolo_root: Path, coco_root: Path, class_names: Dict[int, str]):
    images_dir = yolo_root / split / "images"
    labels_dir = yolo_root / split / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        print(f"[{split}] 跳过，未找到 images 或 labels 目录")
        return

    out_img_dir = coco_root / split / "images"
    out_ann_dir = coco_root / split / "annotations"
    out_ann_dir.mkdir(parents=True, exist_ok=True)
    out_img_dir.mkdir(parents=True, exist_ok=True)

    coco = {
        "info": {"description": f"YOLO {split} to COCO", "version": "1.0"},
        "images": [],
        "annotations": [],
        "categories": [],
    }

    used_cats = set()
    image_id = 1
    ann_id = 1

    images = collect_images(images_dir)
    print(f"[{split}] 发现图像 {len(images)} 张")

    for img_path in images:
        rel = img_path.relative_to(images_dir)
        label_path = labels_dir / rel.with_suffix(".txt")
        if not label_path.exists():
            print(f"[{split}] 警告：缺少标注，跳过 {rel}")
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[{split}] 警告：无法读取图像，跳过 {rel}")
            continue
        h, w = img.shape[:2]

        # 拷贝图像
        dst_img = out_img_dir / rel
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dst_img)

        coco["images"].append(
            {
                "id": image_id,
                "file_name": rel.as_posix(),
                "width": w,
                "height": h,
            }
        )

        lines = label_path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            parsed = parse_yolo_line(line)
            if parsed is None:
                continue
            cls, cx, cy, bw, bh = parsed
            cls, x, y, bw_px, bh_px, area = yolo_to_coco_bbox(cls, cx, cy, bw, bh, w, h)
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": cls,
                    "bbox": [x, y, bw_px, bh_px],
                    "area": area,
                    "iscrowd": 0,
                }
            )
            used_cats.add(cls)
            ann_id += 1

        image_id += 1

    for cid in sorted(used_cats):
        coco["categories"].append(
            {"id": cid, "name": class_names.get(cid, f"class_{cid}"), "supercategory": "object"}
        )

    out_json = out_ann_dir / "_annotations.coco.json"
    out_json.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    print(
        f"[{split}] 完成：images={len(coco['images'])}, "
        f"annotations={len(coco['annotations'])}, categories={len(coco['categories'])}, "
        f"输出={out_json}"
    )


def main():
    parser = argparse.ArgumentParser(description="Convert YOLO (train/val/test) to COCO structure")
    parser.add_argument("--yolo-root", type=Path, default=Path("datasets/yolo"), help="含 train/val/test 的 YOLO 根目录")
    parser.add_argument("--coco-root", type=Path, default=Path("datasets/coco"), help="输出 coco 结构根目录")
    parser.add_argument("--classes-file", type=Path, help="类别名称文件（每行一个类名），可选")
    args = parser.parse_args()

    class_names = load_classes(args.classes_file)

    for split in ["train", "val", "test"]:
        convert_split(split, args.yolo_root, args.coco_root, class_names)


if __name__ == "__main__":
    main()

# 使用示例
# python datasets/utils/yolo_to_coco.py \
#   --yolo-root datasets/yolo \
#   --coco-root datasets/coco \
#   --classes-file classes.txt   # 可选