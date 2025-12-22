#!/usr/bin/env python3
"""
可视化 COCO 标注（bbox）以检查质量。

默认读取 datasets/coco/<split>/annotations/_annotations.coco.json
和对应的 images/ 目录，绘制后输出到 output 目录。
"""

import argparse
import json
from pathlib import Path

import cv2
from tqdm import tqdm


def load_coco(json_path: Path):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    images = {img["id"]: img for img in data.get("images", [])}
    cats = {cat["id"]: cat.get("name", f"class_{cat['id']}") for cat in data.get("categories", [])}
    anns = data.get("annotations", [])
    per_image = {}
    for ann in anns:
        img_id = ann["image_id"]
        per_image.setdefault(img_id, []).append(ann)
    return images, cats, per_image


def visualize_split(coco_root: Path, split: str, output_dir: Path, draw_text: bool = True):
    ann_path = coco_root / split / "annotations" / "_annotations.coco.json"
    img_root = coco_root / split / "images"
    if not ann_path.exists() or not img_root.exists():
        print(f"[{split}] 未找到标注或图像目录，跳过")
        return

    images, cats, per_image = load_coco(ann_path)

    for img_id, img_info in tqdm(images.items(), desc=f"{split}"):
        rel_path = Path(img_info["file_name"])
        img_path = img_root / rel_path
        if not img_path.exists():
            print(f"  跳过，图像不存在: {img_path}")
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  跳过，无法读取: {img_path}")
            continue

        anns = per_image.get(img_id, [])
        for ann in anns:
            x, y, w, h = ann["bbox"]
            x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
            cat_name = cats.get(ann["category_id"], str(ann["category_id"]))
            color = (0, 255, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            if draw_text:
                cv2.putText(img, cat_name, (x1, max(0, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        out_path = output_dir / split / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)

    print(f"[{split}] 完成，可视化输出到: {output_dir / split}")


def main():
    parser = argparse.ArgumentParser(description="Visualize COCO annotations")
    parser.add_argument("--coco-root", type=Path, default=Path("datasets/coco"),
                        help="COCO 根目录（含 train/val/test）")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                        help="要可视化的子集列表")
    parser.add_argument("--output", type=Path, default=Path("viz_output"),
                        help="可视化结果输出目录")
    parser.add_argument("--no-text", action="store_true", help="不绘制类别名称")
    args = parser.parse_args()

    for split in args.splits:
        visualize_split(args.coco_root, split, args.output, draw_text=not args.no_text)

    print(f"全部完成，结果在 {args.output}")


if __name__ == "__main__":
    main()


# 使用示例
# python datasets/utils/visualize_annotations.py \
#   --coco-root datasets/coco \
#   --splits train val \
#   --output datasets/coco/viz_output
# 如不需要类别文字，加 --no-text
