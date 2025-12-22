#!/usr/bin/env python3
"""
验证 COCO 标注文件的完整性：
- 必要字段存在：info/images/annotations/categories
- ID 唯一性：image_id、annotation_id、category_id
- 引用有效性：annotation 的 image_id/category_id 必须存在
- 文件存在性：images 中的 file_name 在对应 images/ 目录中存在
- 数值合理性：bbox 非负，area >= 0

默认检查 dataset 下的 train/val/test 三个 split，可用 --splits 覆盖。
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Set

REQUIRED_TOP_KEYS = {"info", "images", "annotations", "categories"}

def load_json(path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data, None
    except Exception as e:
        return None, f"读取或解析 JSON 失败: {e}"


def check_unique(ids: List[int], label: str, errors: List[str]):
    seen: Set[int] = set()
    for i in ids:
        if i in seen:
            errors.append(f"{label} ID 重复: {i}")
        seen.add(i)


def validate_file(json_path: Path, images_dir: Path) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warns: List[str] = []

    data, err = load_json(json_path)
    if data is None:
        errors.append(err)
        return errors, warns

    # 顶层字段
    missing = REQUIRED_TOP_KEYS - set(data.keys())
    if missing:
        errors.append(f"缺少顶层字段: {', '.join(sorted(missing))}")
        return errors, warns

    images = data.get("images", [])
    anns = data.get("annotations", [])
    cats = data.get("categories", [])

    # 唯一性检查
    check_unique([img.get("id") for img in images], "image", errors)
    check_unique([ann.get("id") for ann in anns], "annotation", errors)
    check_unique([cat.get("id") for cat in cats], "category", errors)

    image_ids = {img.get("id") for img in images}
    cat_ids = {cat.get("id") for cat in cats}

    # 文件存在性
    for img in images:
        fn = img.get("file_name")
        if fn is None:
            errors.append(f"image 缺少 file_name (id={img.get('id')})")
            continue
        img_path = images_dir / fn
        if not img_path.exists():
            errors.append(f"图像文件不存在: {img_path}")

    # 注释引用与数值
    for ann in anns:
        img_id = ann.get("image_id")
        cat_id = ann.get("category_id")
        if img_id not in image_ids:
            errors.append(f"annotation {ann.get('id')} 引用不存在的 image_id={img_id}")
        if cat_id not in cat_ids:
            errors.append(f"annotation {ann.get('id')} 引用不存在的 category_id={cat_id}")
        bbox = ann.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            errors.append(f"annotation {ann.get('id')} bbox 无效: {bbox}")
        else:
            x, y, w, h = bbox
            if w < 0 or h < 0:
                errors.append(f"annotation {ann.get('id')} bbox 宽高为负: {bbox}")
            if x < 0 or y < 0:
                warns.append(f"annotation {ann.get('id')} bbox 坐标为负: {bbox}")
        area = ann.get("area")
        if area is not None and area < 0:
            errors.append(f"annotation {ann.get('id')} area 为负: {area}")

    return errors, warns


def main():
    parser = argparse.ArgumentParser(description="Validate COCO annotations completeness")
    parser.add_argument("--coco-root", type=Path, default=Path("datasets/coco"), help="COCO 根目录")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="要检查的 splits 列表")
    args = parser.parse_args()

    all_errors = 0
    for split in args.splits:
        json_path = args.coco_root / split / "annotations" / "_annotations.coco.json"
        images_dir = args.coco_root / split / "images"
        print(f"\n[{split}] 检查 {json_path}")
        if not json_path.exists():
            print(f"  ✗ 文件不存在")
            all_errors += 1
            continue
        errs, warns = validate_file(json_path, images_dir)
        for e in errs:
            print(f"  ✗ {e}")
        for w in warns:
            print(f"  ! {w}")
        if not errs:
            print(f"  ✓ 通过（警告 {len(warns)}）")
        else:
            all_errors += len(errs)

    if all_errors:
        print(f"\n完成，但发现 {all_errors} 个错误。")
        sys.exit(1)
    else:
        print("\n全部通过。")


if __name__ == "__main__":
    main()

# 使用示例
# python datasets/utils/validate_annotations.py
# 或指定根目录、子集
# python datasets/utils/validate_annotations.py --coco-root datasets/coco --splits train val
