"""
COCO Segment Loader for SAM2 training.

Loads RLE-encoded segmentation masks from COCO JSON format.
Follows the SA1BSegmentLoader pattern.
"""

import json
from iopath.common.file_io import g_pathmgr

from .vos_segment_loader import LazySegments


class COCOSegmentLoader:
    """
    Segment loader for COCO-format annotations.

    Loads RLE-encoded masks and bounding boxes from COCO JSON files.
    The JSON format expected is:
    {
        "image": {"image_id": int, "file_name": str, "height": int, "width": int, ...},
        "annotations": [
            {
                "id": int,
                "bbox": [x, y, width, height],
                "area": float,
                "segmentation": {"counts": str, "size": [height, width]}
            },
            ...
        ]
    }

    Args:
        annotation_path: Path to COCO JSON annotation file
    """

    def __init__(self, annotation_path):
        # Load COCO JSON
        with g_pathmgr.open(annotation_path, "r") as f:
            coco_data = json.load(f)

        # Extract annotations
        annotations = coco_data.get("annotations", [])

        # Build segments dictionary: object_id -> RLE mask
        self.segments = LazySegments()

        for idx, ann in enumerate(annotations):
            # Skip annotations without segmentation
            if "segmentation" not in ann:
                continue

            # Skip annotations with zero or negative area
            if ann.get("area", 0) <= 0:
                continue

            rle = ann["segmentation"]

            # Ensure RLE has required fields
            if not isinstance(rle, dict) or "counts" not in rle or "size" not in rle:
                continue

            # Add to segments with sequential ID
            # (SAM2 expects object IDs to be 0, 1, 2, ...)
            self.segments[idx] = rle

    def load(self, frame_idx):
        """
        Load segments for a given frame.

        For single-image datasets, frame_idx is always 0.

        Args:
            frame_idx: Frame index (ignored for single-image dataset)

        Returns:
            LazySegments object mapping object_id -> RLE mask
        """
        return self.segments
