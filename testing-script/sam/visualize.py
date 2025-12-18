# sam2_pipeline/visualize.py
import cv2
import numpy as np
import supervision as sv
from .common import draw_labels_pil

def visualize_frame(frame_bgr, masks=None, xyxy=None, object_ids=None, id2label=None, font_path="./new_SimHei.ttf"):
    if id2label is None:
        id2label = {}

    if masks is not None and xyxy is None:
        xyxy = sv.mask_to_xyxy(masks=masks)

    if object_ids is None and xyxy is not None:
        object_ids = list(range(1, len(xyxy) + 1))

    detections = None
    if xyxy is not None:
        detections = sv.Detections(
            xyxy=np.array(xyxy),
            mask=masks,
            tracker_id=np.array(object_ids, dtype=int)
        )

    if detections is not None:
        frame_bgr = sv.BoxAnnotator(thickness=2, color_lookup=sv.ColorLookup.TRACK).annotate(frame_bgr, detections)
        labels = [id2label.get(int(i), f"未知{i}") for i in object_ids]
        frame_bgr = draw_labels_pil(frame_bgr, np.array(xyxy), labels, font_path=font_path)

    return frame_bgr
