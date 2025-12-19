#!/usr/bin/env python3
"""
SAM2图像分割和追踪模块
"""

import sys
import cv2
import numpy as np
import torch
import supervision as sv
import time
import threading
import json
from PIL import Image, ImageDraw, ImageFont

sys.path.append('/home/nosudo/qianyj/rfdetr_ningde/sam2')
from sam2.build_sam import build_sam2_camera_predictor


class SAM2Tracker:
    """SAM2实时追踪器"""
    def __init__(self, sam2_model, class_names, use_bf16=False, smooth_alpha=0.3, enable_trace=True, trace_length=60):
        self.sam2_model = sam2_model
        self.class_names = class_names
        self.obj_id_to_info = {}
        self.initialized = False
        self.use_bf16 = use_bf16
        self.smooth_alpha = smooth_alpha
        self.obj_positions = {}
        self.enable_trace = enable_trace
        self.trace_length = trace_length
        self.frame_idx = 0
        self.trajectories = {}
        self.start_time = time.time()

        self.mask_annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.TRACK)
        self.box_annotator = sv.BoxAnnotator(thickness=2, color_lookup=sv.ColorLookup.TRACK)

        try:
            self.font = ImageFont.truetype("./new_SimHei.ttf", size=20)
        except Exception as e:
            print(f"[WARN] 中文字体加载失败: {e}")
            self.font = ImageFont.load_default()

        self.class_id_to_zh = {
            0: "黄爪",
            1: "白爪",
            2: "出料口",
            3: "滑轨"
        }
        self.realtime_path = None
        self.realtime_fp = None
        self.realtime_lock = threading.Lock()

        if self.enable_trace:
            self.trace_annotator = sv.TraceAnnotator(
                thickness=2,
                trace_length=trace_length,
                color_lookup=sv.ColorLookup.TRACK
            )

    def _draw_labels_pil(self, frame, boxes, labels):
        """
        PIL 绘制中文标签（红底白字）
        frame: BGR(np.ndarray)
        boxes: (N,4) xyxy
        labels: List[str]
        """
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)

        for box, text in zip(boxes, labels):
            x1, y1, x2, y2 = map(int, box)

            l, t, r, b = draw.textbbox((0, 0), text, font=self.font)
            tw, th = (r - l), (b - t)

            x_text = max(0, x1)
            y_text = max(0, y1 - th - 6)

            draw.rectangle(
                [x_text, y_text, x_text + tw + 8, y_text + th + 6],
                fill=(220, 0, 0)
            )

            draw.text(
                (x_text + 4, y_text + 3),
                text,
                font=self.font,
                fill=(255, 255, 255)
            )

        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def export_trajectories_json(self, path: str, extra_meta: dict = None):
        data = {
            "meta": {
                "total_frames_seen": int(self.frame_idx),
                **(extra_meta or {})
            },
            "trajectories": self.trajectories
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def start_realtime_save(self, path: str):
        """开启实时保存：JSONL 追加写入"""
        self.realtime_path = path
        self.realtime_fp = open(path, "a", encoding="utf-8", buffering=1)

    def write_realtime_point(self, obj_id: int, point: dict):
        """写入一条轨迹点（JSONL）"""
        if self.realtime_fp is None:
            return
        rec = {"obj_id": int(obj_id), **point}
        line = json.dumps(rec, ensure_ascii=False)
        with self.realtime_lock:
            self.realtime_fp.write(line + "\n")
            self.realtime_fp.flush()

    def close_realtime_save(self):
        """关闭实时保存文件"""
        if self.realtime_fp is not None:
            with self.realtime_lock:
                try:
                    self.realtime_fp.flush()
                finally:
                    self.realtime_fp.close()
            self.realtime_fp = None

    def _smooth_bbox(self, obj_id, bbox):
        if obj_id not in self.obj_positions:
            self.obj_positions[obj_id] = bbox.copy()
            return bbox
        prev_pos = self.obj_positions[obj_id]
        smoothed = self.smooth_alpha * bbox + (1 - self.smooth_alpha) * prev_pos
        self.obj_positions[obj_id] = smoothed
        return smoothed

    def initialize_with_detections(self, first_frame, detections):
        if self.use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self.sam2_model.load_first_frame(first_frame)
        else:
            self.sam2_model.load_first_frame(first_frame)

        for idx, (bbox, class_id, confidence) in enumerate(
            zip(detections.xyxy, detections.class_id, detections.confidence)
        ):
            obj_id = idx + 1
            box = np.array(bbox, dtype=np.float32)

            if self.use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    self.sam2_model.add_new_prompt(frame_idx=0, obj_id=obj_id, bbox=box)
            else:
                self.sam2_model.add_new_prompt(frame_idx=0, obj_id=obj_id, bbox=box)

            class_name = self.class_id_to_zh.get(
                int(class_id),
                f"未知类别_{class_id}"
                )

            self.obj_id_to_info[obj_id] = {
                'class_id': int(class_id),
                'class_name': class_name,
                'confidence': float(confidence)
            }
            self.trajectories.setdefault(int(obj_id),[])

        self.initialized = True

    def track_frame(self, frame):
        if not self.initialized:
            return frame

        if self.use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_obj_ids, out_mask_logits = self.sam2_model.track(frame)
        else:
            out_obj_ids, out_mask_logits = self.sam2_model.track(frame)

        masks = (out_mask_logits > 0.0).cpu().numpy()
        if masks.ndim == 4:
            masks = masks.squeeze(1)

        xyxy = sv.mask_to_xyxy(masks=masks)

        valid_indices = []
        smoothed_xyxy = []
        valid_masks = []
        valid_obj_ids = []

        for idx, (obj_id, bbox, mask) in enumerate(zip(out_obj_ids, xyxy, masks)):
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            area = width * height

            mask_area = np.sum(mask > 0)

            if area > 100 and mask_area > 100:
                smoothed_bbox = self._smooth_bbox(obj_id, bbox)
                smoothed_xyxy.append(smoothed_bbox)
                valid_masks.append(mask)
                valid_obj_ids.append(obj_id)
                valid_indices.append(idx)

        if len(valid_obj_ids) == 0:
            self.frame_idx+=1
            return frame

        smoothed_xyxy = np.array(smoothed_xyxy)
        valid_masks = np.array(valid_masks)

        detections = sv.Detections(
            xyxy=smoothed_xyxy,
            mask=valid_masks,
            tracker_id=np.array(valid_obj_ids, dtype=int)
        )

        for obj_id, box in zip(valid_obj_ids, smoothed_xyxy):
            x1, y1, x2, y2 = box.tolist()
            cx = float((x1 + x2) / 2.0)
            cy = float((y1 + y2) / 2.0)

            info = self.obj_id_to_info.get(int(obj_id), {})

            pt = {
                "frame": int(self.frame_idx),
                "cx": cx,
                "cy": cy,
                "xyxy": [float(x1), float(y1), float(x2), float(y2)],
                "class_id": info.get("class_id"),
                "class_name": info.get("class_name"),
            }

            self.trajectories.setdefault(int(obj_id), []).append(pt)
            self.write_realtime_point(int(obj_id), pt)

        labels = []
        for obj_id in valid_obj_ids:
            if obj_id in self.obj_id_to_info:
                info = self.obj_id_to_info[obj_id]
                labels.append(f"{info['class_name']} {info['confidence']:.2f}")
            else:
                labels.append(f"Object {obj_id}")

        frame = self.mask_annotator.annotate(frame, detections)
        frame = self.box_annotator.annotate(frame, detections)
        frame = self._draw_labels_pil(frame, smoothed_xyxy, labels)

        if self.enable_trace:
            frame = self.trace_annotator.annotate(frame, detections)
        self.frame_idx+=1
        return frame
