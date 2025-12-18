# sam2_pipeline/inference.py
import os, json
import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm
from .common import draw_labels_pil

def run_video_tracking(
    sam2_model,
    frames_dir,
    bboxes,
    video_info,
    output_video_path,
    traj_json_path,
    id2label=None,
    font_path="./new_SimHei.ttf",
    max_frames=None,
    show_masks=True,
    show_boxes=True,
    show_labels=True,
):
    """
    推理/追踪：SAM2 propagate_in_video
    输出：
      - 标注后视频 output_video_path
      - 轨迹 traj_json_path（按 obj_id 聚合）
    """
    if id2label is None:
        id2label = {}

    trajectories = {int(i + 1): [] for i in range(len(bboxes))}

    inference_state = sam2_model.init_state(
        video_path=frames_dir,
        offload_video_to_cpu=True,
        offload_state_to_cpu=True
    )

    # 第一帧加 box prompt
    for idx, bbox in enumerate(bboxes):
        obj_id = idx + 1
        x1, y1, x2, y2 = bbox
        box_array = np.array([x1, y1, x2, y2], dtype=np.float32)
        sam2_model.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=obj_id,
            box=box_array,
        )

    mask_annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.TRACK) if show_masks else None
    box_annotator = sv.BoxAnnotator(thickness=2, color_lookup=sv.ColorLookup.TRACK) if show_boxes else None

    frames_paths = sorted(sv.list_files_with_extensions(frames_dir, extensions=["jpeg"]))
    total = int(video_info.total_frames)
    if max_frames is not None:
        total = min(total, int(max_frames))

    with sv.VideoSink(output_video_path, video_info=video_info) as sink:
        for frame_idx, object_ids, mask_logits in tqdm(
            sam2_model.propagate_in_video(inference_state),
            total=total,
            desc="推理/追踪"
        ):
            if max_frames is not None and frame_idx >= max_frames:
                break

            frame = cv2.imread(frames_paths[frame_idx])

            masks = (mask_logits > 0.0).cpu().numpy()
            if masks.ndim == 4:
                masks = masks.squeeze(1)

            xyxy = sv.mask_to_xyxy(masks=masks)

            # 记录中心点
            for obj_id, box in zip(object_ids, xyxy):
                obj_id = int(obj_id)
                x1, y1, x2, y2 = box.tolist()
                if np.any(np.isnan([x1, y1, x2, y2])):
                    trajectories.setdefault(obj_id, []).append({"frame": int(frame_idx), "cx": None, "cy": None})
                    continue
                cx = float((x1 + x2) / 2)
                cy = float((y1 + y2) / 2)
                trajectories.setdefault(obj_id, []).append({"frame": int(frame_idx), "cx": cx, "cy": cy})

            detections = sv.Detections(
                xyxy=xyxy,
                mask=masks,
                tracker_id=np.array(object_ids, dtype=int)
            )

            labels = [id2label.get(int(obj_id), f"未知{int(obj_id)}") for obj_id in object_ids]

            if show_masks and mask_annotator:
                frame = mask_annotator.annotate(frame, detections)
            if show_boxes and box_annotator:
                frame = box_annotator.annotate(frame, detections)
            if show_labels:
                frame = draw_labels_pil(
                    frame_bgr=frame,
                    xyxy=xyxy,
                    labels=labels,
                    font_path=font_path,
                    font_size=22
                )

            sink.write_frame(frame)

    # 保存轨迹
    with open(traj_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {"frames_dir": frames_dir, "video_total_frames": int(video_info.total_frames), "trajectories": trajectories},
            f,
            ensure_ascii=False,
            indent=2
        )
