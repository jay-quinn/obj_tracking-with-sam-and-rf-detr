import os
import cv2
import yaml
import random
import argparse
from ultralytics import YOLO

# -------------------------- 1. 辅助函数：绘制追踪框和文本 --------------------------
def draw_tracking_info(image, text, pos, font_scale=0.8, thickness=2):
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_w, text_h = text_size
    x, y = pos

    cv2.rectangle(
        image,
        (x, y - text_h - 5),
        (x + text_w + 5, y),
        (0, 0, 255),
        -1
    )
    cv2.putText(
        image,
        text,
        (x + 2, y - 2),
        font,
        font_scale,
        (255, 255, 255),
        thickness
    )
    return image


def get_unique_color(track_id):
    random.seed(track_id)
    color = (
        random.randint(0, 255),
        random.randint(0, 255),
        random.randint(0, 255),
    )
    if sum(color) < 100:
        color = tuple(min(c + 100, 255) for c in color)
    return color


# -------------------------- 2. 配置ByteTrack追踪器 --------------------------
def create_bytetrack_config(tracker_config_path):
    tracker_config = {
        "tracker_type": "bytetrack",
        "track_high_thresh": 0.4,
        "track_low_thresh": 0.1,
        "new_track_thresh": 0.85,
        "track_buffer": 500000,
        "match_thresh": 0.7,
        "fuse_score": True
    }

    with open(tracker_config_path, "w") as f:
        yaml.dump(tracker_config, f)

    return tracker_config_path


# -------------------------- 3. 核心：视频追踪 --------------------------
def track_video(model, args):
    cap = cv2.VideoCapture(args.input_video)

    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频文件：{args.input_video}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"视频信息：{frame_width}x{frame_height}, FPS={fps}, 总帧数={total_frames}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        args.output_video,
        fourcc,
        fps,
        (frame_width, frame_height)
    )

    frame_count = 0
    print("开始追踪视频...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        results = model.track(
            source=frame,
            persist=True,
            conf=args.conf,
            iou=args.iou,
            tracker=args.tracker_config,
            show=False
        )

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            conf_scores = results[0].boxes.conf.cpu().tolist()
            class_ids = results[0].boxes.cls.int().cpu().tolist()
            class_names = [results[0].names[c] for c in class_ids]

            for box, track_id, conf, cls_name in zip(
                boxes, track_ids, conf_scores, class_names
            ):
                x1, y1, x2, y2 = map(int, box)
                color = get_unique_color(track_id)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                text = f"ID:{track_id} | {cls_name} | {conf:.2f}"
                frame = draw_tracking_info(frame, text, (x1, y1 - 10))

        progress_text = f"Frame: {frame_count}/{total_frames}"
        frame = draw_tracking_info(frame, progress_text, (10, 30), font_scale=0.7)

        video_writer.write(frame)
        print(f"已处理 {frame_count}/{total_frames}", end="\r")

    cap.release()
    video_writer.release()
    print(f"\n追踪完成！输出视频：{args.output_video}")


# -------------------------- 4. 主函数 --------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="YOLO + ByteTrack 视频追踪")

    parser.add_argument(
        "--input-video",
        type=str,
        required=True,
        help="输入视频路径"
    )
    parser.add_argument(
        "--output-video",
        type=str,
        required=True,
        help="输出视频路径"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="训练好的 YOLO 模型路径 (.pt)"
    )
    parser.add_argument(
        "--tracker-config",
        type=str,
        default="bytetrack_custom.yaml",
        help="ByteTrack 配置文件路径"
    )

    # 可选调参
    parser.add_argument("--conf", type=float, default=0.5, help="检测置信度阈值")
    parser.add_argument("--iou", type=float, default=0.7, help="IOU 阈值")

    return parser.parse_args()


def main():
    args = parse_args()

    print(f"加载模型：{args.model_path}")
    model = YOLO(args.model_path)
    print(f"模型类别：{model.names}")

    args.tracker_config = create_bytetrack_config(args.tracker_config)
    print(f"使用 ByteTrack 配置：{args.tracker_config}")

    track_video(model, args)


if __name__ == "__main__":
    main()
