import argparse
import cv2
from pathlib import Path


def split_video_to_frames(video_path: Path, output_dir: Path, fps: float = 1.0) -> int:
    """
    将视频按指定帧率分割成图像帧。

    Args:
        video_path: 输入视频路径
        output_dir: 帧输出目录
        fps: 每秒提取的帧数

    Returns:
        提取的帧总数
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frame_interval = int(max(1, round(src_fps / fps))) if src_fps > 0 else 1

    count = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if count % frame_interval == 0:
            out_name = f"frame_{saved:06d}.jpg"
            cv2.imwrite(str(output_dir / out_name), frame)
            saved += 1
        count += 1

    cap.release()
    return saved


def main():
    parser = argparse.ArgumentParser(description="Split videos into frames at a specified FPS")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="指定要处理的单个视频文件；未指定时遍历输入目录",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data-pre-process/original_video"),
        help="包含待处理视频的目录（当未指定 --input 时使用）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data-pre-process/images"),
        help="帧输出目录",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="每秒提取的帧数 (默认 1)",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.input:
        # 单个视频文件
        if not args.input.exists():
            print(f"未找到指定视频: {args.input}")
            return
        videos = [args.input]
    else:
        # 遍历目录
        videos = sorted([p for p in args.input_dir.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}])
        if not videos:
            print(f"在 {args.input_dir} 中未找到视频文件")
            return

    for video in videos:
        target_dir = args.output_dir / video.stem
        target_dir.mkdir(parents=True, exist_ok=True)
        print(f"处理 {video} -> {target_dir} (fps={args.fps})")
        total = split_video_to_frames(video, target_dir, fps=args.fps)
        print(f"  提取帧数: {total}")
    print("完成。")


if __name__ == "__main__":
    main()

# 使用示例
# 指定单个视频：python data-pre-process/data_split/split_video_to_frame.py --input data-pre-process/original_video/ningde_example.mp4 --fps 2
# 遍历目录：python data-pre-process/data_split/split_video_to_frame.py --fps 2