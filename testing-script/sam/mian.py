# sam2_pipeline/main.py
import argparse, tempfile, shutil
from pathlib import Path

from sam2.build_sam import build_sam2_video_predictor
from .common import extract_video_frames, load_bboxes_from_coco
from .inference import run_video_tracking
from .analysis import analyze_trajectory_json

def main():
    parser = argparse.ArgumentParser("sam2 pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_infer = sub.add_parser("infer")
    p_infer.add_argument("--input", required=True)
    p_infer.add_argument("--output", required=True)
    p_infer.add_argument("--coco-json", required=True)
    p_infer.add_argument("--sam2-checkpoint", required=True)
    p_infer.add_argument("--sam2-config", default="sam2_hiera_s.yaml")
    p_infer.add_argument("--font", default="./new_SimHei.ttf")
    p_infer.add_argument("--max-frames", type=int, default=None)

    p_an = sub.add_parser("analyze")
    p_an.add_argument("--traj-json", required=True)

    args = parser.parse_args()

    if args.cmd == "infer":
        frames_dir = tempfile.mkdtemp(prefix="sam2_frames_")
        try:
            video_info, _ = extract_video_frames(args.input, frames_dir)
            bboxes, _ = load_bboxes_from_coco(args.coco_json, frame_idx=0)

            sam2_model = build_sam2_video_predictor(args.sam2_config, args.sam2_checkpoint)

            out_path = Path(args.output)
            traj_path = out_path.with_suffix(".traj.json")

            id2label = {1: "黄爪", 2: "白爪", 3: "出口", 4: "轨道"}  # 按 obj_id 映射

            run_video_tracking(
                sam2_model=sam2_model,
                frames_dir=frames_dir,
                bboxes=bboxes,
                video_info=video_info,
                output_video_path=str(out_path),
                traj_json_path=str(traj_path),
                id2label=id2label,
                font_path=args.font,
                max_frames=args.max_frames
            )
            print(f"[OK] video: {out_path}")
            print(f"[OK] traj : {traj_path}")

        finally:
            shutil.rmtree(frames_dir, ignore_errors=True)

    elif args.cmd == "analyze":
        rep = analyze_trajectory_json(args.traj_json)
        for k, v in rep.items():
            print(k, v)

if __name__ == "__main__":
    main()
