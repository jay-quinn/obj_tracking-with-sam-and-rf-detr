#!/usr/bin/env python3
"""
RF-DETR/YOLO + SAM2 追踪 - 直接保存视频版本
绕过RTSP推流，直接用OpenCV保存视频文件
"""

import argparse
import os
import sys
import cv2
import numpy as np
import torch
import supervision as sv
import time
import threading
from queue import Queue
from collections import deque

# YOLO 导入
from ultralytics import YOLO


class VideoStabilizer:
    """实时视频防抖器 - 基于光流和EMA平滑"""

    def __init__(self, smooth_alpha=0.3):
        """
        Args:
            smooth_alpha: 平滑系数 (0-1)，越小越平滑但延迟越大
        """
        self.smooth_alpha = smooth_alpha
        self.prev_gray = None
        self.smoothed_transform = np.eye(3, dtype=np.float32)
        self.initialized = False

    def stabilize(self, frame):
        """
        对单帧进行防抖处理

        Args:
            frame: 输入帧 (BGR格式)

        Returns:
            stabilized_frame: 防抖后的帧
        """
        h, w = frame.shape[:2]
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if not self.initialized:
            self.prev_gray = curr_gray
            self.initialized = True
            return frame

        # 提取特征点（优化：减少特征点数量以提升速度）
        prev_pts = cv2.goodFeaturesToTrack(
            self.prev_gray,
            maxCorners=100,  # 从200减少到100
            qualityLevel=0.02,  # 提高质量阈值
            minDistance=40,  # 增加最小距离
            blockSize=3
        )

        if prev_pts is None or len(prev_pts) < 10:
            # 特征点不足，返回原帧
            self.prev_gray = curr_gray
            return frame

        # 计算光流
        curr_pts, status, err = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, curr_gray, prev_pts, None
        )

        # 筛选有效点
        idx = np.where(status == 1)[0]
        if len(idx) < 10:
            self.prev_gray = curr_gray
            return frame

        prev_pts_good = prev_pts[idx]
        curr_pts_good = curr_pts[idx]

        # 估计仿射变换矩阵
        m_affine, inliers = cv2.estimateAffine2D(prev_pts_good, curr_pts_good)

        if m_affine is None:
            self.prev_gray = curr_gray
            return frame

        # 转换为3x3矩阵
        m_3x3 = np.eye(3, dtype=np.float32)
        m_3x3[0:2, :] = m_affine

        # EMA平滑：smoothed = alpha * current + (1-alpha) * previous
        self.smoothed_transform = (
            self.smooth_alpha * m_3x3 +
            (1 - self.smooth_alpha) * self.smoothed_transform
        )

        # 计算稳定变换
        try:
            m_inv = np.linalg.inv(m_3x3)
            stabilizing_transform = m_inv @ self.smoothed_transform
            M_2x3 = stabilizing_transform[0:2, :]
        except np.linalg.LinAlgError:
            # 矩阵不可逆，返回原帧
            self.prev_gray = curr_gray
            return frame

        # 应用变换
        stabilized = cv2.warpAffine(frame, M_2x3, (w, h))

        # 边界修复（轻微放大以去除黑边）
        scale = 1.02
        T = cv2.getRotationMatrix2D((w/2, h/2), 0, scale)
        stabilized = cv2.warpAffine(stabilized, T, (w, h))

        self.prev_gray = curr_gray
        return stabilized

    def reset(self):
        """重置防抖器状态"""
        self.prev_gray = None
        self.smoothed_transform = np.eye(3, dtype=np.float32)
        self.initialized = False


class RTSPReader:
    """RTSP流读取器 - 独立线程保持最新帧"""

    def __init__(self, rtsp_url):
        self.cap = cv2.VideoCapture(rtsp_url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame = None
        self.ret = False
        self.running = True
        self.lock = threading.Lock()

        # 启动读取线程
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()

    def _read_loop(self):
        """持续读取，保持最新帧"""
        while self.running:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret = ret
                self.frame = frame

    def read(self):
        """获取最新帧"""
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None

    def get(self, prop):
        return self.cap.get(prop)

    def release(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()

# SAM2 导入
sys.path.append('/home/nosudo/qianyj/rfdetr_ningde/sam2')
from sam2.build_sam import build_sam2_camera_predictor


class SAM2Tracker:
    """SAM2实时追踪器（带位置平滑）"""

    def __init__(self, sam2_model, class_names, use_bf16=False, enable_trace=False, trace_length=30, smooth_alpha=0.3):
        self.sam2_model = sam2_model
        self.class_names = class_names
        self.obj_id_to_info = {}
        self.initialized = False
        self.use_bf16 = use_bf16
        self.enable_trace = enable_trace
        self.trace_length = trace_length
        self.smooth_alpha = smooth_alpha  # EMA平滑系数，越小越平滑

        # 存储每个对象的历史位置（用于平滑）
        self.obj_positions = {}  # {obj_id: [x1, y1, x2, y2]}

        self.mask_annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.TRACK)
        self.box_annotator = sv.BoxAnnotator(thickness=2, color_lookup=sv.ColorLookup.TRACK)
        self.label_annotator = sv.LabelAnnotator(
            text_scale=0.5,
            text_padding=5,
            color_lookup=sv.ColorLookup.TRACK
        )

        # 添加轨迹annotator
        if self.enable_trace:
            self.trace_annotator = sv.TraceAnnotator(
                thickness=2,
                trace_length=trace_length,
                color_lookup=sv.ColorLookup.TRACK
            )

    def _smooth_bbox(self, obj_id, bbox):
        """使用指数加权移动平均平滑bbox位置"""
        if obj_id not in self.obj_positions:
            # 首次出现，直接保存
            self.obj_positions[obj_id] = bbox.copy()
            return bbox

        # EMA: new_pos = alpha * current + (1 - alpha) * prev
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
                    _, out_obj_ids, out_mask_logits = self.sam2_model.add_new_prompt(
                        frame_idx=0,
                        obj_id=obj_id,
                        bbox=box,
                    )
            else:
                _, out_obj_ids, out_mask_logits = self.sam2_model.add_new_prompt(
                    frame_idx=0,
                    obj_id=obj_id,
                    bbox=box,
                )

            class_name = (self.class_names[class_id]
                         if class_id < len(self.class_names)
                         else f"class_{class_id}")
            print(f"  - 目标 {obj_id}: {class_name} (置信度: {confidence:.3f})")

            self.obj_id_to_info[obj_id] = {
                'class_id': int(class_id),
                'class_name': class_name,
                'confidence': float(confidence)
            }

        self.initialized = True

    def track_frame(self, frame):
        if not self.initialized:
            return frame

        # 使用bfloat16加速
        if self.use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_obj_ids, out_mask_logits = self.sam2_model.track(frame)
        else:
            out_obj_ids, out_mask_logits = self.sam2_model.track(frame)

        masks = (out_mask_logits > 0.0).cpu().numpy()
        if masks.ndim == 4:
            masks = masks.squeeze(1)

        xyxy = sv.mask_to_xyxy(masks=masks)

        # 对每个bbox进行平滑处理
        smoothed_xyxy = []
        for i, (obj_id, bbox) in enumerate(zip(out_obj_ids, xyxy)):
            smoothed_bbox = self._smooth_bbox(obj_id, bbox)
            smoothed_xyxy.append(smoothed_bbox)
        smoothed_xyxy = np.array(smoothed_xyxy)

        detections = sv.Detections(
            xyxy=smoothed_xyxy,
            mask=masks,
            tracker_id=np.array(out_obj_ids, dtype=int)
        )

        labels = []
        for obj_id in out_obj_ids:
            if obj_id in self.obj_id_to_info:
                info = self.obj_id_to_info[obj_id]
                labels.append(f"{info['class_name']} {info['confidence']:.2f}")
            else:
                labels.append(f"Object {obj_id}")

        # 绘制masks、boxes和labels
        frame = self.mask_annotator.annotate(frame, detections)
        frame = self.box_annotator.annotate(frame, detections)
        frame = self.label_annotator.annotate(frame, detections, labels=labels)

        # 绘制轨迹
        if self.enable_trace:
            frame = self.trace_annotator.annotate(frame, detections)

        return frame


def load_class_names(data_yaml_path):
    import yaml
    with open(data_yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    return data.get('names', [])


def main():
    parser = argparse.ArgumentParser(description='RF-DETR/YOLO + SAM2 追踪 - 直接保存视频')
    parser.add_argument('--yolo-weights', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/arm_detect_model_1201_16/weights/best.pt')
    parser.add_argument('--data-yaml', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/dataset_split_new/data.yaml')
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--sam2-checkpoint', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/sam2_logs/coco_finetune/checkpoints/checkpoint_40.pt')
    parser.add_argument('--sam2-config', type=str, default='sam2_hiera_s.yaml')
    parser.add_argument('--input', type=str, required=True, help='输入视频或RTSP流')
    parser.add_argument('--output', type=str, required=True, help='输出视频文件路径 (.mp4)')
    parser.add_argument('--max-frames', type=int, default=300)
    parser.add_argument('--output-fps', type=float, default=3.0, help='输出视频帧率（匹配SAM2处理速度）')
    parser.add_argument('--resize', type=int, default=0, help='缩放输入分辨率(例如720表示缩放到720p)，0表示不缩放')
    parser.add_argument('--compile', action='store_true', help='启用torch.compile加速（首次运行会编译几分钟）')
    parser.add_argument('--bf16', action='store_true', help='启用bfloat16精度加速')
    parser.add_argument('--enable-trace', action='store_true', help='启用轨迹可视化')
    parser.add_argument('--trace-length', type=int, default=30, help='轨迹长度（帧数）')
    parser.add_argument('--smooth-alpha', type=float, default=0.3, help='位置平滑系数(0-1)，越小越平滑，0表示禁用')
    parser.add_argument('--enable-stabilization', action='store_true', help='启用视频防抖')
    parser.add_argument('--stab-alpha', type=float, default=0.3, help='防抖平滑系数(0-1)，越小越平滑')

    args = parser.parse_args()

    print("=" * 60)
    print("YOLO + SAM2 追踪 - 直接保存视频")
    print("=" * 60)
    print(f"输入: {args.input}")
    print(f"输出: {args.output}")
    print(f"最大帧数: {args.max_frames}")
    print(f"输出帧率: {args.output_fps} FPS")

    # 使用VideoCapture读取（顺序读取，不跳帧）
    is_rtsp = args.input.startswith('rtsp://')
    cap = cv2.VideoCapture(args.input)

    if not cap.isOpened():
        print(f"错误: 无法打开输入: {args.input}")
        return

    # 设置较小的缓冲区以减少延迟
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)

    if is_rtsp:
        print("使用RTSP流模式（顺序读取所有帧）")
    else:
        print("使用视频文件模式")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    input_fps = cap.get(cv2.CAP_PROP_FPS)
    if input_fps <= 0:
        input_fps = 25.0

    # 计算resize后的分辨率
    if args.resize > 0:
        scale = args.resize / height
        proc_width = int(width * scale)
        proc_height = args.resize
        print(f"原始分辨率: {width}x{height}")
        print(f"处理分辨率: {proc_width}x{proc_height}")
    else:
        proc_width, proc_height = width, height
        print(f"分辨率: {width}x{height}")

    # 输出帧率使用SAM2处理速度
    output_fps = args.output_fps
    print(f"输入帧率: {input_fps}, 输出帧率: {output_fps}")

    # 加载模型
    class_names = load_class_names(args.data_yaml)
    print(f"类别: {class_names}")

    print("加载 YOLO...")
    yolo_model = YOLO(args.yolo_weights)
    print("加载 SAM2...")

    # 构建hydra覆盖参数
    hydra_overrides = []
    if args.resize > 0 and args.resize <= 720:
        hydra_overrides.append("++model.image_size=512")
    if args.compile:
        hydra_overrides.append("++model.compile_image_encoder=True")

    sam2_model = build_sam2_camera_predictor(
        args.sam2_config,
        args.sam2_checkpoint,
        hydra_overrides_extra=hydra_overrides
    )

    # 启用torch.compile加速
    if args.compile:
        print("编译SAM2模型（首次可能需要几分钟）...")
        sam2_model.image_encoder = torch.compile(
            sam2_model.image_encoder,
            mode="max-autotune",
            fullgraph=True,
            dynamic=False
        )

    tracker = SAM2Tracker(
        sam2_model,
        class_names,
        use_bf16=args.bf16,
        enable_trace=args.enable_trace,
        trace_length=args.trace_length,
        smooth_alpha=args.smooth_alpha
    )
    print(f"模型加载完成 (image_size: {sam2_model.image_size}, compile: {args.compile}, bf16: {args.bf16}, trace: {args.enable_trace}, smooth: {args.smooth_alpha})")

    # 创建视频防抖器
    stabilizer = None
    if args.enable_stabilization:
        stabilizer = VideoStabilizer(smooth_alpha=args.stab_alpha)
        print(f"视频防抖已启用 (stab_alpha: {args.stab_alpha})")

    # 创建视频写入器 - 使用 mp4v 编码
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, output_fps, (proc_width, proc_height))

    if not out.isOpened():
        print("错误: 无法创建输出视频")
        return

    print(f"\n开始处理...")
    frame_count = 0
    detection_done = False
    start_time = time.time()

    try:
        while frame_count < args.max_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("读取帧失败或视频结束")
                break

            frame_count += 1

            # 如果需要，缩放帧
            if args.resize > 0:
                frame = cv2.resize(frame, (proc_width, proc_height))

            # 应用视频防抖
            if stabilizer is not None:
                frame = stabilizer.stabilize(frame)

            # 第一帧检测
            if not detection_done:
                print(f"\n检测第一帧目标...")
                yolo_results = yolo_model(frame, conf=args.threshold, verbose=False)[0]
                detections = sv.Detections.from_ultralytics(yolo_results)

                num_det = len(detections)
                print(f"检测到 {num_det} 个目标")

                if num_det > 0:
                    tracker.initialize_with_detections(frame, detections)
                detection_done = True

            # SAM2 追踪
            if tracker.initialized:
                frame = tracker.track_frame(frame)

            # 写入视频
            out.write(frame)

            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                current_fps = frame_count / elapsed
                print(f"已处理 {frame_count} 帧 | {current_fps:.2f} FPS")

    except KeyboardInterrupt:
        print("\n用户中断")

    finally:
        cap.release()
        out.release()

        elapsed = time.time() - start_time
        avg_fps = frame_count / elapsed if elapsed > 0 else 0

        print(f"\n处理完成")
        print(f"  - 总帧数: {frame_count}")
        print(f"  - 耗时: {elapsed:.2f} 秒")
        print(f"  - 平均FPS: {avg_fps:.2f}")
        print(f"  - 输出: {args.output}")


if __name__ == '__main__':
    main()
