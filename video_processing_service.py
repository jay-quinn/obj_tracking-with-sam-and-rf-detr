#!/usr/bin/env python3
"""

yolo + SAM2 + 防抖算法 视频流处理服务
支持RTSP流输入，可配置分辨率(720p/1080p)
"""

import argparse
import sys
import cv2
import numpy as np
import torch
import supervision as sv
import time
import threading
from queue import Queue
from flask import Flask, Response, request, jsonify
from ultralytics import YOLO

sys.path.append('/home/nosudo/qianyj/rfdetr_ningde/sam2')
from sam2.build_sam import build_sam2_camera_predictor


class VideoStabilizer:
    """实时视频防抖器"""
    def __init__(self, smooth_alpha=0.3):
        self.smooth_alpha = smooth_alpha
        self.prev_gray = None
        self.smoothed_transform = np.eye(3, dtype=np.float32)
        self.initialized = False

    def stabilize(self, frame):
        h, w = frame.shape[:2]
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if not self.initialized:
            self.prev_gray = curr_gray
            self.initialized = True
            return frame

        prev_pts = cv2.goodFeaturesToTrack(
            self.prev_gray, maxCorners=100, qualityLevel=0.02,
            minDistance=40, blockSize=3
        )

        if prev_pts is None or len(prev_pts) < 10:
            self.prev_gray = curr_gray
            return frame

        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, curr_gray, prev_pts, None
        )

        idx = np.where(status == 1)[0]
        if len(idx) < 10:
            self.prev_gray = curr_gray
            return frame

        m_affine, _ = cv2.estimateAffine2D(prev_pts[idx], curr_pts[idx])
        if m_affine is None:
            self.prev_gray = curr_gray
            return frame

        m_3x3 = np.eye(3, dtype=np.float32)
        m_3x3[0:2, :] = m_affine

        self.smoothed_transform = (
            self.smooth_alpha * m_3x3 +
            (1 - self.smooth_alpha) * self.smoothed_transform
        )

        try:
            m_inv = np.linalg.inv(m_3x3)
            stabilizing_transform = m_inv @ self.smoothed_transform
            M_2x3 = stabilizing_transform[0:2, :]
        except np.linalg.LinAlgError:
            self.prev_gray = curr_gray
            return frame

        stabilized = cv2.warpAffine(frame, M_2x3, (w, h))
        scale = 1.02
        T = cv2.getRotationMatrix2D((w/2, h/2), 0, scale)
        stabilized = cv2.warpAffine(stabilized, T, (w, h))

        self.prev_gray = curr_gray
        return stabilized

    def reset(self):
        self.prev_gray = None
        self.smoothed_transform = np.eye(3, dtype=np.float32)
        self.initialized = False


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

        self.mask_annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.TRACK)
        self.box_annotator = sv.BoxAnnotator(thickness=2, color_lookup=sv.ColorLookup.TRACK)
        self.label_annotator = sv.LabelAnnotator(
            text_scale=0.5, text_padding=5, color_lookup=sv.ColorLookup.TRACK
        )

        # 添加轨迹annotator
        if self.enable_trace:
            self.trace_annotator = sv.TraceAnnotator(
                thickness=2,
                trace_length=trace_length,
                color_lookup=sv.ColorLookup.TRACK
            )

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

            class_name = (self.class_names[class_id]
                         if class_id < len(self.class_names)
                         else f"class_{class_id}")

            self.obj_id_to_info[obj_id] = {
                'class_id': int(class_id),
                'class_name': class_name,
                'confidence': float(confidence)
            }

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

        # 过滤有效检测
        valid_indices = []
        smoothed_xyxy = []
        valid_masks = []
        valid_obj_ids = []

        for idx, (obj_id, bbox, mask) in enumerate(zip(out_obj_ids, xyxy, masks)):
            # 检查bbox是否有效 (面积 > 100像素)
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            area = width * height

            # 检查mask是否有效 (至少100个像素)
            mask_area = np.sum(mask > 0)

            if area > 100 and mask_area > 100:
                smoothed_bbox = self._smooth_bbox(obj_id, bbox)
                smoothed_xyxy.append(smoothed_bbox)
                valid_masks.append(mask)
                valid_obj_ids.append(obj_id)
                valid_indices.append(idx)

        if len(valid_obj_ids) == 0:
            return frame

        smoothed_xyxy = np.array(smoothed_xyxy)
        valid_masks = np.array(valid_masks)

        detections = sv.Detections(
            xyxy=smoothed_xyxy,
            mask=valid_masks,
            tracker_id=np.array(valid_obj_ids, dtype=int)
        )

        labels = []
        for obj_id in valid_obj_ids:
            if obj_id in self.obj_id_to_info:
                info = self.obj_id_to_info[obj_id]
                labels.append(f"{info['class_name']} {info['confidence']:.2f}")
            else:
                labels.append(f"Object {obj_id}")

        frame = self.mask_annotator.annotate(frame, detections)
        frame = self.box_annotator.annotate(frame, detections)
        frame = self.label_annotator.annotate(frame, detections, labels=labels)

        # 绘制轨迹
        if self.enable_trace:
            frame = self.trace_annotator.annotate(frame, detections)

        return frame


class VideoProcessingService:
    """视频处理服务"""
    def __init__(self, yolo_model, sam2_model, class_names, config):
        self.yolo_model = yolo_model
        self.sam2_model = sam2_model
        self.class_names = class_names
        self.config = config

        self.tracker = None
        self.stabilizer = None
        self.cap = None
        self.running = False
        self.read_queue = Queue(maxsize=10)  # 读取队列
        self.frame_queue = Queue(maxsize=30)  # 输出队列

    def start_stream(self, rtsp_url, resolution='720p', enable_stabilization=True):
        """启动视频流处理"""
        if self.running:
            return False, "Service already running"

        self.cap = cv2.VideoCapture(rtsp_url)
        if not self.cap.isOpened():
            return False, f"Cannot open stream: {rtsp_url}"

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)

        # 设置分辨率
        if resolution == '720p':
            self.proc_height = 720
        elif resolution == '1080p':
            self.proc_height = 1080
        else:
            self.proc_height = 720

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale = self.proc_height / height
        self.proc_width = int(width * scale)

        # 初始化tracker和stabilizer
        self.tracker = SAM2Tracker(
            self.sam2_model, self.class_names,
            use_bf16=self.config['bf16'],
            smooth_alpha=self.config['smooth_alpha'],
            enable_trace=self.config.get('enable_trace', True),
            trace_length=self.config.get('trace_length', 60)
        )

        if enable_stabilization:
            self.stabilizer = VideoStabilizer(smooth_alpha=self.config['stab_alpha'])
        else:
            self.stabilizer = None

        self.running = True
        threading.Thread(target=self._read_loop, daemon=True).start()
        threading.Thread(target=self._process_loop, daemon=True).start()
        print(f"[启动] 读取和处理线程已启动，分辨率: {self.proc_width}x{self.proc_height}", flush=True)

        return True, f"Stream started: {self.proc_width}x{self.proc_height}"

    def _read_loop(self):
        """读取循环 - 专门负责快速读取RTSP帧"""
        print("[读取] 进入读取循环", flush=True)
        read_count = 0
        start_time = time.time()
        last_print_time = start_time

        while self.running:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                break

            read_count += 1

            # 缩放
            frame = cv2.resize(frame, (self.proc_width, self.proc_height))

            # 如果队列满了，丢弃最旧的帧
            if self.read_queue.full():
                try:
                    self.read_queue.get_nowait()
                except:
                    pass

            self.read_queue.put(frame)

            # 每5秒打印读取统计
            current_time = time.time()
            if current_time - last_print_time >= 5.0:
                elapsed = current_time - start_time
                read_fps = read_count / elapsed
                queue_size = self.read_queue.qsize()
                print(f"[读取] 已读取 {read_count} 帧 | FPS: {read_fps:.2f} | 读取队列: {queue_size}/10", flush=True)
                last_print_time = current_time

        print("[读取] 退出读取循环", flush=True)

    def _process_loop(self):
        """处理循环 - 从读取队列获取帧并处理"""
        print("[处理] 进入处理循环", flush=True)
        detection_done = False
        frame_count = 0
        start_time = time.time()
        last_print_time = start_time

        # 计时统计
        time_stab = 0
        time_sam2 = 0
        time_encode = 0

        print("[处理] 开始处理帧", flush=True)
        while self.running:
            try:
                # 从读取队列获取帧
                frame = self.read_queue.get(timeout=1.0)
            except:
                continue

            # 防抖
            if self.stabilizer is not None:
                t0 = time.time()
                frame = self.stabilizer.stabilize(frame)
                time_stab += time.time() - t0

            # 第一帧检测
            if not detection_done:
                yolo_results = self.yolo_model(frame, conf=self.config['threshold'], verbose=False)[0]
                detections = sv.Detections.from_ultralytics(yolo_results)
                if len(detections) > 0:
                    self.tracker.initialize_with_detections(frame, detections)
                detection_done = True

            # SAM2追踪
            if self.tracker.initialized:
                t0 = time.time()
                frame = self.tracker.track_frame(frame)
                time_sam2 += time.time() - t0

            # 编码为JPEG
            t0 = time.time()
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
            time_encode += time.time() - t0

            if not self.frame_queue.full():
                self.frame_queue.put(buffer.tobytes())

            # FPS统计
            frame_count += 1
            current_time = time.time()
            if current_time - last_print_time >= 5.0:
                elapsed = current_time - start_time
                fps = frame_count / elapsed
                read_queue_size = self.read_queue.qsize()
                output_queue_size = self.frame_queue.qsize()

                # 计算平均耗时
                avg_stab = (time_stab / frame_count * 1000) if frame_count > 0 else 0
                avg_sam2 = (time_sam2 / frame_count * 1000) if frame_count > 0 else 0
                avg_encode = (time_encode / frame_count * 1000) if frame_count > 0 else 0

                print(f"[处理] 已处理 {frame_count} 帧 | FPS: {fps:.2f} | 读取队列: {read_queue_size}/10 | 输出队列: {output_queue_size}/30", flush=True)
                print(f"[耗时] 防抖: {avg_stab:.1f}ms | SAM2: {avg_sam2:.1f}ms | 编码: {avg_encode:.1f}ms", flush=True)
                last_print_time = current_time

        print("[处理] 退出处理循环", flush=True)

    def get_frame(self):
        """获取处理后的帧"""
        if not self.frame_queue.empty():
            return self.frame_queue.get()
        return None

    def stop_stream(self):
        """停止流处理"""
        self.running = False
        if self.cap:
            self.cap.release()
        return True, "Stream stopped"


# Flask应用
app = Flask(__name__)
service = None


@app.route('/start', methods=['POST'])
def start_stream():
    """启动视频流处理
    POST /start
    {
        "rtsp_url": "rtsp://127.0.0.1:8554/live",
        "resolution": "720p",  // 或 "1080p"
        "enable_stabilization": true
    }
    """
    data = request.json
    rtsp_url = data.get('rtsp_url')
    resolution = data.get('resolution', '720p')
    enable_stabilization = data.get('enable_stabilization', True)

    if not rtsp_url:
        return jsonify({'success': False, 'message': 'rtsp_url required'}), 400

    success, message = service.start_stream(rtsp_url, resolution, enable_stabilization)
    return jsonify({'success': success, 'message': message})


@app.route('/stop', methods=['POST'])
def stop_stream():
    """停止视频流处理"""
    success, message = service.stop_stream()
    return jsonify({'success': success, 'message': message})


@app.route('/video_feed')
def video_feed():
    """视频流输出"""
    def generate():
        target_fps = 9.0  # 目标输出帧率
        frame_interval = 1.0 / target_fps  # 每帧间隔时间
        last_frame_time = time.time()

        while True:
            frame = service.get_frame()
            if frame is not None:
                # 控制帧率,确保均匀输出
                current_time = time.time()
                elapsed = current_time - last_frame_time

                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)

                last_frame_time = time.time()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            else:
                time.sleep(0.01)

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/health')
def health():
    """健康检查"""
    return jsonify({'status': 'ok', 'running': service.running if service else False})


def load_class_names(data_yaml_path):
    import yaml
    with open(data_yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    return data.get('names', [])


def main():
    parser = argparse.ArgumentParser(description='视频处理服务')
    parser.add_argument('--yolo-weights', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/arm_detect_model_1201_16/weights/best.pt')
    parser.add_argument('--data-yaml', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/dataset_split_new/data.yaml')
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--sam2-checkpoint', type=str,
                       default='/home/nosudo/qianyj/rfdetr_ningde/sam2_logs/coco_finetune/checkpoints/checkpoint_40.pt')
    parser.add_argument('--sam2-config', type=str, default='sam2_hiera_s.yaml')
    parser.add_argument('--bf16', action='store_true', help='启用bfloat16加速')
    parser.add_argument('--smooth-alpha', type=float, default=0.3)
    parser.add_argument('--stab-alpha', type=float, default=0.3)
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--host', type=str, default='0.0.0.0')

    args = parser.parse_args()

    print("=" * 60)
    print("视频处理服务启动中...")
    print("=" * 60)

    # 加载模型
    class_names = load_class_names(args.data_yaml)
    print(f"类别: {class_names}")

    print("加载 YOLO...")
    yolo_model = YOLO(args.yolo_weights)

    print("加载 SAM2...")
    sam2_model = build_sam2_camera_predictor(
        args.sam2_config,
        args.sam2_checkpoint
    )

    config = {
        'threshold': args.threshold,
        'bf16': args.bf16,
        'smooth_alpha': args.smooth_alpha,
        'stab_alpha': args.stab_alpha,
        'enable_trace': True,  # 默认启用轨迹
        'trace_length': 60     # 轨迹长度60帧
    }

    global service
    service = VideoProcessingService(yolo_model, sam2_model, class_names, config)

    print(f"\n服务启动在 http://{args.host}:{args.port}")
    print("API端点:")
    print(f"  POST /start - 启动流处理")
    print(f"  POST /stop - 停止流处理")
    print(f"  GET /video_feed - 获取处理后的视频流")
    print(f"  GET /health - 健康检查")
    print("=" * 60)

    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == '__main__':
    main()
