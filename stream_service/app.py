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
import json
import os

sys.path.append('/home/nosudo/qianyj/rfdetr_ningde/sam2')
from sam2.build_sam import build_sam2_camera_predictor

from .stabilization import VideoStabilizer
from .sam_segmenter import SAM2Tracker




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
        # 优化：减小队列大小，降低延迟
        self.read_queue = Queue(maxsize=2)   # 读取队列：只保留最新2帧
        self.frame_queue = Queue(maxsize=30)  # 输出队列

        self.traj_json_path = "./trajectories.json"

    def start_stream(self, rtsp_url, resolution='720p', enable_stabilization=True):
        """启动视频流处理"""
        if self.running:
            return False, "Service already running"

        self.cap = cv2.VideoCapture(rtsp_url)
        if not self.cap.isOpened():
            return False, f"Cannot open stream: {rtsp_url}"

        # 优化：设置最小缓冲区，减少延迟
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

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

        # ===== 新增：开启实时轨迹写入 =====
        self.traj_jsonl_path = "./trajectories_realtime.jsonl"
        self.tracker.start_realtime_save(self.traj_jsonl_path)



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

            # 优化：更激进的丢帧策略，保持低延迟
            # 清空队列，只保留最新帧
            while not self.read_queue.empty():
                try:
                    self.read_queue.get_nowait()
                except:
                    break

            self.read_queue.put(frame)

            # 每5秒打印读取统计
            current_time = time.time()
            if current_time - last_print_time >= 5.0:
                elapsed = current_time - start_time
                read_fps = read_count / elapsed
                queue_size = self.read_queue.qsize()
                print(f"[读取] 已读取 {read_count} 帧 | FPS: {read_fps:.2f} | 读取队列: {queue_size}/2", flush=True)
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

                print(f"[处理] 已处理 {frame_count} 帧 | FPS: {fps:.2f} | 读取队列: {read_queue_size}/2 | 输出队列: {output_queue_size}/30", flush=True)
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


        if self.tracker is not None:
            try:
                self.tracker.export_trajectories_json(
                    self.traj_json_path,
                    extra_meta={
                        "rtsp_url": getattr(self, "rtsp_url", None),
                        "proc_width": getattr(self, "proc_width", None),
                        "proc_height": getattr(self, "proc_height", None),
                    }
                )
                self.tracker.close_realtime_save()
            except Exception as e:
                return False, f"Stream stopped but failed to save trajectories: {e}"
        
        return True, f"Stream stopped.Trajectories saved to {self.traj_json_path}"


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
