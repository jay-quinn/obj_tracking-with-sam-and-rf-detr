#!/usr/bin/env python3
"""
宁德项目主程序入口 - 一键启动所有服务
"""

import subprocess
import time
import sys
import os
import signal
import requests
import threading

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# 全局进程列表
processes = []


def cleanup():
    """清理所有子进程"""
    print("\n正在停止所有服务...")
    for proc in processes:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except:
            proc.kill()
    print("所有服务已停止")


def signal_handler(sig, frame):
    """信号处理器"""
    cleanup()
    sys.exit(0)


def start_mediamtx():
    """启动 RTSP 服务器"""
    print("=" * 60)
    print("1. 启动 mediamtx RTSP 服务器...")
    print("=" * 60)

    mediamtx_path = os.path.join(PROJECT_ROOT, "RTSP", "mediamtx")
    proc = subprocess.Popen(
        [mediamtx_path],
        cwd=os.path.join(PROJECT_ROOT, "RTSP"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    processes.append(proc)
    time.sleep(2)
    print("✓ mediamtx 已启动")
    return proc


def start_ffmpeg():
    """启动 ffmpeg 推流"""
    print("\n" + "=" * 60)
    print("2. 启动 ffmpeg 推流...")
    print("=" * 60)

    video_path = os.path.join(PROJECT_ROOT, "data-pre-process/original_video/ningde_example.mp4")

    cmd = [
        "ffmpeg", "-re", "-stream_loop", "-1",
        "-i", video_path,
        "-r", "10",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-b:v", "3M",
        "-f", "rtsp",
        "rtsp://127.0.0.1:8554/live"
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    processes.append(proc)
    time.sleep(3)
    print("✓ ffmpeg 推流已启动")
    return proc


def start_flask_service():
    """启动 Flask 视频处理服务"""
    print("\n" + "=" * 60)
    print("3. 启动 Flask 视频处理服务...")
    print("=" * 60)

    def run_flask():
        os.environ['CUDA_VISIBLE_DEVICES'] = '2'
        sys.path.append(os.path.join(PROJECT_ROOT, 'sam2'))

        from ultralytics import YOLO
        from sam2.build_sam import build_sam2_camera_predictor
        from stream_service.app import app, VideoProcessingService
        import yaml

        # 加载配置
        yolo_weights = os.path.join(PROJECT_ROOT, 'checkpoints/yolo/finetuned-model/yolo11n_best.pt')
        data_yaml = os.path.join(PROJECT_ROOT, 'datasets/yolo/data.yaml')
        sam2_checkpoint = os.path.join(PROJECT_ROOT, 'checkpoints/sam/finetuned-model/sam2_hiera_small_checkpoint_40.pt')
        sam2_config = 'sam2_hiera_s.yaml'

        # 加载类别名称
        with open(data_yaml, 'r') as f:
            data = yaml.safe_load(f)
        class_names = data.get('names', [])

        print(f"加载 YOLO 模型: {yolo_weights}")
        yolo_model = YOLO(yolo_weights)

        print(f"加载 SAM2 模型: {sam2_checkpoint}")
        sam2_model = build_sam2_camera_predictor(sam2_config, sam2_checkpoint)

        config = {
            'threshold': 0.5,
            'bf16': True,
            'smooth_alpha': 0.3,
            'stab_alpha': 0.3,
            'enable_trace': True,
            'trace_length': 60
        }

        # 创建全局服务实例
        import stream_service.app as app_module
        app_module.service = VideoProcessingService(yolo_model, sam2_model, class_names, config)

        print("✓ Flask 服务已初始化")
        print(f"服务启动在 http://0.0.0.0:5001")
        app.run(host='0.0.0.0', port=5001, threaded=True, use_reloader=False)

    # 在单独线程中启动 Flask
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()

    # 等待服务启动
    print("等待服务启动...")
    for i in range(30):
        try:
            response = requests.get("http://localhost:5001/health", timeout=1)
            if response.status_code == 200:
                print("✓ Flask 服务已启动")
                return flask_thread
        except:
            pass
        time.sleep(1)
        if i % 5 == 0:
            print(f"  等待中... ({i}/30秒)")

    print("⚠ Flask 服务启动超时，但继续运行")
    return flask_thread


def start_stream_processing():
    """启动视频流处理"""
    print("\n" + "=" * 60)
    print("4. 启动视频流处理...")
    print("=" * 60)

    time.sleep(2)

    try:
        response = requests.post(
            "http://localhost:5001/start",
            json={
                "rtsp_url": "rtsp://127.0.0.1:8554/live",
                "resolution": "1080p",
                "enable_stabilization": False
            },
            timeout=5
        )

        if response.status_code == 200:
            print("✓ 视频流处理已启动")
            print(f"  响应: {response.json()}")
            return True
        else:
            print(f"⚠ 启动失败: {response.status_code}")
            return False
    except Exception as e:
        print(f"⚠ 启动失败: {e}")
        return False


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("宁德项目 - 一键启动")
    print("=" * 60)

    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        # 启动所有服务
        start_mediamtx()
        start_ffmpeg()
        start_flask_service()
        start_stream_processing()

        print("\n" + "=" * 60)
        print("所有服务已启动！")
        print("=" * 60)
        print("\n访问视频流:")
        print("  http://localhost:5001/video_feed")
        print("\nAPI 端点:")
        print("  POST http://localhost:5001/start  - 启动流处理")
        print("  POST http://localhost:5001/stop   - 停止流处理")
        print("  GET  http://localhost:5001/health - 健康检查")
        print("\n按 Ctrl+C 停止所有服务")
        print("=" * 60)

        # 保持运行
        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        pass
    finally:
        cleanup()


if __name__ == "__main__":
    main()