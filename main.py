#!/usr/bin/env python3
"""
宁德项目主程序入口

该脚本用于配置和启动整个视频流处理流水线。
"""

import argparse
import sys
import os

# 将项目根目录添加到Python路径中
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from stream_service import StreamService


def parse_args():
    """
    解析命令行参数
    
    Returns:
        args: 解析后的参数对象
    """
    parser = argparse.ArgumentParser(description='宁德项目视频流处理系统')
    
    parser.add_argument(
        '--rtsp-url',
        type=str,
        default='rtsp://localhost:8554/stream',
        help='RTSP流地址'
    )
    
    parser.add_argument(
        '--enable-stabilization',
        action='store_true',
        help='启用视频稳定化处理'
    )
    
    parser.add_argument(
        '--stabilization-alpha',
        type=float,
        default=0.3,
        help='视频稳定化平滑系数'
    )
    
    parser.add_argument(
        '--yolo-model-path',
        type=str,
        default='./checkpoints/yolo/finetuned-model/best.pt',
        help='YOLO模型路径'
    )
    
    parser.add_argument(
        '--sam-model-path',
        type=str,
        default='./checkpoints/sam/finetuned-model/model.pth',
        help='SAM模型路径'
    )
    
    parser.add_argument(
        '--output-path',
        type=str,
        default='./output/result.mp4',
        help='处理结果输出路径'
    )
    
    return parser.parse_args()


def main():
    """
    主函数
    """
    print("宁德项目视频流处理系统启动")
    
    # 解析命令行参数
    args = parse_args()
    
    # 创建并配置流处理服务
    service = StreamService(
        rtsp_url=args.rtsp_url,
        enable_stabilization=args.enable_stabilization,
        stabilization_alpha=args.stabilization_alpha,
        yolo_model_path=args.yolo_model_path,
        sam_model_path=args.sam_model_path,
        output_path=args.output_path
    )
    
    # 启动服务
    print(f"正在连接到RTSP流: {args.rtsp_url}")
    service.start()


if __name__ == "__main__":
    main()