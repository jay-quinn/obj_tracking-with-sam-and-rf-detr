#!/usr/bin/env python3
"""
YOLO模型训练脚本
"""

from ultralytics import YOLO
import os
import argparse


def main():
    parser = argparse.ArgumentParser(description='YOLO模型训练')
    parser.add_argument('--data', type=str, required=True,
                        help='数据集YAML文件路径')
    parser.add_argument('--model', type=str, default='../../checkpoints/yolo/original-model/yolo11n.pt',
                        help='预训练模型路径')
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮数')
    parser.add_argument('--batch', type=int, default=8,
                        help='批次大小')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='图像尺寸')
    parser.add_argument('--device', type=int, default=0,
                        help='GPU设备ID')
    parser.add_argument('--project', type=str, default='../../checkpoints/yolo/finetuned-model',
                        help='项目输出目录')
    parser.add_argument('--name', type=str, default='yolo_train',
                        help='训练任务名称')
    parser.add_argument('--lr0', type=float, default=0.001,
                        help='初始学习率')
    parser.add_argument('--patience', type=int, default=10,
                        help='早停耐心值')

    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.project, exist_ok=True)

    # 加载YOLO模型
    print(f"加载模型: {args.model}")
    model = YOLO(args.model)

    # 开始训练
    print(f"开始训练...")
    print(f"  数据集: {args.data}")
    print(f"  轮数: {args.epochs}")
    print(f"  批次大小: {args.batch}")
    print(f"  图像尺寸: {args.imgsz}")
    print(f"  设备: cuda:{args.device}")

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        pretrained=True,
        lr0=args.lr0,
        save=True,
        patience=args.patience
    )

    # 验证模型保存
    best_model_path = os.path.join(args.project, args.name, "weights", "best.pt")
    if os.path.exists(best_model_path):
        print(f"\n训练完成！最佳模型已保存到：{best_model_path}")
    else:
        print("\n警告：未找到保存的最佳模型文件")


if __name__ == "__main__":
    main()
