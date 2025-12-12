#!/usr/bin/env python3
"""
RF-DETR 训练脚本
使用rfdetr包进行本地训练，基于nano权重进行微调
"""

import argparse
from pathlib import Path
from rfdetr import RFDETRNano, RFDETRSmall, RFDETRMedium, RFDETRLarge, RFDETRBase


def main():
    parser = argparse.ArgumentParser(description='RF-DETR训练脚本')
    parser.add_argument('--data', type=str, default='/home/nosudo/qianyj/rfdetr_ningde/dataset_coco',
                        help='数据集目录（COCO Roboflow格式）')
    parser.add_argument('--model', type=str, default='nano',
                        help='模型类型: nano, small, medium, large, base')
    parser.add_argument('--weights', type=str, default='',
                        help='预训练权重路径（留空则自动下载）')
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='学习率')
    parser.add_argument('--lr-encoder', type=float, default=1.5e-4,
                        help='编码器学习率')
    parser.add_argument('--workers', type=int, default=2,
                        help='数据加载线程数')
    parser.add_argument('--output-dir', type=str, default='output',
                        help='输出目录')
    parser.add_argument('--checkpoint-interval', type=int, default=10,
                        help='检查点保存间隔')
    parser.add_argument('--early-stopping', action='store_true',
                        help='启用早停')
    parser.add_argument('--early-stopping-patience', type=int, default=10,
                        help='早停耐心值')
    parser.add_argument('--use-tensorboard', action='store_true', default=True,
                        help='使用TensorBoard记录')
    parser.add_argument('--wandb', action='store_true',
                        help='使用Weights & Biases记录')
    parser.add_argument('--project', type=str, default='rfdetr_ningde',
                        help='项目名称（用于WandB）')

    args = parser.parse_args()

    print("=" * 80)
    print("RF-DETR 训练配置")
    print("=" * 80)
    print(f"模型:        {args.model}")
    print(f"数据集:      {args.data}")
    print(f"预训练权重:  {args.weights if args.weights else '自动下载'}")
    print(f"训练轮数:    {args.epochs}")
    print(f"批次大小:    {args.batch_size}")
    print(f"学习率:      {args.lr}")
    print(f"输出目录:    {args.output_dir}")
    print(f"早停:        {'是' if args.early_stopping else '否'}")
    print("=" * 80)

    # 初始化模型
    print("\n[1/2] 初始化模型...")

    model_classes = {
        'nano': RFDETRNano,
        'small': RFDETRSmall,
        'medium': RFDETRMedium,
        'large': RFDETRLarge,
        'base': RFDETRBase,
    }

    if args.model.lower() not in model_classes:
        raise ValueError(f"不支持的模型类型: {args.model}。支持的类型: {list(model_classes.keys())}")

    model_class = model_classes[args.model.lower()]

    # 如果提供了权重路径，使用自定义权重
    if args.weights:
        model = model_class(pretrain_weights=args.weights)
        print(f"✓ 加载自定义权重: {args.weights}")
    else:
        model = model_class()
        print(f"✓ 使用默认预训练权重（自动下载）")

    # 训练模型
    print("\n[2/2] 开始训练...")
    print("-" * 80)

    model.train(
        # 数据集配置
        dataset_dir=args.data,
        dataset_file="roboflow",  # Roboflow COCO格式

        # 训练基础参数
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_encoder=args.lr_encoder,

        # 输出和日志
        output_dir=args.output_dir,
        tensorboard=args.use_tensorboard,
        wandb=args.wandb,
        project=args.project if args.wandb else None,
        run=f"{args.model}_{args.epochs}ep" if args.wandb else None,

        # 检查点
        checkpoint_interval=args.checkpoint_interval,

        # 早停配置
        early_stopping=args.early_stopping,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=0.001,

        # 数据加载
        num_workers=args.workers,

        # 优化器参数
        weight_decay=1e-4,

        # 学习率调度
        lr_drop=args.epochs,  # 在最后一个epoch衰减学习率
        warmup_epochs=0.0,

        # ViT特定参数
        lr_vit_layer_decay=0.8,
        lr_component_decay=0.7,

        # 训练技巧
        use_ema=True,  # 使用指数移动平均
        ema_decay=0.993,
        ema_tau=100,

        # 数据增强
        multi_scale=True,
        expanded_scales=True,
        square_resize_div_64=True,
        do_random_resize_via_padding=False,

        # 运行测试（我们只有train和valid，没有test集）
        run_test=False,
    )

    print("\n" + "=" * 80)
    print("训练完成！")
    print("=" * 80)
    print(f"✓ 模型权重保存在: {args.output_dir}/checkpoint_best.pth")
    print(f"✓ 最后权重保存在: {args.output_dir}/checkpoint.pth")
    print(f"✓ TensorBoard日志: {args.output_dir}/tensorboard/")
    print("=" * 80)


if __name__ == '__main__':
    main()
