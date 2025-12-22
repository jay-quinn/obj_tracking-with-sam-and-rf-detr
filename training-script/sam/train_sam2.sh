#!/bin/bash
"""
SAM2模型微调训练脚本
"""

set -e  # 遇到错误时退出

# 默认参数
CONFIG="configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml"
NUM_GPUS=1
SAM2_DIR="../../sam2"

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --num-gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        --sam2-dir)
            SAM2_DIR="$2"
            shift 2
            ;;
        *)
            echo "未知参数: $1"
            echo "用法: $0 [--config CONFIG] [--num-gpus NUM] [--sam2-dir DIR]"
            exit 1
            ;;
    esac
done

echo "============================================"
echo "SAM2 模型微调训练"
echo "============================================"
echo "配置文件: $CONFIG"
echo "GPU数量: $NUM_GPUS"
echo "SAM2目录: $SAM2_DIR"
echo "============================================"

# 切换到SAM2目录
cd "$SAM2_DIR"

# 运行训练
python training/train.py \
  -c "$CONFIG" \
  --use-cluster 0 \
  --num-gpus "$NUM_GPUS"

echo "============================================"
echo "训练完成！"
echo "检查点保存位置: ../../checkpoints/sam/finetuned-model/checkpoints"
echo "TensorBoard日志: ../../checkpoints/sam/finetuned-model/tensorboard"
echo "============================================"
