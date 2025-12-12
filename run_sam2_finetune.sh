#!/bin/bash
# SAM2 Fine-tuning Training Script
# This script launches SAM2 training on the COCO dataset

set -e  # Exit on error

echo "============================================"
echo "SAM2 Fine-tuning on COCO Dataset"
echo "============================================"
echo "Config: configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml"
echo "GPUs: 1"
echo "Base Model: sam2_hiera_small"
echo "============================================"

cd /home/nosudo/qianyj/rfdetr_ningde/sam2

python training/train.py \
  -c configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml \
  --use-cluster 0 \
  --num-gpus 1

echo "============================================"
echo "Training Complete!"
echo "Checkpoints saved to: /home/nosudo/qianyj/rfdetr_ningde/sam2_logs/coco_finetune/checkpoints"
echo "TensorBoard logs: /home/nosudo/qianyj/rfdetr_ningde/sam2_logs/coco_finetune/tensorboard"
echo "============================================"
