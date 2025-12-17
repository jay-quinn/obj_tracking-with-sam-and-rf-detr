#!/bin/bash
# 启动视频处理服务

set -e

echo "============================================================"
echo "启动视频处理服务"
echo "============================================================"

cd /home/nosudo/qianyj/rfdetr_ningde

# 激活conda环境
source /home/nosudo/qianyj/miniconda3/bin/activate rf_detr

# 启动服务
CUDA_VISIBLE_DEVICES=2 python video_processing_service.py \
  --yolo-weights /home/nosudo/qianyj/rfdetr_ningde/arm_detect_model_1201_16/weights/best.pt \
  --data-yaml /home/nosudo/qianyj/rfdetr_ningde/dataset_split_new/data.yaml \
  --sam2-checkpoint /home/nosudo/qianyj/rfdetr_ningde/sam2_logs/coco_finetune/checkpoints/checkpoint_40.pt \
  --sam2-config sam2_hiera_s.yaml \
  --threshold 0.5 \
  --bf16 \
  --smooth-alpha 0.3 \
  --stab-alpha 0.3 \
  --port 5000 \
  --host 0.0.0.0
