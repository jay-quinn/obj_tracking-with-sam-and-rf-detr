#!/bin/bash
# RF-DETR快速训练启动脚本

set -e

echo "=========================================="
echo "RF-DETR 训练流程"
echo "=========================================="

# 1. 数据集转换
echo ""
echo "[步骤 1/2] 转换YOLO格式到COCO格式..."
python scripts/dataset_convert.py

# 2. 开始训练
echo ""
echo "[步骤 2/2] 开始训练RF-DETR..."
python train_rfdetr.py \
    --data /home/nosudo/qianyj/rfdetr_ningde/dataset_coco \
    --model nano \
    --weights /home/nosudo/qianyj/rfdetr_ningde/weights/rf-detr-nano.pth \
    --epochs 100 \
    --batch-size 8 \
    --lr 1e-4 \
    --lr-encoder 1.5e-4 \
    --workers 2 \
    --output-dir output_rfdetr_nano \
    --checkpoint-interval 10 \
    --use-tensorboard \
    --project rfdetr_ningde

echo ""
echo "=========================================="
echo "训练完成！"
echo "=========================================="
