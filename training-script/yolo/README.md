# YOLO 训练脚本

## 快速开始

```bash
cd /home/nosudo/qianyj/rfdetr_ningde/training-script/yolo

# 激活环境
source /home/nosudo/qianyj/miniconda3/bin/activate rf_detr

# 使用 GPU 3 训练
CUDA_VISIBLE_DEVICES=3 python train_yolo.py \
  --data ../../datasets/yolo/dataset_split/data.yaml \
  --epochs 50 \
  --batch 8 \
  --device 0
```

## 配置

- 数据集：`../../datasets/yolo/dataset_split/data.yaml`
- 预训练模型：`yolo11n.pt`
- 输出：`../../checkpoints/yolo/finetuned-model/yolo_train/`
- Epochs: 50 | Batch: 8 | Classes: 4