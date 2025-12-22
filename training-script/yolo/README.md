# YOLO 训练脚本

## 快速开始

```bash
cd /home/nosudo/qianyj/rfdetr_ningde/training-script/yolo

# 激活环境
source /home/nosudo/qianyj/miniconda3/bin/activate rf_detr

# 使用 GPU 3 训练
CUDA_VISIBLE_DEVICES=3 python train_yolo.py \
  --data ../../datasets/yolo/data.yaml \
  --epochs 50 \
  --batch 8 \
  --device 0
```

## 配置

- 数据集：`../../datasets/yolo/data.yaml`
- 预训练模型：`yolo11n.pt`
- 输出：`../../checkpoints/yolo/finetuned-model/yolo_train/`
- Epochs: 50 | Batch: 8 | Classes: 4

## 使用方法

1. cd ../training-script/yolo/ultralytics
2. pip install -e .
3. 
#### 标准yolo11模型
python train_yolo.py --data ../datasets/yolo --model 'yolo11n.pt'
#### 模型yolo11_0  针对小尺度目标检测
python train_yolo.py --data ../datasets/yolo --model "./cfg/models/11/yolo11_0.yaml"
#### 模型yolo11_1  针对轻量化目标检测
python train_yolo.py --data ../datasets/yolo --model "./cfg/models/11/yolo11_1.yaml"
#### 模型yolo11_2
python train_yolo.py --data ../datasets/yolo --model "./cfg/models/11/yolo11_2.yaml"
#### 模型yolo11_3
python train_yolo.py --data ../datasets/yolo --model "./cfg/models/11/yolo11_3.yaml"
