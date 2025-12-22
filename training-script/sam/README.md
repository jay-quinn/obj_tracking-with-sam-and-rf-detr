# SAM2 训练脚本

## 快速开始

```bash
cd /home/nosudo/qianyj/rfdetr_ningde/training-script/sam

# 激活环境
source /home/nosudo/qianyj/miniconda3/bin/activate rf_detr

# 使用 GPU 2 训练
CUDA_VISIBLE_DEVICES=2 bash train_sam2.sh
```

## 配置

- 配置文件：`../../sam2/sam2/configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml`
- 数据集：`../../datasets/sam2/`
- 预训练模型：`../../checkpoints/sam/original-model/sam2_hiera_small.pt`
- 输出：`../../checkpoints/sam/finetuned-model/checkpoints/`
- Epochs: 40 | Batch: 7

## 依赖

```bash
pip install submitit==1.5.3
```