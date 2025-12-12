# SAM2 Fine-tuning 技术文档

## 概述

本文档介绍如何使用自定义COCO格式数据集对SAM2（Segment Anything Model 2）进行微调。该方案基于13张工业视觉图像（包含gripper、rack、tray等物体的实例分割标注）进行训练。

## 系统要求

- **硬件**: NVIDIA A100 GPU (40GB+ 显存)
- **软件**:
  - Python 3.10
  - PyTorch with CUDA support
  - SAM2 repository
  - pycocotools, opencv-python, PIL

## 项目结构

```
/home/nosudo/qianyj/rfdetr_ningde/
├── train/                              # 原始数据集
│   ├── *.jpg                          # 13张原始图像 (1920x1080)
│   └── *.json                         # COCO格式标注文件
├── processed_train/                    # 预处理后的数据集
│   ├── images/                        # 1024x1024调整后的图像
│   ├── annotations/                   # 调整后的标注文件
│   └── train_list.txt                 # 图像列表文件
├── sam2/                              # SAM2代码库
│   ├── training/
│   │   └── dataset/
│   │       ├── coco_raw_dataset.py    # [新增] COCO数据集加载器
│   │       └── coco_segment_loader.py # [新增] COCO分割标注加载器
│   └── sam2/
│       ├── checkpoints/
│       │   └── sam2_hiera_small.pt    # SAM2预训练权重
│       └── configs/
│           └── sam2.1_training/
│               └── sam2_hiera_s_coco_finetune.yaml  # [新增] 训练配置
├── sam2_logs/                         # 训练日志和检查点
│   └── coco_finetune/
│       ├── checkpoints/               # 模型检查点
│       ├── tensorboard/               # TensorBoard日志
│       └── logs/                      # 训练日志
├── preprocess_coco_data.py            # [新增] 数据预处理脚本
├── run_sam2_finetune.sh               # [新增] 训练启动脚本
├── validate_sam2.py                   # [新增] 模型验证脚本
└── sam2_training.log                  # 训练输出日志
```

## 新增文件说明

### 1. 数据预处理脚本 (`preprocess_coco_data.py`)

**功能**: 将原始COCO数据集预处理为SAM2训练所需格式

**主要操作**:
- 图像尺寸调整: 1920x1080 → 1024x1024 (letterbox padding保持宽高比)
- 文件名清理: 替换非法字符，添加数字索引
- RLE mask转换: 解码 → 调整尺寸 → 重新编码
- 边界框坐标缩放: 适配新图像尺寸
- 生成训练列表文件

**使用方法**:
```bash
python preprocess_coco_data.py
```

**输出**: 在 `processed_train/` 目录生成预处理后的数据

### 2. COCO数据集加载器 (`sam2/training/dataset/coco_raw_dataset.py`)

**功能**: 自定义数据集加载器，将COCO格式数据适配到SAM2的训练流程

**设计模式**: 继承 `VOSRawDataset`，每张图像作为单帧"视频"处理

**核心方法**:
- `__init__()`: 初始化数据集路径，加载图像列表
- `get_video()`: 返回 (VOSVideo对象, COCOSegmentLoader对象)
- `__len__()`: 返回数据集大小

**关键特性**:
- 支持 `file_list_txt` 指定训练子集
- 支持 `excluded_videos_list_txt` 排除特定图像
- 自动搜索多种图像格式 (.jpg, .jpeg, .png)

### 3. COCO分割标注加载器 (`sam2/training/dataset/coco_segment_loader.py`)

**功能**: 加载COCO格式的RLE编码分割mask

**核心方法**:
- `__init__()`: 从JSON文件加载标注，构建LazySegments对象
- `load()`: 返回指定帧的分割masks

**数据格式**:
- 输入: COCO JSON格式 `{"image": {...}, "annotations": [...]}`
- 输出: `LazySegments` 对象 (object_id → RLE mask映射)

### 4. 训练配置文件 (`sam2/configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml`)

**关键配置项**:

#### 数据集设置
```yaml
scratch:
  resolution: 1024              # 输入图像分辨率
  train_batch_size: 1           # 批次大小
  num_train_workers: 4          # 数据加载线程数
  num_frames: 1                 # 单帧图像数据集
  max_num_objects: 5            # 每张图像最大物体数
  base_lr: 5.0e-6              # 基础学习率
  vision_lr: 2.5e-6            # 视觉编码器学习率
  num_epochs: 40               # 训练轮数

dataset:
  img_folder: /home/nosudo/qianyj/rfdetr_ningde/processed_train/images
  gt_folder: /home/nosudo/qianyj/rfdetr_ningde/processed_train/annotations
  file_list_txt: /home/nosudo/qianyj/rfdetr_ningde/processed_train/train_list.txt
  multiplier: 50               # 数据重复倍数 (13×50=650 samples/epoch)
```

#### 模型架构
```yaml
model:
  _target_: training.model.sam2.SAM2Train
  image_encoder:
    trunk:
      _target_: sam2.modeling.backbones.hieradet.Hiera
      embed_dim: 96            # SAM2 Hiera Small配置
      num_heads: 1
      stages: [1, 2, 11, 2]
      global_att_blocks: [7, 10, 13]
      window_pos_embed_bkg_spatial_size: [7, 7]
```

#### Prompt配置
```yaml
prob_to_use_pt_input_for_train: 0.0   # 点prompt概率 (0%)
prob_to_use_box_input_for_train: 1.0  # 边界框prompt概率 (100%)
num_correction_pt_per_frame: 5
```

#### 检查点加载
```yaml
checkpoint:
  save_dir: /home/nosudo/qianyj/rfdetr_ningde/sam2_logs/coco_finetune/checkpoints
  save_freq: 5                         # 每5个epoch保存一次
  model_weight_initializer:
    strict: False                      # 非严格加载（兼容SAM2.0权重）
    state_dict:
      checkpoint_path: /home/nosudo/qianyj/rfdetr_ningde/sam2/sam2/checkpoints/sam2_hiera_small.pt
```

### 5. 训练启动脚本 (`run_sam2_finetune.sh`)

**功能**: 一键启动SAM2训练

**内容**:
```bash
#!/bin/bash
cd /home/nosudo/qianyj/rfdetr_ningde/sam2

python training/train.py \
  -c configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml \
  --use-cluster 0 \
  --num-gpus 1
```

**使用方法**:
```bash
chmod +x run_sam2_finetune.sh
./run_sam2_finetune.sh
```

### 6. 模型验证脚本 (`validate_sam2.py`)

**功能**: 训练后模型验证和可视化

**主要功能**:
- 加载训练后的checkpoint
- 在训练集上运行推理
- 计算IoU、Dice等指标
- 生成分割结果可视化图像

**使用方法**:
```bash
python validate_sam2.py --checkpoint sam2_logs/coco_finetune/checkpoints/checkpoint_epoch_40.pth
```

## 训练流程

### 步骤1: 数据预处理

```bash
cd /home/nosudo/qianyj/rfdetr_ningde
python preprocess_coco_data.py
```

**预期输出**:
```
Processing COCO dataset...
Processed 13 images
Output directory: /home/nosudo/qianyj/rfdetr_ningde/processed_train
```

**验证预处理结果**:
```bash
ls processed_train/images/      # 应有13个1024x1024的图像
ls processed_train/annotations/ # 应有13个调整后的JSON文件
cat processed_train/train_list.txt  # 应包含13行图像名称
```

### 步骤2: 安装SAM2依赖

```bash
cd /home/nosudo/qianyj/rfdetr_ningde/sam2
pip install -e .
pip install -e ".[dev]"
```

### 步骤3: 验证数据集注册

确保自定义数据集类已注册到SAM2训练系统:

```bash
# 检查 __init__.py 是否包含导入
cat training/dataset/__init__.py | grep -E "COCORawDataset|COCOSegmentLoader"
```

### 步骤4: 启动训练

#### 方式1: 使用启动脚本（推荐）
```bash
cd /home/nosudo/qianyj/rfdetr_ningde
./run_sam2_finetune.sh
```

#### 方式2: 直接运行Python命令
```bash
cd /home/nosudo/qianyj/rfdetr_ningde/sam2
python training/train.py \
  -c configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml \
  --use-cluster 0 \
  --num-gpus 1
```

#### 方式3: 后台运行并保存日志
```bash
cd /home/nosudo/qianyj/rfdetr_ningde/sam2
nohup python -u training/train.py \
  -c configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml \
  --use-cluster 0 \
  --num-gpus 1 \
  > ../sam2_training.log 2>&1 &
```

### 步骤5: 监控训练

#### 查看训练日志
```bash
tail -f sam2_training.log
```

#### 使用TensorBoard
```bash
tensorboard --logdir sam2_logs/coco_finetune/tensorboard --port 6006
```

#### 查看训练进度
训练日志会每10个iteration输出一次，包含:
- **Epoch**: 当前epoch数
- **Batch Time**: 每个batch处理时间
- **Mem (GB)**: GPU显存占用
- **Loss**: 当前loss值

示例输出:
```
INFO Train Epoch: [0][100/650] | Batch Time: 0.14 (0.29) | Mem (GB): 6.00 (5.92/6.00) | Losses/train_all_loss: 1.67e+00
```

### 步骤6: 检查点保存

训练检查点每5个epoch保存一次，位于:
```
sam2_logs/coco_finetune/checkpoints/
├── checkpoint_epoch_5.pth
├── checkpoint_epoch_10.pth
├── ...
└── checkpoint_epoch_40.pth
```

### 步骤7: 模型验证

训练完成后，运行验证脚本:
```bash
python validate_sam2.py --checkpoint sam2_logs/coco_finetune/checkpoints/checkpoint_epoch_40.pth
```

验证结果会保存在 `sam2_logs/coco_finetune/validations/` 目录。

## 训练超参数说明

### 学习率设置
- `base_lr: 5.0e-6`: 基础学习率，使用Cosine调度，最终衰减到 `base_lr/10`
- `vision_lr: 2.5e-6`: 视觉编码器学习率（backbone），低于base_lr以保护预训练特征

### 数据增强
配置在 `vos.train_transforms` 部分:
- RandomHorizontalFlip: 随机水平翻转
- RandomAffine: 随机仿射变换 (旋转±15°, 剪切±10°)
- RandomResizeAPI: 调整到1024x1024
- ColorJitter: 亮度/对比度/饱和度抖动
- RandomGrayscale: 10%概率转灰度图

### 损失函数权重
```yaml
weight_dict:
  loss_mask: 20    # Mask损失权重
  loss_dice: 1     # Dice损失权重
  loss_iou: 1      # IoU损失权重
  loss_class: 1    # 分类损失权重
```

### 数据重复策略
- `multiplier: 50`: 将13张图像重复50次，每个epoch 650个样本
- 目的: 增加训练迭代次数，提高小数据集下的收敛性

## 训练时间估算

- **单个epoch**: 约90秒
- **总训练时间**: 40 epochs × 90秒 ≈ 60分钟
- **GPU显存占用**: batch_size=1时约6-7GB

## 预期训练效果

### Loss曲线
- **Epoch 0**: loss ~1.34
- **Epoch 1**: loss ~1.03
- **Epoch 2**: loss ~0.93
- **Epoch 40**: loss预计 <0.5

### 收敛特征
- 训练loss应稳定下降
- 由于数据集较小，存在一定过拟合（预期行为）
- 模型应能准确分割训练集中的物体类别

## 使用训练后的模型

### 加载checkpoint
```python
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

checkpoint_path = "sam2_logs/coco_finetune/checkpoints/checkpoint_epoch_40.pth"
model_cfg = "sam2_hiera_s.yaml"

sam2_model = build_sam2(model_cfg, checkpoint_path)
predictor = SAM2ImagePredictor(sam2_model)
```

### 推理示例
```python
import cv2
import numpy as np

# 加载图像
image = cv2.imread("test_image.jpg")
predictor.set_image(image)

# 使用边界框prompt
input_box = np.array([x1, y1, x2, y2])  # [左上x, 左上y, 右下x, 右下y]

masks, scores, logits = predictor.predict(
    point_coords=None,
    point_labels=None,
    box=input_box[None, :],
    multimask_output=False,
)

# masks: (1, H, W) 预测的分割mask
# scores: (1,) 置信度分数
```

## 常见配置调整

### 增加batch_size以提高GPU利用率
如果GPU显存充足（如A100 40GB+），可以增大batch_size:

```yaml
# 在配置文件中修改
scratch:
  train_batch_size: 4  # 从1增加到4
```

预期显存占用: 4×6GB ≈ 24GB

### 调整数据增强强度
如果模型欠拟合，可以减弱数据增强:
```yaml
vos:
  train_transforms:
    - _target_: training.dataset.transforms.RandomAffine
      degrees: 10  # 减小旋转角度
      shear: 5     # 减小剪切幅度
```

### 调整学习率
如果训练不稳定，可以降低学习率:
```yaml
scratch:
  base_lr: 2.5e-6   # 从5.0e-6降低
  vision_lr: 1.0e-6 # 从2.5e-6降低
```

## 参考资料

- [SAM2 官方GitHub](https://github.com/facebookresearch/segment-anything-2)
- [SAM2 Fine-tuning教程](https://blog.roboflow.com/fine-tune-sam-2-1/)
- [COCO数据格式说明](https://cocodataset.org/#format-data)

## 技术支持

如遇到问题，请检查:
1. 预处理后的数据格式是否正确
2. 路径配置是否正确（绝对路径）
3. 训练日志中的错误信息
4. GPU显存是否足够

---

**文档版本**: v1.0
**更新日期**: 2025-12-12
**适用版本**: SAM2 (sam2_hiera_small)
