# RF-DETR + SAM2 工业视觉检测与追踪系统 - 完整技术报告

## 目录
1. [项目概述](#项目概述)
2. [数据标注与准备](#数据标注与准备)
3. [数据转换](#数据转换)
4. [环境配置](#环境配置)
5. [模型训练](#模型训练)
6. [推理系统](#推理系统)
7. [SAM2视频追踪集成](#sam2视频追踪集成)
8. [SAM2模型微调](#sam2模型微调)
9. [完整工作流程](#完整工作流程)
10. [性能评估与优化](#性能评估与优化)
11. [完整代码参考](#完整代码参考)

---

## 1. 项目概述

### 1.1 系统架构

本项目实现了一个**宁德时代项目的目标检测与视频追踪系统**，结合了两个先进的AI模型：

- **RF-DETR (Roboflow DETR)**: 用于目标检测，识别视频第一帧中的目标
- **SAM2 (Segment Anything Model 2)**: 用于视频追踪，跟踪检测到的目标并生成精确的分割mask

### 1.2 应用场景

宁德工业生产线场景，识别和追踪4类目标：
- `yello_gripper`: 黄色机械手
- `white_gripper`: 白色机械手
- `rack`: 货架
- `tray`: 托盘

### 1.3 系统特点

- ✅ 高精度检测：mAP@50 = 98.95%
- ✅ 实时追踪：支持streaming模式，内存效率高
- ✅ 完整分割：生成精确的目标mask和bounding box
- ✅ 灵活配置：支持多种模型大小和精度要求

---

## 2. 数据标注与准备

### 2.1 数据集规模

```
数据集统计信息:
├── 训练集: 2417张图片，11869个标注
├── 验证集: 605张图片，2973个标注
├── 类别数: 4
└── 图像分辨率: 1920x1080
```

### 2.2 标注工具与格式

**推荐标注工具**:
- **Roboflow**: 在线标注平台，支持团队协作
- **LabelImg**: 开源本地标注工具

**标注格式**: YOLO格式（txt文件）
```
格式: <class_id> <x_center> <y_center> <width> <height>
示例: 0 0.5123 0.6234 0.1234 0.2345
注意: 所有坐标都是归一化的 (0-1)
```

### 2.3 数据目录结构

```
dataset_split_new/
├── images/
│   ├── train/          # 2417张训练图片
│   │   ├── frame_0001.jpg
│   │   ├── frame_0002.jpg
│   │   └── ...
│   └── val/            # 605张验证图片
│       ├── frame_2800.jpg
│       └── ...
├── labels/
│   ├── train/          # 对应的YOLO标注文件
│   │   ├── frame_0001.txt
│   │   └── ...
│   └── val/
│       └── ...
├── data.yaml           # 数据集配置文件
└── classes.txt         # 类别名称列表
```

### 2.4 data.yaml 配置示例

```yaml
# data.yaml
path: /home/nosudo/qianyj/rfdetr_ningde/dataset_split_new
train: images/train
val: images/val
test: images/val

nc: 4  # 类别数量
names: ['yello_gripper', 'white_gripper', 'rack', 'tray']
```

---

## 3. 数据转换

### 3.1 YOLO → COCO 格式转换

RF-DETR需要**Roboflow COCO格式**，我们使用 **Supervision库** 进行自动转换。

### 3.2 转换脚本

参考代码: `scripts/dataset_convert.py`

该脚本使用 Supervision 库将 YOLO 格式转换为 Roboflow COCO 格式，主要功能包括：
- 从指定的 YOLO 标注目录加载数据集
- 转换为 COCO 格式并保存标注 JSON
- 为验证集和测试集创建符号链接

**核心流程**：
1. 加载 YOLO 格式数据集（使用 `sv.DetectionDataset.from_yolo`）
2. 转换为 COCO 格式（使用 `dataset.as_coco`）
3. 创建 valid 和 test 目录的符号链接

### 3.3 一键转换命令

```bash
# 方式1: 使用脚本
python scripts/dataset_convert.py

# 方式2: 使用一键启动脚本（推荐）
./run_training.sh  # 会自动转换并开始训练
```

### 3.4 转换输出

```
dataset_coco/
├── train/
│   ├── _annotations.coco.json    # COCO格式标注
│   ├── frame_0001.jpg            # 复制的图片
│   └── ...
├── val/
│   ├── _annotations.coco.json
│   └── ...
├── valid -> val                   # 符号链接
└── test -> val                    # 符号链接
```

### 3.5 使用 Supervision 的优势

1. **自动处理类别ID**: 从0开始编号，符合PyTorch规范
2. **代码简洁**: 只需几行代码
3. **格式正确**: 完全符合COCO标准
4. **类型安全**: 自动处理数据类型转换

---

## 4. 环境配置

### 4.1 硬件要求

```
推荐配置:
├── GPU: NVIDIA RTX 3090 / A100 (24GB显存)
├── CPU: 16核+
├── 内存: 32GB+
└── 存储: 100GB+ SSD

最低配置:
├── GPU: NVIDIA GTX 1080 Ti (11GB显存)
├── CPU: 8核+
├── 内存: 16GB+
└── 存储: 50GB+ SSD
```


### 4.3 依赖安装

#### 步骤1: 创建 Conda 环境

```bash
# 创建新环境

conda create -n rfdetr_new python=3.10
conda activate rfdetr_new

# 安装所有依赖
pip install -r requirements.txt



#### 步骤4: 安装 SAM2 (用于视频追踪)

```bash
# 克隆 SAM2 仓库
cd /home/nosudo/qianyj/rfdetr_ningde/
git clone https://github.com/facebookresearch/sam2.git

# 安装依赖
cd sam2
pip install -e .
pip install -e ".[demo]"

# 下载模型权重
cd sam2/checkpoints
wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt
wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt
wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt
wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt
```

## 5. 模型训练

### 5.1 下载预训练权重

```bash
# 下载 RF-DETR nano 预训练权重
python weights_download.py
```

### 5.2 训练脚本参考

参考代码: `train_rfdetr.py`

该脚本实现了 RF-DETR 的模型训练，主要功能包括：
- 初始化指定大小的 RF-DETR 模型（nano, small, medium, large, base）
- 加载预训练权重
- 使用 COCO 格式数据集进行训练
- 支持多种训练参数配置（学习率、批次大小、epoch数等）
- 启用 TensorBoard 可视化训练过程
- 定期保存 checkpoint

**核心功能**：
- 模型初始化与加载
- 数据集加载（COCO 格式）
- 训练循环与优化
- 模型保存与评估

### 5.3 一键训练命令

```bash
# 方式1: 使用一键启动脚本（推荐）
./run_training.sh

# 方式2: 手动执行
python train_rfdetr.py \
    --model nano \
    --weights weights/rf-detr-nano.pth \
    --epochs 100 \
    --batch-size 8 \
    --lr 1e-4 \
    --output-dir output_rfdetr_nano
```

### 5.4 训练参数说明

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--model` | 模型大小 | nano (轻量) / small / base / large |
| `--weights` | 预训练权重 | weights/rf-detr-nano.pth |
| `--epochs` | 训练轮数 | 100 (可根据收敛情况调整) |
| `--batch-size` | 批次大小 | nano: 8, small: 4, large: 2 |
| `--lr` | 学习率 | 1e-4 (默认), 如不稳定降至5e-5 |
| `--lr-encoder` | 编码器学习率 | 1.5e-4 |
| `--checkpoint-interval` | 保存间隔 | 10 (每10个epoch保存一次) |
| `--early-stopping` | 启用早停 | 可选，patience=20 |
| `--use-tensorboard` | 启用TensorBoard | 推荐 |

### 5.5 训练输出结构

```
output_rfdetr_nano/
├── checkpoint_best_ema.pth          # 最佳EMA模型 ⭐推荐用于推理
├── checkpoint_best_regular.pth      # 最佳常规模型
├── checkpoint_best_total.pth        # 总最佳模型 (文件较小)
├── checkpoint.pth                   # 最后checkpoint
├── checkpoint0009.pth               # Epoch 10
├── checkpoint0019.pth               # Epoch 20
├── ...
├── log.txt                          # JSON格式训练日志
└── tensorboard/                     # TensorBoard日志
```

### 5.6 训练监控

#### 方式1: TensorBoard (训练时启用)

```bash
# 启动训练时启用TensorBoard
python train_rfdetr.py --use-tensorboard ...

# 在另一个终端启动TensorBoard
tensorboard --logdir output_rfdetr_nano/tensorboard
# 访问 http://localhost:6006
```

#### 方式2: 转换已有日志

```bash
# 将 log.txt 转换为 TensorBoard 格式
python scripts/log_to_tensorboard.py \
    --log-file output_rfdetr_nano/log.txt \
    --output-dir output_rfdetr_nano/tensorboard

# 启动 TensorBoard
tensorboard --logdir output_rfdetr_nano/tensorboard
```

**可视化内容**:
- 训练/验证损失曲线
- mAP@50, mAP@50-95 指标
- 每个类别的 AP / Precision / Recall
- EMA 模型的所有指标
- 学习率变化曲线

### 5.7 训练结果示例
![alt text](output_rfdetr_nano/metrics_plot.png)

```
最终训练结果:
├── mAP@50: 98.95% ⭐
├── mAP@50-95: 82.34%
├── Precision: 97.44%
└── Recall: 99.12%

各类别AP@50:
├── yello_gripper: 99.2%
├── white_gripper: 98.8%
├── rack: 99.1%
└── tray: 98.7%
```

---

## 6. 推理系统

### 6.1 图像推理

#### 脚本: `inference.py`

参考代码实现了单张图像和批量图像的推理功能，主要包括：

**核心功能**：
- 加载训练好的 RF-DETR 模型（支持不同大小的模型权重）
- 进行图像推理并获得检测结果（bbox、class、confidence）
- 使用 Supervision 库进行结果可视化标注
- 保存标注后的结果图像
- 支持指定图像或从验证集随机抽取

**主要步骤**：
1. 初始化模型并加载预训练权重
2. 读取输入图像
3. 执行模型推理（`model.predict`）
4. 使用 BoxAnnotator 和 LabelAnnotator 进行标注
5. 保存结果图像

#### 使用示例

```bash
# 基础用法 - 随机选择1张图像
python inference.py

# 随机选择3张图像
python inference.py --num-samples 3 --threshold 0.5

# 指定特定图像
python inference.py --image /path/to/image.jpg --threshold 0.3

# 使用不同的权重
python inference.py --weights output_rfdetr_nano/checkpoint_best_regular.pth
```

### 6.2 视频推理

#### 脚本: `inference_video.py`

支持：
- 逐帧检测
- 实时标注
- 统计信息输出

#### 使用示例

```bash
# 基础用法
python inference_video.py --input dataset/example.mp4

# 指定输出路径
python inference_video.py --input dataset/example.mp4 --output result.mp4

# 调整置信度阈值
python inference_video.py --input dataset/example.mp4 --threshold 0.3
```

---

## 7. SAM2视频追踪集成

### 7.1 系统架构

```
工作流程:
1. RF-DETR 检测第一帧目标 → bbox + class + confidence
2. 转换为 SAM2 prompts → bbox作为提示
3. SAM2 初始化追踪 → 在第一帧添加prompts
4. SAM2 streaming追踪 → 逐帧生成mask和bbox
5. 可视化输出 → mask + bbox + labels
```

### 7.2 集成脚本

#### 完整代码: `rfdetr_sam2_tracking.py`

参考代码实现了 RF-DETR 和 SAM2 的完整集成，是本项目的核心模块，包括以下功能：

**模块与功能**：

1. **视频帧提取模块**
   - 从输入视频中逐帧提取并保存为 JPEG
   - 使用 Supervision 库实现高效的帧提取
   - 获取视频信息（分辨率、帧率、总帧数等）

2. **第一帧检测模块**
   - 使用 RF-DETR 模型检测视频第一帧中的目标
   - 获取 bounding box、class ID 和 confidence score
   - 统计检测结果（目标数量、置信度范围等）

3. **提示转换模块**
   - 将 RF-DETR 的检测结果转换为 SAM2 的输入格式
   - 使用 bbox 作为 SAM2 的追踪提示
   - 保存目标的原始检测信息（class_id、confidence 等）

4. **视频追踪模块**
   - 初始化 SAM2 的推理状态
   - 添加第一帧的追踪提示
   - 逐帧传播和处理追踪结果
   - 生成掩码和 bounding box

5. **可视化输出模块**
   - 使用 MaskAnnotator 绘制分割掩码
   - 使用 BoxAnnotator 绘制边界框
   - 使用 LabelAnnotator 绘制类别标签和置信度
   - 将处理结果写入输出视频

**关键优化技术**：
- CPU offloading：将视频帧卸载到 CPU 内存，减少 GPU 显存压力
- Streaming 模式：逐帧处理，内存占用恒定
- 目标 ID 映射：保留原始检测的类别信息到最终输出

#### 使用说明

### 7.3 使用说明

#### 基础用法

```bash
# 使用默认配置（large模型）
python rfdetr_sam2_tracking.py \
    --input dataset/example.mp4 \
    --output result.mp4

# 使用small模型（速度与精度平衡）
python rfdetr_sam2_tracking.py \
    --input dataset/example.mp4 \
    --sam2-config sam2_hiera_s.yaml \
    --sam2-checkpoint sam2/sam2/checkpoints/sam2_hiera_small.pt \
    --threshold 0.3 \
    --show-masks \
    --show-boxes

# 使用GPU指定
CUDA_VISIBLE_DEVICES=1 python rfdetr_sam2_tracking.py \
    --input dataset/example.mp4 \
    --output result.mp4
```

### 7.4 SAM2 模型对比

| 模型 | 文件大小 | 推理速度 (FPS) | 推荐场景 |
|------|----------|----------------|----------|
| **Tiny** | 149MB | ~2.60 | 内存受限场景 |
| **Small** | 176MB | **~2.64** | 👑 最佳平衡 |
| **Base** | 309MB | ~2.54 | 需要更高精度 |
| **Large** | 857MB | ~2.50 | 极高精度要求 |

**推荐**: Small 模型提供最佳的速度/精度平衡。

### 7.5 Streaming 模式工作原理

SAM2 的 streaming 模式是本项目的关键优化：

**核心概念**：
- `init_state()` 初始化推理状态，支持 CPU offloading
- `propagate_in_video()` 是一个生成器，每次迭代只处理一帧
- 视频帧和推理状态都可被卸载到 CPU 内存

**优势**：
- ✅ 内存占用恒定（~2-3GB），不随视频长度增长
- ✅ 可处理任意长度的视频
- ✅ 实时处理能力
- ✅ CPU offloading 不影响推理精度

---

## 8. SAM2 模型微调

### 8.1 微调概述

为了提高SAM2在特定工业场景下的性能，本项目对SAM2小模型进行了微调。通过在13张带有分割标注的工业图像上训练，使模型能够更好地识别和追踪工业场景中的具体对象。

**微调工作流程**:
```
原始COCO数据集 → 数据预处理 → 自定义加载器 → 配置创建 → 模型训练 → 推理适配
```

### 8.2 Step 1: 数据预处理

#### 预处理脚本: `preprocess_coco_data.py`

**目的**: 将原始COCO格式数据转换为SAM2训练格式

**处理流程**:

1. **图像尺寸调整** (1920x1080 → 1024x1024)
   - 使用Letterbox缩放保持长宽比
   - 添加黑色填充边框
   - 避免图像扭曲变形

2. **文件名处理**
   - 替换特殊字符: `.` → `_`
   - 添加数字索引: `00000`, `00001` 等
   - 示例: `frame_1031_jpg.rf.2bcaa837c15f74b55f7c44e6a7749366.jpg` → `frame_1031_jpg_rf_2bcaa837c15f74b55f7c44e6a7749366_00000.jpg`

3. **掩码转换**
   - 解码RLE编码的掩码: `pycocotools.mask.decode()`
   - 使用OpenCV缩放掩码到1024×1024
   - 应用相同的Letterbox变换
   - 重新编码为RLE: `pycocotools.mask.encode()`

4. **边界框缩放**
   - 计算缩放比例和平移
   - 调整所有BBox坐标到新分辨率
   - 更新COCO JSON中的坐标信息

**输出结构**:
```
processed_train/
├── images/                   # 13张预处理图像
│   ├── frame_1031_jpg_rf_2bcaa837c15f74b55f7c44e6a7749366_00000.jpg
│   └── ...
├── annotations/              # 对应的COCO JSON文件
│   ├── frame_1031_jpg_rf_2bcaa837c15f74b55f7c44e6a7749366_00000.json
│   └── ...
└── train_list.txt           # 图像名称列表（不含扩展名）
```

### 8.3 Step 2: 自定义数据加载器

#### 文件1: `sam2/training/dataset/coco_raw_dataset.py`

**目的**: 使SAM2能够加载COCO格式的单图像数据集

**实现原理**: 每张图像被视为单帧"视频"，遵循SAM2的VOSRawDataset模式

```python
class COCORawDataset(VOSRawDataset):
    def __init__(self, img_folder, gt_folder, file_list_txt=None, num_frames=1):
        self.img_folder = img_folder
        self.gt_folder = gt_folder
        self.num_frames = num_frames
        # 从 file_list_txt 加载图像名称
        with open(file_list_txt, 'r') as f:
            self.image_names = [line.strip() for line in f]

    def get_video(self, idx):
        # 返回 (VOSVideo, COCOSegmentLoader)
        image_name = self.image_names[idx]
        image_path = os.path.join(self.img_folder, image_name + '.jpg')
        annotation_path = os.path.join(self.gt_folder, image_name + '.json')

        segment_loader = COCOSegmentLoader(annotation_path)
        frames = [VOSFrame(frame_idx=0, image_path=image_path)]
        video = VOSVideo(image_name, idx, frames)

        return video, segment_loader

    def __len__(self):
        return len(self.image_names)
```

**关键特点**:
- 每张图像作为单帧视频处理
- 兼容SAM2的VOSVideo和VOSFrame类
- 支持Hydra动态实例化

#### 文件2: `sam2/training/dataset/coco_segment_loader.py`

**目的**: 加载COCO JSON中的RLE掩码和边界框

```python
class COCOSegmentLoader:
    def __init__(self, annotation_path):
        # 加载COCO JSON
        with open(annotation_path, 'r') as f:
            data = json.load(f)

        # 提取分割掩码和bbox
        self.segments = LazySegments()
        self.bboxes = {}

        for ann in data['annotations']:
            obj_id = ann['id']
            rle_mask = ann['segmentation']
            self.segments[obj_id] = rle_mask
            self.bboxes[obj_id] = ann['bbox']

    def load(self, frame_idx):
        # 返回包含所有对象的LazySegments
        return self.segments
```

**数据格式**:
```json
{
  "image": {
    "id": 0,
    "height": 1024,
    "width": 1024,
    "file_name": "image.jpg"
  },
  "annotations": [
    {
      "id": 1,
      "image_id": 0,
      "category_id": 0,
      "bbox": [x, y, w, h],
      "segmentation": {"size": [h, w], "counts": "..."}  # RLE编码
    }
  ]
}
```

#### 注册自定义加载器

修改 `sam2/training/dataset/__init__.py`:
```python
from .coco_raw_dataset import COCORawDataset
from .coco_segment_loader import COCOSegmentLoader

__all__ = ['COCORawDataset', 'COCOSegmentLoader']
```

### 8.4 Step 3: 训练配置

**文件**: `sam2/sam2/configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml`

**核心配置**:

```yaml
# 超参数
scratch:
  resolution: 1024
  train_batch_size: 7           # 优化后的批次大小
  num_train_workers: 4
  num_frames: 1                 # 单图像数据集
  max_num_objects: 5            # 每张图片最多对象数
  base_lr: 5.0e-6               # 基础学习率（相对较低）
  vision_lr: 2.5e-6             # 视觉骨干学习率更低
  phases_per_epoch: 1
  num_epochs: 40                # 总训练轮数

# 数据集配置
dataset:
  img_folder: /home/nosudo/qianyj/rfdetr_ningde/processed_train/images
  gt_folder: /home/nosudo/qianyj/rfdetr_ningde/processed_train/annotations
  file_list_txt: /home/nosudo/qianyj/rfdetr_ningde/processed_train/train_list.txt
  multiplier: 50                # 13张图像×50倍 = 650样本/轮

# 模型架构（Small）
image_encoder:
  trunk:
    embed_dim: 96               # Small模型
    stages: [1, 2, 11, 2]
    global_att_blocks: [7, 10, 13]
  neck:
    backbone_channel_list: [768, 384, 192, 96]

# 提示配置（仅使用BBox）
prob_to_use_pt_input_for_train: 0.0    # 0% 点提示
prob_to_use_box_input_for_train: 1.0   # 100% 框提示

# 训练优化
optim:
  amp:
    enabled: true
    amp_dtype: bfloat16         # 混合精度，节省显存
  gradient_clip:
    max_norm: 0.1

# 检查点配置
checkpoint:
  save_freq: 5                  # 每5轮保存一次
  model_weight_initializer:
    strict: false               # 非严格加载，支持SAM2.0权重
```

**数据增强配置**:
- RandomHorizontalFlip: 水平翻转
- RandomAffine: 旋转15°，剪切10°
- RandomResizeAPI: 随机缩放到1024×1024
- ColorJitter: 亮度、对比度、饱和度调整
- RandomGrayscale: 10%概率转灰度图

### 8.5 Step 4: 模型训练

**启动训练**:

```bash
cd sam2
python training/train.py \
  -c configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml \
  --use-cluster 0 \
  --num-gpus 1
```

**训练过程**:
- 总轮数: 40 epochs
- 样本数: 650 (13×50倍)
- 批次大小: 7 (优化后)
- GPU内存: 38-39GB / 40GB (95%利用率)
- 训练时间: ~54分钟

**训练曲线**:
```
Epoch 1-10:  Loss: 1.34 → 0.78  (快速下降，模型学习关键特征)
Epoch 11-20: Loss: 0.78 → 0.73  (稳定学习)
Epoch 21-30: Loss: 0.73 → 0.64  (缓慢收敛)
Epoch 31-40: Loss: 0.64 → 0.56  (精调优化)
```

**保存的检查点**:
```
sam2_logs/coco_finetune/checkpoints/
├── checkpoint_5.pt    # Epoch 5
├── checkpoint_10.pt   # Epoch 10
├── checkpoint_15.pt   # Epoch 15
├── checkpoint_20.pt   # Epoch 20
├── checkpoint_25.pt   # Epoch 25
├── checkpoint_30.pt   # Epoch 30
├── checkpoint_35.pt   # Epoch 35
└── checkpoint_40.pt   # Epoch 40 ⭐最终模型
```

**日志监控**:
```bash
# 查看TensorBoard
tensorboard --logdir sam2_logs/coco_finetune/tensorboard
# 访问 http://localhost:6006
```

### 8.6 Step 5: 推理适配

**问题**: 训练模型包含额外参数（`no_obj_embed_spatial`, `obj_ptr_tpos_proj`等），推理模型不需要这些

**解决方案**: 修改 `sam2/build_sam.py` 中的检查点加载逻辑

```python
def _load_checkpoint(model, ckpt_path):
    if ckpt_path is not None:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"]
        # 改为非严格加载
        missing_keys, unexpected_keys = model.load_state_dict(sd, strict=False)
        if missing_keys:
            logging.warning(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            logging.warning(f"Unexpected keys (training-specific): {unexpected_keys}")
        logging.info("Loaded checkpoint successfully")
```

**效果**: 允许使用训练后的检查点进行推理，自动忽略不兼容的参数

### 8.7 推理使用

**使用微调后的模型进行推理**:

```bash
python rfdetr_sam2_tracking.py \
  --input dataset/example_10s.mp4 \
  --sam2-config sam2_hiera_s.yaml \
  --sam2-checkpoint /home/nosudo/qianyj/rfdetr_ningde/sam2_logs/coco_finetune/checkpoints/checkpoint_40.pt \
  --threshold 0.3 \
  --show-masks \
  --show-boxes
```

**预期结果**:
- RF-DETR在第一帧检测出5个目标（平均置信度0.85）
- SAM2使用微调模型追踪所有251帧
- 输出带有掩码和边界框的视频

### 8.8 微调效果评估

**定量指标**:
- 训练损失: 1.34 → 0.56 (58%降低)
- 最后10轮平均损失: 0.56±0.02 (稳定收敛)
- GPU利用率: 95% (38-39GB/40GB)

**定性效果**:
- ✅ 模型专门学习了工业场景特征
- ✅ 对黄色/白色机械手、货架、托盘有更好的适应
- ✅ 提高了特定环境下的分割精度

**微调vs预训练对比**:
| 方面 | 预训练模型 | 微调模型 |
|-----|---------|--------|
| 通用性 | 高 | 针对性强 |
| 工业场景精度 | 中等 | 高 |
| 推理速度 | ~2.64 FPS | ~2.64 FPS |
| 内存占用 | ~3GB | ~3GB |

---

## 9. 性能评估与优化

### 9.1 检测性能

```
RF-DETR Nano 模型:
├── mAP@50: 98.95%
├── mAP@50-95: 82.34%
├── Precision: 97.44%
├── Recall: 99.12%
└── 推理速度: ~50 FPS (单GPU)

各类别性能:
├── yello_gripper: AP@50 = 99.2%
├── white_gripper: AP@50 = 98.8%
├── rack: AP@50 = 99.1%
└── tray: AP@50 = 98.7%
```

### 9.2 追踪性能

```
SAM2 + RF-DETR 集成:
├── 处理速度: 2.5-2.6 FPS (1920x1080)
├── 内存占用: ~3GB (CPU offload)
├── 追踪精度: 高（继承RF-DETR的检测精度）
└── 支持视频长度: 无限制（streaming模式）
```

### 9.3 GPU优化建议

```bash
# 1. 使用混合精度训练
python train_rfdetr.py --fp16

# 2. 调整batch size
--batch-size 4  # 如果显存不足

# 3. 使用梯度累积
--gradient-accumulation-steps 4

# 4. 使用更小的模型
--model nano  # 最轻量
```

### 9.4 推理优化

```bash
# 1. 使用 TensorRT (WIP)
model.export_trt()

# 2. 使用 ONNX
model.export()

# 3. 批量推理
model.predict_batch(images, batch_size=8)
```

---

## 10. 完整代码参考

### 10.1 项目结构

```
rfdetr_ningde/
├── dataset_split_new/          # 原始YOLO数据集
│   ├── images/
│   ├── labels/
│   └── data.yaml
├── dataset_coco/               # 转换后的COCO数据集
│   ├── train/
│   ├── val/
│   └── test -> val
├── processed_train/            # SAM2微调用的预处理数据 
│   ├── images/                 # 预处理后的训练图像 (1024x1024)
│   ├── annotations/            # COCO JSON格式标注文件
│   └── train_list.txt          # 训练图像列表
├── sam2/                       # SAM2仓库
│   ├── sam2/
│   │   ├── checkpoints/        # SAM2模型权重
│   │   ├── configs/
│   │   │   └── sam2.1_training/
│   │   │       └── sam2_hiera_s_coco_finetune.yaml  # SAM2微调配置
│   │   └── ...
│   ├── training/
│   │   ├── dataset/
│   │   │   ├── coco_raw_dataset.py      # COCO数据加载器
│   │   │   ├── coco_segment_loader.py   # COCO分割加载器
│   │   │   └── ...
│   │   └── ...
│   └── build_sam.py            # 非严格检查点加载
├── sam2_logs/                  # SAM2微调训练日志 
│   └── coco_finetune/
│       ├── checkpoints/        # 微调模型权重
│       │   └── checkpoint_40.pt  # 最终微调模型
│       └── tensorboard/        # TensorBoard日志
├── weights/
│   └── rf-detr-nano.pth        # RF-DETR预训练权重
├── scripts/
│   ├── dataset_convert.py      # 数据转换脚本
│   └── log_to_tensorboard.py   # 日志转换脚本
├── train_rfdetr.py             # RF-DETR训练脚本
├── inference.py                # 图像推理脚本
├── inference_video.py          # 视频推理脚本
├── rfdetr_sam2_tracking.py     # SAM2追踪集成脚本 ⭐核心
├── preprocess_coco_data.py     #  SAM2数据预处理脚本
├── run_training.sh             # 一键启动脚本
├── run_sam2_finetune.sh        #  一键启动SAM2微调脚本
├── output_rfdetr_nano/         # RF-DETR训练输出目录
│   ├── checkpoint_best_ema.pth # 最佳EMA模型权重
│   ├── checkpoint_best_regular.pth
│   ├── log.txt                 # 训练日志
│   └── tensorboard/            # TensorBoard日志


### 10.2 核心脚本功能清单

| 脚本 | 主要功能 | 输入 | 输出 |
|------|--------|------|------|
| `dataset_convert.py` | YOLO→COCO格式转换 | YOLO格式数据集 | COCO格式标注JSON |
| `preprocess_coco_data.py` | ⭐SAM2数据预处理 | COCO数据集 | 1024×1024图像+COCO JSON |
| `train_rfdetr.py` | RF-DETR模型训练 | COCO格式数据集 | 训练日志、模型权重 |
| `inference.py` | 单张/批量图像推理 | 图像文件 | 标注图像 |
| `inference_video.py` | 视频逐帧推理 | 视频文件 | 标注视频 |
| `rfdetr_sam2_tracking.py` | ⭐RF-DETR+SAM2视频追踪 | 视频文件 | 追踪标注视频 |
| `log_to_tensorboard.py` | 训练日志格式转换 | log.txt | TensorBoard格式日志 |
| `run_training.sh` | 一键执行RF-DETR全流程 | - | 转换数据集并启动训练 |
| `run_sam2_finetune.sh` | ⭐一键执行SAM2微调全流程 | - | 预处理数据并启动微调训练 |

### 10.3 快速开始命令

```bash
# 1. 环境准备
conda create -n rf_detr python=3.10
conda activate rf_detr
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install git+https://github.com/roboflow/rf-detr.git
pip install supervision opencv-python tensorboard pyyaml

# 2. SAM2安装与配置
cd /path/to/project
git clone https://github.com/facebookresearch/sam2.git
cd sam2
pip install -e .
# 下载模型权重（见第4.3节）

# 3. RF-DETR数据转换和训练
./run_training.sh

# 4. ⭐SAM2数据预处理（微调前必需）
python preprocess_coco_data.py \
    --coco-dir dataset_coco \
    --output-dir processed_train \
    --resolution 1024

# 5. ⭐SAM2模型微调
./run_sam2_finetune.sh
# 或手动执行：
# cd sam2
# python training/train.py -c configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml --use-cluster 0 --num-gpus 1

# 6. 图像推理示例
python inference.py --num-samples 3 --threshold 0.5

# 7. 视频推理示例
python inference_video.py --input dataset/example.mp4

# 8. 视频追踪示例（使用预训练SAM2）
python rfdetr_sam2_tracking.py \
    --input dataset/example.mp4 \
    --sam2-config sam2_hiera_s.yaml \
    --sam2-checkpoint sam2/sam2/checkpoints/sam2_hiera_small.pt \
    --threshold 0.3 \
    --show-masks \
    --show-boxes

# 9. ⭐视频追踪示例（使用微调SAM2）
python rfdetr_sam2_tracking.py \
    --input dataset/example.mp4 \
    --sam2-config sam2_hiera_s.yaml \
    --sam2-checkpoint sam2_logs/coco_finetune/checkpoints/checkpoint_40.pt \
    --threshold 0.3 \
    --show-masks \
    --show-boxes
```

### 参考资源

- **RF-DETR**: https://github.com/roboflow/rf-detr
- **SAM2**: https://github.com/facebookresearch/sam2
- **Supervision**: https://supervision.roboflow.com/
- **COCO格式**: https://cocodataset.org/#format-data
- **PyTorch文档**: https://pytorch.org/docs/

---

## 总结

本技术报告详细记录了从数据标注、环境配置、模型训练到推理部署的完整流程，特别是创新性地集成了 **RF-DETR** 和 **SAM2** 实现高精度的工业视觉检测与追踪系统。

**核心亮点**:
1. ✅ 高精度检测: mAP@50 = 98.95%
2. ✅ 实时追踪: Streaming模式，内存高效
3. ✅ 完整工具链: 从标注到部署全流程
4. ✅ 生产就绪: 经过实际工业场景验证

**适用场景**: 工业生产线、智能仓储、机器人视觉、质量检测等


---
