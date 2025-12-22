# 数据处理和格式转换工具 (utils)

该目录包含用于处理和转换标注数据格式的实用工具脚本。

## 工具列表

1. **yolo_to_coco.py** - 将YOLO格式标注转换为COCO格式
2. **sam_pre_to_sam2.py** - 将使用roboflow标注的数据格式转换为可适配sam2微调的格式
3. **validate_annotations.py** - 验证标注文件的完整性
4. **visualize_annotations.py** - 可视化标注结果以检查质量

## 1. **yolo_to_coco.py**

由于不同的模型框架可能需要不同格式的输入数据，我们提供了将YOLO格式转换为COCO格式的工具。

COCO格式是一种广泛使用的计算机视觉数据格式，包含详细的JSON结构，支持边界框、分割、关键点等多种标注类型。

datasets/utils/yolo_to_coco.py 功能概述：

- 默认读取 `datasets/yolo` 目录下的 `train / val / test` 三个 split  
- 每个 split 目录结构如下：
  - `images/`：图像文件
  - `labels/`：与图像同名的 `.txt` 标注文件  
- 标注格式为 **YOLO**：class cx cy w h
其中坐标已归一化到 `[0, 1]`

---

### 处理流程

- 递归收集每个 split 下的所有图像文件，并查找对应的标注文件
- 使用 **OpenCV** 读取图像尺寸
- 将 YOLO 标注转换为 **COCO bbox** 格式：
[x, y, w, h] # 像素坐标
- 计算每个标注的 `area`
- 构建 COCO JSON 数据结构：
  - `images`
  - `annotations`
  - `categories`
- 类别名称来源：
- 优先从 `--classes-file` 读取（每行一个类别名）
- 若未提供，则默认使用 `class_<id>`
- 将原始图像复制到输出目录 `datasets/coco/<split>/images/`

---

### 输出

- 为每个 split 生成 COCO 标注文件：
datasets/coco/<split>/annotations/annotations.coco.json
- 同时复制对应图像到：
datasets/coco/<split>/images/
- 若目录不存在，将自动创建

---

### 参数说明

- `--yolo-root`：YOLO 数据集根目录（默认 `datasets/yolo`）
- `--coco-root`：输出数据集根目录（默认 `datasets/coco`）
- `--classes-file`：可选的类别名称文件（每行一个类名）


## 2. **sam_pre_to_sam2.py**

将 datasets/sam_pre 中“每图一 JSON”的预标注数据，转换为 SAM2 训练适配格式。
执行等比缩放 + letterbox（至 1024×1024）、同步变换 segmentation（RLE/Polygon）与 bbox，并规范重命名。

---

### 输入

- 目录：datasets/sam_pre
- 每张图像对应一个同名 .json，与图像文件同目录
- 标注 JSON 至少包含：
  - annotations: 列表，元素可含
  - segmentation: RLE 字典或 Polygon 列表
  - bbox: [x, y, w, h]（像素坐标，原图坐标系）
- image: 可选元信息（如 date_captured）

---

### 输出

- 根目录：datasets/sam2
- 子目录与文件：
  - images/ — 处理后图像（1024×1024，灰色 padding）
  - annotations/ — 每图一个 JSON（同名基名）  
  - train_list.txt — 每行一个基名（不含扩展名），供训练读取

---

### 基本用法（项目根目录运行）:
```bash
  python datasets/utils/sam_pre_to_sam2.py --input-dir datasets/sam_pre --output-dir datasets/sam2 --target-size 1024
```

## 3. **validate_annotations.py**

用于校验 `datasets/coco/{train,val,test}/annotations/annotations.coco.json`
与对应 `images/` 目录之间的一致性与完整性。

---

### 检查项

#### 结构与字段

- **顶层字段**  
  必须包含以下字段：
  - `info`
  - `images`
  - `annotations`
  - `categories`

#### ID 唯一性

- `images[].id` 必须唯一
- `annotations[].id` 必须唯一
- `categories[].id` 必须唯一

#### 引用有效性

- `annotations[].image_id` 必须存在于 `images[].id`
- `annotations[].category_id` 必须存在于 `categories[].id`

#### 文件存在性

- `images[].file_name` 对应的图像文件必须存在于该 split 的 `images/` 目录下

#### 数值合理性

- `bbox` 格式必须为：[x, y, w, h]且长度为 4
- 数值检查规则：
- `w >= 0`，`h >= 0`（否则 **报错**）
- `x >= 0`，`y >= 0`（小于 0 给 **警告**）
- `area >= 0`（否则 **报错**）

---

### 运行方式

- 对每个 split（`train / val / test`）依次进行校验
- 对每一项检查结果打印状态：
- ✓ 通过
- ! 警告
- ✗ 错误
- 若检测到 **任意错误**，脚本将以 **非零退出码** 结束，便于 CI 系统捕获失败

---

### 命令行参数

- `--coco-root`：coco 数据集根目录（默认 `datasets/coco`）
- `--splits`：需要检查的子集列表（默认 `train val test`）

---

### 使用示例

#### 检查全部子集（使用默认路径）

```bash
python datasets/utils/validate_annotations.py
```
#### 指定根目录与子集
```bash
python datasets/utils/validate_annotations.py \
  --coco-root /path/to/coco \
  --splits train val
```

## 4. **visualize_annotations.py**
可视化 annotations.coco.json 中的标注结果（绘制 bbox 与可选类别名），便于快速检查数据质量。
支持 datasets/coco/{train,val,test} 结构；也可指定任意 --coco-root 与子集列表。

---

### 输入
- 标注文件：<coco-root>/<split>/annotations/_annotations.coco.json
- 图像目录：<coco-root>/<split>/images/
- COCO 字段要求：images、annotations、categories（用于取类别名称）

---

### 输出
- 将绘制后的图像按原相对路径保存到 --output/<split>/...
- 不修改原始数据

---

可视化全部子集（默认路径）:
```bash
python datasets/utils/visualize_annotations.py
```
指定根目录与子集:
```bash
python datasets/utils/visualize_annotations.py --coco-root datasets/coco --splits train val
```
指定输出目录、不绘制类别名:
```bash
python datasets/utils/visualize_annotations.py --output out_vis --no-text
```

