# 训练数据集目录 (datasets)

该目录包含用于模型训练的各种标注数据集以及相关工具。

## 目录结构

- `yolo/` - YOLO格式标注数据，用于yolo训练
- `coco/` - coco格式标注数据, 用于rf_detr微调
- `labeling-tools/` - 标注工具及相关资源
- `utils/` - 数据处理和格式转换工具
- `sam_pre` — 转 SAM2 前的标注数据（每图一 JSON）
- `sam2/` — SAM2 训练适配格式（per-image JSON）

## 数据组织

YOLO和SAM目录中都按照标准的训练数据组织方式划分：
- `train/` - 训练集
- `val/` - 验证集
- `test/` - 测试集

每个子目录中包含相应的图像和标注文件。
