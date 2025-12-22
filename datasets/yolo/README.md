# YOLO格式标注数据 (yolo)

该目录包含按照YOLO格式组织的标注数据，用于目标检测模型训练。

## 目录结构

- `train/` - 训练集
  - `images/` - 训练图像
  - `labels/` - 训练标注 (YOLO格式.txt文件)
- `val/` - 验证集
  - `images/` - 验证图像
  - `labels/` - 验证标注 (YOLO格式.txt文件)
- `test/` - 测试集
  - `images/` - 测试图像
  - `labels/` - 测试标注 (YOLO格式.txt文件)

## YOLO标注格式

每个图像对应一个同名的.txt标注文件，包含以下信息：
```
<object-class> <x_center> <y_center> <width> <height>
```

所有坐标都是相对于图像宽度和高度的归一化值（0-1之间）。