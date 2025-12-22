# SAM格式标注数据 (sam)

该目录包含按照SAM(Segment Anything Model)格式组织的标注数据，用于实例分割模型训练。

## 目录结构

- `train/` - 训练集
  - `images/` - 训练图像
  - `annotations/` - 训练标注 (SAM格式.json文件)
- `val/` - 验证集
  - `images/` - 验证图像
  - `annotations/` - 验证标注 (SAM格式.json文件)
- `test/` - 测试集
  - `images/` - 测试图像
  - `annotations/` - 测试标注 (SAM格式.json文件)

## SAM标注格式

SAM使用JSON格式存储标注信息，包含以下主要字段：
- `info`: 数据集信息
- `images`: 图像信息列表
- `annotations`: 标注信息列表
- `categories`: 类别信息列表

每个annotation包含分割的polygon坐标信息。