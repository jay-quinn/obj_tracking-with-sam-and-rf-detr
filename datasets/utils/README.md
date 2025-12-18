# 数据处理和格式转换工具 (utils)

该目录包含用于处理和转换标注数据格式的实用工具脚本。

## 工具列表

1. **yolo_to_coco.py** - 将YOLO格式标注转换为COCO格式
2. **split_dataset.py** - 将数据集划分为训练、验证和测试集
3. **validate_annotations.py** - 验证标注文件的完整性
4. **visualize_annotations.py** - 可视化标注结果以检查质量

## YOLO到COCO格式转换

由于不同的模型框架可能需要不同格式的输入数据，我们提供了将YOLO格式转换为COCO格式的工具。

COCO格式是一种广泛使用的计算机视觉数据格式，包含详细的JSON结构，支持边界框、分割、关键点等多种标注类型。

使用方法：
```bash
python yolo_to_coco.py --input_dir ../yolo/ --output_file coco_annotations.json
```

## 数据集划分

使用`split_dataset.py`可以按照指定比例将数据划分为训练、验证和测试集。