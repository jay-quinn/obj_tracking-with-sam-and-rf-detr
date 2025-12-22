# YOLO模型检查点 (yolo)

该目录包含所有YOLO模型的检查点文件。

## 目录结构

- `original-model/` - 原始预训练YOLO模型
- `finetuned-model/` - 微调后的YOLO模型

## 文件命名规范

建议使用以下命名规范：
- 原始模型: `yolo_original_[版本号].pt`
- 微调模型: `yolo_finetuned_[数据集名称]_[日期].pt`

## 支持的模型格式

- PyTorch格式 (.pt, .pth)
- ONNX格式 (.onnx)
- 其他YOLO支持的格式