# 模型检查点目录 (checkpoints)

该目录包含项目中使用的所有模型检查点文件。

## 目录结构

- `yolo/` - YOLO模型检查点
  - `original-model/` - 原始预训练YOLO模型
  - `finetuned-model/` - 微调后的YOLO模型
- `sam/` - SAM模型检查点
  - `original-model/` - 原始预训练SAM模型
  - `finetuned-model/` - 微调后的SAM模型

## 用途说明

检查点文件(.pt, .pth, .ckpt等)存储模型在特定训练阶段的权重和参数。
这些文件可用于:
1. 恢复训练过程
2. 模型推理和部署
3. 模型版本控制和比较