# SAM模型检查点 (sam)

该目录包含所有SAM (Segment Anything Model) 的检查点文件。

## 目录结构

- `original-model/` - 原始预训练SAM模型
- `finetuned-model/` - 微调后的SAM模型

## 文件命名规范

建议使用以下命名规范：
- 原始模型: `sam_original_[版本号].pt`
- 微调模型: `sam_finetuned_[数据集名称]_[日期].pt`

## 支持的模型格式

- PyTorch格式 (.pt, .pth)
- ONNX格式 (.onnx)
- 其他SAM支持的格式

## SAM模型版本

常见的SAM模型变体：
- `sam_vit_h.pth` - ViT-Huge版本
- `sam_vit_l.pth` - ViT-Large版本
- `sam_vit_b.pth` - ViT-Base版本