# SAM原始模型目录 (original-model)

该目录存放原始预训练的SAM (Segment Anything Model) 模型文件。

## 内容说明

这里存放从未经过微调的原始SAM模型（tiny,small）检查点，通常是从官方源下载的模型。

## 使用建议

1. 不要直接修改此目录中的文件
2. 如需微调模型，请将文件复制到[../finetuned-model](file:///home/ljy/ningde1/checkpoints/sam/finetuned-model/)目录进行操作
3. 保持原始模型的完整性，以便随时可以重新进行微调实验

## 官方模型下载

可以从以下链接下载官方SAM模型:
- https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
- https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth
- https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth