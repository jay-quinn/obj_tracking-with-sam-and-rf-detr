# SAM测试脚本目录 (sam)

该目录包含所有用于测试SAM模型性能的脚本。

## 脚本类型

1. **推理脚本** - 使用训练好的模型进行图像分割  
2. **可视化脚本** - 可视化分割结果           

## 使用说明

运行测试脚本前，请确保：
1. 训练好的模型检查点已放置在 `../sam2_logs/coco_finetune/checkpoints/` 目录下
2. 测试数据集已准备在 `../data-pre-process/original_video/` 目录下
3. 相关配置文件已正确设置

## 运行方式示例
1. 推理
python sam2_test.py --input ../data-pre-process/original_video/shipin.mp4 --output sam_tracked.mp4 --coco-json ./first_annotations_coco.json --sam2-checkpoint ../sam2_logs/coco_finetune/checkpoints/checkpoint_40.pt --show-masks --show-boxes

