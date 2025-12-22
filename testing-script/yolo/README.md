# YOLO测试脚本目录 (yolo)

该目录包含所有用于测试YOLO模型性能的脚本。

## 脚本类型

1. **推理脚本** - 使用训练好的模型进行目标检测
2. **评估脚本** - 计算模型在测试集上的性能指标
3. **可视化脚本** - 可视化检测结果

## 使用说明

运行测试脚本前，请确保：
1. 训练好的模型检查点已放置在 `../checkpoints/yolo/finetuned-model` 目录下
2. 测试数据集已准备在 `../data-pre-process/original_video/` 目录下
3. 相关配置文件已正确设置

## 运行方式示例

python yolo_test.py \
  --input-video ../data-pre-process/original_video/shipin.mp4 \
  --output-video ./finally_1.mp4 \
  --model-path ../checkpoints/yolo/finetuned-model/yolo11n_best.pt \
  --tracker-config bytetrack_custom.yaml \
