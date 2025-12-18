# SAM测试脚本目录 (sam)

该目录包含所有用于测试SAM模型性能的脚本。

## 脚本类型

1. **推理脚本** - 使用训练好的模型进行图像分割  --inference.py
2. **评估脚本** - 计算模型在测试集上的性能指标  --evaluate.py
3. **可视化脚本** - 可视化分割结果             --visualize.py
4. **分析脚本** - 分析模型错误和性能瓶颈        --analysis.py

## 使用说明

运行测试脚本前，请确保：
1. 训练好的模型检查点已放置在 `../checkpoints/sam/` 目录下
2. 测试数据集已准备在 `../datasets/sam/test/` 目录下
3. 相关配置文件已正确设置

## 运行方式示例
1. 推理
python -m sam.main infer \
  --input your.mp4 \
  --output tracked.mp4 \
  --coco-json annotations.json \
  --sam2-checkpoint /path/to/sam2.pt \
  --sam2-config sam2_hiera_s.yaml \
  --font ./new_SimHei.ttf

2. 分析轨迹
python -m sam.main analyze --traj-json tracked.traj.json

