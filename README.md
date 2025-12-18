# 宁德项目 (ningde1)

这是宁德项目的根目录，包含了完整的项目结构。

## 目录结构

- `data-pre-process/` - 数据预处理目录
  - `original_video/` - 存放原始视频文件
  - `data_split/` - 视频分割代码和处理脚本
  - `images/` - 从视频中提取的图像帧
- `datasets/` - 训练数据集目录
  - `yolo/` - YOLO格式标注数据
  - `sam/` - SAM格式标注数据
  - `labeling-tools/` - 标注工具及相关资源
  - `utils/` - 数据处理和格式转换工具
- `checkpoints/` - 模型检查点目录
  - `yolo/` - YOLO模型检查点
  - `sam/` - SAM模型检查点
- `training-script/` - 模型训练脚本目录
  - `yolo/` - YOLO模型训练脚本
  - `sam/` - SAM模型训练脚本
- `testing-script/` - 模型测试脚本目录
  - `yolo/` - YOLO模型测试脚本
  - `sam/` - SAM模型测试脚本
- `stream_service/` - 实时视频流处理服务
  - 视频稳定化处理模块
  - YOLO目标检测模块
  - SAM图像分割模块
  - 移动状态计算模块
  - 计时和状态管理模块

## 入口文件

- `main.py` - 项目主程序入口，用于配置RTSP路径并启动所有服务

## 使用说明

运行项目:
```bash
python main.py --rtsp-url rtsp://your_stream_address
```

请按照以上结构组织项目文件。