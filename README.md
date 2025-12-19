# 宁德项目

视频流处理系统，集成 YOLO 检测、SAM2 分割和目标追踪。

## 快速开始

```bash
# 一键启动所有服务
python main.py
```

访问视频流：http://localhost:5001/video_feed

## 目录结构

```
├── main.py                  # 一键启动入口
├── checkpoints/             # 模型检查点
│   ├── yolo/               # YOLO 模型
│   └── sam/                # SAM2 模型
├── datasets/                # 训练数据集
│   ├── yolo/               # YOLO 数据集
│   ├── sam/                # SAM2 数据集
│   └── utils/              # 数据处理工具
├── data-pre-process/        # 数据预处理
│   ├── original_video/     # 原始视频
│   └── data_split/         # 视频分割脚本
├── training-script/         # 训练脚本
│   ├── yolo/               # YOLO 训练
│   └── sam/                # SAM2 训练
├── testing-script/          # 测试脚本
│   ├── yolo/               # YOLO 测试
│   └── sam/                # SAM2 测试
├── stream_service/          # 视频流处理服务
│   ├── app.py              # Flask 主服务
│   ├── stabilization.py    # 视频稳定化
│   ├── sam_segmenter.py    # SAM2 分割
│   ├── yolo_detector.py    # YOLO 检测
│   ├── motion_analyzer.py  # 运动分析
│   └── timer.py            # 计时器
├── RTSP/                    # RTSP 服务器
│   └── mediamtx            # MediaMTX 可执行文件
└── sam2/                    # SAM2 仓库（含训练代码）
```

## 训练模型

### YOLO 训练
```bash
cd training-script/yolo
CUDA_VISIBLE_DEVICES=3 python train_yolo.py \
  --data ../../datasets/yolo/dataset_split/data.yaml \
  --epochs 50 --batch 8
```

### SAM2 训练
```bash
cd training-script/sam
CUDA_VISIBLE_DEVICES=2 bash train_sam2.sh
```

## API 端点

- `POST /start` - 启动流处理
- `POST /stop` - 停止流处理
- `GET /video_feed` - 获取处理后的视频流
- `GET /health` - 健康检查

## 依赖

```bash
pip install -r requirements.txt
```