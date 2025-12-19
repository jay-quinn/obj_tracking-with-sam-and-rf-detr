# 视频流处理服务

Flask 服务，集成 YOLO 检测、SAM2 分割、视频稳定化和目标追踪。

## 模块结构

```
stream_service/
├── __init__.py          # 包初始化
├── app.py               # Flask 主服务
├── stabilization.py     # 视频稳定化模块
├── sam_segmenter.py     # SAM2 追踪模块
├── motion_analyzer.py   # 运动分析模块
└── timer.py             # 计时器模块
```

## 快速开始

**推荐：使用一键启动**

```bash
# 从项目根目录启动所有服务
cd /home/nosudo/qianyj/rfdetr_ningde
python main.py
```

访问视频流：http://localhost:5001/video_feed


## API

- `POST /start` - 启动流处理
- `POST /stop` - 停止流处理
- `GET /video_feed` - 获取处理后的视频流
- `GET /health` - 健康检查

## 模块说明

- **stabilization.py**: VideoStabilizer 类，基于光流法的视频稳定化
- **sam_segmenter.py**: SAM2Tracker 类，实时目标追踪和分割
- **app.py**: Flask 服务主程序，整合所有模块
