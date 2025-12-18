# 视频分割目录 (data_split)

该目录包含用于将视频分割成图像帧的代码和脚本。

## 功能说明

- 包含按指定帧率提取视频帧的代码
- 可以设置每秒提取多少帧（例如：1帧/秒，5帧/秒等）
- 处理 [original_video](file:///home/ljy/ningde1/data-pre-process/original_video/README.md) 目录中的视频并将结果保存到 [images](file:///home/ljy/ComfyUI/script_examples/websockets_api_example.py#L156-L156) 目录

## 使用方法

1. 确保 [original_video](file:///home/ljy/ningde1/data-pre-process/original_video/README.md) 目录中有待处理的视频文件
2. 运行相应的脚本执行视频分割
3. 提取的图像将保存在 [images](file:///home/ljy/ComfyUI/script_examples/websockets_api_example.py#L156-L156) 目录中

## 脚本示例

可以在这里放置类似以下功能的Python脚本：
```python
# 示例伪代码
import cv2
import os

def split_video_to_frames(video_path, output_dir, fps=1):
    """将视频按指定帧率分割成图像帧"""
    # 实现视频分割逻辑
    pass
```
