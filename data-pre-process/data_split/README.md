# 视频分割目录 (data_split)

该目录包含将视频按指定帧率分割成图像帧的脚本。

## 主要脚本
- `split_video_to_frame.py`：支持指定单个视频或遍历目录批量抽帧，输出帧按序号命名。

## 功能
- 按给定 FPS 抽取视频帧（如 1fps、2fps、5fps）。
- 支持处理单个视频文件（推荐）或整个目录中的所有视频。
- 自动为每个视频创建独立的帧输出子目录。

## 默认输入/输出
- 输入视频目录：`data-pre-process/original_video/`
- 输出帧目录：`data-pre-process/images/`

## 使用示例
1. 抽取单个视频：
   ```bash
   python data-pre-process/data_split/split_video_to_frame.py \
     --input data-pre-process/original_video/ningde_example.mp4 \
     --fps 2
   ```
输出到 data-pre-process/images/ningde_example/

2. 遍历目录所有视频：
   ```bash
    python data-pre-process/data_split/split_video_to_frame.py --fps 1
   ```
每个视频输出到 data-pre-process/images/<视频名>/
- `--input`：指定单个视频文件（不填则遍历 `--input-dir`）
- `--input-dir`：视频目录，默认 `data-pre-process/original_video`
- `--output-dir`：帧输出目录，默认 `data-pre-process/images`
- `--fps`：每秒抽帧数，默认 1

