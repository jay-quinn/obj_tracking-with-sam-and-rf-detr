# 图像帧目录 (images)

该目录用于存放从视频中提取出来的图像帧。

## 内容说明

- 存放由 [data_split](file:///home/ljy/ningde1/data-pre-process/data_split/) 目录中的脚本处理 [original_video](file:///home/ljy/ningde1/data-pre-process/original_video/) 中的视频后生成的图像
- 图像通常以序列帧的形式命名，如 frame_0001.jpg, frame_0002.jpg 等
- 每个视频源可能会有对应的子目录来组织图像文件

## 使用说明

- 图像文件将按照处理顺序命名
- 可以用于后续的图像处理、分析或机器学习任务
- 该目录中的内容是由自动化脚本生成的，请勿手动修改文件名或删除文件

## 文件命名规范

建议采用以下命名规范：
- frame_000001.jpg
- frame_000002.jpg
- ...

这样可以确保文件按正确的顺序排列。
