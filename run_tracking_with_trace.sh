#!/bin/bash
# RF-DETR + SAM2 追踪（带轨迹可视化 + 视频防抖）完整启动脚本

set -e

echo "============================================================"
echo "RF-DETR + SAM2 追踪系统启动（带轨迹可视化 + 视频防抖）"
echo "============================================================"

# 1. 检查并启动 mediamtx
if ! pgrep -f "./mediamtx" > /dev/null; then
    echo "启动 mediamtx..."
    cd /home/nosudo/qianyj/rfdetr_ningde/RTSP
    ./mediamtx > mediamtx.log 2>&1 &
    sleep 2
    echo "✓ mediamtx 已启动"
else
    echo "✓ mediamtx 已在运行"
fi

# 2. 检查并启动输入流推送
if ! pgrep -f "ffmpeg.*example_10s.mp4.*rtsp://127.0.0.1:8554/live" > /dev/null; then
    echo "启动输入流推送..."
    source /home/nosudo/qianyj/miniconda3/bin/activate rf_detr
    cd /home/nosudo/qianyj/rfdetr_ningde
    ffmpeg -re -stream_loop -1 \
      -i dataset/example_10s.mp4 \
      -c copy -f rtsp rtsp://127.0.0.1:8554/live > /dev/null 2>&1 &
    sleep 3
    echo "✓ 输入流推送已启动"
else
    echo "✓ 输入流推送已在运行"
fi

# 3. 运行追踪脚本
echo ""
echo "开始追踪处理（带轨迹可视化 + 视频防抖）..."
echo "============================================================"

source /home/nosudo/qianyj/miniconda3/bin/activate rf_detr
cd /home/nosudo/qianyj/rfdetr_ningde

# 解析参数
MAX_FRAMES=${1:-200}
OUTPUT_FILE=${2:-tracked_with_trace.mp4}
TRACE_LENGTH=${3:-60}
SMOOTH_ALPHA=${4:-0.2}
ENABLE_STAB=${5:-1}  # 默认启用防抖
STAB_ALPHA=${6:-0.3}

# 构建命令
CMD="CUDA_VISIBLE_DEVICES=2 python rfdetr_sam2_save_video.py \
  --input rtsp://127.0.0.1:8554/live \
  --output \"$OUTPUT_FILE\" \
  --max-frames \"$MAX_FRAMES\" \
  --resize 720 \
  --enable-trace \
  --trace-length \"$TRACE_LENGTH\" \
  --smooth-alpha \"$SMOOTH_ALPHA\""

# 如果启用防抖，添加防抖参数
if [ "$ENABLE_STAB" -eq 1 ]; then
  CMD="$CMD --enable-stabilization --stab-alpha \"$STAB_ALPHA\""
  echo "视频防抖: 已启用 (alpha=$STAB_ALPHA)"
else
  echo "视频防抖: 未启用"
fi

echo "轨迹可视化: 已启用 (length=$TRACE_LENGTH, smooth=$SMOOTH_ALPHA)"
echo ""

eval $CMD

echo ""
echo "============================================================"
echo "处理完成！"
echo "输出文件: $OUTPUT_FILE"
echo "============================================================"

# 转换为 H.264 格式（兼容性更好）
if [ -f "$OUTPUT_FILE" ]; then
    echo "转换为 H.264 格式..."
    OUTPUT_H264="${OUTPUT_FILE%.mp4}_h264.mp4"
    ffmpeg -i "$OUTPUT_FILE" -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p "$OUTPUT_H264" -y > /dev/null 2>&1
    echo "✓ H.264 版本: $OUTPUT_H264"
fi
