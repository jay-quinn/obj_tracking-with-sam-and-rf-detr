#!/bin/bash
# 重启RTSP流并运行追踪的一键脚本

set -e

echo "============================================================"
echo "重启RTSP流并运行追踪"
echo "============================================================"

# 解析参数
INPUT_FPS=${1:-12}
MAX_FRAMES=${2:-200}
OUTPUT_FILE=${3:-test_output.mp4}
TRACE_LENGTH=${4:-60}
SMOOTH_ALPHA=${5:-0.2}
ENABLE_STAB=${6:-1}
STAB_ALPHA=${7:-0.3}

echo "配置参数:"
echo "  - 输入流帧率: ${INPUT_FPS} FPS"
echo "  - 处理帧数: ${MAX_FRAMES}"
echo "  - 输出文件: ${OUTPUT_FILE}"
echo "  - 视频防抖: $([ "$ENABLE_STAB" -eq 1 ] && echo "启用(alpha=$STAB_ALPHA)" || echo "禁用")"
echo ""

cd /home/nosudo/qianyj/rfdetr_ningde

# 1. 停止所有相关进程
echo "[1/4] 停止旧的推流进程..."
pkill -9 -f "ffmpeg.*example_10s.mp4.*rtsp" || true
sleep 1

# 2. 检查mediamtx
echo "[2/4] 检查 mediamtx..."
if ! pgrep -f "./mediamtx" > /dev/null; then
    echo "启动 mediamtx..."
    cd RTSP
    ./mediamtx > mediamtx.log 2>&1 &
    cd ..
    sleep 2
fi
echo "✓ mediamtx 运行中"

# 3. 启动新的推流
echo "[3/4] 启动 RTSP 推流 (${INPUT_FPS} FPS)..."
nohup ffmpeg -re -stream_loop -1 \
  -i dataset/example_10s.mp4 \
  -r ${INPUT_FPS} \
  -c:v libx264 -preset veryfast -tune zerolatency \
  -b:v 2M -maxrate 2M -bufsize 4M \
  -f rtsp rtsp://127.0.0.1:8554/live \
  > /tmp/ffmpeg_push.log 2>&1 &

FFMPEG_PID=$!
echo "ffmpeg PID: $FFMPEG_PID"

# 等待流建立
echo "等待RTSP流建立..."
sleep 5  # 等待5秒让流稳定

# 使用 ffprobe 检查流是否可用
echo "验证RTSP流..."
if timeout 3 ffprobe -v quiet -print_format json -show_streams rtsp://127.0.0.1:8554/live > /dev/null 2>&1; then
    echo "✓ RTSP流已启动并可访问"
else
    echo "⚠️ RTSP流验证失败，但继续运行（流可能正在启动中）"
    echo "查看推流日志: tail -20 /tmp/ffmpeg_push.log"
fi

# 4. 运行追踪
echo "[4/4] 开始追踪处理..."
echo "============================================================"
echo ""

source /home/nosudo/qianyj/miniconda3/bin/activate rf_detr

# 构建命令
CMD="CUDA_VISIBLE_DEVICES=2 python rfdetr_sam2_save_video.py \
  --input rtsp://127.0.0.1:8554/live \
  --output \"${OUTPUT_FILE}\" \
  --max-frames ${MAX_FRAMES} \
  --resize 720 \
  --enable-trace \
  --trace-length ${TRACE_LENGTH} \
  --smooth-alpha ${SMOOTH_ALPHA}"

if [ "$ENABLE_STAB" -eq 1 ]; then
  CMD="$CMD --enable-stabilization --stab-alpha ${STAB_ALPHA}"
fi

eval $CMD

echo ""
echo "============================================================"
echo "处理完成！"
echo "输出文件: ${OUTPUT_FILE}"
echo "============================================================"

# 转换为 H.264 格式
if [ -f "${OUTPUT_FILE}" ]; then
    echo "转换为 H.264 格式..."
    OUTPUT_H264="${OUTPUT_FILE%.mp4}_h264.mp4"
    ffmpeg -i "${OUTPUT_FILE}" -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p "${OUTPUT_H264}" -y > /dev/null 2>&1
    echo "✓ H.264 版本: ${OUTPUT_H264}"
fi

echo ""
echo "推流进程仍在运行 (PID: $FFMPEG_PID)"
echo "如需停止: pkill -9 -f 'ffmpeg.*example_10s.mp4'"
