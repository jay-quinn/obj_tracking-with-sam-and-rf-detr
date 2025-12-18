import os
import cv2
import yaml
import random
from ultralytics import YOLO
from ultralytics.trackers import BYTETracker  # 导入ByteTrack

# -------------------------- 1. 配置参数（根据你的路径修改） --------------------------
# INPUT_VIDEO_PATH = "/home/nosudo/huqk/CATL/track/new_shipin/newshipin.mp4"  # 输入视频路径
INPUT_VIDEO_PATH = "/home/nosudo/huqk/CATL/track/mars_shipin/mars_videos.mp4"  # 输入视频路径
OUTPUT_VIDEO_PATH = "/home/nosudo/huqk/CATL/track/mars_shipin/finally_1.mp4"  # 最终输出视频
TRAINED_MODEL_PATH = "/home/nosudo/huqk/CATL/track/yolo11_mars/detect_model_1204_16/weights/best.pt"  # 训练好的best.pt路径
TRACKER_CONFIG_PATH = "bytetrack_custom.yaml"  # ByteTrack配置文件（自动生成）

# -------------------------- 2. 辅助函数：绘制追踪框和文本 --------------------------
def draw_tracking_info(image, text, pos, font_scale=0.8, thickness=2):
    """绘制带背景的追踪信息（ID、类别）"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    # 获取文本尺寸
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_w, text_h = text_size
    x, y = pos
    
    # 绘制背景矩形（红色，醒目）
    cv2.rectangle(image, (x, y - text_h - 5), (x + text_w + 5, y), (0, 0, 255), -1)
    # 绘制文本（白色）
    cv2.putText(image, text, (x + 2, y - 2), font, font_scale, (255, 255, 255), thickness)
    return image

def get_unique_color(track_id):
    """为每个track_id生成唯一的颜色"""
    # 使用track_id作为种子，确保同一ID总是获得相同颜色
    random.seed(track_id)
    color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    # 确保颜色不会太暗（避免接近黑色）
    if sum(color) < 100:
        color = tuple(c + 100 for c in color)
    return color

# -------------------------- 3. 配置ByteTrack追踪器 --------------------------
def create_bytetrack_config():
    """生成ByteTrack配置文件（优化机械臂追踪稳定性）"""
    tracker_config = {
        "tracker_type": "bytetrack",
        "track_high_thresh": 0.4,    # 高置信度阈值（机械臂追踪用0.4，减少误追）
        "track_low_thresh": 0.1,     # 低置信度阈值（遮挡时保留追踪）
        "new_track_thresh": 0.85,     # 新目标初始化阈值（避免误创建追踪ID）
        "track_buffer": 500000,          # 追踪缓冲区（机械臂运动慢，20足够）
        "match_thresh": 0.7,         # 帧间匹配阈值（越高追踪越稳定）
        "fuse_score": True           # 融合置信度和IOU，提升匹配精度
    }
    # 写入配置文件
    with open(TRACKER_CONFIG_PATH, "w") as f:
        yaml.dump(tracker_config, f)
    return TRACKER_CONFIG_PATH

# -------------------------- 4. 核心：视频追踪与处理 --------------------------
def track_video(model, tracker_config):
    # 1. 打开输入视频
    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频文件：{INPUT_VIDEO_PATH}")
    
    # 2. 获取视频属性
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"视频信息：{frame_width}x{frame_height}, FPS: {fps}, 总帧数: {total_frames}")
    
    # 3. 初始化视频写入器
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height))
    
    # 4. 逐帧处理追踪
    frame_count = 0
    print(f"开始追踪视频...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # -------------------------- 关键：用自定义模型做追踪 --------------------------
        # persist=True：帧间持续追踪（保留机械臂ID）
        # conf=0.3：过滤低置信度检测（只保留机械臂）
        # classes=[0]：只追踪第0类（即你的机械臂，与data.yaml的names顺序一致）
        results = model.track(
            source=frame,
            persist=True,
            conf=0.5,
            iou=0.7,
            tracker=tracker_config,
            # classes=[0],  # 只追踪机械臂，避免其他目标干扰
            show=False    # 不实时显示（服务器无GUI，设为False）
        )
        
        # -------------------------- 绘制追踪结果 --------------------------
        if results[0].boxes.id is not None:
            # 获取追踪结果：边界框（xyxy格式）、追踪ID、置信度、类别
            boxes = results[0].boxes.xyxy.cpu().numpy()  # xyxy格式（左上角x1,y1；右下角x2,y2）
            track_ids = results[0].boxes.id.int().cpu().tolist()
            conf_scores = results[0].boxes.conf.cpu().tolist()
            class_ids = results[0].boxes.cls.int().cpu().tolist()
            class_names = [results[0].names[cls_id] for cls_id in class_ids]  # 这里会显示'arm'
            
            # 遍历每个追踪目标，绘制框和ID
            for box, track_id, conf, cls_name in zip(boxes, track_ids, conf_scores, class_names):
                x1, y1, x2, y2 = map(int, box)  # 转换为整数坐标
                
                # 1. 绘制机械臂边界框（红色，线宽2）
                color = get_unique_color(track_id)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # 2. 绘制追踪信息（ID + 类别 + 置信度）
                track_text = f"ID: {track_id} | {cls_name} | Conf: {conf:.2f}"
                frame = draw_tracking_info(frame, track_text, pos=(x1, y1 - 10))
        
        # -------------------------- 绘制帧进度（可选） --------------------------
        progress_text = f"Frame: {frame_count}/{total_frames}"
        frame = draw_tracking_info(frame, progress_text, pos=(10, 30), font_scale=0.7)
        
        # -------------------------- 写入视频帧 --------------------------
        video_writer.write(frame)
        print(f"已处理：{frame_count}/{total_frames} 帧", end="\r")
    
    # 释放资源
    cap.release()
    video_writer.release()
    print(f"\n追踪完成！输出视频路径：{OUTPUT_VIDEO_PATH}")

# -------------------------- 5. 主函数：串联所有流程 --------------------------
def main():
    # 1. 加载训练好的自定义YOLO11模型
    print(f"正在加载自定义模型：{TRAINED_MODEL_PATH}")
    model = YOLO(TRAINED_MODEL_PATH)
    # 验证模型类别是否正确（应输出 ['arm']）
    print(f"模型可识别类别：{model.names}")
    
    # 2. 创建ByteTrack配置文件
    tracker_config = create_bytetrack_config()
    print(f"ByteTrack配置文件：{tracker_config}")
    
    # 3. 执行追踪
    track_video(model, tracker_config)

if __name__ == "__main__":
    main()