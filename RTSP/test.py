

'''
# 1. 进环境
conda activate xxx

# 2. 进入目录
cd /home/nosudo/huqk/CATL/track/RTSP

# 3. 加权限
chmod +x mediamtx

# 4. 直接运行测试
  
./mediamtx    #直接用这个就行

nohup ./mediamtx > mediamtx.log 2>&1 &   #这个可以先不用

# 4. 另外开个终端，把视频推流https/rtsp   #记得更改一下视频地址和推理地址
ffmpeg -re -stream_loop -1 -i /home/nosudo/huqk/CATL/track/stability/phone_1.mp4 \
  -an -c:v libx264 -preset ultrafast -tune zerolatency -f rtsp rtsp://127.0.0.1:8554/live
'''



# # test_rtsp_stream.py
# import cv2
# import time

# # RTSP 地址（和你推流时一致）
# rtsp_url = "rtsp://127.0.0.1:8554/live"

# print("正在尝试连接 RTSP 流...")
# cap = cv2.VideoCapture(rtsp_url)

# # 设置缓冲（可选，减少延迟）
# cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# if not cap.isOpened():
#     print("❌ 无法打开 RTSP 流，请检查 mediamtx 和 FFmpeg 是否正常运行")
#     exit()

# print("✅ 成功连接！开始读取帧...")

# frame_count = 0
# start_time = time.time()

# try:
#     while True:
        
#         ret, frame = cap.read()
#         if not ret:
#             print("⚠️ 读取帧失败，可能流中断")
#             break

#         frame_count += 1
#         h, w = frame.shape[:2]

#         # 打印基本信息（每 30 帧一次）
#         if frame_count % 30 == 0:
#             elapsed = time.time() - start_time
#             fps = frame_count / elapsed
#             print(f"已读取 {frame_count} 帧 | 分辨率: {w}x{h} | 平均 FPS: {fps:.2f}")

#         # 👇 在这里插入你的算法逻辑
#         # 例如：
#         # results = model(frame)
#         # save_results(results)

#         # 如果只是测试，可以限制帧数（比如 100 帧后退出）
#         if frame_count >= 100:
#             print("✅ 测试完成，已读取 100 帧")
#             break

# except KeyboardInterrupt:
#     print("\n🛑 用户中断")

# # 释放资源
# cap.release()
# print("🔚 视频流已关闭")




