import numpy as np
import cv2
from tqdm import tqdm
from collections import deque

def fix_border(frame):
    # 辅助函数：如果不使用 Inpainting，可以用这个简单的缩放
    s = frame.shape
    T = cv2.getRotationMatrix2D((s[1]/2, s[0]/2), 0, 1.04)
    frame = cv2.warpAffine(frame, T, (s[1], s[0]))
    return frame

def moving_average_gaussian(curve, radius):
    """
    实现论文中的高斯平滑
    """
    window_size = 2 * radius + 1
    # 生成高斯核
    sigma = radius / 3.0 # 标准设定，保证权重分布合理
    gaussian_kernel = cv2.getGaussianKernel(window_size, sigma)

    # 填充边界，防止边缘数据丢失
    curve_pad = np.pad(curve, (radius, radius), 'edge')

    # 卷积操作
    curve_smoothed = np.convolve(curve_pad, gaussian_kernel.flatten(), mode='same')

    # 移除填充
    return curve_smoothed[radius:-radius]

def smooth_trajectory_affine(cumulative_matrices, radius=30):
    """
    对 3x3 的仿射矩阵轨迹进行高斯平滑
    """
    smoothed_matrices = np.copy(cumulative_matrices)

    # 将矩阵展平为 (N, 9) 方便分别平滑每个参数
    # 虽然数学上对旋转矩阵直接线性平滑有瑕疵，但在小幅度抖动下是工程上可接受的近似
    flattened = cumulative_matrices.reshape(-1, 9)
    smoothed_flattened = np.zeros_like(flattened)

    for i in range(9):
        smoothed_flattened[:, i] = moving_average_gaussian(flattened[:, i], radius)

    smoothed_matrices = smoothed_flattened.reshape(-1, 3, 3)
    return smoothed_matrices




# =====================================================
def run_stabilization_realtime(input_path, output_path, smoothing_radius=30):
    """
    实时/准实时版本：
    - 只做稳定 + 简单边缘修复（不做多帧 inpainting）
    - 使用滑动窗口（前后 smoothing_radius），产生约 smoothing_radius/fps 秒延迟
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print("Error: Cannot open video.")
        return

    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"[Realtime] Video Info: {w}x{h}, {n_frames} frames, {fps} fps")
    print(f"[Realtime] Smoothing radius = {smoothing_radius}, 延迟约 = {smoothing_radius / max(fps,1):.3f} 秒")

    # 输出到文件（你也可以换成推流的 VideoWriter）
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    # out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
   #----------------------- 设置rtsp推流-----------------------------------
    import subprocess

    ffmpeg_cmd = [
        'ffmpeg', '-re',
        '-f', 'rawvideo',
        '-pix_fmt', 'bgr24',
        '-s', f"{w}x{h}",
        '-r', str(fps),
        '-i', '-',
        '-an',
        '-c:v', 'libx264',
        '-preset', 'ultrafast',
        '-tune', 'zerolatency',
        '-f', 'rtsp',
        output_path
    ]

    ffmpeg_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    #----------------------------------------------------------------------- 


    # 读取第一帧
    ret, first_frame = cap.read()
    if not ret:
        print("Error: Cannot read first frame.")
        return

    prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)

    # 滑动窗口：存最近 2*radius+1 帧及其全局位姿
    window_size = 2 * smoothing_radius + 1  #61
    frame_window = deque(maxlen=window_size)
    transform_window = deque(maxlen=window_size)

    # 全局位姿初始为单位阵
    C_prev = np.eye(3, dtype=np.float32)

    # 把第一帧加入窗口
    frame_window.append(first_frame)
    transform_window.append(C_prev.copy())

    frame_idx = 1

    pbar = tqdm(total=n_frames)

    while True:

        if frame_idx > 800:
            print("Reached 800 frames, stopping stream.")
            break


        ret, curr = cap.read()
        if not ret:
            break

        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)

        # ====== 估计当前帧相对于上一帧的仿射变换（2x3） ======
        prev_pts = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=200,
            qualityLevel=0.01,
            minDistance=30,
            blockSize=3
        )

        if prev_pts is None:
            m_affine = np.eye(2, 3, dtype=np.float32)
        else:
            curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
            idx = np.where(status == 1)[0]
            prev_pts_good = prev_pts[idx]
            curr_pts_good = curr_pts[idx]

            if len(prev_pts_good) > 6:
                m_affine, inliers = cv2.estimateAffine2D(prev_pts_good, curr_pts_good)
            else:
                m_affine = None

            if m_affine is None:
                m_affine = np.eye(2, 3, dtype=np.float32)

        # 扩展为 3x3 仿射矩阵
        m_3x3 = np.eye(3, dtype=np.float32)
        m_3x3[0:2, :] = m_affine

        # 累积全局位姿 C_t = C_{t-1} @ m_3x3
        C_curr = C_prev @ m_3x3

        frame_window.append(curr.copy())
        transform_window.append(C_curr.copy())

        # 更新上一帧
        prev_gray = curr_gray
        C_prev = C_curr
        frame_idx += 1
        pbar.update(1)

        # 窗口未满：不能输出（还没有“未来帧”）
        if len(frame_window) < window_size:
            continue

        # ========= 窗口满了：对窗口内位姿做平滑，输出中间帧 =========
        transforms_np = np.array(transform_window)           # (W, 3, 3)
        smoothed_np = smooth_trajectory_affine(transforms_np, radius=smoothing_radius)

        center_idx = smoothing_radius                       # 窗口中间位置
        C_raw_center = transforms_np[center_idx]
        C_smooth_center = smoothed_np[center_idx]

        try:
            C_raw_inv = np.linalg.inv(C_raw_center)
        except np.linalg.LinAlgError:
            C_raw_inv = np.eye(3, dtype=np.float32)

        update = C_raw_inv @ C_smooth_center                # 3x3
        M_update = update[0:2, :]                           # 2x3 供 warpAffine 用

        # 取窗口中间那一帧图像
        frame_center = frame_window[center_idx]
        stabilized = cv2.warpAffine(frame_center, M_update, (w, h))
        stabilized = fix_border(stabilized)

        # out.write(stabilized)
        ffmpeg_proc.stdin.write(stabilized.tobytes())



        # ======= 滑动窗口：输出完一个中心帧，弹出最左边一帧 =======
        frame_window.popleft()
        transform_window.popleft()

    pbar.close()
    cap.release()
    # out.release()
    #-----------------------------------
    ffmpeg_proc.stdin.close()
    ffmpeg_proc.wait()

    #-----------------------------------
    # print(f"[Realtime] Done! Saved to {output_path}")
    print(f"[Realtime] Done! 推流停止，已推送到 {output_path}")
    print("注意：最后大约 smoothing_radius 帧因为没有未来帧，不会被输出，这是实时带延迟的正常行为。")


# ==========================================
# 运行入口
# ==========================================
if __name__ == "__main__":
    # 在这里修改你的视频路径
    input_video = "rtsp://127.0.0.1:8554/live" 

    
    # ====== 新增：实时风格版本 ======
    output_video_rt = "rtsp://127.0.0.1:8554/stabilized"
    run_stabilization_realtime(input_video, output_video_rt, smoothing_radius=30)
