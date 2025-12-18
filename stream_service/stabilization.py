#!/usr/bin/env python3
"""
视频稳定化处理模块
"""

import cv2
import numpy as np


class VideoStabilizer:
    """
    实时视频防抖器
    基于光流法的视频稳定化
    """

    def __init__(self, smooth_alpha=0.3):
        """
        初始化视频稳定化器

        Args:
            smooth_alpha (float): 平滑系数，范围[0,1]，值越大平滑效果越强
        """
        self.smooth_alpha = smooth_alpha
        self.prev_gray = None
        self.smoothed_transform = np.eye(3, dtype=np.float32)
        self.initialized = False

    def stabilize(self, frame):
        """
        对视频帧进行稳定化处理

        Args:
            frame: 输入的视频帧 (BGR格式)

        Returns:
            stabilized_frame: 稳定化后的视频帧
        """
        h, w = frame.shape[:2]
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if not self.initialized:
            self.prev_gray = curr_gray
            self.initialized = True
            return frame

        # 检测特征点
        prev_pts = cv2.goodFeaturesToTrack(
            self.prev_gray, maxCorners=100, qualityLevel=0.02,
            minDistance=40, blockSize=3
        )

        if prev_pts is None or len(prev_pts) < 10:
            self.prev_gray = curr_gray
            return frame

        # 计算光流
        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, curr_gray, prev_pts, None
        )

        idx = np.where(status == 1)[0]
        if len(idx) < 10:
            self.prev_gray = curr_gray
            return frame

        # 估计仿射变换
        m_affine, _ = cv2.estimateAffine2D(prev_pts[idx], curr_pts[idx])
        if m_affine is None:
            self.prev_gray = curr_gray
            return frame

        # 转换为3x3矩阵
        m_3x3 = np.eye(3, dtype=np.float32)
        m_3x3[0:2, :] = m_affine

        # 平滑变换
        self.smoothed_transform = (
            self.smooth_alpha * m_3x3 +
            (1 - self.smooth_alpha) * self.smoothed_transform
        )

        try:
            # 计算稳定化变换
            m_inv = np.linalg.inv(m_3x3)
            stabilizing_transform = m_inv @ self.smoothed_transform
            M_2x3 = stabilizing_transform[0:2, :]
        except np.linalg.LinAlgError:
            self.prev_gray = curr_gray
            return frame

        # 应用变换
        stabilized = cv2.warpAffine(frame, M_2x3, (w, h))

        # 轻微放大以去除边缘
        scale = 1.02
        T = cv2.getRotationMatrix2D((w/2, h/2), 0, scale)
        stabilized = cv2.warpAffine(stabilized, T, (w, h))

        self.prev_gray = curr_gray
        return stabilized

    def reset(self):
        """重置稳定化器状态"""
        self.prev_gray = None
        self.smoothed_transform = np.eye(3, dtype=np.float32)
        self.initialized = False


def main():
    print("视频稳定化模块")
    stabilizer = VideoStabilizer(smooth_alpha=0.3)
    print("视频稳定化器已初始化")
    print(f"平滑系数: {stabilizer.smooth_alpha}")


if __name__ == "__main__":
    main()
